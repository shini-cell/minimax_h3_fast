"""Streaming MiniMax H3 VAE decode, optional inpaint compositing, and FFmpeg MP4 save."""

from __future__ import annotations

import contextlib
import logging
import os
import queue
import subprocess
import tempfile
import threading
import time
from collections.abc import Iterator

logger = logging.getLogger(__name__)


class _PrefetchSrcMask:
    """1-thread bounded prefetch reader for disk-streamed src/mask chunks."""

    def __init__(self, src_reader, mask_reader, total_frames: int, batch: int = 4, qsize: int = 2) -> None:
        self._src_reader = src_reader
        self._mask_reader = mask_reader
        self._total = int(total_frames)
        self._batch = max(1, int(batch))
        self._q: queue.Queue = queue.Queue(maxsize=max(1, int(qsize)))
        self._stop = threading.Event()
        self._src_left: torch.Tensor | None = None
        self._mask_left: torch.Tensor | None = None
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        pos = 0
        try:
            while not self._stop.is_set() and (self._total <= 0 or pos < self._total):
                cnt = min(self._batch, self._total - pos) if self._total > 0 else self._batch
                src_u8 = self._src_reader.read_chunk_u8(cnt)
                m_f32 = self._mask_reader.read_chunk(cnt) if self._mask_reader is not None else None
                item = ("ok", src_u8, m_f32)
                while not self._stop.is_set():
                    try:
                        self._q.put(item, timeout=0.1)
                        break
                    except queue.Full:
                        continue
                pos += cnt
            while not self._stop.is_set():
                try:
                    self._q.put(("eof", None, None), timeout=0.1)
                    break
                except queue.Full:
                    continue
        except BaseException as exc:
            while not self._stop.is_set():
                try:
                    self._q.put(("err", exc, None), timeout=0.1)
                    break
                except queue.Full:
                    continue

    def take(self, count: int) -> tuple[torch.Tensor, torch.Tensor | None]:
        src_parts: list[torch.Tensor] = []
        mask_parts: list[torch.Tensor] = []
        need = count
        if self._src_left is not None and self._src_left.shape[0] > 0:
            n = min(need, int(self._src_left.shape[0]))
            src_parts.append(self._src_left[:n])
            self._src_left = self._src_left[n:] if n < self._src_left.shape[0] else None
            if self._mask_left is not None:
                mask_parts.append(self._mask_left[:n])
                self._mask_left = self._mask_left[n:] if n < self._mask_left.shape[0] else None
            need -= n
        while need > 0:
            kind, a, b = self._q.get()
            if kind == "err":
                raise a
            if kind == "eof":
                if src_parts:
                    src_parts.append(src_parts[-1][-1:].expand(need, -1, -1, -1).contiguous())
                    if mask_parts:
                        mask_parts.append(mask_parts[-1][-1:].expand(need, -1, -1).contiguous())
                else:
                    raise EOFError("Prefetch reader hit EOF before reading any frames")
                break
            got = int(a.shape[0])
            n = min(need, got)
            src_parts.append(a[:n])
            if n < got:
                self._src_left = a[n:]
            if b is not None:
                mask_parts.append(b[:n])
                if n < got:
                    self._mask_left = b[n:]
            need -= n
        src_out = src_parts[0] if len(src_parts) == 1 else torch.cat(src_parts, dim=0)
        mask_out = (
            (mask_parts[0] if len(mask_parts) == 1 else torch.cat(mask_parts, dim=0))
            if self._mask_reader is not None
            else None
        )
        return src_out, mask_out

    def close(self) -> None:
        self._stop.set()
        while True:
            try:
                self._q.get_nowait()
            except queue.Empty:
                break
        self._thread.join(timeout=2.0)


class _PipeWriter:
    """1-thread bounded writer to ffmpeg stdin pipe."""

    def __init__(self, stream, qsize: int = 2) -> None:
        self._stream = stream
        self._q: queue.Queue = queue.Queue(maxsize=max(1, int(qsize)))
        self.broken_pipe = False
        self.error: BaseException | None = None
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        try:
            while True:
                arr = self._q.get()
                if arr is None:
                    break
                try:
                    self._stream.write(memoryview(arr))
                except BrokenPipeError:
                    self.broken_pipe = True
                    break
        except BaseException as exc:
            self.error = exc

    def write(self, arr: np.ndarray) -> bool:
        if self.broken_pipe:
            return False
        if self.error is not None:
            raise self.error
        while True:
            if self.broken_pipe:
                return False
            if self.error is not None:
                raise self.error
            try:
                self._q.put(arr, timeout=0.1)
                return True
            except queue.Full:
                continue

    def close(self) -> None:
        while not self.broken_pipe and self.error is None:
            try:
                self._q.put(None, timeout=0.1)
                break
            except queue.Full:
                continue
        self._thread.join()
        if self.error is not None:
            raise self.error

import comfy.model_management
import comfy.utils
import folder_paths
import numpy as np
import torch
import torch.nn.functional as F
from comfy_api.latest import io, ui

if __package__:
    from ._ffmpeg import (
        FfmpegFrameReader,
        _encode_audio_f32le,
        bt709_color_tags,
        bt709_input_args,
        bt709_output_vf_args,
        bt709_yuv_input_args,
        check_interrupted,
        encoder_yuv_pix_fmt,
        expand_filename_prefix,
        find_ffmpeg,
        mux_audio_and_metadata,
        rgb_to_yuv_bytes,
        video_encoder_args,
        wait_process_cancellable,
        write_ffmetadata_file,
        write_metadata_png,
    )
    from ._mask_cache import file_size_safe, format_bytes_short, format_duration_short, preview_with_status
else:
    from _ffmpeg import (
        FfmpegFrameReader,
        _encode_audio_f32le,
        bt709_color_tags,
        bt709_input_args,
        bt709_output_vf_args,
        bt709_yuv_input_args,
        check_interrupted,
        encoder_yuv_pix_fmt,
        expand_filename_prefix,
        find_ffmpeg,
        mux_audio_and_metadata,
        rgb_to_yuv_bytes,
        video_encoder_args,
        wait_process_cancellable,
        write_ffmetadata_file,
        write_metadata_png,
    )
    from _mask_cache import file_size_safe, format_bytes_short, format_duration_short, preview_with_status


@contextlib.contextmanager
def _decode_context(decode_fp16_accum: bool = True):
    matmul = torch.backends.cuda.matmul
    has_fp16_attr = hasattr(matmul, "allow_fp16_accumulation")
    prev_fp16 = getattr(matmul, "allow_fp16_accumulation", None)
    try:
        if decode_fp16_accum and has_fp16_attr:
            matmul.allow_fp16_accumulation = True
        yield
    finally:
        if has_fp16_attr:
            matmul.allow_fp16_accumulation = prev_fp16


def _unwrap_video_latent(samples: dict) -> torch.Tensor:
    """Extract the video latent tensor from a ComfyUI LATENT dict (unbinding AV NestedTensor)."""
    latent = samples["samples"]
    if getattr(latent, "is_nested", False):
        latent = latent.unbind()[0]
    return latent


def iter_vae_decode_blocks(
    vae,
    latent: torch.Tensor,
    *,
    decode_fp16_accum: bool = True,
) -> Iterator[torch.Tensor]:
    """Stream finalized float32 pixel blocks [F, H, W, 3] in [0, 1] without full-clip buffering."""
    check_interrupted()
    if hasattr(vae, "throw_exception_if_invalid"):
        vae.throw_exception_if_invalid()

    device = getattr(vae, "device", torch.device("cpu"))
    vae_dtype = getattr(vae, "vae_dtype", torch.float32)
    cuda_ctx_fn = getattr(comfy.model_management, "cuda_device_context", None)
    cuda_ctx = cuda_ctx_fn(device) if cuda_ctx_fn is not None else contextlib.nullcontext()
    pause_fn = getattr(getattr(comfy, "model_prefetch", None), "pause_malloc_graph", None)
    load_models_fn = getattr(comfy.model_management, "load_models_gpu", None)

    with cuda_ctx:
        if hasattr(vae, "memory_used_decode") and hasattr(vae, "patcher"):
            memory_used = vae.memory_used_decode(latent.shape, vae_dtype)
            if load_models_fn is not None:
                pause_ctx = pause_fn() if pause_fn is not None else contextlib.nullcontext()
                with pause_ctx:
                    load_models_fn(
                        [vae.patcher],
                        memory_required=memory_used,
                        force_full_load=getattr(vae, "disable_offload", False),
                    )

        fsm = getattr(vae, "first_stage_model", None)
        is_minimax = (
            fsm is not None
            and hasattr(fsm, "latents_mean")
            and hasattr(fsm, "latents_std")
            and (getattr(fsm, "noncausal", False) or hasattr(fsm, "decode_temporal"))
        )

        with _decode_context(decode_fp16_accum):
            if not is_minimax:
                decoded = vae.decode(latent)
                if decoded.ndim == 5:
                    decoded = decoded.reshape(-1, decoded.shape[-3], decoded.shape[-2], decoded.shape[-1])
                for start in range(0, decoded.shape[0], 16):
                    check_interrupted()
                    yield decoded[start : start + 16].float()
                return

            for b in range(latent.shape[0]):
                check_interrupted()
                z = latent[b : b + 1].to(device=device, dtype=vae_dtype)
                z = z * fsm.latents_std.view(1, -1, 1, 1, 1).to(z) + fsm.latents_mean.view(1, -1, 1, 1, 1).to(z)

                if getattr(fsm, "noncausal", False):
                    still = z.shape[2] == 1
                    if still:
                        z = z.repeat(1, 1, fsm.decoder.block, 1, 1)
                    for _f0, part in fsm.decoder.iter_decode(fsm.post_quant_conv(z)):
                        check_interrupted()
                        if still:
                            px = fsm._finalize_pixels(part[:, :, :1])
                            yield px[0].permute(1, 2, 3, 0).contiguous()
                            break
                        px = fsm._finalize_pixels(part)
                        yield px[0].permute(1, 2, 3, 0).contiguous()
                    continue

                if z.shape[2] == 1:
                    if getattr(fsm, "still_frame", None) is not None:
                        dec = fsm._adaptive_decode(z, slice(fsm.still_frame, fsm.still_frame + 1))
                    else:
                        first = slice(fsm.frame_pre_padding, fsm.frame_pre_padding + 1)
                        dec = fsm._adaptive_decode(z.repeat(1, 1, fsm.tokens_chunk_size, 1, 1), first)
                    px = fsm._finalize_pixels(dec)
                    yield px[0].permute(1, 2, 3, 0).contiguous()
                    continue

                total_frames = fsm.decode_output_shape(z.shape)[2]
                chunk_dec = fsm.tokens_chunk_size * fsm.vae_ratio_t
                split_count = int(fsm.token_drop > 0) + 1
                pad_tokens, num_chunks = fsm._decode_temporal_chunks(z.shape[2])
                if pad_tokens > 0:
                    z = torch.cat([z, z[:, :, -1:, :, :].repeat(1, 1, pad_tokens, 1, 1)], dim=2)

                emitted = 0
                dec_overlap = None

                def _emit(part: torch.Tensor) -> torch.Tensor | None:
                    nonlocal emitted
                    if part.shape[2] <= 0 or emitted >= total_frames:
                        return None
                    px = fsm._finalize_pixels(part)
                    keep = min(px.shape[2], total_frames - emitted)
                    if keep <= 0:
                        return None
                    emitted += keep
                    return px[0, :, :keep].permute(1, 2, 3, 0).contiguous()

                for i in range(num_chunks):
                    check_interrupted()
                    t_start_idx = i * fsm.tokens_chunk_size
                    t_end_idx = t_start_idx + fsm.tokens_chunk_size + fsm.token_overlap
                    clip_z = z[:, :, t_start_idx:t_end_idx, :, :]
                    clip_dec = fsm._adaptive_decode(clip_z, slice(None))

                    clip_dec_chunk = None
                    for j in range(split_count):
                        f_start_idx = j * chunk_dec
                        f_end_idx = min(f_start_idx + chunk_dec, clip_dec.shape[2])
                        clip_dec_chunk = clip_dec[:, :, f_start_idx:f_end_idx, :, :]
                        clip_dec_chunk = clip_dec_chunk[:, :, fsm.frame_pre_padding :, :, :]

                        if j == 0:
                            if dec_overlap is not None:
                                clip_dec_chunk = fsm.blend(
                                    dec_overlap, clip_dec_chunk, fsm.frame_overlap, dim=-3
                                )
                                dec_overlap = None
                            block = _emit(clip_dec_chunk)
                            if block is not None:
                                yield block
                        else:
                            dec_overlap = clip_dec_chunk.contiguous()

                    if i == num_chunks - 1 and dec_overlap is not None:
                        block = _emit(dec_overlap)
                        if block is not None:
                            yield block
                        dec_overlap = None

                    del clip_dec, clip_z, clip_dec_chunk


def _slice_pad_frames(tensor: torch.Tensor, f0: int, f1: int, count: int) -> torch.Tensor:
    if tensor.shape[0] == 0:
        raise ValueError("Cannot slice from an empty tensor")
    chunk = tensor[f0 : min(f1, int(tensor.shape[0]))]
    if chunk.shape[0] == 0:
        return tensor[-1:].expand(count, *tensor.shape[1:])
    if chunk.shape[0] < count:
        pad = chunk[-1:].expand(count - chunk.shape[0], *chunk.shape[1:])
        return torch.cat([chunk, pad], dim=0)
    return chunk


def _estimate_decode_frames(vae, latent: torch.Tensor, orig_frames: int) -> int:
    if orig_frames > 0:
        return int(orig_frames)
    batch = max(1, int(latent.shape[0]))
    t = int(latent.shape[2])
    if t <= 1:
        return batch
    fsm = getattr(vae, "first_stage_model", None)
    if fsm is not None and hasattr(fsm, "decode_output_shape"):
        try:
            return max(1, int(fsm.decode_output_shape(latent.shape)[2]) * batch)
        except Exception:
            pass
    upscale = getattr(vae, "upscale_ratio", None)
    if isinstance(upscale, (tuple, list)) and upscale and callable(upscale[0]):
        try:
            return max(1, int(upscale[0](t)) * batch)
        except Exception:
            pass
    return max(1, batch * t * 4)


def match_color_unmasked(
    block: torch.Tensor,
    src: torch.Tensor,
    mask: torch.Tensor,
    strength: float = 1.0,
    unmasked_thresh: float = 0.05,
) -> torch.Tensor:
    """Match generated block's per-channel mean/std to src using only unmasked pixels."""
    if strength <= 0.0:
        return block
    blk = block.float()
    ref = src.float()
    h, w = int(blk.shape[1]), int(blk.shape[2])
    min_px = max(16, int(0.01 * h * w))

    unmasked = (mask < unmasked_thresh).unsqueeze(-1)
    n_unmasked = unmasked.sum(dim=(1, 2), keepdim=True)
    valid = n_unmasked >= min_px

    w_mask = unmasked.float()
    denom = n_unmasked.clamp(min=1.0)
    src_mean = (ref * w_mask).sum(dim=(1, 2), keepdim=True) / denom
    blk_mean = (blk * w_mask).sum(dim=(1, 2), keepdim=True) / denom
    src_std = ((((ref - src_mean) ** 2) * w_mask).sum(dim=(1, 2), keepdim=True) / denom).sqrt()
    blk_std = ((((blk - blk_mean) ** 2) * w_mask).sum(dim=(1, 2), keepdim=True) / denom).sqrt()

    scale = torch.where(
        blk_std > 1e-4,
        (src_std / blk_std.clamp(min=1e-4)).clamp(0.5, 2.0),
        torch.ones_like(blk_std),
    )
    matched = ((blk - blk_mean) * scale + src_mean).clamp(0.0, 1.0)
    if strength < 1.0:
        matched = blk + float(strength) * (matched - blk)
    return torch.where(valid, matched, blk)


def vit16_seam_lift_torch(
    images: torch.Tensor,
    patch: int = 16,
    radius: int = 6,
    tau: float = 0.055,
    passes: int = 2,
    seam_smooth: float = 0.25,
) -> torch.Tensor:
    """Edge-preserving ViT-16 unpatchify seam lifter for MiniMax H3 Video VAE output [F, H, W, C]."""
    if images.ndim != 4 or images.shape[1] < patch * 2 or images.shape[2] < patch * 2:
        return images
    p = int(patch)
    r = max(1, min(p // 2, int(radius)))
    inv_tau2 = 1.0 / max(1e-8, float(tau) ** 2)
    x = images.to(torch.float32).clone()
    ramp = [1.0 - d / float(r) for d in range(r)]
    smooth_w = float(seam_smooth)

    def _lift_w(arr: torch.Tensor) -> None:
        w = int(arr.shape[2])
        n_b = (w - 2) // p
        if n_b <= 0:
            return
        last_b = n_b * p
        pl2 = arr[:, :, p - 2 : last_b - 1 : p, :]
        pl1 = arr[:, :, p - 1 : last_b : p, :]
        pr1 = arr[:, :, p : last_b + 1 : p, :]
        pr2 = arr[:, :, p + 1 : last_b + 2 : p, :]
        step = pr1 - pl1
        excess = step - 0.5 * ((pl1 - pl2) + (pr2 - pr1))
        gate = torch.exp(-step.abs().amax(dim=-1, keepdim=True).square() * inv_tau2)
        corr = 0.5 * gate * excess
        for d, weight in enumerate(ramp):
            arr[:, :, p - 1 - d : last_b - d : p, :].add_(corr, alpha=weight)
            arr[:, :, p + d : last_b + d + 1 : p, :].sub_(corr, alpha=weight)
        if smooth_w > 0.0:
            sl = 0.25 * pl2 + 0.50 * pl1 + 0.25 * pr1
            sr = 0.25 * pl1 + 0.50 * pr1 + 0.25 * pr2
            alpha = smooth_w * gate
            dl = alpha * (sl - pl1)
            dr = alpha * (sr - pr1)
            pl1.add_(dl)
            pr1.add_(dr)

    x_t = x.transpose(1, 2)
    for _ in range(max(1, int(passes))):
        _lift_w(x)
        _lift_w(x_t)
    return x.clamp_(0.0, 1.0).to(images.dtype)


def stream_decode_composite_save(
    vae,
    samples,
    out_path: str,
    fps: float,
    codec: str = "h265-10bit",
    crf: int = 20,
    orig_frames: int = 0,
    source_video: torch.Tensor | None = None,
    mask: torch.Tensor | None = None,
    audio: dict | None = None,
    prompt: dict | None = None,
    extra_pnginfo: dict | None = None,
    save_metadata: bool = True,
    color_match: bool = True,
    color_match_strength: float = 1.0,
    use_gpu_codec: bool = True,
    decode_fp16_accum: bool = True,
    source_video_path: str | None = None,
    skip_first_frames: int = 0,
    anti_brick: bool = True,
    mask_path: str | None = None,
) -> tuple[str, int]:
    """Stream VAE decode blocks, optionally composite over source_video/source_video_path, and encode/mux MP4."""
    if codec not in ("h265-10bit", "h264-8bit"):
        raise ValueError(f"Unsupported codec: {codec!r}")

    latent = _unwrap_video_latent(samples)
    use_src_path = bool(source_video_path and str(source_video_path).strip())
    use_mask_path = bool(mask_path and str(mask_path).strip())
    if use_mask_path and not os.path.isfile(str(mask_path)):
        if mask is not None:
            logger.warning(
                "MaskPrepFast .rmk file missing (%s); falling back to in-memory mask tensor",
                mask_path,
            )
            use_mask_path = False
        else:
            raise FileNotFoundError(
                f"MaskPrepFast .rmk file not found: {mask_path}. Re-run MaskPrepFast or wire the mask tensor input."
            )

    if not use_mask_path and mask is not None:
        if mask.ndim == 4:
            mask = mask[..., 0] if mask.shape[-1] in (1, 3, 4) else mask[:, 0]
        elif mask.ndim == 2:
            mask = mask.unsqueeze(0)
        elif mask.ndim != 3:
            raise ValueError(f"Expected 2D, 3D, or 4D mask tensor, got {mask.ndim}D")

    if not use_src_path and source_video is not None:
        if source_video.ndim == 3:
            source_video = source_video.unsqueeze(0)
        elif source_video.ndim != 4:
            raise ValueError(f"Expected 3D or 4D source_video tensor, got {source_video.ndim}D")

    out_dir = os.path.dirname(os.path.abspath(out_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    has_audio = _encode_audio_f32le(audio) is not None
    single_pass = not has_audio
    tmp_mp4 = f"{out_path}.raw.tmp.mp4"
    meta_path: str | None = (
        write_ffmetadata_file(prompt, extra_pnginfo)
        if single_pass and save_metadata and (prompt or extra_pnginfo)
        else None
    )
    est_frames = _estimate_decode_frames(vae, latent, orig_frames)
    pbar = comfy.utils.ProgressBar(est_frames)

    proc: subprocess.Popen[bytes] | None = None
    src_reader: FfmpegFrameReader | None = None
    mask_reader = None
    prefetch: _PrefetchSrcMask | None = None
    pipe_writer: _PipeWriter | None = None
    stderr_file = tempfile.TemporaryFile()
    written = 0
    first_frame_u8: np.ndarray | None = None
    broken_pipe = False
    sub_chunk = 4
    yuv_fmt: str | None = None

    t_total0 = time.perf_counter()
    t_dec = t_src = t_comp = t_enc = t_mux = 0.0
    out_w = out_h = 0
    try:
        with torch.no_grad():
            block_iter = iter_vae_decode_blocks(vae, latent, decode_fp16_accum=decode_fp16_accum)
            while True:
                t0 = time.perf_counter()
                try:
                    block = next(block_iter)
                except StopIteration:
                    break
                t_dec += time.perf_counter() - t0
                check_interrupted()
                if orig_frames > 0 and written >= orig_frames:
                    break
                if orig_frames > 0 and written + block.shape[0] > orig_frames:
                    block = block[: orig_frames - written]
                if block.shape[0] == 0:
                    continue

                n_blk, h, w = int(block.shape[0]), int(block.shape[1]), int(block.shape[2])
                out_w, out_h = w, h
                do_composite = (use_mask_path or mask is not None) and (use_src_path or source_video is not None)

                if do_composite and use_mask_path and mask_reader is None:
                    if __package__:
                        from .mask_nodes import RawMaskReader
                    else:
                        from mask_nodes import RawMaskReader
                    mask_reader = RawMaskReader(str(mask_path))

                if do_composite and use_src_path and src_reader is None:
                    src_reader = FfmpegFrameReader(
                        str(source_video_path),
                        w,
                        h,
                        fps=fps,
                        skip_first_frames=skip_first_frames,
                        frame_load_cap=orig_frames if orig_frames > 0 else 0,
                    )
                    prefetch = _PrefetchSrcMask(src_reader, mask_reader, orig_frames, batch=sub_chunk, qsize=2)

                if proc is None:
                    pix_fmt, codec_args = video_encoder_args(codec, crf, w, h, use_gpu=use_gpu_codec)
                    yuv_fmt = encoder_yuv_pix_fmt(codec_args) if (w % 2 == 0 and h % 2 == 0) else None
                    if yuv_fmt is not None:
                        in_args = bt709_yuv_input_args(w, h, fps, yuv_fmt)
                        out_color_args = bt709_color_tags()
                    else:
                        in_args = bt709_input_args(w, h, fps, pix_fmt)
                        out_color_args = bt709_output_vf_args()
                    cmd = [find_ffmpeg(), *in_args]
                    if single_pass and meta_path is not None:
                        cmd.extend(["-f", "ffmetadata", "-i", meta_path, "-map", "0:v", "-map_metadata", "1"])
                    cmd.extend([*out_color_args, *codec_args])
                    if single_pass:
                        cmd.extend([
                            "-movflags",
                            "+faststart+use_metadata_tags" if meta_path is not None else "+faststart",
                        ])
                    cmd.extend(["-y", str(out_path) if single_pass else tmp_mp4])
                    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=stderr_file)
                    assert proc.stdin is not None
                    pipe_writer = _PipeWriter(proc.stdin, qsize=2)

                # Sub-chunk 4 frames at a time to bound color_match/composite VRAM and CPU staging peak.
                for s in range(0, n_blk, sub_chunk):
                    check_interrupted()
                    e = min(s + sub_chunk, n_blk)
                    cnt = e - s
                    f0, f1 = written + s, written + e
                    blk_sub = block[s:e]
                    if anti_brick:
                        t_c0 = time.perf_counter()
                        blk_sub = vit16_seam_lift_torch(blk_sub)
                        t_comp += time.perf_counter() - t_c0

                    if do_composite:
                        t_s0 = time.perf_counter()
                        if prefetch is not None:
                            src_u8, m_pref = prefetch.take(cnt)
                            src = src_u8.to(device=blk_sub.device, dtype=torch.float32).div_(255.0)
                            if m_pref is not None:
                                m = m_pref.to(device=blk_sub.device, dtype=torch.float32)
                            else:
                                assert mask is not None
                                m = _slice_pad_frames(mask, f0, f1, cnt).to(device=blk_sub.device, dtype=torch.float32)
                        else:
                            if src_reader is not None:
                                src = src_reader.read_chunk_u8(cnt).to(device=blk_sub.device, dtype=torch.float32).div_(255.0)
                            else:
                                assert source_video is not None
                                src = _slice_pad_frames(source_video, f0, f1, cnt)[..., :3].to(
                                    device=blk_sub.device, dtype=torch.float32
                                )
                                if src.shape[-1] == 1:
                                    src = src.expand(-1, -1, -1, 3)
                                if (int(src.shape[1]), int(src.shape[2])) != (h, w):
                                    src = F.interpolate(
                                        src.movedim(-1, 1), size=(h, w), mode="bilinear", align_corners=False
                                    ).movedim(1, -1)

                            if mask_reader is not None:
                                m = mask_reader.read_chunk(cnt).to(device=blk_sub.device, dtype=torch.float32)
                            else:
                                assert mask is not None
                                m = _slice_pad_frames(mask, f0, f1, cnt).to(device=blk_sub.device, dtype=torch.float32)
                        t_src += time.perf_counter() - t_s0

                        t_c0 = time.perf_counter()
                        if (int(m.shape[1]), int(m.shape[2])) != (h, w):
                            m = F.interpolate(
                                m.unsqueeze(1), size=(h, w), mode="bilinear", align_corners=False
                            ).squeeze(1)

                        m_clamped = m.clamp_(0.0, 1.0)
                        blk_f = blk_sub.float()
                        if color_match and color_match_strength > 0.0:
                            blk_f = match_color_unmasked(blk_f, src, m_clamped, strength=color_match_strength)
                        blk_sub = src + m_clamped.unsqueeze(-1) * (blk_f - src)
                        t_comp += time.perf_counter() - t_c0

                    t_e0 = time.perf_counter()
                    clamped = blk_sub.clamp(0.0, 1.0)
                    if save_metadata and first_frame_u8 is None:
                        first_frame_u8 = (clamped[0] * 255.0).round().to(torch.uint8).cpu().numpy()

                    if yuv_fmt is not None:
                        arr = rgb_to_yuv_bytes(clamped, yuv_fmt)
                    elif codec == "h265-10bit":
                        arr = clamped.mul_(65535.0).round_().to(torch.uint16).cpu().numpy().astype("<u2", copy=False)
                    else:
                        arr = clamped.mul_(255.0).round_().to(torch.uint8).cpu().numpy()
                    if not arr.flags.c_contiguous:
                        arr = np.ascontiguousarray(arr)

                    assert pipe_writer is not None
                    if not pipe_writer.write(arr):
                        broken_pipe = True
                        break
                    t_enc += time.perf_counter() - t_e0

                if broken_pipe:
                    break
                written += n_blk
                pbar.update_absolute(written, total=max(est_frames, written))

        if proc is None or written == 0:
            raise RuntimeError("No frames decoded from latent")

        t_e0 = time.perf_counter()
        if pipe_writer is not None:
            pipe_writer.close()
            if pipe_writer.broken_pipe:
                broken_pipe = True
            pipe_writer = None
        if proc.stdin is not None and not proc.stdin.closed:
            proc.stdin.close()
        rc = wait_process_cancellable(proc)
        t_enc += time.perf_counter() - t_e0
        stderr_file.seek(0)
        stderr_data = stderr_file.read()
        if broken_pipe or rc != 0:
            err = stderr_data.decode(errors="replace").strip()
            raise RuntimeError(f"ffmpeg stream encode failed ({rc}): {err}")

        t_m0 = time.perf_counter()
        if not single_pass:
            mux_audio_and_metadata(
                tmp_mp4,
                out_path,
                audio,
                written / float(fps),
                prompt if save_metadata else None,
                extra_pnginfo if save_metadata else None,
            )
        if save_metadata and (prompt or extra_pnginfo) and first_frame_u8 is not None:
            png_path = os.path.splitext(out_path)[0] + ".png"
            write_metadata_png(first_frame_u8, png_path, prompt, extra_pnginfo)
        t_mux = time.perf_counter() - t_m0
        logger.info(
            "[MiniMaxH3StreamDecodeSave] %df %dx%d %s total=%.2fs (dec=%.2fs src=%.2fs comp=%.2fs enc=%.2fs mux=%.2fs)",
            written, out_w, out_h, codec, time.perf_counter() - t_total0, t_dec, t_src, t_comp, t_enc, t_mux,
        )
        pbar.update_absolute(written, total=written)
        return str(out_path), written
    except BaseException:
        if single_pass and os.path.exists(out_path):
            try:
                os.unlink(out_path)
            except OSError:
                pass
        raise
    finally:
        if prefetch is not None:
            prefetch.close()
        if pipe_writer is not None:
            pipe_writer._q.put_nowait(None) if not pipe_writer._q.full() else None
        if src_reader is not None:
            src_reader.close()
        if mask_reader is not None:
            mask_reader.close()
        if proc is not None and proc.poll() is None:
            if proc.stdin is not None and not proc.stdin.closed:
                try:
                    proc.stdin.close()
                except OSError:
                    pass
            proc.kill()
            proc.wait()
        stderr_file.close()
        if meta_path is not None and os.path.exists(meta_path):
            os.unlink(meta_path)
        if os.path.exists(tmp_mp4):
            os.unlink(tmp_mp4)


class MiniMaxH3StreamDecodeSave(io.ComfyNode):
    """Stream-decode MiniMax H3 video latents, composite inpaint mask, and save MP4."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MiniMaxH3StreamDecodeSave",
            display_name="MiniMax H3 Stream Decode & Save",
            category="video/minimax",
            is_output_node=True,
            inputs=[
                io.Latent.Input("samples", tooltip="Generated video latent to decode."),
                io.Vae.Input("vae", tooltip="Video VAE used to decode frames."),
                io.Float.Input(
                    "fps",
                    default=24.0,
                    min=0.1,
                    max=240.0,
                    step=0.1,
                    tooltip="Playback frame rate of the output video.",
                ),
                io.String.Input(
                    "filename_prefix",
                    default="minimax-%date:MMdd%",
                    tooltip="Name prefix for the saved MP4 file.",
                ),
                io.Combo.Input(
                    "codec",
                    options=["h265-10bit", "h264-8bit"],
                    default="h265-10bit",
                    tooltip="Video format. h265-10bit keeps smoother gradients; h264-8bit plays everywhere.",
                ),
                io.Int.Input(
                    "crf",
                    default=20,
                    min=0,
                    max=51,
                    tooltip="Video quality (lower = sharper, larger file; 18-20 is high quality).",
                ),
                io.Boolean.Input(
                    "save_output",
                    default=True,
                    tooltip="Save to the output folder instead of the temporary preview folder.",
                ),
                io.Image.Input(
                    "source_video",
                    optional=True,
                    tooltip="Optional original video frames to blend unmasked areas back in. Prefer source_video_path to save RAM.",
                ),
                io.Mask.Input(
                    "mask",
                    optional=True,
                    tooltip="Optional edit mask tensor for blending generated pixels over the original video. Prefer mask_path to save RAM.",
                ),
                io.Audio.Input("audio", optional=True, tooltip="Optional soundtrack to add to the saved MP4."),
                io.String.Input(
                    "source_video_path",
                    force_input=True,
                    optional=True,
                    tooltip="Stream original video frames from disk while blending to save RAM.",
                ),
                io.String.Input(
                    "mask_path",
                    force_input=True,
                    optional=True,
                    tooltip="Stream the prepared mask from a Prep Mask (Fast) disk file instead of keeping it in RAM.",
                ),
                io.Boolean.Input(
                    "save_metadata",
                    default=True,
                    advanced=True,
                    tooltip="Embed workflow metadata in the MP4 and a sidecar PNG.",
                ),
                io.Int.Input(
                    "orig_frames",
                    default=0,
                    min=0,
                    max=100000,
                    optional=True,
                    advanced=True,
                    tooltip="Trim output to this many frames to drop padding (0 = keep all).",
                ),
                io.Int.Input(
                    "skip_first_frames",
                    default=0,
                    min=0,
                    max=100000,
                    optional=True,
                    advanced=True,
                    tooltip="Match Load Video (Fast) skip_first_frames when streaming from source_video_path.",
                ),
                io.Boolean.Input(
                    "color_match",
                    default=True,
                    optional=True,
                    advanced=True,
                    tooltip="Match brightness and color to the original video using unmasked background pixels.",
                ),
                io.Float.Input(
                    "color_match_strength",
                    default=1.0,
                    min=0.0,
                    max=1.0,
                    step=0.05,
                    optional=True,
                    advanced=True,
                    tooltip="How strongly to apply color matching (0 = off, 1 = full match).",
                ),
                io.Boolean.Input(
                    "anti_brick",
                    default=True,
                    optional=True,
                    advanced=True,
                    tooltip="Soften faint 16-pixel grid seams on fast motion before blending and encoding.",
                ),
                io.Boolean.Input(
                    "use_gpu_codec",
                    default=True,
                    optional=True,
                    advanced=True,
                    tooltip="Use NVIDIA hardware encoding when available; falls back to CPU automatically.",
                ),
                io.Boolean.Input(
                    "decode_fp16_accum",
                    default=True,
                    optional=True,
                    advanced=True,
                    tooltip="Speed up video decoding with faster half-precision math. Turn off if you see color banding or flicker.",
                ),
            ],
            hidden=[io.Hidden.prompt, io.Hidden.extra_pnginfo],
            outputs=[io.String.Output(display_name="video_path", tooltip="Path to the saved MP4 video.")],
        )

    @classmethod
    def execute(
        cls,
        samples: dict,
        vae,
        fps: float = 24.0,
        filename_prefix: str = "minimax-%date:MMdd%",
        codec: str = "h265-10bit",
        crf: int = 20,
        save_metadata: bool = True,
        save_output: bool = True,
        orig_frames: int = 0,
        source_video: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
        audio: dict | None = None,
        color_match: bool = True,
        color_match_strength: float = 1.0,
        use_gpu_codec: bool = True,
        decode_fp16_accum: bool = True,
        source_video_path: str | None = None,
        skip_first_frames: int = 0,
        anti_brick: bool = True,
        mask_path: str | None = None,
    ) -> io.NodeOutput:
        t0 = time.perf_counter()
        latent = _unwrap_video_latent(samples)
        upscale = getattr(vae, "upscale_ratio", 16)
        if isinstance(upscale, (tuple, list)):
            scale_h = upscale[-2] if isinstance(upscale[-2], int) else 16
            scale_w = upscale[-1] if isinstance(upscale[-1], int) else 16
        elif isinstance(upscale, int):
            scale_h = scale_w = upscale
        else:
            scale_h = scale_w = 16
        h = int(latent.shape[-2]) * scale_h
        w = int(latent.shape[-1]) * scale_w

        folder_type = io.FolderType.output if save_output else io.FolderType.temp
        base_dir = folder_paths.get_output_directory() if save_output else folder_paths.get_temp_directory()
        prefix = expand_filename_prefix(filename_prefix or "minimax-%date:MMdd%")
        full_output_folder, filename, counter, subfolder, _ = folder_paths.get_save_image_path(
            prefix, base_dir, w, h
        )
        file = f"{filename}_{counter:05}_.mp4"
        out_path = os.path.join(full_output_folder, file)

        hidden = getattr(cls, "hidden", None)
        prompt = getattr(hidden, "prompt", None) if hidden is not None else None
        extra_pnginfo = getattr(hidden, "extra_pnginfo", None) if hidden is not None else None

        out_path, _written = stream_decode_composite_save(
            vae=vae,
            samples=samples,
            out_path=out_path,
            fps=fps,
            codec=codec,
            crf=crf,
            orig_frames=orig_frames,
            source_video=source_video,
            mask=mask,
            audio=audio,
            prompt=prompt,
            extra_pnginfo=extra_pnginfo,
            save_metadata=save_metadata,
            color_match=color_match,
            color_match_strength=color_match_strength,
            use_gpu_codec=use_gpu_codec,
            decode_fp16_accum=decode_fp16_accum,
            source_video_path=source_video_path,
            skip_first_frames=skip_first_frames,
            anti_brick=anti_brick,
            mask_path=mask_path,
        )
        dur = format_duration_short(time.perf_counter() - t0)
        sz = format_bytes_short(file_size_safe(out_path))
        pv = preview_with_status(
            ui.PreviewVideo([ui.SavedResult(file, subfolder, folder_type)]),
            f"{w}\u00d7{h} \u2022 {_written}f \u2022 {codec} \u2022 {sz} \u2022 {dur}",
            "ok",
        )
        return io.NodeOutput(out_path, ui=pv)
