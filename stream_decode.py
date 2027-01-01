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
        _PipeWriter,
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
    from ._flow_composite import (
        StreamingFlowWindow,
        blend_linear_light,
        fast_guided_mask,
        pull_push_boundary_offset,
        scaled_guided_radius,
    )
else:
    from _ffmpeg import (
        FfmpegFrameReader,
        _PipeWriter,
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
    from _flow_composite import (
        StreamingFlowWindow,
        blend_linear_light,
        fast_guided_mask,
        pull_push_boundary_offset,
        scaled_guided_radius,
    )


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


def _gaussian_kernel_1d(radius: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    r = max(1, int(radius))
    sigma = max(0.8, 0.3 * ((2 * r + 1 - 1) * 0.5 - 1) + 0.8)
    coords = torch.arange(-r, r + 1, device=device, dtype=torch.float32)
    k = torch.exp(-0.5 * (coords / sigma) ** 2)
    k = (k / k.sum()).to(dtype=dtype)
    return k


def _blur_rgb(x_bhwc: torch.Tensor, radius: int) -> torch.Tensor:
    """Separable Gaussian blur on [B, H, W, C] float tensor using reflect padding."""
    r = int(radius)
    if r <= 0:
        return x_bhwc
    _, h, w, c = x_bhwc.shape
    eff_r = min(r, max(0, min(h, w) - 1))
    if eff_r <= 0:
        return x_bhwc
    k = _gaussian_kernel_1d(eff_r, x_bhwc.device, x_bhwc.dtype)
    kh = k.view(1, 1, 1, -1).expand(c, 1, 1, -1)
    kv = k.view(1, 1, -1, 1).expand(c, 1, -1, 1)
    t = x_bhwc.movedim(-1, 1)
    t = F.pad(t, (eff_r, eff_r, eff_r, eff_r), mode="reflect")
    t = F.conv2d(t, kh, groups=c)
    t = F.conv2d(t, kv, groups=c)
    return t.movedim(1, -1)


def blend_2band_laplacian(
    src: torch.Tensor,
    blk: torch.Tensor,
    mask: torch.Tensor,
    band_radius: int = 16,
    hf_sharpness: float = 4.0,
) -> torch.Tensor:
    """2-band seam blend: wide feather on low-freq tone/lighting, tight transition on high-freq texture."""
    m = mask.clamp(0.0, 1.0)
    src_f = src.float()
    blk_f = blk.float()
    src_low = _blur_rgb(src_f, band_radius)
    blk_low = _blur_rgb(blk_f, band_radius)
    src_high = src_f - src_low
    blk_high = blk_f - blk_low
    m_low = m.unsqueeze(-1)
    m_high = ((m - 0.5) * float(hf_sharpness) + 0.5).clamp(0.0, 1.0).unsqueeze(-1)
    low = src_low + m_low * (blk_low - src_low)
    high = src_high + m_high * (blk_high - src_high)
    return (low + high).clamp(0.0, 1.0)


def match_color_unmasked(
    block: torch.Tensor,
    src: torch.Tensor,
    mask: torch.Tensor,
    strength: float = 1.0,
    unmasked_thresh: float = 0.05,
    *,
    local_ring: bool = False,
    ring_radius: int = 48,
    ema_state: dict[str, torch.Tensor] | None = None,
    ema_alpha: float = 0.25,
) -> torch.Tensor:
    """Match generated block's per-channel mean/std to src using unmasked (or seam-ring) pixels."""
    if strength <= 0.0:
        return block
    blk = block.float()
    ref = src.float()
    h, w = int(blk.shape[1]), int(blk.shape[2])
    min_px = max(16, int(0.01 * h * w))

    base_unmasked = mask < unmasked_thresh
    if local_ring and ring_radius > 0:
        # Downsample 4x for fast wide ring dilation around the mask seam.
        ds = 4
        dh, dw = max(1, h // ds), max(1, w // ds)
        m_small = F.adaptive_max_pool2d((mask >= unmasked_thresh).float().unsqueeze(1), (dh, dw))
        r_small = max(1, (int(ring_radius) + ds - 1) // ds)
        dil_small = F.max_pool2d(m_small, kernel_size=2 * r_small + 1, stride=1, padding=r_small)
        dil = F.interpolate(dil_small, size=(h, w), mode="nearest").squeeze(1) > 0.5
        ring = dil & base_unmasked
        ring_cnt = ring.sum(dim=(1, 2), keepdim=True)
        use_ring = ring_cnt >= min_px
        unmasked = torch.where(use_ring, ring, base_unmasked).unsqueeze(-1)
    else:
        unmasked = base_unmasked.unsqueeze(-1)

    n_unmasked = unmasked.sum(dim=(1, 2), keepdim=True)
    valid = n_unmasked >= min_px

    w_mask = unmasked.float()
    denom = n_unmasked.clamp(min=1.0)
    src_mean = (ref * w_mask).sum(dim=(1, 2), keepdim=True) / denom
    blk_mean = (blk * w_mask).sum(dim=(1, 2), keepdim=True) / denom
    src_std = ((((ref - src_mean) ** 2) * w_mask).sum(dim=(1, 2), keepdim=True) / denom).sqrt()
    blk_std = ((((blk - blk_mean) ** 2) * w_mask).sum(dim=(1, 2), keepdim=True) / denom).sqrt()

    raw_scale = torch.where(
        blk_std > 1e-4,
        (src_std / blk_std.clamp(min=1e-4)).clamp(0.5, 2.0),
        torch.ones_like(blk_std),
    )
    raw_bias = src_mean - blk_mean * raw_scale

    if ema_state is not None:
        a = max(0.01, min(1.0, float(ema_alpha)))
        s_list = []
        b_list = []
        prev_s = ema_state.get("scale")
        prev_b = ema_state.get("bias")
        for i in range(int(blk.shape[0])):
            vi = bool(valid[i].item())
            si = raw_scale[i : i + 1]
            bi = raw_bias[i : i + 1]
            if prev_s is None or prev_b is None:
                if vi:
                    prev_s = si.clone()
                    prev_b = bi.clone()
                else:
                    s_list.append(torch.ones_like(si))
                    b_list.append(torch.zeros_like(bi))
                    continue
            elif vi:
                prev_s = (1.0 - a) * prev_s + a * si
                prev_b = (1.0 - a) * prev_b + a * bi
            s_list.append(prev_s)
            b_list.append(prev_b)
        if prev_s is not None and prev_b is not None:
            ema_state["scale"] = prev_s.detach()
            ema_state["bias"] = prev_b.detach()
        scale = torch.cat(s_list, dim=0)
        bias = torch.cat(b_list, dim=0)
        matched = (blk * scale + bias).clamp(0.0, 1.0)
        has_state = prev_s is not None
        if strength < 1.0:
            matched = blk + float(strength) * (matched - blk)
        return matched if has_state else blk

    matched = (blk * raw_scale + raw_bias).clamp(0.0, 1.0)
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
            if last_b + d < w:
                arr[:, :, p + d : last_b + d + 1 : p, :].sub_(corr, alpha=weight)
            elif n_b > 1:
                arr[:, :, p + d : last_b - p + d + 1 : p, :].sub_(corr[:, :, :-1, :], alpha=weight)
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


def vit_seam_lift_v2_torch(
    images: torch.Tensor,
    mask: torch.Tensor | None = None,
    deadzone: float = 1.08,
    full_excess_16: float = 1.35,
    excess_span_32: float = 0.14,
    radius16: int = 6,
    tau16: float = 0.055,
    passes16: int = 2,
    seam_smooth: float = 0.25,
    radius32: int = 8,
    tau32: float = 0.09,
    passes32: int = 2,
    min_active_boundary_px: int = 256,
) -> torch.Tensor:
    """Adaptive per-frame excess-gated, mask-scoped ViT-16 + DiT-32 seam lifter for [F, H, W, C]."""
    if images.ndim != 4 or images.shape[0] == 0 or images.shape[1] < 32 or images.shape[2] < 32 or images.shape[3] < 3:
        return images

    img_f = images if images.dtype == torch.float32 else images.to(torch.float32)
    y_f32 = 0.299 * img_f[..., 0] + 0.587 * img_f[..., 1] + 0.114 * img_f[..., 2]
    m_f32 = mask.to(device=images.device, dtype=torch.float32) if mask is not None else None
    m_t = m_f32.transpose(1, 2) if m_f32 is not None else None

    d0 = float(deadzone)
    span16 = max(1e-4, float(full_excess_16) - d0)
    span32 = max(1e-4, float(excess_span_32))
    min_px16 = float(min_active_boundary_px)
    min_px32 = float(min_active_boundary_px // 2)

    def _masked_mean(vals: torch.Tensor, m_sub: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        cnt = m_sub.sum(dim=(1, 2))
        mean = (vals * m_sub).sum(dim=(1, 2)) / cnt.clamp_min(1.0)
        return mean, cnt

    def _axis_gates(y_arr: torch.Tensor, m_arr: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        w = int(y_arr.shape[2])
        dy = (y_arr[:, :, 1:] - y_arr[:, :, :-1]).abs()
        int_cols = (torch.arange(1, w, device=y_arr.device) % 16) != 0
        dy_b16_all = dy[:, :, 15::16]
        dy_b16_odd = dy[:, :, 15::32]
        dy_b32 = dy[:, :, 31::32]
        dy_int = dy[:, :, int_cols]
        has_b32 = dy_b32.shape[2] > 0

        if m_arr is not None:
            m_pair = (torch.minimum(m_arr[:, :, :-1], m_arr[:, :, 1:]) > 0.5).to(y_arr.dtype)
            mean_b16_all, cnt_b16_all = _masked_mean(dy_b16_all, m_pair[:, :, 15::16])
            mean_b16_odd, _ = _masked_mean(dy_b16_odd, m_pair[:, :, 15::32])
            mean_int, cnt_int = _masked_mean(dy_int, m_pair[:, :, int_cols])
            if has_b32:
                mean_b32, cnt_b32 = _masked_mean(dy_b32, m_pair[:, :, 31::32])
            else:
                mean_b32 = torch.zeros_like(mean_int)
                cnt_b32 = torch.zeros_like(cnt_int)
        else:
            mean_b16_all = dy_b16_all.mean(dim=(1, 2))
            mean_b16_odd = dy_b16_odd.mean(dim=(1, 2))
            mean_int = dy_int.mean(dim=(1, 2))
            mean_b32 = dy_b32.mean(dim=(1, 2)) if has_b32 else torch.zeros_like(mean_int)

        denom = mean_int.clamp_min(1e-4)
        r16_all = mean_b16_all / denom
        r16_odd = mean_b16_odd / denom
        r32 = (mean_b32 / denom) if has_b32 else torch.zeros_like(denom)

        s16 = ((r16_all - d0) / span16).clamp(0.0, 1.0)
        s32 = ((r32 - torch.maximum(r16_odd, torch.full_like(r16_odd, d0))) / span32).clamp(0.0, 1.0)

        if m_arr is not None:
            active16 = (cnt_b16_all >= min_px16) & (cnt_int > 0)
            active32 = active16 & (cnt_b32 >= min_px32)
            zeros = torch.zeros_like(s16)
            s16 = torch.where(active16, s16, zeros)
            s32 = torch.where(active32, s32, zeros)

        return s16.view(-1, 1, 1, 1), s32.view(-1, 1, 1, 1)

    s16_x, s32_x = _axis_gates(y_f32, m_f32)
    s16_y, s32_y = _axis_gates(y_f32.transpose(1, 2), m_t)
    s16_x_max, s32_x_max, s16_y_max, s32_y_max = (
        torch.stack([s16_x.max(), s32_x.max(), s16_y.max(), s32_y.max()]).tolist()
    )
    if max(s16_x_max, s32_x_max, s16_y_max, s32_y_max) == 0.0:
        return images

    x = img_f.clone()
    x_t = x.transpose(1, 2)

    r16 = max(1, min(8, int(radius16)))
    ramp16 = [1.0 - d / float(r16) for d in range(r16)]
    inv_tau16_2 = 1.0 / max(1e-8, float(tau16) ** 2)
    smooth_w = float(seam_smooth)

    def _lift16_w(arr: torch.Tensor, s16: torch.Tensor, m_arr: torch.Tensor | None, is_pass2: bool) -> None:
        w = int(arr.shape[2])
        n_b = (w - 2) // 16
        if n_b <= 0:
            return
        s16_eff = s16 * (s16 >= 0.5).to(arr.dtype) if is_pass2 else s16
        last_b = n_b * 16
        pl2 = arr[:, :, 14 : last_b - 1 : 16, :]
        pl1 = arr[:, :, 15 : last_b : 16, :]
        pr1 = arr[:, :, 16 : last_b + 1 : 16, :]
        pr2 = arr[:, :, 17 : last_b + 2 : 16, :]
        step = pr1 - pl1
        excess = step - 0.5 * ((pl1 - pl2) + (pr2 - pr1))
        gate = torch.exp(-step.abs().amax(dim=-1, keepdim=True).square() * inv_tau16_2)
        corr = 0.5 * s16_eff * gate * excess
        seam_active: torch.Tensor | None = None
        if m_arr is not None:
            seam_active = (
                torch.maximum(m_arr[:, :, 15:last_b:16], m_arr[:, :, 16 : last_b + 1 : 16]) > 0.05
            ).unsqueeze(-1).to(arr.dtype)
            corr = corr * seam_active
        for d, weight in enumerate(ramp16):
            arr[:, :, 15 - d : last_b - d : 16, :].add_(corr, alpha=weight)
            if last_b + d < w:
                arr[:, :, 16 + d : last_b + d + 1 : 16, :].sub_(corr, alpha=weight)
            elif n_b > 1:
                arr[:, :, 16 + d : last_b - 16 + d + 1 : 16, :].sub_(corr[:, :, :-1, :], alpha=weight)
        if smooth_w > 0.0:
            sl = 0.25 * pl2 + 0.50 * pl1 + 0.25 * pr1
            sr = 0.25 * pl1 + 0.50 * pr1 + 0.25 * pr2
            alpha = smooth_w * s16_eff * (s16 >= 0.25).to(arr.dtype) * gate
            if seam_active is not None:
                alpha = alpha * seam_active
            pl1.add_(alpha * (sl - pl1))
            pr1.add_(alpha * (sr - pr1))

    for p_idx in range(max(0, int(passes16))):
        is_p2 = p_idx > 0
        if s16_x_max > 0.0:
            _lift16_w(x, s16_x, m_f32, is_pass2=is_p2)
        if s16_y_max > 0.0:
            _lift16_w(x_t, s16_y, m_t, is_pass2=is_p2)

    # Pass B: wide-stencil 32px DiT seam lift (known ceiling: tau32=0.09 clips extreme steps >0.10;
    # upgrade path is secondary HEVC beta/tC flatness gate).
    r32 = max(1, min(16, int(radius32)))
    ramp32 = [1.0 - d / float(r32) for d in range(r32)]
    inv_tau32_2 = 1.0 / max(1e-8, float(tau32) ** 2)

    def _lift32_w(arr: torch.Tensor, s32: torch.Tensor, m_arr: torch.Tensor | None) -> None:
        w = int(arr.shape[2])
        n_b = (w - 5) // 32
        if n_b <= 0:
            return
        last_b = n_b * 32
        slope_l = (arr[:, :, 30 : last_b - 1 : 32, :] - arr[:, :, 27 : last_b - 4 : 32, :]) / 3.0
        slope_r = (arr[:, :, 36 : last_b + 5 : 32, :] - arr[:, :, 33 : last_b + 2 : 32, :]) / 3.0
        expected = 0.5 * (slope_l + slope_r)
        avg_l2 = 0.5 * (arr[:, :, 30 : last_b - 1 : 32, :] + arr[:, :, 31 : last_b : 32, :])
        avg_r2 = 0.5 * (arr[:, :, 32 : last_b + 1 : 32, :] + arr[:, :, 33 : last_b + 2 : 32, :])
        step_wide = avg_r2 - avg_l2
        excess = step_wide - 2.0 * expected
        gate = torch.exp(-step_wide.abs().amax(dim=-1, keepdim=True).square() * inv_tau32_2)
        corr = 0.5 * s32 * gate * excess
        if m_arr is not None:
            seam_active_32 = (
                torch.maximum(m_arr[:, :, 31:last_b:32], m_arr[:, :, 32 : last_b + 1 : 32]) > 0.05
            ).unsqueeze(-1).to(arr.dtype)
            corr = corr * seam_active_32
        for d, weight in enumerate(ramp32):
            arr[:, :, 31 - d : last_b - d : 32, :].add_(corr, alpha=weight)
            if last_b + d < w:
                arr[:, :, 32 + d : last_b + d + 1 : 32, :].sub_(corr, alpha=weight)
            elif n_b > 1:
                arr[:, :, 32 + d : last_b - 32 + d + 1 : 32, :].sub_(corr[:, :, :-1, :], alpha=weight)

    # Pass B: re-measure 32px seams POST-Pass-A so residual 32px grid isn't masked by raw p=16 energy.
    if passes32 > 0 and passes16 > 0 and (s16_x_max > 0.0 or s16_y_max > 0.0):
        y_post = 0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]
        _, s32_x = _axis_gates(y_post, m_f32)
        _, s32_y = _axis_gates(y_post.transpose(1, 2), m_t)
        s32_x_max, s32_y_max = torch.stack([s32_x.max(), s32_y.max()]).tolist()

    for _ in range(max(0, int(passes32))):
        if s32_x_max > 0.0:
            _lift32_w(x, s32_x, m_f32)
        if s32_y_max > 0.0:
            _lift32_w(x_t, s32_y, m_t)

    if m_f32 is not None:
        x = torch.where((m_f32 > 0.05).unsqueeze(-1), x, img_f)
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
    color_match_mode: str = "local_ring",
    blend_mode: str = "laplacian_2band",
    blend_band_radius: int = 32,
    blend_hf_sharpness: float = 4.0,
    anti_brick_mode: str = "v2_adaptive",
) -> tuple[str, int]:
    """Stream VAE decode blocks, optionally composite over source_video/source_video_path, and encode/mux MP4."""
    if codec not in ("h265-10bit", "h264-8bit"):
        raise ValueError(f"Unsupported codec: {codec!r}")
    if color_match_mode not in ("global", "local_ring", "pull_push"):
        raise ValueError(f"Unsupported color_match_mode: {color_match_mode!r}")
    if blend_mode not in ("linear", "laplacian_2band", "flow_guided_linear_light"):
        raise ValueError(f"Unsupported blend_mode: {blend_mode!r}")
    if anti_brick_mode not in ("v2_adaptive", "v1"):
        raise ValueError(f"Unsupported anti_brick_mode: {anti_brick_mode!r}")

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
    has_audio = bool(audio and audio.get("waveform") is not None and audio["waveform"].numel() > 0)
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
    decoded = 0
    written = 0
    first_frame_u8: np.ndarray | None = None
    broken_pipe = False
    sub_chunk = 4
    yuv_fmt: str | None = None
    color_ema_state: dict[str, torch.Tensor] | None = {} if color_match_mode == "local_ring" else None
    do_composite = (use_mask_path or mask is not None) and (use_src_path or source_video is not None)
    use_flow = do_composite and blend_mode == "flow_guided_linear_light"
    flow_window: StreamingFlowWindow | None = None

    t_total0 = time.perf_counter()
    t_dec = t_src = t_comp = t_enc = t_mux = 0.0
    out_w = out_h = 0

    def _apply_anti_brick(blk: torch.Tensor, m_ab: torch.Tensor | None) -> torch.Tensor:
        if anti_brick_mode == "v1":
            return vit16_seam_lift_torch(blk)
        return vit_seam_lift_v2_torch(blk, mask=m_ab)

    def _write_frames(out_blk: torch.Tensor) -> bool:
        nonlocal first_frame_u8, written, t_enc
        t_e0 = time.perf_counter()
        clamped = out_blk.clamp(0.0, 1.0)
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
        ok = pipe_writer.write(arr)
        t_enc += time.perf_counter() - t_e0
        if ok:
            written += int(out_blk.shape[0])
        return ok

    def _composite_and_write(gen_hwc: torch.Tensor, src_hwc: torch.Tensor, m_hw: torch.Tensor) -> bool:
        nonlocal t_comp
        t_c0 = time.perf_counter()
        gen_f = gen_hwc.float()
        src_f = src_hwc.float()
        m_c = m_hw.float().clamp(0.0, 1.0)
        if blend_mode == "flow_guided_linear_light":
            gh, gw = int(gen_f.shape[1]), int(gen_f.shape[2])
            gen_nchw = gen_f.movedim(-1, 1)
            src_nchw = src_f.movedim(-1, 1)
            m_g = fast_guided_mask(src_nchw, m_c.unsqueeze(1), radius=scaled_guided_radius(gh, gw))
            if color_match and color_match_strength > 0.0:
                if color_match_mode == "pull_push":
                    gen_nchw = pull_push_boundary_offset(
                        src_nchw, gen_nchw, m_g, strength=color_match_strength
                    )
                else:
                    gen_nchw = match_color_unmasked(
                        gen_nchw.movedim(1, -1),
                        src_f,
                        m_g.squeeze(1),
                        strength=color_match_strength,
                        local_ring=(color_match_mode == "local_ring"),
                        ema_state=color_ema_state,
                    ).movedim(-1, 1)
            out_hwc = blend_linear_light(src_nchw, gen_nchw, m_g).movedim(1, -1)
        else:
            if color_match and color_match_strength > 0.0:
                if color_match_mode == "pull_push":
                    gen_f = pull_push_boundary_offset(
                        src_f.movedim(-1, 1),
                        gen_f.movedim(-1, 1),
                        m_c.unsqueeze(1),
                        strength=color_match_strength,
                    ).movedim(1, -1)
                else:
                    gen_f = match_color_unmasked(
                        gen_f,
                        src_f,
                        m_c,
                        strength=color_match_strength,
                        local_ring=(color_match_mode == "local_ring"),
                        ema_state=color_ema_state,
                    )
            if blend_mode == "laplacian_2band":
                out_hwc = blend_2band_laplacian(
                    src_f,
                    gen_f,
                    m_c,
                    band_radius=blend_band_radius,
                    hf_sharpness=blend_hf_sharpness,
                )
            else:
                out_hwc = src_f + m_c.unsqueeze(-1) * (gen_f - src_f)
        t_comp += time.perf_counter() - t_c0
        return _write_frames(out_hwc)

    try:
        with torch.no_grad():
            with contextlib.closing(
                iter_vae_decode_blocks(vae, latent, decode_fp16_accum=decode_fp16_accum)
            ) as block_iter:
                while True:
                    if orig_frames > 0 and decoded >= orig_frames:
                        break
                    t0 = time.perf_counter()
                    try:
                        block = next(block_iter)
                    except StopIteration:
                        break
                    t_dec += time.perf_counter() - t0
                    check_interrupted()
                    if orig_frames > 0 and decoded + block.shape[0] > orig_frames:
                        block = block[: orig_frames - decoded]
                    if block.shape[0] == 0:
                        continue

                    n_blk, h, w = int(block.shape[0]), int(block.shape[1]), int(block.shape[2])
                    out_w, out_h = w, h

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
                        f0, f1 = decoded + s, decoded + e
                        blk_sub = block[s:e]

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

                            if (int(m.shape[1]), int(m.shape[2])) != (h, w):
                                m = F.interpolate(
                                    m.unsqueeze(1), size=(h, w), mode="bilinear", align_corners=False
                                ).squeeze(1)

                            m_clamped = m.clamp(0.0, 1.0)
                            if anti_brick:
                                t_c0 = time.perf_counter()
                                blk_sub = _apply_anti_brick(blk_sub, m_clamped)
                                t_comp += time.perf_counter() - t_c0
                            if use_flow:
                                if flow_window is None:
                                    flow_window = StreamingFlowWindow()
                                t_c0 = time.perf_counter()
                                ready = flow_window.push(blk_sub.float(), src, m_clamped)
                                t_comp += time.perf_counter() - t_c0
                                if ready is not None and not _composite_and_write(*ready):
                                    broken_pipe = True
                                    break
                            elif not _composite_and_write(blk_sub, src, m_clamped):
                                broken_pipe = True
                                break
                        else:
                            if anti_brick:
                                t_c0 = time.perf_counter()
                                blk_sub = _apply_anti_brick(blk_sub, None)
                                t_comp += time.perf_counter() - t_c0
                            if not _write_frames(blk_sub):
                                broken_pipe = True
                                break

                    if broken_pipe:
                        break
                    decoded += n_blk
                    pbar.update_absolute(written, total=max(est_frames, written))

            if not broken_pipe and flow_window is not None:
                t_c0 = time.perf_counter()
                tail = flow_window.flush()
                t_comp += time.perf_counter() - t_c0
                if tail is not None:
                    if not _composite_and_write(*tail):
                        broken_pipe = True
                    else:
                        pbar.update_absolute(written, total=max(est_frames, written))

        if proc is None or (written == 0 and not broken_pipe):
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
            try:
                write_metadata_png(first_frame_u8, png_path, prompt, extra_pnginfo)
            except OSError as exc:
                logger.warning("[MiniMaxH3StreamDecodeSave] Failed to write sidecar metadata PNG %s: %s", png_path, exc)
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
        if flow_window is not None:
            flow_window.clear()
        if proc is not None and proc.poll() is None:
            proc.kill()
        if pipe_writer is not None:
            pipe_writer.abort()
        if src_reader is not None and src_reader._proc.poll() is None:
            src_reader._proc.kill()
        if prefetch is not None:
            prefetch.close()
        if src_reader is not None:
            src_reader.close()
        if mask_reader is not None:
            mask_reader.close()
        if proc is not None:
            if proc.stdin is not None and not proc.stdin.closed:
                try:
                    proc.stdin.close()
                except OSError:
                    pass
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
            category="shini/video",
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
                    advanced=True,
                    tooltip="Video format. h265-10bit keeps smoother gradients; h264-8bit plays everywhere.",
                ),
                io.Int.Input(
                    "crf",
                    default=18,
                    min=0,
                    max=51,
                    advanced=True,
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
                    tooltip="Soften faint 16px/32px grid seams on fast motion before blending and encoding (mode set by anti_brick_mode).",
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
                io.Combo.Input(
                    "color_match_mode",
                    options=["global", "local_ring", "pull_push"],
                    default="pull_push",
                    optional=True,
                    advanced=True,
                    tooltip="global matches whole unmasked background; local_ring matches a ring outside the seam; pull_push interpolates a smooth 2D boundary offset from unmasked pixels.",
                ),
                io.Combo.Input(
                    "blend_mode",
                    options=["linear", "laplacian_2band", "flow_guided_linear_light"],
                    default="flow_guided_linear_light",
                    optional=True,
                    advanced=True,
                    tooltip="linear cross-fade, laplacian_2band (wide tone + crisp texture), or flow_guided_linear_light (streaming 5-frame GPU flow mask + multiplicative Y_low deflicker + guided linear-light blend).",
                ),
                io.Int.Input(
                    "blend_band_radius",
                    default=32,
                    min=2,
                    max=64,
                    optional=True,
                    advanced=True,
                    tooltip="Gaussian split radius in pixels for laplacian_2band blending.",
                ),
                io.Float.Input(
                    "blend_hf_sharpness",
                    default=4.0,
                    min=1.0,
                    max=16.0,
                    step=0.5,
                    optional=True,
                    advanced=True,
                    tooltip="How tightly laplacian_2band switches high-frequency detail across the mask midpoint (higher = less ghosting).",
                ),
                io.Combo.Input(
                    "anti_brick_mode",
                    options=["v2_adaptive", "v1"],
                    default="v2_adaptive",
                    optional=True,
                    advanced=True,
                    tooltip="v2_adaptive gates 16px+32px seam lifting per frame and scopes to the edit mask (zero-copy on clean frames); v1 applies the unconditional 16px lifter.",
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
        crf: int = 18,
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
        color_match_mode: str = "pull_push",
        blend_mode: str = "flow_guided_linear_light",
        blend_band_radius: int = 32,
        blend_hf_sharpness: float = 4.0,
        anti_brick_mode: str = "v2_adaptive",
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
            color_match_mode=color_match_mode,
            blend_mode=blend_mode,
            blend_band_radius=blend_band_radius,
            blend_hf_sharpness=blend_hf_sharpness,
            anti_brick_mode=anti_brick_mode,
        )
        dur = format_duration_short(time.perf_counter() - t0)
        sz = format_bytes_short(file_size_safe(out_path))
        pv = preview_with_status(
            ui.PreviewVideo([ui.SavedResult(file, subfolder, folder_type)]),
            f"{w}\u00d7{h} \u2022 {_written}f \u2022 {codec} \u2022 {sz} \u2022 {dur}",
            "ok",
        )
        return io.NodeOutput(out_path, ui=pv)
