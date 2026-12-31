"""Single-channel mask preparation and chunked GPU mask preview nodes."""

from __future__ import annotations

import atexit
import functools
import itertools
import logging
import os
import re
import struct
import subprocess
import tempfile
import threading
import time
import weakref
from concurrent.futures import ThreadPoolExecutor, as_completed

import comfy.model_management
import comfy.utils
import cv2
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
        is_mask_stub,
        make_mask_stub,
        probe_video,
        rgb_to_yuv_bytes,
        video_encoder_args,
        wait_process_cancellable,
        write_ffmetadata_file,
        write_metadata_png,
    )
    from ._mask_cache import file_size_safe, format_bytes_short, format_duration_short, make_status_ui, preview_with_status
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
        is_mask_stub,
        make_mask_stub,
        probe_video,
        rgb_to_yuv_bytes,
        video_encoder_args,
        wait_process_cancellable,
        write_ffmetadata_file,
        write_metadata_png,
    )
    from _mask_cache import file_size_safe, format_bytes_short, format_duration_short, make_status_ui, preview_with_status


logger = logging.getLogger("MaskNodesFast")


def _to_3d_mask(mask_or_image: torch.Tensor) -> torch.Tensor:
    """Normalize a 2D/3D/4D mask or image tensor to 3D [N, H, W]."""
    if mask_or_image.ndim == 2:
        return mask_or_image.unsqueeze(0)
    if mask_or_image.ndim == 3:
        return mask_or_image
    if mask_or_image.ndim == 4:
        if mask_or_image.shape[1] in (1, 3, 4) and mask_or_image.shape[-1] not in (1, 3, 4):
            return mask_or_image[:, 0]
        return mask_or_image[..., 0]
    raise ValueError(f"Expected 2D, 3D, or 4D tensor, got {mask_or_image.ndim}D")


def _normalize_video(video: torch.Tensor) -> torch.Tensor:
    """Normalize a 3D [H, W, C] or 4D [N, H, W, C] video tensor to 4D."""
    if video.ndim == 3:
        return video.unsqueeze(0)
    if video.ndim == 4:
        return video
    raise ValueError(f"Expected 3D or 4D video tensor, got {video.ndim}D")


def _parse_rgb_color(color: str) -> tuple[float, float, float]:
    parts = [p for p in re.split(r"[,\s]+", color.strip("()[] ")) if p]
    if len(parts) != 3:
        raise ValueError(f"Expected 'R, G, B' color string, got {color!r}")
    vals = [max(0.0, min(255.0, float(p))) / 255.0 for p in parts]
    return vals[0], vals[1], vals[2]


def _make_diamond_kernel(radius: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    coords = torch.arange(-radius, radius + 1, device=device)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    size = radius * 2 + 1
    return (yy.abs() + xx.abs() <= radius).to(dtype).view(1, 1, size, size)


@functools.lru_cache(maxsize=64)
def _make_gaussian_1d_cached(blur: int, device_str: str) -> tuple[torch.Tensor, torch.Tensor]:
    ksize = blur * 2 + 1
    g = torch.tensor(cv2.getGaussianKernel(ksize, 0).reshape(-1), device=torch.device(device_str), dtype=torch.float32)
    return g.view(1, 1, 1, ksize), g.view(1, 1, ksize, 1)


def _make_gaussian_1d(blur: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    return _make_gaussian_1d_cached(int(blur), str(torch.device(device)))


def _gpu_dilate_blur_4d(x: torch.Tensor, radius: int, blur: int) -> torch.Tensor:
    """Grayscale octagonal dilation (exact 8-direction circle radius) + separable Gaussian blur on [M, 1, H, W]."""
    r = int(radius)
    b = int(blur)
    if r > 0:
        # Decompose into a box steps (L_inf) + b cross steps (L_1) with a = round(r * (sqrt(2) - 1))
        # so axis radius = a + b = r and 45-deg diagonal radius = (2a + b) / sqrt(2) ~= r.
        a = int(round(r * 0.41421356))
        c = r - a
        if a > 0:
            x = F.max_pool2d(x, kernel_size=a * 2 + 1, stride=1, padding=a)
        for _ in range(c):
            xp = F.pad(x, (1, 1, 1, 1), mode="replicate")
            m = torch.maximum(x, xp[:, :, :-2, 1:-1])
            torch.maximum(m, xp[:, :, 2:, 1:-1], out=m)
            torch.maximum(m, xp[:, :, 1:-1, :-2], out=m)
            torch.maximum(m, xp[:, :, 1:-1, 2:], out=m)
            x = m
        x = x.clamp_(0.0, 1.0)
    if b > 0:
        gh, gv = _make_gaussian_1d(b, x.device)
        xp = F.pad(x, (b, b, b, b), mode="reflect")
        x = F.conv2d(F.conv2d(xp, gh), gv)
    return x


def _build_protect_chunk(
    s: int,
    e: int,
    out_h: int,
    out_w: int,
    threshold: float,
    device: torch.device,
    *,
    skin_ext: torch.Tensor | None = None,
    prot_ext: torch.Tensor | None = None,
    prot2_ext: torch.Tensor | None = None,
    moved_ext: torch.Tensor | None = None,
    extra_override_ext: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build [e - s, out_h, out_w] bool protect mask for frames [s:e] directly on `device`."""
    p_chunk = torch.zeros((e - s, out_h, out_w), dtype=torch.bool, device=device)
    moved_bin = None
    if moved_ext is not None and int(moved_ext.shape[0]) > 0:
        idx = torch.arange(s, e, dtype=torch.long).clamp_(max=int(moved_ext.shape[0]) - 1)
        moved_bin = _align_chunk_float(moved_ext, idx, out_h, out_w, device) > threshold
    if skin_ext is not None and int(skin_ext.shape[0]) > 0:
        idx = torch.arange(s, e, dtype=torch.long).clamp_(max=int(skin_ext.shape[0]) - 1)
        skin_bin = _align_chunk_float(skin_ext, idx, out_h, out_w, device) > threshold
        if extra_override_ext is not None and int(extra_override_ext.shape[0]) > 0:
            eidx = torch.arange(s, e, dtype=torch.long).clamp_(max=int(extra_override_ext.shape[0]) - 1)
            extra_bin = _align_chunk_float(extra_override_ext, eidx, out_h, out_w, device) > threshold
            if moved_bin is not None:
                skin_bin &= ~(extra_bin & ~moved_bin)
            else:
                skin_bin &= ~extra_bin
        p_chunk |= skin_bin
    if moved_bin is not None:
        p_chunk |= moved_bin
    if prot_ext is not None and int(prot_ext.shape[0]) > 0:
        idx = torch.arange(s, e, dtype=torch.long).clamp_(max=int(prot_ext.shape[0]) - 1)
        p_chunk |= _align_chunk_float(prot_ext, idx, out_h, out_w, device) > threshold
    if prot2_ext is not None and int(prot2_ext.shape[0]) > 0:
        idx = torch.arange(s, e, dtype=torch.long).clamp_(max=int(prot2_ext.shape[0]) - 1)
        p_chunk |= _align_chunk_float(prot2_ext, idx, out_h, out_w, device) > threshold
    return p_chunk


def _prep_frame_cpu(
    frame: torch.Tensor,
    src_h: int,
    src_w: int,
    out_h: int,
    out_w: int,
    threshold: float,
    grow: int,
    blur: int,
    invert: bool,
    out_dst: torch.Tensor,
) -> None:
    f = np.ascontiguousarray(frame.detach().cpu().float().numpy(), dtype=np.float32)
    if (src_h, src_w) != (out_h, out_w):
        f = cv2.resize(f, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
    b = (f > threshold).astype(np.uint8)
    if grow > 0:
        f = (cv2.distanceTransform(1 - b, cv2.DIST_L1, 3) <= grow).astype(np.float32)
    elif grow < 0:
        f = (cv2.distanceTransform(b, cv2.DIST_L1, 3) > -grow).astype(np.float32)
    else:
        f = b.astype(np.float32)
    if blur > 0:
        blur_k = blur * 2 + 1
        f = cv2.GaussianBlur(f, (blur_k, blur_k), 0)
    if invert:
        f = 1.0 - f
    with torch.inference_mode():
        out_dst.copy_(torch.from_numpy(np.ascontiguousarray(f)))


def _slice_pre_chunk(
    src: torch.Tensor,
    s: int,
    e: int,
    src_h: int,
    src_w: int,
    extra_ext: torch.Tensor | None,
    prot: torch.Tensor | None,
    subtract_before: bool,
    device: torch.device,
    other_ext: torch.Tensor | None = None,
    threshold: float = 0.5,
) -> torch.Tensor:
    """Read src[s:e] on `device` with fused optional extra_mask union, Pass 1 protect subtract, and other_people_mask clamp."""
    has_extra = extra_ext is not None and int(extra_ext.shape[0]) > 0
    has_sub = prot is not None and subtract_before
    has_other = other_ext is not None and int(other_ext.shape[0]) > 0
    chunk = src[s:e].to(device=device, dtype=torch.float32)
    if (has_extra or has_sub or has_other) and chunk.data_ptr() == src[s:e].data_ptr():
        chunk = chunk.clone()
    if has_extra:
        assert extra_ext is not None
        idx = torch.arange(s, e, dtype=torch.long).clamp_(max=int(extra_ext.shape[0]) - 1)
        torch.maximum(chunk, _align_chunk_float(extra_ext, idx, src_h, src_w, device), out=chunk)
    if has_sub:
        assert prot is not None
        chunk.masked_fill_(prot[s:e].to(device=device), 0.0)
    if has_other:
        assert other_ext is not None
        oidx = torch.arange(s, e, dtype=torch.long).clamp_(max=int(other_ext.shape[0]) - 1)
        chunk.masked_fill_(_align_chunk_float(other_ext, oidx, src_h, src_w, device) > threshold, 0.0)
    return chunk


def _read_pre_chunk_with_tmax(
    src: torch.Tensor,
    s: int,
    e: int,
    copy_n: int,
    src_h: int,
    src_w: int,
    extra_ext: torch.Tensor | None,
    prot: torch.Tensor | None,
    subtract_before: bool,
    tmax_r: int,
    device: torch.device,
    other_ext: torch.Tensor | None = None,
    threshold: float = 0.5,
) -> torch.Tensor:
    """Read src[s:e] with fused union/subtract and optional sliding temporal max (no full clone)."""
    if tmax_r <= 0 or copy_n <= 1:
        return _slice_pre_chunk(
            src, s, e, src_h, src_w, extra_ext, prot, subtract_before, device,
            other_ext=other_ext, threshold=threshold,
        )
    ws = max(0, s - tmax_r)
    we = min(copy_n, e + tmax_r)
    win = _slice_pre_chunk(
        src, ws, we, src_h, src_w, extra_ext, prot, subtract_before, device,
        other_ext=other_ext, threshold=threshold,
    )
    chunk_len = e - s
    res = win[s - ws : e - ws].clone()
    for d in range(-tmax_r, tmax_r + 1):
        if d == 0:
            continue
        dst_s = max(0, ws - s - d)
        dst_e = min(chunk_len, we - s - d)
        if dst_s < dst_e:
            src_s = (s - ws) + dst_s + d
            src_e = (s - ws) + dst_e + d
            torch.maximum(res[dst_s:dst_e], win[src_s:src_e], out=res[dst_s:dst_e])
    return res


def _prep_mask_cpu(
    src: torch.Tensor,
    out: torch.Tensor,
    copy_n: int,
    src_h: int,
    src_w: int,
    out_h: int,
    out_w: int,
    threshold: float,
    grow: int,
    blur: int,
    invert: bool,
    pbar: comfy.utils.ProgressBar | None = None,
    *,
    extra_ext: torch.Tensor | None = None,
    prot: torch.Tensor | None = None,
    subtract_before: bool = False,
    tmax_r: int = 0,
    other_ext: torch.Tensor | None = None,
) -> None:
    check_interrupted()
    cpu = torch.device("cpu")
    if copy_n <= 1:
        chunk = _read_pre_chunk_with_tmax(
            src, 0, 1, copy_n, src_h, src_w, extra_ext, prot, subtract_before, tmax_r, cpu,
            other_ext=other_ext, threshold=threshold,
        )
        _prep_frame_cpu(chunk[0], src_h, src_w, out_h, out_w, threshold, grow, blur, invert, out[0])
        if pbar is not None:
            pbar.update_absolute(1, total=1)
        return
    workers = min(8, os.cpu_count() or 1, copy_n)
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for s in range(0, copy_n, 16):
            check_interrupted()
            e = min(s + 16, copy_n)
            chunk = _read_pre_chunk_with_tmax(
                src, s, e, copy_n, src_h, src_w, extra_ext, prot, subtract_before, tmax_r, cpu,
                other_ext=other_ext, threshold=threshold,
            )
            futures = [
                pool.submit(
                    _prep_frame_cpu,
                    chunk[i],
                    src_h,
                    src_w,
                    out_h,
                    out_w,
                    threshold,
                    grow,
                    blur,
                    invert,
                    out[s + i],
                )
                for i in range(e - s)
            ]
            try:
                for fut in as_completed(futures):
                    fut.result()
                    done += 1
                    check_interrupted()
                    if pbar is not None:
                        pbar.update_absolute(done, total=copy_n)
            except BaseException:
                for f in futures:
                    f.cancel()
                raise


class _TemporalMedianEmitter:
    """Streaming temporal median filter over [M, H, W] chunks with edge-replicated boundaries."""

    def __init__(self, radius: int, total_frames: int, emit_fn) -> None:
        self._r = max(1, int(radius))
        self._total = int(total_frames)
        self._emit_fn = emit_fn
        self._buf: list[torch.Tensor] = []
        self._in_pos = 0
        self._out_pos = 0

    def _median(self, frames: list[torch.Tensor]) -> torch.Tensor:
        if len(frames) == 3:
            a, b, c = frames
            return torch.maximum(torch.minimum(a, b), torch.minimum(torch.maximum(a, b), c))
        return torch.median(torch.stack(frames, dim=0), dim=0).values

    def _drain(self, flush: bool) -> None:
        r = self._r
        w = 2 * r + 1
        out_frames: list[torch.Tensor] = []
        while self._out_pos < self._total:
            if len(self._buf) < w and not flush:
                break
            if not self._buf:
                break
            if flush and len(self._buf) < w:
                # Pad right with the last real frame until window is full.
                last = self._buf[-1]
                win = self._buf + [last] * (w - len(self._buf))
            else:
                win = self._buf[:w]
            out_frames.append(self._median(win))
            self._buf.pop(0)
            self._out_pos += 1
        if out_frames:
            batch = torch.stack(out_frames, dim=0)
            start = self._out_pos - len(out_frames)
            self._emit_fn(start, batch)

    def push(self, chunk: torch.Tensor) -> None:
        n = int(chunk.shape[0])
        if n <= 0:
            return
        for i in range(n):
            f = chunk[i]
            if self._in_pos == 0:
                for _ in range(self._r):
                    self._buf.append(f)
            self._buf.append(f)
            self._in_pos += 1
        self._drain(flush=False)

    def flush(self) -> None:
        if self._in_pos > 0:
            self._drain(flush=True)


def _apply_temporal_median(src: torch.Tensor, window: int) -> None:
    """In-place sliding temporal median across frames [0:N] with edge-replicated boundaries."""
    n = int(src.shape[0])
    r = int(window) // 2
    if r <= 0 or n <= 1:
        return
    # Rolling ring avoids allocating a full [N, H, W] copy.
    def _write(s: int, batch: torch.Tensor) -> None:
        src[s : s + batch.shape[0]].copy_(batch)

    em = _TemporalMedianEmitter(r, n, _write)
    for i in range(n):
        em.push(src[i : i + 1].clone())
    em.flush()


def _prep_mask_cuda(
    src: torch.Tensor,
    out: torch.Tensor | None,
    copy_n: int,
    src_h: int,
    src_w: int,
    out_h: int,
    out_w: int,
    threshold: float,
    grow: int,
    blur: int,
    invert: bool,
    pbar: comfy.utils.ProgressBar | None = None,
    *,
    extra_ext: torch.Tensor | None = None,
    prot_inputs: dict[str, torch.Tensor | None] | None = None,
    subtract_before: bool = False,
    subtract_after: bool = False,
    tmax_r: int = 0,
    gate_ext: torch.Tensor | None = None,
    gate_grow: int = 0,
    gate_blur: int = 0,
    post_subtract_grow: int = 0,
    post_subtract_blur: int = 0,
    post_temporal_smooth: int = 0,
    other_ext: torch.Tensor | None = None,
    rmk_file=None,
    cov_out: list[float] | None = None,
) -> float:
    device = comfy.model_management.get_torch_device()
    frame_px = max(1, out_h * out_w)
    chunk = max(1, min(32, copy_n, 32_000_000 // frame_px))
    abs_grow = abs(grow)
    dk2 = _make_diamond_kernel(2, device, torch.float16) if abs_grow >= 2 else None
    dk1 = _make_diamond_kernel(1, device, torch.float16) if (abs_grow % 2) == 1 else None
    gh, gv = _make_gaussian_1d(blur, device) if blur > 0 else (None, None)

    has_prot = bool(prot_inputs) and (subtract_before or subtract_after)
    has_gate = gate_ext is not None and int(gate_ext.shape[0]) > 0
    has_other = other_ext is not None and int(other_ext.shape[0]) > 0
    has_post = post_subtract_grow > 0 or post_subtract_blur > 0
    ptmed_r = int(post_temporal_smooth) // 2 if post_temporal_smooth > 1 and copy_n > 1 else 0
    mask_sum_t = torch.zeros((), dtype=torch.int64, device=device)
    mask_px = 0
    last_u8_cpu: np.ndarray | None = None

    def _emit_batch(s_idx: int, tf3: torch.Tensor) -> None:
        nonlocal mask_sum_t, mask_px, last_u8_cpu
        e_idx = s_idx + int(tf3.shape[0])
        if cov_out is not None:
            cov_out.extend((tf3 > 0.5).float().mean(dim=(1, 2)).tolist())
        if out is not None:
            out[s_idx:e_idx].copy_(tf3)
        if rmk_file is not None:
            if cov_out is None:
                mask_sum_t += (tf3 > 0.5).sum()
                mask_px += int(tf3.numel())
            u8 = tf3.clamp(0.0, 1.0).mul_(255.0).round_().to(torch.uint8)
            u8_cpu = u8.cpu().contiguous().numpy()
            rmk_file.write(memoryview(u8_cpu))
            if e_idx == copy_n and u8_cpu.shape[0] > 0:
                last_u8_cpu = u8_cpu[-1].copy()

    emitter = _TemporalMedianEmitter(ptmed_r, copy_n, _emit_batch) if ptmed_r > 0 else None

    with torch.no_grad():
        for s in range(0, copy_n, chunk):
            check_interrupted()
            e = min(s + chunk, copy_n)
            ws = max(0, s - tmax_r) if (tmax_r > 0 and copy_n > 1) else s
            we = min(copy_n, e + tmax_r) if (tmax_r > 0 and copy_n > 1) else e

            prot_win: torch.Tensor | None = None
            if has_prot:
                assert prot_inputs is not None
                prot_win = _build_protect_chunk(
                    ws, we, src_h, src_w, threshold, device, **prot_inputs
                )

            # Read src[ws:we] on GPU with fused extra_mask union + Pass 1 protect subtract + pre-tmax other_people_mask clamp
            win = src[ws:we].to(device=device, dtype=torch.float32)
            if (extra_ext is not None or (prot_win is not None and subtract_before) or has_other) and win.data_ptr() == src[ws:we].data_ptr():
                win = win.clone()
            if extra_ext is not None and int(extra_ext.shape[0]) > 0:
                idx = torch.arange(ws, we, dtype=torch.long).clamp_(max=int(extra_ext.shape[0]) - 1)
                torch.maximum(win, _align_chunk_float(extra_ext, idx, src_h, src_w, device), out=win)
            if prot_win is not None and subtract_before:
                win.masked_fill_(prot_win, 0.0)
            if has_other:
                assert other_ext is not None
                ow_idx = torch.arange(ws, we, dtype=torch.long).clamp_(max=int(other_ext.shape[0]) - 1)
                win.masked_fill_(_align_chunk_float(other_ext, ow_idx, src_h, src_w, device) > threshold, 0.0)

            if tmax_r > 0 and copy_n > 1:
                chunk_len = e - s
                t_chunk = win[s - ws : e - ws].clone()
                for d in range(-tmax_r, tmax_r + 1):
                    if d == 0:
                        continue
                    dst_s = max(0, ws - s - d)
                    dst_e = min(chunk_len, we - s - d)
                    if dst_s < dst_e:
                        src_s = (s - ws) + dst_s + d
                        src_e = (s - ws) + dst_e + d
                        torch.maximum(t_chunk[dst_s:dst_e], win[src_s:src_e], out=t_chunk[dst_s:dst_e])
            else:
                t_chunk = win

            prot_chunk = prot_win[s - ws : e - ws] if (prot_win is not None and subtract_after) else None
            del win, prot_win

            t = t_chunk.unsqueeze(1)  # [M, 1, src_h, src_w]
            if (src_h, src_w) != (out_h, out_w):
                t = F.interpolate(t, size=(out_h, out_w), mode="bilinear", align_corners=False)
            b = t > threshold
            if grow != 0:
                if grow < 0:
                    b = ~b
                tf = b.to(torch.float16)
                rem = abs_grow
                if rem >= 2:
                    assert dk2 is not None
                    while rem >= 2:
                        tf = (F.conv2d(tf, dk2, padding=2) > 0.5).to(torch.float16)
                        rem -= 2
                if rem == 1:
                    assert dk1 is not None
                    tf = (F.conv2d(tf, dk1, padding=1) > 0.5).to(torch.float16)
                if grow < 0:
                    tf = 1.0 - tf
            else:
                tf = b

            if blur > 0:
                assert gh is not None and gv is not None
                tp = F.pad(tf.float(), (blur, blur, blur, blur), mode="reflect")
                tf = F.conv2d(F.conv2d(tp, gh), gv)

            if invert:
                tf = 1.0 - tf.float()
            elif tf.dtype != torch.float32:
                tf = tf.float()

            if has_gate:
                assert gate_ext is not None
                g_idx = torch.arange(s, e, dtype=torch.long).clamp_(max=int(gate_ext.shape[0]) - 1)
                g = _align_chunk_float(gate_ext, g_idx, out_h, out_w, device).unsqueeze(1)
                if gate_grow > 0 or gate_blur > 0:
                    g = _gpu_dilate_blur_4d(g, gate_grow, gate_blur)
                tf.mul_(g)
                del g

            if prot_chunk is not None:
                if (src_h, src_w) == (out_h, out_w):
                    p_up = prot_chunk.unsqueeze(1)
                else:
                    p_up = (
                        F.interpolate(
                            prot_chunk.float().unsqueeze(1), size=(out_h, out_w), mode="bilinear", align_corners=False
                        )
                        > 0.5
                    )
                tf.masked_fill_(p_up, 0.0)
                del p_up, prot_chunk

            if has_post:
                tf = _gpu_dilate_blur_4d(tf, post_subtract_grow, post_subtract_blur)

            if has_other:
                assert other_ext is not None
                o_idx = torch.arange(s, e, dtype=torch.long).clamp_(max=int(other_ext.shape[0]) - 1)
                o_bin = _align_chunk_float(other_ext, o_idx, out_h, out_w, device).unsqueeze(1) > threshold
                tf.masked_fill_(o_bin, 0.0)
                del o_bin

            tf3 = tf.squeeze(1)  # [M, out_h, out_w]
            if emitter is not None:
                emitter.push(tf3)
            else:
                _emit_batch(s, tf3)
            if pbar is not None:
                pbar.update_absolute(e, total=copy_n)
        if emitter is not None:
            emitter.flush()

    if rmk_file is not None and last_u8_cpu is not None and hasattr(rmk_file, "_last_u8"):
        rmk_file._last_u8 = last_u8_cpu
    if mask_px > 0:
        return float(mask_sum_t.item()) / mask_px * 100.0
    if cov_out:
        return sum(cov_out) / len(cov_out) * 100.0
    return -1.0


def _apply_temporal_max(src: torch.Tensor, window: int, *, inplace: bool = False) -> torch.Tensor:
    """Sliding temporal maximum across frames to fill brief mask dropouts."""
    n = int(src.shape[0])
    r = int(window) // 2
    if r <= 0 or n <= 1:
        return src
    if not inplace:
        res = src.clone()
        for offset in range(1, min(r + 1, n)):
            res[offset:] = torch.maximum(res[offset:], src[:-offset])
            res[:-offset] = torch.maximum(res[:-offset], src[offset:])
        return res

    # Rolling ring buffer of the previous r original frames (avoids full [N, H, W] clone).
    h, w = int(src.shape[1]), int(src.shape[2])
    eff_r = min(r, n - 1)
    hist = torch.empty((eff_r, h, w), dtype=src.dtype, device=src.device)
    cur = torch.empty((h, w), dtype=src.dtype, device=src.device)
    for t in range(n):
        cur.copy_(src[t])
        dst = src[t]
        for k in range(1, min(eff_r, t) + 1):
            torch.maximum(dst, hist[(t - k) % eff_r], out=dst)
        for k in range(1, min(eff_r, n - 1 - t) + 1):
            torch.maximum(dst, src[t + k], out=dst)
        hist[t % eff_r].copy_(cur)
    return src


def _align_chunk_float(
    ext: torch.Tensor,
    idx: torch.Tensor,
    out_h: int,
    out_w: int,
    device: torch.device,
) -> torch.Tensor:
    ext_h, ext_w = int(ext.shape[1]), int(ext.shape[2])
    chunk = ext[idx].to(device=device, dtype=torch.float32)
    if (ext_h, ext_w) != (out_h, out_w):
        chunk = F.interpolate(
            chunk.unsqueeze(1), size=(out_h, out_w), mode="bilinear", align_corners=False
        ).squeeze(1)
    return chunk


def _post_dilate_blur_frames(buf: torch.Tensor, copy_n: int, radius: int, blur: int = 0) -> None:
    """In-place elliptical grayscale dilation + optional Gaussian blur across buf[:copy_n]."""
    r = int(radius)
    b = int(blur)
    if (r <= 0 and b <= 0) or copy_n <= 0:
        return
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r * 2 + 1, r * 2 + 1)) if r > 0 else None
    blur_k = b * 2 + 1 if b > 0 else 0

    def _one(i: int) -> None:
        arr = np.ascontiguousarray(buf[i].detach().cpu().float().numpy(), dtype=np.float32)
        if k is not None:
            arr = np.clip(cv2.dilate(arr, k), 0.0, 1.0)
        if blur_k > 0:
            arr = cv2.GaussianBlur(arr, (blur_k, blur_k), 0)
        # Worker threads do not inherit the caller's torch.inference_mode() TLS state.
        with torch.inference_mode():
            buf[i].copy_(torch.from_numpy(np.ascontiguousarray(arr)))

    if copy_n <= 1:
        _one(0)
        return
    workers = min(8, os.cpu_count() or 1, copy_n)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_one, i) for i in range(copy_n)]
        for fut in as_completed(futures):
            fut.result()
            check_interrupted()


def _build_protect_mask(
    copy_n: int,
    out_h: int,
    out_w: int,
    threshold: float,
    *,
    skin_mask: torch.Tensor | None = None,
    protect_mask: torch.Tensor | None = None,
    protect_mask_2: torch.Tensor | None = None,
    apparel_moved_mask: torch.Tensor | None = None,
    extra_mask: torch.Tensor | None = None,
    extra_overrides_skin: bool = False,
) -> torch.Tensor:
    """Build combined [copy_n, out_h, out_w] bool protect mask in 16-frame chunks."""
    prot = torch.zeros((copy_n, out_h, out_w), dtype=torch.bool)
    cpu = torch.device("cpu")
    skin_ext = _to_3d_mask(skin_mask) if skin_mask is not None else None
    prot_ext = _to_3d_mask(protect_mask) if protect_mask is not None else None
    prot2_ext = _to_3d_mask(protect_mask_2) if protect_mask_2 is not None else None
    moved_ext = _to_3d_mask(apparel_moved_mask) if apparel_moved_mask is not None else None
    extra_ext = _to_3d_mask(extra_mask) if (extra_overrides_skin and extra_mask is not None) else None

    for s in range(0, copy_n, 16):
        e = min(s + 16, copy_n)
        p_chunk = prot[s:e]
        moved_bin = None
        if moved_ext is not None and int(moved_ext.shape[0]) > 0:
            idx = torch.arange(s, e, dtype=torch.long).clamp_(max=int(moved_ext.shape[0]) - 1)
            moved_bin = _align_chunk_float(moved_ext, idx, out_h, out_w, cpu) > threshold
        if skin_ext is not None and int(skin_ext.shape[0]) > 0:
            idx = torch.arange(s, e, dtype=torch.long).clamp_(max=int(skin_ext.shape[0]) - 1)
            skin_bin = _align_chunk_float(skin_ext, idx, out_h, out_w, cpu) > threshold
            if extra_ext is not None and int(extra_ext.shape[0]) > 0:
                eidx = torch.arange(s, e, dtype=torch.long).clamp_(max=int(extra_ext.shape[0]) - 1)
                extra_bin = _align_chunk_float(extra_ext, eidx, out_h, out_w, cpu) > threshold
                if moved_bin is not None:
                    skin_bin &= ~(extra_bin & ~moved_bin)
                else:
                    skin_bin &= ~extra_bin
            p_chunk |= skin_bin
        if moved_bin is not None:
            p_chunk |= moved_bin
        if prot_ext is not None and int(prot_ext.shape[0]) > 0:
            idx = torch.arange(s, e, dtype=torch.long).clamp_(max=int(prot_ext.shape[0]) - 1)
            p_chunk |= _align_chunk_float(prot_ext, idx, out_h, out_w, cpu) > threshold
        if prot2_ext is not None and int(prot2_ext.shape[0]) > 0:
            idx = torch.arange(s, e, dtype=torch.long).clamp_(max=int(prot2_ext.shape[0]) - 1)
            p_chunk |= _align_chunk_float(prot2_ext, idx, out_h, out_w, cpu) > threshold
    return prot


def _format_frame_ranges(indices: list[int]) -> str:
    if not indices:
        return ""
    ranges: list[str] = []
    start = prev = indices[0]
    for idx in indices[1:]:
        if idx == prev + 1:
            prev = idx
            continue
        ranges.append(f"f{start}" if start == prev else f"f{start}-{prev}")
        start = prev = idx
    ranges.append(f"f{start}" if start == prev else f"f{start}-{prev}")
    return ", ".join(ranges)


def _analyze_mask_qa(cov: list[float]) -> tuple[str, str] | None:
    """Return (compact_alert, full_detail) for localized empty/full/jump mask anomalies, or None."""
    if not cov:
        return None
    empty = [i for i, c in enumerate(cov) if c < 0.001]
    full = [i for i, c in enumerate(cov) if c > 0.95]
    jumps = [(i, cov[i] - cov[i - 1]) for i in range(1, len(cov)) if abs(cov[i] - cov[i - 1]) >= 0.25]
    if not empty and not full and not jumps:
        return None
    shorts: list[str] = []
    details: list[str] = []
    if empty:
        rng = _format_frame_ranges(empty)
        shorts.append(f"empty {rng}" if len(f"empty {rng}") <= 18 else f"{len(empty)} empty")
        details.append(f"empty: {rng} ({len(empty)}f)")
    if full:
        rng = _format_frame_ranges(full)
        shorts.append(f"full {rng}" if len(f"full {rng}") <= 18 else f"{len(full)} full")
        details.append(f"full: {rng} ({len(full)}f)")
    if jumps:
        rng = _format_frame_ranges([i for i, _ in jumps])
        shorts.append(f"jump {rng}" if len(f"jump {rng}") <= 18 else f"{len(jumps)} jumps")
        shown = [f"f{i} ({d * 100:+.0f}%)" for i, d in jumps[:6]]
        extra = f" +{len(jumps) - 6} more" if len(jumps) > 6 else ""
        details.append(f"jump: {', '.join(shown)}{extra}")
    short = shorts[0] if len(shorts) == 1 else f"{len(shorts)} QA alerts"
    return short, "; ".join(details)


def prep_mask_single_channel(
    mask_or_image: torch.Tensor,
    target_width: int = 0,
    target_height: int = 0,
    target_frames: int = 0,
    threshold: float = 0.5,
    grow: int = 0,
    blur: int = 0,
    invert: bool = False,
    extra_mask: torch.Tensor | None = None,
    temporal_max: int = 0,
    skin_mask: torch.Tensor | None = None,
    protect_mask: torch.Tensor | None = None,
    protect_mask_2: torch.Tensor | None = None,
    apparel_moved_mask: torch.Tensor | None = None,
    extra_overrides_skin: bool = False,
    subtract_before: bool = True,
    subtract_after: bool = True,
    post_subtract_grow: int = 0,
    post_subtract_blur: int = 0,
    gate_mask: torch.Tensor | None = None,
    gate_grow: int = 0,
    gate_blur: int = 0,
    post_temporal_smooth: int = 0,
    other_people_mask: torch.Tensor | None = None,
    *,
    _rmk_out_path: str | None = None,
    _pct_out: list[float] | None = None,
    _cov_out: list[float] | None = None,
    skip_out_tensor: bool = False,
) -> torch.Tensor:
    """Resize, union, protect-subtract (before/after), temporal-max, morph, blur, post-grow/blur, and tail-pad."""
    src = _to_3d_mask(mask_or_image)
    src_n, src_h, src_w = int(src.shape[0]), int(src.shape[1]), int(src.shape[2])
    out_h = target_height if target_height > 0 else src_h
    out_w = target_width if target_width > 0 else src_w
    out_n = target_frames if target_frames > 0 else src_n
    skip_alloc = bool(skip_out_tensor and _rmk_out_path)

    need_prot = (
        (skin_mask is not None or protect_mask is not None or protect_mask_2 is not None or apparel_moved_mask is not None)
        and (subtract_before or subtract_after)
    )

    # Zero-copy pass-through when node is a pure no-op (e.g. downstream v24 node 9806 on matching res).
    if (
        src_n > 0
        and src.dtype == torch.float32
        and src.device.type == "cpu"
        and out_h == src_h
        and out_w == src_w
        and out_n == src_n
        and grow == 0
        and blur == 0
        and not invert
        and temporal_max <= 1
        and post_subtract_grow <= 0
        and post_subtract_blur <= 0
        and post_temporal_smooth <= 1
        and extra_mask is None
        and gate_mask is None
        and other_people_mask is None
        and not need_prot
    ):
        if _cov_out is not None:
            for s in range(0, src_n, 16):
                e = min(s + 16, src_n)
                _cov_out.extend((src[s:e] > 0.5).float().mean(dim=(1, 2)).tolist())
            if _pct_out is not None and _cov_out:
                _pct_out.append(sum(_cov_out) / len(_cov_out) * 100.0)
        if _rmk_out_path:
            write_raw_mask_u8(src, _rmk_out_path)
        return make_mask_stub() if skip_alloc else src

    if src_n == 0 or out_n == 0:
        if _cov_out is not None and out_n > 0:
            _cov_out.extend([0.0] * out_n)
        if skip_alloc:
            assert _rmk_out_path is not None
            parent = os.path.dirname(os.path.abspath(_rmk_out_path))
            if parent:
                os.makedirs(parent, exist_ok=True)
            tmp_z = f"{_rmk_out_path}.tmp.{os.getpid()}.{time.time_ns()}"
            try:
                with open(tmp_z, "wb") as fz:
                    fz.write(_RAW_MASK_HEADER.pack(_RAW_MASK_MAGIC, out_n, out_h, out_w))
                    zero_row = bytes(out_w * out_h)
                    for _ in range(out_n):
                        fz.write(zero_row)
                os.replace(tmp_z, _rmk_out_path)
            except BaseException:
                if os.path.exists(tmp_z):
                    try:
                        os.unlink(tmp_z)
                    except OSError:
                        pass
                raise
            return make_mask_stub()
        out = torch.zeros((out_n, out_h, out_w), dtype=torch.float32)
        if _rmk_out_path:
            write_raw_mask_u8(out, _rmk_out_path)
        return out

    out: torch.Tensor | None = None if skip_alloc else torch.empty((out_n, out_h, out_w), dtype=torch.float32)

    copy_n = min(src_n, out_n)
    extra_ext = _to_3d_mask(extra_mask) if extra_mask is not None else None
    gate_ext = _to_3d_mask(gate_mask) if gate_mask is not None else None
    other_ext = _to_3d_mask(other_people_mask) if other_people_mask is not None else None
    tmax_r = int(temporal_max) // 2 if temporal_max > 1 and copy_n > 1 else 0

    prot_inputs: dict[str, torch.Tensor | None] | None = None
    if need_prot:
        prot_inputs = {
            "skin_ext": _to_3d_mask(skin_mask) if skin_mask is not None else None,
            "prot_ext": _to_3d_mask(protect_mask) if protect_mask is not None else None,
            "prot2_ext": _to_3d_mask(protect_mask_2) if protect_mask_2 is not None else None,
            "moved_ext": _to_3d_mask(apparel_moved_mask) if apparel_moved_mask is not None else None,
            "extra_override_ext": extra_ext if extra_overrides_skin else None,
        }

    pbar = comfy.utils.ProgressBar(copy_n)
    max_blur = max(blur, gate_blur if gate_ext is not None else 0, post_subtract_blur)
    use_cuda = comfy.model_management.get_torch_device().type == "cuda" and max_blur < min(out_h, out_w)
    ran_cuda = False
    rmk_written = False

    class _RmkWriterProxy:
        def __init__(self, fh):
            self._fh = fh
            self._last_u8: np.ndarray | None = None

        def write(self, data):
            return self._fh.write(data)

    if use_cuda:
        tmp_rmk: str | None = None
        rmk_fh = None
        rmk_proxy = None
        try:
            if _rmk_out_path:
                parent = os.path.dirname(os.path.abspath(_rmk_out_path))
                if parent:
                    os.makedirs(parent, exist_ok=True)
                tmp_rmk = f"{_rmk_out_path}.tmp.{os.getpid()}.{time.time_ns()}"
                rmk_fh = open(tmp_rmk, "wb")
                rmk_fh.write(_RAW_MASK_HEADER.pack(_RAW_MASK_MAGIC, out_n, out_h, out_w))
                rmk_proxy = _RmkWriterProxy(rmk_fh)

            cuda_cov: list[float] | None = [] if _cov_out is not None else None
            pct = _prep_mask_cuda(
                src,
                out,
                copy_n,
                src_h,
                src_w,
                out_h,
                out_w,
                threshold,
                grow,
                blur,
                invert,
                pbar=pbar,
                extra_ext=extra_ext,
                prot_inputs=prot_inputs,
                subtract_before=bool(subtract_before),
                subtract_after=bool(subtract_after),
                tmax_r=tmax_r,
                gate_ext=gate_ext,
                gate_grow=gate_grow,
                gate_blur=gate_blur,
                post_subtract_grow=post_subtract_grow,
                post_subtract_blur=post_subtract_blur,
                post_temporal_smooth=post_temporal_smooth,
                other_ext=other_ext,
                rmk_file=rmk_proxy,
                cov_out=cuda_cov,
            )
            if rmk_fh is not None and rmk_proxy is not None and tmp_rmk is not None and _rmk_out_path is not None:
                if out_n > copy_n and copy_n > 0:
                    last_u8 = rmk_proxy._last_u8
                    if last_u8 is None and out is not None:
                        last_u8 = (
                            out[copy_n - 1]
                            .clamp(0.0, 1.0)
                            .mul(255.0)
                            .round()
                            .to(torch.uint8)
                            .contiguous()
                            .numpy()
                        )
                    if last_u8 is not None:
                        mv_last = memoryview(last_u8)
                        for _ in range(out_n - copy_n):
                            rmk_fh.write(mv_last)
                rmk_fh.close()
                rmk_fh = None
                os.replace(tmp_rmk, _rmk_out_path)
                tmp_rmk = None
                rmk_written = True
            if _cov_out is not None and cuda_cov is not None:
                _cov_out.extend(cuda_cov)
            elif _pct_out is not None and pct >= 0.0:
                _pct_out.append(pct)
            ran_cuda = True
        except RuntimeError as exc:
            if rmk_fh is not None:
                rmk_fh.close()
                rmk_fh = None
            if tmp_rmk and os.path.exists(tmp_rmk):
                try:
                    os.unlink(tmp_rmk)
                except OSError:
                    pass
            if "out of memory" not in str(exc).lower():
                raise
            comfy.model_management.soft_empty_cache()
        except BaseException:
            if rmk_fh is not None:
                rmk_fh.close()
            if tmp_rmk and os.path.exists(tmp_rmk):
                try:
                    os.unlink(tmp_rmk)
                except OSError:
                    pass
            raise

    if not ran_cuda:
        if out is None:
            # Chunked CPU fallback for skip_out_tensor=True (keeps peak RAM <= 16 frames).
            assert _rmk_out_path is not None
            parent = os.path.dirname(os.path.abspath(_rmk_out_path))
            if parent:
                os.makedirs(parent, exist_ok=True)
            tmp_cpu = f"{_rmk_out_path}.tmp.{os.getpid()}.{time.time_ns()}"
            cpu = torch.device("cpu")
            last_u8_cpu: np.ndarray | None = None
            try:
                with open(tmp_cpu, "wb") as fc:
                    fc.write(_RAW_MASK_HEADER.pack(_RAW_MASK_MAGIC, out_n, out_h, out_w))
                    ptmed_cpu_r = int(post_temporal_smooth) // 2 if post_temporal_smooth > 1 and copy_n > 1 else 0

                    def _emit_cpu_chunk(s_idx: int, c_batch: torch.Tensor) -> None:
                        nonlocal last_u8_cpu
                        if _cov_out is not None:
                            _cov_out.extend((c_batch > 0.5).float().mean(dim=(1, 2)).tolist())
                        u8_arr = c_batch.clamp(0.0, 1.0).mul_(255.0).round_().to(torch.uint8).contiguous().numpy()
                        fc.write(memoryview(u8_arr))
                        if s_idx + int(c_batch.shape[0]) == copy_n and u8_arr.shape[0] > 0:
                            last_u8_cpu = u8_arr[-1].copy()

                    cpu_emitter = _TemporalMedianEmitter(ptmed_cpu_r, copy_n, _emit_cpu_chunk) if ptmed_cpu_r > 0 else None
                    for s in range(0, copy_n, 16):
                        check_interrupted()
                        e = min(s + 16, copy_n)
                        clen = e - s
                        ws = max(0, s - tmax_r) if (tmax_r > 0 and copy_n > 1) else s
                        we = min(copy_n, e + tmax_r) if (tmax_r > 0 and copy_n > 1) else e
                        prot_w = (
                            _build_protect_chunk(
                                ws,
                                we,
                                src_h,
                                src_w,
                                threshold,
                                cpu,
                                **prot_inputs,
                            )
                            if (need_prot and prot_inputs is not None)
                            else None
                        )
                        sub_src = src[ws:we]
                        sub_extra = None
                        if extra_ext is not None and int(extra_ext.shape[0]) > 0:
                            eidx = torch.arange(ws, we, dtype=torch.long).clamp_(max=int(extra_ext.shape[0]) - 1)
                            sub_extra = extra_ext[eidx]
                        sub_other = None
                        if other_ext is not None and int(other_ext.shape[0]) > 0:
                            oidx_w = torch.arange(ws, we, dtype=torch.long).clamp_(max=int(other_ext.shape[0]) - 1)
                            sub_other = other_ext[oidx_w]
                        sub_buf = torch.empty((we - ws, out_h, out_w), dtype=torch.float32)
                        _prep_mask_cpu(
                            sub_src,
                            sub_buf,
                            we - ws,
                            src_h,
                            src_w,
                            out_h,
                            out_w,
                            threshold,
                            grow,
                            blur,
                            invert,
                            pbar=None,
                            extra_ext=sub_extra,
                            prot=prot_w,
                            subtract_before=bool(subtract_before),
                            tmax_r=tmax_r,
                            other_ext=sub_other,
                        )
                        c_out = sub_buf[s - ws : e - ws].clone()
                        if gate_ext is not None and int(gate_ext.shape[0]) > 0:
                            idx = torch.arange(s, e, dtype=torch.long).clamp_(max=int(gate_ext.shape[0]) - 1)
                            g_chunk = _align_chunk_float(gate_ext, idx, out_h, out_w, cpu)
                            if gate_grow > 0 or gate_blur > 0:
                                g_chunk = g_chunk.clone()
                                _post_dilate_blur_frames(g_chunk, int(g_chunk.shape[0]), gate_grow, gate_blur)
                            c_out.mul_(g_chunk)
                        if prot_w is not None and subtract_after:
                            pc = prot_w[s - ws : e - ws]
                            if (src_h, src_w) == (out_h, out_w):
                                c_out.masked_fill_(pc, 0.0)
                            else:
                                p_up = (
                                    F.interpolate(
                                        pc.float().unsqueeze(1), size=(out_h, out_w), mode="bilinear", align_corners=False
                                    ).squeeze(1)
                                    > 0.5
                                )
                                c_out.masked_fill_(p_up, 0.0)
                        if post_subtract_grow > 0 or post_subtract_blur > 0:
                            _post_dilate_blur_frames(c_out, clen, post_subtract_grow, post_subtract_blur)
                        if other_ext is not None and int(other_ext.shape[0]) > 0:
                            o_idx = torch.arange(s, e, dtype=torch.long).clamp_(max=int(other_ext.shape[0]) - 1)
                            o_bin = _align_chunk_float(other_ext, o_idx, out_h, out_w, cpu) > threshold
                            c_out.masked_fill_(o_bin, 0.0)
                        if cpu_emitter is not None:
                            cpu_emitter.push(c_out)
                        else:
                            _emit_cpu_chunk(s, c_out)
                        pbar.update_absolute(e, total=copy_n)
                    if cpu_emitter is not None:
                        cpu_emitter.flush()
                    if out_n > copy_n and last_u8_cpu is not None:
                        mv_last = memoryview(last_u8_cpu)
                        for _ in range(out_n - copy_n):
                            fc.write(mv_last)
                os.replace(tmp_cpu, _rmk_out_path)
                rmk_written = True
            except BaseException:
                if os.path.exists(tmp_cpu):
                    try:
                        os.unlink(tmp_cpu)
                    except OSError:
                        pass
                raise
        else:
            prot: torch.Tensor | None = None
            if need_prot:
                prot = _build_protect_mask(
                    copy_n,
                    src_h,
                    src_w,
                    threshold,
                    skin_mask=skin_mask,
                    protect_mask=protect_mask,
                    protect_mask_2=protect_mask_2,
                    apparel_moved_mask=apparel_moved_mask,
                    extra_mask=extra_mask,
                    extra_overrides_skin=extra_overrides_skin,
                )
            _prep_mask_cpu(
                src,
                out,
                copy_n,
                src_h,
                src_w,
                out_h,
                out_w,
                threshold,
                grow,
                blur,
                invert,
                pbar=pbar,
                extra_ext=extra_ext,
                prot=prot,
                subtract_before=bool(subtract_before),
                tmax_r=tmax_r,
                other_ext=other_ext,
            )

            if gate_ext is not None and int(gate_ext.shape[0]) > 0:
                cpu = torch.device("cpu")
                for s in range(0, copy_n, 16):
                    e = min(s + 16, copy_n)
                    idx = torch.arange(s, e, dtype=torch.long).clamp_(max=int(gate_ext.shape[0]) - 1)
                    g_chunk = _align_chunk_float(gate_ext, idx, out_h, out_w, cpu)
                    if gate_grow > 0 or gate_blur > 0:
                        g_chunk = g_chunk.clone()
                        _post_dilate_blur_frames(g_chunk, int(g_chunk.shape[0]), gate_grow, gate_blur)
                    out[s:e].mul_(g_chunk)

            if prot is not None and subtract_after:
                for s in range(0, copy_n, 16):
                    e = min(s + 16, copy_n)
                    if (src_h, src_w) == (out_h, out_w):
                        out[s:e].masked_fill_(prot[s:e], 0.0)
                    else:
                        p_up = (
                            F.interpolate(
                                prot[s:e].float().unsqueeze(1), size=(out_h, out_w), mode="bilinear", align_corners=False
                            ).squeeze(1)
                            > 0.5
                        )
                        out[s:e].masked_fill_(p_up, 0.0)

            if post_subtract_grow > 0 or post_subtract_blur > 0:
                _post_dilate_blur_frames(out, copy_n, post_subtract_grow, post_subtract_blur)

            if other_ext is not None and int(other_ext.shape[0]) > 0:
                cpu = torch.device("cpu")
                for s in range(0, copy_n, 16):
                    e = min(s + 16, copy_n)
                    o_idx = torch.arange(s, e, dtype=torch.long).clamp_(max=int(other_ext.shape[0]) - 1)
                    o_bin = _align_chunk_float(other_ext, o_idx, out_h, out_w, cpu) > threshold
                    out[s:e].masked_fill_(o_bin, 0.0)

            if post_temporal_smooth > 1 and copy_n > 1:
                _apply_temporal_median(out[:copy_n], post_temporal_smooth)

            if _cov_out is not None:
                for s in range(0, copy_n, 16):
                    e = min(s + 16, copy_n)
                    _cov_out.extend((out[s:e] > 0.5).float().mean(dim=(1, 2)).tolist())

    if out is None:
        if out_n > src_n and src_n > 0 and _cov_out is not None and _cov_out:
            _cov_out.extend([_cov_out[-1]] * (out_n - src_n))
        if _pct_out is not None and not _pct_out and _cov_out:
            _pct_out.append(sum(_cov_out) / len(_cov_out) * 100.0)
        return make_mask_stub()
    if out_n > src_n and src_n > 0:
        out[src_n:out_n] = out[src_n - 1]
        if _cov_out is not None and _cov_out:
            _cov_out.extend([_cov_out[-1]] * (out_n - src_n))
    if _pct_out is not None and not _pct_out and _cov_out:
        _pct_out.append(sum(_cov_out) / len(_cov_out) * 100.0)
    if _rmk_out_path and not rmk_written:
        write_raw_mask_u8(out, _rmk_out_path)
    return out


def _compute_preview_size(w: int, h: int, min_dim: int) -> tuple[int, int]:
    """Scale (w, h) down so min(w, h) <= min_dim, keeping even dims for yuv420p."""
    if min_dim <= 0 or min(w, h) <= min_dim:
        return max(2, (int(w) // 2) * 2), max(2, (int(h) // 2) * 2)
    scale = min_dim / min(w, h)
    return max(2, (round(w * scale) // 2) * 2), max(2, (round(h * scale) // 2) * 2)


def render_mask_preview_video(
    mask: torch.Tensor | None,
    out_path: str,
    fps: float,
    video: torch.Tensor | None = None,
    active_frames: int = 0,
    color: str = "8, 143, 143",
    crf: int = 23,
    chunk_size: int = 16,
    prompt: dict | None = None,
    extra_pnginfo: dict | None = None,
    save_metadata: bool = True,
    use_gpu_codec: bool = True,
    source_video_path: str | None = None,
    skip_first_frames: int = 0,
    min_dim: int = 0,
    frame_stride: int = 1,
    src_size: tuple[int, int] | None = None,
    mask_path: str | None = None,
) -> str:
    """Stream mask overlay (with video or source_video_path) or raw B&W mask to an H.264 MP4."""
    raw_mpath = str(mask_path).strip() if mask_path else ""
    use_mpath = False
    if raw_mpath:
        if os.path.isfile(raw_mpath):
            use_mpath = True
        elif not is_mask_stub(mask):
            logger.warning(
                "[MaskVideoPreviewFast] mask_path not found (%s); falling back to mask tensor.",
                raw_mpath,
            )
        else:
            raise FileNotFoundError(f"MaskVideoPreviewFast: mask_path does not exist: {raw_mpath}")

    mask_reader: RawMaskReader | None = None
    mask3: torch.Tensor | None = None
    try:
        if use_mpath:
            mask_reader = RawMaskReader(raw_mpath)
            n = min(mask_reader.frames, active_frames) if active_frames > 0 else mask_reader.frames
            mask_w, mask_h = mask_reader.width, mask_reader.height
        else:
            if is_mask_stub(mask) and mask is None:
                raise ValueError("MaskVideoPreviewFast requires either mask_path or mask")
            assert mask is not None
            mask3 = _to_3d_mask(mask)
            n = min(int(mask3.shape[0]), active_frames) if active_frames > 0 else int(mask3.shape[0])
            mask_w, mask_h = int(mask3.shape[2]), int(mask3.shape[1])

        use_path = bool(source_video_path and str(source_video_path).strip())
        if use_path:
            if src_size is not None:
                src_w, src_h = int(src_size[0]), int(src_size[1])
            else:
                info = probe_video(str(source_video_path))
                src_w, src_h = int(info["width"]), int(info["height"])
        elif video is not None:
            video = _normalize_video(video)
            n = min(n, int(video.shape[0]))
            src_w, src_h = int(video.shape[2]), int(video.shape[1])
        else:
            src_w, src_h = mask_w, mask_h

        if n <= 0:
            raise ValueError("render_mask_preview_video requires at least 1 frame")

        w, h = _compute_preview_size(src_w, src_h, int(min_dim))
        stride = max(1, int(frame_stride))
        n_out = (n + stride - 1) // stride
        out_fps = float(fps) / stride

        has_overlay = use_path or video is not None
        chunk_size = max(1, int(chunk_size))
        parent = os.path.dirname(os.path.abspath(out_path))
        if parent:
            os.makedirs(parent, exist_ok=True)

        meta_path = (
            write_ffmetadata_file(prompt, extra_pnginfo)
            if save_metadata and (prompt or extra_pnginfo)
            else None
        )
        pix_fmt = "rgb24" if has_overlay else "gray"
        _, enc_args = video_encoder_args("h264-8bit", crf, w, h, use_gpu=use_gpu_codec, fast_preview=True)
        yuv_fmt = encoder_yuv_pix_fmt(enc_args) if (has_overlay and w % 2 == 0 and h % 2 == 0) else None
        if yuv_fmt is not None:
            in_args = bt709_yuv_input_args(w, h, out_fps, yuv_fmt)
            out_color_args = bt709_color_tags()
        else:
            in_args = bt709_input_args(w, h, out_fps, pix_fmt)
            out_color_args = bt709_output_vf_args()
        cmd = [
            find_ffmpeg(),
            *in_args,
        ]
        if meta_path is not None:
            cmd.extend(["-f", "ffmetadata", "-i", meta_path, "-map", "0:v", "-map_metadata", "1"])
        cmd.extend([
            *out_color_args,
            *enc_args,
            "-movflags",
            "+faststart+use_metadata_tags" if meta_path is not None else "+faststart",
            "-y",
            str(out_path),
        ])

        device = comfy.model_management.get_torch_device()
        color_t = (
            torch.tensor(_parse_rgb_color(color), dtype=torch.float32, device=device).view(1, 1, 1, 3)
            if has_overlay
            else None
        )
        color_255 = (color_t * 255.0) if color_t is not None else None

        pbar = comfy.utils.ProgressBar(n_out)
        check_interrupted()
        src_reader = (
            FfmpegFrameReader(
                str(source_video_path),
                w,
                h,
                fps=fps,
                skip_first_frames=skip_first_frames,
                frame_load_cap=n_out,
                scale_flags="fast_bilinear",
                frame_stride=stride,
            )
            if use_path
            else None
        )
        stderr_file = tempfile.TemporaryFile()
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=stderr_file)
        assert proc.stdin is not None
        pipe_writer: _PipeWriter | None = _PipeWriter(proc.stdin, qsize=2)
        broken_pipe = False
        failed = False
        first_frame_u8: np.ndarray | None = None
        try:
            with torch.no_grad():
                for out_s in range(0, n_out, chunk_size):
                    check_interrupted()
                    out_e = min(out_s + chunk_size, n_out)
                    cur_n = out_e - out_s
                    if mask_reader is not None:
                        if stride == 1:
                            m_slice = mask_reader.read_chunk(cur_n)
                        else:
                            frames_m = []
                            for k in range(out_s, out_e):
                                mask_reader.seek(k * stride)
                                frames_m.append(mask_reader.read_chunk(1))
                            m_slice = torch.cat(frames_m, dim=0)
                    else:
                        assert mask3 is not None
                        m_slice = mask3[out_s * stride : min(out_e * stride, n) : stride]
                    m_c = m_slice.to(device=device, dtype=torch.float32)
                    if (int(m_c.shape[1]), int(m_c.shape[2])) != (h, w):
                        m_c = F.interpolate(
                            m_c.unsqueeze(1), size=(h, w), mode="bilinear", align_corners=False
                        ).squeeze(1)
                    if has_overlay:
                        alpha = m_c.clamp(0.0, 1.0).unsqueeze(-1)
                        if src_reader is not None:
                            vid_c = src_reader.read_chunk_u8(cur_n).to(device=device, dtype=torch.float32)
                            if yuv_fmt is not None:
                                assert color_t is not None
                                chunk_f32 = (vid_c.mul_(1.0 / 255.0) * (1.0 - alpha) + color_t * alpha).clamp_(0.0, 1.0)
                            else:
                                assert color_255 is not None
                                chunk_u8 = (vid_c * (1.0 - alpha) + color_255 * alpha).clamp_(0.0, 255.0).round_().to(torch.uint8)
                        else:
                            assert video is not None
                            assert color_t is not None
                            vid_c = video[out_s * stride : min(out_e * stride, n) : stride, :, :, :3].to(
                                device=device, dtype=torch.float32
                            )
                            if (int(vid_c.shape[1]), int(vid_c.shape[2])) != (h, w):
                                vid_c = (
                                    F.interpolate(
                                        vid_c.permute(0, 3, 1, 2), size=(h, w), mode="bilinear", align_corners=False
                                    )
                                    .permute(0, 2, 3, 1)
                                )
                            if vid_c.shape[-1] == 1:
                                vid_c = vid_c.expand(-1, -1, -1, 3)
                            if yuv_fmt is not None:
                                chunk_f32 = (vid_c * (1.0 - alpha) + color_t * alpha).clamp_(0.0, 1.0)
                            else:
                                chunk_u8 = (vid_c * (1.0 - alpha) + color_t * alpha).clamp_(0.0, 1.0).mul_(255.0).round_().to(torch.uint8)
                        if yuv_fmt is not None:
                            if save_metadata and first_frame_u8 is None and (prompt or extra_pnginfo):
                                first_frame_u8 = chunk_f32[0].mul(255.0).round().to(torch.uint8).cpu().contiguous().numpy().copy()
                            pipe_arr = rgb_to_yuv_bytes(chunk_f32, yuv_fmt)
                        else:
                            pipe_arr = chunk_u8.cpu().contiguous().numpy()
                            if save_metadata and first_frame_u8 is None and (prompt or extra_pnginfo):
                                first_frame_u8 = pipe_arr[0].copy()
                    else:
                        chunk_u8 = m_c.clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8)
                        pipe_arr = chunk_u8.cpu().contiguous().numpy()
                        if save_metadata and first_frame_u8 is None and (prompt or extra_pnginfo):
                            first_frame_u8 = pipe_arr[0].copy()
                    if not pipe_arr.flags.c_contiguous:
                        pipe_arr = np.ascontiguousarray(pipe_arr)
                    if not pipe_writer.write(pipe_arr):
                        broken_pipe = True
                        break
                    pbar.update_absolute(out_e, total=n_out)

            pipe_writer.close()
            if pipe_writer.broken_pipe:
                broken_pipe = True
            pipe_writer = None
            if proc.stdin is not None and not proc.stdin.closed:
                proc.stdin.close()
            rc = wait_process_cancellable(proc)
            stderr_file.seek(0)
            stderr_data = stderr_file.read()
            if broken_pipe or rc != 0:
                err = stderr_data.decode(errors="replace").strip()
                raise RuntimeError(f"ffmpeg mask preview failed ({rc}): {err}")
            if save_metadata and (prompt or extra_pnginfo) and first_frame_u8 is not None:
                png_path = os.path.splitext(out_path)[0] + ".png"
                try:
                    write_metadata_png(first_frame_u8, png_path, prompt, extra_pnginfo)
                except OSError as exc:
                    logger.warning("[MaskVideoPreviewFast] Failed to write sidecar metadata PNG %s: %s", png_path, exc)
        except BaseException:
            failed = True
            raise
        finally:
            if proc.poll() is None:
                proc.kill()
            if pipe_writer is not None:
                pipe_writer.abort()
            if proc.stdin is not None and not proc.stdin.closed:
                try:
                    proc.stdin.close()
                except OSError:
                    pass
            proc.wait()
            if failed and os.path.exists(out_path):
                try:
                    os.unlink(out_path)
                except OSError:
                    pass
            if src_reader is not None:
                src_reader.close()
            stderr_file.close()
            if meta_path is not None and os.path.exists(meta_path):
                os.unlink(meta_path)
    finally:
        if mask_reader is not None:
            mask_reader.close()

    return str(out_path)


_RAW_MASK_MAGIC = b"RMK1"
_RAW_MASK_HEADER = struct.Struct("<4sIII")
_MASK_FILE_STATE: dict[str, tuple[str, int]] = {}
_LIVE_RMK_LOCK = threading.Lock()
_LIVE_RMK_FILES: dict[str, dict[str, int]] = {}
_PENDING_RMK_UNLINKS: dict[str, int] = {}
_MAX_PENDING_RMK_RETRIES = 8
_MAX_PENDING_RMK_ENTRIES = 128
_RMK_SEQ = itertools.count()
# Bound live .rmk files kept for RAMPressureCache entries per node (~5-6 1.5 MP 350f masks).
_MAX_LIVE_RMK_BYTES = 4 * 1024 * 1024 * 1024


def _try_unlink_rmk(path: str) -> bool:
    try:
        os.unlink(path)
        return True
    except FileNotFoundError:
        return True
    except OSError:
        return False


def _drain_pending_rmk_unlinks(force: bool = False) -> None:
    with _LIVE_RMK_LOCK:
        if not _PENDING_RMK_UNLINKS:
            return
        candidates = [
            p
            for p, tries in _PENDING_RMK_UNLINKS.items()
            if (force or tries < _MAX_PENDING_RMK_RETRIES)
            and not any(p in live for live in _LIVE_RMK_FILES.values())
        ]
    if not candidates:
        return
    done: set[str] = set()
    failed: list[str] = []
    for p in candidates:
        if _try_unlink_rmk(p):
            done.add(p)
        else:
            failed.append(p)
    if done or failed:
        with _LIVE_RMK_LOCK:
            for p in done:
                _PENDING_RMK_UNLINKS.pop(p, None)
            for p in failed:
                if p in _PENDING_RMK_UNLINKS:
                    _PENDING_RMK_UNLINKS[p] += 1


def _unlink_rmk_quietly(path: str) -> None:
    if not _try_unlink_rmk(path):
        with _LIVE_RMK_LOCK:
            if not any(path in live for live in _LIVE_RMK_FILES.values()):
                _PENDING_RMK_UNLINKS.setdefault(path, 1)
                while len(_PENDING_RMK_UNLINKS) > _MAX_PENDING_RMK_ENTRIES:
                    oldest = next(iter(_PENDING_RMK_UNLINKS))
                    if oldest == path:
                        break
                    _PENDING_RMK_UNLINKS.pop(oldest, None)
    _drain_pending_rmk_unlinks()


atexit.register(_drain_pending_rmk_unlinks, True)


def _release_rmk(node_key: str, path: str) -> None:
    with _LIVE_RMK_LOCK:
        live = _LIVE_RMK_FILES.get(node_key)
        if live is not None:
            live.pop(path, None)
            if not live:
                _LIVE_RMK_FILES.pop(node_key, None)
    _unlink_rmk_quietly(path)


def _is_valid_rmk_file(path: str) -> bool:
    """Return True iff path is an RMK1 file matching its header-declared byte length."""
    if not path:
        return False
    try:
        with open(path, "rb") as f:
            hdr = f.read(_RAW_MASK_HEADER.size)
            if len(hdr) != _RAW_MASK_HEADER.size:
                return False
            magic, n, h, w = _RAW_MASK_HEADER.unpack(hdr)
            if magic != _RAW_MASK_MAGIC:
                return False
            return os.fstat(f.fileno()).st_size == _RAW_MASK_HEADER.size + n * h * w
    except OSError:
        return False


def write_raw_mask_u8(mask: torch.Tensor, path: str, chunk_size: int = 16) -> str:
    """Atomically write a [N, H, W] float mask tensor to disk as raw uint8 with a 16-byte header."""
    m3 = _to_3d_mask(mask)
    n, h, w = int(m3.shape[0]), int(m3.shape[1]), int(m3.shape[2])
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp_path = f"{path}.tmp.{os.getpid()}.{time.time_ns()}"
    try:
        with open(tmp_path, "wb") as f:
            f.write(_RAW_MASK_HEADER.pack(_RAW_MASK_MAGIC, n, h, w))
            for s in range(0, n, chunk_size):
                e = min(s + chunk_size, n)
                arr = (
                    m3[s:e]
                    .detach()
                    .cpu()
                    .clamp(0.0, 1.0)
                    .mul(255.0)
                    .round()
                    .to(torch.uint8)
                    .contiguous()
                    .numpy()
                )
                f.write(memoryview(arr))
        os.replace(tmp_path, path)
    except BaseException:
        if os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise
    return str(path)


class RawMaskReader:
    """Stream uint8 mask chunks from a RMK1 file without loading the full mask into RAM."""

    def __init__(self, path: str) -> None:
        self._f = open(path, "rb")
        hdr = self._f.read(_RAW_MASK_HEADER.size)
        if len(hdr) != _RAW_MASK_HEADER.size:
            self._f.close()
            raise ValueError(f"Truncated raw mask header: {path}")
        magic, n, h, w = _RAW_MASK_HEADER.unpack(hdr)
        if magic != _RAW_MASK_MAGIC:
            self._f.close()
            raise ValueError(f"Invalid raw mask magic in {path}: {magic!r}")
        n_i, h_i, w_i = int(n), int(h), int(w)
        expected_size = _RAW_MASK_HEADER.size + n_i * h_i * w_i
        actual_size = os.fstat(self._f.fileno()).st_size
        if n_i <= 0 or h_i <= 0 or w_i <= 0 or actual_size != expected_size:
            self._f.close()
            raise ValueError(
                f"Invalid raw mask file {path}: header=({n_i}, {h_i}, {w_i}), "
                f"expected {expected_size} bytes, got {actual_size}"
            )
        self.frames = n_i
        self.height = h_i
        self.width = w_i
        self._pos = 0
        self._last = np.zeros((self.height, self.width), dtype=np.uint8)
        self._buf = np.empty((4, self.height, self.width), dtype=np.uint8)

    def read_chunk(self, count: int) -> torch.Tensor:
        if count <= 0:
            return torch.empty((0, self.height, self.width), dtype=torch.float32)
        if self._buf.shape[0] < count:
            self._buf = np.empty((count, self.height, self.width), dtype=np.uint8)
        avail = max(0, min(count, self.frames - self._pos))
        if avail > 0:
            got = self._f.readinto(memoryview(self._buf[:avail]))
            expected = avail * self.height * self.width
            if got != expected:
                raise EOFError(f"Unexpected EOF reading raw mask ({got} != {expected})")
            self._pos += avail
            self._last = self._buf[avail - 1].copy()
        if avail < count:
            self._buf[avail:count] = self._last
        return torch.from_numpy(self._buf[:count]).float().div_(255.0)

    def seek(self, frame_idx: int) -> None:
        idx = max(0, min(int(frame_idx), self.frames))
        self._f.seek(_RAW_MASK_HEADER.size + idx * self.height * self.width)
        self._pos = idx

    def close(self) -> None:
        fh = getattr(self, "_f", None)
        if fh is not None and not fh.closed:
            fh.close()
            _drain_pending_rmk_unlinks()

    def __enter__(self) -> RawMaskReader:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class MaskPrepFast(io.ComfyNode):
    """Single-channel mask resize, threshold, grow/erode, blur, invert, and tail padding."""

    @classmethod
    def _node_key(cls) -> str | None:
        hidden = getattr(cls, "hidden", None)
        uid = getattr(hidden, "unique_id", None)
        s = str(uid) if uid is not None else ""
        return s or None

    @classmethod
    def fingerprint_inputs(cls, save_mask_path: bool = True, **kwargs) -> int:
        if not save_mask_path:
            return 0
        key = cls._node_key()
        if key is None:
            return 0
        with _LIVE_RMK_LOCK:
            prev = _MASK_FILE_STATE.get(key)
            if prev is None:
                _MASK_FILE_STATE[key] = ("", 1)
                return 1
            path, gen = prev
            live = _LIVE_RMK_FILES.get(key)
            if not path or live is None or path not in live or path in _PENDING_RMK_UNLINKS:
                next_gen = gen + 1
                _MASK_FILE_STATE[key] = (path, next_gen)
                return next_gen
        valid = _is_valid_rmk_file(path)
        _drain_pending_rmk_unlinks()
        with _LIVE_RMK_LOCK:
            cur = _MASK_FILE_STATE.get(key)
            live = _LIVE_RMK_FILES.get(key)
            if (
                valid
                and cur is not None
                and cur[0] == path
                and cur[1] == gen
                and live is not None
                and path in live
                and path not in _PENDING_RMK_UNLINKS
            ):
                return gen
            if cur is not None and cur[0] == path and cur[1] == gen:
                next_gen = gen + 1
                _MASK_FILE_STATE[key] = (path, next_gen)
                return next_gen
            return cur[1] if cur is not None else 1

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MaskPrepFast",
            display_name="Prep Mask (Fast 1-ch)",
            category="mask/minimax",
            has_intermediate_output=True,
            inputs=[
                io.AnyType.Input("mask", tooltip="Main edit mask to prepare (e.g. from Sapiens2)."),
                io.Int.Input(
                    "grow",
                    default=42,
                    min=-512,
                    max=512,
                    tooltip="Expand (+) or shrink (-) the mask edge in pixels before blurring (0 = no change).",
                ),
                io.Int.Input(
                    "blur",
                    default=21,
                    min=0,
                    max=512,
                    tooltip="Soften the mask edge with Gaussian blur in pixels (0 = sharp edge).",
                ),
                io.Int.Input(
                    "temporal_max",
                    default=5,
                    min=0,
                    max=7,
                    optional=True,
                    tooltip="Fill brief flicker by combining neighboring frames (0 = off, 3 = previous/current/next frame).",
                ),
                io.Boolean.Input(
                    "subtract_before",
                    default=True,
                    optional=True,
                    tooltip="Remove protected skin/accessory pixels before growing and blurring the mask.",
                ),
                io.Boolean.Input(
                    "subtract_after",
                    default=False,
                    optional=True,
                    tooltip="Remove protected skin/accessory pixels again after growing/blurring so they stay locked.",
                ),
                io.Int.Input(
                    "post_subtract_grow",
                    default=16,
                    min=0,
                    max=64,
                    optional=True,
                    tooltip="Slightly expand the mask (in pixels) after the final protect subtraction to close tiny gaps (0 = off).",
                ),
                io.Int.Input(
                    "post_subtract_blur",
                    default=16,
                    min=0,
                    max=64,
                    optional=True,
                    tooltip="Soften the edge (in pixels) after post_subtract_grow (0 = sharp).",
                ),
                io.Int.Input(
                    "gate_grow",
                    default=12,
                    min=0,
                    max=128,
                    optional=True,
                    advanced=True,
                    tooltip="Expand the foreground person gate_mask in pixels before applying it (0 = off).",
                ),
                io.Int.Input(
                    "gate_blur",
                    default=24,
                    min=0,
                    max=128,
                    optional=True,
                    advanced=True,
                    tooltip="Soften the foreground person gate_mask edge in pixels before applying it (0 = sharp).",
                ),
                io.Mask.Input(
                    "extra_mask",
                    optional=True,
                    tooltip="Optional second edit mask to merge with the main mask (e.g. from SegFormer/FASHN).",
                ),
                io.Mask.Input(
                    "skin_mask",
                    optional=True,
                    tooltip="Protected skin, hair, and limbs mask from Sapiens2. Can be overridden by extra_mask when extra_overrides_skin is on.",
                ),
                io.Mask.Input(
                    "protect_mask",
                    optional=True,
                    tooltip="Hard protection mask that is always removed from edits (e.g. RF-DETR accessories).",
                ),
                io.Mask.Input(
                    "protect_mask_2",
                    optional=True,
                    tooltip="Second hard protection mask combined with protect_mask (e.g. SegFormer/FASHN protect_mask).",
                ),
                io.Mask.Input(
                    "apparel_moved_mask",
                    optional=True,
                    tooltip="Floating accessories moved into skin_mask by Sapiens2; stays protected even if extra_overrides_skin is on.",
                ),
                io.Mask.Input(
                    "gate_mask",
                    optional=True,
                    tooltip="Optional main-person mask applied after grow/blur and before final protect subtraction and post_subtract_grow.",
                ),
                io.Float.Input(
                    "threshold",
                    default=0.5,
                    min=0.0,
                    max=1.0,
                    step=0.01,
                    optional=True,
                    advanced=True,
                    tooltip="Cutoff for turning soft masks into on/off pixels before grow/blur.",
                ),
                io.Boolean.Input(
                    "invert",
                    default=False,
                    optional=True,
                    advanced=True,
                    tooltip="Flip the mask so edited areas become protected and protected areas become edited.",
                ),
                io.Int.Input(
                    "target_width",
                    default=0,
                    min=0,
                    max=8192,
                    optional=True,
                    advanced=True,
                    tooltip="Output width in pixels (0 = match input mask).",
                ),
                io.Int.Input(
                    "target_height",
                    default=0,
                    min=0,
                    max=8192,
                    optional=True,
                    advanced=True,
                    tooltip="Output height in pixels (0 = match input mask).",
                ),
                io.Int.Input(
                    "target_frames",
                    default=0,
                    min=0,
                    max=100000,
                    optional=True,
                    advanced=True,
                    tooltip="Output frame count; extra frames repeat the last frame (0 = match input mask).",
                ),
                io.Boolean.Input(
                    "extra_overrides_skin",
                    default=False,
                    optional=True,
                    advanced=True,
                    tooltip="Let extra_mask edit pixels that skin_mask tried to protect (accessories in apparel_moved_mask and protect_mask stay locked).",
                ),
                io.Boolean.Input(
                    "save_mask_path",
                    default=True,
                    optional=True,
                    advanced=True,
                    tooltip="Save the prepared mask to a temporary file so Stream Decode & Save can stream it from disk and use less RAM.",
                ),
                io.Boolean.Input(
                    "skip_mask_tensor",
                    default=False,
                    optional=True,
                    advanced=True,
                    tooltip="When save_mask_path is on, write .rmk directly and return a 1x1x1 stub mask to save 0.5-1.8 GiB RAM (wire mask_path to downstream nodes).",
                ),
                io.Int.Input(
                    "post_temporal_smooth",
                    default=3,
                    min=0,
                    max=7,
                    optional=True,
                    advanced=True,
                    tooltip="Temporal median window applied after protect subtraction and post_subtract_grow/blur to stop 1-frame edge jitter and specks (0 = off, 3 = prev/cur/next).",
                ),
                io.Mask.Input(
                    "other_people_mask",
                    optional=True,
                    tooltip="Other tracked people mask from Foreground Gate; clamped before temporal_max and hard-subtracted after post_subtract_grow/blur to prevent halo bleed onto passersby.",
                ),
            ],
            hidden=[io.Hidden.unique_id],
            outputs=[
                io.Mask.Output(display_name="mask", tooltip="Prepared edit mask tensor."),
                io.String.Output(display_name="mask_path", tooltip="Path to the temp disk mask file (wire to Stream Decode & Save mask_path)."),
            ],
        )

    @classmethod
    def execute(
        cls,
        mask: torch.Tensor,
        grow: int = 42,
        blur: int = 21,
        threshold: float = 0.5,
        invert: bool = False,
        target_width: int = 0,
        target_height: int = 0,
        target_frames: int = 0,
        extra_mask: torch.Tensor | None = None,
        temporal_max: int = 5,
        skin_mask: torch.Tensor | None = None,
        protect_mask: torch.Tensor | None = None,
        protect_mask_2: torch.Tensor | None = None,
        apparel_moved_mask: torch.Tensor | None = None,
        gate_mask: torch.Tensor | None = None,
        extra_overrides_skin: bool = False,
        subtract_before: bool = True,
        subtract_after: bool = False,
        post_subtract_grow: int = 16,
        post_subtract_blur: int = 16,
        save_mask_path: bool = True,
        gate_grow: int = 12,
        gate_blur: int = 24,
        skip_mask_tensor: bool = False,
        post_temporal_smooth: int = 3,
        other_people_mask: torch.Tensor | None = None,
    ) -> io.NodeOutput:
        t0 = time.perf_counter()
        eff_skip_tensor = bool(skip_mask_tensor)
        if eff_skip_tensor and not save_mask_path:
            logger.warning("[MaskPrepFast] skip_mask_tensor=True ignored because save_mask_path=False.")
            eff_skip_tensor = False
        mask_path = ""
        node_key = cls._node_key() if save_mask_path else None
        if save_mask_path:
            _drain_pending_rmk_unlinks()
            tmp_dir = folder_paths.get_temp_directory()
            safe_id = re.sub(r"[^A-Za-z0-9_-]", "_", node_key) if node_key is not None else "anon"
            mask_path = os.path.join(tmp_dir, f"minimax_mask_{safe_id}_{time.time_ns()}_{next(_RMK_SEQ)}.rmk")
        pct_out: list[float] = []
        cov_out: list[float] = []
        out_mask = prep_mask_single_channel(
            mask,
            target_width=target_width,
            target_height=target_height,
            target_frames=target_frames,
            threshold=threshold,
            grow=grow,
            blur=blur,
            invert=invert,
            extra_mask=extra_mask,
            temporal_max=temporal_max,
            skin_mask=skin_mask,
            protect_mask=protect_mask,
            protect_mask_2=protect_mask_2,
            apparel_moved_mask=apparel_moved_mask,
            extra_overrides_skin=extra_overrides_skin,
            subtract_before=subtract_before,
            subtract_after=subtract_after,
            post_subtract_grow=post_subtract_grow,
            post_subtract_blur=post_subtract_blur,
            gate_mask=gate_mask,
            gate_grow=gate_grow,
            gate_blur=gate_blur,
            post_temporal_smooth=post_temporal_smooth,
            other_people_mask=other_people_mask,
            _rmk_out_path=mask_path or None,
            _pct_out=pct_out,
            _cov_out=cov_out,
            skip_out_tensor=eff_skip_tensor,
        )
        if save_mask_path and node_key is not None:
            size_bytes = file_size_safe(mask_path)
            evict_paths: list[str] = []
            with _LIVE_RMK_LOCK:
                prev = _MASK_FILE_STATE.get(node_key)
                gen = prev[1] if prev is not None else 1
                _MASK_FILE_STATE[node_key] = (mask_path, gen)
                live = _LIVE_RMK_FILES.setdefault(node_key, {})
                live[mask_path] = size_bytes
                total = sum(live.values())
                # Keep newest entry even if a single .rmk exceeds _MAX_LIVE_RMK_BYTES.
                while len(live) > 1 and total > _MAX_LIVE_RMK_BYTES:
                    old_path, old_sz = next(iter(live.items()))
                    live.pop(old_path, None)
                    total -= old_sz
                    evict_paths.append(old_path)
            for old_path in evict_paths:
                logger.warning(
                    "[MaskPrepFast] Evicting older cached .rmk (%s) to stay under %.1f GiB per-node cap.",
                    old_path,
                    _MAX_LIVE_RMK_BYTES / (1024 ** 3),
                )
                _unlink_rmk_quietly(old_path)
            # Detach view from input tensor so finalizing tracks this node's cache entry, not upstream mask.
            if out_mask is mask:
                out_mask = out_mask[:]
            # Keep .rmk alive while ComfyUI's cache holds out_mask; unlink on eviction/exit.
            # ponytail: cap only bounds disk under --cache-ram with 1x1x1 stubs; upgrade to LRU-aware cache invalidation if >4 GiB revert depth is needed.
            weakref.finalize(out_mask, _release_rmk, node_key, mask_path)
        if cov_out:
            pct = sum(cov_out) / len(cov_out) * 100.0
        elif pct_out:
            pct = pct_out[0]
        else:
            n_m = int(out_mask.shape[0]) if out_mask.ndim >= 1 else 0
            if n_m > 0:
                step = max(1, n_m // 16)
                pct = float((out_mask[::step] > 0.5).float().mean().item() * 100.0)
            else:
                pct = 0.0
        qa = _analyze_mask_qa(cov_out)
        qa_detail: str | None = None
        if qa is not None:
            qa_short, qa_detail = qa
            logger.warning("[MaskPrepFast] QA alert: %s", qa_detail)
        dur = format_duration_short(time.perf_counter() - t0)
        rmk_tag = " \u2022 rmk" if mask_path else ""
        if pct < 0.05:
            st_text, st_tone = f"EMPTY 0% \u2022 {dur}{rmk_tag}", "warn"
        elif pct > 99.5:
            st_text, st_tone = f"FULL 100% \u2022 {dur}{rmk_tag}", "warn"
        elif qa is not None:
            st_text, st_tone = f"{pct:.0f}% \u2022 {qa_short}", "warn"
        else:
            st_text, st_tone = f"{pct:.0f}% masked \u2022 {dur}{rmk_tag}", "info"
        return io.NodeOutput(out_mask, mask_path, ui=make_status_ui(st_text, st_tone, detail=qa_detail))


class MaskVideoPreviewFast(io.ComfyNode):
    """Streaming chunked GPU mask overlay preview or raw B&W mask MP4 saver."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MaskVideoPreviewFast",
            display_name="Mask Video Preview (Fast)",
            category="mask/minimax",
            is_output_node=True,
            inputs=[
                io.Mask.Input("mask", optional=True, tooltip="Mask to preview as a colored overlay or black-and-white video (optional when mask_path is wired)."),
                io.Float.Input(
                    "fps",
                    default=24.0,
                    min=0.1,
                    max=240.0,
                    step=0.1,
                    tooltip="Playback frame rate for the preview video.",
                ),
                io.String.Input(
                    "filename_prefix",
                    default="preview",
                    tooltip="Name prefix for the saved preview video file.",
                ),
                io.Boolean.Input(
                    "save_output",
                    default=False,
                    tooltip="Save to the output folder instead of the temporary preview folder.",
                ),
                io.String.Input(
                    "color",
                    default="8, 143, 143",
                    tooltip="Overlay tint color as 'R, G, B' (0-255 each).",
                ),
                io.Image.Input(
                    "video",
                    optional=True,
                    tooltip="Optional video frames to draw the mask over. Prefer source_video_path to save RAM.",
                ),
                io.String.Input(
                    "source_video_path",
                    force_input=True,
                    optional=True,
                    tooltip="Stream background frames directly from disk instead of keeping the full video in RAM.",
                ),
                io.Int.Input(
                    "crf",
                    default=23,
                    min=0,
                    max=51,
                    advanced=True,
                    tooltip="Video compression quality (lower = sharper, larger file).",
                ),
                io.Int.Input(
                    "min_dim",
                    default=512,
                    min=0,
                    max=4096,
                    optional=True,
                    advanced=True,
                    tooltip="Shrink the shorter preview edge to at most this many pixels for faster encoding (0 = full size).",
                ),
                io.Int.Input(
                    "frame_stride",
                    default=1,
                    min=1,
                    max=16,
                    optional=True,
                    advanced=True,
                    tooltip="Render every Nth frame to preview faster (1 = all frames, 2 = half the frames).",
                ),
                io.Boolean.Input(
                    "save_metadata",
                    default=True,
                    optional=True,
                    advanced=True,
                    tooltip="Embed workflow metadata in the preview MP4 and a sidecar PNG.",
                ),
                io.Boolean.Input(
                    "use_gpu_codec",
                    default=False,
                    optional=True,
                    advanced=True,
                    tooltip="Use NVIDIA hardware encoding if available. Off uses faster CPU encoding for previews.",
                ),
                io.Int.Input(
                    "active_frames",
                    default=0,
                    min=0,
                    max=100000,
                    optional=True,
                    advanced=True,
                    tooltip="Only preview the first N frames (0 = all frames).",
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
                io.String.Input(
                    "mask_path",
                    force_input=True,
                    optional=True,
                    tooltip="Optional .rmk disk mask path from Prep Mask (Fast) to stream without keeping the full float32 mask in RAM.",
                ),
            ],
            hidden=[io.Hidden.prompt, io.Hidden.extra_pnginfo],
            outputs=[io.String.Output(display_name="video_path", tooltip="Path to the rendered preview MP4.")],
        )

    @classmethod
    def execute(
        cls,
        mask: torch.Tensor | None = None,
        fps: float = 24.0,
        filename_prefix: str = "preview",
        crf: int = 23,
        save_output: bool = False,
        color: str = "8, 143, 143",
        video: torch.Tensor | None = None,
        active_frames: int = 0,
        save_metadata: bool = True,
        use_gpu_codec: bool = False,
        source_video_path: str | None = None,
        skip_first_frames: int = 0,
        min_dim: int = 512,
        frame_stride: int = 1,
        mask_path: str | None = None,
    ) -> io.NodeOutput:
        t0 = time.perf_counter()
        raw_mpath = str(mask_path).strip() if mask_path else ""
        use_mpath = bool(raw_mpath and os.path.isfile(raw_mpath))
        if raw_mpath and not use_mpath and is_mask_stub(mask):
            raise FileNotFoundError(f"MaskVideoPreviewFast: mask_path does not exist: {raw_mpath}")
        mask3 = None if use_mpath else _to_3d_mask(mask) if mask is not None else None
        use_path = bool(source_video_path and str(source_video_path).strip())
        if use_path:
            info = probe_video(str(source_video_path))
            src_w, src_h = int(info["width"]), int(info["height"])
        elif video is not None:
            video = _normalize_video(video)
            src_w, src_h = int(video.shape[2]), int(video.shape[1])
        elif use_mpath:
            r = RawMaskReader(raw_mpath)
            try:
                src_w, src_h = r.width, r.height
            finally:
                r.close()
        elif mask3 is not None:
            src_w, src_h = int(mask3.shape[2]), int(mask3.shape[1])
        else:
            raise ValueError("MaskVideoPreviewFast requires either mask_path or mask")

        w, h = _compute_preview_size(src_w, src_h, int(min_dim))

        folder_type = io.FolderType.output if save_output else io.FolderType.temp
        base_dir = folder_paths.get_output_directory() if save_output else folder_paths.get_temp_directory()
        prefix = expand_filename_prefix(filename_prefix or "preview")
        full_output_folder, filename, counter, subfolder, _ = folder_paths.get_save_image_path(
            prefix, base_dir, w, h
        )
        file = f"{filename}_{counter:05}_.mp4"
        out_path = os.path.join(full_output_folder, file)

        hidden = getattr(cls, "hidden", None)
        prompt = getattr(hidden, "prompt", None) if hidden is not None else None
        extra_pnginfo = getattr(hidden, "extra_pnginfo", None) if hidden is not None else None

        render_mask_preview_video(
            mask3,
            out_path,
            fps=fps,
            video=video,
            active_frames=active_frames,
            color=color,
            crf=crf,
            prompt=prompt,
            extra_pnginfo=extra_pnginfo,
            save_metadata=save_metadata,
            use_gpu_codec=use_gpu_codec,
            source_video_path=source_video_path,
            skip_first_frames=skip_first_frames,
            min_dim=min_dim,
            frame_stride=frame_stride,
            src_size=(src_w, src_h) if use_path else None,
            mask_path=raw_mpath or None,
        )
        dur = format_duration_short(time.perf_counter() - t0)
        sz = format_bytes_short(file_size_safe(out_path))
        pv = preview_with_status(
            ui.PreviewVideo([ui.SavedResult(file, subfolder, folder_type)]),
            f"{w}\u00d7{h} \u2022 {sz} \u2022 {dur}",
            "info",
        )
        return io.NodeOutput(out_path, ui=pv)
