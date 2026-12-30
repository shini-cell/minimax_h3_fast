"""Zero-prompt foreground-person gate node: YOLO11l f0 -> native SAM 3.1 VideoTrack (fwd + bwd f0 fix).

Follows minimax_h3_fast RAM optimizations without forking ComfyUI core:
  - Streams frames as uint8 (or optional source_video_path) into a lazy slice view for SAM 3.1.
  - Splices forward + backward tracks directly in bit-packed uint8 space (never materializes 2x float32).
  - Unloads YOLO + SAM 3.1 by default (keep_model_cached=False).
  - Optional skip_fill_holes skips tracker.fill_holes_in_mask_scores CPU sync (~2.6% faster, IoU=0.9999).
"""

from __future__ import annotations

import contextlib
import math
import os
import subprocess
import tempfile
import threading
import time
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F

import comfy.model_management
import comfy.utils
import folder_paths
from comfy_api.latest import io
from comfy.ldm.sam3 import tracker as sam3_tracker

try:
    from ._ffmpeg import build_decode_video_cmd, check_interrupted, probe_video, read_exact_into, trim_malloc
    from ._mask_cache import (
        build_cache_key,
        cache_path,
        file_size_safe,
        get_cache_epoch,
        get_cache_root,
        load_packed_masks,
        make_cache_ui,
        model_patches_key,
        register_global_clear_hook,
        save_packed_masks,
        video_identity,
    )
except ImportError:
    from _ffmpeg import build_decode_video_cmd, check_interrupted, probe_video, read_exact_into, trim_malloc
    from _mask_cache import (
        build_cache_key,
        cache_path,
        file_size_safe,
        get_cache_epoch,
        get_cache_root,
        load_packed_masks,
        make_cache_ui,
        model_patches_key,
        register_global_clear_hook,
        save_packed_masks,
        video_identity,
    )

_YOLO_CACHE_LOCK = threading.Lock()
_YOLO_CACHE: tuple[str, Any] | None = None


def _clear_yolo_cache() -> None:
    global _YOLO_CACHE
    with _YOLO_CACHE_LOCK:
        old = _YOLO_CACHE
        _YOLO_CACHE = None
    if old is not None:
        _drop_yolo(old[1])


register_global_clear_hook(_clear_yolo_cache)
_FILL_HOLES_LOCK = threading.Lock()
_PACK_MASKS_LOCK = threading.Lock()

_TARGET_MODES = ("center_largest", "largest", "leftmost", "rightmost", "all_foreground")
_MAX_RESEEDS = 4
_RESEED_MIN_EMPTY_FRAMES = 4
_RESEED_MIN_AREA_FRAC = 0.002
_RESEED_PROBE_STRIDE = 4
_ALL_FG_MIN_REL_AREA = 0.35
_LEFT_RIGHT_MIN_REL_AREA = 0.15
_SAM31_MAX_MULTIPLEX = 16
_SHOT_CUT_MIN_LEN = 8
_SHOT_CUT_CORR_THRESH = 0.75
_SHOT_CUT_L1_THRESH = 0.14
_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


class _Uint8CHWView:
    """Lazy [N, 3, H, W] view backed by uint8 NHWC frames (4x less RAM than float32)."""

    def __init__(self, frames_u8: np.ndarray, indices: np.ndarray | None = None) -> None:
        self._frames = frames_u8
        self._indices = indices
        n = len(indices) if indices is not None else int(frames_u8.shape[0])
        h, w = int(frames_u8.shape[1]), int(frames_u8.shape[2])
        self.shape = (n, 3, h, w)
        self.device = torch.device("cpu")
        self.dtype = torch.float32

    def __getitem__(self, idx: slice | int) -> torch.Tensor:
        check_interrupted()
        if isinstance(idx, int):
            ri = int(self._indices[idx]) if self._indices is not None else idx
            arr = self._frames[ri : ri + 1]
        elif self._indices is not None:
            arr = self._frames[self._indices[idx]]
        else:
            arr = self._frames[idx]
        # [B, H, W, 3] uint8 -> [B, 3, H, W] float32 in [0, 1] for only the requested frame(s)
        return torch.from_numpy(np.ascontiguousarray(arr)).permute(0, 3, 1, 2).float().div_(255.0)


@contextlib.contextmanager
def _maybe_skip_fill_holes(skip: bool):
    if not skip:
        yield
        return
    with _FILL_HOLES_LOCK:
        orig = sam3_tracker.fill_holes_in_mask_scores
        sam3_tracker.fill_holes_in_mask_scores = lambda mask, max_area=0: mask
        try:
            yield
        finally:
            sam3_tracker.fill_holes_in_mask_scores = orig


def _resolve_yolo_path(name: str) -> str:
    if os.path.isfile(name):
        return name
    base = folder_paths.models_dir
    for sub in ("ultralytics", os.path.join("ultralytics", "segm"), "yolo"):
        cand = os.path.join(base, sub, name)
        if os.path.isfile(cand):
            return cand
    return name


def _load_yolo(path: str, use_cache: bool):
    global _YOLO_CACHE
    from ultralytics import YOLO

    with _YOLO_CACHE_LOCK:
        if use_cache and _YOLO_CACHE is not None and _YOLO_CACHE[0] == path:
            return _YOLO_CACHE[1]
        if not use_cache:
            _YOLO_CACHE = None
        model = YOLO(path)
        if use_cache:
            _YOLO_CACHE = (path, model)
        return model


_YOLO_EST_BYTES = int(1.5 * 1024**3)


def _yolo_person_masks(
    yolo_model: Any,
    frame_rgb_u8: np.ndarray,
    imgsz: int = 640,
    conf: float = 0.25,
    target_mode: str = "center_largest",
    device: torch.device | str | None = None,
) -> np.ndarray:
    """Detect person mask(s) on a single RGB uint8 frame. Returns [K, H, W] bool (K=0 if none)."""
    if target_mode not in _TARGET_MODES:
        raise ValueError(f"Unsupported target_mode: {target_mode!r} (expected one of {_TARGET_MODES})")
    run_device = torch.device(device) if device is not None else comfy.model_management.get_torch_device()
    comfy.model_management.free_memory(_YOLO_EST_BYTES, run_device)
    bgr = cv2.cvtColor(frame_rgb_u8, cv2.COLOR_RGB2BGR)
    r = yolo_model.predict(
        bgr,
        classes=[0],
        conf=conf,
        imgsz=imgsz,
        device=str(run_device),
        verbose=False,
        retina_masks=True,
    )[0]
    h, w = frame_rgb_u8.shape[:2]
    if r.boxes is None or len(r.boxes) == 0 or r.masks is None:
        return np.zeros((0, h, w), dtype=bool)
    boxes = r.boxes.xyxy.cpu().numpy()
    masks = r.masks.data.cpu().numpy()
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    if len(areas) == 0:
        return np.zeros((0, h, w), dtype=bool)
    max_area = float(areas.max())
    if target_mode == "center_largest":
        cx, cy = w * 0.5, h * 0.5
        centers = np.column_stack(((boxes[:, 0] + boxes[:, 2]) * 0.5, (boxes[:, 1] + boxes[:, 3]) * 0.5))
        dists = np.sqrt(((centers[:, 0] - cx) / w) ** 2 + ((centers[:, 1] - cy) / h) ** 2)
        picks = [int(np.argmax(areas * np.maximum(0.2, 1.0 - 1.2 * dists)))]
    elif target_mode == "largest":
        picks = [int(np.argmax(areas))]
    elif target_mode in ("leftmost", "rightmost"):
        keep = np.flatnonzero(areas >= _LEFT_RIGHT_MIN_REL_AREA * max_area)
        if len(keep) == 0:
            keep = np.array([int(np.argmax(areas))])
        xs = (boxes[keep, 0] + boxes[keep, 2]) * 0.5
        idx = int(np.argmin(xs) if target_mode == "leftmost" else np.argmax(xs))
        picks = [int(keep[idx])]
    else:  # all_foreground
        keep = np.flatnonzero(areas >= _ALL_FG_MIN_REL_AREA * max_area)
        if len(keep) == 0:
            keep = np.array([int(np.argmax(areas))])
        order = keep[np.argsort(-areas[keep])]
        picks = [int(i) for i in order[:_SAM31_MAX_MULTIPLEX]]

    out_masks: list[np.ndarray] = []
    for ti in picks:
        m = cv2.resize(masks[ti], (w, h), interpolation=cv2.INTER_NEAREST) > 0.5
        if m.any():
            out_masks.append(m)
    if not out_masks:
        return np.zeros((0, h, w), dtype=bool)
    return np.stack(out_masks, axis=0)


def _yolo_f0_person_mask(
    yolo_model: Any,
    frame_rgb_u8: np.ndarray,
    imgsz: int = 640,
    conf: float = 0.25,
    device: torch.device | str | None = None,
) -> np.ndarray:
    masks = _yolo_person_masks(yolo_model, frame_rgb_u8, imgsz=imgsz, conf=conf, target_mode="center_largest", device=device)
    if masks.shape[0] == 0:
        return np.zeros(frame_rgb_u8.shape[:2], dtype=bool)
    return masks[0]


def _drop_yolo(ym: Any) -> None:
    del ym
    import gc

    gc.collect()
    trim_malloc()
    comfy.model_management.soft_empty_cache()


def _union_packed_objects(packed: torch.Tensor) -> torch.Tensor:
    """Collapse [L, K, Hp, Wp] uint8 bit-packed masks to [L, 1, Hp, Wp] via bitwise OR."""
    if packed.shape[1] == 1:
        return packed
    u = packed[:, 0].clone()
    for oi in range(1, packed.shape[1]):
        u |= packed[:, oi]
    return u.unsqueeze(1)


def _packed_area_frac(packed_frame: torch.Tensor) -> float:
    """Foreground area fraction of one [K, Hp, Wp] bit-packed frame using popcount LUT."""
    u = packed_frame[0]
    if packed_frame.shape[0] > 1:
        u = u.clone()
        for oi in range(1, packed_frame.shape[0]):
            u |= packed_frame[oi]
    arr = u.detach().cpu().numpy()
    total_bits = arr.shape[0] * arr.shape[1] * 8
    if total_bits == 0:
        return 0.0
    return float(_POPCOUNT_LUT[arr].sum()) / float(total_bits)


def _find_empty_run(packed: torch.Tensor | None, min_empty: int, min_area_frac: float) -> int | None:
    """Return start index of first run of >= min_empty consecutive frames below min_area_frac."""
    if packed is None or packed.numel() == 0:
        return None
    run = 0
    for i in range(int(packed.shape[0])):
        if _packed_area_frac(packed[i]) < min_area_frac:
            run += 1
            if run >= min_empty:
                return i - min_empty + 1
        else:
            run = 0
    return None


class _EmptyTrackAbort(Exception):
    def __init__(self, drop_rel_idx: int, packed_prefix: torch.Tensor) -> None:
        super().__init__(f"empty track at relative frame {drop_rel_idx}")
        self.drop_rel_idx = drop_rel_idx
        self.packed_prefix = packed_prefix


@contextlib.contextmanager
def _watch_empty_track(
    enabled: bool,
    min_empty: int,
    min_area_frac: float,
    device: torch.device | None = None,
):
    """Wrap sam3_tracker.pack_masks to abort SAM 3.1 once min_empty consecutive frames go empty."""
    if not enabled:
        yield
        return
    orig_pack: Any = None
    idev = comfy.model_management.intermediate_device()
    prefix: list[torch.Tensor] = []
    empty_run = 0

    def _wrapped_pack(masks: torch.Tensor) -> torch.Tensor:
        nonlocal empty_run
        p = orig_pack(masks)
        # Only intercept SAM31Tracker per-frame [K, Hp, Wp] calls (not 4D SAM3Tracker calls).
        if p.ndim != 3:
            return p
        p_idev = p.detach().to(idev)
        prefix.append(p_idev)
        if _packed_area_frac(p_idev) < min_area_frac:
            empty_run += 1
            if empty_run >= min_empty:
                # Drain any prefetched backbone_stream work started earlier in this frame iteration.
                if device is not None and torch.device(device).type == "cuda" and torch.cuda.is_available():
                    torch.cuda.synchronize(device)
                raise _EmptyTrackAbort(len(prefix) - empty_run, torch.stack(prefix, dim=0))
        else:
            empty_run = 0
        return p_idev

    with _PACK_MASKS_LOCK:
        orig_pack = sam3_tracker.pack_masks
        sam3_tracker.pack_masks = _wrapped_pack
        try:
            yield
        finally:
            sam3_tracker.pack_masks = orig_pack


def _filter_seed_masks(masks: np.ndarray, min_area_frac: float) -> np.ndarray:
    if masks.shape[0] == 0:
        return masks
    total = float(masks.shape[1] * masks.shape[2])
    if min_area_frac <= 0.0 or total <= 0.0:
        return masks
    if float(masks.any(axis=0).sum()) / total < min_area_frac:
        return np.zeros((0, masks.shape[1], masks.shape[2]), dtype=bool)
    return masks


def _scan_next_seed(
    yolo_model: Any,
    frames_u8: np.ndarray,
    seg_indices: np.ndarray,
    imgsz: int,
    conf: float,
    target_mode: str,
    min_area_frac: float = _RESEED_MIN_AREA_FRAC,
    probe_stride: int = _RESEED_PROBE_STRIDE,
) -> tuple[int, np.ndarray] | None:
    """Coarse-to-fine YOLO forward scan returning (rel_idx, [K, H, W] bool) or None."""
    length = len(seg_indices)
    if length == 0:
        return None
    stride = max(1, int(probe_stride))
    probe_pts = list(range(0, length, stride))
    if probe_pts[-1] != length - 1:
        probe_pts.append(length - 1)
    prev_empty: int | None = None
    for idx in probe_pts:
        check_interrupted()
        raw = _yolo_person_masks(
            yolo_model,
            frames_u8[int(seg_indices[idx])],
            imgsz=imgsz,
            conf=conf,
            target_mode=target_mode,
        )
        hit = _filter_seed_masks(raw, min_area_frac)
        if hit.shape[0] > 0:
            if prev_empty is None or idx == prev_empty + 1:
                return idx, hit
            # Refine back frame-by-frame to exact first frame with a person.
            for r_idx in range(prev_empty + 1, idx):
                check_interrupted()
                r_raw = _yolo_person_masks(
                    yolo_model,
                    frames_u8[int(seg_indices[r_idx])],
                    imgsz=imgsz,
                    conf=conf,
                    target_mode=target_mode,
                )
                r_hit = _filter_seed_masks(r_raw, min_area_frac)
                if r_hit.shape[0] > 0:
                    return r_idx, r_hit
            return idx, hit
        prev_empty = idx
    return None


def _frame_hist_rgb(small_rgb: np.ndarray) -> np.ndarray:
    hists = [cv2.calcHist([small_rgb], [c], None, [16], [0, 256]).ravel() for c in range(3)]
    vec = np.concatenate(hists).astype(np.float32)
    s = float(vec.sum())
    if s > 0.0:
        vec /= s
    return vec


def _hist_corr(a: np.ndarray, b: np.ndarray) -> float:
    return float(cv2.compareHist(a, b, cv2.HISTCMP_CORREL))


def _detect_shot_cuts(
    frames_u8: np.ndarray,
    indices: np.ndarray | None = None,
    min_shot_len: int = _SHOT_CUT_MIN_LEN,
) -> list[tuple[int, int]]:
    """Fast RGB-histogram + L1 hard shot-cut splitter with 1-frame flash rejection."""
    n = len(indices) if indices is not None else int(frames_u8.shape[0])
    min_len = max(2, int(min_shot_len))
    if n < 2 * min_len:
        return [(0, n)]
    h, w = int(frames_u8.shape[1]), int(frames_u8.shape[2])
    step = max(1, min(h, w) // 64)
    thumbs = np.empty((n, 64, 64, 3), dtype=np.uint8)
    hists = np.empty((n, 48), dtype=np.float32)
    for i in range(n):
        ri = int(indices[i]) if indices is not None else i
        sub = frames_u8[ri, ::step, ::step]
        sm = cv2.resize(sub, (64, 64), interpolation=cv2.INTER_AREA)
        thumbs[i] = sm
        hists[i] = _frame_hist_rgb(sm)

    cuts: list[int] = []
    last_cut = 0
    for t in range(min_len, n - min_len + 1):
        if t - last_cut < min_len:
            continue
        corr_pc = _hist_corr(hists[t - 1], hists[t])
        l1_pc = float(np.mean(np.abs(thumbs[t].astype(np.int16) - thumbs[t - 1].astype(np.int16)))) / 255.0
        if not (corr_pc < _SHOT_CUT_CORR_THRESH and l1_pc > _SHOT_CUT_L1_THRESH):
            continue
        # Reject isolated 1-frame flash spikes: either t+1 reverts to t-1 (flash at t)
        # or t reverts to t-2 (flash at t-1).
        if t + 1 < n:
            corr_pn = _hist_corr(hists[t - 1], hists[t + 1])
            l1_pn = float(np.mean(np.abs(thumbs[t + 1].astype(np.int16) - thumbs[t - 1].astype(np.int16)))) / 255.0
            if corr_pn >= _SHOT_CUT_CORR_THRESH or l1_pn <= _SHOT_CUT_L1_THRESH * 0.7:
                continue
        if t >= 2:
            corr_p2c = _hist_corr(hists[t - 2], hists[t])
            l1_p2c = float(np.mean(np.abs(thumbs[t].astype(np.int16) - thumbs[t - 2].astype(np.int16)))) / 255.0
            if corr_p2c >= _SHOT_CUT_CORR_THRESH or l1_p2c <= _SHOT_CUT_L1_THRESH * 0.7:
                continue
        cuts.append(t)
        last_cut = t

    spans: list[tuple[int, int]] = []
    s = 0
    for c in cuts:
        spans.append((s, c))
        s = c
    spans.append((s, n))
    return spans


_MAX_DECODE_DIM = 1008


def _capped_dims(w: int, h: int, max_dim: int = _MAX_DECODE_DIM) -> tuple[int, int]:
    """Aspect-preserving downscale cap (rounded even; never upscales)."""
    if max_dim <= 0 or max(w, h) <= max_dim:
        return w, h
    scale = max_dim / float(max(w, h))
    nw = max(2, int(round(w * scale / 2.0)) * 2)
    nh = max(2, int(round(h * scale / 2.0)) * 2)
    return nw, nh


def _estimate_u8_frames(
    probe: dict[str, Any],
    target_fps: float,
    skip_first_frames: int,
    frame_load_cap: int,
) -> int:
    out_fps = float(target_fps) if target_fps and target_fps > 0 else float(probe.get("fps") or 24.0)
    dur = float(probe.get("duration") or 0.0)
    if dur > 0.0:
        est_total = int(math.ceil(dur * out_fps))
    elif probe.get("nb_frames"):
        src_fps = float(probe.get("fps") or out_fps)
        est_total = int(math.ceil(float(probe["nb_frames"]) * out_fps / max(src_fps, 1e-6)))
    else:
        est_total = frame_load_cap if frame_load_cap > 0 else 1
    est = max(1, est_total - max(0, int(skip_first_frames)))
    if frame_load_cap > 0:
        est = min(est, int(frame_load_cap))
    return max(1, est)


def _load_video_u8_counted(
    path: str,
    target_fps: float = 0.0,
    skip_first_frames: int = 0,
    frame_load_cap: int = 0,
    max_dim: int = _MAX_DECODE_DIM,
    frame_stride: int = 1,
) -> tuple[np.ndarray, int]:
    """Decode uint8 RGB frames into a pre-allocated buffer (zero np.stack 2x spike), dropping strided frames in-flight."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Could not open video: {path}")
    probe = probe_video(path)
    w, h = _capped_dims(int(probe["width"]), int(probe["height"]), max_dim=max_dim)
    if w <= 0 or h <= 0:
        raise ValueError(f"Invalid video dimensions ({w}x{h}) for {path}")
    stride = max(1, int(frame_stride))
    est_total = _estimate_u8_frames(probe, target_fps, skip_first_frames, frame_load_cap)
    est_kept = max(1, (est_total + stride - 1) // stride)

    cmd = build_decode_video_cmd(
        path,
        w,
        h,
        force_rate=float(target_fps) if target_fps and target_fps > 0 else 0.0,
        skip_first_frames=max(0, int(skip_first_frames)),
        frame_load_cap=max(0, int(frame_load_cap)),
        pix_fmt="rgb24",
    )
    frame_bytes = h * w * 3
    buf = np.empty((est_kept, h, w, 3), dtype=np.uint8)
    scratch = bytearray(frame_bytes)
    scratch_mv = memoryview(scratch)
    scratch_view = np.frombuffer(scratch, dtype=np.uint8).reshape(h, w, 3)
    overflow: list[np.ndarray] = []
    kept = 0
    total = 0
    stderr_file = tempfile.TemporaryFile()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=stderr_file)
    try:
        assert proc.stdout is not None
        while True:
            check_interrupted()
            if (total % stride) == 0:
                if kept < est_kept:
                    dst_mv = memoryview(buf[kept]).cast("B")
                    try:
                        got = read_exact_into(proc.stdout, dst_mv)
                    finally:
                        dst_mv.release()
                else:
                    got = read_exact_into(proc.stdout, scratch_mv)
                    if got == frame_bytes:
                        overflow.append(scratch_view.copy())
                if got == 0:
                    break
                if got != frame_bytes:
                    raise RuntimeError(f"ffmpeg emitted truncated frame ({got} != {frame_bytes} bytes)")
                kept += 1
            else:
                got = read_exact_into(proc.stdout, scratch_mv)
                if got == 0:
                    break
                if got != frame_bytes:
                    raise RuntimeError(f"ffmpeg emitted truncated frame ({got} != {frame_bytes} bytes)")
            total += 1
        proc.stdout.close()
        rc = proc.wait()
        if rc != 0:
            stderr_file.seek(0)
            err = stderr_file.read().decode(errors="replace").strip()
            raise RuntimeError(f"ffmpeg decode failed ({rc}): {err}")
    except BaseException:
        if proc.stdout is not None and not proc.stdout.closed:
            proc.stdout.close()
        if proc.poll() is None:
            proc.kill()
        proc.wait()
        raise
    finally:
        scratch_mv.release()
        stderr_file.close()
    if total == 0 or kept == 0:
        raise ValueError(f"No frames decoded from video: {path}")
    if overflow:
        out = np.empty((kept, h, w, 3), dtype=np.uint8)
        out[:est_kept] = buf
        for i, ov in enumerate(overflow):
            out[est_kept + i] = ov
        return out, total
    if kept < est_kept:
        # Copy only when significantly over-estimated to release excess pages.
        if (est_kept - kept) > max(4, est_kept // 10):
            return buf[:kept].copy(), total
        return buf[:kept], total
    return buf, total


def _default_load_video_u8(
    path: str,
    target_fps: float = 0.0,
    skip_first_frames: int = 0,
    frame_load_cap: int = 0,
    max_dim: int = _MAX_DECODE_DIM,
    frame_stride: int = 1,
) -> np.ndarray:
    """Decode uint8 RGB frames via LoadVideoFast's exact ffmpeg filterchain (fps -> trim -> frames:v)."""
    frames, _ = _load_video_u8_counted(
        path,
        target_fps=target_fps,
        skip_first_frames=skip_first_frames,
        frame_load_cap=frame_load_cap,
        max_dim=max_dim,
        frame_stride=frame_stride,
    )
    return frames


_load_video_u8 = _default_load_video_u8


_NATIVE_GATE_MAX_DIM = 288


def _native_gate_dims(h: int, w: int, max_dim: int = _NATIVE_GATE_MAX_DIM) -> tuple[int, int]:
    """Return compact aspect-preserving (h, w) matching SAM 3.1's low-res decoder grid."""
    gw, gh = _capped_dims(w, h, max_dim=max_dim)
    return gh, gw


def _unpack_packed_to_mask_chunked(
    packed: torch.Tensor | None,
    n_frames: int,
    h: int,
    w: int,
    feather_px: int = 0,
    chunk_size: int = 16,
) -> torch.Tensor:
    idev = comfy.model_management.intermediate_device()
    out = torch.zeros((n_frames, h, w), dtype=torch.float32, device=idev)
    if packed is None or packed.numel() == 0:
        return out
    from comfy.ldm.sam3.tracker import unpack_masks

    k = 0
    if feather_px > 0:
        k = int(feather_px) * 2 + 1
    for s in range(0, n_frames, chunk_size):
        e = min(s + chunk_size, n_frames)
        # Union all tracked objects in packed bit space (max_objects=1 normally)
        u = packed[s:e, 0]
        if packed.shape[1] > 1:
            u = u.clone()
            for oi in range(1, packed.shape[1]):
                u |= packed[s:e, oi]
        un = unpack_masks(u).unsqueeze(1).float()  # [C, 1, Hm, Wm]
        up = F.interpolate(un, size=(h, w), mode="bilinear", align_corners=False)[:, 0]
        if k > 0:
            up_np = up.cpu().numpy()
            up_np = np.stack([cv2.GaussianBlur(up_np[i], (k, k), 0) for i in range(up_np.shape[0])], axis=0)
            out[s:e] = torch.from_numpy(up_np).to(device=idev, dtype=torch.float32)
        else:
            out[s:e] = up.to(device=idev, dtype=torch.float32)
    return out


def _sam3_model_signature(model: Any) -> dict[str, str]:
    inner = getattr(model, "model", model)
    dm = getattr(inner, "diffusion_model", None)
    cfg = getattr(inner, "model_config", None)
    ckpt = getattr(model, "cached_patcher_init", None)
    ckpt_name = ""
    if isinstance(ckpt, (tuple, list)) and len(ckpt) >= 2 and isinstance(ckpt[1], (tuple, list)) and ckpt[1]:
        ckpt_name = os.path.basename(str(ckpt[1][0]))
    try:
        dtype = str(inner.get_dtype())
    except Exception:
        dtype = str(getattr(dm, "dtype", ""))
    return {
        "ckpt": ckpt_name,
        "inner_cls": type(inner).__name__,
        "dm_cls": type(dm).__name__ if dm is not None else "",
        "cfg_cls": type(cfg).__name__ if cfg is not None else "",
        "dtype": dtype,
    }


def _materialize_packed_gate(
    packed: torch.Tensor | None,
    fwd_indices: np.ndarray,
    n: int,
    h: int,
    w: int,
    feather_px: int,
) -> torch.Tensor:
    n_fwd = len(fwd_indices)
    out = _unpack_packed_to_mask_chunked(packed, n_fwd, h, w, feather_px=int(feather_px))
    stride = int(fwd_indices[1] - fwd_indices[0]) if n_fwd > 1 else (1 if n <= 1 else n)
    if stride > 1 and n_fwd > 0:
        full = torch.empty((n, h, w), dtype=torch.float32, device=out.device)
        for i in range(n_fwd):
            s0 = int(fwd_indices[i])
            s1 = int(fwd_indices[i + 1]) if i + 1 < n_fwd else n
            if i + 1 < n_fwd:
                full[s0] = out[i]
                for j in range(s0 + 1, s1):
                    full[j] = torch.maximum(out[i], out[i + 1])
            else:
                full[s0:s1] = out[i]
        out = full
    return out


class ForegroundGateFast(io.ComfyNode):
    """Main foreground-person gate via YOLO11l f0 + native SAM 3.1 VideoTrack (fwd + bwd f0 fix)."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="ForegroundGateFast",
            display_name="Foreground Gate (YOLO+SAM3.1 Fast)",
            category="mask/minimax",
            has_intermediate_output=True,
            search_aliases=["foreground", "person gate", "sam3 track", "yolo11"],
            inputs=[
                io.Model.Input("model", display_name="sam3_model", tooltip="Loaded SAM 3.1 model used to track the main person across frames."),
                io.Image.Input("image", display_name="image", optional=True, tooltip="Optional video frames. Prefer source_video_path to save RAM."),
                io.String.Input(
                    "source_video_path",
                    force_input=True,
                    optional=True,
                    tooltip="Video file path from Load Video (Fast). Reads frames directly from disk at up to 1008px to save RAM.",
                ),
                io.String.Input(
                    "yolo_model",
                    default="yolo11l-seg.pt",
                    advanced=True,
                    tooltip="YOLO segmentation checkpoint in models/ultralytics/ used to find the main person on frame 0.",
                ),
                io.Int.Input(
                    "yolo_imgsz",
                    default=640,
                    min=320,
                    max=1280,
                    step=32,
                    advanced=True,
                    tooltip="Image size used by YOLO when detecting the main person on frame 0.",
                ),
                io.Float.Input(
                    "yolo_conf",
                    default=0.25,
                    min=0.05,
                    max=0.95,
                    step=0.05,
                    tooltip="YOLO confidence cutoff. Lower catches harder poses; higher avoids background people.",
                ),
                io.Int.Input(
                    "backward_fix_frames",
                    default=16,
                    min=0,
                    max=64,
                    advanced=True,
                    tooltip="Re-track backward near the start of the clip to recover clothing cut off on frame 0 (0 = off).",
                ),
                io.Int.Input(
                    "feather_px",
                    default=0,
                    min=0,
                    max=16,
                    advanced=True,
                    tooltip="Soften the outer edge of the person mask in pixels (0 = sharp cut).",
                ),
                io.Boolean.Input(
                    "skip_fill_holes",
                    default=True,
                    advanced=True,
                    tooltip="Skip the slow hole-fill pass inside the tracker. Slightly faster with virtually identical masks.",
                ),
                io.Boolean.Input(
                    "keep_model_cached",
                    default=False,
                    advanced=True,
                    tooltip="Keep the YOLO model loaded in memory between runs. Turn off to free RAM before generation.",
                ),
                io.Int.Input(
                    "frame_stride",
                    default=1,
                    min=1,
                    max=4,
                    optional=True,
                    advanced=True,
                    tooltip="Track every Nth frame (1 = every frame, tightest; 2 = ~2x faster by blending neighbor frames).",
                ),
                io.Float.Input(
                    "target_fps",
                    default=0.0,
                    min=0.0,
                    max=120.0,
                    step=0.5,
                    optional=True,
                    advanced=True,
                    tooltip="Frame rate to read when using source_video_path (0 = video's native frame rate).",
                ),
                io.Int.Input(
                    "skip_first_frames",
                    default=0,
                    min=0,
                    max=100000,
                    optional=True,
                    advanced=True,
                    tooltip="Match Load Video (Fast) skip_first_frames when reading from source_video_path.",
                ),
                io.Int.Input(
                    "frame_load_cap",
                    default=0,
                    min=0,
                    max=100000,
                    optional=True,
                    advanced=True,
                    tooltip="Maximum number of frames to load from source_video_path (0 = all frames).",
                ),
                io.Boolean.Input(
                    "disk_cache",
                    default=True,
                    optional=True,
                    advanced=True,
                    tooltip="Save raw tracking masks to disk so reruns skip this node when you only change feathering, mask prep, or resolution.",
                ),
                io.Boolean.Input(
                    "output_native_res",
                    default=False,
                    optional=True,
                    advanced=True,
                    tooltip="When feather_px is 0, return a compact 288px-max mask to save RAM; Prep Mask (Fast) rescales it on GPU.",
                ),
                io.Combo.Input(
                    "target_mode",
                    options=list(_TARGET_MODES),
                    default="center_largest",
                    optional=True,
                    tooltip="Which detected person(s) to track: center_largest (default), largest, leftmost, rightmost, or all_foreground (up to 16 people).",
                ),
                io.Boolean.Input(
                    "reseed_on_empty",
                    default=True,
                    optional=True,
                    advanced=True,
                    tooltip="Recover empty intros and re-seed with YOLO if the tracked mask drops empty (e.g. relay dance exits).",
                ),
                io.Boolean.Input(
                    "reseed_on_shot_cut",
                    default=False,
                    optional=True,
                    advanced=True,
                    tooltip="Detect hard scene cuts before tracking and re-seed each shot independently (ignores brief 1-frame flashes).",
                ),
            ],
            outputs=[
                io.Mask.Output("fg_gate", tooltip="Main foreground person silhouette mask (wire to Prep Mask gate_mask)."),
            ],
        )

    @classmethod
    def fingerprint_inputs(cls, **kwargs):
        return get_cache_epoch("ForegroundGateFast")

    @classmethod
    def execute(
        cls,
        model,
        image=None,
        source_video_path: str | None = None,
        yolo_model: str = "yolo11l-seg.pt",
        yolo_imgsz: int = 640,
        yolo_conf: float = 0.25,
        backward_fix_frames: int = 16,
        feather_px: int = 0,
        skip_fill_holes: bool = True,
        keep_model_cached: bool = False,
        frame_stride: int = 1,
        target_fps: float = 0.0,
        skip_first_frames: int = 0,
        frame_load_cap: int = 0,
        disk_cache: bool = True,
        output_native_res: bool = False,
        target_mode: str = "center_largest",
        reseed_on_empty: bool = True,
        reseed_on_shot_cut: bool = False,
    ) -> io.NodeOutput:
        t0 = time.perf_counter()
        mode = str(target_mode or "center_largest")
        if mode not in _TARGET_MODES:
            raise ValueError(f"Unsupported target_mode: {mode!r} (expected one of {_TARGET_MODES})")
        use_path = bool(source_video_path and str(source_video_path).strip())
        src_path = str(source_video_path).strip() if use_path else ""
        if not use_path and image is None:
            raise ValueError("ForegroundGateFast requires either source_video_path or image")

        cap_n = int(frame_load_cap)
        src_img = None
        if not use_path:
            src_img = image[:cap_n] if cap_n > 0 and image.shape[0] > cap_n else image

        stride = max(1, int(frame_stride))
        cpath: str | None = None
        if disk_cache:
            vid_id = video_identity(
                src_path if use_path else None,
                src_img,
                target_fps=target_fps,
                skip_first_frames=skip_first_frames,
                frame_load_cap=frame_load_cap,
            )
            if vid_id is not None:
                key = build_cache_key(
                    "ForegroundGateFast",
                    {
                        "vid": vid_id,
                        "sam3": _sam3_model_signature(model),
                        "patches_uuid": model_patches_key(model),
                        "yolo_model": yolo_model,
                        "yolo_imgsz": int(yolo_imgsz),
                        "yolo_conf": round(float(yolo_conf), 6),
                        "backward_fix_frames": int(backward_fix_frames),
                        "skip_fill_holes": bool(skip_fill_holes),
                        "frame_stride": stride,
                        "max_decode_dim": _MAX_DECODE_DIM if use_path else 0,
                        "target_mode": mode,
                        "reseed_on_empty": bool(reseed_on_empty),
                        "reseed_on_shot_cut": bool(reseed_on_shot_cut),
                    },
                )
                cpath = cache_path("ForegroundGateFast", key)
                loaded = load_packed_masks(cpath)
                if loaded is not None:
                    got, meta = loaded
                    if "n" in meta:
                        n_cached = int(meta["n"])
                        if "h" in meta and "w" in meta:
                            h_hit, w_hit = int(meta["h"]), int(meta["w"])
                        elif use_path:
                            probe = probe_video(src_path)
                            w_hit, h_hit = _capped_dims(int(probe["width"]), int(probe["height"]))
                        else:
                            h_hit, w_hit = int(src_img.shape[1]), int(src_img.shape[2])
                        out_h, out_w = (
                            _native_gate_dims(h_hit, w_hit)
                            if (output_native_res and int(feather_px) == 0)
                            else (h_hit, w_hit)
                        )
                        if meta.get("empty"):
                            idev = comfy.model_management.intermediate_device()
                            return io.NodeOutput(
                                torch.zeros((n_cached, out_h, out_w), dtype=torch.float32, device=idev),
                                ui=make_cache_ui("hit", (time.perf_counter() - t0) * 1000.0, file_size_safe(cpath)),
                            )
                        if "packed" in got and "fwd_indices" in meta:
                            fwd_idx = np.asarray(meta["fwd_indices"], dtype=np.int64)
                            return io.NodeOutput(
                                _materialize_packed_gate(got["packed"], fwd_idx, n_cached, out_h, out_w, int(feather_px)),
                                ui=make_cache_ui("hit", (time.perf_counter() - t0) * 1000.0, file_size_safe(cpath)),
                            )

        frames_are_strided = False
        if use_path:
            if stride > 1 and _load_video_u8 is _default_load_video_u8:
                frames_u8, n = _load_video_u8_counted(
                    src_path,
                    target_fps=float(target_fps),
                    skip_first_frames=int(skip_first_frames),
                    frame_load_cap=int(frame_load_cap),
                    frame_stride=stride,
                )
                frames_are_strided = True
            else:
                frames_u8 = _load_video_u8(
                    src_path,
                    target_fps=float(target_fps),
                    skip_first_frames=int(skip_first_frames),
                    frame_load_cap=int(frame_load_cap),
                )
                n = int(frames_u8.shape[0])
        else:
            # Slice to required frames before uint8 conversion so tail-pad frames are never tracked
            frames_u8 = (src_img[..., :3].detach().cpu().clamp(0.0, 1.0).numpy() * 255.0).round().astype(np.uint8)
            n = int(frames_u8.shape[0])

        h, w = int(frames_u8.shape[1]), int(frames_u8.shape[2])
        out_h, out_w = (
            _native_gate_dims(h, w)
            if (output_native_res and int(feather_px) == 0)
            else (h, w)
        )
        if n == 0:
            return io.NodeOutput(
                torch.zeros((0, out_h, out_w), dtype=torch.float32, device=comfy.model_management.intermediate_device()),
                ui=make_cache_ui("off", (time.perf_counter() - t0) * 1000.0, 0),
            )

        # 1) Plan shot spans + seed / track / optional empty-track re-seed
        fwd_indices = np.arange(0, n, stride, dtype=np.int64)
        n_fwd = len(fwd_indices)
        sample_u8_indices = np.arange(n_fwd, dtype=np.int64) if (frames_are_strided or stride == 1) else fwd_indices
        shots = (
            _detect_shot_cuts(
                frames_u8,
                indices=None if (frames_are_strided or stride == 1) else sample_u8_indices,
                min_shot_len=max(2, _SHOT_CUT_MIN_LEN // stride),
            )
            if reseed_on_shot_cut
            else [(0, n_fwd)]
        )

        ypath = _resolve_yolo_path(yolo_model)
        ym: Any = None
        packed_all: torch.Tensor | None = None
        idev = comfy.model_management.intermediate_device()
        device = comfy.model_management.get_torch_device()
        dtype = model.model.get_dtype()
        sam3_model = model.model.diffusion_model
        use_abort_hook = bool(reseed_on_empty) and hasattr(getattr(sam3_model, "tracker", None), "track_video_with_detection")
        rev_len_target = max(1, int(backward_fix_frames) // stride) if backward_fix_frames > 0 else 0
        pbar = comfy.utils.ProgressBar(n_fwd + (min(rev_len_target, n_fwd) if rev_len_target > 1 else 0))
        reseeds_used = 0
        reseed_frames: list[int] = []
        intro_skip_t: int | None = None

        from comfy.ldm.sam3.tracker import unpack_masks

        def _ensure_yolo():
            nonlocal ym
            if ym is None:
                ym = _load_yolo(ypath, use_cache=keep_model_cached)
            return ym

        def _release_yolo():
            nonlocal ym
            if not keep_model_cached and ym is not None:
                old = ym
                ym = None
                _drop_yolo(old)

        def _write_packed_slice(start_abs: int, seg_packed: torch.Tensor) -> None:
            nonlocal packed_all
            seg_u8 = seg_packed.detach().to(device=idev, dtype=torch.uint8)
            seg_len = int(seg_u8.shape[0])
            if seg_len == 0:
                return
            if packed_all is None:
                if start_abs == 0 and seg_len == n_fwd:
                    packed_all = seg_u8.clone()
                    return
                packed_all = torch.zeros((n_fwd, 1, seg_u8.shape[2], seg_u8.shape[3]), dtype=torch.uint8, device=idev)
            end_abs = min(n_fwd, start_abs + seg_len)
            packed_all[start_abs:end_abs] = seg_u8[: end_abs - start_abs]

        def _run_backward_fix(cur_s: int, packed_sub: torch.Tensor, valid_len: int) -> torch.Tensor:
            orig_k = int(packed_sub.shape[1])
            rev_len = min(rev_len_target, valid_len) if rev_len_target > 1 else 0
            if rev_len <= 1:
                return _union_packed_objects(packed_sub)
            seed_idx = rev_len - 1
            seed_masks: list[torch.Tensor] = []
            for oi in range(orig_k):
                sb = unpack_masks(packed_sub[seed_idx : seed_idx + 1, oi]).unsqueeze(1).float()
                if sb.any():
                    seed_masks.append(F.interpolate(sb, size=(h, w), mode="nearest"))
            if not seed_masks:
                return _union_packed_objects(packed_sub)
            seed_mask = torch.cat(seed_masks, dim=0).to(device=device, dtype=dtype)
            k_active = int(seed_mask.shape[0])
            rev_indices = sample_u8_indices[cur_s : cur_s + rev_len][::-1].copy()
            view_rev = _Uint8CHWView(frames_u8, indices=rev_indices)
            pbar.total = max(pbar.total, pbar.current + rev_len)
            tr_rev = sam3_model.forward_video(
                images=view_rev,
                initial_masks=seed_mask,
                pbar=pbar,
                text_prompts=None,
                new_det_thresh=0.5,
                max_objects=k_active,
                detect_interval=0,
                target_device=device,
                target_dtype=dtype,
            )
            packed_rev = tr_rev.get("packed_masks")
            unioned = _union_packed_objects(packed_sub)
            if packed_rev is not None and packed_rev.shape[0] == rev_len and packed_rev.any():
                rev_u = _union_packed_objects(packed_rev).flip(0).to(device=unioned.device, dtype=unioned.dtype)
                unioned = unioned.clone()
                if k_active == orig_k:
                    unioned[:rev_len] = rev_u
                else:
                    # Preserve objects that vanished before seed_idx while fixing surviving tracks.
                    unioned[:rev_len] |= rev_u
            return unioned

        try:
            with _maybe_skip_fill_holes(bool(skip_fill_holes)):
                for shot_idx, (shot_s, shot_e) in enumerate(shots):
                    ym_cur = _ensure_yolo()
                    if reseed_on_empty:
                        seed_hit = _scan_next_seed(
                            ym_cur,
                            frames_u8,
                            sample_u8_indices[shot_s:shot_e],
                            imgsz=int(yolo_imgsz),
                            conf=float(yolo_conf),
                            target_mode=mode,
                            min_area_frac=_RESEED_MIN_AREA_FRAC,
                        )
                        if seed_hit is None:
                            _release_yolo()
                            continue
                        rel_seed, init_masks = seed_hit
                        cur_s = shot_s + rel_seed
                        if shot_idx == 0 and cur_s > 0:
                            intro_skip_t = int(fwd_indices[cur_s])
                    else:
                        init_masks = _yolo_person_masks(
                            ym_cur,
                            frames_u8[int(sample_u8_indices[shot_s])],
                            imgsz=int(yolo_imgsz),
                            conf=float(yolo_conf),
                            target_mode=mode,
                        )
                        if init_masks.shape[0] == 0:
                            _release_yolo()
                            continue
                        cur_s = shot_s
                    _release_yolo()

                    while cur_s < shot_e:
                        comfy.model_management.load_model_gpu(model)
                        k_init = int(init_masks.shape[0])
                        init_t = torch.from_numpy(init_masks.astype(np.float32)).unsqueeze(1).to(device=device, dtype=dtype)
                        use_full_view = (frames_are_strided or stride == 1) and cur_s == 0 and shot_e == n_fwd
                        view_fwd = _Uint8CHWView(frames_u8, indices=None if use_full_view else sample_u8_indices[cur_s:shot_e])

                        aborted = False
                        drop_abs = shot_e
                        valid_len = 0
                        packed_sub: torch.Tensor | None = None
                        try:
                            pbar.total = max(pbar.total, pbar.current + (shot_e - cur_s))
                            with _watch_empty_track(use_abort_hook, _RESEED_MIN_EMPTY_FRAMES, _RESEED_MIN_AREA_FRAC, device=device):
                                tr_fwd = sam3_model.forward_video(
                                    images=view_fwd,
                                    initial_masks=init_t,
                                    pbar=pbar,
                                    text_prompts=None,
                                    new_det_thresh=0.5,
                                    max_objects=k_init,
                                    detect_interval=0,
                                    target_device=device,
                                    target_dtype=dtype,
                                )
                            packed_sub = tr_fwd.get("packed_masks")
                            if reseed_on_empty and packed_sub is not None and packed_sub.numel() > 0:
                                drop_rel = _find_empty_run(packed_sub, _RESEED_MIN_EMPTY_FRAMES, _RESEED_MIN_AREA_FRAC)
                                if drop_rel is not None:
                                    aborted = True
                                    drop_abs = cur_s + drop_rel
                                    valid_len = drop_rel
                                else:
                                    valid_len = int(packed_sub.shape[0])
                            elif packed_sub is not None:
                                valid_len = int(packed_sub.shape[0])
                        except _EmptyTrackAbort as exc:
                            aborted = True
                            packed_sub = exc.packed_prefix
                            valid_len = exc.drop_rel_idx
                            drop_abs = cur_s + exc.drop_rel_idx

                        if packed_sub is not None and packed_sub.numel() > 0:
                            packed_fixed = _run_backward_fix(cur_s, packed_sub, valid_len)
                            _write_packed_slice(cur_s, packed_fixed)

                        if not aborted or reseeds_used >= _MAX_RESEEDS:
                            break
                        scan_start = max(drop_abs, cur_s + 1)
                        if scan_start >= shot_e:
                            break
                        ym_cur = _ensure_yolo()
                        next_hit = _scan_next_seed(
                            ym_cur,
                            frames_u8,
                            sample_u8_indices[scan_start:shot_e],
                            imgsz=int(yolo_imgsz),
                            conf=float(yolo_conf),
                            target_mode=mode,
                            min_area_frac=_RESEED_MIN_AREA_FRAC,
                        )
                        _release_yolo()
                        if next_hit is None:
                            break
                        rel_next, next_masks = next_hit
                        cur_s = scan_start + rel_next
                        init_masks = next_masks
                        reseeds_used += 1
                        reseed_frames.append(int(fwd_indices[cur_s]))
        finally:
            _release_yolo()
        del frames_u8
        packed = packed_all
        if reseed_frames or len(shots) > 1 or intro_skip_t is not None:
            parts: list[str] = []
            if len(shots) > 1:
                parts.append(f"shots={len(shots)}")
            if intro_skip_t is not None:
                parts.append(f"intro_seed=t{intro_skip_t}")
            if reseed_frames:
                parts.append(f"reseeded {len(reseed_frames)}x ({','.join(f't={t}' for t in reseed_frames)})")
            print(f"[ForegroundGateFast] {' '.join(parts)}")

        if packed is None or packed.numel() == 0:
            if cpath is not None:
                save_packed_masks(cpath, {}, meta={"empty": True, "n": n, "h": h, "w": w}, prune_base_dir=get_cache_root())
            status = "miss" if cpath is not None else "off"
            return io.NodeOutput(
                torch.zeros((n, out_h, out_w), dtype=torch.float32, device=comfy.model_management.intermediate_device()),
                ui=make_cache_ui(status, (time.perf_counter() - t0) * 1000.0, file_size_safe(cpath) if cpath else 0),
            )

        if cpath is not None:
            save_packed_masks(
                cpath,
                {"packed": packed.detach().cpu().to(torch.uint8)},
                meta={"empty": False, "n": n, "h": h, "w": w, "n_fwd": n_fwd, "fwd_indices": fwd_indices.tolist()},
                prune_base_dir=get_cache_root(),
            )

        out = _materialize_packed_gate(packed, fwd_indices, n, out_h, out_w, int(feather_px))
        if not keep_model_cached:
            comfy.model_management.soft_empty_cache()
        status = "miss" if cpath is not None else "off"
        return io.NodeOutput(
            out,
            ui=make_cache_ui(status, (time.perf_counter() - t0) * 1000.0, file_size_safe(cpath) if cpath else 0),
        )
