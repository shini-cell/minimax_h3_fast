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
        save_packed_masks,
        video_identity,
    )

_YOLO_CACHE_LOCK = threading.Lock()
_YOLO_CACHE: tuple[str, Any] | None = None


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


def _yolo_f0_person_mask(
    yolo_model: Any,
    frame_rgb_u8: np.ndarray,
    imgsz: int = 640,
    conf: float = 0.25,
    device: torch.device | str | None = None,
) -> np.ndarray:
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
        return np.zeros((h, w), dtype=bool)
    boxes = r.boxes.xyxy.cpu().numpy()
    masks = r.masks.data.cpu().numpy()
    cx, cy = w * 0.5, h * 0.5
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    centers = np.column_stack(((boxes[:, 0] + boxes[:, 2]) * 0.5, (boxes[:, 1] + boxes[:, 3]) * 0.5))
    dists = np.sqrt(((centers[:, 0] - cx) / w) ** 2 + ((centers[:, 1] - cy) / h) ** 2)
    ti = int(np.argmax(areas * np.maximum(0.2, 1.0 - 1.2 * dists)))
    return cv2.resize(masks[ti], (w, h), interpolation=cv2.INTER_NEAREST) > 0.5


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
                    tooltip="YOLO segmentation checkpoint in models/ultralytics/ used to find the main person on frame 0.",
                ),
                io.Int.Input(
                    "yolo_imgsz",
                    default=640,
                    min=320,
                    max=1280,
                    step=32,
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
    ) -> io.NodeOutput:
        t0 = time.perf_counter()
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

        # 1) YOLO11l on f0 only
        ypath = _resolve_yolo_path(yolo_model)
        ym = _load_yolo(ypath, use_cache=keep_model_cached)
        f0_mask = _yolo_f0_person_mask(ym, frames_u8[0], imgsz=int(yolo_imgsz), conf=float(yolo_conf))
        if not keep_model_cached:
            del ym
            import gc
            gc.collect()
            trim_malloc()
            comfy.model_management.soft_empty_cache()

        if not f0_mask.any():
            if cpath is not None:
                save_packed_masks(cpath, {}, meta={"empty": True, "n": n, "h": h, "w": w}, prune_base_dir=get_cache_root())
            status = "miss" if cpath is not None else "off"
            return io.NodeOutput(
                torch.zeros((n, out_h, out_w), dtype=torch.float32, device=comfy.model_management.intermediate_device()),
                ui=make_cache_ui(status, (time.perf_counter() - t0) * 1000.0, file_size_safe(cpath) if cpath else 0),
            )

        # 2) Native SAM 3.1 forward + optional backward f0 fix (bit-packed splice)
        comfy.model_management.load_model_gpu(model)
        device = comfy.model_management.get_torch_device()
        dtype = model.model.get_dtype()
        sam3_model = model.model.diffusion_model
        init_t = torch.from_numpy(f0_mask.astype(np.float32)).unsqueeze(0).unsqueeze(1).to(device=device, dtype=dtype)
        fwd_indices = np.arange(0, n, stride, dtype=np.int64)
        n_fwd = len(fwd_indices)
        view_fwd = _Uint8CHWView(frames_u8, indices=None if (frames_are_strided or stride == 1) else fwd_indices)
        rev_len_est = min(max(1, int(backward_fix_frames) // stride), n_fwd) if backward_fix_frames > 0 else 0
        pbar = comfy.utils.ProgressBar(n_fwd + (rev_len_est if rev_len_est > 1 else 0))

        with _maybe_skip_fill_holes(bool(skip_fill_holes)):
            tr_fwd = sam3_model.forward_video(
                images=view_fwd,
                initial_masks=init_t,
                pbar=pbar,
                text_prompts=None,
                new_det_thresh=0.5,
                max_objects=1,
                detect_interval=0,
                target_device=device,
                target_dtype=dtype,
            )
            packed = tr_fwd.get("packed_masks")

            rev_len = min(max(1, int(backward_fix_frames) // stride), n_fwd) if backward_fix_frames > 0 else 0
            if packed is not None and rev_len > 1:
                from comfy.ldm.sam3.tracker import unpack_masks

                seed_idx = rev_len - 1
                seed_bin = unpack_masks(packed[seed_idx : seed_idx + 1, 0]).unsqueeze(1).float()
                if seed_bin.any():
                    seed_mask = F.interpolate(seed_bin, size=(h, w), mode="nearest").to(device=device, dtype=dtype)
                    rev_indices = (
                        np.arange(rev_len - 1, -1, -1, dtype=np.int64)
                        if frames_are_strided
                        else fwd_indices[:rev_len][::-1].copy()
                    )
                    view_rev = _Uint8CHWView(frames_u8, indices=rev_indices)
                    tr_rev = sam3_model.forward_video(
                        images=view_rev,
                        initial_masks=seed_mask,
                        pbar=pbar,
                        text_prompts=None,
                        new_det_thresh=0.5,
                        max_objects=1,
                        detect_interval=0,
                        target_device=device,
                        target_dtype=dtype,
                    )
                    packed_rev = tr_rev.get("packed_masks")
                    if packed_rev is not None and packed_rev.shape[0] == rev_len and packed_rev.any():
                        packed = packed.clone()
                        packed[:rev_len] = packed_rev.flip(0)

        if cpath is not None:
            if packed is None or packed.numel() == 0:
                save_packed_masks(cpath, {}, meta={"empty": True, "n": n, "h": h, "w": w}, prune_base_dir=get_cache_root())
            else:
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
