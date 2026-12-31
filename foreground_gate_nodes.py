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
_REID_CACHE_LOCK = threading.Lock()
_REID_CACHE: Any | None = None


def _clear_yolo_cache() -> None:
    global _YOLO_CACHE
    with _YOLO_CACHE_LOCK:
        old = _YOLO_CACHE
        _YOLO_CACHE = None
    if old is not None:
        _drop_yolo(old[1])


def _clear_reid_cache() -> None:
    global _REID_CACHE
    with _REID_CACHE_LOCK:
        old = _REID_CACHE
        _REID_CACHE = None
    if old is not None:
        _drop_yolo(old)


register_global_clear_hook(_clear_yolo_cache)
register_global_clear_hook(_clear_reid_cache)
_FILL_HOLES_LOCK = threading.Lock()
_SAM31_MEM_LOCK = threading.Lock()


@contextlib.contextmanager
def _patch_sam31_empty_slot_mem(enable: bool = True):
    """Fix sam3#661: unused multiplex slots get 0.0 (p=0.5) instead of bias (-1.0, p=0.0) in memory encoder."""
    if not enable or not hasattr(sam3_tracker, "SAM31Tracker"):
        yield
        return
    cls = sam3_tracker.SAM31Tracker
    with _SAM31_MEM_LOCK:
        orig_enc = cls._encode_new_memory

        def _wrapped_enc(self, pix_feat, pred_masks_high_res, object_score_logits, is_mask_from_pts=False,
                         multiplex_state=None, is_conditioning=False, cond_obj_mask=None):
            if multiplex_state is None:
                return orig_enc(self, pix_feat, pred_masks_high_res, object_score_logits,
                                is_mask_from_pts=is_mask_from_pts, multiplex_state=multiplex_state,
                                is_conditioning=is_conditioning, cond_obj_mask=cond_obj_mask)
            valid = multiplex_state.get_valid_object_mask()  # [num_buckets, M]
            if valid.all():
                return orig_enc(self, pix_feat, pred_masks_high_res, object_score_logits,
                                is_mask_from_pts=is_mask_from_pts, multiplex_state=multiplex_state,
                                is_conditioning=is_conditioning, cond_obj_mask=cond_obj_mask)
            bias = float(getattr(self, "sigmoid_bias_for_mem_enc", -1.0))
            m_slots = int(multiplex_state.multiplex_count)

            def _pre_hook(_mod, args, kwargs):
                # forward(image_features, mask_for_mem, skip_mask_sigmoid=False)
                if len(args) >= 2 and isinstance(args[1], torch.Tensor) and args[1].shape[1] >= m_slots:
                    mux_in = args[1].clone()
                    inv = (~valid).to(device=mux_in.device)
                    mux_in[:, :m_slots][inv] = bias
                    return (args[0], mux_in) + args[2:], kwargs
                if "mask_for_mem" in kwargs and isinstance(kwargs["mask_for_mem"], torch.Tensor):
                    mux_in = kwargs["mask_for_mem"].clone()
                    if mux_in.shape[1] >= m_slots:
                        inv = (~valid).to(device=mux_in.device)
                        mux_in[:, :m_slots][inv] = bias
                        new_kw = dict(kwargs)
                        new_kw["mask_for_mem"] = mux_in
                        return args, new_kw
                return args, kwargs

            handle = self.maskmem_backbone.register_forward_pre_hook(_pre_hook, with_kwargs=True)
            try:
                return orig_enc(self, pix_feat, pred_masks_high_res, object_score_logits,
                                is_mask_from_pts=is_mask_from_pts, multiplex_state=multiplex_state,
                                is_conditioning=is_conditioning, cond_obj_mask=cond_obj_mask)
            finally:
                handle.remove()

        cls._encode_new_memory = _wrapped_enc
        try:
            yield
        finally:
            cls._encode_new_memory = orig_enc
_PACK_MASKS_LOCK = threading.Lock()

_TARGET_MODES = ("center_largest", "largest", "leftmost", "rightmost", "all_foreground")
_MAX_RESEEDS = 4
_RESEED_MIN_EMPTY_FRAMES = 4
_RESEED_MIN_AREA_FRAC = 0.002
_TRACK_EMPTY_MIN_AREA_FRAC = 0.0002
_RESEED_PROBE_STRIDE = 4
_ALL_FG_MIN_REL_AREA = 0.35
_LEFT_RIGHT_MIN_REL_AREA = 0.15
_DISTRACTOR_MIN_REL_AREA = 0.10
_DISTRACTOR_MAX_OBJECTS = 8
_SAM31_MAX_MULTIPLEX = 16
_SHOT_CUT_MIN_LEN = 8
_SHOT_CUT_CORR_THRESH = 0.75
_SHOT_CUT_L1_THRESH = 0.14
_REID_MODEL_ID = "facebook/dinov2-small"
_REID_MATCH_THRESH = 0.62
_REID_MIN_POS = 0.55
_REID_NEG_MARGIN = 0.015
_REID_ABORT_POS = 0.45
_REID_ABORT_NEG_MARGIN = 0.0
_REID_ABORT_NEG_FLOOR = 0.70
_REID_SWAP_MARGIN = 0.05
_REID_AREA_JUMP_FRAC = 0.35
_REID_COOLDOWN_FRAMES = 6
_REID_MAX_NEG_PROTOTYPES = 24
_REID_MAX_POS_PROTOTYPES = 8
_NEWCOMER_PROBE_STRIDE = 12
_NEWCOMER_IOU_THRESH = 0.20
_MAX_NEWCOMER_RESEEDS = 6
_CLEAN_SEED_OFFSETS = (0, 8, 16, 24)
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
    include_distractors: bool = False,
) -> np.ndarray:
    """Detect person mask(s) on a single RGB uint8 frame. Returns [K, H, W] bool (K=0 if none).

    When include_distractors=True in single-target modes, slot 0 is the target and
    slots 1..K-1 are other detected people (>= 0.10 * max_area, total K <= 8).
    """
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

    if include_distractors and target_mode != "all_foreground" and picks:
        target_i = picks[0]
        dist_keep = [
            int(i)
            for i in np.flatnonzero(areas >= _DISTRACTOR_MIN_REL_AREA * max_area)
            if int(i) != target_i
        ]
        dist_keep.sort(key=lambda i: float(areas[i]), reverse=True)
        picks = [target_i] + dist_keep[: _DISTRACTOR_MAX_OBJECTS - 1]

    out_masks: list[np.ndarray] = []
    for idx_pos, ti in enumerate(picks):
        m = cv2.resize(masks[ti], (w, h), interpolation=cv2.INTER_NEAREST) > 0.5
        if m.any():
            out_masks.append(m)
        elif idx_pos == 0 and include_distractors and target_mode != "all_foreground":
            return np.zeros((0, h, w), dtype=bool)
    if not out_masks:
        return np.zeros((0, h, w), dtype=bool)
    return np.stack(out_masks, axis=0)


_default_yolo_person_masks = _yolo_person_masks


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


def _load_reid_model(use_cache: bool, device: torch.device | str | None = None) -> Any | None:
    """Load lightweight DINOv2-small ReID backbone (~86 MB VRAM). Returns None if unavailable."""
    global _REID_CACHE
    run_dev = torch.device(device) if device is not None else comfy.model_management.get_torch_device()
    with _REID_CACHE_LOCK:
        if use_cache and _REID_CACHE is not None:
            return _REID_CACHE
        if not use_cache:
            _REID_CACHE = None
    try:
        from transformers import AutoModel

        model = AutoModel.from_pretrained(_REID_MODEL_ID).eval()
        if run_dev.type == "cuda":
            model = model.to(device=run_dev, dtype=torch.float16)
        else:
            model = model.to(device=run_dev, dtype=torch.float32)
    except Exception:
        return None
    if use_cache:
        with _REID_CACHE_LOCK:
            _REID_CACHE = model
    return model


def _letterbox_masked_crop(rgb_u8: np.ndarray, mask: np.ndarray, size: int = 224) -> np.ndarray:
    ys, xs = np.where(mask)
    if len(ys) == 0:
        return np.full((size, size, 3), (124, 116, 104), dtype=np.uint8)
    h, w = rgb_u8.shape[:2]
    y0, y1 = max(0, int(ys.min()) - 4), min(h, int(ys.max()) + 5)
    x0, x1 = max(0, int(xs.min()) - 4), min(w, int(xs.max()) + 5)
    crop = rgb_u8[y0:y1, x0:x1].copy()
    cm = mask[y0:y1, x0:x1]
    crop[~cm] = (124, 116, 104)
    ch, cw = crop.shape[:2]
    scale = size / float(max(ch, cw, 1))
    nh, nw = max(1, int(round(ch * scale))), max(1, int(round(cw * scale)))
    resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), (124, 116, 104), dtype=np.uint8)
    oy, ox = (size - nh) // 2, (size - nw) // 2
    canvas[oy : oy + nh, ox : ox + nw] = resized
    return canvas


def _torso_color_feat(rgb_u8: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """L2-normalized Hellinger HS + Lab histogram on outfit band (18%..72% height) of masked pixels."""
    ys, _ = np.where(mask)
    if len(ys) < 32:
        return np.zeros(144, dtype=np.float32)
    ymin, ymax = int(ys.min()), int(ys.max())
    bh = max(1, ymax - ymin)
    t0, t1 = ymin + int(0.18 * bh), ymin + int(0.72 * bh)
    band = mask.copy()
    band[:t0, :] = False
    band[t1:, :] = False
    pts = rgb_u8[band] if int(band.sum()) >= 32 else rgb_u8[mask]
    pts_img = pts.reshape(-1, 1, 3)
    hsv = cv2.cvtColor(pts_img, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(pts_img, cv2.COLOR_RGB2LAB)
    h_hs = cv2.calcHist([hsv], [0, 1], None, [16, 5], [0, 180, 0, 256]).ravel().astype(np.float32)
    h_ab = cv2.calcHist([lab], [1, 2], None, [8, 8], [0, 256, 0, 256]).ravel().astype(np.float32)
    h_hs = np.sqrt(np.maximum(0.0, h_hs / max(float(h_hs.sum()), 1e-6)))
    h_ab = np.sqrt(np.maximum(0.0, h_ab / max(float(h_ab.sum()), 1e-6)))
    v = np.concatenate([h_hs, h_ab])
    nrm = float(np.linalg.norm(v))
    return v / nrm if nrm > 1e-6 else v


def _reid_embed_masks(
    reid_model: Any | None,
    rgb_u8: np.ndarray,
    masks: list[np.ndarray],
    device: torch.device | str | None = None,
) -> tuple[np.ndarray | None, np.ndarray]:
    """Return (dino_embs [M, 768] | None, color_embs [M, 144]) for non-empty bool masks."""
    m_cnt = len(masks)
    if m_cnt == 0:
        return None, np.zeros((0, 144), dtype=np.float32)
    cfeats = np.stack([_torso_color_feat(rgb_u8, m) for m in masks], axis=0)
    if reid_model is None:
        return None, cfeats
    run_dev = next(reid_model.parameters()).device
    run_dtype = next(reid_model.parameters()).dtype
    crops = [_letterbox_masked_crop(rgb_u8, m) for m in masks]
    x = torch.from_numpy(np.stack(crops, axis=0)).permute(0, 3, 1, 2).to(device=run_dev, dtype=run_dtype).div_(255.0)
    mean = torch.tensor([0.485, 0.456, 0.406], device=run_dev, dtype=run_dtype).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=run_dev, dtype=run_dtype).view(1, 3, 1, 1)
    x = (x - mean) / std
    with torch.no_grad():
        hs = reid_model(pixel_values=x).last_hidden_state
        cls = F.normalize(hs[:, 0].float(), dim=-1)
        patch = F.normalize(hs[:, 1:].mean(dim=1).float(), dim=-1)
        d_emb = F.normalize(torch.cat([cls, patch], dim=-1), dim=-1).cpu().numpy()
    return d_emb, cfeats


def _reid_similarity(
    ref: tuple[np.ndarray | None, np.ndarray],
    cand: tuple[np.ndarray | None, np.ndarray],
) -> np.ndarray:
    """Fused similarity: 0.35 * DINOv2 + 0.65 * torso-band Lab/HS (falls back to color-only if no DINOv2)."""
    ref_d, ref_c = ref
    cand_d, cand_c = cand
    sc = cand_c @ ref_c
    if ref_d is not None and cand_d is not None:
        sd = cand_d @ ref_d
        return 0.35 * sd + 0.65 * sc
    return sc


def _add_neg_embs(
    neg_bank: dict[str, list[np.ndarray]],
    c_emb: tuple[np.ndarray | None, np.ndarray],
    ref_emb: tuple[np.ndarray | None, np.ndarray] | None = None,
    max_entries: int = _REID_MAX_NEG_PROTOTYPES,
) -> None:
    """Add distractor embeddings to neg_bank (deduplicated, capped at max_entries)."""
    d_arr, c_arr = c_emb
    n_c = int(c_arr.shape[0])
    if n_c == 0:
        return
    neg_d = neg_bank["dino"]
    neg_c = neg_bank["color"]
    for i in range(n_c):
        if len(neg_c) >= max_entries:
            break
        di = d_arr[i] if d_arr is not None else None
        ci = c_arr[i]
        # Skip if already near-duplicate of an existing negative prototype
        if neg_c:
            ns = (
                np.stack(neg_d, axis=0) if (di is not None and len(neg_d) == len(neg_c)) else None,
                np.stack(neg_c, axis=0),
            )
            if float(_reid_similarity((di, ci), ns).max()) > 0.94:
                continue
        if di is not None:
            neg_d.append(di)
        neg_c.append(ci)


def _add_pos_emb(
    pos_bank: dict[str, list[np.ndarray]],
    d_vec: np.ndarray | None,
    c_vec: np.ndarray,
    max_entries: int = _REID_MAX_POS_PROTOTYPES,
) -> None:
    """Add a clean multi-view positive prototype to pos_bank (deduplicated, capped at max_entries)."""
    pos_d = pos_bank["dino"]
    pos_c = pos_bank["color"]
    if len(pos_c) >= max_entries:
        return
    if pos_c:
        ps = (
            np.stack(pos_d, axis=0) if (d_vec is not None and len(pos_d) == len(pos_c)) else None,
            np.stack(pos_c, axis=0),
        )
        if float(_reid_similarity((d_vec, c_vec), ps).max()) > 0.94:
            return
    if d_vec is not None:
        pos_d.append(d_vec)
    pos_c.append(c_vec)


def _reid_margin_scores(
    ref_emb: tuple[np.ndarray | None, np.ndarray],
    neg_bank: dict[str, list[np.ndarray]] | None,
    c_emb: tuple[np.ndarray | None, np.ndarray],
    pos_bank: dict[str, list[np.ndarray]] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (pos_sims [M], margins [M]) using multi-view pos_bank (max sim) vs neg_bank (max sim)."""
    d_arr, c_arr = c_emb
    n_c = int(c_arr.shape[0])
    if pos_bank and pos_bank.get("color"):
        pos_c = np.stack(pos_bank["color"], axis=0)
        pos_d = (
            np.stack(pos_bank["dino"], axis=0)
            if (len(pos_bank.get("dino", [])) == len(pos_bank["color"]))
            else None
        )
        pos = np.zeros((n_c,), dtype=np.float32)
        for i in range(n_c):
            di = d_arr[i] if d_arr is not None else None
            pos[i] = float(_reid_similarity((di, c_arr[i]), (pos_d, pos_c)).max())
    else:
        pos = _reid_similarity(ref_emb, c_emb)
    if not neg_bank or not neg_bank.get("color"):
        return pos, pos.copy()
    neg_c = np.stack(neg_bank["color"], axis=0)
    neg_d = (
        np.stack(neg_bank["dino"], axis=0)
        if (len(neg_bank.get("dino", [])) == len(neg_bank["color"]))
        else None
    )
    max_neg = np.zeros((n_c,), dtype=np.float32)
    for i in range(n_c):
        di = d_arr[i] if d_arr is not None else None
        max_neg[i] = float(_reid_similarity((di, c_arr[i]), (neg_d, neg_c)).max())
    return pos, pos - max_neg


def _reid_passes(pos: float, margin: float, has_neg: bool) -> bool:
    if has_neg:
        return pos >= _REID_MIN_POS and margin >= _REID_NEG_MARGIN
    return pos >= _REID_MATCH_THRESH


def _reid_track_broken(pos: float, margin: float, has_neg: bool) -> bool:
    """Abort live track only on clear loss (pos < 0.45) or strong distractor swap (neg >= 0.70 & margin < 0)."""
    if pos < _REID_ABORT_POS:
        return True
    if has_neg:
        neg = pos - margin
        return margin < _REID_ABORT_NEG_MARGIN and neg >= _REID_ABORT_NEG_FLOOR
    return False


def _mask_iou_bool(a: np.ndarray, b: np.ndarray) -> float:
    inter = float((a & b).sum())
    if inter <= 0.0:
        return 0.0
    union = float((a | b).sum())
    return inter / max(union, 1.0)


def _packed_bbox_norm(packed_2d: torch.Tensor) -> np.ndarray | None:
    """Normalized tight bbox [x0, y0, x1, y1] in [0, 1] for a [Hp, Wp] uint8 bit-packed mask."""
    bb = _packed_bbox(packed_2d)
    if bb is None:
        return None
    hp, wp = int(packed_2d.shape[0]), int(packed_2d.shape[1])
    if hp <= 0 or wp <= 0:
        return None
    y0, x0, y1, x1 = bb
    return np.array([x0 / wp, y0 / hp, (x1 + 1) / wp, (y1 + 1) / hp], dtype=np.float32)


def _probe_yolo_bboxes(
    yolo_model: Any,
    frames_u8: np.ndarray,
    seg_indices: np.ndarray,
    start_rel: int,
    imgsz: int = 640,
    conf: float = 0.25,
    stride: int = _NEWCOMER_PROBE_STRIDE,
    device: torch.device | str | None = None,
) -> dict[int, np.ndarray]:
    """Fast strided YOLO box-only probe returning {rel_idx: [M, 4] normalized xyxy}."""
    if not hasattr(yolo_model, "predict"):
        return {}
    length = len(seg_indices)
    if length <= start_rel + stride:
        return {}
    run_device = torch.device(device) if device is not None else comfy.model_management.get_torch_device()
    comfy.model_management.free_memory(_YOLO_EST_BYTES, run_device)
    out: dict[int, np.ndarray] = {}
    for rel in range(start_rel + stride, length, max(1, int(stride))):
        check_interrupted()
        fr = frames_u8[int(seg_indices[rel])]
        h, w = fr.shape[:2]
        bgr = cv2.cvtColor(fr, cv2.COLOR_RGB2BGR)
        r = yolo_model.predict(
            bgr,
            classes=[0],
            conf=conf,
            imgsz=imgsz,
            device=str(run_device),
            verbose=False,
            retina_masks=False,
        )[0]
        if r.boxes is None or len(r.boxes) == 0:
            continue
        boxes = r.boxes.xyxy.cpu().numpy().astype(np.float32)
        boxes[:, [0, 2]] /= float(max(w, 1))
        boxes[:, [1, 3]] /= float(max(h, 1))
        out[rel] = boxes
    return out


def _packed_bbox(packed_2d: torch.Tensor) -> tuple[int, int, int, int] | None:
    """Fast tight bbox (y0, x0, y1, x1) in packed-byte coordinates for a [Hp, Wp] uint8 mask."""
    arr = packed_2d.detach().cpu().numpy()
    row_any = arr.any(axis=1)
    if not row_any.any():
        return None
    col_any = arr.any(axis=0)
    ys = np.flatnonzero(row_any)
    xs = np.flatnonzero(col_any)
    return int(ys[0]), int(xs[0]), int(ys[-1]), int(xs[-1])


def _packed_bbox_overlaps(a: tuple[int, int, int, int] | None, b: tuple[int, int, int, int] | None) -> bool:
    if a is None or b is None:
        return False
    return not (a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1])


def _yolo_all_person_masks(
    yolo_model: Any,
    frame_rgb_u8: np.ndarray,
    imgsz: int = 640,
    conf: float = 0.25,
    device: torch.device | str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (masks [M, H, W] bool, areas [M] float) for all detected people on one frame."""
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
        return np.zeros((0, h, w), dtype=bool), np.zeros((0,), dtype=np.float32)
    boxes = r.boxes.xyxy.cpu().numpy()
    masks = r.masks.data.cpu().numpy()
    areas = ((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])).astype(np.float32)
    if len(areas) == 0:
        return np.zeros((0, h, w), dtype=bool), np.zeros((0,), dtype=np.float32)
    max_area = float(areas.max())
    keep = np.flatnonzero(areas >= 0.05 * max_area)
    if len(keep) == 0:
        keep = np.array([int(np.argmax(areas))])
    order = keep[np.argsort(-areas[keep])][:_SAM31_MAX_MULTIPLEX]
    out_m: list[np.ndarray] = []
    out_a: list[float] = []
    for ti in order:
        m = cv2.resize(masks[int(ti)], (w, h), interpolation=cv2.INTER_NEAREST) > 0.5
        if m.any():
            out_m.append(m)
            out_a.append(float(areas[int(ti)]))
    if not out_m:
        return np.zeros((0, h, w), dtype=bool), np.zeros((0,), dtype=np.float32)
    return np.stack(out_m, axis=0), np.asarray(out_a, dtype=np.float32)


def _union_packed_objects(packed: torch.Tensor) -> torch.Tensor:
    """Collapse [L, K, Hp, Wp] uint8 bit-packed masks to [L, 1, Hp, Wp] via bitwise OR."""
    if packed.shape[1] == 1:
        return packed
    u = packed[:, 0].clone()
    for oi in range(1, packed.shape[1]):
        u |= packed[:, oi]
    return u.unsqueeze(1)


def _split_packed_target_and_other(
    packed: torch.Tensor,
    single_target: bool,
    slot_history: list[int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Split [L, K, Hp, Wp] bit-packed masks into (fg_packed [L,1,Hp,Wp], other_packed [L,1,Hp,Wp] | None).

    slot_history[t] == -1 means target is occluded/absent on frame t (fg empty, all slots go to other).
    """
    if not single_target:
        return _union_packed_objects(packed), None
    n_l, k = int(packed.shape[0]), int(packed.shape[1])
    if k <= 1 and (not slot_history or all(s == 0 for s in slot_history[:n_l])):
        return packed[:, 0:1], None
    if not slot_history or all(s == 0 for s in slot_history[:n_l]):
        fg = packed[:, 0:1]
        other = _union_packed_objects(packed[:, 1:]) & (~fg)
        return fg, other

    # Per-frame remapped target slot (Hook 2 silent-swap recovery / Tier 4 ReID stitching)
    fg = torch.zeros((n_l, 1, packed.shape[2], packed.shape[3]), dtype=packed.dtype, device=packed.device)
    other = torch.zeros_like(fg)
    for t in range(n_l):
        ts = slot_history[t] if t < len(slot_history) else slot_history[-1]
        if 0 <= ts < k:
            fg[t, 0] = packed[t, ts]
        oth_t = None
        for oi in range(k):
            if oi == ts:
                continue
            oth_t = packed[t, oi].clone() if oth_t is None else (oth_t | packed[t, oi])
        if oth_t is not None:
            other[t, 0] = oth_t & (~fg[t, 0])
    return fg, other


def _box_iou_xyxy(a: np.ndarray, b: np.ndarray) -> float:
    ix0, iy0 = max(float(a[0]), float(b[0])), max(float(a[1]), float(b[1]))
    ix1, iy1 = min(float(a[2]), float(b[2])), min(float(a[3]), float(b[3]))
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    if inter <= 0.0:
        return 0.0
    aa = max(0.0, float(a[2] - a[0])) * max(0.0, float(a[3] - a[1]))
    ab = max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))
    return inter / max(aa + ab - inter, 1e-6)


def _find_clean_initial_seed(
    yolo_model: Any,
    frames_u8: np.ndarray,
    seg_indices: np.ndarray,
    imgsz: int,
    conf: float,
    target_mode: str,
    include_distractors: bool,
) -> tuple[int, np.ndarray] | None:
    """Sample early window (0, 8, 16, 24) and return earliest frame where target has zero IoU overlap with others."""
    length = len(seg_indices)
    if length == 0 or target_mode == "all_foreground":
        return None
    fallback: tuple[int, np.ndarray] | None = None
    for off in _CLEAN_SEED_OFFSETS:
        if off >= length:
            break
        check_interrupted()
        frame = frames_u8[int(seg_indices[off])]
        masks = _call_yolo_person_masks(
            yolo_model,
            frame,
            imgsz=imgsz,
            conf=conf,
            target_mode=target_mode,
            include_distractors=include_distractors,
        )
        masks = _filter_seed_masks(masks, _RESEED_MIN_AREA_FRAC, target_only=True)
        if masks.shape[0] == 0:
            continue
        if fallback is None:
            fallback = (off, masks)
        if masks.shape[0] == 1:
            return off, masks
        bboxes = []
        for k in range(masks.shape[0]):
            ys, xs = np.where(masks[k])
            if len(ys) == 0:
                bboxes.append(None)
            else:
                bboxes.append(np.array([xs.min(), ys.min(), xs.max(), ys.max()], dtype=np.float32))
        b0 = bboxes[0]
        if b0 is not None and all(b is None or _box_iou_xyxy(b0, b) <= 0.0 for b in bboxes[1:]):
            return off, masks
    return fallback


def _packed_area_frac(packed_frame: torch.Tensor, target_only: bool = False) -> float:
    """Foreground area fraction of one [K, Hp, Wp] bit-packed frame using popcount LUT."""
    u = packed_frame[0]
    if not target_only and packed_frame.shape[0] > 1:
        u = u.clone()
        for oi in range(1, packed_frame.shape[0]):
            u |= packed_frame[oi]
    arr = u.detach().cpu().numpy()
    total_bits = arr.shape[0] * arr.shape[1] * 8
    if total_bits == 0:
        return 0.0
    return float(_POPCOUNT_LUT[arr].sum()) / float(total_bits)


def _find_empty_run(
    packed: torch.Tensor | None,
    min_empty: int,
    min_area_frac: float,
    target_only: bool = False,
) -> int | None:
    """Return start index of first run of >= min_empty consecutive frames below min_area_frac."""
    if packed is None or packed.numel() == 0:
        return None
    run = 0
    for i in range(int(packed.shape[0])):
        if _packed_area_frac(packed[i], target_only=target_only) < min_area_frac:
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


class _NewcomerAbort(Exception):
    def __init__(self, rel_idx: int, packed_prefix: torch.Tensor, cur_slot: int) -> None:
        super().__init__(f"newcomer at relative frame {rel_idx}")
        self.rel_idx = rel_idx
        self.packed_prefix = packed_prefix
        self.cur_slot = cur_slot


@contextlib.contextmanager
def _watch_empty_track(
    enabled: bool,
    min_empty: int,
    min_area_frac: float,
    device: torch.device | None = None,
    target_only: bool = False,
    reid_ctx: dict[str, Any] | None = None,
):
    """Wrap sam3_tracker.pack_masks to abort on empty track, detect newcomers, and recover silent swaps via ReID."""
    if not enabled and reid_ctx is None:
        yield
        return
    orig_pack: Any = None
    idev = comfy.model_management.intermediate_device()
    prefix: list[torch.Tensor] = []
    empty_run = 0
    low_sim_run = 0
    first_low_sim_t: int | None = None
    last_reid_t = -_REID_COOLDOWN_FRAMES
    cur_slot = 0
    ref_area: float | None = None
    slot_history: list[int] | None = reid_ctx.get("slot_history") if reid_ctx is not None else None

    def _wrapped_pack(masks: torch.Tensor) -> torch.Tensor:
        nonlocal empty_run, low_sim_run, first_low_sim_t, last_reid_t, cur_slot, ref_area
        p = orig_pack(masks)
        # Only intercept SAM31Tracker per-frame [K, Hp, Wp] calls (not 4D SAM3Tracker calls).
        if p.ndim != 3:
            return p
        p_idev = p.detach().to(idev)
        t_rel = len(prefix)
        prefix.append(p_idev)
        k_now = int(p_idev.shape[0])
        if cur_slot >= k_now:
            cur_slot = 0

        if target_only:
            a_cur = _packed_area_frac(p_idev[cur_slot : cur_slot + 1], target_only=True)
        else:
            a_cur = _packed_area_frac(p_idev, target_only=False)

        if ref_area is None and a_cur >= min_area_frac:
            ref_area = a_cur

        if enabled and a_cur < min_area_frac:
            empty_run += 1
            if slot_history is not None:
                slot_history.append(cur_slot)
            if empty_run >= min_empty:
                if device is not None and torch.device(device).type == "cuda" and torch.cuda.is_available():
                    torch.cuda.synchronize(device)
                raise _EmptyTrackAbort(len(prefix) - empty_run, torch.stack(prefix, dim=0))
            return p_idev
        empty_run = 0

        # Tier 4 Option B: Strided YOLO newcomer check (only on pre-probed frames, zero GPU overhead!)
        if (
            reid_ctx is not None
            and t_rel > 0
            and reid_ctx.get("allow_newcomer", False)
            and reid_ctx.get("probe_boxes")
        ):
            t_abs = int(reid_ctx.get("seg_start", 0)) + t_rel
            yboxes = reid_ctx["probe_boxes"].get(t_abs)
            if yboxes is not None and len(yboxes) > 0:
                y_areas = (yboxes[:, 2] - yboxes[:, 0]) * (yboxes[:, 3] - yboxes[:, 1])
                y_max = float(y_areas.max()) if len(y_areas) > 0 else 0.0
                sam_boxes: list[np.ndarray] = []
                tb_norm: np.ndarray | None = None
                for oi in range(k_now):
                    if _packed_area_frac(p_idev[oi : oi + 1], target_only=True) < min_area_frac:
                        continue
                    bn = _packed_bbox_norm(p_idev[oi])
                    if bn is not None:
                        sam_boxes.append(bn)
                        if oi == cur_slot:
                            tb_norm = bn
                exp_tb = None
                if tb_norm is not None:
                    bw = tb_norm[2] - tb_norm[0]
                    bh = tb_norm[3] - tb_norm[1]
                    exp_tb = np.array(
                        [tb_norm[0] - 0.25 * bw, tb_norm[1] - 0.25 * bh, tb_norm[2] + 0.25 * bw, tb_norm[3] + 0.25 * bh],
                        dtype=np.float32,
                    )
                for yi in range(len(yboxes)):
                    if y_max <= 0.0 or float(y_areas[yi]) < _DISTRACTOR_MIN_REL_AREA * y_max:
                        continue
                    yb = yboxes[yi]
                    max_iou = max((_box_iou_xyxy(yb, sb) for sb in sam_boxes), default=0.0)
                    if max_iou < _NEWCOMER_IOU_THRESH:
                        near_target = exp_tb is not None and _box_iou_xyxy(yb, exp_tb) > 0.0
                        if len(sam_boxes) < _DISTRACTOR_MAX_OBJECTS or near_target:
                            if device is not None and torch.device(device).type == "cuda" and torch.cuda.is_available():
                                torch.cuda.synchronize(device)
                            raise _NewcomerAbort(t_rel, torch.stack(prefix, dim=0), cur_slot)

        # Hook 2: ReID silent-swap check ONLY on distractor bbox overlap or >35% area jump/drop
        if reid_ctx is not None and reid_ctx.get("ref_emb") is not None and (t_rel - last_reid_t) >= _REID_COOLDOWN_FRAMES:
            area_jump = ref_area is not None and (abs(a_cur - ref_area) / max(ref_area, 1e-6) > _REID_AREA_JUMP_FRAC)
            bbox_overlap = False
            tb = _packed_bbox(p_idev[cur_slot]) if k_now > 1 else None
            overlapping_slots: set[int] = set()
            if k_now > 1:
                for oi in range(k_now):
                    if oi == cur_slot:
                        continue
                    if _packed_bbox_overlaps(tb, _packed_bbox(p_idev[oi])):
                        bbox_overlap = True
                        overlapping_slots.add(oi)
            if bbox_overlap or area_jump:
                last_reid_t = t_rel
                seg_indices = reid_ctx["seg_indices"]
                if t_rel < len(seg_indices):
                    rgb_f = reid_ctx["frames_u8"][int(seg_indices[t_rel])]
                    fh, fw = rgb_f.shape[:2]
                    from comfy.ldm.sam3.tracker import unpack_masks

                    valid_slots: list[int] = []
                    cand_masks: list[np.ndarray] = []
                    for oi in range(k_now):
                        if _packed_area_frac(p_idev[oi : oi + 1], target_only=True) < min_area_frac:
                            continue
                        un = unpack_masks(p_idev[oi : oi + 1]).unsqueeze(1).float()
                        up = F.interpolate(un, size=(fh, fw), mode="nearest")[0, 0].cpu().numpy() > 0.5
                        if up.any():
                            valid_slots.append(oi)
                            cand_masks.append(up)
                    if cand_masks:
                        neg_bank = reid_ctx.get("neg_bank")
                        pos_bank = reid_ctx.get("pos_bank")
                        has_neg = bool(neg_bank and neg_bank.get("color"))
                        c_emb = _reid_embed_masks(reid_ctx.get("reid_model"), rgb_f, cand_masks, device=device)
                        pos_arr, margin_arr = _reid_margin_scores(
                            reid_ctx["ref_emb"], neg_bank, c_emb, pos_bank=pos_bank
                        )
                        pos_by_slot = {valid_slots[i]: float(pos_arr[i]) for i in range(len(valid_slots))}
                        mar_by_slot = {valid_slots[i]: float(margin_arr[i]) for i in range(len(valid_slots))}
                        cur_pos = pos_by_slot.get(cur_slot, 0.0)
                        cur_mar = mar_by_slot.get(cur_slot, -1.0)
                        cur_ok = _reid_passes(cur_pos, cur_mar, has_neg)
                        # Harvest clean non-overlapping distractor slots into neg_bank (only when target is unoccluded)
                        is_sliver = ref_area is not None and a_cur < 0.45 * ref_area
                        if cur_ok and neg_bank is not None and not is_sliver:
                            dist_idxs = [
                                i for i, s in enumerate(valid_slots) if s != cur_slot and s not in overlapping_slots
                            ]
                            if dist_idxs:
                                d_sub = c_emb[0][dist_idxs] if c_emb[0] is not None else None
                                c_sub = c_emb[1][dist_idxs]
                                _add_neg_embs(neg_bank, (d_sub, c_sub), reid_ctx["ref_emb"])
                        best_slot = max(valid_slots, key=lambda s: mar_by_slot[s])
                        best_pos = pos_by_slot[best_slot]
                        best_mar = mar_by_slot[best_slot]
                        best_ok = _reid_passes(best_pos, best_mar, has_neg)
                        if (
                            not cur_ok
                            and best_slot != cur_slot
                            and best_ok
                            and best_pos > cur_pos + _REID_SWAP_MARGIN
                        ):
                            cur_slot = best_slot
                            low_sim_run = 0
                            first_low_sim_t = None
                            reid_ctx["swaps"] = reid_ctx.get("swaps", 0) + 1
                        elif enabled and _reid_track_broken(cur_pos, cur_mar, has_neg):
                            # Never abort a shrinking occluded sliver (<45% of ref_area): that's the target
                            # peeking behind an occluder, not a full-body ID swap onto a foreground distractor.
                            is_sliver = ref_area is not None and a_cur < 0.45 * ref_area
                            if is_sliver:
                                low_sim_run = 0
                                first_low_sim_t = None
                            else:
                                if low_sim_run == 0:
                                    first_low_sim_t = t_rel
                                low_sim_run += 1
                                if low_sim_run >= 2:
                                    if device is not None and torch.device(device).type == "cuda" and torch.cuda.is_available():
                                        torch.cuda.synchronize(device)
                                    drop_at = first_low_sim_t if first_low_sim_t is not None else t_rel
                                    raise _EmptyTrackAbort(drop_at, torch.stack(prefix, dim=0))
                        else:
                            low_sim_run = 0
                            first_low_sim_t = None
                            if not bbox_overlap and cur_ok:
                                ref_area = 0.7 * (ref_area or a_cur) + 0.3 * a_cur
        elif reid_ctx is not None and a_cur >= min_area_frac and ref_area is not None:
            # Smoothly track gradual scale changes when unoccluded
            if abs(a_cur - ref_area) / max(ref_area, 1e-6) <= 0.15:
                ref_area = 0.9 * ref_area + 0.1 * a_cur

        if slot_history is not None:
            slot_history.append(cur_slot)
        return p_idev

    with _PACK_MASKS_LOCK:
        orig_pack = sam3_tracker.pack_masks
        sam3_tracker.pack_masks = _wrapped_pack
        try:
            yield
        finally:
            sam3_tracker.pack_masks = orig_pack


def _filter_seed_masks(masks: np.ndarray, min_area_frac: float, target_only: bool = False) -> np.ndarray:
    if masks.shape[0] == 0:
        return masks
    total = float(masks.shape[1] * masks.shape[2])
    if min_area_frac <= 0.0 or total <= 0.0:
        return masks
    area_px = float(masks[0].sum()) if target_only else float(masks.any(axis=0).sum())
    if area_px / total < min_area_frac:
        return np.zeros((0, masks.shape[1], masks.shape[2]), dtype=bool)
    return masks


def _call_yolo_person_masks(
    yolo_model: Any,
    frame_rgb_u8: np.ndarray,
    *,
    imgsz: int,
    conf: float,
    target_mode: str,
    include_distractors: bool,
) -> np.ndarray:
    """Call _yolo_person_masks, gracefully supporting monkeypatched test stubs without include_distractors."""
    if not include_distractors:
        return _yolo_person_masks(yolo_model, frame_rgb_u8, imgsz=imgsz, conf=conf, target_mode=target_mode)
    try:
        return _yolo_person_masks(
            yolo_model,
            frame_rgb_u8,
            imgsz=imgsz,
            conf=conf,
            target_mode=target_mode,
            include_distractors=True,
        )
    except TypeError:
        return _yolo_person_masks(yolo_model, frame_rgb_u8, imgsz=imgsz, conf=conf, target_mode=target_mode)


def _match_seed_by_reid(
    yolo_model: Any,
    frame_rgb_u8: np.ndarray,
    *,
    imgsz: int,
    conf: float,
    ref_emb: tuple[np.ndarray | None, np.ndarray],
    reid_model: Any | None,
    neg_bank: dict[str, list[np.ndarray]] | None = None,
    pos_bank: dict[str, list[np.ndarray]] | None = None,
    include_distractors: bool = True,
) -> np.ndarray:
    """Detect all people and return [K, H, W] with best ReID target match in slot 0 (or K=0 if none)."""
    h, w = frame_rgb_u8.shape[:2]
    all_masks, areas = _yolo_all_person_masks(yolo_model, frame_rgb_u8, imgsz=imgsz, conf=conf)
    if all_masks.shape[0] == 0:
        return np.zeros((0, h, w), dtype=bool)
    c_emb = _reid_embed_masks(reid_model, frame_rgb_u8, [all_masks[i] for i in range(all_masks.shape[0])])
    pos_arr, margin_arr = _reid_margin_scores(ref_emb, neg_bank, c_emb, pos_bank=pos_bank)
    has_neg = bool(neg_bank and neg_bank.get("color"))
    passing = [i for i in range(len(pos_arr)) if _reid_passes(float(pos_arr[i]), float(margin_arr[i]), has_neg)]
    if not passing:
        return np.zeros((0, h, w), dtype=bool)
    best_i = max(passing, key=lambda i: float(margin_arr[i]))
    if not include_distractors or all_masks.shape[0] == 1:
        return all_masks[best_i : best_i + 1]
    max_area = float(areas.max())
    dist = [int(i) for i in range(all_masks.shape[0]) if i != best_i and float(areas[i]) >= _DISTRACTOR_MIN_REL_AREA * max_area]
    dist.sort(key=lambda i: float(areas[i]), reverse=True)
    order = [best_i] + dist[: _DISTRACTOR_MAX_OBJECTS - 1]
    return all_masks[order]


def _scan_next_seed(
    yolo_model: Any,
    frames_u8: np.ndarray,
    seg_indices: np.ndarray,
    imgsz: int,
    conf: float,
    target_mode: str,
    min_area_frac: float = _RESEED_MIN_AREA_FRAC,
    probe_stride: int = _RESEED_PROBE_STRIDE,
    include_distractors: bool = False,
    ref_emb: tuple[np.ndarray | None, np.ndarray] | None = None,
    reid_model: Any | None = None,
    neg_bank: dict[str, list[np.ndarray]] | None = None,
    pos_bank: dict[str, list[np.ndarray]] | None = None,
    prefer_clean_initial: bool = False,
) -> tuple[int, np.ndarray] | None:
    """Coarse-to-fine YOLO forward scan returning (rel_idx, [K, H, W] bool) or None.

    When prefer_clean_initial=True, samples early window (0, 8, 16, 24) for earliest zero-IoU target frame.
    When ref_emb is provided (relay reseed), candidates are matched by positive-vs-negative ReID instead of spatial heuristics.
    """
    length = len(seg_indices)
    if length == 0:
        return None
    if prefer_clean_initial and ref_emb is None:
        clean_hit = _find_clean_initial_seed(
            yolo_model,
            frames_u8,
            seg_indices,
            imgsz=imgsz,
            conf=conf,
            target_mode=target_mode,
            include_distractors=include_distractors,
        )
        if clean_hit is not None:
            return clean_hit
    stride = max(1, int(probe_stride))
    probe_pts = list(range(0, length, stride))
    if probe_pts[-1] != length - 1:
        probe_pts.append(length - 1)
    target_only = bool((include_distractors or ref_emb is not None) and target_mode != "all_foreground")

    def _probe(frame_u8: np.ndarray) -> np.ndarray:
        if ref_emb is not None:
            raw = _match_seed_by_reid(
                yolo_model,
                frame_u8,
                imgsz=imgsz,
                conf=conf,
                ref_emb=ref_emb,
                reid_model=reid_model,
                neg_bank=neg_bank,
                pos_bank=pos_bank,
                include_distractors=include_distractors,
            )
        else:
            raw = _call_yolo_person_masks(
                yolo_model,
                frame_u8,
                imgsz=imgsz,
                conf=conf,
                target_mode=target_mode,
                include_distractors=include_distractors,
            )
        return _filter_seed_masks(raw, min_area_frac, target_only=target_only)

    prev_empty: int | None = None
    for idx in probe_pts:
        check_interrupted()
        hit = _probe(frames_u8[int(seg_indices[idx])])
        if hit.shape[0] > 0:
            if prev_empty is None or idx == prev_empty + 1:
                return idx, hit
            # Refine back frame-by-frame to exact first frame with a matching person.
            for r_idx in range(prev_empty + 1, idx):
                check_interrupted()
                r_hit = _probe(frames_u8[int(seg_indices[r_idx])])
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
                    tooltip="Keep the YOLO and DINOv2-small ReID models loaded in memory between runs. Turn off to free RAM/VRAM before generation.",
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
                io.Mask.Output(
                    "other_people_mask",
                    tooltip="Other tracked people excluding the main target (wire to Prep Mask other_people_mask to prevent halo bleed).",
                ),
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

        single_target = mode != "all_foreground"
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
                        "multiplex_distractors": single_target,
                        "distractor_max": _DISTRACTOR_MAX_OBJECTS if single_target else 0,
                        "reid_lock": bool(single_target and reseed_on_empty),
                        "newcomer_probe_stride": _NEWCOMER_PROBE_STRIDE if (single_target and reseed_on_empty) else 0,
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
                            zeros = torch.zeros((n_cached, out_h, out_w), dtype=torch.float32, device=idev)
                            return io.NodeOutput(
                                zeros,
                                zeros.clone(),
                                ui=make_cache_ui("hit", (time.perf_counter() - t0) * 1000.0, file_size_safe(cpath)),
                            )
                        if "packed" in got and "fwd_indices" in meta:
                            fwd_idx = np.asarray(meta["fwd_indices"], dtype=np.int64)
                            fg_out = _materialize_packed_gate(got["packed"], fwd_idx, n_cached, out_h, out_w, int(feather_px))
                            if "other_packed" in got and got["other_packed"].numel() > 0:
                                other_out = _materialize_packed_gate(got["other_packed"], fwd_idx, n_cached, out_h, out_w, 0)
                            else:
                                other_out = torch.zeros((n_cached, out_h, out_w), dtype=torch.float32, device=fg_out.device)
                            return io.NodeOutput(
                                fg_out,
                                other_out,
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
            z0 = torch.zeros((0, out_h, out_w), dtype=torch.float32, device=comfy.model_management.intermediate_device())
            return io.NodeOutput(
                z0,
                z0.clone(),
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
        reid_model: Any | None = None
        reid_attempted = False
        reid_ctx: dict[str, Any] | None = None
        ref_emb: tuple[np.ndarray | None, np.ndarray] | None = None
        pos_bank: dict[str, list[np.ndarray]] = {"dino": [], "color": []}
        neg_bank: dict[str, list[np.ndarray]] = {"dino": [], "color": []}
        reid_swaps = 0
        newcomers_used = 0
        packed_all: torch.Tensor | None = None
        packed_other_all: torch.Tensor | None = None
        idev = comfy.model_management.intermediate_device()
        device = comfy.model_management.get_torch_device()
        dtype = model.model.get_dtype()
        sam3_model = model.model.diffusion_model
        use_abort_hook = bool(reseed_on_empty) and hasattr(getattr(sam3_model, "tracker", None), "track_video_with_detection")
        use_reid = bool(single_target and reseed_on_empty and _yolo_person_masks is _default_yolo_person_masks)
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

        def _ensure_reid():
            nonlocal reid_model, reid_attempted
            if reid_model is None and use_reid and not reid_attempted:
                reid_attempted = True
                reid_model = _load_reid_model(use_cache=keep_model_cached, device=device)
                if reid_model is None:
                    print("[ForegroundGateFast] DINOv2-small unavailable; falling back to torso-color ReID.")
            return reid_model

        def _release_reid():
            nonlocal reid_model
            if not keep_model_cached and reid_model is not None:
                old = reid_model
                reid_model = None
                _drop_yolo(old)

        def _write_packed_slice(start_abs: int, fg_packed: torch.Tensor, other_packed: torch.Tensor | None) -> None:
            nonlocal packed_all, packed_other_all
            fg_u8 = fg_packed.detach().to(device=idev, dtype=torch.uint8)
            seg_len = int(fg_u8.shape[0])
            if seg_len == 0:
                return
            if packed_all is None:
                if start_abs == 0 and seg_len == n_fwd:
                    packed_all = fg_u8.clone()
                else:
                    packed_all = torch.zeros((n_fwd, 1, fg_u8.shape[2], fg_u8.shape[3]), dtype=torch.uint8, device=idev)
                    end_abs = min(n_fwd, start_abs + seg_len)
                    packed_all[start_abs:end_abs] = fg_u8[: end_abs - start_abs]
            else:
                end_abs = min(n_fwd, start_abs + seg_len)
                packed_all[start_abs:end_abs] = fg_u8[: end_abs - start_abs]

            if other_packed is not None and other_packed.numel() > 0:
                oth_u8 = other_packed.detach().to(device=idev, dtype=torch.uint8)
                if packed_other_all is None:
                    if start_abs == 0 and seg_len == n_fwd:
                        packed_other_all = oth_u8.clone()
                    else:
                        packed_other_all = torch.zeros((n_fwd, 1, oth_u8.shape[2], oth_u8.shape[3]), dtype=torch.uint8, device=idev)
                        end_abs = min(n_fwd, start_abs + seg_len)
                        packed_other_all[start_abs:end_abs] = oth_u8[: end_abs - start_abs]
                else:
                    end_abs = min(n_fwd, start_abs + seg_len)
                    packed_other_all[start_abs:end_abs] = oth_u8[: end_abs - start_abs]

        def _run_backward_fix(
            cur_s: int,
            packed_sub: torch.Tensor,
            valid_len: int,
            slot_history: list[int] | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor | None]:
            orig_k = int(packed_sub.shape[1])
            rev_len = min(rev_len_target, valid_len) if rev_len_target > 1 else 0
            if rev_len <= 1:
                return _split_packed_target_and_other(packed_sub, single_target, slot_history=slot_history)
            seed_idx = rev_len - 1
            seed_masks: list[torch.Tensor] = []
            active_oids: list[int] = []
            for oi in range(orig_k):
                sb = unpack_masks(packed_sub[seed_idx : seed_idx + 1, oi]).unsqueeze(1).float()
                if sb.any():
                    seed_masks.append(F.interpolate(sb, size=(h, w), mode="nearest"))
                    active_oids.append(oi)
            if not seed_masks:
                return _split_packed_target_and_other(packed_sub, single_target, slot_history=slot_history)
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
            if not single_target:
                unioned = _union_packed_objects(packed_sub)
                if packed_rev is not None and packed_rev.shape[0] == rev_len and packed_rev.any():
                    rev_u = _union_packed_objects(packed_rev).flip(0).to(device=unioned.device, dtype=unioned.dtype)
                    unioned = unioned.clone()
                    if k_active == orig_k:
                        unioned[:rev_len] = rev_u
                    else:
                        unioned[:rev_len] |= rev_u
                return unioned, None

            fg_sub, other_sub = _split_packed_target_and_other(packed_sub, True, slot_history=slot_history)
            fg_sub = fg_sub.clone()
            if other_sub is not None:
                other_sub = other_sub.clone()
            target_oid_seed = (
                slot_history[seed_idx]
                if (slot_history and seed_idx < len(slot_history) and 0 <= slot_history[seed_idx] < orig_k)
                else 0
            )
            if packed_rev is not None and packed_rev.shape[0] == rev_len and packed_rev.any():
                rev_f = packed_rev.flip(0).to(device=fg_sub.device, dtype=fg_sub.dtype)
                if target_oid_seed in active_oids:
                    pos0 = active_oids.index(target_oid_seed)
                    if pos0 < int(rev_f.shape[1]):
                        fg_sub[:rev_len] = rev_f[:, pos0 : pos0 + 1]
                if orig_k > 1 and other_sub is not None:
                    rev_dist_cols = [
                        rev_f[:, pos : pos + 1]
                        for pos, oid in enumerate(active_oids)
                        if oid != target_oid_seed and pos < int(rev_f.shape[1])
                    ]
                    vanished_dist_cols = [
                        packed_sub[:rev_len, oid : oid + 1].to(device=other_sub.device, dtype=other_sub.dtype)
                        for oid in range(orig_k)
                        if oid != target_oid_seed and oid not in active_oids
                    ]
                    if rev_dist_cols:
                        comb = rev_dist_cols[0].clone()
                        for c in rev_dist_cols[1:]:
                            comb |= c
                        for c in vanished_dist_cols:
                            comb |= c
                        other_sub[:rev_len] = comb
            if other_sub is not None:
                other_sub = other_sub & (~fg_sub)
            return fg_sub, other_sub

        try:
            with _maybe_skip_fill_holes(bool(skip_fill_holes)), _patch_sam31_empty_slot_mem(single_target):
                for shot_idx, (shot_s, shot_e) in enumerate(shots):
                    # Reset ReID identity prototypes per hard shot cut so Shot 0 never aborts Shot 1
                    ref_emb = None
                    pos_bank = {"dino": [], "color": []}
                    neg_bank = {"dino": [], "color": []}
                    ym_cur = _ensure_yolo()
                    clean_seed_offset = 0
                    if reseed_on_empty:
                        seed_hit = _scan_next_seed(
                            ym_cur,
                            frames_u8,
                            sample_u8_indices[shot_s:shot_e],
                            imgsz=int(yolo_imgsz),
                            conf=float(yolo_conf),
                            target_mode=mode,
                            min_area_frac=_RESEED_MIN_AREA_FRAC,
                            include_distractors=single_target,
                            prefer_clean_initial=bool(use_reid and single_target),
                        )
                        if seed_hit is None:
                            _release_yolo()
                            continue
                        rel_seed, init_masks = seed_hit
                        cur_s = shot_s + rel_seed
                        if use_reid and single_target and rel_seed in _CLEAN_SEED_OFFSETS and rel_seed > 0:
                            clean_seed_offset = rel_seed
                        elif shot_idx == 0 and cur_s > 0:
                            intro_skip_t = int(fwd_indices[cur_s])
                    else:
                        init_masks = _call_yolo_person_masks(
                            ym_cur,
                            frames_u8[int(sample_u8_indices[shot_s])],
                            imgsz=int(yolo_imgsz),
                            conf=float(yolo_conf),
                            target_mode=mode,
                            include_distractors=single_target,
                        )
                        if init_masks.shape[0] == 0:
                            _release_yolo()
                            continue
                        cur_s = shot_s

                    # Fast strided YOLO box probe while YOLO is still loaded (Tier 4 Option B)
                    probe_boxes: dict[int, np.ndarray] = {}
                    if use_reid and single_target and use_abort_hook:
                        raw_pb = _probe_yolo_bboxes(
                            ym_cur,
                            frames_u8,
                            sample_u8_indices[shot_s:shot_e],
                            start_rel=cur_s - shot_s,
                            imgsz=int(yolo_imgsz),
                            conf=float(yolo_conf),
                            stride=max(1, _NEWCOMER_PROBE_STRIDE // stride),
                            device=device,
                        )
                        probe_boxes = {shot_s + k: v for k, v in raw_pb.items()}
                    _release_yolo()

                    # Extract reference target embedding + initial distractor negative prototypes (Tier 3/4)
                    if use_reid and init_masks.shape[0] > 0:
                        rm = _ensure_reid()
                        seed_rgb = frames_u8[int(sample_u8_indices[cur_s])]
                        if ref_emb is None:
                            d0, c0 = _reid_embed_masks(rm, seed_rgb, [init_masks[0]], device=device)
                            ref_emb = (d0[0] if d0 is not None else None, c0[0])
                            _add_pos_emb(pos_bank, ref_emb[0], ref_emb[1])
                        if init_masks.shape[0] > 1:
                            clean_dist = [
                                init_masks[k]
                                for k in range(1, init_masks.shape[0])
                                if _mask_iou_bool(init_masks[0], init_masks[k]) < 0.25
                            ]
                            if clean_dist:
                                dn, cn = _reid_embed_masks(rm, seed_rgb, clean_dist, device=device)
                                _add_neg_embs(neg_bank, (dn, cn), ref_emb)

                    # If clean initial seed shifted past shot_s (e.g. messy f0), backfill shot_s..cur_s backward
                    if clean_seed_offset > 0 and init_masks.shape[0] > 0:
                        comfy.model_management.load_model_gpu(model)
                        k_back = int(init_masks.shape[0])
                        init_back = torch.from_numpy(init_masks.astype(np.float32)).unsqueeze(1).to(device=device, dtype=dtype)
                        back_indices = sample_u8_indices[shot_s : cur_s + 1][::-1].copy()
                        view_back = _Uint8CHWView(frames_u8, indices=back_indices)
                        pbar.total = max(pbar.total, pbar.current + len(back_indices))
                        tr_back = sam3_model.forward_video(
                            images=view_back,
                            initial_masks=init_back,
                            pbar=pbar,
                            text_prompts=None,
                            new_det_thresh=0.5,
                            max_objects=k_back,
                            detect_interval=0,
                            target_device=device,
                            target_dtype=dtype,
                        )
                        pb = tr_back.get("packed_masks")
                        if pb is not None and pb.shape[0] == len(back_indices):
                            pb_fwd = pb.flip(0)[:-1]
                            fg_b, oth_b = _split_packed_target_and_other(pb_fwd, single_target)
                            _write_packed_slice(shot_s, fg_b, oth_b)

                    initial_seg_start = cur_s
                    while cur_s < shot_e:
                        comfy.model_management.load_model_gpu(model)
                        k_init = int(init_masks.shape[0])
                        init_t = torch.from_numpy(init_masks.astype(np.float32)).unsqueeze(1).to(device=device, dtype=dtype)
                        use_full_view = (frames_are_strided or stride == 1) and cur_s == 0 and shot_e == n_fwd
                        view_fwd = _Uint8CHWView(frames_u8, indices=None if use_full_view else sample_u8_indices[cur_s:shot_e])

                        aborted = False
                        newcomer_rel: int | None = None
                        newcomer_prev_packed: torch.Tensor | None = None
                        drop_abs = shot_e
                        valid_len = 0
                        packed_sub: torch.Tensor | None = None
                        slot_history: list[int] = []
                        reid_ctx = (
                            {
                                "ref_emb": ref_emb,
                                "pos_bank": pos_bank,
                                "neg_bank": neg_bank,
                                "reid_model": _ensure_reid(),
                                "frames_u8": frames_u8,
                                "seg_indices": sample_u8_indices[cur_s:shot_e],
                                "seg_start": cur_s,
                                "probe_boxes": probe_boxes,
                                "allow_newcomer": newcomers_used < _MAX_NEWCOMER_RESEEDS,
                                "slot_history": slot_history,
                                "swaps": 0,
                            }
                            if (use_reid and ref_emb is not None and use_abort_hook)
                            else None
                        )
                        min_empty_run = max(2, 12 // stride) if use_reid else _RESEED_MIN_EMPTY_FRAMES
                        track_min_area = _TRACK_EMPTY_MIN_AREA_FRAC if use_reid else _RESEED_MIN_AREA_FRAC
                        try:
                            pbar.total = max(pbar.total, pbar.current + (shot_e - cur_s))
                            with _watch_empty_track(
                                use_abort_hook,
                                min_empty_run,
                                track_min_area,
                                device=device,
                                target_only=single_target,
                                reid_ctx=reid_ctx,
                            ):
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
                            if reseed_on_empty and not use_abort_hook and packed_sub is not None and packed_sub.numel() > 0:
                                drop_rel = _find_empty_run(
                                    packed_sub,
                                    _RESEED_MIN_EMPTY_FRAMES,
                                    _RESEED_MIN_AREA_FRAC,
                                    target_only=single_target,
                                )
                                if drop_rel is not None:
                                    aborted = True
                                    drop_abs = cur_s + drop_rel
                                    packed_sub = packed_sub[:drop_rel]
                                    valid_len = drop_rel
                                else:
                                    valid_len = int(packed_sub.shape[0])
                            elif packed_sub is not None:
                                valid_len = int(packed_sub.shape[0])
                        except _NewcomerAbort as exc:
                            newcomer_rel = exc.rel_idx
                            packed_sub = exc.packed_prefix[: max(0, exc.rel_idx)]
                            valid_len = exc.rel_idx
                            if exc.rel_idx > 0 and exc.cur_slot < int(exc.packed_prefix.shape[1]):
                                newcomer_prev_packed = exc.packed_prefix[exc.rel_idx - 1 : exc.rel_idx, exc.cur_slot]
                            drop_abs = cur_s + exc.rel_idx
                        except _EmptyTrackAbort as exc:
                            aborted = True
                            packed_sub = exc.packed_prefix[: max(0, exc.drop_rel_idx)]
                            valid_len = exc.drop_rel_idx
                            drop_abs = cur_s + exc.drop_rel_idx

                        if reid_ctx is not None:
                            reid_swaps += int(reid_ctx.get("swaps", 0))

                        if packed_sub is not None and packed_sub.numel() > 0:
                            if cur_s == initial_seg_start:
                                fg_fixed, other_fixed = _run_backward_fix(
                                    cur_s,
                                    packed_sub,
                                    valid_len,
                                    slot_history=slot_history if slot_history else None,
                                )
                            else:
                                fg_fixed, other_fixed = _split_packed_target_and_other(
                                    packed_sub, single_target, slot_history=slot_history if slot_history else None
                                )
                            _write_packed_slice(cur_s, fg_fixed, other_fixed)

                        # Handle mid-clip newcomer re-multiplex (Tier 4 Option B)
                        if newcomer_rel is not None:
                            t_new = cur_s + newcomer_rel
                            if t_new >= shot_e:
                                break
                            ym_cur = _ensure_yolo()
                            rgb_new = frames_u8[int(sample_u8_indices[t_new])]
                            all_m, all_a = _yolo_all_person_masks(
                                ym_cur, rgb_new, imgsz=int(yolo_imgsz), conf=float(yolo_conf), device=device
                            )
                            _release_yolo()
                            matched_new = False
                            if all_m.shape[0] > 0 and ref_emb is not None:
                                rm = _ensure_reid()
                                c_emb = _reid_embed_masks(
                                    rm, rgb_new, [all_m[i] for i in range(all_m.shape[0])], device=device
                                )
                                pos_arr, mar_arr = _reid_margin_scores(ref_emb, neg_bank, c_emb, pos_bank=pos_bank)
                                has_neg = bool(neg_bank.get("color"))
                                # Prefer highest-IoU match to previous target slot unless track is clearly broken
                                best_i: int | None = None
                                if newcomer_prev_packed is not None:
                                    un_prev = unpack_masks(newcomer_prev_packed).unsqueeze(1).float()
                                    prev_m = F.interpolate(un_prev, size=rgb_new.shape[:2], mode="nearest")[0, 0].cpu().numpy() > 0.5
                                    ious = [
                                        float((all_m[i] & prev_m).sum()) / max(float((all_m[i] | prev_m).sum()), 1.0)
                                        for i in range(all_m.shape[0])
                                    ]
                                    top_iou_i = int(np.argmax(ious))
                                    if ious[top_iou_i] >= 0.25 and not _reid_track_broken(
                                        float(pos_arr[top_iou_i]), float(mar_arr[top_iou_i]), has_neg
                                    ):
                                        best_i = top_iou_i
                                if best_i is None:
                                    passing = [
                                        i for i in range(len(pos_arr))
                                        if _reid_passes(float(pos_arr[i]), float(mar_arr[i]), has_neg)
                                    ]
                                    if passing:
                                        best_i = max(passing, key=lambda i: float(mar_arr[i]))
                                if best_i is None and newcomer_prev_packed is not None:
                                    # Target is partially occluded and missed by YOLO at the newcomer frame:
                                    # preserve SAM 3.1's own live mask as slot 0 so we don't kill a valid track.
                                    un_prev = unpack_masks(newcomer_prev_packed).unsqueeze(1).float()
                                    prev_m = F.interpolate(un_prev, size=rgb_new.shape[:2], mode="nearest")[0, 0].cpu().numpy() > 0.5
                                    if prev_m.any():
                                        max_a = float(all_a.max())
                                        dist = [
                                            int(i)
                                            for i in range(all_m.shape[0])
                                            if float(all_a[i]) >= _DISTRACTOR_MIN_REL_AREA * max_a
                                            and _mask_iou_bool(prev_m, all_m[i]) < 0.35
                                        ]
                                        dist.sort(key=lambda i: float(all_a[i]), reverse=True)
                                        dist = dist[: _DISTRACTOR_MAX_OBJECTS - 1]
                                        if dist:
                                            init_masks = np.concatenate([prev_m[None, ...], all_m[dist]], axis=0)
                                        else:
                                            init_masks = prev_m[None, ...]
                                        cur_s = t_new
                                        newcomers_used += 1
                                        reseed_frames.append(int(fwd_indices[cur_s]))
                                        matched_new = True
                                elif best_i is not None:
                                    # Grow multi-view positive gallery if target is cleanly matched & unoccluded
                                    if (
                                        float(pos_arr[best_i]) >= 0.78
                                        and (not has_neg or float(mar_arr[best_i]) >= 0.05)
                                        and all(
                                            _mask_iou_bool(all_m[best_i], all_m[j]) < 0.10
                                            for j in range(all_m.shape[0])
                                            if j != best_i
                                        )
                                    ):
                                        d_bi = c_emb[0][best_i] if c_emb[0] is not None else None
                                        _add_pos_emb(pos_bank, d_bi, c_emb[1][best_i])
                                    max_a = float(all_a.max())
                                    dist = [
                                        int(i)
                                        for i in range(all_m.shape[0])
                                        if i != best_i and float(all_a[i]) >= _DISTRACTOR_MIN_REL_AREA * max_a
                                    ]
                                    dist.sort(key=lambda i: float(all_a[i]), reverse=True)
                                    dist = dist[: _DISTRACTOR_MAX_OBJECTS - 1]
                                    if dist:
                                        clean_d = [
                                            i for i in dist if _mask_iou_bool(all_m[best_i], all_m[i]) < 0.25
                                        ]
                                        if clean_d:
                                            d_sub = c_emb[0][clean_d] if c_emb[0] is not None else None
                                            _add_neg_embs(neg_bank, (d_sub, c_emb[1][clean_d]), ref_emb)
                                    init_masks = all_m[[best_i] + dist]
                                    cur_s = t_new
                                    newcomers_used += 1
                                    reseed_frames.append(int(fwd_indices[cur_s]))
                                    matched_new = True
                            if matched_new:
                                continue
                            # Target already occluded at newcomer frame -> fall through to empty-track scan
                            aborted = True
                            drop_abs = t_new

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
                            include_distractors=single_target,
                            ref_emb=ref_emb if use_reid else None,
                            reid_model=_ensure_reid() if use_reid else None,
                            neg_bank=neg_bank if use_reid else None,
                            pos_bank=pos_bank if use_reid else None,
                        )
                        _release_yolo()
                        if next_hit is None:
                            break
                        rel_next, next_masks = next_hit
                        cur_s = scan_start + rel_next
                        init_masks = next_masks
                        reseeds_used += 1
                        reseed_frames.append(int(fwd_indices[cur_s]))
                        # Adaptive backward backfill (up to 120 frames, stopping once target truly vanishes for 8f)
                        # to capture the full re-emergence + peeking slivers before YOLO could detect a person box.
                        gap_back = min(cur_s - scan_start, max(1, 120 // stride))
                        if use_reid and single_target and gap_back >= 2 and init_masks.shape[0] > 0:
                            comfy.model_management.load_model_gpu(model)
                            k_re = int(init_masks.shape[0])
                            init_re = torch.from_numpy(init_masks.astype(np.float32)).unsqueeze(1).to(device=device, dtype=dtype)
                            re_back_idx = sample_u8_indices[cur_s - gap_back : cur_s + 1][::-1].copy()
                            view_re = _Uint8CHWView(frames_u8, indices=re_back_idx)
                            pbar.total = max(pbar.total, pbar.current + len(re_back_idx))
                            pb_re: torch.Tensor | None = None
                            try:
                                with _watch_empty_track(
                                    use_abort_hook,
                                    8,
                                    _TRACK_EMPTY_MIN_AREA_FRAC,
                                    device=device,
                                    target_only=True,
                                    reid_ctx=None,
                                ):
                                    tr_re = sam3_model.forward_video(
                                        images=view_re,
                                        initial_masks=init_re,
                                        pbar=pbar,
                                        text_prompts=None,
                                        new_det_thresh=0.5,
                                        max_objects=k_re,
                                        detect_interval=0,
                                        target_device=device,
                                        target_dtype=dtype,
                                    )
                                pb_re = tr_re.get("packed_masks")
                            except _EmptyTrackAbort as exc:
                                pb_re = exc.packed_prefix[: max(1, exc.drop_rel_idx)]
                            if pb_re is not None and pb_re.shape[0] > 1:
                                pb_re_fwd = pb_re.flip(0)[:-1]
                                fg_re, oth_re = _split_packed_target_and_other(pb_re_fwd, single_target)
                                _write_packed_slice(cur_s - int(pb_re_fwd.shape[0]), fg_re, oth_re)
        finally:
            reid_ctx = None
            _release_yolo()
            _release_reid()
        del frames_u8
        packed = packed_all
        packed_other = packed_other_all
        if reseed_frames or len(shots) > 1 or intro_skip_t is not None or reid_swaps > 0:
            parts: list[str] = []
            if len(shots) > 1:
                parts.append(f"shots={len(shots)}")
            if intro_skip_t is not None:
                parts.append(f"intro_seed=t{intro_skip_t}")
            if reseed_frames:
                parts.append(f"reseeded {len(reseed_frames)}x ({','.join(f't={t}' for t in reseed_frames)})")
            if reid_swaps > 0:
                parts.append(f"reid_swaps={reid_swaps}")
            print(f"[ForegroundGateFast] {' '.join(parts)}")

        if packed is None or packed.numel() == 0:
            if cpath is not None:
                save_packed_masks(cpath, {}, meta={"empty": True, "n": n, "h": h, "w": w}, prune_base_dir=get_cache_root())
            status = "miss" if cpath is not None else "off"
            zeros = torch.zeros((n, out_h, out_w), dtype=torch.float32, device=comfy.model_management.intermediate_device())
            return io.NodeOutput(
                zeros,
                zeros.clone(),
                ui=make_cache_ui(status, (time.perf_counter() - t0) * 1000.0, file_size_safe(cpath) if cpath else 0),
            )

        if cpath is not None:
            save_dict: dict[str, torch.Tensor] = {"packed": packed.detach().cpu().to(torch.uint8)}
            if packed_other is not None and packed_other.numel() > 0:
                save_dict["other_packed"] = packed_other.detach().cpu().to(torch.uint8)
            save_packed_masks(
                cpath,
                save_dict,
                meta={"empty": False, "n": n, "h": h, "w": w, "n_fwd": n_fwd, "fwd_indices": fwd_indices.tolist()},
                prune_base_dir=get_cache_root(),
            )

        out = _materialize_packed_gate(packed, fwd_indices, n, out_h, out_w, int(feather_px))
        if packed_other is not None and packed_other.numel() > 0:
            other_out = _materialize_packed_gate(packed_other, fwd_indices, n, out_h, out_w, 0)
        else:
            other_out = torch.zeros((n, out_h, out_w), dtype=torch.float32, device=out.device)
        if not keep_model_cached:
            comfy.model_management.soft_empty_cache()
        status = "miss" if cpath is not None else "off"
        return io.NodeOutput(
            out,
            other_out,
            ui=make_cache_ui(status, (time.perf_counter() - t0) * 1000.0, file_size_safe(cpath) if cpath else 0),
        )
