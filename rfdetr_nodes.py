"""Fast batched GPU RF-DETR-Seg-Small accessory protection mask node."""

from __future__ import annotations

import os
import struct
import time
from typing import Any

import comfy.model_management
import comfy.utils
import cv2
import folder_paths
import numpy as np
import torch
import torch.nn.functional as F
from comfy_api.latest import io

try:
    from ._ffmpeg import FfmpegFrameReader, is_probe_image, probe_exact_frame_count, probe_video, trim_malloc
    from ._mask_cache import (
        build_cache_key,
        cache_path,
        file_size_safe,
        get_cache_epoch,
        get_cache_root,
        load_packed_masks,
        make_cache_ui,
        resize_mask_chunked,
        save_packed_masks,
        unwrap_multicombo,
        video_identity,
    )
except ImportError:
    from _ffmpeg import FfmpegFrameReader, is_probe_image, probe_exact_frame_count, probe_video, trim_malloc
    from _mask_cache import (
        build_cache_key,
        cache_path,
        file_size_safe,
        get_cache_epoch,
        get_cache_root,
        load_packed_masks,
        make_cache_ui,
        resize_mask_chunked,
        save_packed_masks,
        unwrap_multicombo,
        video_identity,
    )

DEFAULT_RFDETR_MODEL = "garment-detector-seg/checkpoint_best_ema.pth"

# resoa/garment-detector-seg (Fashionpedia 46-class) accessory / sub-part IDs.
RFDETR_CLASS_IDS: dict[str, int] = {
    "glasses": 13,
    "hat": 14,
    "headband": 15,
    "tie": 16,
    "glove": 17,
    "watch": 18,
    "belt": 19,
    "leg_warmer": 20,
    "tights_stockings": 21,
    "sock": 22,
    "shoe": 23,
    "bag_wallet": 24,
    "scarf": 25,
    "umbrella": 26,
    "hood": 27,
    "collar": 28,
    "sleeve": 31,
}

RFDETR_CLASS_OPTIONS: list[str] = list(RFDETR_CLASS_IDS.keys())

# Verified defaults: 5 keepers ON, leg_warmer and noisy/bleeding classes OFF.
DEFAULT_ENABLED_CLASSES: frozenset[str] = frozenset({
    "glasses",
    "hat",
    "headband",
    "glove",
    "watch",
})
DEFAULT_RFDETR_CLASSES: list[str] = [k for k in RFDETR_CLASS_OPTIONS if k in DEFAULT_ENABLED_CLASSES]

_GLOVE_CLASS_ID = RFDETR_CLASS_IDS["glove"]
_EXPOSED_CLASS_IDS: frozenset[int] = frozenset(RFDETR_CLASS_IDS.values())
RFDETR_CACHE_FLOOR: float = 0.15
_DET_HDR_STRUCT = struct.Struct("<III")
_DET_REC_STRUCT = struct.Struct("<IBf")
_PREDICTOR_CACHE: tuple[tuple[str, torch.dtype, str], Any] | None = None


def serialize_rfdetr_detections(
    dets: list[tuple[int, int, float, bytes]],
    h: int,
    w: int,
) -> bytes:
    """Serialize sparse (frame_idx, class_id, score_f32, packed_mask_bytes) records compactly."""
    mask_nbytes = (int(h) * int(w) + 7) // 8
    count = len(dets)
    buf = bytearray(_DET_HDR_STRUCT.size + count * (_DET_REC_STRUCT.size + mask_nbytes))
    _DET_HDR_STRUCT.pack_into(buf, 0, count, int(h), int(w))
    rec_off = _DET_HDR_STRUCT.size
    mask_off = rec_off + count * _DET_REC_STRUCT.size
    for fidx, cid, score, mbytes in dets:
        if len(mbytes) != mask_nbytes:
            raise ValueError(f"Expected packed mask of {mask_nbytes} bytes, got {len(mbytes)}")
        _DET_REC_STRUCT.pack_into(buf, rec_off, int(fidx), int(cid), float(score))
        rec_off += _DET_REC_STRUCT.size
        buf[mask_off : mask_off + mask_nbytes] = mbytes
        mask_off += mask_nbytes
    return bytes(buf)


def deserialize_rfdetr_detections(
    blob: bytes,
    *,
    expected_hw: tuple[int, int] | None = None,
    max_frames: int = 0,
) -> tuple[list[tuple[int, int, float, memoryview]], tuple[int, int]] | None:
    """Parse sparse RF-DETR detection blob, returning None on corrupt/mismatched data."""
    if len(blob) < _DET_HDR_STRUCT.size:
        return None
    count, sh, sw = _DET_HDR_STRUCT.unpack_from(blob, 0)
    if sh <= 0 or sw <= 0:
        return None
    if expected_hw is not None and (sh, sw) != (int(expected_hw[0]), int(expected_hw[1])):
        return None
    mask_nbytes = (sh * sw + 7) // 8
    expected_len = _DET_HDR_STRUCT.size + count * (_DET_REC_STRUCT.size + mask_nbytes)
    if len(blob) != expected_len:
        return None
    mv = memoryview(blob)
    rec_off = _DET_HDR_STRUCT.size
    mask_off = rec_off + count * _DET_REC_STRUCT.size
    dets: list[tuple[int, int, float, memoryview]] = []
    for _ in range(count):
        fidx, cid, score = _DET_REC_STRUCT.unpack_from(mv, rec_off)
        if max_frames > 0 and fidx >= max_frames:
            return None
        dets.append((fidx, cid, score, mv[mask_off : mask_off + mask_nbytes]))
        rec_off += _DET_REC_STRUCT.size
        mask_off += mask_nbytes
    return dets, (sh, sw)


def build_rfdetr_masks_from_detections(
    dets: list[tuple[int, int, float, bytes | memoryview]],
    eff_b: int,
    hw: tuple[int, int],
    always_ids: set[int],
    *,
    glove_enabled: bool = True,
    threshold: float = 0.30,
    glove_min_consec_frames: int = 3,
    target_frames: int = 0,
    out_size: tuple[int, int] | None = None,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Reconstruct [final_n, oh, ow] float32 mask from sparse detections matching PyTorch float32 '>'."""
    sh, sw = int(hw[0]), int(hw[1])
    oh, ow = (int(out_size[0]), int(out_size[1])) if out_size is not None else (sh, sw)
    need_resize = (sh, sw) != (oh, ow)
    final_n = int(target_frames) if target_frames > eff_b else eff_b
    idev = device if device is not None else comfy.model_management.intermediate_device()
    out = torch.zeros((final_n, oh, ow), dtype=torch.float32, device=idev)
    if eff_b == 0 or (not always_ids and not glove_enabled):
        return out

    thresh_f32 = np.float32(threshold)
    always_items: list[tuple[int, bytes | memoryview]] = []
    glove_items: list[tuple[int, bytes | memoryview]] = []
    glove_flags = [False] * eff_b
    for fidx, cid, score, mbytes in dets:
        if not (0 <= fidx < eff_b):
            continue
        if not (np.float32(score) > thresh_f32):
            continue
        if cid in always_ids:
            always_items.append((fidx, mbytes))
        if glove_enabled and cid == _GLOVE_CLASS_ID:
            glove_flags[fidx] = True
            glove_items.append((fidx, mbytes))

    if glove_enabled and glove_items:
        glove_keep = filter_consecutive_runs(glove_flags, min_run=max(1, int(glove_min_consec_frames)))
        for fidx, mbytes in glove_items:
            if glove_keep[fidx]:
                always_items.append((fidx, mbytes))

    if not always_items:
        return out

    always_np = np.zeros((eff_b, sh, sw), dtype=bool)
    px = sh * sw
    for fidx, mbytes in always_items:
        always_np[fidx] |= np.unpackbits(np.frombuffer(mbytes, dtype=np.uint8), count=px).reshape(sh, sw).astype(
            bool, copy=False
        )

    for s in range(0, eff_b, 16):
        e = min(s + 16, eff_b)
        ct = torch.from_numpy(always_np[s:e]).to(dtype=torch.float32)
        if need_resize:
            ct = F.interpolate(ct.unsqueeze(1), size=(oh, ow), mode="bilinear", align_corners=False)[:, 0]
        out[s:e] = ct.to(device=idev)
    if 0 < eff_b < final_n:
        out[eff_b:] = out[eff_b - 1]
    return out


def resolve_rfdetr_class_ids(**flags: bool) -> tuple[set[int], bool]:
    """Return (always_on_class_ids, glove_enabled) from per-class boolean toggles."""
    always_ids: set[int] = set()
    glove_enabled = False
    for name, cid in RFDETR_CLASS_IDS.items():
        enabled = flags.get(name, name in DEFAULT_ENABLED_CLASSES)
        if not enabled:
            continue
        if name == "glove":
            glove_enabled = True
        else:
            always_ids.add(cid)
    return always_ids, glove_enabled


def resolve_rfdetr_selection(
    selected: list[str] | tuple[str, ...] | set[str] | dict[str, Any] | None,
) -> tuple[set[int], bool]:
    """Return (always_on_class_ids, glove_enabled) from a MultiCombo list or {'__value__': [...]}; unknown names ignored."""
    active = set(unwrap_multicombo(selected, DEFAULT_ENABLED_CLASSES))
    return resolve_rfdetr_class_ids(**{k: (k in active) for k in RFDETR_CLASS_IDS})


def filter_consecutive_runs(flags: list[bool], min_run: int = 3) -> list[bool]:
    """Keep only contiguous True runs of length >= min_run (suppresses 1-2 frame false positives)."""
    n = len(flags)
    if min_run <= 1 or n == 0:
        return list(flags)
    keep = [False] * n
    i = 0
    while i < n:
        if not flags[i]:
            i += 1
            continue
        j = i
        while j < n and flags[j]:
            j += 1
        if (j - i) >= min_run:
            for k in range(i, j):
                keep[k] = True
        i = j
    return keep


def _rfdetr_dir() -> str:
    return os.path.join(folder_paths.models_dir, "rfdetr")


def _list_rfdetr_models() -> list[str]:
    base = _rfdetr_dir()
    found: list[str] = []
    if os.path.isdir(base):
        for root, _, files in os.walk(base):
            for fname in files:
                if fname.lower().endswith(".pth"):
                    rel = os.path.relpath(os.path.join(root, fname), base).replace("\\", "/")
                    found.append(rel)
    found.sort()
    if DEFAULT_RFDETR_MODEL in found:
        found.remove(DEFAULT_RFDETR_MODEL)
        found.insert(0, DEFAULT_RFDETR_MODEL)
    elif not found:
        found.append(DEFAULT_RFDETR_MODEL)
    return found


def _get_predictor_native(predictor: Any) -> Any:
    return getattr(predictor, "_native_model", predictor)


def _get_predictor_model(predictor: Any) -> Any:
    native = _get_predictor_native(predictor)
    wrapper = getattr(native, "model", None) if native is not None else None
    return getattr(wrapper, "inference_model", None)


def _set_predictor_device(predictor: Any, device: torch.device | str) -> None:
    dev = torch.device(device)
    inf_model = _get_predictor_model(predictor)
    if inf_model is not None:
        inf_model.to(device=dev)
    native = _get_predictor_native(predictor)
    wrapper = getattr(native, "model", None) if native is not None else None
    if wrapper is not None and hasattr(wrapper, "device"):
        wrapper.device = dev


def _get_direct_rfdetr_spec(
    predictor: Any,
) -> tuple[Any, int, list[float], list[float], int, torch.dtype] | None:
    """Return (inf_model, resolution, means, stds, num_select, dtype) if direct GPU forward is supported."""
    native = _get_predictor_native(predictor)
    wrapper = getattr(native, "model", None) if native is not None else None
    inf_model = getattr(wrapper, "inference_model", None) if wrapper is not None else None
    if inf_model is None or not callable(inf_model):
        return None
    if getattr(getattr(wrapper, "args", None), "use_grouppose_keypoints", False):
        return None
    res = getattr(wrapper, "resolution", None)
    means = getattr(native, "means", None)
    stds = getattr(native, "stds", None)
    num_select = getattr(getattr(wrapper, "postprocess", None), "num_select", None)
    if (
        not isinstance(res, int)
        or res <= 0
        or not means
        or not stds
        or len(means) != 3
        or len(stds) != 3
        or not isinstance(num_select, int)
        or num_select <= 0
    ):
        return None
    opt_dtype = getattr(native, "_optimized_dtype", None)
    if opt_dtype is None:
        try:
            opt_dtype = next(inf_model.parameters()).dtype
        except (AttributeError, StopIteration):
            opt_dtype = torch.float32
    return inf_model, res, [float(v) for v in means], [float(v) for v in stds], num_select, opt_dtype


def _parse_rfdetr_outputs(raw_out: Any) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Extract (pred_logits, pred_masks) from exported tuple or dict model outputs."""
    if isinstance(raw_out, dict):
        logits = raw_out.get("pred_logits")
        masks = raw_out.get("pred_masks")
    elif isinstance(raw_out, tuple) and len(raw_out) == 3:
        logits, masks = raw_out[1], raw_out[2]
    else:
        return None
    if (
        torch.is_tensor(logits)
        and torch.is_tensor(masks)
        and logits.ndim == 3
        and masks.ndim == 4
    ):
        return logits, masks
    return None


def _union_selected_masks_gpu(
    masks_b: torch.Tensor,
    q_indices: torch.Tensor,
    out_h: int,
    out_w: int,
) -> torch.Tensor | None:
    if q_indices.numel() == 0:
        return None
    sel_m = masks_b[q_indices].float()
    acc = torch.zeros((out_h, out_w), dtype=torch.bool, device=masks_b.device)
    for ms in range(0, sel_m.shape[0], 32):
        up = F.interpolate(
            sel_m[ms : ms + 32].unsqueeze(1),
            size=(out_h, out_w),
            mode="bilinear",
            align_corners=False,
        ).squeeze(1)
        acc |= (up > 0.0).any(dim=0)
    return acc


def _load_rfdetr_predictor(
    model_name: str,
    batch_size: int = 8,
    run_dtype: torch.dtype = torch.float32,
    run_device: torch.device | str | None = None,
) -> Any:
    global _PREDICTOR_CACHE
    path = os.path.join(_rfdetr_dir(), model_name.replace("/", os.sep))
    dev_str = str(torch.device(run_device)) if run_device is not None else "cpu"
    # compile=False ignores batch_size at predictor construction (_optimized_batch_size=None),
    # so omit batch_size from the cache key; eager batching is passed as predict(..., batch=bs).
    key = (path, run_dtype, dev_str)
    if _PREDICTOR_CACHE is not None and _PREDICTOR_CACHE[0] == key:
        return _PREDICTOR_CACHE[1]

    if not os.path.isfile(path):
        raise FileNotFoundError(f"RF-DETR checkpoint not found: {path}")

    try:
        from rfdetr import RFDETR
    except ImportError as exc:
        raise ImportError(
            "rfdetr package is required for RFDetrAccessoryFast. Install it with: pip install rfdetr"
        ) from exc
    try:
        from rfdetr.detr import RFDETRInference
    except ImportError:
        RFDETRInference = None

    model = RFDETR.from_checkpoint(path, device="cpu")
    native_wrapper = getattr(model, "model", None)
    inner_model = getattr(native_wrapper, "model", None) if native_wrapper is not None else None
    from_owned = getattr(RFDETRInference, "_from_owned_model", None) if RFDETRInference is not None else None
    if (
        inner_model is not None
        and callable(getattr(inner_model, "export", None))
        and callable(from_owned)
        and hasattr(native_wrapper, "resolution")
    ):
        # We own this freshly loaded instance, so export in-place instead of deepcopying inside model.inference().
        inner_model.eval()
        inner_model.export()
        inner_model.to(dtype=run_dtype)
        native_wrapper.inference_model = inner_model
        if hasattr(native_wrapper, "device"):
            native_wrapper.device = torch.device("cpu")
        model._is_optimized_for_inference = True
        model._has_warned_about_not_being_optimized_for_inference = False
        model._optimized_has_been_compiled = False
        model._optimized_batch_size = None
        model._optimized_resolution = native_wrapper.resolution
        model._optimized_dtype = run_dtype
        model._optimized_inplace = True
        predictor = from_owned(model)
    else:
        predictor = model.inference(compile=False, batch_size=int(batch_size), dtype=run_dtype)
    _PREDICTOR_CACHE = (key, predictor)
    return predictor


def run_rfdetr_accessory_masks(
    predictor: Any,
    image: torch.Tensor | None,
    always_ids: set[int],
    *,
    glove_enabled: bool = True,
    threshold: float = 0.30,
    batch_size: int = 8,
    glove_min_consec_frames: int = 3,
    active_frames: int = 0,
    device: torch.device | None = None,
    output_native_res: bool = False,
    offload_to_cpu: bool = True,
    collect_dets: bool = False,
    cache_floor: float | None = None,
    source_video_path: str | None = None,
    target_fps: float = 0.0,
    skip_first_frames: int = 0,
    target_frames: int = 0,
    src_hw: tuple[int, int] | None = None,
) -> torch.Tensor | tuple[torch.Tensor, bytes]:
    """Run batched RF-DETR-Seg inference and return mask (or (mask, sparse_dets_blob) when collect_dets=True)."""
    use_stream = is_probe_image(image)
    raw_path = str(source_video_path).strip() if source_video_path else ""
    if use_stream:
        if not raw_path:
            raise ValueError("RFDetrAccessoryFast requires source_video_path when image is unwired or probe-only")
        if src_hw is None:
            info = probe_video(raw_path)
            h, w = int(info["height"]), int(info["width"])
        else:
            info = None
            h, w = int(src_hw[0]), int(src_hw[1])
        if active_frames and active_frames > 0:
            eff_b = int(active_frames)
        else:
            if info is None:
                info = probe_video(raw_path)
            eff_fps = float(target_fps) if target_fps and target_fps > 0 else float(info["fps"] or 24.0)
            eff_b = probe_exact_frame_count(raw_path, info, eff_fps, skip_first_frames, 0)
        b = max(int(target_frames), eff_b) if target_frames and target_frames > 0 else eff_b
    else:
        assert image is not None
        b, h, w = int(image.shape[0]), int(image.shape[1]), int(image.shape[2])
        eff_b = b if not active_frames or active_frames <= 0 else min(active_frames, b)
    out_h, out_w = (min(h, 384), min(w, 384)) if output_native_res else (h, w)
    idev = comfy.model_management.intermediate_device()
    out = torch.zeros((b, out_h, out_w), dtype=torch.float32, device=idev)
    if eff_b == 0 or (not collect_dets and not always_ids and not glove_enabled):
        return (out, serialize_rfdetr_detections([], out_h, out_w)) if collect_dets else out

    run_device = device if device is not None else comfy.model_management.get_torch_device()
    bs = max(1, int(batch_size))
    glove_raw: list[np.ndarray | None] = [None] * eff_b
    glove_flags = [False] * eff_b
    always_np = np.zeros((eff_b, out_h, out_w), dtype=bool) if not collect_dets else None
    dets_list: list[tuple[int, int, float, bytes]] = []
    pre_resize = output_native_res and (h, w) != (out_h, out_w)

    pbar = comfy.utils.ProgressBar(eff_b)
    comfy.model_management.free_memory(int(1.5 * 1024**3), run_device)
    _set_predictor_device(predictor, run_device)
    direct = _get_direct_rfdetr_spec(predictor)
    mean_t = std_t = None
    always_lut: torch.Tensor | None = None
    exposed_lut: torch.Tensor | None = None
    thresh_f = float(cache_floor) if (collect_dets and cache_floor is not None) else float(threshold)
    thresh_f32 = np.float32(thresh_f)

    stream_w, stream_h = (direct[1], direct[1]) if direct is not None else ((out_w, out_h) if pre_resize else (w, h))
    reader: FfmpegFrameReader | None = (
        FfmpegFrameReader(
            raw_path,
            stream_w,
            stream_h,
            fps=target_fps,
            skip_first_frames=skip_first_frames,
            frame_load_cap=eff_b,
            scale_flags="bilinear",
        )
        if use_stream
        else None
    )
    fallback_reader: FfmpegFrameReader | None = None
    try:
        with torch.inference_mode():
            for start in range(0, eff_b, bs):
                comfy.model_management.throw_exception_if_processing_interrupted()
                end = min(start + bs, eff_b)
                cb = end - start

                if direct is not None:
                    inf_model, model_res, means, stds, num_select, opt_dtype = direct
                    if mean_t is None or std_t is None:
                        mean_t = torch.tensor(means, dtype=torch.float32, device=run_device).view(1, 3, 1, 1)
                        std_t = torch.tensor(stds, dtype=torch.float32, device=run_device).view(1, 3, 1, 1)
                    if reader is not None:
                        chunk = (
                            reader.read_chunk_u8(cb)
                            .to(device=run_device, dtype=torch.float32)
                            .div_(255.0)
                            .movedim(-1, 1)
                        )
                    else:
                        assert image is not None
                        chunk = (
                            image[start:end, :, :, :3]
                            .to(device=run_device, dtype=torch.float32)
                            .clamp_(0.0, 1.0)
                            .movedim(-1, 1)
                        )
                    if (int(chunk.shape[2]), int(chunk.shape[3])) != (model_res, model_res):
                        chunk = F.interpolate(
                            chunk, size=(model_res, model_res), mode="bilinear", align_corners=False, antialias=False
                        )
                    inp = ((chunk - mean_t) / std_t).to(dtype=opt_dtype)
                    parsed = _parse_rfdetr_outputs(inf_model(inp))
                    if parsed is not None:
                        pred_logits, pred_masks = parsed
                        num_cls = int(pred_logits.shape[2])
                        if collect_dets:
                            if exposed_lut is None or int(exposed_lut.shape[0]) != num_cls:
                                exposed_lut = torch.zeros(num_cls, dtype=torch.bool, device=run_device)
                                for cid in _EXPOSED_CLASS_IDS:
                                    if 0 <= cid < num_cls:
                                        exposed_lut[cid] = True
                        elif always_lut is None or int(always_lut.shape[0]) != num_cls:
                            always_lut = torch.zeros(num_cls, dtype=torch.bool, device=run_device)
                            for cid in always_ids:
                                if 0 <= cid < num_cls:
                                    always_lut[cid] = True
                        flat = pred_logits.float().sigmoid().view(cb, -1)
                        k = min(num_select, int(flat.shape[1]))
                        topk_idx = torch.argsort(flat, dim=1, descending=True, stable=True)[:, :k]
                        scores = flat.gather(1, topk_idx)
                        q_idx = topk_idx // num_cls
                        labels = topk_idx % num_cls
                        if collect_dets and exposed_lut is not None:
                            for bi in range(cb):
                                keep_base = scores[bi] > thresh_f
                                sel = torch.nonzero(keep_base & exposed_lut[labels[bi]], as_tuple=False).squeeze(1)
                                if sel.numel() == 0:
                                    continue
                                q_sel = q_idx[bi][sel]
                                cls_sel = labels[bi][sel].cpu().numpy()
                                sc_sel = scores[bi][sel].cpu().numpy()
                                sel_m = pred_masks[bi][q_sel].float()
                                m_cursor = 0
                                for ms in range(0, int(sel_m.shape[0]), 32):
                                    up = F.interpolate(
                                        sel_m[ms : ms + 32].unsqueeze(1),
                                        size=(out_h, out_w),
                                        mode="bilinear",
                                        align_corners=False,
                                    ).squeeze(1)
                                    up_np = (up > 0.0).cpu().numpy()
                                    packed_rows = np.packbits(up_np.reshape(up_np.shape[0], -1), axis=1)
                                    for j in range(packed_rows.shape[0]):
                                        idx = m_cursor + j
                                        dets_list.append(
                                            (start + bi, int(cls_sel[idx]), float(sc_sel[idx]), packed_rows[j].tobytes())
                                        )
                                    m_cursor += packed_rows.shape[0]
                        else:
                            batch_always = torch.zeros((cb, out_h, out_w), dtype=torch.bool, device=run_device)
                            has_any_always = False
                            for bi in range(cb):
                                keep_base = scores[bi] > thresh_f
                                if always_ids and always_lut is not None:
                                    a_sel = q_idx[bi][keep_base & always_lut[labels[bi]]]
                                    am = _union_selected_masks_gpu(pred_masks[bi], a_sel, out_h, out_w)
                                    if am is not None:
                                        batch_always[bi] = am
                                        has_any_always = True
                                if glove_enabled:
                                    g_sel = q_idx[bi][keep_base & (labels[bi] == _GLOVE_CLASS_ID)]
                                    gm_t = _union_selected_masks_gpu(pred_masks[bi], g_sel, out_h, out_w)
                                    if gm_t is not None:
                                        glove_raw[start + bi] = gm_t.cpu().numpy()
                                        glove_flags[start + bi] = True
                            if has_any_always and always_np is not None:
                                always_np[start:end] = batch_always.cpu().numpy()
                        pbar.update(cb)
                        continue
                    direct = None
                    if use_stream and reader is not None:
                        reader.close()
                        reader = None
                        fb_w, fb_h = (out_w, out_h) if pre_resize else (w, h)
                        fallback_reader = FfmpegFrameReader(
                            raw_path,
                            fb_w,
                            fb_h,
                            fps=target_fps,
                            skip_first_frames=skip_first_frames + start,
                            frame_load_cap=eff_b - start,
                            scale_flags="bilinear",
                        )

                if use_stream:
                    active_reader = fallback_reader if fallback_reader is not None else reader
                    assert active_reader is not None
                    chunk_u8 = active_reader.read_chunk_u8(cb).contiguous().numpy()
                elif pre_resize:
                    assert image is not None
                    chunk = image[start:end, :, :, :3].to(device=run_device, dtype=torch.float32).movedim(-1, 1)
                    chunk = F.interpolate(chunk, size=(out_h, out_w), mode="bilinear", align_corners=False)
                    chunk_u8 = (
                        chunk.clamp_(0.0, 1.0).mul_(255.0).round_().to(torch.uint8).movedim(1, -1).cpu().contiguous().numpy()
                    )
                else:
                    assert image is not None
                    chunk_u8 = (
                        image[start:end, :, :, :3]
                        .to(device=run_device, dtype=torch.float32)
                        .clamp_(0.0, 1.0)
                        .mul_(255.0)
                        .round_()
                        .to(torch.uint8)
                        .cpu()
                        .contiguous()
                        .numpy()
                    )
                frames = [chunk_u8[k] for k in range(chunk_u8.shape[0])]
                batch_out = predictor.predict(frames, threshold=thresh_f, include_source_image=False, batch=bs)
                if not isinstance(batch_out, list):
                    batch_out = [batch_out]

                for bi, pred in enumerate(batch_out):
                    fidx = start + bi
                    det = getattr(pred, "detections", pred)
                    if det is None or len(det) == 0 or getattr(det, "mask", None) is None:
                        continue
                    confs = getattr(det, "confidence", None)
                    gm: np.ndarray | None = None
                    for j in range(len(det)):
                        cid = int(det.class_id[j])
                        if collect_dets:
                            if cid not in _EXPOSED_CLASS_IDS:
                                continue
                            score = float(confs[j]) if confs is not None else 1.0
                            if confs is not None and not (np.float32(score) > thresh_f32):
                                continue
                            m = np.asarray(det.mask[j], dtype=bool)
                            if m.shape != (out_h, out_w):
                                m = cv2.resize(m.astype(np.uint8), (out_w, out_h), interpolation=cv2.INTER_NEAREST) > 0
                            dets_list.append((fidx, cid, score, np.packbits(m, axis=None).tobytes()))
                        else:
                            want_always = cid in always_ids
                            want_glove = glove_enabled and cid == _GLOVE_CLASS_ID
                            if not want_always and not want_glove:
                                continue
                            m = np.asarray(det.mask[j], dtype=bool)
                            if m.shape != (out_h, out_w):
                                m = cv2.resize(m.astype(np.uint8), (out_w, out_h), interpolation=cv2.INTER_NEAREST) > 0
                            if want_always and always_np is not None:
                                always_np[fidx] |= m
                            if want_glove:
                                gm = m if gm is None else (gm | m)
                    if not collect_dets and gm is not None:
                        glove_raw[fidx] = gm
                        glove_flags[fidx] = True
                pbar.update(cb)
    finally:
        if reader is not None:
            reader.close()
        if fallback_reader is not None:
            fallback_reader.close()
        if offload_to_cpu:
            _set_predictor_device(predictor, "cpu")
        if run_device.type == "cuda":
            comfy.model_management.soft_empty_cache()

    if collect_dets:
        blob = serialize_rfdetr_detections(dets_list, out_h, out_w)
        masks = build_rfdetr_masks_from_detections(
            dets_list,
            eff_b,
            (out_h, out_w),
            always_ids,
            glove_enabled=glove_enabled,
            threshold=threshold,
            glove_min_consec_frames=glove_min_consec_frames,
            target_frames=b,
            out_size=None,
            device=idev,
        )
        return masks, blob

    assert always_np is not None
    if glove_enabled:
        glove_keep = filter_consecutive_runs(glove_flags, min_run=max(1, int(glove_min_consec_frames)))
        for fidx in range(eff_b):
            if glove_keep[fidx] and glove_raw[fidx] is not None:
                always_np[fidx] |= glove_raw[fidx]

    # Chunked bool -> float32 copy avoids allocating a full temporary [eff_b, H, W] float32 array.
    for s in range(0, eff_b, 16):
        e = min(s + 16, eff_b)
        out[s:e] = torch.from_numpy(always_np[s:e]).to(device=idev, dtype=torch.float32)
    if 0 < eff_b < b:
        out[eff_b:] = out[eff_b - 1]
    return out


class RFDetrAccessoryFast(io.ComfyNode):
    """Fast batched GPU RF-DETR-Seg-Small accessory protection mask node (Fashionpedia 46-class)."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="RFDetrAccessoryFast",
            display_name="RF-DETR Accessory Protect (Fast)",
            category="mask/minimax",
            has_intermediate_output=True,
            search_aliases=["rfdetr", "rf-detr", "accessory", "glasses", "hat", "glove", "protect"],
            inputs=[
                io.Image.Input("image", optional=True, tooltip="Video frames to scan for accessories (optional when disk-streaming via source_video_path)."),
                io.Combo.Input(
                    "model",
                    options=_list_rfdetr_models(),
                    default=DEFAULT_RFDETR_MODEL,
                    tooltip="Accessory detector checkpoint in models/rfdetr/.",
                ),
                io.Float.Input(
                    "threshold",
                    default=0.30,
                    min=0.05,
                    max=0.95,
                    step=0.01,
                    tooltip="Detection confidence cutoff. Lower catches more items; higher reduces false alarms.",
                ),
                io.MultiCombo.Input(
                    "protect_classes",
                    options=RFDETR_CLASS_OPTIONS,
                    default=list(DEFAULT_RFDETR_CLASSES),
                    chip=True,
                    placeholder="None (nothing protected)",
                    tooltip=(
                        "Items to keep unchanged (not edited). Default: glasses, hat, headband, glove, watch. "
                        "Gloves must appear for multiple frames in a row (see Advanced: glove_min_consec_frames). "
                        "Tip: bag_wallet, sock, shoe, and sleeve can trigger false cutouts on skirts or outfits."
                    ),
                ),
                io.String.Input(
                    "source_video_path",
                    force_input=True,
                    optional=True,
                    tooltip="Optional video file path from Load Video (Fast). Lets the disk cache stay valid when you change video resolution.",
                ),
                io.Int.Input(
                    "batch_size",
                    default=8,
                    min=1,
                    max=32,
                    advanced=True,
                    tooltip="How many frames to scan at once. Higher is faster but uses more GPU memory.",
                ),
                io.Int.Input(
                    "glove_min_consec_frames",
                    default=3,
                    min=1,
                    max=30,
                    advanced=True,
                    tooltip="Only keep glove detections that last at least this many frames in a row to drop brief flicker (1 turns filtering off).",
                ),
                io.Int.Input(
                    "active_frames",
                    default=0,
                    min=0,
                    max=100000,
                    optional=True,
                    advanced=True,
                    tooltip="Only scan the first N frames; later padded frames copy the last scanned mask (0 = scan all frames).",
                ),
                io.Boolean.Input(
                    "output_native_res",
                    default=True,
                    optional=True,
                    advanced=True,
                    tooltip="Return smaller 384x384 masks to save RAM. Prep Mask (Fast) scales them back up automatically.",
                ),
                io.Boolean.Input(
                    "keep_model_cached",
                    default=False,
                    optional=True,
                    advanced=True,
                    tooltip="Keep model weights in RAM between runs for faster repeats. Turn off to free RAM before generation.",
                ),
                io.Boolean.Input(
                    "disk_cache",
                    default=True,
                    optional=True,
                    advanced=True,
                    tooltip="Save masks to disk so reruns skip this node when you only change the prompt, mask prep, or resolution.",
                ),
                io.Float.Input(
                    "target_fps",
                    default=0.0,
                    min=0.0,
                    max=120.0,
                    step=0.5,
                    optional=True,
                    advanced=True,
                    tooltip="Connect Load Video (Fast) fps so the disk cache knows which clip timing was used (0 = unset).",
                ),
                io.Int.Input(
                    "skip_first_frames",
                    default=0,
                    min=0,
                    max=100000,
                    optional=True,
                    advanced=True,
                    tooltip="Connect Load Video (Fast) skip_first_frames so the disk cache matches the trimmed start frame.",
                ),
                io.Int.Input(
                    "target_frames",
                    default=0,
                    min=0,
                    max=100000,
                    optional=True,
                    advanced=True,
                    tooltip="Connect Load Video (Fast) padded_frames when disk-streaming so output masks pad tail frames identically (0 = active_frames).",
                ),
            ],
            outputs=[
                io.Mask.Output(
                    display_name="mask",
                    tooltip="Mask of protected accessories (wire to Prep Mask protect_mask).",
                ),
            ],
        )

    @classmethod
    def fingerprint_inputs(cls, **kwargs):
        return get_cache_epoch("RFDetrAccessoryFast")

    @classmethod
    def execute(
        cls,
        image: torch.Tensor | None = None,
        model: str = DEFAULT_RFDETR_MODEL,
        threshold: float = 0.30,
        protect_classes: list[str] | None = None,
        batch_size: int = 8,
        glove_min_consec_frames: int = 3,
        active_frames: int = 0,
        output_native_res: bool = True,
        keep_model_cached: bool = False,
        disk_cache: bool = True,
        source_video_path: str | None = None,
        target_fps: float = 0.0,
        skip_first_frames: int = 0,
        target_frames: int = 0,
    ) -> io.NodeOutput:
        t0 = time.perf_counter()
        always_ids, glove_enabled = resolve_rfdetr_selection(protect_classes)
        use_stream = is_probe_image(image)
        raw_path = str(source_video_path).strip() if source_video_path else ""
        src_info = None
        if use_stream:
            if not raw_path:
                raise ValueError("RFDetrAccessoryFast requires source_video_path when image is unwired or probe-only")
            if not output_native_res or not active_frames or active_frames <= 0:
                src_info = probe_video(raw_path)
            if active_frames and active_frames > 0:
                eff_b = int(active_frames)
            else:
                assert src_info is not None
                eff_fps = float(target_fps) if target_fps and target_fps > 0 else float(src_info["fps"] or 24.0)
                eff_b = probe_exact_frame_count(raw_path, src_info, eff_fps, skip_first_frames, 0)
            b = max(int(target_frames), eff_b) if target_frames and target_frames > 0 else eff_b
            if src_info is not None:
                h, w = int(src_info["height"]), int(src_info["width"])
                native_hw = (min(h, 384), min(w, 384))
            else:
                h, w = 384, 384
                native_hw = (384, 384)
            out_size = None if output_native_res else (h, w)
        else:
            assert image is not None
            b, h, w = int(image.shape[0]), int(image.shape[1]), int(image.shape[2])
            native_hw = (min(h, 384), min(w, 384))
            eff_b = b if not active_frames or active_frames <= 0 else min(int(active_frames), b)
            out_size = None if output_native_res else (h, w)

        if not always_ids and not glove_enabled:
            oh, ow = native_hw if output_native_res else (h, w)
            return io.NodeOutput(
                torch.zeros((b, oh, ow), dtype=torch.float32, device=comfy.model_management.intermediate_device()),
                ui=make_cache_ui("off", (time.perf_counter() - t0) * 1000.0),
            )
        run_device = comfy.model_management.get_torch_device()
        if run_device.type == "cuda":
            major, _ = torch.cuda.get_device_capability(run_device)
            run_dtype = torch.bfloat16 if major >= 8 else torch.float16
        else:
            run_dtype = torch.float32

        cpath: str | None = None
        if disk_cache:
            vid_id = video_identity(
                source_video_path,
                None if use_stream else image,
                target_fps=target_fps,
                skip_first_frames=skip_first_frames,
                active_frames=eff_b,
            )
            if vid_id is not None:
                key = build_cache_key(
                    "RFDetrAccessoryFast",
                    {
                        "vid": vid_id,
                        "model": model,
                        "active_frames": int(active_frames),
                        "run_dtype": str(run_dtype),
                        "native_hw": list(native_hw),
                        "fmt": "rfdetr_dets_v1",
                    },
                )
                cpath = cache_path("RFDetrAccessoryFast", key)
                loaded = load_packed_masks(cpath, target_frames=b)
                if loaded is not None:
                    got, meta = loaded
                    min_thresh_raw = meta.get("min_thresh")
                    saved_n = meta.get("saved_n")
                    dets_blob = got.get("dets")
                    if (
                        isinstance(dets_blob, bytes)
                        and isinstance(min_thresh_raw, (int, float))
                        and not isinstance(min_thresh_raw, bool)
                        and isinstance(saved_n, int)
                        and not isinstance(saved_n, bool)
                        and saved_n == eff_b
                        and meta.get("h") == native_hw[0]
                        and meta.get("w") == native_hw[1]
                        and float(threshold) >= float(min_thresh_raw) - 1e-6
                    ):
                        parsed = deserialize_rfdetr_detections(dets_blob, expected_hw=native_hw, max_frames=eff_b)
                        if parsed is not None:
                            dets, det_hw = parsed
                            masks = build_rfdetr_masks_from_detections(
                                dets,
                                eff_b,
                                det_hw,
                                always_ids,
                                glove_enabled=glove_enabled,
                                threshold=threshold,
                                glove_min_consec_frames=glove_min_consec_frames,
                                target_frames=b,
                                out_size=out_size,
                                device=comfy.model_management.intermediate_device(),
                            )
                            return io.NodeOutput(
                                masks,
                                ui=make_cache_ui("hit", (time.perf_counter() - t0) * 1000.0, file_size_safe(cpath)),
                            )

        if use_stream and src_info is None:
            src_info = probe_video(raw_path)
            h, w = int(src_info["height"]), int(src_info["width"])
            native_hw = (min(h, 384), min(w, 384))
            if disk_cache and vid_id is not None and native_hw != (384, 384):
                key = build_cache_key(
                    "RFDetrAccessoryFast",
                    {
                        "vid": vid_id,
                        "model": model,
                        "active_frames": int(active_frames),
                        "run_dtype": str(run_dtype),
                        "native_hw": list(native_hw),
                        "fmt": "rfdetr_dets_v1",
                    },
                )
                cpath = cache_path("RFDetrAccessoryFast", key)
                loaded = load_packed_masks(cpath, target_frames=b)
                if loaded is not None:
                    got, meta = loaded
                    min_thresh_raw = meta.get("min_thresh")
                    saved_n = meta.get("saved_n")
                    dets_blob = got.get("dets")
                    if (
                        isinstance(dets_blob, bytes)
                        and isinstance(min_thresh_raw, (int, float))
                        and not isinstance(min_thresh_raw, bool)
                        and isinstance(saved_n, int)
                        and not isinstance(saved_n, bool)
                        and saved_n == eff_b
                        and meta.get("h") == native_hw[0]
                        and meta.get("w") == native_hw[1]
                        and float(threshold) >= float(min_thresh_raw) - 1e-6
                    ):
                        parsed = deserialize_rfdetr_detections(dets_blob, expected_hw=native_hw, max_frames=eff_b)
                        if parsed is not None:
                            dets, det_hw = parsed
                            masks = build_rfdetr_masks_from_detections(
                                dets,
                                eff_b,
                                det_hw,
                                always_ids,
                                glove_enabled=glove_enabled,
                                threshold=threshold,
                                glove_min_consec_frames=glove_min_consec_frames,
                                target_frames=b,
                                out_size=out_size,
                                device=comfy.model_management.intermediate_device(),
                            )
                            return io.NodeOutput(
                                masks,
                                ui=make_cache_ui("hit", (time.perf_counter() - t0) * 1000.0, file_size_safe(cpath)),
                            )

        global _PREDICTOR_CACHE
        predictor = _load_rfdetr_predictor(model, batch_size=batch_size, run_dtype=run_dtype, run_device=run_device)
        infer_native = True if cpath is not None else output_native_res
        cache_floor = min(float(threshold), RFDETR_CACHE_FLOOR) if cpath is not None else None
        dets_blob_out: bytes | None = None
        try:
            res = run_rfdetr_accessory_masks(
                predictor,
                None if use_stream else image,
                always_ids,
                glove_enabled=glove_enabled,
                threshold=threshold,
                batch_size=batch_size,
                glove_min_consec_frames=glove_min_consec_frames,
                active_frames=eff_b if use_stream else active_frames,
                device=run_device,
                output_native_res=infer_native,
                offload_to_cpu=keep_model_cached,
                collect_dets=(cpath is not None),
                cache_floor=cache_floor,
                source_video_path=raw_path if use_stream else None,
                target_fps=target_fps,
                skip_first_frames=skip_first_frames,
                target_frames=b if use_stream else 0,
                src_hw=(h, w) if use_stream else None,
            )
            if cpath is not None:
                masks, dets_blob_out = res
            else:
                masks = res
        finally:
            if not keep_model_cached:
                _PREDICTOR_CACHE = None
                del predictor
                import gc
                gc.collect()
                trim_malloc()
                comfy.model_management.soft_empty_cache()

        if cpath is not None and dets_blob_out is not None and cache_floor is not None:
            save_packed_masks(
                cpath,
                {"dets": dets_blob_out},
                meta={"saved_n": eff_b, "min_thresh": cache_floor, "h": native_hw[0], "w": native_hw[1]},
                prune_base_dir=get_cache_root(),
            )
            if not output_native_res and native_hw != (h, w):
                masks = resize_mask_chunked(masks, (h, w))
        status = "miss" if cpath is not None else "off"
        return io.NodeOutput(
            masks,
            ui=make_cache_ui(status, (time.perf_counter() - t0) * 1000.0, file_size_safe(cpath) if cpath else 0),
        )
