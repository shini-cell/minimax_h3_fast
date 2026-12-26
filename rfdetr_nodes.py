"""Fast batched GPU RF-DETR-Seg-Small accessory protection mask node."""

from __future__ import annotations

import os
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
    from ._ffmpeg import trim_malloc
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
    from _ffmpeg import trim_malloc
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
_PREDICTOR_CACHE: tuple[tuple[str, torch.dtype, str], Any] | None = None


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


def _get_predictor_model(predictor: Any) -> Any:
    native = getattr(predictor, "_native_model", None)
    wrapper = getattr(native, "model", None) if native is not None else None
    return getattr(wrapper, "inference_model", None)


def _set_predictor_device(predictor: Any, device: torch.device | str) -> None:
    dev = torch.device(device)
    inf_model = _get_predictor_model(predictor)
    if inf_model is not None:
        inf_model.to(device=dev)
    native = getattr(predictor, "_native_model", None)
    wrapper = getattr(native, "model", None) if native is not None else None
    if wrapper is not None and hasattr(wrapper, "device"):
        wrapper.device = dev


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

    model = RFDETR.from_checkpoint(path, device="cpu")
    predictor = model.inference(compile=False, batch_size=int(batch_size), dtype=run_dtype)
    _PREDICTOR_CACHE = (key, predictor)
    return predictor


def run_rfdetr_accessory_masks(
    predictor: Any,
    image: torch.Tensor,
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
) -> torch.Tensor:
    """Run batched RF-DETR-Seg inference and return [B, out_h, out_w] float32 accessory protection mask."""
    b, h, w = int(image.shape[0]), int(image.shape[1]), int(image.shape[2])
    out_h, out_w = (min(h, 384), min(w, 384)) if output_native_res else (h, w)
    idev = comfy.model_management.intermediate_device()
    eff_b = b if not active_frames or active_frames <= 0 else min(active_frames, b)
    out = torch.zeros((b, out_h, out_w), dtype=torch.float32, device=idev)
    if eff_b == 0 or (not always_ids and not glove_enabled):
        return out

    run_device = device if device is not None else comfy.model_management.get_torch_device()
    bs = max(1, int(batch_size))
    glove_raw: list[np.ndarray | None] = [None] * eff_b
    glove_flags = [False] * eff_b
    always_np = np.zeros((eff_b, out_h, out_w), dtype=bool)
    pre_resize = output_native_res and (h, w) != (out_h, out_w)

    pbar = comfy.utils.ProgressBar(eff_b)
    comfy.model_management.free_memory(int(1.5 * 1024**3), run_device)
    _set_predictor_device(predictor, run_device)
    try:
        with torch.inference_mode():
            for start in range(0, eff_b, bs):
                comfy.model_management.throw_exception_if_processing_interrupted()
                end = min(start + bs, eff_b)
                if pre_resize:
                    chunk = image[start:end, :, :, :3].to(device=run_device, dtype=torch.float32).movedim(-1, 1)
                    chunk = F.interpolate(chunk, size=(out_h, out_w), mode="bilinear", align_corners=False)
                    chunk_u8 = (
                        chunk.clamp_(0.0, 1.0).mul_(255.0).round_().to(torch.uint8).movedim(1, -1).cpu().contiguous().numpy()
                    )
                else:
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
                batch_out = predictor.predict(frames, threshold=float(threshold), include_source_image=False, batch=bs)
                if not isinstance(batch_out, list):
                    batch_out = [batch_out]

                for bi, pred in enumerate(batch_out):
                    fidx = start + bi
                    det = getattr(pred, "detections", pred)
                    if det is None or len(det) == 0 or getattr(det, "mask", None) is None:
                        continue
                    gm: np.ndarray | None = None
                    for j in range(len(det)):
                        cid = int(det.class_id[j])
                        want_always = cid in always_ids
                        want_glove = glove_enabled and cid == _GLOVE_CLASS_ID
                        if not want_always and not want_glove:
                            continue
                        m = np.asarray(det.mask[j], dtype=bool)
                        if m.shape != (out_h, out_w):
                            m = cv2.resize(m.astype(np.uint8), (out_w, out_h), interpolation=cv2.INTER_NEAREST) > 0
                        if want_always:
                            always_np[fidx] |= m
                        if want_glove:
                            gm = m if gm is None else (gm | m)
                    if gm is not None:
                        glove_raw[fidx] = gm
                        glove_flags[fidx] = True
                pbar.update(end - start)
    finally:
        if offload_to_cpu:
            _set_predictor_device(predictor, "cpu")
        if run_device.type == "cuda":
            comfy.model_management.soft_empty_cache()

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
                io.Image.Input("image", tooltip="Video frames to scan for accessories."),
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
        image: torch.Tensor,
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
    ) -> io.NodeOutput:
        t0 = time.perf_counter()
        always_ids, glove_enabled = resolve_rfdetr_selection(protect_classes)
        b, h, w = int(image.shape[0]), int(image.shape[1]), int(image.shape[2])
        native_hw = (min(h, 384), min(w, 384))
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

        eff_b = b if not active_frames or active_frames <= 0 else min(int(active_frames), b)
        cpath: str | None = None
        if disk_cache:
            vid_id = video_identity(
                source_video_path,
                image,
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
                        "threshold": round(float(threshold), 6),
                        "glove_min_consec_frames": int(glove_min_consec_frames),
                        "always_ids": sorted(always_ids),
                        "glove_enabled": bool(glove_enabled),
                        "active_frames": int(active_frames),
                        "run_dtype": str(run_dtype),
                        "native_hw": list(native_hw),
                    },
                )
                cpath = cache_path("RFDetrAccessoryFast", key)
                loaded = load_packed_masks(cpath, out_size=None if output_native_res else (h, w), target_frames=b)
                if loaded is not None:
                    got, _ = loaded
                    if "mask" in got:
                        return io.NodeOutput(
                            got["mask"].to(device=comfy.model_management.intermediate_device()),
                            ui=make_cache_ui("hit", (time.perf_counter() - t0) * 1000.0, file_size_safe(cpath)),
                        )

        global _PREDICTOR_CACHE
        predictor = _load_rfdetr_predictor(model, batch_size=batch_size, run_dtype=run_dtype, run_device=run_device)
        infer_native = True if cpath is not None else output_native_res
        try:
            masks = run_rfdetr_accessory_masks(
                predictor,
                image,
                always_ids,
                glove_enabled=glove_enabled,
                threshold=threshold,
                batch_size=batch_size,
                glove_min_consec_frames=glove_min_consec_frames,
                active_frames=active_frames,
                device=run_device,
                output_native_res=infer_native,
                offload_to_cpu=keep_model_cached,
            )
        finally:
            if not keep_model_cached:
                _PREDICTOR_CACHE = None
                del predictor
                import gc
                gc.collect()
                trim_malloc()
                comfy.model_management.soft_empty_cache()

        if cpath is not None:
            save_packed_masks(cpath, {"mask": masks[:eff_b]}, meta={"saved_n": eff_b}, prune_base_dir=get_cache_root())
            if not output_native_res and native_hw != (h, w):
                masks = resize_mask_chunked(masks, (h, w))
        status = "miss" if cpath is not None else "off"
        return io.NodeOutput(
            masks,
            ui=make_cache_ui(status, (time.perf_counter() - t0) * 1000.0, file_size_safe(cpath) if cpath else 0),
        )
