"""Fast batched GPU SegFormer garment/fashion segmentation node."""

from __future__ import annotations

import gc
import os
import threading
import time
import numpy as np
import torch
import torch.nn.functional as F
import comfy.model_management
import comfy.utils
import folder_paths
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
        register_global_clear_hook,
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
        register_global_clear_hook,
        save_packed_masks,
        unwrap_multicombo,
        video_identity,
    )

SEGFORMER_MODELS = [
    "fashn-ai/fashn-human-parser",
    "sayeed99/segformer-b3-fashion",
    "sayeed99/segformer_b3_clothes",
    "mattmdjaga/segformer_b2_clothes",
]

DEFAULT_SEGFORMER_MODEL = "fashn-ai/fashn-human-parser"
DEFAULT_SEGFORMER_INFER_SIZE = "640"

SEGFORMER_INCLUDE_OPTIONS: list[str] = [
    "upper_clothes",
    "dress",
    "skirt",
    "pants",
    "belt",
    "scarf",
    "trim_details",
    "arms",
    "legs",
]
DEFAULT_SEGFORMER_INCLUDE: list[str] = [
    "upper_clothes",
    "dress",
    "skirt",
    "pants",
    "belt",
    "scarf",
]

SEGFORMER_PROTECT_OPTIONS: list[str] = [
    "protect_arms",
    "protect_hands",
    "protect_legs",
    "protect_feet",
]
DEFAULT_SEGFORMER_PROTECT: list[str] = list(SEGFORMER_PROTECT_OPTIONS)

_CLOTHES_MAP: dict[str, tuple[int, ...]] = {
    "upper_clothes": (4,),
    "skirt": (5,),
    "pants": (6,),
    "dress": (7,),
    "belt": (8,),
    "scarf": (17,),
    "trim_details": (),
    "arms": (14, 15),
    "legs": (12, 13),
}

_FASHION_MAP: dict[str, tuple[int, ...]] = {
    "upper_clothes": (1, 2, 3, 4, 5, 6, 10, 13, 28, 29, 30, 31, 32, 33, 34),
    "skirt": (9,),
    "pants": (7, 8),
    "dress": (11, 12),
    "belt": (20,),
    "scarf": (26, 17),
    "trim_details": (35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46),
    "arms": (),
    "legs": (),
}

# fashn-ai/fashn-human-parser: 0=bg, 1=face, 2=hair, 3=top, 4=dress, 5=skirt,
# 6=pants, 7=belt, 8=bag, 9=hat, 10=scarf, 11=glasses, 12=arms, 13=hands,
# 14=legs, 15=feet, 16=torso, 17=jewelry
_FASHN_MAP: dict[str, tuple[int, ...]] = {
    "upper_clothes": (3,),
    "skirt": (5,),
    "pants": (6,),
    "dress": (4,),
    "belt": (7,),
    "scarf": (10,),
    "trim_details": (),
    "arms": (12,),
    "legs": (14,),
}

_CLOTHES_PROTECT_MAP: dict[str, tuple[int, ...]] = {
    "protect_arms": (14, 15),
    "protect_hands": (),
    "protect_legs": (12, 13),
    "protect_feet": (),
}

_FASHION_PROTECT_MAP: dict[str, tuple[int, ...]] = {
    "protect_arms": (),
    "protect_hands": (),
    "protect_legs": (),
    "protect_feet": (),
}

_FASHN_PROTECT_MAP: dict[str, tuple[int, ...]] = {
    "protect_arms": (12,),
    "protect_hands": (13,),
    "protect_legs": (14,),
    "protect_feet": (15,),
}

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)

_MODEL_CACHE_LOCK = threading.Lock()
_MODEL_CACHE: tuple[str, object] | None = None


def _clear_segformer_model_cache() -> None:
    global _MODEL_CACHE
    with _MODEL_CACHE_LOCK:
        old = _MODEL_CACHE
        _MODEL_CACHE = None
    if old is not None:
        del old
        gc.collect()
        trim_malloc()
        comfy.model_management.soft_empty_cache()


register_global_clear_hook(_clear_segformer_model_cache)


def resolve_selected_class_ids(
    model_name: str,
    *,
    upper_clothes: bool = True,
    dress: bool = True,
    skirt: bool = False,
    pants: bool = False,
    belt: bool = False,
    scarf: bool = False,
    trim_details: bool = True,
    arms: bool = False,
    legs: bool = False,
) -> list[int]:
    """Return sorted semantic class IDs for the chosen SegFormer checkpoint."""
    low = model_name.lower()
    if "fashn" in low:
        cmap = _FASHN_MAP
    elif "fashion" in low:
        cmap = _FASHION_MAP
    else:
        cmap = _CLOTHES_MAP
    flags = {
        "upper_clothes": upper_clothes,
        "dress": dress,
        "skirt": skirt,
        "pants": pants,
        "belt": belt,
        "scarf": scarf,
        "trim_details": trim_details,
        "arms": arms,
        "legs": legs,
    }
    ids: set[int] = set()
    for key, enabled in flags.items():
        if enabled:
            ids.update(cmap[key])
    return sorted(ids)


def resolve_protect_class_ids(
    model_name: str,
    *,
    protect_arms: bool = False,
    protect_hands: bool = False,
    protect_legs: bool = False,
    protect_feet: bool = False,
) -> list[int]:
    """Return sorted limb/skin protection class IDs for the chosen SegFormer checkpoint."""
    low = model_name.lower()
    if "fashn" in low:
        cmap = _FASHN_PROTECT_MAP
    elif "fashion" in low:
        cmap = _FASHION_PROTECT_MAP
    else:
        cmap = _CLOTHES_PROTECT_MAP
    flags = {
        "protect_arms": protect_arms,
        "protect_hands": protect_hands,
        "protect_legs": protect_legs,
        "protect_feet": protect_feet,
    }
    ids: set[int] = set()
    for key, enabled in flags.items():
        if enabled:
            ids.update(cmap[key])
    return sorted(ids)


def _model_local_dir(model_name: str) -> str:
    safe_name = model_name.replace("/", "__")
    return os.path.join(folder_paths.models_dir, "segformer", safe_name)


def _load_segformer_model(model_name: str):
    """Load and cache SegformerForSemanticSegmentation on CPU."""
    global _MODEL_CACHE
    with _MODEL_CACHE_LOCK:
        if _MODEL_CACHE is not None and _MODEL_CACHE[0] == model_name:
            return _MODEL_CACHE[1]

    from transformers import SegformerForSemanticSegmentation

    load_dtype = torch.float16 if comfy.model_management.get_torch_device().type == "cuda" else torch.float32
    local_dir = _model_local_dir(model_name)
    if os.path.isdir(local_dir) and os.path.isfile(os.path.join(local_dir, "config.json")):
        model = SegformerForSemanticSegmentation.from_pretrained(
            local_dir, torch_dtype=load_dtype, low_cpu_mem_usage=True
        )
    else:
        os.makedirs(local_dir, exist_ok=True)
        model = SegformerForSemanticSegmentation.from_pretrained(
            model_name, torch_dtype=load_dtype, low_cpu_mem_usage=True
        )
        model.save_pretrained(local_dir)

    model.eval()
    with _MODEL_CACHE_LOCK:
        _MODEL_CACHE = (model_name, model)
    return model


def build_segformer_masks_from_preds(
    preds_u8: torch.Tensor,
    class_ids: list[int],
    *,
    protect_class_ids: list[int] | None = None,
    target_frames: int = 0,
    out_size: tuple[int, int] | None = None,
    device: torch.device | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Reconstruct mask (and optional protect_mask) from [N, ih, iw] uint8 argmax class IDs; include wins."""
    n, ih, iw = int(preds_u8.shape[0]), int(preds_u8.shape[1]), int(preds_u8.shape[2])
    oh, ow = (int(out_size[0]), int(out_size[1])) if out_size is not None else (ih, iw)
    need_resize = (ih, iw) != (oh, ow)
    final_n = int(target_frames) if target_frames > n else n
    idev = device if device is not None else comfy.model_management.intermediate_device()
    want_protect = bool(protect_class_ids)
    if n == 0 or (not class_ids and not want_protect):
        out = torch.zeros((final_n, oh, ow), dtype=torch.float32, device=idev)
        prot = torch.zeros((final_n, oh, ow), dtype=torch.float32, device=idev) if want_protect else None
        return (out, prot) if want_protect else out

    out = torch.empty((final_n, oh, ow), dtype=torch.float32, device=idev) if class_ids else torch.zeros((final_n, oh, ow), dtype=torch.float32, device=idev)
    prot = torch.empty((final_n, oh, ow), dtype=torch.float32, device=idev) if want_protect else None

    lut_f32 = np.zeros(256, dtype=np.float32)
    for cid in class_ids:
        if 0 <= cid < 256:
            lut_f32[cid] = 1.0
    prot_lut_f32: np.ndarray | None = None
    if want_protect:
        prot_lut_f32 = np.zeros(256, dtype=np.float32)
        for cid in protect_class_ids or ():
            if cid not in class_ids and 0 <= cid < 256:
                prot_lut_f32[cid] = 1.0

    preds_np = np.ascontiguousarray(preds_u8.detach().cpu().numpy())

    if (not need_resize) and (idev.type == "cpu"):
        import cv2
        from concurrent.futures import ThreadPoolExecutor

        out_np = out.numpy() if class_ids else None
        prot_np = prot.numpy() if (want_protect and prot_lut_f32 is not None and prot is not None) else None

        def _proc_one(i: int) -> None:
            p = preds_np[i]
            if out_np is not None:
                cv2.LUT(p, lut_f32, dst=out_np[i])
            if prot_np is not None and prot_lut_f32 is not None:
                cv2.LUT(p, prot_lut_f32, dst=prot_np[i])

        max_workers = min(8, os.cpu_count() or 1) if n > 1 else 1
        if max_workers > 1:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                list(pool.map(_proc_one, range(n)))
        else:
            for i in range(n):
                _proc_one(i)
    else:
        import cv2

        def _write_resized(dst: torch.Tensor, s: int, e: int, arr_f: np.ndarray) -> None:
            t = torch.from_numpy(arr_f)
            if need_resize:
                t = F.interpolate(t.unsqueeze(1), size=(oh, ow), mode="bilinear", align_corners=False)[:, 0]
            dst[s:e] = t.to(device=idev)

        for s in range(0, n, 16):
            e = min(s + 16, n)
            p_c = preds_np[s:e]
            if class_ids:
                m_c = np.empty((e - s, ih, iw), dtype=np.float32)
                for bi in range(e - s):
                    cv2.LUT(p_c[bi], lut_f32, dst=m_c[bi])
                _write_resized(out, s, e, m_c)
            if want_protect and prot_lut_f32 is not None and prot is not None:
                p_out = np.empty((e - s, ih, iw), dtype=np.float32)
                for bi in range(e - s):
                    cv2.LUT(p_c[bi], prot_lut_f32, dst=p_out[bi])
                _write_resized(prot, s, e, p_out)

    if 0 < n < final_n:
        out[n:] = out[n - 1]
        if want_protect and prot is not None:
            prot[n:] = prot[n - 1]
    return (out, prot) if want_protect else out


def run_segformer_preds(
    model,
    image: torch.Tensor | None,
    *,
    infer_size: int = 512,
    batch_size: int = 8,
    active_frames: int = 0,
    device: torch.device | None = None,
    offload_to_cpu: bool = True,
    source_video_path: str | None = None,
    target_fps: float = 0.0,
    skip_first_frames: int = 0,
) -> torch.Tensor:
    """Run batched SegFormer inference and return [eff_b, infer_size, infer_size] uint8 argmax class IDs on CPU."""
    use_stream = is_probe_image(image)
    if use_stream:
        raw_path = str(source_video_path).strip() if source_video_path else ""
        if not raw_path:
            raise ValueError("SegFormerClothesFast requires source_video_path when image is unwired or probe-only")
        if active_frames and active_frames > 0:
            eff_b = int(active_frames)
        else:
            info = probe_video(raw_path)
            eff_fps = float(target_fps) if target_fps and target_fps > 0 else float(info["fps"] or 24.0)
            eff_b = probe_exact_frame_count(raw_path, info, eff_fps, skip_first_frames, 0)
    else:
        assert image is not None
        b = int(image.shape[0])
        eff_b = b if not active_frames or active_frames <= 0 else min(int(active_frames), b)
    if eff_b == 0:
        return torch.empty((0, infer_size, infer_size), dtype=torch.uint8)

    run_device = device if device is not None else comfy.model_management.get_torch_device()
    run_dtype = torch.float16 if run_device.type == "cuda" else torch.float32
    mean = torch.tensor(_IMAGENET_MEAN, device=run_device, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(_IMAGENET_STD, device=run_device, dtype=torch.float32).view(1, 3, 1, 1)
    preds_u8 = torch.empty((eff_b, infer_size, infer_size), dtype=torch.uint8)

    pbar = comfy.utils.ProgressBar(eff_b)
    comfy.model_management.free_memory(int(1.5 * 1024**3), run_device)
    model.to(device=run_device, dtype=run_dtype)
    reader: FfmpegFrameReader | None = (
        FfmpegFrameReader(
            raw_path,
            infer_size,
            infer_size,
            fps=target_fps,
            skip_first_frames=skip_first_frames,
            frame_load_cap=eff_b,
            scale_flags="bilinear",
        )
        if use_stream
        else None
    )
    try:
        with torch.inference_mode():
            bs = max(1, int(batch_size))
            for start in range(0, eff_b, bs):
                comfy.model_management.throw_exception_if_processing_interrupted()
                end = min(start + bs, eff_b)

                if reader is not None:
                    chunk = reader.read_chunk_u8(end - start).to(device=run_device, dtype=torch.float32).div_(255.0).movedim(-1, 1)
                else:
                    assert image is not None
                    chunk = image[start:end, :, :, :3].to(device=run_device, dtype=torch.float32).movedim(-1, 1)
                if (int(chunk.shape[2]), int(chunk.shape[3])) != (infer_size, infer_size):
                    chunk = F.interpolate(
                        chunk, size=(infer_size, infer_size), mode="bilinear", align_corners=False
                    )
                chunk = ((chunk - mean) / std).to(dtype=run_dtype)

                logits = model(pixel_values=chunk).logits
                del chunk
                if (int(logits.shape[2]), int(logits.shape[3])) != (infer_size, infer_size):
                    logits = F.interpolate(logits, size=(infer_size, infer_size), mode="bilinear", align_corners=False)
                preds_u8[start:end].copy_(logits.argmax(dim=1).to(torch.uint8), non_blocking=False)
                del logits
                pbar.update(end - start)
    finally:
        if reader is not None:
            reader.close()
        if offload_to_cpu:
            # Keep cached weights in run_dtype on CPU (~2x less RAM vs fp32).
            model.to(device="cpu")
        if run_device.type == "cuda":
            comfy.model_management.soft_empty_cache()
    return preds_u8


def run_segformer_masks(
    model,
    image: torch.Tensor,
    class_ids: list[int],
    *,
    protect_class_ids: list[int] | None = None,
    infer_size: int = 512,
    batch_size: int = 8,
    active_frames: int = 0,
    device: torch.device | None = None,
    output_native_res: bool = False,
    offload_to_cpu: bool = True,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Run batched SegFormer inference and return [B, H, W] float32 mask (or (mask, protect_mask))."""
    b, h, w = int(image.shape[0]), int(image.shape[1]), int(image.shape[2])
    out_size = None if output_native_res else (h, w)
    eff_b = b if not active_frames or active_frames <= 0 else min(int(active_frames), b)
    want_protect = bool(protect_class_ids)
    if eff_b == 0 or (not class_ids and not want_protect):
        return build_segformer_masks_from_preds(
            torch.empty((0, infer_size, infer_size), dtype=torch.uint8),
            class_ids,
            protect_class_ids=protect_class_ids,
            target_frames=b,
            out_size=out_size,
        )
    preds_u8 = run_segformer_preds(
        model,
        image,
        infer_size=infer_size,
        batch_size=batch_size,
        active_frames=active_frames,
        device=device,
        offload_to_cpu=offload_to_cpu,
    )
    return build_segformer_masks_from_preds(
        preds_u8,
        class_ids,
        protect_class_ids=protect_class_ids,
        target_frames=b,
        out_size=out_size,
    )


class SegFormerClothesFast(io.ComfyNode):
    """Fast batched GPU SegFormer garment parser for hair/collar-clean clothing masks."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="SegFormerClothesFast",
            display_name="SegFormer Clothes (Fast)",
            category="mask/minimax",
            has_intermediate_output=True,
            search_aliases=["segformer", "clothes", "garment", "fashion", "segment"],
            inputs=[
                io.Image.Input("image", optional=True, tooltip="Video frames to parse into clothing and body parts (optional when disk-streaming via source_video_path)."),
                io.Combo.Input(
                    "model",
                    options=SEGFORMER_MODELS,
                    default=DEFAULT_SEGFORMER_MODEL,
                    tooltip="Clothing parser checkpoint. 'fashn-ai/fashn-human-parser' is the recommended default.",
                ),
                io.Combo.Input(
                    "infer_size",
                    options=["512", "640", "768", "1024"],
                    default=DEFAULT_SEGFORMER_INFER_SIZE,
                    tooltip="Working square size in pixels. 640 is fast and balanced for FASHN; higher is sharper on fine details.",
                ),
                io.MultiCombo.Input(
                    "include_classes",
                    options=SEGFORMER_INCLUDE_OPTIONS,
                    default=list(DEFAULT_SEGFORMER_INCLUDE),
                    chip=True,
                    placeholder="None (empty mask)",
                    tooltip=(
                        "Clothing items to include in mask. 'trim_details' only works with segformer-b3-fashion. "
                        "'arms' and 'legs' work with FASHN and b2/b3 clothes models. If selected here and in "
                        "protect_regions, include_classes wins inside this node."
                    ),
                ),
                io.MultiCombo.Input(
                    "protect_regions",
                    options=SEGFORMER_PROTECT_OPTIONS,
                    default=list(DEFAULT_SEGFORMER_PROTECT),
                    chip=True,
                    placeholder="None (nothing protected)",
                    tooltip=(
                        "Limbs to keep unchanged in protect_mask (computed in the same pass). "
                        "'protect_hands' and 'protect_feet' are FASHN only. Tip: if this output is wired to "
                        "Prep Mask protect_mask_2, it can still lock arms even if Sapiens2 tries to edit them."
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
                    tooltip="How many frames to process at once. Higher is faster but uses more GPU memory.",
                ),
                io.Int.Input(
                    "active_frames",
                    default=0,
                    min=0,
                    max=100000,
                    optional=True,
                    advanced=True,
                    tooltip="Only process the first N frames; later padded frames copy the last mask (0 = all frames).",
                ),
                io.Boolean.Input(
                    "output_native_res",
                    default=True,
                    optional=True,
                    advanced=True,
                    tooltip="Return masks at infer_size x infer_size to save RAM. Prep Mask (Fast) scales them back up automatically.",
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
                io.Mask.Output(display_name="mask", tooltip="Edit mask for selected clothing items."),
                io.Mask.Output(display_name="protect_mask", tooltip="Protected limb mask from the same pass (wire to Prep Mask protect_mask_2)."),
            ],
        )

    @classmethod
    def fingerprint_inputs(cls, **kwargs):
        return get_cache_epoch("SegFormerClothesFast")

    @classmethod
    def execute(
        cls,
        image: torch.Tensor | None = None,
        model: str = DEFAULT_SEGFORMER_MODEL,
        infer_size: str = DEFAULT_SEGFORMER_INFER_SIZE,
        include_classes: list[str] | None = None,
        protect_regions: list[str] | None = None,
        batch_size: int = 8,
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
        inc_set = set(unwrap_multicombo(include_classes, DEFAULT_SEGFORMER_INCLUDE))
        prot_set = set(unwrap_multicombo(protect_regions, DEFAULT_SEGFORMER_PROTECT))
        class_ids = resolve_selected_class_ids(model, **{k: (k in inc_set) for k in SEGFORMER_INCLUDE_OPTIONS})
        protect_class_ids = resolve_protect_class_ids(model, **{k: (k in prot_set) for k in SEGFORMER_PROTECT_OPTIONS})
        if class_ids and protect_class_ids:
            protect_class_ids = [i for i in protect_class_ids if i not in class_ids]
        sz = int(infer_size)
        use_stream = is_probe_image(image)
        raw_path = str(source_video_path).strip() if source_video_path else ""
        if use_stream:
            if not raw_path:
                raise ValueError("SegFormerClothesFast requires source_video_path when image is unwired or probe-only")
            info = probe_video(raw_path) if (not output_native_res or not active_frames or active_frames <= 0) else None
            if active_frames and active_frames > 0:
                eff_b = int(active_frames)
            else:
                assert info is not None
                eff_fps = float(target_fps) if target_fps and target_fps > 0 else float(info["fps"] or 24.0)
                eff_b = probe_exact_frame_count(raw_path, info, eff_fps, skip_first_frames, 0)
            b = max(int(target_frames), eff_b) if target_frames and target_frames > 0 else eff_b
            h, w = (int(info["height"]), int(info["width"])) if info is not None else (sz, sz)
            out_size = None if output_native_res else (h, w)
        else:
            assert image is not None
            b, h, w = int(image.shape[0]), int(image.shape[1]), int(image.shape[2])
            eff_b = b if not active_frames or active_frames <= 0 else min(int(active_frames), b)
            out_size = None if output_native_res else (h, w)
        oh, ow = (sz, sz) if output_native_res else (h, w)
        idev = comfy.model_management.intermediate_device()
        if not class_ids and not protect_class_ids:
            zeros = torch.zeros((b, oh, ow), dtype=torch.float32, device=idev)
            return io.NodeOutput(zeros, zeros.clone(), ui=make_cache_ui("off", (time.perf_counter() - t0) * 1000.0))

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
                run_device = comfy.model_management.get_torch_device()
                run_dtype = "float16" if run_device.type == "cuda" else "float32"
                key = build_cache_key(
                    "SegFormerClothesFast",
                    {
                        "vid": vid_id,
                        "model": model,
                        "infer_size": sz,
                        "run_dtype": run_dtype,
                        "active_frames": int(active_frames),
                        "fmt": "class_map_v1",
                    },
                )
                cpath = cache_path("SegFormerClothesFast", key)
                loaded = load_packed_masks(cpath, target_frames=b)
                if loaded is not None:
                    got, _ = loaded
                    preds_cached = got.get("preds")
                    if (
                        isinstance(preds_cached, torch.Tensor)
                        and preds_cached.dtype == torch.uint8
                        and preds_cached.ndim == 3
                        and tuple(preds_cached.shape) == (eff_b, sz, sz)
                    ):
                        res = build_segformer_masks_from_preds(
                            preds_cached,
                            class_ids,
                            protect_class_ids=protect_class_ids,
                            target_frames=b,
                            out_size=out_size,
                            device=idev,
                        )
                        if protect_class_ids:
                            m, pm = res
                        else:
                            m = res
                            pm = torch.zeros((b, oh, ow), dtype=torch.float32, device=idev)
                        return io.NodeOutput(
                            m,
                            pm,
                            ui=make_cache_ui("hit", (time.perf_counter() - t0) * 1000.0, file_size_safe(cpath)),
                        )

        if not keep_model_cached:
            _clear_segformer_model_cache()
        seg_model = _load_segformer_model(model)
        try:
            preds_u8 = run_segformer_preds(
                seg_model,
                None if use_stream else image,
                infer_size=sz,
                batch_size=batch_size,
                active_frames=eff_b if use_stream else active_frames,
                offload_to_cpu=keep_model_cached,
                source_video_path=raw_path if use_stream else None,
                target_fps=target_fps,
                skip_first_frames=skip_first_frames,
            )
        finally:
            if not keep_model_cached:
                with _MODEL_CACHE_LOCK:
                    _MODEL_CACHE = None
                del seg_model
                gc.collect()
                trim_malloc()
                comfy.model_management.soft_empty_cache()

        if cpath is not None:
            save_packed_masks(
                cpath,
                {"preds": preds_u8},
                meta={"saved_n": eff_b, "fmt": "class_map_v1"},
                compress_u8=True,
                prune_base_dir=get_cache_root(),
            )
        res = build_segformer_masks_from_preds(
            preds_u8,
            class_ids,
            protect_class_ids=protect_class_ids,
            target_frames=b,
            out_size=out_size,
            device=idev,
        )
        if protect_class_ids:
            masks, protect_mask = res
        else:
            masks = res
            protect_mask = torch.zeros((b, oh, ow), dtype=torch.float32, device=idev)
        status = "miss" if cpath is not None else "off"
        return io.NodeOutput(
            masks,
            protect_mask,
            ui=make_cache_ui(status, (time.perf_counter() - t0) * 1000.0, file_size_safe(cpath) if cpath else 0),
        )
