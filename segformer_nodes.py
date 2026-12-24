"""Fast batched GPU SegFormer garment/fashion segmentation node."""

from __future__ import annotations

import os
import torch
import torch.nn.functional as F
import comfy.model_management
import comfy.utils
import folder_paths
from comfy_api.latest import io

try:
    from ._mask_cache import (
        build_cache_key,
        cache_path,
        get_cache_root,
        load_packed_masks,
        resize_mask_chunked,
        save_packed_masks,
        video_identity,
    )
except ImportError:
    from _mask_cache import (
        build_cache_key,
        cache_path,
        get_cache_root,
        load_packed_masks,
        resize_mask_chunked,
        save_packed_masks,
        video_identity,
    )

SEGFORMER_MODELS = [
    "sayeed99/segformer-b3-fashion",
    "sayeed99/segformer_b3_clothes",
    "mattmdjaga/segformer_b2_clothes",
    "fashn-ai/fashn-human-parser",
]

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

_MODEL_CACHE: tuple[str, object] | None = None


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
    if _MODEL_CACHE is not None and _MODEL_CACHE[0] == model_name:
        return _MODEL_CACHE[1]

    from transformers import SegformerForSemanticSegmentation

    local_dir = _model_local_dir(model_name)
    if os.path.isdir(local_dir) and os.path.isfile(os.path.join(local_dir, "config.json")):
        model = SegformerForSemanticSegmentation.from_pretrained(local_dir)
    else:
        os.makedirs(local_dir, exist_ok=True)
        model = SegformerForSemanticSegmentation.from_pretrained(model_name)
        model.save_pretrained(local_dir)

    model.eval()
    _MODEL_CACHE = (model_name, model)
    return model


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
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Run batched SegFormer inference and return [B, H, W] float32 mask (or (mask, protect_mask))."""
    b, h, w = int(image.shape[0]), int(image.shape[1]), int(image.shape[2])
    out_h, out_w = (infer_size, infer_size) if output_native_res else (h, w)
    idev = comfy.model_management.intermediate_device()
    eff_b = b if not active_frames or active_frames <= 0 else min(active_frames, b)
    want_protect = bool(protect_class_ids)
    out = torch.zeros((b, out_h, out_w), dtype=torch.float32, device=idev)
    prot = torch.zeros((b, out_h, out_w), dtype=torch.float32, device=idev) if want_protect else None
    if eff_b == 0 or (not class_ids and not want_protect):
        return (out, prot) if want_protect else out

    run_device = device if device is not None else comfy.model_management.get_torch_device()
    use_fp16 = run_device.type == "cuda"
    run_dtype = torch.float16 if use_fp16 else torch.float32

    all_ids = class_ids + (protect_class_ids or [])
    num_labels = max(int(getattr(getattr(model, "config", None), "num_labels", max(all_ids) + 1)), max(all_ids) + 1)
    lut = torch.zeros(num_labels, dtype=torch.bool, device=run_device)
    if class_ids:
        lut[torch.tensor(class_ids, dtype=torch.long, device=run_device)] = True
    prot_lut = None
    if want_protect:
        prot_lut = torch.zeros(num_labels, dtype=torch.bool, device=run_device)
        prot_lut[torch.tensor(protect_class_ids, dtype=torch.long, device=run_device)] = True

    mean = torch.tensor(_IMAGENET_MEAN, device=run_device, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(_IMAGENET_STD, device=run_device, dtype=torch.float32).view(1, 3, 1, 1)

    pbar = comfy.utils.ProgressBar(eff_b)
    model.to(device=run_device, dtype=run_dtype)
    try:
        with torch.inference_mode():
            for start in range(0, eff_b, max(1, int(batch_size))):
                comfy.model_management.throw_exception_if_processing_interrupted()
                end = min(start + max(1, int(batch_size)), eff_b)

                chunk = image[start:end, :, :, :3].to(device=run_device, dtype=torch.float32).movedim(-1, 1)
                if (int(chunk.shape[2]), int(chunk.shape[3])) != (infer_size, infer_size):
                    chunk = F.interpolate(
                        chunk, size=(infer_size, infer_size), mode="bilinear", align_corners=False
                    )
                chunk = ((chunk - mean) / std).to(dtype=run_dtype)

                logits = model(pixel_values=chunk).logits
                del chunk
                if (int(logits.shape[2]), int(logits.shape[3])) != (out_h, out_w):
                    logits = F.interpolate(logits.float(), size=(out_h, out_w), mode="bilinear", align_corners=False)
                preds = logits.argmax(dim=1)
                del logits
                if class_ids:
                    out[start:end] = lut[preds].float().to(idev)
                if want_protect:
                    prot[start:end] = prot_lut[preds].float().to(idev)
                pbar.update(end - start)
    finally:
        # Keep cached weights in run_dtype on CPU (~2x less RAM vs fp32).
        model.to(device="cpu")
        if run_device.type == "cuda":
            comfy.model_management.soft_empty_cache()

    if 0 < eff_b < b:
        out[eff_b:] = out[eff_b - 1]
        if want_protect:
            prot[eff_b:] = prot[eff_b - 1]
    return (out, prot) if want_protect else out


class SegFormerClothesFast(io.ComfyNode):
    """Fast batched GPU SegFormer garment parser for hair/collar-clean clothing masks."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="SegFormerClothesFast",
            display_name="SegFormer Clothes (Fast)",
            category="mask/minimax",
            search_aliases=["segformer", "clothes", "garment", "fashion", "segment"],
            inputs=[
                io.Image.Input("image"),
                io.Combo.Input("model", options=SEGFORMER_MODELS, default="sayeed99/segformer-b3-fashion"),
                io.Combo.Input(
                    "infer_size",
                    options=["512", "640", "768", "1024"],
                    default="512",
                    tooltip="Inference resolution (512 fastest, 768/1024 sharper on fine details)",
                ),
                io.Int.Input("batch_size", default=8, min=1, max=32),
                io.Boolean.Input("upper_clothes", default=True),
                io.Boolean.Input("dress", default=True),
                io.Boolean.Input("skirt", default=False),
                io.Boolean.Input("pants", default=False),
                io.Boolean.Input("belt", default=False),
                io.Boolean.Input("scarf", default=False),
                io.Boolean.Input(
                    "trim_details",
                    default=True,
                    tooltip="Fashion model only: ribbons, fringes, tassels, bows, ruffles, zippers, buckles",
                ),
                io.Boolean.Input(
                    "arms",
                    default=False,
                    tooltip="Clothes models only (b2/b3_clothes): include left/right arms",
                ),
                io.Boolean.Input(
                    "legs",
                    default=False,
                    tooltip="Clothes models only (b2/b3_clothes): include left/right legs",
                ),
                io.Int.Input(
                    "active_frames",
                    default=0,
                    min=0,
                    max=100000,
                    optional=True,
                    tooltip="Only segment first N frames; tail frames copy last active mask (0 = all frames)",
                ),
                io.Boolean.Input(
                    "output_native_res",
                    default=False,
                    optional=True,
                    tooltip="Emit masks at infer_size x infer_size instead of input HxW (~2.5x less RAM at 640; MaskPrepFast upsamples per chunk)",
                ),
                io.Boolean.Input(
                    "keep_model_cached",
                    default=False,
                    optional=True,
                    tooltip="Keep SegFormer weights cached in RAM across runs (False frees RAM before sampling)",
                ),
                io.Boolean.Input(
                    "protect_arms",
                    default=False,
                    optional=True,
                    tooltip="Emit arms in protect_mask from the same pass (FASHN/clothes models)",
                ),
                io.Boolean.Input(
                    "protect_hands",
                    default=False,
                    optional=True,
                    tooltip="Emit hands in protect_mask from the same pass (FASHN only)",
                ),
                io.Boolean.Input(
                    "protect_legs",
                    default=False,
                    optional=True,
                    tooltip="Emit legs in protect_mask from the same pass (FASHN/clothes models)",
                ),
                io.Boolean.Input(
                    "protect_feet",
                    default=False,
                    optional=True,
                    tooltip="Emit feet in protect_mask from the same pass (FASHN only)",
                ),
                io.Boolean.Input(
                    "disk_cache",
                    default=False,
                    optional=True,
                    tooltip="Cache native-res binary masks on disk (1-bit packed PMK1) to skip reruns on res/MaskPrep/prompt changes",
                ),
                io.String.Input(
                    "source_video_path",
                    force_input=True,
                    optional=True,
                    tooltip="Optional LoadVideoFast.video_path for resolution-independent disk cache key",
                ),
                io.Float.Input("target_fps", default=0.0, min=0.0, max=120.0, step=0.5, optional=True),
                io.Int.Input("skip_first_frames", default=0, min=0, max=100000, optional=True),
                io.Int.Input("frame_load_cap", default=0, min=0, max=100000, optional=True),
            ],
            outputs=[
                io.Mask.Output(display_name="mask"),
                io.Mask.Output(display_name="protect_mask"),
            ],
        )

    @classmethod
    def execute(
        cls,
        image: torch.Tensor,
        model: str = "sayeed99/segformer-b3-fashion",
        infer_size: str = "512",
        batch_size: int = 8,
        upper_clothes: bool = True,
        dress: bool = True,
        skirt: bool = False,
        pants: bool = False,
        belt: bool = False,
        scarf: bool = False,
        trim_details: bool = True,
        arms: bool = False,
        legs: bool = False,
        active_frames: int = 0,
        output_native_res: bool = False,
        keep_model_cached: bool = False,
        protect_arms: bool = False,
        protect_hands: bool = False,
        protect_legs: bool = False,
        protect_feet: bool = False,
        disk_cache: bool = False,
        source_video_path: str | None = None,
        target_fps: float = 0.0,
        skip_first_frames: int = 0,
        frame_load_cap: int = 0,
    ) -> io.NodeOutput:
        class_ids = resolve_selected_class_ids(
            model,
            upper_clothes=upper_clothes,
            dress=dress,
            skirt=skirt,
            pants=pants,
            belt=belt,
            scarf=scarf,
            trim_details=trim_details,
            arms=arms,
            legs=legs,
        )
        protect_class_ids = resolve_protect_class_ids(
            model,
            protect_arms=protect_arms,
            protect_hands=protect_hands,
            protect_legs=protect_legs,
            protect_feet=protect_feet,
        )
        sz = int(infer_size)
        b, h, w = int(image.shape[0]), int(image.shape[1]), int(image.shape[2])
        oh, ow = (sz, sz) if output_native_res else (h, w)
        idev = comfy.model_management.intermediate_device()
        if not class_ids and not protect_class_ids:
            zeros = torch.zeros((b, oh, ow), dtype=torch.float32, device=idev)
            return io.NodeOutput(zeros, zeros.clone())

        eff_b = b if not active_frames or active_frames <= 0 else min(int(active_frames), b)
        cpath: str | None = None
        if disk_cache:
            vid_id = video_identity(
                source_video_path,
                image,
                target_fps=target_fps,
                skip_first_frames=skip_first_frames,
                frame_load_cap=frame_load_cap,
                active_frames=active_frames,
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
                        "class_ids": class_ids,
                        "protect_class_ids": protect_class_ids,
                        "active_frames": int(active_frames),
                        "run_dtype": run_dtype,
                    },
                )
                cpath = cache_path("SegFormerClothesFast", key)
                loaded = load_packed_masks(cpath, out_size=None if output_native_res else (h, w), target_frames=b)
                if loaded is not None:
                    got, _ = loaded
                    if "mask" in got and (not protect_class_ids or "protect_mask" in got):
                        m = got["mask"].to(device=idev)
                        pm = (
                            got["protect_mask"].to(device=idev)
                            if protect_class_ids
                            else torch.zeros((b, oh, ow), dtype=torch.float32, device=idev)
                        )
                        return io.NodeOutput(m, pm)

        global _MODEL_CACHE
        seg_model = _load_segformer_model(model)
        infer_native = True if cpath is not None else output_native_res
        try:
            res = run_segformer_masks(
                seg_model,
                image,
                class_ids,
                protect_class_ids=protect_class_ids,
                infer_size=sz,
                batch_size=batch_size,
                active_frames=active_frames,
                output_native_res=infer_native,
            )
            if protect_class_ids:
                masks, protect_mask = res
            else:
                masks = res
                p_oh, p_ow = (sz, sz) if infer_native else (h, w)
                protect_mask = torch.zeros((b, p_oh, p_ow), dtype=torch.float32, device=idev)
        finally:
            if not keep_model_cached:
                _MODEL_CACHE = None
                del seg_model
                import gc
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        if cpath is not None:
            to_save = {"mask": masks[:eff_b]}
            if protect_class_ids:
                to_save["protect_mask"] = protect_mask[:eff_b]
            save_packed_masks(cpath, to_save, meta={"saved_n": eff_b}, prune_base_dir=get_cache_root())
            if not output_native_res and (sz, sz) != (h, w):
                masks = resize_mask_chunked(masks, (h, w))
                protect_mask = (
                    resize_mask_chunked(protect_mask, (h, w))
                    if protect_class_ids
                    else torch.zeros((b, h, w), dtype=torch.float32, device=idev)
                )
        return io.NodeOutput(masks, protect_mask)
