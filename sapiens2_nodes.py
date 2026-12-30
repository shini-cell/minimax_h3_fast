"""Fast batched GPU Sapiens2 body-part segmentation node (pure PyTorch, zero mmseg)."""

from __future__ import annotations

import gc
import os
import threading
import time
from typing import Literal

import cv2
import numpy as np
import torch
import torch.nn as nn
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

SAPIENS2_MODELS = [
    "sapiens2_0.4b_seg.safetensors",
]

SAPIENS2_INCLUDE_OPTIONS: list[str] = [
    "upper_clothing",
    "lower_clothing",
    "apparel",
    "torso",
    "arms",
    "hands",
    "legs",
    "feet_shoes",
]
DEFAULT_SAPIENS2_INCLUDE: list[str] = ["upper_clothing", "lower_clothing", "apparel"]

SAPIENS2_PROTECT_OPTIONS: list[str] = [
    "protect_head",
    "protect_hair",
    "protect_arms",
    "protect_hands",
    "protect_legs",
    "protect_feet",
]
DEFAULT_SAPIENS2_PROTECT: list[str] = list(SAPIENS2_PROTECT_OPTIONS)

# Sapiens2 29-class taxonomy:
# 0:Background 1:Apparel 2:Eyeglass 3:Face_Neck 4:Hair 5:Left_Foot 6:Left_Hand
# 7:Left_Lower_Arm 8:Left_Lower_Leg 9:Left_Shoe 10:Left_Sock 11:Left_Upper_Arm
# 12:Left_Upper_Leg 13:Lower_Clothing 14:Right_Foot 15:Right_Hand
# 16:Right_Lower_Arm 17:Right_Lower_Leg 18:Right_Shoe 19:Right_Sock
# 20:Right_Upper_Arm 21:Right_Upper_Leg 22:Torso 23:Upper_Clothing
# 24:Lower_Lip 25:Upper_Lip 26:Lower_Teeth 27:Upper_Teeth 28:Tongue
_SAPIENS2_ARCH = {
    "sapiens2_0.4b_seg.safetensors": {
        "embed_dims": 1024,
        "num_layers": 24,
        "num_heads": 16,
        "feedforward_channels": 4096,
        "deconv_out_channels": (512, 256, 128, 64),
        "conv_out_channels": (64, 64),
        "num_classes": 29,
    },
}

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)

# Disjoint head/hair/arms/hands/legs/feet skin-protection IDs (never includes clothing/apparel).
_SKIN_PROTECT_IDS = (3, 4, 5, 6, 7, 8, 11, 12, 14, 15, 16, 17, 20, 21, 24, 25, 26, 27, 28)

_SKIN_PROTECT_GROUPS: dict[str, tuple[int, ...]] = {
    "protect_head": (3, 24, 25, 26, 27, 28),  # Face_Neck, lips, teeth, tongue
    "protect_hair": (4,),
    "protect_arms": (7, 11, 16, 20),
    "protect_hands": (6, 15),
    "protect_legs": (8, 12, 17, 21),
    "protect_feet": (5, 14),
}

# Exp 1a connected-component filter taxonomy (Apparel class 1 only).
_ANATOMY_ANCHOR_IDS = np.array([3, 4, 6, 7, 15, 16, 24, 25, 26, 27, 28], dtype=np.int32)
_ANATOMY_ANCHOR_GROUPS: dict[str, tuple[int, ...]] = {
    "protect_head": (3, 24, 25, 26, 27, 28),
    "protect_hair": (4,),
    "protect_arms": (7, 16),  # lower arms (matches original Exp 1a anchors)
    "protect_hands": (6, 15),
}


def resolve_sapiens2_skin_ids(
    *,
    protect_head: bool = True,
    protect_hair: bool = True,
    protect_arms: bool = True,
    protect_hands: bool = True,
    protect_legs: bool = True,
    protect_feet: bool = True,
) -> tuple[list[int], np.ndarray]:
    """Return (skin_protect_ids, exp1a_anatomy_anchor_ids) from per-region protect toggles."""
    flags = {
        "protect_head": protect_head,
        "protect_hair": protect_hair,
        "protect_arms": protect_arms,
        "protect_hands": protect_hands,
        "protect_legs": protect_legs,
        "protect_feet": protect_feet,
    }
    skin_ids: list[int] = []
    anchor_ids: list[int] = []
    for key, enabled in flags.items():
        if enabled:
            skin_ids.extend(_SKIN_PROTECT_GROUPS[key])
            if key in _ANATOMY_ANCHOR_GROUPS:
                anchor_ids.extend(_ANATOMY_ANCHOR_GROUPS[key])
    return sorted(set(skin_ids)), np.array(sorted(set(anchor_ids)), dtype=np.int32)


def filter_apparel_components(
    cls_map: np.ndarray,
    touch_px: int = 3,
    min_area: int = 4,
    anatomy_anchor_ids: np.ndarray | None = None,
    anchor_lut: np.ndarray | None = None,
) -> np.ndarray:
    """Return bool mask of floating Apparel(1) CCs touching enabled anatomy anchors but not clothing."""
    anchors = _ANATOMY_ANCHOR_IDS if anatomy_anchor_ids is None else anatomy_anchor_ids
    if anchors.size == 0:
        return np.zeros(cls_map.shape, dtype=bool)
    apparel = (cls_map == 1).astype(np.uint8)
    if not apparel.any():
        return np.zeros(cls_map.shape, dtype=bool)
    clothing = ((cls_map == 13) | (cls_map == 23)).astype(np.uint8)
    if anchor_lut is None:
        anchor_lut = np.zeros(256, dtype=np.uint8)
        for aid in anchors:
            ai = int(aid)
            if 0 <= ai < 256:
                anchor_lut[ai] = 1
    anatomy = anchor_lut[cls_map]
    r = max(1, int(touch_px))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r * 2 + 1, r * 2 + 1))
    cloth_dil = cv2.dilate(clothing, k) > 0
    anat_dil = cv2.dilate(anatomy, k) > 0
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(apparel, connectivity=8)
    if num_labels <= 1:
        return np.zeros(cls_map.shape, dtype=bool)
    touch_cloth = np.zeros(num_labels, dtype=bool)
    touch_cloth[np.unique(labels[cloth_dil])] = True
    touch_anat = np.zeros(num_labels, dtype=bool)
    touch_anat[np.unique(labels[anat_dil])] = True
    keep_moved = (~touch_cloth) & touch_anat & (stats[:, cv2.CC_STAT_AREA] >= min_area)
    keep_moved[0] = False
    if not keep_moved.any():
        return np.zeros(cls_map.shape, dtype=bool)
    return keep_moved[labels]

_MODEL_CACHE_LOCK = threading.Lock()
_MODEL_CACHE: tuple[str, nn.Module] | None = None


def _clear_sapiens2_model_cache() -> None:
    global _MODEL_CACHE
    with _MODEL_CACHE_LOCK:
        old = _MODEL_CACHE
        _MODEL_CACHE = None
    if old is not None:
        del old
        gc.collect()
        trim_malloc()
        comfy.model_management.soft_empty_cache()


register_global_clear_hook(_clear_sapiens2_model_cache)


def resolve_sapiens2_class_ids(
    *,
    upper_clothing: bool = True,
    lower_clothing: bool = True,
    apparel: bool = True,
    torso: bool = False,
    arms: bool = False,
    hands: bool = False,
    legs: bool = False,
    feet_shoes: bool = False,
) -> list[int]:
    ids: set[int] = set()
    if upper_clothing:
        ids.add(23)
    if lower_clothing:
        ids.add(13)
    if apparel:
        ids.add(1)
    if torso:
        ids.add(22)
    if arms:
        ids.update((7, 11, 16, 20))
    if hands:
        ids.update((6, 15))
    if legs:
        ids.update((8, 12, 17, 21))
    if feet_shoes:
        ids.update((5, 9, 10, 14, 18, 19))
    return sorted(ids)


class _LayerScale(nn.Module):
    def __init__(self, dim: int, scale: float = 1e-4):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim) * scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.weight


class _RopePositionEmbedding(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        base: float = 100.0,
        normalize_coords: Literal["min", "max", "separate"] = "separate",
        dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        d_head = embed_dim // num_heads
        self.normalize_coords = normalize_coords
        self.dtype = dtype
        periods = base ** (2 * torch.arange(d_head // 4, dtype=dtype) / (d_head // 2))
        self.register_buffer("periods", periods, persistent=True)
        self._cache: tuple[tuple[int, int, torch.device, torch.dtype], tuple[torch.Tensor, torch.Tensor]] | None = None

    def forward(self, h: int, w: int, dtype: torch.dtype | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        out_dtype = dtype if dtype is not None else self.periods.dtype
        key = (h, w, self.periods.device, out_dtype)
        cached = self._cache
        if cached is not None and cached[0] == key:
            return cached[1]
        dd = {"device": self.periods.device, "dtype": self.periods.dtype}
        if self.normalize_coords == "max":
            m = max(h, w)
            ch = torch.arange(0.5, h, **dd) / m
            cw = torch.arange(0.5, w, **dd) / m
        elif self.normalize_coords == "min":
            m = min(h, w)
            ch = torch.arange(0.5, h, **dd) / m
            cw = torch.arange(0.5, w, **dd) / m
        else:
            ch = torch.arange(0.5, h, **dd) / h
            cw = torch.arange(0.5, w, **dd) / w
        coords = torch.stack(torch.meshgrid(ch, cw, indexing="ij"), dim=-1).flatten(0, 1)
        coords = 2.0 * coords - 1.0
        angles = (2.0 * torch.pi * coords[:, :, None] / self.periods[None, None, :]).flatten(1, 2).tile(2)
        res = (torch.sin(angles).to(out_dtype), torch.cos(angles).to(out_dtype))
        self._cache = (key, res)
        return res


class _GroupedQueryAttention(nn.Module):
    def __init__(self, embed_dims: int, num_heads: int, num_kv_heads: int | None):
        super().__init__()
        self.embed_dims = embed_dims
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads or num_heads
        self.head_dim = embed_dims // num_heads
        self.wq = nn.Linear(embed_dims, embed_dims, bias=True)
        self.wk = nn.Linear(embed_dims, self.num_kv_heads * self.head_dim, bias=True)
        self.wv = nn.Linear(embed_dims, self.num_kv_heads * self.head_dim, bias=True)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=1e-6)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=1e-6)
        self.proj = nn.Linear(embed_dims, embed_dims, bias=True)
        self.gamma = _LayerScale(embed_dims, scale=1e-4)

    @staticmethod
    def _rope_apply(x: torch.Tensor, sin: torch.Tensor, cos: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=-1)
        return (x * cos) + (torch.cat([-x2, x1], dim=-1) * sin)

    def forward(self, x: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        b, n, _ = x.shape
        q = self.wq(x).view(b, n, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        k = self.wk(x).view(b, n, self.num_kv_heads, self.head_dim).permute(0, 2, 1, 3)
        v = self.wv(x).view(b, n, self.num_kv_heads, self.head_dim).permute(0, 2, 1, 3)
        q = self.q_norm(q)
        k = self.k_norm(k)
        sin, cos = rope
        prefix = n - sin.shape[-2]
        if q.dtype == sin.dtype:
            q = torch.cat([q[:, :, :prefix, :], self._rope_apply(q[:, :, prefix:, :], sin, cos)], dim=-2)
            k = torch.cat([k[:, :, :prefix, :], self._rope_apply(k[:, :, prefix:, :], sin, cos)], dim=-2)
        else:
            q_dt, k_dt = q.dtype, k.dtype
            q_f = q.to(sin.dtype)
            k_f = k.to(sin.dtype)
            q = torch.cat([q_f[:, :, :prefix, :], self._rope_apply(q_f[:, :, prefix:, :], sin, cos)], dim=-2).to(q_dt)
            k = torch.cat([k_f[:, :, :prefix, :], self._rope_apply(k_f[:, :, prefix:, :], sin, cos)], dim=-2).to(k_dt)
        is_gqa = self.num_kv_heads != self.num_heads
        if is_gqa:
            try:
                out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, enable_gqa=True)
            except TypeError:
                factor = self.num_heads // self.num_kv_heads
                out = F.scaled_dot_product_attention(
                    q, k.repeat_interleave(factor, dim=1), v.repeat_interleave(factor, dim=1), dropout_p=0.0
                )
        else:
            out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
        out = out.permute(0, 2, 1, 3).reshape(b, n, self.embed_dims)
        return self.gamma(self.proj(out))


class _SwiGLUFFN(nn.Module):
    def __init__(self, embed_dims: int, hidden_dims: int):
        super().__init__()
        self.w12 = nn.Linear(embed_dims, 2 * hidden_dims, bias=True)
        self.w3 = nn.Linear(hidden_dims, embed_dims, bias=True)

    def forward(self, x: torch.Tensor, identity: torch.Tensor) -> torch.Tensor:
        x1, x2 = self.w12(x).chunk(2, dim=-1)
        return identity + self.w3(F.silu(x1) * x2)


class _Block(nn.Module):
    def __init__(self, embed_dims: int, num_heads: int, num_kv_heads: int | None, hidden_dims: int):
        super().__init__()
        self.ln1 = nn.RMSNorm(embed_dims, eps=1e-6)
        self.attn = _GroupedQueryAttention(embed_dims, num_heads, num_kv_heads)
        self.ln2 = nn.RMSNorm(embed_dims, eps=1e-6)
        self.ffn = _SwiGLUFFN(embed_dims, hidden_dims)

    def forward(self, x: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        x = x + self.attn(self.ln1(x), rope)
        return self.ffn(self.ln2(x), x)


class _PatchEmbed(nn.Module):
    def __init__(self, embed_dims: int, patch_size: int = 16):
        super().__init__()
        self.projection = nn.Conv2d(3, embed_dims, kernel_size=patch_size, stride=patch_size, bias=True)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
        x = self.projection(x)
        hw = (int(x.shape[2]), int(x.shape[3]))
        return x.flatten(2).transpose(1, 2), hw


class _Sapiens2Backbone(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        d = cfg["embed_dims"]
        n_layers = cfg["num_layers"]
        n_heads = cfg["num_heads"]
        hidden = cfg["feedforward_channels"]
        self.patch_embed = _PatchEmbed(d, patch_size=16)
        self.rope_embed = _RopePositionEmbedding(d, n_heads, dtype=torch.bfloat16)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d))
        self.storage_tokens = nn.Parameter(torch.zeros(1, 8, d))
        self.num_extra_tokens = 9
        self.blocks = nn.Sequential(
            *[
                _Block(
                    d,
                    n_heads,
                    None if (i < 8 or i >= n_layers - 8) else n_heads // 2,
                    hidden,
                )
                for i in range(n_layers)
            ]
        )
        self.ln1 = nn.RMSNorm(d, eps=1e-6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        x, (ph, pw) = self.patch_embed(x)
        x = torch.cat([self.cls_token.expand(b, -1, -1), self.storage_tokens.expand(b, -1, -1), x], dim=1)
        rope = self.rope_embed(ph, pw, dtype=x.dtype)
        for blk in self.blocks:
            x = blk(x, rope)
        x = self.ln1(x)[:, self.num_extra_tokens :]
        return x.reshape(b, ph, pw, -1).permute(0, 3, 1, 2)


class _SegHead(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        c = cfg["embed_dims"]
        deconv: list[nn.Module] = []
        for out_c in cfg["deconv_out_channels"]:
            deconv.append(nn.ConvTranspose2d(c, out_c, kernel_size=4, stride=2, padding=1, bias=False))
            deconv.append(nn.InstanceNorm2d(out_c))
            deconv.append(nn.SiLU(inplace=True))
            c = out_c
        self.deconv_layers = nn.Sequential(*deconv)

        conv: list[nn.Module] = []
        for out_c in cfg["conv_out_channels"]:
            conv.append(nn.Conv2d(c, out_c, kernel_size=1, stride=1, padding=0))
            conv.append(nn.InstanceNorm2d(out_c))
            conv.append(nn.SiLU(inplace=True))
            c = out_c
        self.conv_layers = nn.Sequential(*conv)
        self.conv_seg = nn.Conv2d(c, cfg["num_classes"], kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv_seg(self.conv_layers(self.deconv_layers(x)))


class Sapiens2SegModel(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.backbone = _Sapiens2Backbone(cfg)
        self.decode_head = _SegHead(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decode_head(self.backbone(x))


def _model_path(model_name: str) -> str:
    return os.path.join(folder_paths.models_dir, "sapiens2", model_name)


def _load_sapiens2_model(model_name: str) -> nn.Module:
    global _MODEL_CACHE
    with _MODEL_CACHE_LOCK:
        if _MODEL_CACHE is not None and _MODEL_CACHE[0] == model_name:
            return _MODEL_CACHE[1]

    path = _model_path(model_name)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Sapiens2 checkpoint not found: {path}")

    cfg = _SAPIENS2_ARCH[model_name]
    with torch.device("meta"):
        model = Sapiens2SegModel(cfg)
    sd = comfy.utils.load_torch_file(path, safe_load=True)
    missing, unexpected = model.load_state_dict(sd, strict=True, assign=True)
    del sd
    if missing or unexpected:
        raise RuntimeError(f"Sapiens2 state_dict mismatch: missing={missing}, unexpected={unexpected}")
    model.eval()
    with _MODEL_CACHE_LOCK:
        _MODEL_CACHE = (model_name, model)
    return model


def _select_run_dtype(run_device: torch.device) -> torch.dtype:
    if run_device.type == "cuda":
        # Turing (sm_75, e.g. RTX 2060S) has no native bf16 tensor cores; fp16 is much faster.
        major, _ = torch.cuda.get_device_capability(run_device)
        return torch.bfloat16 if major >= 8 else torch.float16
    return torch.float32


def build_sapiens2_masks_from_preds(
    preds_u8: torch.Tensor,
    class_ids: list[int],
    *,
    skin_protect_ids: list[int] | None = None,
    anatomy_anchor_ids: np.ndarray | None = None,
    apparel_cc_filter: bool = False,
    cc_touch_px: int = 3,
    target_frames: int = 0,
    out_size: tuple[int, int] | None = None,
    return_skin_mask: bool = True,
    return_apparel_moved: bool = True,
    device: torch.device | None = None,
) -> torch.Tensor | tuple[torch.Tensor, ...]:
    """Reconstruct mask/skin_mask/apparel_moved_mask from [N, ih, iw] uint8 argmax class IDs."""
    n, ih, iw = int(preds_u8.shape[0]), int(preds_u8.shape[1]), int(preds_u8.shape[2])
    oh, ow = (int(out_size[0]), int(out_size[1])) if out_size is not None else (ih, iw)
    need_resize = (ih, iw) != (oh, ow)
    final_n = int(target_frames) if target_frames > n else n
    idev = device if device is not None else comfy.model_management.intermediate_device()
    base_skin = _SKIN_PROTECT_IDS if skin_protect_ids is None else skin_protect_ids
    if n == 0 or (not class_ids and (not return_skin_mask or not base_skin)):
        out = torch.zeros((final_n, oh, ow), dtype=torch.float32, device=idev)
        skin_out = torch.zeros((final_n, oh, ow), dtype=torch.float32, device=idev) if return_skin_mask else None
        moved_out = torch.zeros((final_n, oh, ow), dtype=torch.float32, device=idev) if return_apparel_moved else None
        if return_apparel_moved:
            return (out, skin_out, moved_out)
        return (out, skin_out) if return_skin_mask else out

    anchors = _ANATOMY_ANCHOR_IDS if anatomy_anchor_ids is None else anatomy_anchor_ids
    do_cc = bool(apparel_cc_filter) and (1 in class_ids) and (anchors.size > 0)
    out = torch.empty((final_n, oh, ow), dtype=torch.float32, device=idev)
    skin_out = torch.empty((final_n, oh, ow), dtype=torch.float32, device=idev) if return_skin_mask else None
    moved_out = (
        (torch.empty((final_n, oh, ow), dtype=torch.float32, device=idev) if do_cc else torch.zeros((final_n, oh, ow), dtype=torch.float32, device=idev))
        if return_apparel_moved
        else None
    )

    lut_f32 = np.zeros(256, dtype=np.float32)
    for cid in class_ids:
        if 0 <= cid < 256:
            lut_f32[cid] = 1.0
    skin_lut_f32: np.ndarray | None = None
    if return_skin_mask:
        skin_lut_f32 = np.zeros(256, dtype=np.float32)
        for cid in base_skin:
            if cid not in class_ids and 0 <= cid < 256:
                skin_lut_f32[cid] = 1.0

    anchor_lut: np.ndarray | None = None
    if do_cc:
        anchor_lut = np.zeros(256, dtype=np.uint8)
        for aid in anchors:
            ai = int(aid)
            if 0 <= ai < 256:
                anchor_lut[ai] = 1
    preds_np = np.ascontiguousarray(preds_u8.detach().cpu().numpy())

    from concurrent.futures import ThreadPoolExecutor

    fast_direct = (not need_resize) and (idev.type == "cpu")
    max_workers = min(8, os.cpu_count() or 1) if n > 1 else 1
    if fast_direct:
        out_np = out.numpy()
        skin_np = skin_out.numpy() if skin_out is not None else None
        moved_np = moved_out.numpy() if (moved_out is not None and do_cc) else None

        def _proc_one(i: int) -> None:
            p = preds_np[i]
            cv2.LUT(p, lut_f32, dst=out_np[i])
            if skin_np is not None and skin_lut_f32 is not None:
                cv2.LUT(p, skin_lut_f32, dst=skin_np[i])
            if do_cc:
                moved = filter_apparel_components(
                    p, touch_px=cc_touch_px, anatomy_anchor_ids=anchors, anchor_lut=anchor_lut
                )
                if moved.any():
                    out_np[i][moved] = 0.0
                    if skin_np is not None:
                        skin_np[i][moved] = 1.0
                    if moved_np is not None:
                        moved_np[i][:] = moved
                elif moved_np is not None:
                    moved_np[i].fill(0.0)

        with ThreadPoolExecutor(max_workers=max_workers) if max_workers > 1 else _NullExecutor() as pool:
            if max_workers > 1:
                list(pool.map(_proc_one, range(n)))
            else:
                for i in range(n):
                    _proc_one(i)
    else:
        def _write_resized(dst: torch.Tensor, s: int, e: int, arr_f: np.ndarray) -> None:
            t = torch.from_numpy(arr_f)
            if need_resize:
                t = F.interpolate(t.unsqueeze(1), size=(oh, ow), mode="bilinear", align_corners=False)[:, 0]
            dst[s:e] = t.to(device=idev)

        cc_workers = max_workers if do_cc else 1
        with ThreadPoolExecutor(max_workers=cc_workers) if cc_workers > 1 else _NullExecutor() as pool:
            for s in range(0, n, 16):
                e = min(s + 16, n)
                p_c = preds_np[s:e]
                m_c = np.empty((e - s, ih, iw), dtype=np.float32)
                s_c = np.empty((e - s, ih, iw), dtype=np.float32) if (skin_out is not None and skin_lut_f32 is not None) else None
                mv_c = np.zeros((e - s, ih, iw), dtype=np.float32) if (moved_out is not None and do_cc) else None
                for bi in range(e - s):
                    cv2.LUT(p_c[bi], lut_f32, dst=m_c[bi])
                    if s_c is not None and skin_lut_f32 is not None:
                        cv2.LUT(p_c[bi], skin_lut_f32, dst=s_c[bi])
                if do_cc:
                    def _cc_one(bi: int) -> tuple[int, np.ndarray]:
                        return bi, filter_apparel_components(
                            p_c[bi], touch_px=cc_touch_px, anatomy_anchor_ids=anchors, anchor_lut=anchor_lut
                        )

                    results = pool.map(_cc_one, range(e - s)) if cc_workers > 1 else map(_cc_one, range(e - s))
                    for bi, moved in results:
                        if moved.any():
                            m_c[bi][moved] = 0.0
                            if s_c is not None:
                                s_c[bi][moved] = 1.0
                            if mv_c is not None:
                                mv_c[bi][moved] = 1.0
                _write_resized(out, s, e, m_c)
                if skin_out is not None and s_c is not None:
                    _write_resized(skin_out, s, e, s_c)
                if moved_out is not None and mv_c is not None:
                    _write_resized(moved_out, s, e, mv_c)

    if 0 < n < final_n:
        out[n:] = out[n - 1]
        if skin_out is not None:
            skin_out[n:] = skin_out[n - 1]
        if moved_out is not None:
            moved_out[n:] = moved_out[n - 1]
    if return_apparel_moved:
        return (out, skin_out, moved_out)
    return (out, skin_out) if return_skin_mask else out


class _NullExecutor:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def run_sapiens2_preds(
    model: nn.Module,
    image: torch.Tensor | None,
    *,
    infer_h: int = 768,
    infer_w: int = 576,
    batch_size: int = 4,
    active_frames: int = 0,
    device: torch.device | None = None,
    offload_to_cpu: bool = True,
    source_video_path: str | None = None,
    target_fps: float = 0.0,
    skip_first_frames: int = 0,
) -> torch.Tensor:
    """Run batched Sapiens2 inference and return [eff_b, infer_h, infer_w] uint8 argmax class IDs on CPU."""
    use_stream = is_probe_image(image)
    if use_stream:
        raw_path = str(source_video_path).strip() if source_video_path else ""
        if not raw_path:
            raise ValueError("Sapiens2SegFast requires source_video_path when image is unwired or probe-only")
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
        return torch.empty((0, infer_h, infer_w), dtype=torch.uint8)

    run_device = device if device is not None else comfy.model_management.get_torch_device()
    run_dtype = _select_run_dtype(run_device)
    mean = torch.tensor(_IMAGENET_MEAN, device=run_device, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(_IMAGENET_STD, device=run_device, dtype=torch.float32).view(1, 3, 1, 1)
    preds_u8 = torch.empty((eff_b, infer_h, infer_w), dtype=torch.uint8)

    pbar = comfy.utils.ProgressBar(eff_b)
    comfy.model_management.free_memory(int(2.5 * 1024**3), run_device)
    model.to(device=run_device, dtype=run_dtype)
    reader: FfmpegFrameReader | None = (
        FfmpegFrameReader(
            raw_path,
            infer_w,
            infer_h,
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
                if (int(chunk.shape[2]), int(chunk.shape[3])) != (infer_h, infer_w):
                    chunk = F.interpolate(chunk, size=(infer_h, infer_w), mode="bilinear", align_corners=False)
                chunk = ((chunk - mean) / std).to(dtype=run_dtype)
                logits = model(chunk)
                del chunk
                if (int(logits.shape[2]), int(logits.shape[3])) != (infer_h, infer_w):
                    logits = F.interpolate(logits.float(), size=(infer_h, infer_w), mode="bilinear", align_corners=False)
                preds_u8[start:end].copy_(logits.argmax(dim=1).to(torch.uint8), non_blocking=False)
                del logits
                pbar.update(end - start)
    finally:
        if reader is not None:
            reader.close()
        if offload_to_cpu:
            # Keep cached weights in run_dtype on CPU (~0.8 GB vs ~1.6 GB fp32).
            model.to(device="cpu")
        if run_device.type == "cuda":
            comfy.model_management.soft_empty_cache()
    return preds_u8


def run_sapiens2_masks(
    model: nn.Module,
    image: torch.Tensor,
    class_ids: list[int],
    *,
    infer_h: int = 768,
    infer_w: int = 576,
    batch_size: int = 4,
    active_frames: int = 0,
    device: torch.device | None = None,
    return_skin_mask: bool = False,
    apparel_cc_filter: bool = False,
    cc_touch_px: int = 3,
    return_apparel_moved: bool = False,
    output_native_res: bool = False,
    skin_protect_ids: list[int] | None = None,
    anatomy_anchor_ids: np.ndarray | None = None,
    offload_to_cpu: bool = True,
) -> torch.Tensor | tuple[torch.Tensor, ...]:
    b, h, w = int(image.shape[0]), int(image.shape[1]), int(image.shape[2])
    out_size = None if output_native_res else (h, w)
    eff_b = b if not active_frames or active_frames <= 0 else min(int(active_frames), b)
    base_skin = _SKIN_PROTECT_IDS if skin_protect_ids is None else skin_protect_ids
    if eff_b == 0 or (not class_ids and (not return_skin_mask or not base_skin)):
        return build_sapiens2_masks_from_preds(
            torch.empty((0, infer_h, infer_w), dtype=torch.uint8),
            class_ids,
            skin_protect_ids=skin_protect_ids,
            anatomy_anchor_ids=anatomy_anchor_ids,
            apparel_cc_filter=apparel_cc_filter,
            cc_touch_px=cc_touch_px,
            target_frames=b,
            out_size=out_size,
            return_skin_mask=return_skin_mask,
            return_apparel_moved=return_apparel_moved,
        )
    preds_u8 = run_sapiens2_preds(
        model,
        image,
        infer_h=infer_h,
        infer_w=infer_w,
        batch_size=batch_size,
        active_frames=active_frames,
        device=device,
        offload_to_cpu=offload_to_cpu,
    )
    return build_sapiens2_masks_from_preds(
        preds_u8,
        class_ids,
        skin_protect_ids=skin_protect_ids,
        anatomy_anchor_ids=anatomy_anchor_ids,
        apparel_cc_filter=apparel_cc_filter,
        cc_touch_px=cc_touch_px,
        target_frames=b,
        out_size=out_size,
        return_skin_mask=return_skin_mask,
        return_apparel_moved=return_apparel_moved,
    )


class Sapiens2SegFast(io.ComfyNode):
    """Fast batched GPU Sapiens2 29-class body-part segmentation node (768x576 default, 1024x768 native)."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="Sapiens2SegFast",
            display_name="Sapiens2 Body-Part Seg (Fast)",
            category="mask/minimax",
            has_intermediate_output=True,
            search_aliases=["sapiens", "sapiens2", "body part", "clothes", "garment", "segment"],
            inputs=[
                io.Image.Input("image", optional=True, tooltip="Video frames to segment into clothing and body parts (optional when disk-streaming via source_video_path)."),
                io.Combo.Input(
                    "model",
                    options=SAPIENS2_MODELS,
                    default="sapiens2_0.4b_seg.safetensors",
                    tooltip="Body-part segmentation checkpoint in models/sapiens2/.",
                ),
                io.Combo.Input(
                    "infer_size",
                    options=["1024x768", "768x576", "512x384", "1344x768"],
                    default="768x576",
                    tooltip="Working size (height x width). 768x576 is fast and recommended; 1024x768 is sharper on fine edges.",
                ),
                io.MultiCombo.Input(
                    "include_classes",
                    options=SAPIENS2_INCLUDE_OPTIONS,
                    default=list(DEFAULT_SAPIENS2_INCLUDE),
                    chip=True,
                    placeholder="None (empty mask)",
                    tooltip=(
                        "Regions to include in the edit mask. 'apparel' covers straps, belts, hats, and bags. "
                        "'feet_shoes' covers bare feet, shoes, and socks. If a part is selected here and in "
                        "protect_regions, include_classes wins inside this node (note: downstream SegFormer "
                        "protect_mask can still keep it locked)."
                    ),
                ),
                io.MultiCombo.Input(
                    "protect_regions",
                    options=SAPIENS2_PROTECT_OPTIONS,
                    default=list(DEFAULT_SAPIENS2_PROTECT),
                    chip=True,
                    placeholder="None (nothing protected)",
                    tooltip=(
                        "Body regions to keep unchanged in skin_mask (also used to catch floating accessories "
                        "near head, hair, hands, and lower arms). 'protect_feet' covers bare feet only."
                    ),
                ),
                io.String.Input(
                    "source_video_path",
                    force_input=True,
                    optional=True,
                    tooltip="Optional video file path from Load Video (Fast). Lets the disk cache stay valid when you change video resolution.",
                ),
                io.Boolean.Input(
                    "apparel_cc_filter",
                    default=True,
                    optional=True,
                    advanced=True,
                    tooltip="Move floating accessory pieces that touch the head, hair, hands, or lower arms (and not clothing) into skin_mask so items like earrings and hair clips stay protected.",
                ),
                io.Int.Input(
                    "cc_touch_px",
                    default=3,
                    min=1,
                    max=32,
                    optional=True,
                    advanced=True,
                    tooltip="How close (in pixels at infer_size) a floating accessory must be to head/hair/hands/lower arms to be protected.",
                ),
                io.Int.Input(
                    "batch_size",
                    default=4,
                    min=1,
                    max=16,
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
                    tooltip="Return masks at infer_size to save RAM. Prep Mask (Fast) scales them back up automatically.",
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
                io.Mask.Output(display_name="mask", tooltip="Edit mask for selected clothing/body regions."),
                io.Mask.Output(
                    display_name="skin_mask",
                    tooltip="Protected body regions plus moved floating accessories. Never overlaps mask.",
                ),
                io.Mask.Output(
                    display_name="apparel_moved_mask",
                    tooltip="Floating accessories moved from apparel into skin_mask. Wire to Prep Mask apparel_moved_mask so extra_overrides_skin cannot erase them.",
                ),
            ],
        )

    @classmethod
    def fingerprint_inputs(cls, **kwargs):
        return get_cache_epoch("Sapiens2SegFast")

    @classmethod
    def execute(
        cls,
        image: torch.Tensor | None = None,
        model: str = "sapiens2_0.4b_seg.safetensors",
        infer_size: str = "768x576",
        include_classes: list[str] | None = None,
        protect_regions: list[str] | None = None,
        batch_size: int = 4,
        apparel_cc_filter: bool = True,
        cc_touch_px: int = 3,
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
        inc_set = set(unwrap_multicombo(include_classes, DEFAULT_SAPIENS2_INCLUDE))
        prot_set = set(unwrap_multicombo(protect_regions, DEFAULT_SAPIENS2_PROTECT))
        class_ids = resolve_sapiens2_class_ids(**{k: (k in inc_set) for k in SAPIENS2_INCLUDE_OPTIONS})
        skin_protect_ids, anchor_ids = resolve_sapiens2_skin_ids(**{k: (k in prot_set) for k in SAPIENS2_PROTECT_OPTIONS})
        ih, iw = (int(x) for x in infer_size.split("x"))
        use_stream = is_probe_image(image)
        raw_path = str(source_video_path).strip() if source_video_path else ""
        if use_stream:
            if not raw_path:
                raise ValueError("Sapiens2SegFast requires source_video_path when image is unwired or probe-only")
            info = probe_video(raw_path) if (not output_native_res or not active_frames or active_frames <= 0) else None
            if active_frames and active_frames > 0:
                eff_b = int(active_frames)
            else:
                assert info is not None
                eff_fps = float(target_fps) if target_fps and target_fps > 0 else float(info["fps"] or 24.0)
                eff_b = probe_exact_frame_count(raw_path, info, eff_fps, skip_first_frames, 0)
            b = max(int(target_frames), eff_b) if target_frames and target_frames > 0 else eff_b
            h, w = (int(info["height"]), int(info["width"])) if info is not None else (ih, iw)
            out_size = None if output_native_res else (h, w)
        else:
            assert image is not None
            b, h, w = int(image.shape[0]), int(image.shape[1]), int(image.shape[2])
            eff_b = b if not active_frames or active_frames <= 0 else min(int(active_frames), b)
            out_size = None if output_native_res else (h, w)

        if not class_ids and not skin_protect_ids:
            oh, ow = (ih, iw) if output_native_res else (h, w)
            z = torch.zeros((b, oh, ow), dtype=torch.float32, device=comfy.model_management.intermediate_device())
            return io.NodeOutput(z, z.clone(), z.clone(), ui=make_cache_ui("off", (time.perf_counter() - t0) * 1000.0))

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
                run_dtype = _select_run_dtype(comfy.model_management.get_torch_device())
                key = build_cache_key(
                    "Sapiens2SegFast",
                    {
                        "vid": vid_id,
                        "model": model,
                        "infer_size": infer_size,
                        "run_dtype": str(run_dtype),
                        "active_frames": int(active_frames),
                        "fmt": "class_map_v1",
                    },
                )
                cpath = cache_path("Sapiens2SegFast", key)
                loaded = load_packed_masks(cpath, target_frames=b)
                if loaded is not None:
                    got, _ = loaded
                    preds_cached = got.get("preds")
                    if (
                        isinstance(preds_cached, torch.Tensor)
                        and preds_cached.dtype == torch.uint8
                        and preds_cached.ndim == 3
                        and tuple(preds_cached.shape) == (eff_b, ih, iw)
                    ):
                        masks, skin_masks, moved_masks = build_sapiens2_masks_from_preds(
                            preds_cached,
                            class_ids,
                            skin_protect_ids=skin_protect_ids,
                            anatomy_anchor_ids=anchor_ids,
                            apparel_cc_filter=apparel_cc_filter,
                            cc_touch_px=cc_touch_px,
                            target_frames=b,
                            out_size=out_size,
                            return_skin_mask=True,
                            return_apparel_moved=True,
                        )
                        return io.NodeOutput(
                            masks,
                            skin_masks,
                            moved_masks,
                            ui=make_cache_ui("hit", (time.perf_counter() - t0) * 1000.0, file_size_safe(cpath)),
                        )

        if not keep_model_cached:
            _clear_sapiens2_model_cache()
        seg_model = _load_sapiens2_model(model)
        try:
            preds_u8 = run_sapiens2_preds(
                seg_model,
                None if use_stream else image,
                infer_h=ih,
                infer_w=iw,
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
        masks, skin_masks, moved_masks = build_sapiens2_masks_from_preds(
            preds_u8,
            class_ids,
            skin_protect_ids=skin_protect_ids,
            anatomy_anchor_ids=anchor_ids,
            apparel_cc_filter=apparel_cc_filter,
            cc_touch_px=cc_touch_px,
            target_frames=b,
            out_size=out_size,
            return_skin_mask=True,
            return_apparel_moved=True,
        )
        status = "miss" if cpath is not None else "off"
        return io.NodeOutput(
            masks,
            skin_masks,
            moved_masks,
            ui=make_cache_ui(status, (time.perf_counter() - t0) * 1000.0, file_size_safe(cpath) if cpath else 0),
        )
