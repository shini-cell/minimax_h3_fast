"""Drop-in fast replacement for ComfyUI's MiniMaxH3ReferenceToVideo node.

Optimizations (all scoped to this node's execution, zero core file edits):
1. Trim reference video to target/17k+5 length before resizing; skip no-op resize;
   GPU bicubic antialias resize instead of single-threaded CPU PIL Lanczos.
2. Run Qwen3-VL clip encode before Video VAE encode so Video VAE stays resident in
   VRAM for downstream inpaint VAEEncode.
3. Qwen3-VL: batch all equal-size video blocks into one ViT forward (sharing pos/rot
   embeds and using batched SDPA with zero per-layer .tolist() GPU syncs), replace
   dense LM causal_mask with native is_causal=True SDPA, run ViT+LM in bfloat16,
   and unlock native NVFP4/INT8 matmuls (lifting both _full_precision_mm and
   CLIP's comfy_force_cast_weights on quantized layers).
4. MiniMaxH3VideoVAE: enable fused kitchen fp16_conv3d (fp16 accumulate + bias +
   residual; cuDNN benchmark disabled), optional untiled / 768px / 512px / 256px-batched encode
   with automatic OOM fallback, and pre-reserve VRAM so idle Qwen3-VL doesn't
   starve the VAE encoder.
5. Extra `ref_video_latent` output so inpaint workflows can reuse ref_video_0's VAE
   latent directly instead of running a duplicate VAEEncode (when canvas <= 768x1344).
"""

from collections import OrderedDict
import contextlib
import hashlib
import logging
import math
import numbers
import os
import subprocess
import tempfile
import threading
import time
import weakref

import numpy as np
import torch
import torch.nn.functional as F

import comfy.model_management
import comfy.model_prefetch
import comfy.ops
import comfy.quant_ops
import comfy.utils
import node_helpers
import nodes
from comfy_api.latest import io
from comfy_extras.nodes_minimax_h3 import (
    CANVAS_MULTIPLE,
    FPS,
    REF_IMAGE_SHORT_EDGE,
    _empty_av_latent,
    _encode_ref_audio,
    _resize,
    adapt_canvas,
)
from comfy.text_encoders.llama import apply_rope
from comfy.text_encoders.minimax import QWEN_IMAGE_MEAN, QWEN_IMAGE_STD
from comfy.text_encoders.qwen_vl import smart_resize

if __package__:
    from ._ffmpeg import (
        FfmpegFrameReader,
        check_interrupted,
        find_ffmpeg,
        is_probe_image,
        pad_17k5,
        probe_exact_frame_count,
        probe_video,
        read_exact_into,
    )
    from ._mask_cache import DEFAULT_MAX_CACHE_BYTES, get_cache_root, model_patches_key, register_global_clear_hook
else:
    from _ffmpeg import (
        FfmpegFrameReader,
        check_interrupted,
        find_ffmpeg,
        is_probe_image,
        pad_17k5,
        probe_exact_frame_count,
        probe_video,
        read_exact_into,
    )
    from _mask_cache import DEFAULT_MAX_CACHE_BYTES, get_cache_root, model_patches_key, register_global_clear_hook

logger = logging.getLogger("MiniMaxH3FastRef")

_MAX_VIT_BLOCKS = 8
_VAE_LATENT_CACHE_MAX = 4
_VAE_DISK_CACHE_MAX_BYTES = DEFAULT_MAX_CACHE_BYTES
_VAE_LATENT_CACHE_LOCK = threading.Lock()
_VAE_LATENT_CACHE: OrderedDict[tuple, tuple[object, torch.Tensor]] = OrderedDict()
_QWEN_VIT_CACHE_MAX_BYTES = 128 * 1024 * 1024
_QWEN_VIT_CACHE_LOCK = threading.Lock()
_QWEN_VIT_CACHE: OrderedDict[tuple, tuple[object, torch.Tensor, list[torch.Tensor], torch.Tensor, int]] = OrderedDict()
_QWEN_VIT_CACHE_BYTES = 0


def _vae_disk_cache_dir() -> str:
    return os.path.join(os.path.dirname(get_cache_root()), "minimax_vae_cache")


def _vae_model_disk_sig(vae) -> tuple[str, str, str, str] | None:
    patcher = getattr(vae, "patcher", None)
    init = getattr(patcher, "cached_patcher_init", None)
    ckpt = ""
    if isinstance(init, (tuple, list)) and len(init) >= 2 and isinstance(init[1], (tuple, list)) and init[1]:
        ckpt = os.path.basename(str(init[1][0]))
    if not ckpt:
        ckpt = os.path.basename(str(getattr(vae, "ckpt_name", "") or ""))
    if not ckpt:
        return None
    fsm = getattr(vae, "first_stage_model", None) or vae
    return (ckpt, type(fsm).__name__, str(getattr(vae, "vae_dtype", None)), model_patches_key(patcher))


def _vae_disk_cache_path(key: tuple, vae) -> str | None:
    if len(key) != 12:
        return None
    sig = _vae_model_disk_sig(vae)
    if sig is None:
        return None
    disk_key = (*key[:8], sig, key[9], key[11])
    digest = hashlib.sha256(repr(disk_key).encode()).hexdigest()
    return os.path.join(_vae_disk_cache_dir(), f"{digest}.safetensors")


def _prune_vae_disk_cache(cache_dir: str, max_bytes: int = _VAE_DISK_CACHE_MAX_BYTES) -> None:
    if not os.path.isdir(cache_dir):
        return
    entries: list[tuple[float, int, str]] = []
    total = 0
    for fname in os.listdir(cache_dir):
        if not fname.endswith(".safetensors"):
            continue
        fpath = os.path.join(cache_dir, fname)
        try:
            st = os.stat(fpath)
        except OSError:
            continue
        entries.append((st.st_mtime, int(st.st_size), fpath))
        total += int(st.st_size)
    if total <= max_bytes:
        return
    entries.sort(key=lambda x: x[0])
    for _, sz, fpath in entries:
        if total <= max_bytes:
            break
        try:
            os.remove(fpath)
            total -= sz
        except OSError:
            pass


def _vae_disk_cache_get(key: tuple, vae) -> torch.Tensor | None:
    path = _vae_disk_cache_path(key, vae)
    if path is None or not os.path.isfile(path):
        return None
    try:
        from safetensors import safe_open

        with safe_open(path, framework="pt", device="cpu") as f:
            if "latent" not in f.keys():
                raise ValueError("missing 'latent' tensor")
            t = f.get_tensor("latent").clone()
        try:
            os.utime(path, None)
        except OSError:
            pass
        return t
    except Exception:
        try:
            os.remove(path)
        except OSError:
            pass
        return None


def _vae_disk_cache_put(key: tuple, vae, latent_cpu: torch.Tensor) -> None:
    nbytes = int(latent_cpu.numel()) * int(latent_cpu.element_size())
    if nbytes <= 0 or nbytes > _VAE_DISK_CACHE_MAX_BYTES:
        return
    path = _vae_disk_cache_path(key, vae)
    if path is None:
        return
    cache_dir = os.path.dirname(path)
    tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        from safetensors.torch import save_file

        os.makedirs(cache_dir, exist_ok=True)
        save_file({"latent": latent_cpu.contiguous()}, tmp)
        os.replace(tmp, path)
        _prune_vae_disk_cache(cache_dir)
    except Exception as exc:
        logger.debug("[MiniMaxH3FastRef] VAE disk cache write skipped: %s", exc)
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except OSError:
            pass


def _clear_vae_latent_cache() -> None:
    with _VAE_LATENT_CACHE_LOCK:
        _VAE_LATENT_CACHE.clear()
    try:
        cache_dir = _vae_disk_cache_dir()
        if os.path.isdir(cache_dir):
            for fname in os.listdir(cache_dir):
                if fname.endswith(".safetensors"):
                    try:
                        os.remove(os.path.join(cache_dir, fname))
                    except OSError:
                        pass
    except Exception:
        pass


def _clear_qwen_vit_cache() -> None:
    global _QWEN_VIT_CACHE_BYTES
    with _QWEN_VIT_CACHE_LOCK:
        _QWEN_VIT_CACHE.clear()
        _QWEN_VIT_CACHE_BYTES = 0


register_global_clear_hook(_clear_vae_latent_cache)
register_global_clear_hook(_clear_qwen_vit_cache)


def _tensor_fingerprint(t: torch.Tensor, source_key: object = None) -> str:
    """Fast deterministic digest of tensor contents without copying multi-GB video frames."""
    h = hashlib.blake2b(digest_size=16)
    h.update(f"{tuple(t.shape)}|{t.dtype}".encode())
    if source_key is not None:
        h.update(f"|src:{source_key!r}".encode())
        return h.hexdigest()
    if t.numel() == 0:
        return h.hexdigest()
    view = t.detach()
    if view.ndim >= 1 and view.shape[0] > 8:
        n = view.shape[0]
        idxs = sorted({0, n - 1, *[round(i * (n - 1) / 7) for i in range(8)]})
        per_frame_budget = max(1, 65536 // len(idxs))
        for idx in idxs:
            flat = view[idx].reshape(-1)
            if flat.numel() > per_frame_budget:
                stride = max(1, flat.numel() // per_frame_budget)
                flat = flat[::stride]
            h.update(flat.contiguous().cpu().view(torch.uint8).numpy().tobytes())
        return h.hexdigest()
    flat = view.reshape(-1)
    if flat.numel() > 65536:
        stride = max(1, flat.numel() // 65536)
        flat = flat[::stride]
    h.update(flat.contiguous().cpu().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def _vae_model_token(vae):
    """Return (id, weakref_or_None) for the underlying VAE module."""
    fsm = getattr(vae, "first_stage_model", None)
    obj = fsm if fsm is not None else vae
    try:
        ref = weakref.ref(obj)
    except TypeError:
        ref = None
    return id(obj), ref


def _vae_cache_key(
    kind: str,
    data: torch.Tensor | dict,
    cw: int,
    ch: int,
    vae,
    vae_tiling: str,
    vae_fp16_accum: bool,
    *,
    source_key: object = None,
    fingerprint: str | None = None,
    resize_mode: str = "gpu_bicubic",
) -> tuple:
    obj_id, _ = _vae_model_token(vae)
    patcher = getattr(vae, "patcher", None)
    patches_uuid = getattr(patcher, "patches_uuid", None)
    if isinstance(data, dict):
        dshape = (int(data["n"]), int(data["vh"]), int(data["vw"]), 3)
        ddtype = "stream_u8"
        fp = fingerprint if fingerprint is not None else hashlib.blake2b(repr((dshape, source_key)).encode(), digest_size=16).hexdigest()
    else:
        dshape = tuple(data.shape)
        ddtype = str(data.dtype)
        fp = fingerprint if fingerprint is not None else _tensor_fingerprint(data, source_key=source_key)
    return (
        kind,
        int(cw),
        int(ch),
        dshape,
        ddtype,
        fp,
        str(vae_tiling),
        bool(vae_fp16_accum),
        obj_id,
        str(getattr(vae, "vae_dtype", None)),
        patches_uuid,
        str(resize_mode),
    )


def _vae_cache_get(key: tuple, vae) -> torch.Tensor | None:
    with _VAE_LATENT_CACHE_LOCK:
        entry = _VAE_LATENT_CACHE.get(key)
        if entry is not None:
            ref, cached = entry
            if ref is not None:
                cur = getattr(vae, "first_stage_model", None) or vae
                if ref() is not cur:
                    _VAE_LATENT_CACHE.pop(key, None)
                else:
                    _VAE_LATENT_CACHE.move_to_end(key)
                    return cached.clone()
            else:
                _VAE_LATENT_CACHE.move_to_end(key)
                return cached.clone()
    disk_t = _vae_disk_cache_get(key, vae)
    if disk_t is None:
        return None
    _, ref = _vae_model_token(vae)
    with _VAE_LATENT_CACHE_LOCK:
        _VAE_LATENT_CACHE[key] = (ref, disk_t)
        _VAE_LATENT_CACHE.move_to_end(key)
        while len(_VAE_LATENT_CACHE) > _VAE_LATENT_CACHE_MAX:
            _VAE_LATENT_CACHE.popitem(last=False)
    return disk_t.clone()


def _vae_cache_put(key: tuple, vae, latent: torch.Tensor) -> None:
    if not isinstance(latent, torch.Tensor):
        return
    _, ref = _vae_model_token(vae)
    cached = latent.detach().cpu().clone()
    with _VAE_LATENT_CACHE_LOCK:
        dead_keys = [k for k, (r, _) in _VAE_LATENT_CACHE.items() if r is not None and r() is None]
        for dk in dead_keys:
            _VAE_LATENT_CACHE.pop(dk, None)
        _VAE_LATENT_CACHE[key] = (ref, cached)
        _VAE_LATENT_CACHE.move_to_end(key)
        while len(_VAE_LATENT_CACHE) > _VAE_LATENT_CACHE_MAX:
            _VAE_LATENT_CACHE.popitem(last=False)
    _vae_disk_cache_put(key, vae, cached)


def _visual_model_token(visual):
    try:
        ref = weakref.ref(visual)
    except TypeError:
        ref = None
    return id(visual), ref


def _tensor_nbytes(t: torch.Tensor) -> int:
    return int(t.numel()) * int(t.element_size())


def _qwen_vit_cache_key(
    visual,
    patcher,
    qwen_precision: str,
    target_dtype: torch.dtype,
    kind: str,
    data: torch.Tensor,
    grid: torch.Tensor,
) -> tuple:
    obj_id, _ = _visual_model_token(visual)
    fp = _tensor_fingerprint(data, source_key=getattr(data, "_minimax_source_key", None))
    grid_tuple = tuple(int(v) for v in grid.reshape(-1).tolist())
    return (
        obj_id,
        model_patches_key(patcher),
        str(qwen_precision),
        str(target_dtype),
        kind,
        fp,
        grid_tuple,
    )


def _cpu_tight(t: torch.Tensor, dtype: torch.dtype | None = None) -> torch.Tensor:
    c = t.detach().to(device="cpu", dtype=dtype).contiguous() if dtype is not None else t.detach().cpu().contiguous()
    if c.untyped_storage().nbytes() > _tensor_nbytes(c):
        c = c.clone()
    return c


def _qwen_vit_cache_get(
    key: tuple,
    visual,
    device,
    target_dtype: torch.dtype,
) -> tuple[torch.Tensor, list[torch.Tensor], torch.Tensor] | None:
    global _QWEN_VIT_CACHE_BYTES
    with _QWEN_VIT_CACHE_LOCK:
        entry = _QWEN_VIT_CACHE.get(key)
        if entry is None:
            return None
        ref, merged_cpu, ds_cpu, grid_cpu, nbytes = entry
        if ref is not None and ref() is not visual:
            _QWEN_VIT_CACHE.pop(key, None)
            _QWEN_VIT_CACHE_BYTES = max(0, _QWEN_VIT_CACHE_BYTES - nbytes)
            return None
        _QWEN_VIT_CACHE.move_to_end(key)
    dev_t = torch.device(device)
    same_cpu = dev_t.type == "cpu" and merged_cpu.dtype == target_dtype
    return (
        merged_cpu.clone() if same_cpu else merged_cpu.to(device=dev_t, dtype=target_dtype),
        [d.clone() if (dev_t.type == "cpu" and d.dtype == target_dtype) else d.to(device=dev_t, dtype=target_dtype) for d in ds_cpu],
        grid_cpu.clone(),
    )


def _qwen_vit_cache_put(
    key: tuple,
    visual,
    merged: torch.Tensor,
    deepstack: list[torch.Tensor] | tuple[torch.Tensor, ...] | None,
    grid: torch.Tensor,
    target_dtype: torch.dtype,
) -> None:
    global _QWEN_VIT_CACHE_BYTES
    if not isinstance(merged, torch.Tensor) or not isinstance(grid, torch.Tensor):
        return
    merged_cpu = _cpu_tight(merged, target_dtype)
    ds_cpu = [_cpu_tight(d, target_dtype) for d in (deepstack or ())]
    grid_cpu = _cpu_tight(grid)
    nbytes = _tensor_nbytes(merged_cpu) + sum(_tensor_nbytes(d) for d in ds_cpu) + _tensor_nbytes(grid_cpu)
    if nbytes > _QWEN_VIT_CACHE_MAX_BYTES:
        return
    _, ref = _visual_model_token(visual)
    with _QWEN_VIT_CACHE_LOCK:
        dead_keys = [k for k, v in _QWEN_VIT_CACHE.items() if v[0] is not None and v[0]() is None]
        for dk in dead_keys:
            dead_entry = _QWEN_VIT_CACHE.pop(dk, None)
            if dead_entry is not None:
                _QWEN_VIT_CACHE_BYTES = max(0, _QWEN_VIT_CACHE_BYTES - dead_entry[4])
        old = _QWEN_VIT_CACHE.pop(key, None)
        if old is not None:
            _QWEN_VIT_CACHE_BYTES = max(0, _QWEN_VIT_CACHE_BYTES - old[4])
        while _QWEN_VIT_CACHE and _QWEN_VIT_CACHE_BYTES + nbytes > _QWEN_VIT_CACHE_MAX_BYTES:
            _, evicted = _QWEN_VIT_CACHE.popitem(last=False)
            _QWEN_VIT_CACHE_BYTES = max(0, _QWEN_VIT_CACHE_BYTES - evicted[4])
        _QWEN_VIT_CACHE[key] = (ref, merged_cpu, ds_cpu, grid_cpu, nbytes)
        _QWEN_VIT_CACHE_BYTES += nbytes


def _cuda_sync(device=None):
    if torch.cuda.is_available() and (device is None or torch.device(device).type == "cuda"):
        torch.cuda.synchronize(device)


def _progress_tick(stats, value):
    pbar = stats.get("pbar") if isinstance(stats, dict) else None
    if pbar is not None:
        pbar.update_absolute(max(0, min(100, int(round(value)))), total=100)


def _resize_fast(image, width, height, mode="gpu_bicubic", chunk_size=64):
    """[B, H, W, C] -> [B, height, width, 3]; no-op when size already matches."""
    if image.shape[2] == width and image.shape[1] == height:
        return image[..., :3]
    if mode == "cpu_lanczos":
        return _resize(image, width, height, "disabled")

    src = image[..., :3]
    orig_device = src.device
    device = comfy.model_management.get_torch_device()
    n = src.shape[0]
    if n <= chunk_size:
        x = src.to(device=device, dtype=torch.float32).movedim(-1, 1)
        x = F.interpolate(x, size=(height, width), mode="bicubic", align_corners=False, antialias=True)
        return x.clamp_(0.0, 1.0).movedim(1, -1).to(device=orig_device, dtype=src.dtype)

    out = torch.empty((n, height, width, 3), dtype=src.dtype, device=orig_device)
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        x = src[start:end].to(device=device, dtype=torch.float32).movedim(-1, 1)
        x = F.interpolate(x, size=(height, width), mode="bicubic", align_corners=False, antialias=True)
        out[start:end] = x.clamp_(0.0, 1.0).movedim(1, -1).to(device=orig_device, dtype=src.dtype)
    return out


def _fast_process_video_block(frames, patch_size=16, temporal_patch_size=2, merge_size=2,
                              min_pixels=3136, max_pixels=12845056):
    """[2, H, W, C] -> (flatten_patches, grid_thw); skips no-op F.interpolate."""
    _, height, width, _ = frames.shape
    imgs = frames[..., :3].permute(0, 3, 1, 2)
    h_bar, w_bar = smart_resize(height, width, patch_size * merge_size, min_pixels, max_pixels)
    if height != h_bar or width != w_bar:
        imgs = F.interpolate(imgs, size=(h_bar, w_bar), mode="bilinear", align_corners=False)

    mean = torch.tensor(QWEN_IMAGE_MEAN, device=imgs.device, dtype=imgs.dtype).view(1, 3, 1, 1)
    std = torch.tensor(QWEN_IMAGE_STD, device=imgs.device, dtype=imgs.dtype).view(1, 3, 1, 1)
    imgs = (imgs - mean) / std

    grid_h = h_bar // patch_size
    grid_w = w_bar // patch_size
    patches = imgs.reshape(
        1, temporal_patch_size, 3, grid_h // merge_size, merge_size,
        patch_size, grid_w // merge_size, merge_size, patch_size,
    )
    patches = patches.permute(0, 3, 6, 4, 7, 2, 1, 5, 8)
    flatten = patches.reshape(grid_h * grid_w, 3 * temporal_patch_size * patch_size * patch_size)
    grid_thw = torch.tensor([[1, grid_h, grid_w]], device=frames.device, dtype=torch.long)
    return flatten, grid_thw


def _fast_vision_forward(visual, x, grid_thw, equal_blocks, use_prefetch=False, progress_fn=None):
    """Batched Qwen3VLVisionModel forward: shared pos/rot embeds + batched SDPA (no .tolist() syncs)."""
    x = visual.patch_embed(x)
    if equal_blocks > 1:
        pos_one = visual.fast_pos_embed_interpolate(grid_thw[:1]).to(device=x.device, dtype=x.dtype)
        pos_embeds = pos_one.repeat(equal_blocks, 1)
        rot_one = visual.rot_pos_emb(grid_thw[:1]).to(device=x.device)
        rotary_pos_emb = rot_one.repeat(equal_blocks, 1)
    else:
        pos_embeds = visual.fast_pos_embed_interpolate(grid_thw).to(device=x.device, dtype=x.dtype)
        rotary_pos_emb = visual.rot_pos_emb(grid_thw).to(device=x.device)

    x = x + pos_embeds
    seq_len = x.shape[0]
    x = x.reshape(seq_len, -1)
    rotary_pos_emb = rotary_pos_emb.reshape(seq_len, -1)
    emb = torch.cat((rotary_pos_emb, rotary_pos_emb), dim=-1)
    cos = emb.cos().unsqueeze(-2)
    sin = emb.sin().unsqueeze(-2)
    sin_half = sin.shape[-1] // 2
    position_embeddings = (cos, sin[..., :sin_half], -sin[..., sin_half:])

    block_len = seq_len // equal_blocks
    deepstack_features = []
    n_blocks = max(1, len(visual.blocks))
    prefetch_queue = comfy.model_prefetch.make_prefetch_queue(
        list(visual.blocks), x.device, {"prefetch_dynamic_vbars": use_prefetch}
    )
    try:
        for layer_num, blk in enumerate(visual.blocks):
            def core():
                nonlocal x
                attn = blk.attn
                h = blk.norm1(x)
                q, k, v = attn.qkv(h).reshape(seq_len, 3, attn.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
                q, k = apply_rope(q, k, position_embeddings)
                q = q.view(equal_blocks, block_len, attn.num_heads, attn.head_dim).transpose(1, 2)
                k = k.view(equal_blocks, block_len, attn.num_heads, attn.head_dim).transpose(1, 2)
                v = v.view(equal_blocks, block_len, attn.num_heads, attn.head_dim).transpose(1, 2)
                attn_out = comfy.ops.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
                attn_out = attn_out.transpose(1, 2).reshape(seq_len, -1)
                x = x + attn.proj(attn_out)
                x = x + blk.mlp(blk.norm2(x))

            comfy.model_prefetch.prefetch_queue_pop(
                prefetch_queue, x.device, blk, x.dtype, core=core, enable_graph=False, malloc_scope="block"
            )
            if visual.deepstack_merger_list is not None and layer_num in visual.deepstack_visual_indexes:
                deepstack_features.append(visual.deepstack_merger_list[visual.deepstack_visual_indexes.index(layer_num)](x))
            if progress_fn is not None:
                progress_fn(layer_num + 1, n_blocks)
        comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, x.device, None, malloc_scope="block")
    except BaseException:
        if prefetch_queue is not None:
            comfy.model_prefetch.cleanup_prefetch_queues()
        raise
    merged = visual.merger(x)
    if visual.deepstack_merger_list is not None:
        return merged, deepstack_features
    return merged


def _causal_sdpa_attention(q, k, v, heads, mask=None, attn_precision=None,
                           skip_reshape=False, skip_output_reshape=False, **kwargs):
    """SDPA wrapper that passes is_causal=True when mask is None (enables FlashAttention causal skip)."""
    if skip_reshape:
        b, _, _, dim_head = q.shape
    else:
        b, _, dim_head = q.shape
        dim_head //= heads
        q = q.view(b, -1, heads, dim_head).transpose(1, 2)
        k = k.view(b, -1, k.shape[-1] // dim_head, dim_head).transpose(1, 2)
        v = v.view(b, -1, v.shape[-1] // dim_head, dim_head).transpose(1, 2)

    sdpa_extra = {k_: v_ for k_, v_ in kwargs.items() if k_ in ("scale", "enable_gqa")}
    out = comfy.ops.scaled_dot_product_attention(
        q, k, v, attn_mask=mask, dropout_p=0.0, is_causal=(mask is None), **sdpa_extra
    )
    if not skip_output_reshape:
        out = out.transpose(1, 2).reshape(b, -1, heads * dim_head)
    return out


def _make_fast_process_tokens(target_dtype, use_prefetch, stats, *, patcher=None, qwen_precision=""):
    """Drop-in replacement for SDClipModel.process_tokens with batched ViT + single-cat assembly."""
    def fast_process_tokens(self, tokens, device):
        t_start = time.perf_counter()
        stats.setdefault("vit_cache_hits", 0)
        stats.setdefault("vit_cache_total", 0)
        end_token = self.special_tokens.get("end", None)
        pad_token = self.special_tokens.get("pad", -1)
        cmp_token = pad_token if end_token is None else end_token

        embeds_out = []
        attention_masks = []
        num_tokens = []
        embeds_info = []

        for x in tokens:
            check_interrupted()
            attention_mask = []
            tokens_temp = []
            other_embeds = []
            eos = False
            index = 0
            left_pad = False
            for y in x:
                if isinstance(y, numbers.Integral):
                    token = int(y)
                    if index == 0 and token == pad_token:
                        left_pad = True
                    if eos or (left_pad and token == pad_token):
                        attention_mask.append(0)
                    else:
                        attention_mask.append(1)
                        left_pad = False
                    tokens_temp.append(token)
                    if not eos and token == cmp_token and not left_pad:
                        if end_token is None:
                            attention_mask[-1] = 0
                        eos = True
                else:
                    other_embeds.append((index, y))
                index += 1

            tokens_embed = torch.tensor([tokens_temp], device=device, dtype=torch.long)
            tokens_embed = self.transformer.get_input_embeddings()(tokens_embed, out_dtype=target_dtype)

            # Batch all equal-resolution minimax_video_block embeds into one ViT forward per shape group.
            precomputed = {}
            visual = getattr(self.transformer, "visual", None)
            vit_pct = stats.get("vit_pct", 0)
            vit_calls = 0
            vit_done = 0
            if visual is not None and hasattr(visual, "fast_pos_embed_interpolate"):
                shape_groups = {}
                seen_in_batch: dict[tuple, list[int]] = {}
                ungrouped_imgs = 0
                for pos_i, (_, raw_emb) in enumerate(other_embeds):
                    if isinstance(raw_emb, dict) and raw_emb.get("type") == "image":
                        if raw_emb.get("minimax_video_block", False):
                            raw_data = raw_emb["data"]
                            flatten, grid = _fast_process_video_block(raw_data)
                            ckey = None
                            if torch.is_tensor(raw_data):
                                ckey = _qwen_vit_cache_key(
                                    visual, patcher, qwen_precision, target_dtype, "video_block", raw_data, grid
                                )
                                stats["vit_cache_total"] += 1
                                hit = _qwen_vit_cache_get(ckey, visual, device, target_dtype)
                                if hit is not None:
                                    stats["vit_cache_hits"] += 1
                                    merged_h, ds_h, grid_h = hit
                                    precomputed[pos_i] = (merged_h, {"grid": grid_h, "deepstack": ds_h})
                                    continue
                                if ckey in seen_in_batch:
                                    seen_in_batch[ckey].append(pos_i)
                                    stats["vit_cache_hits"] += 1
                                    continue
                                seen_in_batch[ckey] = [pos_i]
                            key = tuple(grid[0].tolist())
                            shape_groups.setdefault(key, []).append((pos_i, flatten, grid, ckey))
                        else:
                            ungrouped_imgs += 1
                vit_calls = (
                    sum(math.ceil(len(g) / _MAX_VIT_BLOCKS) for g in shape_groups.values()) + ungrouped_imgs
                )

                def _vit_progress(step, total):
                    if vit_calls <= 0 or vit_pct <= 0:
                        return
                    frac = (vit_done + step / max(1, total)) / vit_calls
                    _progress_tick(stats, vit_pct * frac)

                for (_, gh, gw), group in shape_groups.items():
                    for g_start in range(0, len(group), _MAX_VIT_BLOCKS):
                        check_interrupted()
                        sub = group[g_start : g_start + _MAX_VIT_BLOCKS]
                        n_blocks = len(sub)
                        cat_flatten = torch.cat([g[1] for g in sub], dim=0).to(device=device, dtype=target_dtype)
                        cat_grid = torch.cat([g[2] for g in sub], dim=0)
                        merged, deepstack = _fast_vision_forward(
                            visual, cat_flatten, cat_grid, equal_blocks=n_blocks, use_prefetch=use_prefetch,
                            progress_fn=_vit_progress if vit_pct > 0 else None,
                        )
                        vit_done += 1
                        merged_chunks = merged.chunk(n_blocks, dim=0)
                        ds_chunks = [ds.chunk(n_blocks, dim=0) for ds in deepstack] if deepstack else []
                        for idx_in_group, (pos_i, _, single_grid, ckey) in enumerate(sub):
                            ds_i = [c[idx_in_group] for c in ds_chunks]
                            if ckey is not None:
                                _qwen_vit_cache_put(ckey, visual, merged_chunks[idx_in_group], ds_i, single_grid, target_dtype)
                                for dup_pos in seen_in_batch.get(ckey, (pos_i,)):
                                    precomputed[dup_pos] = (merged_chunks[idx_in_group], {"grid": single_grid, "deepstack": ds_i})
                            else:
                                precomputed[pos_i] = (merged_chunks[idx_in_group], {"grid": single_grid, "deepstack": ds_i})

            # Assemble tokens_embed in a single torch.cat (bit-exact indices with stock SDClipModel).
            embed_parts = []
            mask_parts = []
            prev_tok_pos = 0
            cur_out_len = 0
            pad_extra = 0
            embeds_info = []
            hidden_dim = tokens_embed.shape[-1]

            for pos_i, (orig_idx, raw_emb) in enumerate(other_embeds):
                tok_split = orig_idx - pos_i
                if tok_split > prev_tok_pos:
                    embed_parts.append(tokens_embed[:, prev_tok_pos:tok_split])
                    mask_parts.extend(attention_mask[prev_tok_pos:tok_split])
                    cur_out_len += tok_split - prev_tok_pos
                    prev_tok_pos = tok_split

                emb = raw_emb
                if torch.is_tensor(emb):
                    emb = {"type": "embedding", "data": emb}

                extra = None
                emb_type = emb.get("type", None)
                if pos_i in precomputed:
                    emb, extra = precomputed[pos_i]
                elif emb_type == "embedding":
                    emb = emb.get("data", None)
                elif hasattr(self.transformer, "preprocess_embed"):
                    if emb_type == "image" and visual is not None and hasattr(visual, "fast_pos_embed_interpolate"):
                        raw_data = emb["data"]
                        image, grid = comfy.text_encoders.qwen_vl.process_qwen2vl_images(
                            raw_data, patch_size=16, image_mean=[0.5, 0.5, 0.5], image_std=[0.5, 0.5, 0.5]
                        )
                        ckey = None
                        hit = None
                        if torch.is_tensor(raw_data):
                            ckey = _qwen_vit_cache_key(
                                visual, patcher, qwen_precision, target_dtype, "ref_image", raw_data, grid
                            )
                            stats["vit_cache_total"] += 1
                            hit = _qwen_vit_cache_get(ckey, visual, device, target_dtype)
                        if hit is not None:
                            stats["vit_cache_hits"] += 1
                            merged, deepstack, grid = hit
                        else:
                            merged, deepstack = _fast_vision_forward(
                                visual, image.to(device=device, dtype=target_dtype), grid, equal_blocks=1, use_prefetch=use_prefetch,
                                progress_fn=_vit_progress if vit_pct > 0 else None,
                            )
                            if ckey is not None:
                                _qwen_vit_cache_put(ckey, visual, merged, deepstack, grid, target_dtype)
                        vit_done += 1
                        emb, extra = merged, {"grid": grid, "deepstack": deepstack}
                    else:
                        emb, extra = self.transformer.preprocess_embed(emb, device=device)
                else:
                    emb = None

                if emb is None:
                    continue

                emb = emb.view(1, -1, emb.shape[-1]).to(device=device, dtype=target_dtype)
                emb_shape = emb.shape[1]
                if emb.shape[-1] == hidden_dim:
                    embeds_info.append({"type": emb_type, "index": cur_out_len, "size": emb_shape, "extra": extra})
                    embed_parts.append(emb)
                    mask_parts.extend([1] * emb_shape)
                    cur_out_len += emb_shape
                else:
                    pad_extra += emb_shape
                    logger.warning("Shape mismatch applying embedding: %d != %d", emb.shape[-1], hidden_dim)

            if prev_tok_pos < tokens_embed.shape[1]:
                embed_parts.append(tokens_embed[:, prev_tok_pos:])
                mask_parts.extend(attention_mask[prev_tok_pos:])

            if pad_extra > 0:
                padd_embed = self.transformer.get_input_embeddings()(
                    torch.tensor([[self.special_tokens["pad"]] * pad_extra], device=device, dtype=torch.long),
                    out_dtype=target_dtype,
                )
                embed_parts.append(padd_embed)
                mask_parts.extend([0] * pad_extra)

            assembled = torch.cat(embed_parts, dim=1) if len(embed_parts) > 1 else (embed_parts[0] if embed_parts else tokens_embed)
            embeds_out.append(assembled)
            attention_masks.append(mask_parts)
            num_tokens.append(sum(mask_parts))

        _cuda_sync(device)
        if vit_calls > 0 and vit_pct > 0:
            stats["vit_end"] = vit_pct
            _progress_tick(stats, vit_pct)
        else:
            stats["vit_end"] = 0
        stats["vit"] += time.perf_counter() - t_start
        return torch.cat(embeds_out), torch.tensor(attention_masks, device=device, dtype=torch.long), num_tokens, embeds_info

    return fast_process_tokens


def _make_fast_llama_forward(orig_forward, use_prefetch, stats):
    """Avoid allocating dense [L, L] causal_mask when attention_mask is None & past_key_values is None,
    and enable per-layer VBAR prefetch batching on dynamic patchers.
    """
    def fast_llama_forward(self, x, attention_mask=None, embeds=None, num_tokens=None,
                           intermediate_output=None, final_layer_norm_intermediate=True,
                           dtype=None, position_ids=None, embeds_info=[], past_key_values=None,
                           input_ids=None, deepstack_embeds=None, visual_pos_masks=None,
                           decode_buffers=None, freqs_cis=None):
        if attention_mask is not None or past_key_values is not None or decode_buffers is not None:
            return orig_forward(
                x, attention_mask=attention_mask, embeds=embeds, num_tokens=num_tokens,
                intermediate_output=intermediate_output,
                final_layer_norm_intermediate=final_layer_norm_intermediate,
                dtype=dtype, position_ids=position_ids, embeds_info=embeds_info,
                past_key_values=past_key_values, input_ids=input_ids,
                deepstack_embeds=deepstack_embeds, visual_pos_masks=visual_pos_masks,
                decode_buffers=decode_buffers, freqs_cis=freqs_cis,
            )

        t_start = time.perf_counter()
        x = embeds if embeds is not None else self.embed_tokens(x, out_dtype=dtype)
        seq_len = x.shape[1]
        stats["seq_len"] = seq_len
        if freqs_cis is None:
            if position_ids is None:
                position_ids = torch.arange(0, seq_len, device=x.device).unsqueeze(0)
            freqs_cis = self.compute_freqs_cis(position_ids, x.device)

        intermediate = None
        all_intermediate = None
        only_layers = None
        if intermediate_output is not None:
            if isinstance(intermediate_output, list):
                all_intermediate = []
                only_layers = set(intermediate_output)
            elif intermediate_output == "all":
                all_intermediate = []
                intermediate_output = None
            elif intermediate_output < 0:
                intermediate_output = len(self.layers) + intermediate_output

        vit_end = stats.get("vit_end", 0)
        clip_pct = stats.get("clip_pct", 100)
        n_layers = max(1, len(self.layers))
        prefetch_queue = comfy.model_prefetch.make_prefetch_queue(
            list(self.layers), x.device, {"prefetch_dynamic_vbars": use_prefetch}
        )
        try:
            for i, layer in enumerate(self.layers):
                if all_intermediate is not None and (only_layers is None or i in only_layers):
                    all_intermediate.append(x.unsqueeze(1).clone())

                def core():
                    nonlocal x
                    x, _ = layer(
                        x=x,
                        attention_mask=None,
                        freqs_cis=freqs_cis,
                        optimized_attention=_causal_sdpa_attention,
                        past_key_value=None,
                    )

                comfy.model_prefetch.prefetch_queue_pop(
                    prefetch_queue, x.device, layer, x.dtype, core=core, enable_graph=False, malloc_scope="block"
                )
                if deepstack_embeds is not None and i < len(deepstack_embeds):
                    x[visual_pos_masks] = x[visual_pos_masks] + deepstack_embeds[i].to(x)
                if i == intermediate_output:
                    intermediate = x.clone()
                _progress_tick(stats, vit_end + (clip_pct - vit_end) * (i + 1) / n_layers)

            comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, x.device, None, malloc_scope="block")
        except BaseException:
            if prefetch_queue is not None:
                comfy.model_prefetch.cleanup_prefetch_queues()
            raise

        if only_layers is not None and len(self.layers) in only_layers:
            all_intermediate.append(x.unsqueeze(1).clone())
        if self.norm is not None:
            x = self.norm(x)
        if all_intermediate is not None and only_layers is None:
            all_intermediate.append(x.unsqueeze(1).clone())
        if all_intermediate is not None:
            intermediate = torch.cat(all_intermediate, dim=1)
        if intermediate is not None and final_layer_norm_intermediate and self.norm is not None:
            intermediate = self.norm(intermediate)

        _cuda_sync(x.device)
        stats["lm"] += time.perf_counter() - t_start
        return x, intermediate

    return fast_llama_forward


def _inspect_clip_residency(clip, lm):
    """Read-only telemetry of Qwen3-VL dynamic VBAR / RAM pin / file-slice residency."""
    patcher = getattr(clip, "patcher", None)
    if patcher is None:
        return {
            "dyn": False, "fd": None, "patches": 0,
            "vbar_tot": 0, "vbar_sig": 0, "pin_cnt": 0,
            "fslice": 0, "gpu_cnt": 0, "ram_gb": 0.0, "vram_gb": 0.0,
        }
    is_dyn = bool(getattr(patcher, "is_dynamic", lambda: False)())
    fast_disk = None
    if is_dyn:
        dyn_pins = getattr(patcher.model, "dynamic_pins", {})
        ps = dyn_pins.get(patcher.load_device)
        if ps is not None:
            fast_disk = ps.get("fast_disk")
    patches = len(getattr(patcher, "patches", {}) or {})
    vbar_tot = vbar_sig = pin_cnt = fslice = gpu_cnt = 0
    if lm is not None and hasattr(lm, "layers"):
        for m in lm.layers.modules():
            w = getattr(m, "weight", None)
            if w is None:
                continue
            if hasattr(m, "_v"):
                vbar_tot += 1
                if getattr(m, "_v_signature", None) is not None:
                    vbar_sig += 1
                pins = m.__dict__.get("_pins") or {}
                if any("pin" in v for v in pins.values() if isinstance(v, dict)):
                    pin_cnt += 1
            elif getattr(w, "device", None) is not None and w.device.type == "cuda":
                gpu_cnt += 1
            raw = w._qdata if isinstance(w, comfy.quant_ops.QuantizedTensor) else w
            try:
                if getattr(raw.untyped_storage(), "_comfy_tensor_file_slice", None) is not None:
                    fslice += 1
            except Exception:
                pass
    ram_gb = patcher.loaded_ram_size() / (2 ** 30) if is_dyn and hasattr(patcher, "loaded_ram_size") else 0.0
    vram_gb = patcher.loaded_size() / (2 ** 30) if hasattr(patcher, "loaded_size") else 0.0
    return {
        "dyn": is_dyn, "fd": fast_disk, "patches": patches,
        "vbar_tot": vbar_tot, "vbar_sig": vbar_sig, "pin_cnt": pin_cnt,
        "fslice": fslice, "gpu_cnt": gpu_cnt, "ram_gb": ram_gb, "vram_gb": vram_gb,
    }


def _save_instance_attr(obj, name):
    """Save an attribute only if it lives in obj.__dict__ (avoids storing bound-method cycles on restore)."""
    if obj is not None and name in obj.__dict__:
        return (True, obj.__dict__[name])
    return (False, None)


def _restore_instance_attr(obj, name, saved):
    if obj is None:
        return
    had, val = saved
    if had:
        setattr(obj, name, val)
    else:
        obj.__dict__.pop(name, None)


def _find_inner_clips(clip):
    """Find inner CLIP objects captured by wrappers like h3_windows.recording_clip."""
    inner_clips = []
    seen = {id(clip)}
    stack = [clip]
    while stack:
        cur = stack.pop()
        fn = getattr(cur, "encode_from_tokens_scheduled", None)
        for cell in getattr(fn, "__closure__", None) or ():
            try:
                obj = cell.cell_contents
            except ValueError:
                continue
            if id(obj) not in seen and hasattr(obj, "load_model") and hasattr(obj, "patcher"):
                seen.add(id(obj))
                inner_clips.append(obj)
                stack.append(obj)
    return inner_clips


class _FastClipProxy:
    """Re-enters _fast_clip_context when h3_windows re-encodes prompts per window/tile."""

    def __init__(self, clip_obj, qwen_precision):
        self._clip = clip_obj
        self._qwen_precision = qwen_precision

    def encode_from_tokens_scheduled(self, tokens, *args, **kwargs):
        with _fast_clip_context(self._clip, tokens, self._qwen_precision, {}):
            return self._clip.encode_from_tokens_scheduled(tokens, *args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._clip, name)


@contextlib.contextmanager
def _fast_clip_context(clip, tokens, qwen_precision, stats):
    """Load CLIP first, then unlock native quantized matmuls (lifting CLIP's comfy_force_cast_weights),
    BF16 activations, batched ViT, and causal SDPA. Restores all state in finally without leaving
    bound-method reference cycles on model instances.
    """
    stats.setdefault("vit", 0.0)
    stats.setdefault("lm", 0.0)
    inner_clips = _find_inner_clips(clip)
    target_clip = clip if (hasattr(clip, "patcher") and hasattr(clip, "cond_stage_model")) else (
        inner_clips[0] if inner_clips else clip
    )
    patcher = getattr(target_clip, "patcher", None)
    csm = getattr(target_clip, "cond_stage_model", None)

    t0 = time.perf_counter()
    if hasattr(clip, "load_model"):
        clip.load_model(tokens)
    elif inner_clips:
        inner_clips[0].load_model(tokens)

    if patcher is None or csm is None:
        stats["clip_load"] = time.perf_counter() - t0
        yield
        return

    device = patcher.load_device
    _cuda_sync(device)
    stats["clip_load"] = time.perf_counter() - t0

    clip_attr = getattr(csm, "clip", None)
    inner = getattr(csm, clip_attr, None) if clip_attr else None
    transformer = getattr(inner, "transformer", None)
    lm = getattr(transformer, "model", None)

    pre = _inspect_clip_residency(target_clip, lm)
    # Keep prefetch_dynamic_vbars=False: ComfyUI's prefetch_queue_pop only batches within
    # the current layer (no L_{i+1} lookahead) and can regress cold disk/pin loading.
    use_prefetch = False
    stats["clip_pre"] = pre

    use_bf16 = qwen_precision in ("bf16_quant", "bf16_force_nvfp4", "bf16") and comfy.model_management.should_use_bf16(device)
    target_dtype = torch.bfloat16 if use_bf16 else torch.float32

    clips_to_stub = ([clip] if hasattr(clip, "load_model") else []) + inner_clips
    saved_loads = [(c, _save_instance_attr(c, "load_model")) for c in clips_to_stub]
    saved_process = _save_instance_attr(inner, "process_tokens")
    saved_llama_fwd = _save_instance_attr(lm, "forward")
    has_process = inner is not None and hasattr(inner, "process_tokens")
    orig_llama_fwd = getattr(lm, "forward", None) if lm is not None else None

    # Lift both _full_precision_mm and comfy_force_cast_weights on eligible quantized layers;
    # CLIP.__init__ sets force_cast_weights=True which otherwise blocks ops.py:1637 _use_quantized.
    # Note: qwen3vl_32b_minimax_h3_nvfp4_awq ships with full_precision_matrix_mult=True on all 350
    # linear layers (weight-only storage). 'bf16_force_nvfp4' overrides that on Blackwell (SM>=10)
    # using dynamic activation quantization.
    saved_quant_flags = []
    if qwen_precision in ("bf16_quant", "bf16_force_nvfp4") and use_bf16:
        disabled = comfy.ops.get_disabled_quant_formats(device)
        force_override = qwen_precision == "bf16_force_nvfp4"
        for m in csm.modules():
            if not isinstance(m, comfy.ops.MixedPrecisionOp):
                continue
            if not isinstance(getattr(m, "weight", None), comfy.quant_ops.QuantizedTensor):
                continue
            eligible = m.can_use_quantized_matmul(disabled)
            if not eligible and force_override:
                eligible = (
                    m.quant_format in comfy.quant_ops.QUANT_ALGOS
                    and m.quant_format not in m._disabled_formats
                    and m.quant_format not in disabled
                )
            if eligible:
                saved_quant_flags.append((m, m._full_precision_mm, getattr(m, "comfy_force_cast_weights", False)))
                m._full_precision_mm = False
                m.comfy_force_cast_weights = False
    stats["quant_layers"] = len(saved_quant_flags)

    try:
        # Avoid re-running load_model inside encode_from_tokens_scheduled (which would reset comfy_force_cast_weights).
        for c in clips_to_stub:
            c_patcher = getattr(c, "patcher", patcher)
            c.load_model = lambda _tokens={}, _p=c_patcher: _p
        if has_process:
            inner.process_tokens = _make_fast_process_tokens(
                target_dtype, use_prefetch, stats, patcher=patcher, qwen_precision=qwen_precision
            ).__get__(inner, type(inner))
        if lm is not None and orig_llama_fwd is not None:
            lm.forward = _make_fast_llama_forward(orig_llama_fwd, use_prefetch, stats).__get__(lm, type(lm))
        yield
        stats["clip_post"] = _inspect_clip_residency(target_clip, lm)
    finally:
        for c, saved_load in saved_loads:
            _restore_instance_attr(c, "load_model", saved_load)
        _restore_instance_attr(inner, "process_tokens", saved_process)
        _restore_instance_attr(lm, "forward", saved_llama_fwd)
        orig_llama_fwd = None
        for m, prev_fpmm, prev_fcw in saved_quant_flags:
            m._full_precision_mm = prev_fpmm
            m.comfy_force_cast_weights = prev_fcw


def _make_fast_adaptive_encode(vae_tiling, max_batch, stats):
    """Fast MiniMaxH3VideoVAE._adaptive_encode:
    - 'off': untiled full-clip encode (1.0x pixels vs 1.78x at 256px tiles), OOM falls back to tiled_768 -> tiled_512 -> tiled_256
    - 'tiled_768': 768x768 tiles (batched), OOM falls back to tiled_512 -> tiled_256
    - 'tiled_512': 512x512 tiles (batched), OOM falls back to tiled_256
    - 'tiled_256': exact stock 256x256 tile geometry, batched along dim=0
    """
    def _est_tile_bytes(x, tile_h, tile_w):
        tile_area = (tile_h * tile_w) / (256.0 * 256.0)
        per_tile_mb = (150 if x.shape[2] == 1 else 1400) * tile_area * x.shape[0]
        return max(1, int(per_tile_mb * (2 ** 20)))

    def run_tiled(self, x, tile_size, max_b):
        orig_tile_size = self.tile_size
        self.tile_size = tile_size
        try:
            height, width = x.shape[-2], x.shape[-1]
            y_idx, y_len, y_overlap = self.split_tiles(height)
            x_idx, x_len, x_overlap = self.split_tiles(width)
        finally:
            self.tile_size = orig_tile_size

        coords = [
            (i, j, i_pos, i_len, j_pos, j_len)
            for i, (i_pos, i_len) in enumerate(zip(y_idx, y_len))
            for j, (j_pos, j_len) in enumerate(zip(x_idx, x_len))
        ]
        per_tile_bytes = _est_tile_bytes(x, y_len[0], x_len[0])
        free = comfy.model_management.get_free_memory(x.device)
        batch = max(1, min(max_b, len(coords), int(free // per_tile_bytes)))
        stats["eff_batch"] = max(stats["eff_batch"], batch)

        encoded = [None] * len(coords)
        pos = 0
        while pos < len(coords):
            check_interrupted()
            cur_batch = min(batch, len(coords) - pos)
            group = coords[pos:pos + cur_batch]
            tiles = [x[..., ip:ip + il, jp:jp + jl] for _, _, ip, il, jp, jl in group]
            try:
                if len(tiles) == 1:
                    outs = (self._encode_moments(tiles[0]),)
                else:
                    outs = self._encode_moments(torch.cat(tiles, dim=0)).chunk(len(tiles), dim=0)
            except torch.cuda.OutOfMemoryError:
                if cur_batch == 1:
                    raise
                comfy.model_management.soft_empty_cache()
                batch = max(1, cur_batch // 2)
                continue
            for offset, out_tile in enumerate(outs):
                encoded[pos + offset] = out_tile
            pos += cur_batch
            vae_range = stats.get("vae_range")
            if vae_range is not None:
                v0, v1 = vae_range
                _progress_tick(stats, v0 + (v1 - v0) * pos / len(coords))

        nx = len(x_idx)
        rows = [encoded[i * nx:(i + 1) * nx] for i in range(len(y_idx))]
        latent_y_overlap = [o // self.vae_ratio for o in y_overlap]
        latent_x_overlap = [o // self.vae_ratio for o in x_overlap]

        result_rows = []
        for i, row in enumerate(rows):
            result_row = []
            for j, tile in enumerate(row):
                if i > 0:
                    tile = self.blend(rows[i - 1][j], tile, latent_y_overlap[i - 1], dim=-2)
                if j > 0:
                    tile = self.blend(row[j - 1], tile, latent_x_overlap[j - 1], dim=-1)
                if i < len(rows) - 1:
                    tile = tile[..., :-latent_y_overlap[i], :]
                if j < len(row) - 1:
                    tile = tile[..., :, :-latent_x_overlap[j]]
                result_row.append(tile)
            result_rows.append(torch.cat(result_row, dim=-1))
        return torch.cat(result_rows, dim=-2)

    state = {"mode": vae_tiling, "preflight_shapes": set()}

    def fast_adaptive_encode(self, x):
        mode = state["mode"]
        log_peak = False
        h, w = int(x.shape[-2]), int(x.shape[-1])
        shape_key = (x.shape[2] > 1, h, w)
        if shape_key not in state["preflight_shapes"]:
            state["preflight_shapes"].add(shape_key)
            free = comfy.model_management.get_free_memory(x.device)
            budget = free * 0.80
            if budget > 0:
                if mode == "off" and _est_tile_bytes(x, h, w) > budget:
                    logger.info(
                        "[MiniMaxH3FastRef] Pre-flight VRAM check: untiled %dx%d est %.1f GiB > %.1f GiB budget; starting at tiled_768",
                        w, h, _est_tile_bytes(x, h, w) / (2 ** 30), budget / (2 ** 30),
                    )
                    state["mode"] = mode = "tiled_768"
                if mode == "tiled_768" and _est_tile_bytes(x, min(768, h), min(768, w)) > budget:
                    logger.info(
                        "[MiniMaxH3FastRef] Pre-flight VRAM check: tiled_768 est %.1f GiB > %.1f GiB budget; starting at tiled_512",
                        _est_tile_bytes(x, min(768, h), min(768, w)) / (2 ** 30), budget / (2 ** 30),
                    )
                    state["mode"] = mode = "tiled_512"
                if mode == "tiled_512" and _est_tile_bytes(x, min(512, h), min(512, w)) > budget:
                    logger.info(
                        "[MiniMaxH3FastRef] Pre-flight VRAM check: tiled_512 est %.1f GiB > %.1f GiB budget; starting at tiled_256",
                        _est_tile_bytes(x, min(512, h), min(512, w)) / (2 ** 30), budget / (2 ** 30),
                    )
                    state["mode"] = mode = "tiled_256"
            if x.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(x.device)
                log_peak = True

        try:
            if mode == "off":
                try:
                    stats["eff_mode"] = "off"
                    return self._encode_moments(x)
                except torch.cuda.OutOfMemoryError:
                    comfy.model_management.soft_empty_cache()
                    logger.info("[MiniMaxH3FastRef] Untiled VAE encode OOM; falling back to tiled_768")
                    state["mode"] = mode = "tiled_768"

            if mode == "tiled_768":
                try:
                    stats["eff_mode"] = "tiled_768"
                    return run_tiled(self, x, 768, max_batch)
                except torch.cuda.OutOfMemoryError:
                    comfy.model_management.soft_empty_cache()
                    logger.info("[MiniMaxH3FastRef] tiled_768 VAE encode OOM; falling back to tiled_512")
                    state["mode"] = mode = "tiled_512"

            if mode == "tiled_512":
                try:
                    stats["eff_mode"] = "tiled_512"
                    return run_tiled(self, x, 512, max_batch)
                except torch.cuda.OutOfMemoryError:
                    comfy.model_management.soft_empty_cache()
                    logger.info("[MiniMaxH3FastRef] tiled_512 VAE encode OOM; falling back to tiled_256")
                    state["mode"] = mode = "tiled_256"

            stats["eff_mode"] = "tiled_256"
            return run_tiled(self, x, self.tile_size, max_batch)
        finally:
            if log_peak:
                logger.info(
                    "[MiniMaxH3FastRef] VAE encode peak VRAM: %.2f GiB (mode=%s, shape=%s)",
                    torch.cuda.max_memory_allocated(x.device) / (2 ** 30),
                    stats["eff_mode"],
                    tuple(x.shape),
                )

    return fast_adaptive_encode


def _estimate_vae_reserve_bytes(
    missing_items: list[tuple],
    vae_tiling: str,
    vae_tile_batch: int,
    vae_dtype=None,
) -> int:
    """Size VRAM headroom from actual cache misses (images need <1 GiB; videos use tiling tiers)."""
    has_video_miss = any(kind == "video" for kind, *_ in missing_items)
    if not has_video_miss:
        elem_bytes = 2
        if vae_dtype == torch.float32:
            elem_bytes = 4
        max_img_bytes = 0
        for kind, _, lh, lw in missing_items:
            if kind == "image":
                h, w = int(lh) * 16, int(lw) * 16
                est = int((7 * h * w + 110_000_000) * elem_bytes * 1.03)
                if est > max_img_bytes:
                    max_img_bytes = est
        return max(256 * (2 ** 20), max_img_bytes)
    if vae_tiling == "off":
        return 16 * (2 ** 30)
    if vae_tiling == "tiled_768":
        return 10 * (2 ** 30)
    if vae_tiling == "tiled_512":
        return 6 * (2 ** 30)
    return max(3, min(vae_tile_batch, 8)) * 1500 * (2 ** 20)


@contextlib.contextmanager
def _fast_vae_context(vae, vae_tiling, vae_tile_batch, vae_fp16_accum, stats, reserve_bytes: int | None = None):
    if vae is None:
        yield
        return
    fsm = getattr(vae, "first_stage_model", None)
    if fsm is None or not hasattr(fsm, "_adaptive_encode") or not hasattr(fsm, "split_tiles"):
        yield
        return
    saved_adaptive = _save_instance_attr(fsm, "_adaptive_encode")

    cuda_ctx_fn = getattr(comfy.model_management, "cuda_device_context", None)
    cuda_ctx = cuda_ctx_fn(vae.device) if cuda_ctx_fn is not None else contextlib.nullcontext()
    with cuda_ctx:
        # Pre-reserve headroom for untiled / batched encode so idle Qwen3-VL is evicted cleanly before encoding.
        t_load = time.perf_counter()
        if reserve_bytes is None:
            reserve_bytes = _estimate_vae_reserve_bytes([("video", None, 0, 0)], vae_tiling, vae_tile_batch, getattr(vae, "vae_dtype", None))
        max_budget = int(comfy.model_management.get_total_memory(vae.device) * 0.75)
        comfy.model_management.load_models_gpu(
            [vae.patcher], memory_required=min(int(reserve_bytes), max_budget), force_full_load=vae.disable_offload
        )
        _cuda_sync(vae.device)
        stats["vae_load"] = time.perf_counter() - t_load
        stats["vae_dtype"] = str(vae.vae_dtype).replace("torch.", "")

        prev_fp16_accum = getattr(torch.backends.cuda.matmul, "allow_fp16_accumulation", None)
        prev_cudnn_bench = getattr(torch.backends.cudnn, "benchmark", None)
        ck = getattr(comfy.quant_ops, "ck", None)
        stats["fp16_conv3d"] = bool(
            vae_fp16_accum and ck is not None and hasattr(ck, "fp16_conv3d") and vae.vae_dtype == torch.float16
        )

        try:
            if vae_fp16_accum and prev_fp16_accum is not None:
                torch.backends.cuda.matmul.allow_fp16_accumulation = True
            if prev_cudnn_bench:
                torch.backends.cudnn.benchmark = False
            fsm._adaptive_encode = _make_fast_adaptive_encode(vae_tiling, vae_tile_batch, stats).__get__(fsm, type(fsm))
            yield
        finally:
            _restore_instance_attr(fsm, "_adaptive_encode", saved_adaptive)
            if vae_fp16_accum and prev_fp16_accum is not None:
                torch.backends.cuda.matmul.allow_fp16_accumulation = prev_fp16_accum
            if prev_cudnn_bench is not None:
                torch.backends.cudnn.benchmark = prev_cudnn_bench


def _decode_qwen_video_subset(
    video_path: str,
    qw: int,
    qh: int,
    *,
    fps: float,
    skip_first_frames: int,
    orig_n: int,
    target_n: int,
    stride: int,
) -> torch.Tensor:
    """Decode only the 2 fps Qwen3-VL subset directly from disk with exact tail-frame repeat."""
    expected = len(range(0, int(target_n), max(1, int(stride))))
    if expected <= 0:
        raise ValueError(f"Invalid Qwen video subset count for target_n={target_n}, stride={stride}")
    vf_parts: list[str] = []
    if fps and fps > 0:
        vf_parts.append(f"fps={fps}")
    if skip_first_frames and skip_first_frames > 0:
        vf_parts.append(f"trim=start_frame={int(skip_first_frames)},setpts=PTS-STARTPTS")
    if orig_n > 0:
        vf_parts.append(f"trim=end_frame={int(orig_n)}")
        pad_n = max(0, int(target_n) - int(orig_n))
        if pad_n > 0:
            vf_parts.append(f"tpad=stop_mode=clone:stop={pad_n}")
    vf_parts.append(f"select=not(mod(n\\,{max(1, int(stride))})),setpts=N/FRAME_RATE/TB")
    vf_parts.append(f"scale={int(qw)}:{int(qh)}:flags=bicubic")
    cmd = [
        find_ffmpeg(),
        "-v",
        "error",
        "-i",
        str(video_path),
        "-vf",
        ",".join(vf_parts),
        "-frames:v",
        str(expected),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]
    out = torch.empty((expected, int(qh), int(qw), 3), dtype=torch.float32)
    frame_bytes = int(qh) * int(qw) * 3
    raw_buf = bytearray(frame_bytes)
    mv = memoryview(raw_buf)
    u8_view = np.frombuffer(raw_buf, dtype=np.uint8).reshape(int(qh), int(qw), 3)
    filled = 0
    stderr_file = tempfile.TemporaryFile()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=stderr_file)
    try:
        assert proc.stdout is not None
        while filled < expected:
            check_interrupted()
            got = read_exact_into(proc.stdout, mv)
            if got == 0:
                break
            if got != frame_bytes:
                raise RuntimeError(f"ffmpeg Qwen subset truncated frame ({got} != {frame_bytes} bytes)")
            out[filled].copy_(torch.from_numpy(u8_view)).div_(255.0)
            filled += 1
        proc.stdout.close()
        rc = proc.wait()
        if rc != 0:
            stderr_file.seek(0)
            err = stderr_file.read().decode(errors="replace").strip()
            raise RuntimeError(f"ffmpeg Qwen subset decode failed ({rc}): {err}")
    except BaseException:
        if proc.stdout is not None and not proc.stdout.closed:
            proc.stdout.close()
        if proc.poll() is None:
            proc.kill()
        proc.wait()
        raise
    finally:
        mv.release()
        stderr_file.close()
    if filled == 0:
        raise ValueError(f"No Qwen subset frames decoded from {video_path}")
    if filled < expected:
        out[filled:] = out[filled - 1]
    return out


def _read_grey_fill_mask(
    mask_reader,
    count: int,
    h: int,
    w: int,
    device: torch.device | None = None,
    erode_px: int = 0,
) -> torch.Tensor:
    """Read `count` mask frames from RawMaskReader and return bool [count, h, w] (> 0.5)."""
    m = mask_reader.read_chunk(count)
    if device is not None:
        m = m.to(device=device)
    if (int(m.shape[1]), int(m.shape[2])) != (h, w):
        m = F.interpolate(m.unsqueeze(1), size=(h, w), mode="bilinear", align_corners=False).squeeze(1)
    m_bin = m > 0.5
    r = max(0, int(erode_px))
    if r > 0 and h > 0 and w > 0:
        # Separable 1D min-pool via negated max_pool2d with replicate borders
        # (O(r) on CPU & GPU; preserves subjects touching frame edges).
        x = (-m_bin.float()).unsqueeze(1)
        x = F.max_pool2d(F.pad(x, (r, r, 0, 0), mode="replicate"), kernel_size=(1, 2 * r + 1), stride=1)
        x = F.max_pool2d(F.pad(x, (0, 0, r, r), mode="replicate"), kernel_size=(2 * r + 1, 1), stride=1)
        m_bin = (-x.squeeze(1)) > 0.5
    return m_bin


def _mask_file_sig(path: str) -> tuple[str, int, int] | None:
    try:
        st = os.stat(path)
    except OSError:
        return None
    return (os.path.abspath(path), int(st.st_size), int(st.st_mtime_ns))


def _open_mask_reader(mask_path: str | None):
    if not mask_path:
        return None
    if __package__:
        from .mask_nodes import RawMaskReader
    else:
        from mask_nodes import RawMaskReader
    return RawMaskReader(str(mask_path))


def _encode_video_streamed_chunked(
    vae,
    spec: dict,
    cw: int,
    ch: int,
    stats=None,
    fill_mask_path: str | None = None,
    fill_mask_erode: int = 0,
) -> torch.Tensor:
    """Stream 17-frame chunks from ffmpeg directly at (cw, ch) into MiniMaxH3VideoVAE."""
    fsm = getattr(vae, "first_stage_model", None)
    cap_n = min(int(spec["orig_n"]), int(spec["n"])) if int(spec["orig_n"]) > 0 else int(spec["n"])
    mask_reader = _open_mask_reader(fill_mask_path)
    try:
        if (
            fsm is None
            or not hasattr(fsm, "_adaptive_encode")
            or not hasattr(fsm, "_normalize_pixels")
            or not hasattr(fsm, "clip_length")
        ):
            with FfmpegFrameReader(
                spec["path"],
                cw,
                ch,
                fps=spec["fps"],
                skip_first_frames=spec["skip"],
                frame_load_cap=cap_n,
                scale_flags="bicubic",
            ) as reader:
                frames = reader.read_chunk(int(spec["n"]))
            if mask_reader is not None:
                m_bin = _read_grey_fill_mask(
                    mask_reader, int(frames.shape[0]), int(frames.shape[1]), int(frames.shape[2]),
                    erode_px=fill_mask_erode,
                )
                frames = frames.clone()
                frames.masked_fill_(m_bin.unsqueeze(-1), 0.5)
            return vae.encode(frames)

        clip_len = int(fsm.clip_length)
        total_n = int(spec["n"])
        n_chunks = max(1, math.ceil(total_n / clip_len))
        outer_range = stats.get("vae_job_range") if isinstance(stats, dict) else None
        z_list = []
        with FfmpegFrameReader(
            spec["path"],
            cw,
            ch,
            fps=spec["fps"],
            skip_first_frames=spec["skip"],
            frame_load_cap=cap_n,
            scale_flags="bicubic",
        ) as reader:
            for i in range(n_chunks):
                check_interrupted()
                if outer_range is not None and isinstance(stats, dict):
                    j0, j1 = outer_range
                    stats["vae_range"] = (j0 + (j1 - j0) * i / n_chunks, j0 + (j1 - j0) * (i + 1) / n_chunks)
                rem = min(clip_len, total_n - i * clip_len)
                chunk_hwc = reader.read_chunk(rem)
                if mask_reader is not None:
                    m_bin = _read_grey_fill_mask(
                        mask_reader, int(chunk_hwc.shape[0]), int(chunk_hwc.shape[1]), int(chunk_hwc.shape[2]),
                        erode_px=fill_mask_erode,
                    )
                    chunk_hwc = chunk_hwc.masked_fill(m_bin.unsqueeze(-1), 0.5)
                clip_x = chunk_hwc.movedim(-1, 1).movedim(1, 0).unsqueeze(0)
                clip_x = vae.process_input(clip_x).to(device=vae.device, dtype=vae.vae_dtype)
                if clip_x.shape[2] < clip_len:
                    pad_frames = clip_x[:, :, -1:].repeat(1, 1, clip_len - clip_x.shape[2], 1, 1)
                    clip_x = torch.cat([clip_x, pad_frames], dim=2)
                z_list.append(fsm._adaptive_encode(fsm._normalize_pixels(clip_x)))
                del chunk_hwc, clip_x
    finally:
        if mask_reader is not None:
            mask_reader.close()

    moments = torch.cat(z_list, dim=2)
    del z_list
    if getattr(fsm, "token_drop", 0) > 0:
        moments = moments[:, :, :-fsm.token_drop]
    mean = torch.chunk(moments.float(), 2, dim=1)[0]
    latents_mean = fsm.latents_mean.view(1, -1, 1, 1, 1).to(mean)
    latents_std = fsm.latents_std.view(1, -1, 1, 1, 1).to(mean)
    z = (mean - latents_mean) / latents_std
    return z.to(vae.output_device).to(dtype=vae.vae_output_dtype())


def _encode_video_resized_chunked(
    vae,
    video_frames,
    cw,
    ch,
    stats=None,
    resize_mode="gpu_bicubic",
    fill_mask_path: str | None = None,
    fill_mask_erode: int = 0,
):
    """Encode video_frames at target (cw, ch), resizing per 17-frame chunk inside encode_temporal
    to avoid pre-allocating a full resized video tensor.
    """
    is_native = video_frames.shape[2] == cw and video_frames.shape[1] == ch
    fsm = getattr(vae, "first_stage_model", None)
    if fsm is None or not hasattr(fsm, "encode_temporal"):
        frames = video_frames if is_native else _resize_fast(video_frames, cw, ch, mode=resize_mode, chunk_size=17)
        if fill_mask_path:
            mr = _open_mask_reader(fill_mask_path)
            try:
                assert mr is not None
                m_bin = _read_grey_fill_mask(
                    mr, int(frames.shape[0]), int(frames.shape[1]), int(frames.shape[2]),
                    erode_px=fill_mask_erode,
                )
                frames = frames.clone()
                frames.masked_fill_(m_bin.unsqueeze(-1), 0.5)
            finally:
                mr.close()
        return vae.encode(frames)
    if is_native and not fill_mask_path and not (isinstance(stats, dict) and stats.get("vae_job_range") is not None):
        return vae.encode(video_frames)

    saved_encode_temporal = _save_instance_attr(fsm, "encode_temporal")
    saved_crop = _save_instance_attr(vae, "crop_input")
    saved_mem_used = _save_instance_attr(vae, "memory_used_encode")

    def encode_temporal_resized(self, x, device):
        z_list = []
        n_chunks = max(1, math.ceil(x.shape[2] / self.clip_length))
        outer_range = stats.get("vae_job_range") if isinstance(stats, dict) else None
        mr = _open_mask_reader(fill_mask_path)
        try:
            for i in range(n_chunks):
                check_interrupted()
                if outer_range is not None:
                    j0, j1 = outer_range
                    stats["vae_range"] = (j0 + (j1 - j0) * i / n_chunks, j0 + (j1 - j0) * (i + 1) / n_chunks)
                clip_x = x[:, :, i * self.clip_length:(i + 1) * self.clip_length, :, :].to(device)
                real_t = int(clip_x.shape[2])
                if real_t < self.clip_length:
                    pad_frames = clip_x[:, :, -1:].repeat(1, 1, self.clip_length - real_t, 1, 1)
                    clip_x = torch.cat([clip_x, pad_frames], dim=2)
                b, c, t, h, w = clip_x.shape
                if h != ch or w != cw:
                    if resize_mode == "cpu_lanczos":
                        # vae.process_input already mapped [0, 1] -> [-1, 1], while _resize (PIL Lanczos) expects [0, 1].
                        hwc = clip_x.permute(0, 2, 3, 4, 1).reshape(b * t, h, w, c).float().add(1.0).mul_(0.5).cpu()
                        resized = (
                            _resize(hwc, cw, ch, "disabled")
                            .mul_(2.0)
                            .sub_(1.0)
                            .clamp_(-1.0, 1.0)
                            .to(device=clip_x.device, dtype=clip_x.dtype)
                        )
                        clip_x = resized.reshape(b, t, ch, cw, c).permute(0, 4, 1, 2, 3)
                    else:
                        resized = F.interpolate(
                            clip_x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w).float(),
                            size=(ch, cw),
                            mode="bicubic",
                            align_corners=False,
                            antialias=True,
                        ).clamp_(-1.0, 1.0).to(dtype=clip_x.dtype)
                        clip_x = resized.reshape(b, t, c, ch, cw).permute(0, 2, 1, 3, 4)
                if mr is not None:
                    m_bin = _read_grey_fill_mask(
                        mr, real_t, ch, cw, device=clip_x.device, erode_px=fill_mask_erode,
                    )
                    if real_t < self.clip_length:
                        m_bin = torch.cat([m_bin, m_bin[-1:].repeat(self.clip_length - real_t, 1, 1)], dim=0)
                    # process_input already mapped [0, 1] -> [-1, 1], so 0.0 is neutral mid-grey.
                    clip_x = clip_x.masked_fill(m_bin.unsqueeze(0).unsqueeze(0), 0.0)
                z_list.append(self._adaptive_encode(self._normalize_pixels(clip_x)))
        finally:
            if mr is not None:
                mr.close()

        z = torch.cat(z_list, dim=2)
        if self.token_drop > 0:
            z = z[:, :, :-self.token_drop]
        return z

    try:
        if hasattr(vae, "crop_input"):
            vae.crop_input = False
        if not is_native and callable(getattr(vae, "memory_used_encode", None)):
            orig_mem_used = vae.memory_used_encode

            def _memory_used_target(shape, dtype):
                if len(shape) >= 2:
                    shape = tuple(shape[:-2]) + (ch, cw)
                return orig_mem_used(shape, dtype)

            vae.memory_used_encode = _memory_used_target
        fsm.encode_temporal = encode_temporal_resized.__get__(fsm, type(fsm))
        return vae.encode(video_frames)
    finally:
        _restore_instance_attr(fsm, "encode_temporal", saved_encode_temporal)
        _restore_instance_attr(vae, "crop_input", saved_crop)
        _restore_instance_attr(vae, "memory_used_encode", saved_mem_used)


class MiniMaxH3ReferenceToVideoFast(io.ComfyNode):
    """Drop-in faster MiniMaxH3ReferenceToVideo with batched ViT, BF16/NVFP4 Qwen3-VL,
    causal SDPA, fused fp16_conv3d + untiled/batched VAE encode, fast resize, and reusable
    ref_video_latent output.
    """

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3ReferenceToVideoFast",
            description="Drop-in faster MiniMax H3 Reference to Video. Outputs reusable ref_video_latent to skip duplicate VAEEncode in inpaint workflows.",
            display_name="MiniMax H3 Reference to Video (Fast)",
            category="model/conditioning/minimax",
            has_intermediate_output=True,
            inputs=[
                io.Clip.Input("clip"),
                io.Vae.Input("vae", optional=True, tooltip="Video VAE. Without it reference images/videos only condition the text encoder."),
                io.Vae.Input("audio_vae", optional=True, tooltip="Audio VAE. Without it reference audio only conditions the text encoder."),
                io.String.Input("prompt", multiline=True, dynamic_prompts=True),
                io.Int.Input("width", default=1344, min=32, max=nodes.MAX_RESOLUTION, step=32, tooltip="Output video width in pixels (multiple of 32)."),
                io.Int.Input("height", default=768, min=32, max=nodes.MAX_RESOLUTION, step=32, tooltip="Output video height in pixels (multiple of 32)."),
                io.Int.Input("length", default=124, min=5, max=3600, step=17, tooltip="Frame count at 24 fps, (124 = ~5s, trained range is ~124-362)"),
                io.Combo.Input(
                    "ref_image_size",
                    options=["match", "max"],
                    default="match",
                    advanced=True,
                    tooltip="How reference images are resized. 'match' fits the video area; 'max' keeps up to a 2048px short edge.",
                ),
                io.Combo.Input(
                    "qwen_precision",
                    options=["bf16_force_nvfp4", "bf16_quant", "bf16", "fp32"],
                    default="bf16_force_nvfp4",
                    advanced=True,
                    tooltip="Text encoder math precision. 'bf16_force_nvfp4' is fastest on RTX 50-series; 'bf16_quant' uses checkpoint defaults; 'bf16'/'fp32' are slower and higher memory.",
                ),
                io.Float.Input(
                    "qwen_video_scale",
                    default=1.0,
                    min=0.25,
                    max=1.0,
                    step=0.05,
                    advanced=True,
                    tooltip="Shrink only the low-fps frames read by the text encoder (video quality is unaffected). 0.5 speeds up prompt encoding roughly 4x.",
                ),
                io.Combo.Input(
                    "vae_tiling",
                    options=["tiled_768", "tiled_512", "tiled_256", "off"],
                    default="tiled_768",
                    advanced=True,
                    tooltip="Splits video encoding into tiles to use less GPU memory. Smaller tiles use less VRAM but run slower. 'off' needs >=24 GB free VRAM.",
                ),
                io.Boolean.Input(
                    "vae_fp16_accum",
                    default=True,
                    advanced=True,
                    tooltip="Use faster fused half-precision math when encoding video. Turn off if you see artifacts.",
                ),
                io.Int.Input(
                    "vae_tile_batch",
                    default=4,
                    min=1,
                    max=16,
                    advanced=True,
                    tooltip="How many tiles to encode at once when tiling is tiled_512 or tiled_256 (auto-reduced if VRAM is tight).",
                ),
                io.Combo.Input(
                    "resize_mode",
                    options=["gpu_bicubic", "cpu_lanczos"],
                    default="gpu_bicubic",
                    advanced=True,
                    tooltip="Resize method used when a reference image or video does not match the canvas size.",
                ),
                io.Boolean.Input(
                    "encode_inpaint_latent",
                    default=True,
                    optional=True,
                    advanced=True,
                    tooltip="Also encode a full-resolution video latent for inpainting when ref_video_0 is larger than 768x1344. Turn off if you bypass inpainting.",
                ),
                io.Autogrow.Input(
                    "ref_images", optional=True,
                    template=io.Autogrow.TemplatePrefix(
                        input=io.Image.Input("ref_image", tooltip="Reference image (downscaled to 2048 short edge if larger, never upscaled)"),
                        prefix="ref_image_", min=0, max=9,
                    ),
                ),
                io.Autogrow.Input(
                    "ref_videos", optional=True,
                    template=io.Autogrow.TemplatePrefix(
                        input=io.Image.Input("ref_video", tooltip="Reference video frames at 24 fps (2-15s)"),
                        prefix="ref_video_", min=0, max=3,
                    ),
                ),
                io.Autogrow.Input(
                    "ref_video_audios", optional=True,
                    template=io.Autogrow.TemplatePrefix(
                        input=io.Audio.Input("ref_video_audio", tooltip="Soundtrack of the same-numbered reference video"),
                        prefix="ref_video_audio_", min=0, max=3,
                    ),
                ),
                io.Autogrow.Input(
                    "ref_audios", optional=True,
                    template=io.Autogrow.TemplatePrefix(
                        input=io.Audio.Input("ref_audio", tooltip="Standalone reference audio"),
                        prefix="ref_audio_", min=0, max=3,
                    ),
                ),
                io.String.Input(
                    "ref_video_0_path",
                    force_input=True,
                    optional=True,
                    tooltip="Optional source video path from Load Video (Fast) for disk-streaming ref_video_0 (saves 5-14 GiB RAM while keeping #171 MiniMaxH3V2V compatible).",
                ),
                io.Float.Input(
                    "ref_video_0_fps",
                    default=0.0,
                    min=0.0,
                    max=120.0,
                    optional=True,
                    advanced=True,
                    tooltip="Match Load Video (Fast) fps when disk-streaming ref_video_0.",
                ),
                io.Int.Input(
                    "ref_video_0_skip_first_frames",
                    default=0,
                    min=0,
                    max=100000,
                    optional=True,
                    advanced=True,
                    tooltip="Match Load Video (Fast) skip_first_frames when disk-streaming ref_video_0.",
                ),
                io.Int.Input(
                    "ref_video_0_orig_frames",
                    default=0,
                    min=0,
                    max=100000,
                    optional=True,
                    advanced=True,
                    tooltip="Match Load Video (Fast) orig_frames when disk-streaming ref_video_0 so padded tail frames repeat identically.",
                ),
                io.String.Input(
                    "inpaint_mask_path",
                    force_input=True,
                    optional=True,
                    advanced=True,
                    tooltip="Optional .rmk mask path from Prep Mask (Fast) used only when inpaint_fill_grey is on (fills inpaint_latent only; <Video 1> ref and Qwen3-VL stay unmasked).",
                ),
                io.Boolean.Input(
                    "inpaint_fill_grey",
                    default=True,
                    optional=True,
                    tooltip="Fill masked pixels with neutral mid-grey (0.5) on inpaint_latent only to reduce border bleed. Keeps <Video 1> ref and Qwen3-VL unmasked so ref2va keeps motion and garment grounding.",
                ),
                io.Int.Input(
                    "inpaint_fill_grey_erode",
                    default=24,
                    min=0,
                    max=128,
                    optional=True,
                    tooltip="Pixels to erode the grey-fill mask inward before painting 0.5 grey (keeps real background border intact for soft spatial inpaint masks; 0 = legacy full grey).",
                ),
            ],
            outputs=[
                io.Conditioning.Output(display_name="positive"),
                io.Latent.Output(display_name="LATENT"),
                io.Latent.Output(
                    display_name="ref_video_latent",
                    tooltip="Encoded latent of ref_video_0 (video only). Connect to SetLatentNoiseMask in inpaint workflows when ref_video_0 matches canvas size (<= 768x1344) to skip duplicate VAEEncode.",
                ),
            ],
        )

    @classmethod
    def execute(
        cls,
        clip,
        prompt,
        width,
        height,
        length,
        ref_image_size="match",
        qwen_precision="bf16_force_nvfp4",
        qwen_video_scale=1.0,
        vae_tiling="tiled_768",
        vae_fp16_accum=True,
        vae_tile_batch=4,
        resize_mode="gpu_bicubic",
        encode_inpaint_latent=True,
        vae=None,
        audio_vae=None,
        ref_images=None,
        ref_videos=None,
        ref_video_audios=None,
        ref_audios=None,
        ref_video_0_path=None,
        ref_video_0_fps=0.0,
        ref_video_0_skip_first_frames=0,
        ref_video_0_orig_frames=0,
        inpaint_mask_path=None,
        inpaint_fill_grey=True,
        inpaint_fill_grey_erode: int = 24,
    ) -> io.NodeOutput:
        t0 = time.perf_counter()
        latent, frame_count = _empty_av_latent(width, height, length)
        stats = {
            "clip_load": 0.0, "vit": 0.0, "lm": 0.0, "seq_len": 0, "quant_layers": 0,
            "vit_cache_hits": 0, "vit_cache_total": 0,
            "vae_load": 0.0, "vae_dtype": "none", "fp16_conv3d": False,
            "eff_mode": vae_tiling, "eff_batch": 1,
        }

        ref_items = []
        pending_vae = []
        source_keys: dict[int, object] = {}

        # 1. Prep reference images
        for img in (ref_images or {}).values():
            if img is None:
                continue
            img_src_key = getattr(img, "_minimax_source_key", None)
            h, w = img.shape[1], img.shape[2]
            if ref_image_size == "match":
                scale = min(1.0, math.sqrt((width * height) / (w * h)))
            else:
                scale = min(1.0, REF_IMAGE_SHORT_EDGE / min(w, h))
            tw = max(CANVAS_MULTIPLE, round(w * scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
            th = max(CANVAS_MULTIPLE, round(h * scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
            resized = _resize_fast(img[:1], tw, th, mode=resize_mode)
            if img_src_key is not None:
                img_key = (img_src_key, "img", tw, th, resize_mode)
                resized._minimax_source_key = img_key
                source_keys[id(resized)] = img_key
            ref_items.append({"type": "image", "data": resized})
            if vae is not None:
                pending_vae.append(("image", resized, th // 16, tw // 16, None))

        # 2. Prep reference videos (trim BEFORE resize; only resize/decode 2fps Qwen subset here)
        ref_video_audios = ref_video_audios or {}
        rv_dict = dict(ref_videos or {})
        rv0_path = str(ref_video_0_path).strip() if ref_video_0_path else ""
        rv0_streamed = False
        if rv0_path and ("ref_video_0" not in rv_dict or is_probe_image(rv_dict.get("ref_video_0"))):
            rv0_streamed = True
            probe = probe_video(rv0_path)
            vw, vh = int(probe["width"]), int(probe["height"])
            eff_fps = float(ref_video_0_fps) if ref_video_0_fps and ref_video_0_fps > 0 else float(probe["fps"] or FPS)
            orig_n = (
                int(ref_video_0_orig_frames)
                if ref_video_0_orig_frames and ref_video_0_orig_frames > 0
                else probe_exact_frame_count(rv0_path, probe, eff_fps, int(ref_video_0_skip_first_frames), 0)
            )
            if orig_n < 5:
                raise ValueError("MiniMax H3 reference videos need at least 5 frames (~0.2s at 24 fps)")
            n = min(pad_17k5(orig_n), frame_count)
            while n % 17 != 5:
                n -= 1
            try:
                st = os.stat(rv0_path)
                file_sig = (int(st.st_size), int(st.st_mtime_ns))
            except OSError:
                file_sig = (0, 0)
            rv0_src_key = (
                "path",
                os.path.abspath(rv0_path),
                *file_sig,
                round(eff_fps, 4),
                int(ref_video_0_skip_first_frames),
                orig_n,
                n,
            )
            spec = {
                "path": rv0_path,
                "fps": eff_fps,
                "skip": int(ref_video_0_skip_first_frames),
                "orig_n": orig_n,
                "n": n,
                "vh": vh,
                "vw": vw,
            }
            source_keys[id(spec)] = rv0_src_key

            eff_vw, eff_vh = vw, vh
            if width > 0 and height > 0 and (vw > width or vh > height):
                s = min(width / vw, height / vh)
                eff_vw = max(CANVAS_MULTIPLE, round(vw * s / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
                eff_vh = max(CANVAS_MULTIPLE, round(vh * s / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
            cw, ch = adapt_canvas(eff_vw, eff_vh)
            if eff_vw * eff_vh < cw * ch:
                cw = max(CANVAS_MULTIPLE, round(eff_vw / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
                ch = max(CANVAS_MULTIPLE, round(eff_vh / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)

            soundtrack = ref_video_audios.get("ref_video_audio_0")
            if soundtrack is not None:
                ref_items.append({"type": "audio"})
            stride = FPS // 2
            sample_idx = list(range(0, n, stride))
            qw = max(CANVAS_MULTIPLE, round(cw * qwen_video_scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
            qh = max(CANVAS_MULTIPLE, round(ch * qwen_video_scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
            qwen_frames = _decode_qwen_video_subset(
                rv0_path,
                qw,
                qh,
                fps=eff_fps,
                skip_first_frames=int(ref_video_0_skip_first_frames),
                orig_n=orig_n,
                target_n=n,
                stride=stride,
            )
            qwen_frames._minimax_source_key = (rv0_src_key, "qwen", qw, qh)
            ref_items.append({
                "type": "video",
                "data": qwen_frames,
                "timestamps": [i / 2.0 for i in range(len(sample_idx))],
            })
            if vae is not None:
                pending_vae.append(("video_stream", spec, ch // 16, cw // 16, soundtrack, cw, ch))

        for name, video_frames in rv_dict.items():
            if video_frames is None or (rv0_streamed and name == "ref_video_0"):
                continue
            vid_src_key = getattr(video_frames, "_minimax_source_key", None)
            soundtrack = ref_video_audios.get("ref_video_audio_" + name.rsplit("_", 1)[-1])
            n = min(video_frames.shape[0], frame_count)
            if n < 5:
                raise ValueError("MiniMax H3 reference videos need at least 5 frames (~0.2s at 24 fps)")
            while n % 17 != 5:
                n -= 1
            trimmed = video_frames[:n]
            if vid_src_key is not None:
                source_keys[id(trimmed)] = (vid_src_key, n)

            vh, vw = trimmed.shape[1], trimmed.shape[2]
            eff_vw, eff_vh = vw, vh
            if width > 0 and height > 0 and (vw > width or vh > height):
                s = min(width / vw, height / vh)
                eff_vw = max(CANVAS_MULTIPLE, round(vw * s / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
                eff_vh = max(CANVAS_MULTIPLE, round(vh * s / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
            cw, ch = adapt_canvas(eff_vw, eff_vh)
            if eff_vw * eff_vh < cw * ch:
                cw = max(CANVAS_MULTIPLE, round(eff_vw / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
                ch = max(CANVAS_MULTIPLE, round(eff_vh / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)

            if soundtrack is not None:
                ref_items.append({"type": "audio"})
            sample_idx = list(range(0, trimmed.shape[0], FPS // 2))
            qw = max(CANVAS_MULTIPLE, round(cw * qwen_video_scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
            qh = max(CANVAS_MULTIPLE, round(ch * qwen_video_scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
            qwen_frames = _resize_fast(trimmed[sample_idx], qw, qh, mode=resize_mode)
            ref_items.append({
                "type": "video",
                "data": qwen_frames,
                "timestamps": [i / 2.0 for i in range(len(sample_idx))],
            })
            if vae is not None:
                pending_vae.append(("video", trimmed, ch // 16, cw // 16, soundtrack, cw, ch))

        # 3. Prep standalone reference audios
        for audio in (ref_audios or {}).values():
            if audio is None:
                continue
            ref_items.append({"type": "audio"})
            if audio_vae is not None:
                pending_vae.append(("audio", None, 0, 0, audio))

        t_prep = time.perf_counter()

        clip_pct = 55 if pending_vae else 100
        stats["pbar"] = comfy.utils.ProgressBar(100)
        stats["clip_pct"] = clip_pct
        stats["vit_pct"] = int(clip_pct * 0.25)

        # 4. Run Qwen3-VL first (keeps Video VAE hot in VRAM afterward for downstream inpaint)
        check_interrupted()
        tokens = clip.tokenize(prompt, minimax_ref_items=ref_items)
        with _fast_clip_context(clip, tokens, qwen_precision, stats):
            cond = clip.encode_from_tokens_scheduled(tokens)
        _progress_tick(stats, clip_pct)

        for item in cond or ():
            if not isinstance(item, (list, tuple)) or len(item) < 2:
                continue
            meta = item[1]
            if isinstance(meta, dict) and isinstance(meta.get("minimax_h3_text_source"), dict):
                src = meta["minimax_h3_text_source"]
                if "clip" in src and src["clip"] is not None and not isinstance(src["clip"], _FastClipProxy):
                    src["clip"] = _FastClipProxy(src["clip"], qwen_precision)

        t_clip = time.perf_counter()
        pre = stats.get("clip_pre", {})
        post = stats.get("clip_post", {})
        clip_mem = (
            f"dyn={pre.get('dyn')} fd={pre.get('fd')} "
            f"vbar={pre.get('vbar_sig', 0)}->{post.get('vbar_sig', 0)}/{pre.get('vbar_tot', 0)} "
            f"pin={pre.get('pin_cnt', 0)}->{post.get('pin_cnt', 0)} fslice={pre.get('fslice', 0)} "
            f"ram={post.get('ram_gb', 0.0):.1f}G vram={post.get('vram_gb', 0.0):.1f}G pat={pre.get('patches', 0)}"
        )
        logger.info(
            "[MiniMaxH3FastRef] clip done: %.2fs (load=%.2f vit=%.2f lm=%.2f tok=%d q=%d %s); starting VAE (%s)...",
            t_clip - t_prep, stats["clip_load"], stats["vit"], stats["lm"], stats["seq_len"], stats["quant_layers"], clip_mem, vae_tiling,
        )

        # 5. Run VAE encodes with fused fp16_conv3d + untiled/batched spatial tiling
        #    (reuse CPU latent cache on prompt-only re-runs; skip loading VAE on full hit)
        ref_blocks = []
        first_video_latent = None
        seen_first_video = False
        raw_fill_path = str(inpaint_mask_path).strip() if (inpaint_fill_grey and inpaint_mask_path) else ""
        erode_val = max(0, int(inpaint_fill_grey_erode))
        raw_sig = _mask_file_sig(raw_fill_path) if raw_fill_path else None
        fill_mask_sig = (*raw_sig, erode_val) if raw_sig is not None else None
        active_fill_mask_path: str | None = raw_fill_path if fill_mask_sig is not None else None
        if raw_fill_path and fill_mask_sig is None:
            logger.warning("[MiniMaxH3ReferenceToVideoFast] inpaint_mask_path missing (%s); encoding without grey fill.", raw_fill_path)

        extra_inpaint_job = 0
        for item in pending_vae:
            if item[0] in ("video", "video_stream"):
                _, _, _, _, _, cw, ch = item
                extra_inpaint_job = int(encode_inpaint_latent and ((cw, ch) != (width, height) or active_fill_mask_path is not None))
                break
        total_vae_jobs = max(1, len(pending_vae) + extra_inpaint_job)
        vae_job_idx = 0

        def _next_vae_range():
            nonlocal vae_job_idx
            j0 = clip_pct + (100 - clip_pct) * vae_job_idx / total_vae_jobs
            vae_job_idx += 1
            j1 = clip_pct + (100 - clip_pct) * vae_job_idx / total_vae_jobs
            stats["vae_job_range"] = (j0, j1)
            stats["vae_range"] = (j0, j1)
            return j1

        # Pre-check CPU latent cache before entering _fast_vae_context so a full hit
        # avoids staging/loading MiniMaxH3VideoVAE into VRAM altogether.
        cached_results: dict[tuple[int, str], tuple[tuple, torch.Tensor | None]] = {}
        fp_memo: dict[int, str] = {}
        missing_items: list[tuple] = []
        cache_hits = 0
        cache_total = 0
        has_vae_miss = False

        def _memo_fp(data: torch.Tensor) -> str:
            did = id(data)
            fp = fp_memo.get(did)
            if fp is None:
                fp = _tensor_fingerprint(data, source_key=source_keys.get(did))
                fp_memo[did] = fp
            return fp

        if vae is not None:
            pre_seen_first_video = False
            for idx, item in enumerate(pending_vae):
                kind = item[0]
                if kind == "image":
                    _, data, lh, lw, _ = item
                    key = _vae_cache_key("image", data, lw * 16, lh * 16, vae, vae_tiling, vae_fp16_accum, fingerprint=_memo_fp(data), resize_mode=resize_mode)
                    hit = _vae_cache_get(key, vae)
                    cached_results[(idx, "main")] = (key, hit)
                    cache_total += 1
                    if hit is not None:
                        cache_hits += 1
                    else:
                        has_vae_miss = True
                        missing_items.append(("image", data, lh, lw))
                elif kind in ("video", "video_stream"):
                    _, data, lh, lw, audio, cw, ch = item
                    rmode = "stream_bicubic" if kind == "video_stream" else resize_mode
                    if isinstance(data, dict):
                        fp = hashlib.blake2b(repr((source_keys.get(id(data)), data["n"], data["vh"], data["vw"])).encode(), digest_size=16).hexdigest()
                    else:
                        fp = _memo_fp(data)
                    key = _vae_cache_key("video", data, cw, ch, vae, vae_tiling, vae_fp16_accum, fingerprint=fp, resize_mode=rmode)
                    hit = _vae_cache_get(key, vae)
                    cached_results[(idx, "main")] = (key, hit)
                    cache_total += 1
                    if hit is not None:
                        cache_hits += 1
                    else:
                        has_vae_miss = True
                        missing_items.append(("video", data, ch // 16, cw // 16))
                    if not pre_seen_first_video:
                        pre_seen_first_video = True
                        if encode_inpaint_latent and ((cw, ch) != (width, height) or fill_mask_sig is not None):
                            ifp = (
                                hashlib.blake2b(repr((fp, fill_mask_sig)).encode(), digest_size=16).hexdigest()
                                if fill_mask_sig is not None
                                else fp
                            )
                            ikey = _vae_cache_key("video", data, width, height, vae, vae_tiling, vae_fp16_accum, fingerprint=ifp, resize_mode=rmode)
                            ihit = _vae_cache_get(ikey, vae)
                            cached_results[(idx, "inpaint")] = (ikey, ihit)
                            cache_total += 1
                            if ihit is not None:
                                cache_hits += 1
                            else:
                                has_vae_miss = True
                                missing_items.append(("video", data, height // 16, width // 16))

        check_interrupted()
        reserve_bytes = (
            _estimate_vae_reserve_bytes(missing_items, vae_tiling, vae_tile_batch, getattr(vae, "vae_dtype", None))
            if has_vae_miss
            else None
        )
        vae_ctx = (
            _fast_vae_context(vae, vae_tiling, vae_tile_batch, vae_fp16_accum, stats, reserve_bytes=reserve_bytes)
            if has_vae_miss
            else contextlib.nullcontext()
        )
        with vae_ctx:
            t_vae_enc0 = time.perf_counter()
            for idx, item in enumerate(pending_vae):
                check_interrupted()
                kind = item[0]
                if kind == "image":
                    _, data, lh, lw, _ = item
                    job_end = _next_vae_range()
                    key, hit = cached_results[(idx, "main")]
                    if hit is not None:
                        z = hit
                    else:
                        z = vae.encode(data)
                        _vae_cache_put(key, vae, z)
                    ref_blocks.append({"kind": "image", "latent_h": lh, "latent_w": lw, "latent": z})
                    _progress_tick(stats, job_end)
                elif kind in ("video", "video_stream"):
                    _, data, lh, lw, audio, cw, ch = item
                    job_end = _next_vae_range()
                    key, hit = cached_results[(idx, "main")]
                    if hit is not None:
                        z = hit
                    elif kind == "video_stream":
                        z = _encode_video_streamed_chunked(vae, data, cw, ch, stats=stats)
                        _vae_cache_put(key, vae, z)
                    else:
                        z = _encode_video_resized_chunked(vae, data, cw, ch, stats=stats, resize_mode=resize_mode)
                        _vae_cache_put(key, vae, z)
                    _progress_tick(stats, job_end)
                    if not seen_first_video:
                        seen_first_video = True
                        if (cw, ch) == (width, height) and active_fill_mask_path is None:
                            first_video_latent = z
                        elif encode_inpaint_latent:
                            job_end = _next_vae_range()
                            ikey, ihit = cached_results[(idx, "inpaint")]
                            if ihit is not None:
                                first_video_latent = ihit
                            elif kind == "video_stream":
                                first_video_latent = _encode_video_streamed_chunked(
                                    vae, data, width, height, stats=stats,
                                    fill_mask_path=active_fill_mask_path, fill_mask_erode=erode_val,
                                )
                                _vae_cache_put(ikey, vae, first_video_latent)
                            else:
                                first_video_latent = _encode_video_resized_chunked(
                                    vae, data, width, height, stats=stats, resize_mode=resize_mode,
                                    fill_mask_path=active_fill_mask_path, fill_mask_erode=erode_val,
                                )
                                _vae_cache_put(ikey, vae, first_video_latent)
                            _progress_tick(stats, job_end)
                    audio_latent, ref_audio_t = (None, 0)
                    if audio is not None and audio_vae is not None:
                        audio_latent, ref_audio_t = _encode_ref_audio(audio_vae, audio)
                    ref_blocks.append({
                        "kind": "video_audio" if ref_audio_t else "video",
                        "latent_t": z.shape[2],
                        "latent_h": lh,
                        "latent_w": lw,
                        "ref_audio_t": ref_audio_t,
                        "latent": z,
                        "audio_latent": audio_latent,
                    })
                elif kind == "audio":
                    _, _, _, _, audio = item
                    job_end = _next_vae_range()
                    audio_latent, ref_audio_t = _encode_ref_audio(audio_vae, audio)
                    ref_blocks.append({"kind": "audio", "ref_audio_t": ref_audio_t, "audio_latent": audio_latent})
                    _progress_tick(stats, job_end)
            if vae is not None and has_vae_miss:
                _cuda_sync(vae.device)
            vae_enc_s = time.perf_counter() - t_vae_enc0
        _progress_tick(stats, 100)

        t_vae = time.perf_counter()

        if ref_blocks:
            cond = node_helpers.conditioning_set_values(cond, {"minimax_refs": ref_blocks})

        if first_video_latent is not None:
            ref_video_latent = {"samples": first_video_latent}
        else:
            ref_video_latent = {"samples": latent["samples"].tensors[0]}

        with _VAE_LATENT_CACHE_LOCK:
            cache_mb = sum(t.numel() * t.element_size() for _, t in _VAE_LATENT_CACHE.values()) / 1e6
        with _QWEN_VIT_CACHE_LOCK:
            vit_mb = _QWEN_VIT_CACHE_BYTES / (1024 * 1024)
        dev = torch.device(vae.device) if vae is not None else torch.device(comfy.model_management.get_torch_device())
        if dev.type == "cuda" and torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(dev.index if dev.index is not None else 0)
        else:
            gpu_name = "cpu"
        vit_hits = int(stats.get("vit_cache_hits", 0))
        vit_tot = int(stats.get("vit_cache_total", 0))
        vit_hit = vit_tot > 0 and vit_hits == vit_tot
        logger.info(
            "[MiniMaxH3FastRef] VAE cache: %d/%d hit (%.1f MB); ViT cache: %d/%d hit (%.1f MiB)",
            cache_hits, cache_total, cache_mb, vit_hits, vit_tot, vit_mb,
        )
        logger.info(
            "[MiniMaxH3FastRef] [%s] prep=%.2fs clip=%.2fs(load=%.2f vit=%.2f lm=%.2f tok=%d q=%d %s) "
            "vae=%.2fs(load=%.2f enc=%.2f dtype=%s fp16c3d=%s mode=%s b=%d) total=%.2fs",
            gpu_name,
            t_prep - t0,
            t_clip - t_prep, stats["clip_load"], stats["vit"], stats["lm"], stats["seq_len"], stats["quant_layers"], clip_mem,
            t_vae - t_clip, stats["vae_load"], vae_enc_s, stats["vae_dtype"], stats["fp16_conv3d"],
            stats["eff_mode"], stats["eff_batch"],
            t_vae - t0,
        )
        qwen_s = t_clip - t_prep
        eff_mode = str(stats.get("eff_mode") or vae_tiling)
        vit_part = " \u2022 vit hit" if vit_hit else ""
        if cache_total == 0:
            if vit_hit:
                st_text, st_tone = f"vit hit \u2022 qwen {qwen_s:.1f}s", "ok"
            else:
                st_text, st_tone = f"qwen {qwen_s:.1f}s \u2022 no refs", "info"
        elif not has_vae_miss:
            st_text, st_tone = f"vae hit{vit_part} \u2022 qwen {qwen_s:.1f}s", "ok"
        elif eff_mode != vae_tiling:
            st_text, st_tone = f"vae {vae_enc_s:.1f}s ({eff_mode}){vit_part} \u2022 qwen {qwen_s:.1f}s", "warn"
        else:
            st_text, st_tone = f"vae {vae_enc_s:.1f}s ({eff_mode}){vit_part} \u2022 qwen {qwen_s:.1f}s", "info"
        return io.NodeOutput(cond, latent, ref_video_latent, ui={"minimax_status": [{"text": st_text, "tone": st_tone}]})
