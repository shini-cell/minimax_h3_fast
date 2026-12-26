"""Lossless 1-bit packed PMK1 disk cache for binary mask pipeline nodes."""

from __future__ import annotations

import hashlib
import json
import math
import os
import struct
import tempfile
import threading
import zlib
from collections.abc import Callable, Iterable
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

CACHE_MAGIC: bytes = b"PMK1"
_HEADER_STRUCT = struct.Struct("<4sI")
DEFAULT_MAX_CACHE_BYTES: int = 2 * 1024**3


def get_cache_root(base_dir: str | None = None) -> str:
    if base_dir is not None:
        return base_dir
    import folder_paths

    return os.path.join(folder_paths.get_user_directory(), "minimax_mask_cache")


def get_cache_dir(node_name: str, base_dir: str | None = None) -> str:
    return os.path.join(get_cache_root(base_dir), node_name)


def cache_path(node_name: str, key: str, base_dir: str | None = None) -> str:
    return os.path.join(get_cache_dir(node_name, base_dir), f"{key}.pmk")


def build_cache_key(node_name: str, params: dict[str, Any]) -> str:
    payload = json.dumps({"node": node_name, "v": 1, "params": params}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def model_patches_key(model: Any) -> str:
    """Return patches_uuid only when patches are attached so unpatched models hit disk cache across restarts."""
    if getattr(model, "patches", None) or getattr(model, "object_patches", None):
        return str(getattr(model, "patches_uuid", "") or "")
    return ""


def video_identity(
    source_video_path: str | None,
    image: torch.Tensor | None,
    *,
    target_fps: float = 0.0,
    skip_first_frames: int = 0,
    frame_load_cap: int = 0,
    active_frames: int = 0,
) -> dict[str, Any] | None:
    """Return deterministic video identity dict, or None when unavailable/missing."""
    timing = {
        "target_fps": round(float(target_fps), 4),
        "skip_first_frames": int(skip_first_frames),
        "frame_load_cap": int(frame_load_cap),
        "active_frames": int(active_frames),
    }
    raw_path = str(source_video_path).strip() if source_video_path else ""
    if raw_path:
        abspath = os.path.abspath(raw_path)
        try:
            st = os.stat(abspath)
        except OSError:
            return None
        return {"mode": "path", "path": abspath, "size": int(st.st_size), "mtime_ns": int(st.st_mtime_ns), **timing}

    if image is None or image.ndim < 3:
        return None
    b, h, w = int(image.shape[0]), int(image.shape[1]), int(image.shape[2])
    eff_b = b if active_frames <= 0 else min(int(active_frames), b)
    if eff_b <= 0:
        return None
    hasher = hashlib.sha256()
    for idx in sorted({0, eff_b // 2, eff_b - 1}):
        sl = image[idx, :, :, :3] if image.ndim >= 4 else image[idx]
        arr_u8 = (sl.detach().cpu().float().clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).numpy()
        hasher.update(np.ascontiguousarray(arr_u8).tobytes())
    return {"mode": "tensor", "shape": [eff_b, h, w], "digest": hasher.hexdigest(), **timing}


def resize_mask_chunked(mask: torch.Tensor, out_size: tuple[int, int], *, chunk_size: int = 16) -> torch.Tensor:
    """Bilinearly resize [N, H, W] mask in chunks to limit peak temporary RAM."""
    n, h, w = int(mask.shape[0]), int(mask.shape[1]), int(mask.shape[2])
    oh, ow = int(out_size[0]), int(out_size[1])
    if (h, w) == (oh, ow):
        return mask
    out = torch.empty((n, oh, ow), dtype=torch.float32, device=mask.device)
    for s in range(0, n, max(1, int(chunk_size))):
        e = min(s + max(1, int(chunk_size)), n)
        chunk = mask[s:e].to(dtype=torch.float32).unsqueeze(1)
        out[s:e] = F.interpolate(chunk, size=(oh, ow), mode="bilinear", align_corners=False)[:, 0]
    return out


def _decompress_zlib_exact(chunk: memoryview, expected_len: int) -> bytes | None:
    if expected_len < 0:
        return None
    try:
        dec = zlib.decompressobj()
        raw = dec.decompress(chunk, expected_len + 1)
        raw += dec.flush()
    except zlib.error:
        return None
    if len(raw) != expected_len or not dec.eof or dec.unconsumed_tail or dec.unused_data:
        return None
    return raw


def save_packed_masks(
    path: str,
    masks: dict[str, torch.Tensor | np.ndarray | bytes | bytearray | memoryview],
    *,
    meta: dict[str, Any] | None = None,
    compress_u8: bool = False,
    prune_base_dir: str | None = None,
    max_bytes: int = DEFAULT_MAX_CACHE_BYTES,
) -> str:
    """Atomically write binary masks (1-bit), uint8 tensors (raw or u8_zlib), or zlib_blob bytes to PMK1."""
    items: list[dict[str, Any]] = []
    payloads: list[bytes] = []
    for name, val in masks.items():
        if isinstance(val, (bytes, bytearray, memoryview)):
            raw_bytes = bytes(val)
            buf = zlib.compress(raw_bytes, level=1)
            shape = [len(raw_bytes)]
            dtype_tag = "zlib_blob"
        else:
            if isinstance(val, torch.Tensor):
                arr = val.detach().cpu().numpy()
            else:
                arr = np.asarray(val)
            shape = [int(d) for d in arr.shape]
            if arr.dtype == np.uint8:
                raw_bytes = np.ascontiguousarray(arr).tobytes()
                if compress_u8:
                    buf = zlib.compress(raw_bytes, level=1)
                    dtype_tag = "u8_zlib"
                else:
                    buf = raw_bytes
                    dtype_tag = "u8_raw"
            else:
                packed = np.packbits((arr > 0.5).astype(np.uint8), axis=None)
                buf = packed.tobytes()
                dtype_tag = "bit"
        items.append({"name": name, "shape": shape, "dtype": dtype_tag, "nbytes": len(buf)})
        payloads.append(buf)

    header_bytes = json.dumps({"meta": meta or {}, "items": items}, separators=(",", ":")).encode("utf-8")
    parent = os.path.dirname(path) or "."
    os.makedirs(parent, exist_ok=True)
    tmp_path = ""
    try:
        with tempfile.NamedTemporaryFile(dir=parent, suffix=".tmp", delete=False) as tf:
            tmp_path = tf.name
            tf.write(_HEADER_STRUCT.pack(CACHE_MAGIC, len(header_bytes)))
            tf.write(header_bytes)
            for buf in payloads:
                tf.write(buf)
            tf.flush()
        os.replace(tmp_path, path)
        tmp_path = ""
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    if prune_base_dir is not None:
        prune_cache_dir(prune_base_dir, max_bytes=max_bytes)
    return path


def load_packed_masks(
    path: str,
    *,
    out_size: tuple[int, int] | None = None,
    target_frames: int = 0,
    device: torch.device | None = None,
) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """Load a PMK1 file, returning None on missing/corrupt/truncated files or frame mismatch."""
    if not os.path.isfile(path):
        return None
    try:
        with open(path, "rb") as f:
            raw_hdr = f.read(_HEADER_STRUCT.size)
            if len(raw_hdr) != _HEADER_STRUCT.size:
                return None
            magic, hdr_len = _HEADER_STRUCT.unpack(raw_hdr)
            if magic != CACHE_MAGIC or hdr_len <= 0:
                return None
            hdr_bytes = f.read(hdr_len)
            if len(hdr_bytes) != hdr_len:
                return None
            header = json.loads(hdr_bytes.decode("utf-8"))
            items = header.get("items")
            meta = header.get("meta", {})
            if not isinstance(items, list) or not isinstance(meta, dict):
                return None
            payload = f.read()
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, struct.error, ValueError):
        return None

    expected = 0
    for item in items:
        if not isinstance(item, dict):
            return None
        shape = item.get("shape")
        nbytes = item.get("nbytes")
        dtype_tag = item.get("dtype")
        if (
            not isinstance(shape, list)
            or not shape
            or not isinstance(nbytes, int)
            or isinstance(nbytes, bool)
            or nbytes < 0
            or dtype_tag not in ("bit", "u8_raw", "u8_zlib", "zlib_blob")
        ):
            return None
        if dtype_tag == "zlib_blob":
            if (
                len(shape) != 1
                or not isinstance(shape[0], int)
                or isinstance(shape[0], bool)
                or shape[0] < 0
                or shape[0] > DEFAULT_MAX_CACHE_BYTES
            ):
                return None
        elif (
            any(not isinstance(d, int) or isinstance(d, bool) or d <= 0 for d in shape)
            or math.prod(shape) <= 0
            or math.prod(shape) > DEFAULT_MAX_CACHE_BYTES
        ):
            return None
        expected += nbytes
    if len(payload) != expected:
        return None

    result: dict[str, Any] = {}
    offset = 0
    for item in items:
        name = str(item["name"])
        shape = tuple(int(d) for d in item["shape"])
        nbytes = int(item["nbytes"])
        chunk = memoryview(payload)[offset : offset + nbytes]
        offset += nbytes
        dtype_tag = item["dtype"]
        if dtype_tag == "zlib_blob":
            raw = _decompress_zlib_exact(chunk, shape[0])
            if raw is None:
                return None
            result[name] = raw
            continue
        if dtype_tag == "u8_raw":
            if len(shape) == 3 and target_frames > 0 and target_frames < shape[0]:
                return None
            numel = math.prod(shape)
            if len(chunk) != numel:
                return None
            t = torch.from_numpy(np.frombuffer(chunk, dtype=np.uint8).copy().reshape(shape))
        elif dtype_tag == "u8_zlib":
            if len(shape) == 3 and target_frames > 0 and target_frames < shape[0]:
                return None
            numel = math.prod(shape)
            raw = _decompress_zlib_exact(chunk, numel)
            if raw is None:
                return None
            t = torch.from_numpy(np.frombuffer(raw, dtype=np.uint8).copy().reshape(shape))
        else:
            numel = math.prod(shape)
            need_bytes = (numel + 7) // 8
            if len(chunk) != need_bytes:
                return None
            if len(shape) == 3:
                saved_n, sh, sw = shape
                if target_frames > 0 and target_frames < saved_n:
                    return None
                final_n = target_frames if target_frames > saved_n else saved_n
                oh, ow = (int(out_size[0]), int(out_size[1])) if out_size is not None else (sh, sw)
                need_resize = (sh, sw) != (oh, ow)
                t = torch.empty((final_n, oh, ow), dtype=torch.float32)
                frame_px = sh * sw
                packed_u8 = np.frombuffer(chunk, dtype=np.uint8)
                if frame_px % 8 == 0:
                    frame_bytes = frame_px // 8
                    for s in range(0, saved_n, 16):
                        e = min(s + 16, saved_n)
                        sub = np.unpackbits(
                            packed_u8[s * frame_bytes : e * frame_bytes]
                        ).reshape(e - s, sh, sw)
                        ct = torch.from_numpy(sub).to(dtype=torch.float32)
                        if need_resize:
                            ct = F.interpolate(
                                ct.unsqueeze(1), size=(oh, ow), mode="bilinear", align_corners=False
                            )[:, 0]
                        t[s:e].copy_(ct)
                else:
                    arr_all = np.unpackbits(packed_u8, count=numel).reshape(shape)
                    for s in range(0, saved_n, 16):
                        e = min(s + 16, saved_n)
                        ct = torch.from_numpy(arr_all[s:e]).to(dtype=torch.float32)
                        if need_resize:
                            ct = F.interpolate(
                                ct.unsqueeze(1), size=(oh, ow), mode="bilinear", align_corners=False
                            )[:, 0]
                        t[s:e].copy_(ct)
                if final_n > saved_n:
                    t[saved_n:] = t[saved_n - 1]
            else:
                arr = np.unpackbits(np.frombuffer(chunk, dtype=np.uint8), count=numel).reshape(shape)
                t = torch.from_numpy(arr.astype(np.float32, copy=True))
        if device is not None:
            t = t.to(device=device)
        result[name] = t

    try:
        os.utime(path, None)
    except OSError:
        pass
    return result, meta


def prune_cache_dir(base_dir: str, max_bytes: int = DEFAULT_MAX_CACHE_BYTES) -> int:
    """LRU-prune *.pmk files under base_dir by mtime until total size <= max_bytes."""
    if not os.path.isdir(base_dir):
        return 0
    entries: list[tuple[float, int, str]] = []
    total = 0
    for root, _, files in os.walk(base_dir):
        for fname in files:
            if not fname.endswith(".pmk"):
                continue
            fpath = os.path.join(root, fname)
            try:
                st = os.stat(fpath)
            except OSError:
                continue
            entries.append((st.st_mtime, st.st_size, fpath))
            total += st.st_size
    if total <= max_bytes:
        return 0
    entries.sort(key=lambda x: x[0])
    freed = 0
    for _, size, fpath in entries:
        if total - freed <= max_bytes:
            break
        try:
            os.unlink(fpath)
            freed += size
        except OSError:
            continue
    return freed


CACHED_MASK_NODES: tuple[str, ...] = (
    "SAM3_DetectFast",
    "ForegroundGateFast",
    "Sapiens2SegFast",
    "RFDetrAccessoryFast",
    "SegFormerClothesFast",
)

_CACHE_STATE_LOCK = threading.Lock()
_CACHE_EPOCHS: dict[str, int] = {name: 0 for name in CACHED_MASK_NODES}
_CLEAR_HOOKS: dict[str, list[Callable[[], None]]] = {}
_GLOBAL_CLEAR_HOOKS: list[Callable[[], None]] = []
_ROUTES_REGISTERED: bool = False


def _normalize_node_name(node_name: str | None) -> str | None:
    if node_name is None:
        return None
    name = str(node_name).strip()
    if not name:
        return None
    if name not in CACHED_MASK_NODES:
        raise ValueError(f"Unknown cached mask node: {node_name!r}")
    return name


def register_clear_hook(node_name: str, fn: Callable[[], None]) -> None:
    name = _normalize_node_name(node_name)
    assert name is not None
    with _CACHE_STATE_LOCK:
        hooks = _CLEAR_HOOKS.setdefault(name, [])
        if fn not in hooks:
            hooks.append(fn)


def register_global_clear_hook(fn: Callable[[], None]) -> None:
    """Register a callback invoked only when clear_cache(None) clears all caches."""
    with _CACHE_STATE_LOCK:
        if fn not in _GLOBAL_CLEAR_HOOKS:
            _GLOBAL_CLEAR_HOOKS.append(fn)


def get_cache_epoch(node_name: str) -> int:
    name = _normalize_node_name(node_name)
    assert name is not None
    with _CACHE_STATE_LOCK:
        return int(_CACHE_EPOCHS.get(name, 0))


def file_size_safe(path: str | None) -> int:
    if not path:
        return 0
    try:
        return int(os.path.getsize(path))
    except OSError:
        return 0


def unwrap_multicombo(val: Any, default: Iterable[str]) -> list[str]:
    """Normalize ComfyUI MultiCombo input (list[str], {'__value__': list[str]}, or None)."""
    if val is None:
        return list(default)
    if isinstance(val, dict) and "__value__" in val:
        val = val["__value__"]
        if val is None:
            return list(default)
    if isinstance(val, str):
        return [val] if val else []
    return list(val)


def make_cache_ui(status: str, elapsed_ms: float, cache_bytes: int = 0) -> dict[str, list[dict[str, Any]]]:
    return {
        "minimax_cache": [
            {
                "status": str(status),
                "elapsed_ms": round(max(0.0, float(elapsed_ms)), 1),
                "bytes": max(0, int(cache_bytes)),
            }
        ]
    }


def format_duration_short(elapsed_s: float) -> str:
    ms = max(0.0, float(elapsed_s) * 1000.0)
    if ms < 1000.0:
        return f"{round(ms)}ms"
    return f"{ms / 1000.0:.1f}s"


def format_bytes_short(nbytes: int) -> str:
    n = max(0, int(nbytes))
    if n < 1024:
        return f"{n}B"
    if n < 1024 * 1024:
        return f"{n / 1024.0:.0f}KB"
    if n < 1024 * 1024 * 1024:
        return f"{n / (1024.0 * 1024.0):.1f}MB"
    return f"{n / (1024.0 * 1024.0 * 1024.0):.2f}GB"


def make_status_ui(text: str, tone: str = "info", detail: str | None = None) -> dict[str, list[dict[str, str]]]:
    entry: dict[str, str] = {"text": str(text), "tone": str(tone)}
    if detail:
        entry["detail"] = str(detail)
    return {"minimax_status": [entry]}


def preview_with_status(preview: Any, text: str, tone: str = "info") -> Any:
    """Attach minimax_status to a ui.PreviewVideo while preserving isinstance and as_dict()."""
    orig_as_dict = preview.as_dict
    entry = [{"text": str(text), "tone": str(tone)}]

    def _as_dict() -> dict[str, Any]:
        d = dict(orig_as_dict())
        d["minimax_status"] = entry
        return d

    preview.as_dict = _as_dict
    return preview


def get_cache_stats(node_name: str | None = None, base_dir: str | None = None) -> dict[str, Any]:
    target = _normalize_node_name(node_name)
    targets = (target,) if target is not None else CACHED_MASK_NODES
    root = get_cache_root(base_dir)
    nodes: dict[str, dict[str, int]] = {}
    total_files = 0
    total_bytes = 0
    for name in targets:
        d = os.path.join(root, name)
        n_files = 0
        n_bytes = 0
        if os.path.isdir(d):
            try:
                with os.scandir(d) as it:
                    for entry in it:
                        if not entry.name.endswith(".pmk") or not entry.is_file():
                            continue
                        try:
                            st = entry.stat()
                        except OSError:
                            continue
                        n_files += 1
                        n_bytes += int(st.st_size)
            except OSError:
                pass
        nodes[name] = {"files": n_files, "bytes": n_bytes}
        total_files += n_files
        total_bytes += n_bytes
    return {"total_files": total_files, "total_bytes": total_bytes, "nodes": nodes}


def clear_cache(node_name: str | None = None, base_dir: str | None = None) -> dict[str, Any]:
    target = _normalize_node_name(node_name)
    targets = (target,) if target is not None else CACHED_MASK_NODES
    root = get_cache_root(base_dir)
    cleared_files = 0
    freed_bytes = 0
    for name in targets:
        d = os.path.join(root, name)
        if os.path.isdir(d):
            try:
                with os.scandir(d) as it:
                    for entry in it:
                        if not entry.name.endswith(".pmk") or not entry.is_file():
                            continue
                        try:
                            size = int(entry.stat().st_size)
                        except OSError:
                            size = 0
                        try:
                            os.unlink(entry.path)
                            cleared_files += 1
                            freed_bytes += size
                        except OSError:
                            continue
            except OSError:
                pass
        with _CACHE_STATE_LOCK:
            _CACHE_EPOCHS[name] = int(_CACHE_EPOCHS.get(name, 0)) + 1
            hooks = list(_CLEAR_HOOKS.get(name, ()))
        for fn in hooks:
            fn()
    if target is None:
        with _CACHE_STATE_LOCK:
            global_hooks = list(_GLOBAL_CLEAR_HOOKS)
        for fn in global_hooks:
            fn()
    return {
        "scope": target or "all",
        "cleared_files": cleared_files,
        "freed_bytes": freed_bytes,
    }


def register_mask_cache_routes() -> bool:
    """Register ComfyUI PromptServer endpoints for mask cache stats and clearing."""
    global _ROUTES_REGISTERED
    if _ROUTES_REGISTERED:
        return True
    try:
        from aiohttp import web
        from server import PromptServer
    except Exception:
        return False

    instance = getattr(PromptServer, "instance", None)
    routes = getattr(instance, "routes", None)
    if routes is None:
        return False

    @routes.get("/minimax_h3_fast/mask_cache/stats")
    async def _minimax_mask_cache_stats(request):
        node = request.query.get("node")
        try:
            data = get_cache_stats(node)
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400)
        return web.json_response(data)

    @routes.post("/minimax_h3_fast/mask_cache/clear")
    async def _minimax_mask_cache_clear(request):
        node = request.query.get("node")
        try:
            body = await request.json()
            if isinstance(body, dict):
                node = body.get("node") or node
        except Exception:
            pass
        try:
            data = clear_cache(node)
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400)
        return web.json_response(data)

    _ROUTES_REGISTERED = True
    return True
