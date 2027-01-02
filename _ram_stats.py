"""True non-reclaimable RAM + lightweight cached NVML GPU statistics and ComfyUI PromptServer route."""

from __future__ import annotations

import os
import time
import warnings
from typing import Any

_ROUTES_REGISTERED = False
_CGROUP_V1_UNLIMITED = 10**15
_NVML_RETRY_COOLDOWN_SEC = 30.0

# Cached NVML handle state (zero background threads, zero WS push loop, lazy init on first GPU poll).
_NVML_INIT_DONE = False
_NVML_MOD: Any = None
_NVML_HANDLE: Any = None
_NVML_GPU_NAME: str | None = None
_NVML_POWER_LIMIT_W: float | None = None
_NVML_LOGICAL_IDX: int | None = None
_NVML_RETRY_AFTER: float = 0.0


def reset_gpu_stats_cache() -> None:
    """Reset cached NVML state (used by unit tests)."""
    global _NVML_INIT_DONE, _NVML_MOD, _NVML_HANDLE, _NVML_GPU_NAME, _NVML_POWER_LIMIT_W, _NVML_LOGICAL_IDX, _NVML_RETRY_AFTER
    _NVML_INIT_DONE = False
    _NVML_MOD = None
    _NVML_HANDLE = None
    _NVML_GPU_NAME = None
    _NVML_POWER_LIMIT_W = None
    _NVML_LOGICAL_IDX = None
    _NVML_RETRY_AFTER = 0.0


def _invalidate_nvml_handle_with_cooldown() -> None:
    """Clear a failed NVML handle and enforce a cooldown before attempting re-initialization."""
    global _NVML_INIT_DONE, _NVML_MOD, _NVML_HANDLE, _NVML_GPU_NAME, _NVML_POWER_LIMIT_W, _NVML_LOGICAL_IDX, _NVML_RETRY_AFTER
    _NVML_INIT_DONE = False
    _NVML_MOD = None
    _NVML_HANDLE = None
    _NVML_GPU_NAME = None
    _NVML_POWER_LIMIT_W = None
    _NVML_LOGICAL_IDX = None
    _NVML_RETRY_AFTER = time.monotonic() + _NVML_RETRY_COOLDOWN_SEC


def _resolve_active_cuda_index() -> int | None:
    """Return active logical CUDA device index (reusing _ffmpeg._active_cuda_index)."""
    try:
        try:
            from ._ffmpeg import _active_cuda_index
        except ImportError:
            from _ffmpeg import _active_cuda_index
        return _active_cuda_index()
    except Exception:
        try:
            import torch

            return 0 if torch.cuda.is_available() else None
        except Exception:
            return None


def _resolve_nvml_handle(pynvml_mod: Any, logical_idx: int) -> Any:
    """Resolve physical NVML handle for logical CUDA index, respecting CUDA_VISIBLE_DEVICES."""
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if cvd:
        entries = [part.strip() for part in cvd.split(",") if part.strip()]
        if 0 <= logical_idx < len(entries):
            token = entries[logical_idx]
            if token.startswith(("GPU-", "MIG-")):
                return pynvml_mod.nvmlDeviceGetHandleByUUID(token.encode("utf-8"))
            try:
                return pynvml_mod.nvmlDeviceGetHandleByIndex(int(token))
            except ValueError:
                pass
    return pynvml_mod.nvmlDeviceGetHandleByIndex(logical_idx)


def _ensure_nvml_handle() -> bool:
    """Lazily initialize NVML and cache the active GPU handle once (with cooldown retry after reset)."""
    global _NVML_INIT_DONE, _NVML_MOD, _NVML_HANDLE, _NVML_GPU_NAME, _NVML_POWER_LIMIT_W, _NVML_LOGICAL_IDX, _NVML_RETRY_AFTER
    if _NVML_INIT_DONE:
        return _NVML_HANDLE is not None
    was_retry = _NVML_RETRY_AFTER > 0.0
    if was_retry and time.monotonic() < _NVML_RETRY_AFTER:
        return False
    _NVML_INIT_DONE = True
    _NVML_RETRY_AFTER = 0.0

    logical_idx = _resolve_active_cuda_index()
    if logical_idx is None:
        return False
    _NVML_LOGICAL_IDX = int(logical_idx)

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            import pynvml  # type: ignore[import-untyped]
    except Exception:
        return False

    try:
        pynvml.nvmlInit()
        handle = _resolve_nvml_handle(pynvml, _NVML_LOGICAL_IDX)
    except Exception:
        if was_retry:
            _invalidate_nvml_handle_with_cooldown()
        return False

    _NVML_MOD = pynvml
    _NVML_HANDLE = handle

    try:
        raw_name = pynvml.nvmlDeviceGetName(handle)
        _NVML_GPU_NAME = raw_name.decode("utf-8", errors="replace") if isinstance(raw_name, bytes) else str(raw_name)
    except Exception:
        _NVML_GPU_NAME = None

    try:
        _NVML_POWER_LIMIT_W = round(float(pynvml.nvmlDeviceGetEnforcedPowerLimit(handle)) / 1000.0, 1)
    except Exception:
        try:
            _NVML_POWER_LIMIT_W = round(float(pynvml.nvmlDeviceGetPowerManagementLimit(handle)) / 1000.0, 1)
        except Exception:
            _NVML_POWER_LIMIT_W = None

    return True


def get_gpu_stats() -> dict[str, Any] | None:
    """Query cached NVML device handle for GPU%, VRAM, Temp, and Power (returns None if unavailable)."""
    if not _ensure_nvml_handle():
        return None

    nvml = _NVML_MOD
    handle = _NVML_HANDLE

    util_pct: int | None = None
    try:
        util = nvml.nvmlDeviceGetUtilizationRates(handle)
        util_pct = int(util.gpu)
    except Exception:
        pass

    vram_used: int | None = None
    vram_total: int | None = None
    try:
        mem = nvml.nvmlDeviceGetMemoryInfo(handle)
        vram_used = int(mem.used)
        vram_total = int(mem.total)
    except Exception:
        pass

    vram_peak: int | None = None
    try:
        import torch

        if torch.cuda.is_initialized() and _NVML_LOGICAL_IDX is not None:
            vram_peak = int(torch.cuda.max_memory_allocated(_NVML_LOGICAL_IDX))
    except Exception:
        pass

    temp_c: int | None = None
    try:
        temp_sensor = getattr(nvml, "NVML_TEMPERATURE_GPU", 0)
        temp_c = int(nvml.nvmlDeviceGetTemperature(handle, temp_sensor))
    except Exception:
        pass

    power_w: float | None = None
    try:
        power_w = round(float(nvml.nvmlDeviceGetPowerUsage(handle)) / 1000.0, 1)
    except Exception:
        pass

    if util_pct is None and vram_used is None and temp_c is None and power_w is None:
        _invalidate_nvml_handle_with_cooldown()
        return None

    return {
        "name": _NVML_GPU_NAME,
        "util_pct": util_pct,
        "vram_used_bytes": vram_used,
        "vram_total_bytes": vram_total,
        "vram_peak_bytes": vram_peak,
        "temp_c": temp_c,
        "power_w": power_w,
        "power_limit_w": _NVML_POWER_LIMIT_W,
    }


def _parse_kv_int(path: str) -> dict[str, int] | None:
    try:
        with open(path, encoding="utf-8") as f:
            out: dict[str, int] = {}
            for line in f:
                parts = line.split()
                if len(parts) >= 2:
                    try:
                        out[parts[0].rstrip(":")] = int(parts[1])
                    except ValueError:
                        pass
            return out
    except OSError:
        return None


def _read_single_int(path: str) -> int | None:
    try:
        with open(path, encoding="utf-8") as f:
            raw = f.read().strip()
        return int(raw) if raw.isdigit() else None
    except OSError:
        return None


def _read_proc_status_bytes(path: str = "/proc/self/status") -> dict[str, int] | None:
    kv = _parse_kv_int(path)
    if not kv:
        return None
    out: dict[str, int] = {}
    for src, dst in (
        ("RssAnon", "rss_anon_bytes"),
        ("VmRSS", "vm_rss_bytes"),
        ("VmHWM", "vm_hwm_bytes"),
        ("VmPin", "vm_pin_bytes"),
    ):
        if src in kv:
            out[dst] = kv[src] * 1024
    return out or None


def get_true_ram_stats(
    *,
    cgroup_v2_stat: str = "/sys/fs/cgroup/memory.stat",
    cgroup_v2_max: str = "/sys/fs/cgroup/memory.max",
    cgroup_v1_stat: str = "/sys/fs/cgroup/memory/memory.stat",
    cgroup_v1_limit: str = "/sys/fs/cgroup/memory/memory.limit_in_bytes",
    proc_meminfo: str = "/proc/meminfo",
    proc_status: str = "/proc/self/status",
) -> dict[str, Any]:
    """Return true (non-reclaimable) RAM and reclaimable page-cache bytes."""
    meminfo = _parse_kv_int(proc_meminfo)
    host_total = meminfo["MemTotal"] * 1024 if meminfo and "MemTotal" in meminfo else 0

    proc_info = _read_proc_status_bytes(proc_status)

    v2 = _parse_kv_int(cgroup_v2_stat)
    if v2 is not None and ("anon" in v2 or "file" in v2):
        anon = v2.get("anon", 0)
        shmem = v2.get("shmem", 0)
        slab_reclaim = v2.get("slab_reclaimable", 0)
        kernel = max(0, v2.get("kernel", 0) - slab_reclaim)
        real_bytes = anon + shmem + kernel
        cache_bytes = max(0, v2.get("file", 0) - shmem) + slab_reclaim
        lim = _read_single_int(cgroup_v2_max)
        limit_bytes = lim if (lim is not None and lim > 0) else host_total
        return {
            "source": "cgroup_v2",
            "real_bytes": real_bytes,
            "cache_bytes": cache_bytes,
            "limit_bytes": limit_bytes,
            "breakdown": {
                "anon_bytes": anon,
                "shmem_bytes": shmem,
                "kernel_bytes": kernel,
                "slab_reclaimable_bytes": slab_reclaim,
            },
            "process": proc_info,
        }

    v1 = _parse_kv_int(cgroup_v1_stat)
    if v1 is not None and ("rss" in v1 or "cache" in v1):
        rss = v1.get("rss", 0)
        shmem = v1.get("shmem", 0)
        real_bytes = rss + shmem
        cache_bytes = max(0, v1.get("cache", 0) - shmem)
        lim = _read_single_int(cgroup_v1_limit)
        limit_bytes = lim if (lim is not None and 0 < lim < _CGROUP_V1_UNLIMITED) else host_total
        return {
            "source": "cgroup_v1",
            "real_bytes": real_bytes,
            "cache_bytes": cache_bytes,
            "limit_bytes": limit_bytes,
            "breakdown": {
                "rss_bytes": rss,
                "shmem_bytes": shmem,
            },
            "process": proc_info,
        }

    if meminfo is not None and "MemTotal" in meminfo and "MemAvailable" in meminfo:
        real_bytes = max(0, (meminfo["MemTotal"] - meminfo["MemAvailable"]) * 1024)
        cache_bytes = (meminfo.get("Buffers", 0) + meminfo.get("Cached", 0)) * 1024
        return {
            "source": "proc_meminfo",
            "real_bytes": real_bytes,
            "cache_bytes": cache_bytes,
            "limit_bytes": host_total,
            "breakdown": None,
            "process": proc_info,
        }

    try:
        import psutil

        vm = psutil.virtual_memory()
        real_bytes = max(0, int(vm.total) - int(vm.available))
        cache_bytes = int(getattr(vm, "cached", 0)) + int(getattr(vm, "buffers", 0))
        if proc_info is None:
            mi = psutil.Process(os.getpid()).memory_info()
            proc_info = {"vm_rss_bytes": int(mi.rss)}
        return {
            "source": "psutil",
            "real_bytes": real_bytes,
            "cache_bytes": cache_bytes,
            "limit_bytes": int(vm.total),
            "breakdown": None,
            "process": proc_info,
        }
    except Exception:
        return {
            "source": "unavailable",
            "real_bytes": 0,
            "cache_bytes": 0,
            "limit_bytes": 0,
            "breakdown": None,
            "process": proc_info,
        }


def register_ram_stats_routes() -> bool:
    """Register ComfyUI PromptServer endpoint for true RAM monitoring."""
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

    @routes.get("/shini_nodes/ram_stats")
    async def _minimax_ram_stats(request):
        data = get_true_ram_stats()
        if request.query.get("gpu") in ("1", "true", "yes"):
            data["gpu"] = get_gpu_stats()
        return web.json_response(data)

    _ROUTES_REGISTERED = True
    return True
