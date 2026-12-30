"""True non-reclaimable RAM statistics and ComfyUI PromptServer route."""

from __future__ import annotations

import os
from typing import Any

_ROUTES_REGISTERED = False
_CGROUP_V1_UNLIMITED = 10**15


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

    @routes.get("/minimax_h3_fast/ram_stats")
    async def _minimax_ram_stats(request):
        return web.json_response(get_true_ram_stats())

    _ROUTES_REGISTERED = True
    return True
