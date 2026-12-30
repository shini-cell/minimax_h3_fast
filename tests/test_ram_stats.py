"""Tests for true RAM stats (cgroup v2, cgroup v1, /proc/meminfo, process status)."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from _ram_stats import get_true_ram_stats

GIB = 1024**3


def test_cgroup_v2_excludes_shmem_and_slab_reclaimable(tmp_path):
    stat = tmp_path / "memory.stat"
    stat.write_text(
        "\n".join([
            f"anon {10 * GIB}",
            f"shmem {2 * GIB}",
            f"kernel {3 * GIB}",
            f"slab_reclaimable {1 * GIB}",
            f"file {22 * GIB}",
        ]) + "\n",
        encoding="utf-8",
    )
    mmax = tmp_path / "memory.max"
    mmax.write_text(str(128 * GIB), encoding="utf-8")
    pstat = tmp_path / "status"
    pstat.write_text(
        f"RssAnon:\t{8 * 1024 * 1024} kB\nVmRSS:\t{12 * 1024 * 1024} kB\nVmHWM:\t{15 * 1024 * 1024} kB\n",
        encoding="utf-8",
    )

    out = get_true_ram_stats(
        cgroup_v2_stat=str(stat),
        cgroup_v2_max=str(mmax),
        cgroup_v1_stat=str(tmp_path / "none1"),
        cgroup_v1_limit=str(tmp_path / "none2"),
        proc_meminfo=str(tmp_path / "none3"),
        proc_status=str(pstat),
    )

    assert out["source"] == "cgroup_v2"
    # real = anon(10) + shmem(2) + (kernel(3) - slab_reclaimable(1)) = 14 GiB
    assert out["real_bytes"] == 14 * GIB
    # cache = (file(22) - shmem(2)) + slab_reclaimable(1) = 21 GiB
    assert out["cache_bytes"] == 21 * GIB
    assert out["limit_bytes"] == 128 * GIB
    assert out["breakdown"]["kernel_bytes"] == 2 * GIB
    assert out["process"]["rss_anon_bytes"] == 8 * GIB
    assert out["process"]["vm_hwm_bytes"] == 15 * GIB


def test_cgroup_v2_max_falls_back_to_proc_meminfo_total(tmp_path):
    stat = tmp_path / "memory.stat"
    stat.write_text(f"anon {4 * GIB}\nfile {10 * GIB}\n", encoding="utf-8")
    mmax = tmp_path / "memory.max"
    mmax.write_text("max\n", encoding="utf-8")
    meminfo = tmp_path / "meminfo"
    meminfo.write_text(f"MemTotal: {64 * 1024 * 1024} kB\nMemAvailable: {50 * 1024 * 1024} kB\n", encoding="utf-8")

    out = get_true_ram_stats(
        cgroup_v2_stat=str(stat),
        cgroup_v2_max=str(mmax),
        cgroup_v1_stat=str(tmp_path / "none1"),
        cgroup_v1_limit=str(tmp_path / "none2"),
        proc_meminfo=str(meminfo),
        proc_status=str(tmp_path / "none4"),
    )

    assert out["source"] == "cgroup_v2"
    assert out["limit_bytes"] == 64 * GIB
    assert out["real_bytes"] == 4 * GIB
    assert out["cache_bytes"] == 10 * GIB


def test_cgroup_v1_math(tmp_path):
    stat = tmp_path / "v1.stat"
    stat.write_text(f"rss {6 * GIB}\nshmem {1 * GIB}\ncache {11 * GIB}\n", encoding="utf-8")
    lim = tmp_path / "v1.lim"
    lim.write_text(str(64 * GIB), encoding="utf-8")

    out = get_true_ram_stats(
        cgroup_v2_stat=str(tmp_path / "none0"),
        cgroup_v2_max=str(tmp_path / "none1"),
        cgroup_v1_stat=str(stat),
        cgroup_v1_limit=str(lim),
        proc_meminfo=str(tmp_path / "none2"),
        proc_status=str(tmp_path / "none3"),
    )

    assert out["source"] == "cgroup_v1"
    assert out["real_bytes"] == 7 * GIB
    assert out["cache_bytes"] == 10 * GIB
    assert out["limit_bytes"] == 64 * GIB


def test_proc_meminfo_fallback(tmp_path):
    meminfo = tmp_path / "meminfo"
    meminfo.write_text(
        "\n".join([
            f"MemTotal: {32 * 1024 * 1024} kB",
            f"MemAvailable: {20 * 1024 * 1024} kB",
            f"Buffers: {1 * 1024 * 1024} kB",
            f"Cached: {9 * 1024 * 1024} kB",
        ]) + "\n",
        encoding="utf-8",
    )

    out = get_true_ram_stats(
        cgroup_v2_stat=str(tmp_path / "none0"),
        cgroup_v2_max=str(tmp_path / "none1"),
        cgroup_v1_stat=str(tmp_path / "none2"),
        cgroup_v1_limit=str(tmp_path / "none3"),
        proc_meminfo=str(meminfo),
        proc_status=str(tmp_path / "none4"),
    )

    assert out["source"] == "proc_meminfo"
    assert out["real_bytes"] == 12 * GIB
    assert out["cache_bytes"] == 10 * GIB
    assert out["limit_bytes"] == 32 * GIB


def test_host_default_call_returns_valid_schema():
    out = get_true_ram_stats()
    assert out["source"] in {"cgroup_v2", "cgroup_v1", "proc_meminfo", "psutil", "unavailable"}
    assert out["real_bytes"] >= 0
    assert out["cache_bytes"] >= 0
    assert out["limit_bytes"] >= 0
