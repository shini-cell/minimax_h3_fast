"""Unit tests for _mask_cache.py (PMK1 1-bit packed mask disk cache)."""

from __future__ import annotations

import json
import os
import struct

import pytest
import torch

from _mask_cache import (
    CACHE_MAGIC,
    build_cache_key,
    cache_path,
    load_packed_masks,
    prune_cache_dir,
    save_packed_masks,
    video_identity,
)


def test_roundtrip_bit_packed_resize_and_pad(tmp_path):
    m1 = (torch.rand(5, 16, 20) > 0.5).float()
    m2 = (torch.rand(5, 16, 20) > 0.7).float()
    p = cache_path("Sapiens2SegFast", "a" * 64, base_dir=str(tmp_path))
    save_packed_masks(p, {"mask": m1, "skin": m2}, meta={"n": 5})
    assert os.path.getsize(p) < m1.numel()  # 1-bit packed << uint8 (2x masks)

    got, meta = load_packed_masks(p)
    assert meta == {"n": 5}
    assert torch.equal(got["mask"], m1)
    assert torch.equal(got["skin"], m2)

    got_up, _ = load_packed_masks(p, out_size=(32, 40))
    assert tuple(got_up["mask"].shape) == (5, 32, 40)

    got_pad, _ = load_packed_masks(p, target_frames=8)
    assert tuple(got_pad["mask"].shape) == (8, 16, 20)
    assert torch.equal(got_pad["mask"][5], got_pad["mask"][4])
    assert torch.equal(got_pad["mask"][7], got_pad["mask"][4])

    assert load_packed_masks(p, target_frames=3) is None


def test_roundtrip_u8_raw_and_empty_dict(tmp_path):
    raw = torch.randint(0, 255, (4, 1, 10, 8), dtype=torch.uint8)
    p = cache_path("ForegroundGateFast", "b" * 64, base_dir=str(tmp_path))
    save_packed_masks(p, {"packed": raw})
    got, meta = load_packed_masks(p)
    assert meta == {}
    assert got["packed"].dtype == torch.uint8
    assert torch.equal(got["packed"], raw)

    p_empty = cache_path("ForegroundGateFast", "e" * 64, base_dir=str(tmp_path))
    save_packed_masks(p_empty, {}, meta={"empty": True, "n": 4})
    assert load_packed_masks(p_empty) == ({}, {"empty": True, "n": 4})


def test_corrupt_or_truncated_returns_none(tmp_path):
    p = cache_path("Test", "c" * 64, base_dir=str(tmp_path))
    os.makedirs(os.path.dirname(p), exist_ok=True)

    # Bad magic
    with open(p, "wb") as f:
        f.write(b"BAD!")
    assert load_packed_masks(p) is None

    # Invalid JSON header
    with open(p, "wb") as f:
        hdr = b"{not-json"
        f.write(struct.pack("<4sI", CACHE_MAGIC, len(hdr)) + hdr)
    assert load_packed_masks(p) is None

    # Zero-dim item header
    with open(p, "wb") as f:
        hdr = json.dumps({"meta": {}, "items": [{"name": "m", "shape": [0, 8, 8], "dtype": "bit", "nbytes": 0}]}).encode()
        f.write(struct.pack("<4sI", CACHE_MAGIC, len(hdr)) + hdr)
    assert load_packed_masks(p) is None

    # Truncated payload
    raw = torch.randint(0, 255, (3, 1, 8, 8), dtype=torch.uint8)
    save_packed_masks(p, {"packed": raw})
    with open(p, "r+b") as f:
        f.truncate(os.path.getsize(p) - 5)
    assert load_packed_masks(p) is None


def test_atomic_write_leaves_no_partial_on_error(tmp_path, monkeypatch):
    p = cache_path("Test", "d" * 64, base_dir=str(tmp_path))

    def boom(*a, **kw):
        raise RuntimeError("disk full")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(RuntimeError, match="disk full"):
        save_packed_masks(p, {"m": torch.zeros(2, 8, 8)})
    assert not os.path.exists(p)
    assert list(tmp_path.rglob("*.tmp")) == []


def test_video_identity_path_invalidation_and_missing(tmp_path):
    vid = tmp_path / "clip.mp4"
    vid.write_bytes(b"1234")
    id1 = video_identity(str(vid), None)
    vid.write_bytes(b"123456")
    id2 = video_identity(str(vid), None)
    assert id1 is not None and id2 is not None
    assert id1 != id2
    assert build_cache_key("N", {"v": id1}) != build_cache_key("N", {"v": id2})

    assert video_identity(str(tmp_path / "missing.mp4"), None) is None
    assert video_identity(None, None) is None

    img1 = torch.zeros(6, 8, 8, 3)
    img2 = img1.clone()
    img2[4:] = 1.0  # padded tail differs, active_frames=4 matches
    assert video_identity(None, img1, active_frames=4) == video_identity(None, img2, active_frames=4)


def test_prune_cache_dir_lru(tmp_path):
    d = tmp_path / "Node"
    d.mkdir()
    for i, t in enumerate([10, 20, 30]):
        f = d / f"{i}.pmk"
        f.write_bytes(b"x" * 100)
        os.utime(f, (t, t))
    freed = prune_cache_dir(str(tmp_path), max_bytes=200)
    assert freed == 100
    assert not (d / "0.pmk").exists()
    assert (d / "1.pmk").exists() and (d / "2.pmk").exists()
