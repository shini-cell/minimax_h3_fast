"""Unit tests for _mask_cache.py (PMK1 1-bit packed mask disk cache)."""

from __future__ import annotations

import json
import os
import struct

import pytest
import torch

from _mask_cache import (
    CACHED_MASK_NODES,
    CACHE_MAGIC,
    build_cache_key,
    cache_path,
    clear_cache,
    get_cache_epoch,
    get_cache_stats,
    load_packed_masks,
    make_cache_ui,
    prune_cache_dir,
    register_clear_hook,
    register_mask_cache_routes,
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


def test_roundtrip_u8_zlib_and_zlib_blob(tmp_path):
    preds = torch.randint(0, 29, (6, 32, 24), dtype=torch.uint8)
    preds[:, :10, :] = 0
    p_u8 = cache_path("Sapiens2SegFast", "u" * 64, base_dir=str(tmp_path))
    save_packed_masks(p_u8, {"preds": preds}, meta={"saved_n": 6}, compress_u8=True)
    got, meta = load_packed_masks(p_u8, target_frames=8)
    assert meta == {"saved_n": 6}
    assert got["preds"].dtype == torch.uint8
    assert torch.equal(got["preds"], preds)
    assert load_packed_masks(p_u8, target_frames=4) is None

    blob = b"rfdetr-sparse-payload" * 100
    p_blob = cache_path("RFDetrAccessoryFast", "z" * 64, base_dir=str(tmp_path))
    save_packed_masks(p_blob, {"dets": blob}, meta={"min_thresh": 0.15})
    assert os.path.getsize(p_blob) < len(blob)
    got_b, meta_b = load_packed_masks(p_blob)
    assert meta_b == {"min_thresh": 0.15}
    assert got_b["dets"] == blob

    p_empty_b = cache_path("RFDetrAccessoryFast", "0" * 64, base_dir=str(tmp_path))
    save_packed_masks(p_empty_b, {"dets": b""}, meta={"min_thresh": 0.15})
    got_eb, _ = load_packed_masks(p_empty_b)
    assert got_eb["dets"] == b""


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

    # Corrupt zlib stream & wrong uncompressed length & trailing bytes
    import zlib

    bad_zlib = b"not-a-zlib-stream"
    with open(p, "wb") as f:
        hdr = json.dumps({"meta": {}, "items": [{"name": "preds", "shape": [1, 4, 4], "dtype": "u8_zlib", "nbytes": len(bad_zlib)}]}).encode()
        f.write(struct.pack("<4sI", CACHE_MAGIC, len(hdr)) + hdr + bad_zlib)
    assert load_packed_masks(p) is None

    good_short = zlib.compress(b"abcd", level=1)
    with open(p, "wb") as f:
        hdr = json.dumps({"meta": {}, "items": [{"name": "dets", "shape": [8], "dtype": "zlib_blob", "nbytes": len(good_short)}]}).encode()
        f.write(struct.pack("<4sI", CACHE_MAGIC, len(hdr)) + hdr + good_short)
    assert load_packed_masks(p) is None

    with open(p, "wb") as f:
        hdr = json.dumps({"meta": {}, "items": [{"name": "dets", "shape": [2], "dtype": "zlib_blob", "nbytes": len(good_short)}]}).encode()
        f.write(struct.pack("<4sI", CACHE_MAGIC, len(hdr)) + hdr + good_short)
    assert load_packed_masks(p) is None

    trailing = good_short + b"junk"
    with open(p, "wb") as f:
        hdr = json.dumps({"meta": {}, "items": [{"name": "dets", "shape": [4], "dtype": "zlib_blob", "nbytes": len(trailing)}]}).encode()
        f.write(struct.pack("<4sI", CACHE_MAGIC, len(hdr)) + hdr + trailing)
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


def test_stats_and_clear_single_and_all(tmp_path):
    p_sap = cache_path("Sapiens2SegFast", "1" * 64, base_dir=str(tmp_path))
    p_rfd = cache_path("RFDetrAccessoryFast", "2" * 64, base_dir=str(tmp_path))
    save_packed_masks(p_sap, {"m": torch.zeros(2, 8, 8)})
    save_packed_masks(p_rfd, {"m": torch.ones(2, 8, 8)})
    stray = tmp_path / "Sapiens2SegFast" / "keep.txt"
    stray.write_text("keep")

    st = get_cache_stats(base_dir=str(tmp_path))
    assert st["total_files"] == 2
    assert st["nodes"]["Sapiens2SegFast"]["files"] == 1
    assert st["nodes"]["RFDetrAccessoryFast"]["files"] == 1
    assert st["total_bytes"] == os.path.getsize(p_sap) + os.path.getsize(p_rfd)

    ep_sap0 = get_cache_epoch("Sapiens2SegFast")
    ep_rfd0 = get_cache_epoch("RFDetrAccessoryFast")

    res1 = clear_cache("Sapiens2SegFast", base_dir=str(tmp_path))
    assert res1["scope"] == "Sapiens2SegFast"
    assert res1["cleared_files"] == 1
    assert not os.path.exists(p_sap)
    assert stray.exists()
    assert os.path.exists(p_rfd)
    assert get_cache_epoch("Sapiens2SegFast") == ep_sap0 + 1
    assert get_cache_epoch("RFDetrAccessoryFast") == ep_rfd0

    res2 = clear_cache(None, base_dir=str(tmp_path))
    assert res2["scope"] == "all"
    assert res2["cleared_files"] == 1
    assert not os.path.exists(p_rfd)
    assert get_cache_epoch("RFDetrAccessoryFast") == ep_rfd0 + 1
    assert get_cache_stats(base_dir=str(tmp_path))["total_files"] == 0


def test_stats_and_clear_reject_invalid_node_and_missing_dir(tmp_path):
    missing = str(tmp_path / "does_not_exist")
    assert get_cache_stats(base_dir=missing)["total_files"] == 0
    assert clear_cache(base_dir=missing)["cleared_files"] == 0

    for bad in ("../escape", "UnknownNode"):
        with pytest.raises(ValueError):
            get_cache_stats(bad, base_dir=str(tmp_path))
        with pytest.raises(ValueError):
            clear_cache(bad, base_dir=str(tmp_path))


def test_clear_cache_invokes_registered_hook(tmp_path):
    calls: list[int] = []
    hook = lambda: calls.append(1)
    register_clear_hook("SAM3_DetectFast", hook)
    clear_cache("RFDetrAccessoryFast", base_dir=str(tmp_path))
    assert len(calls) == 0
    clear_cache("SAM3_DetectFast", base_dir=str(tmp_path))
    assert len(calls) == 1
    clear_cache(None, base_dir=str(tmp_path))
    assert len(calls) == 2


def test_make_cache_ui_and_routes_guard():
    assert set(CACHED_MASK_NODES) == {
        "SAM3_DetectFast",
        "ForegroundGateFast",
        "Sapiens2SegFast",
        "RFDetrAccessoryFast",
        "SegFormerClothesFast",
    }
    assert make_cache_ui("hit", 12.345, 4096) == {
        "minimax_cache": [{"status": "hit", "elapsed_ms": 12.3, "bytes": 4096}]
    }
    assert register_mask_cache_routes() is False


def test_five_nodes_schema_and_fingerprint_epoch(tmp_path):
    import foreground_gate_nodes
    import rfdetr_nodes
    import sapiens2_nodes
    import segformer_nodes

    for node_id, cls in [
        ("ForegroundGateFast", foreground_gate_nodes.ForegroundGateFast),
        ("Sapiens2SegFast", sapiens2_nodes.Sapiens2SegFast),
        ("RFDetrAccessoryFast", rfdetr_nodes.RFDetrAccessoryFast),
        ("SegFormerClothesFast", segformer_nodes.SegFormerClothesFast),
    ]:
        schema = cls.define_schema()
        assert schema.has_intermediate_output is True
        ep0 = cls.fingerprint_inputs()
        assert isinstance(ep0, int)
        clear_cache(node_id, base_dir=str(tmp_path))
        assert cls.fingerprint_inputs() == ep0 + 1


def test_sam3_schema_epoch_and_ram_cache_clear_hook(tmp_path):
    import importlib
    import sys

    if "minimax_h3_fast" not in sys.modules:
        pytest.skip("minimax_h3_fast package not loaded")
    pkg = importlib.import_module("minimax_h3_fast")
    pkg_cache = importlib.import_module("minimax_h3_fast._mask_cache")

    cls = pkg.SAM3_DetectFast
    assert cls.define_schema().has_intermediate_output is True
    ep0 = cls.fingerprint_inputs()
    pkg._SAM3_MASK_CACHE = (("dummy",), torch.zeros((1, 2, 2), dtype=torch.bool))
    pkg_cache.clear_cache("SAM3_DetectFast", base_dir=str(tmp_path))
    assert cls.fingerprint_inputs() == ep0 + 1
    assert pkg._SAM3_MASK_CACHE is None


def test_segformer_node_emits_cache_ui_miss_hit_off(tmp_path, monkeypatch):
    import segformer_nodes

    monkeypatch.setattr(segformer_nodes, "get_cache_root", lambda base_dir=None: str(tmp_path))
    monkeypatch.setattr(segformer_nodes, "cache_path", lambda n, k: cache_path(n, k, base_dir=str(tmp_path)))
    monkeypatch.setattr(segformer_nodes, "_load_segformer_model", lambda model: object())

    calls = {"n": 0}

    def fake_run(seg_model, image, **kwargs):
        calls["n"] += 1
        b = int(image.shape[0])
        sz = int(kwargs.get("infer_size", 640))
        return torch.full((b, sz, sz), 3, dtype=torch.uint8)

    monkeypatch.setattr(segformer_nodes, "run_segformer_preds", fake_run)
    img = torch.zeros((2, 16, 16, 3), dtype=torch.float32)

    out_miss = segformer_nodes.SegFormerClothesFast.execute(image=img, infer_size="512", disk_cache=True)
    assert calls["n"] == 1
    assert out_miss.ui["minimax_cache"][0]["status"] == "miss"
    assert out_miss.ui["minimax_cache"][0]["bytes"] > 0

    out_hit = segformer_nodes.SegFormerClothesFast.execute(image=img, infer_size="512", disk_cache=True)
    assert calls["n"] == 1
    assert out_hit.ui["minimax_cache"][0]["status"] == "hit"
    assert out_hit.ui["minimax_cache"][0]["bytes"] > 0

    out_off = segformer_nodes.SegFormerClothesFast.execute(image=img, infer_size="512", disk_cache=False)
    assert calls["n"] == 2
    assert out_off.ui["minimax_cache"][0]["status"] == "off"
    assert out_off.ui["minimax_cache"][0]["bytes"] == 0


def test_multicombo_wrapped_value_dict_unwraps_in_all_three_nodes(tmp_path, monkeypatch):
    import rfdetr_nodes
    import sapiens2_nodes
    import segformer_nodes
    from _mask_cache import unwrap_multicombo

    assert unwrap_multicombo({"__value__": ["a", "b"]}, ["x"]) == ["a", "b"]
    assert unwrap_multicombo({"__value__": []}, ["x"]) == []
    assert unwrap_multicombo(None, ["x"]) == ["x"]

    always_ids, glove_on = rfdetr_nodes.resolve_rfdetr_selection({"__value__": ["glasses", "glove"]})
    assert always_ids == {rfdetr_nodes.RFDETR_CLASS_IDS["glasses"]}
    assert glove_on is True

    monkeypatch.setattr(segformer_nodes, "get_cache_root", lambda base_dir=None: str(tmp_path))
    monkeypatch.setattr(segformer_nodes, "cache_path", lambda n, k: cache_path(n, k, base_dir=str(tmp_path)))
    monkeypatch.setattr(segformer_nodes, "_load_segformer_model", lambda model: object())
    monkeypatch.setattr(
        segformer_nodes,
        "run_segformer_preds",
        lambda seg_model, image, **kw: torch.full((image.shape[0], 512, 512), 3, dtype=torch.uint8),
    )
    img = torch.zeros((2, 16, 16, 3), dtype=torch.float32)
    out = segformer_nodes.SegFormerClothesFast.execute(
        image=img,
        infer_size="512",
        include_classes={"__value__": ["upper_clothes", "dress"]},
        protect_regions={"__value__": ["protect_arms"]},
        disk_cache=True,
    )
    assert out.ui["minimax_cache"][0]["status"] == "miss"
    assert float(out.args[0].sum()) > 0

    monkeypatch.setattr(sapiens2_nodes, "get_cache_root", lambda base_dir=None: str(tmp_path))
    monkeypatch.setattr(sapiens2_nodes, "cache_path", lambda n, k: cache_path(n, k, base_dir=str(tmp_path)))
    monkeypatch.setattr(sapiens2_nodes, "_load_sapiens2_model", lambda model: object())
    monkeypatch.setattr(
        sapiens2_nodes,
        "run_sapiens2_preds",
        lambda seg_model, image, **kw: torch.full((image.shape[0], 768, 576), 23, dtype=torch.uint8),
    )
    out_s = sapiens2_nodes.Sapiens2SegFast.execute(
        image=img,
        include_classes={"__value__": ["upper_clothing"]},
        protect_regions={"__value__": ["protect_head"]},
        disk_cache=True,
    )
    assert out_s.ui["minimax_cache"][0]["status"] == "miss"
    assert float(out_s.args[0].sum()) > 0


def test_mask_prep_and_preview_status_ui():
    from comfy_api.latest import io, ui
    from _mask_cache import preview_with_status
    import mask_nodes

    pv = preview_with_status(
        ui.PreviewVideo([ui.SavedResult("clip.mp4", "", io.FolderType.temp)]),
        "768×1344 • 141f • 24fps",
        "info",
    )
    assert isinstance(pv, ui.PreviewVideo)
    d = pv.as_dict()
    assert d["images"][0]["filename"] == "clip.mp4"
    assert d["minimax_status"] == [{"text": "768×1344 • 141f • 24fps", "tone": "info"}]

    assert mask_nodes.MaskPrepFast.define_schema().has_intermediate_output is True
    empty_out = mask_nodes.MaskPrepFast.execute(mask=torch.zeros((2, 8, 8)), save_mask_path=False)
    assert empty_out.ui["minimax_status"][0]["tone"] == "warn"
    assert "EMPTY 0%" in empty_out.ui["minimax_status"][0]["text"]

    half = torch.zeros((2, 8, 8))
    half[:, :4, :] = 1.0
    half_out = mask_nodes.MaskPrepFast.execute(mask=half, save_mask_path=False, grow=0, blur=0, post_subtract_grow=0, post_subtract_blur=0, temporal_max=0, subtract_after=True)
    assert half_out.ui["minimax_status"][0]["tone"] == "info"
    assert "50% masked" in half_out.ui["minimax_status"][0]["text"]


def test_v4_schema_cleanups_and_yolo_cache_clear(monkeypatch):
    import foreground_gate_nodes
    import mask_nodes
    import rfdetr_nodes
    import sapiens2_nodes
    import segformer_nodes

    # MaskPrepFast threshold/invert are optional+advanced so visible widgets stay contiguous
    mp_inputs = {i.id: i for i in mask_nodes.MaskPrepFast.define_schema().inputs}
    assert mp_inputs["threshold"].optional is True and mp_inputs["threshold"].advanced is True
    assert mp_inputs["invert"].optional is True and mp_inputs["invert"].advanced is True

    # Redundant frame_load_cap dropped on non-gate mask nodes, kept on ForegroundGateFast
    for cls in (sapiens2_nodes.Sapiens2SegFast, rfdetr_nodes.RFDetrAccessoryFast, segformer_nodes.SegFormerClothesFast):
        ids = {i.id for i in cls.define_schema().inputs}
        assert "frame_load_cap" not in ids
    fg_ids = {i.id for i in foreground_gate_nodes.ForegroundGateFast.define_schema().inputs}
    assert "frame_load_cap" in fg_ids

    # ForegroundGateFast clears _YOLO_CACHE when use_cache=False
    fake_ultralytics = __import__("types").ModuleType("ultralytics")
    fake_ultralytics.YOLO = lambda p: ("loaded", p)
    monkeypatch.setitem(__import__("sys").modules, "ultralytics", fake_ultralytics)
    foreground_gate_nodes._YOLO_CACHE = ("old.pt", "old_model")
    foreground_gate_nodes._load_yolo("new.pt", use_cache=False)
    assert foreground_gate_nodes._YOLO_CACHE is None


def test_mask_cache_clear_route_empty_json_falls_back_to_query_node(monkeypatch):
    import asyncio
    import sys
    from types import ModuleType
    import _mask_cache

    routes_map = {}

    class _FakeRoutes:
        def get(self, path):
            def dec(fn):
                routes_map[("GET", path)] = fn
                return fn
            return dec

        def post(self, path):
            def dec(fn):
                routes_map[("POST", path)] = fn
                return fn
            return dec

    fake_web = ModuleType("aiohttp.web")
    fake_web.json_response = lambda data, status=200: (data, status)
    fake_aiohttp = ModuleType("aiohttp")
    fake_aiohttp.web = fake_web

    fake_server = ModuleType("server")
    fake_server.PromptServer = type("PS", (), {"instance": type("I", (), {"routes": _FakeRoutes()})()})
    monkeypatch.setitem(sys.modules, "aiohttp", fake_aiohttp)
    monkeypatch.setitem(sys.modules, "aiohttp.web", fake_web)
    monkeypatch.setitem(sys.modules, "server", fake_server)

    cleared: list[str | None] = []
    monkeypatch.setattr(_mask_cache, "_ROUTES_REGISTERED", False)
    monkeypatch.setattr(_mask_cache, "clear_cache", lambda node=None: cleared.append(node) or {"cleared": node})
    assert _mask_cache.register_mask_cache_routes() is True

    class _FakeReq:
        query = {"node": "Sapiens2SegFast"}

        async def json(self):
            return {}

    resp, status = asyncio.run(routes_map[("POST", "/minimax_h3_fast/mask_cache/clear")](_FakeReq()))
    assert status == 200
    assert cleared == ["Sapiens2SegFast"]
    assert resp == {"cleared": "Sapiens2SegFast"}


def test_load_packed_masks_uses_memoryview_slice(tmp_path, monkeypatch):
    import _mask_cache
    import numpy as np

    seen_types: list[type] = []
    real_frombuffer = np.frombuffer

    def _spy_frombuffer(buf, *args, **kwargs):
        seen_types.append(type(buf))
        return real_frombuffer(buf, *args, **kwargs)

    m = (torch.rand(3, 8, 8) > 0.5).float()
    p = cache_path("Sapiens2SegFast", "f" * 64, base_dir=str(tmp_path))
    save_packed_masks(p, {"mask": m}, meta={"n": 3})

    monkeypatch.setattr(_mask_cache.np, "frombuffer", _spy_frombuffer)
    got, _ = load_packed_masks(p)
    assert memoryview in seen_types
    assert torch.equal(got["mask"], m)


def test_get_cache_root_uses_user_dir_not_temp(monkeypatch, tmp_path):
    import folder_paths
    from _mask_cache import get_cache_root

    user_dir = tmp_path / "user"
    temp_dir = tmp_path / "temp"
    monkeypatch.setattr(folder_paths, "get_user_directory", lambda: str(user_dir))
    monkeypatch.setattr(folder_paths, "get_temp_directory", lambda: str(temp_dir))
    assert get_cache_root() == str(user_dir / "minimax_mask_cache")


def test_pmk1_rejects_huge_or_negative_shape_and_u8_raw_target_frames(tmp_path):
    p = cache_path("Test", "h" * 64, base_dir=str(tmp_path))
    os.makedirs(os.path.dirname(p), exist_ok=True)
    for dtype_tag, shape in [
        ("u8_zlib", [100_000, 100_000, 10]),
        ("u8_raw", [100_000, 100_000, 10]),
        ("bit", [100_000, 100_000, 10]),
        ("zlib_blob", [10**12]),
        ("u8_zlib", [-1, 8, 8]),
        ("zlib_blob", [-5]),
    ]:
        hdr = json.dumps({"meta": {}, "items": [{"name": "x", "shape": shape, "dtype": dtype_tag, "nbytes": 0}]}).encode()
        with open(p, "wb") as f:
            f.write(struct.pack("<4sI", CACHE_MAGIC, len(hdr)) + hdr)
        assert load_packed_masks(p) is None, f"Should reject {dtype_tag} shape={shape}"

    # #16: u8_raw 3D rejects target_frames < shape[0] just like u8_zlib
    u8_3d = torch.zeros((6, 8, 8), dtype=torch.uint8)
    p_u8 = cache_path("Test", "r" * 64, base_dir=str(tmp_path))
    save_packed_masks(p_u8, {"m": u8_3d}, compress_u8=False)
    assert load_packed_masks(p_u8, target_frames=6) is not None
    assert load_packed_masks(p_u8, target_frames=4) is None
