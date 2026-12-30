"""Unit tests for sapiens2_nodes.py (Sapiens2SegFast)."""

from __future__ import annotations

import numpy as np
import torch

from sapiens2_nodes import (
    Sapiens2SegFast,
    Sapiens2SegModel,
    _SAPIENS2_ARCH,
    filter_apparel_components,
    resolve_sapiens2_class_ids,
    run_sapiens2_masks,
)


def test_resolve_sapiens2_class_ids_garments_and_body_parts():
    assert resolve_sapiens2_class_ids() == [1, 13, 23]
    assert resolve_sapiens2_class_ids(
        upper_clothing=True,
        lower_clothing=True,
        apparel=True,
        torso=True,
        arms=True,
        hands=True,
        legs=True,
        feet_shoes=True,
    ) == [1, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23]
    assert resolve_sapiens2_class_ids(
        upper_clothing=False,
        lower_clothing=False,
        apparel=False,
    ) == []


def test_sapiens2_tiny_forward_and_batching():
    cfg = {
        "embed_dims": 64,
        "num_layers": 2,
        "num_heads": 4,
        "feedforward_channels": 128,
        "deconv_out_channels": (32, 16, 8, 8),
        "conv_out_channels": (8, 8),
        "num_classes": 29,
    }
    model = Sapiens2SegModel(cfg).eval()
    images = torch.rand((3, 32, 32, 3), dtype=torch.float32)
    out, skin = run_sapiens2_masks(
        model,
        images,
        class_ids=[1, 13, 23],
        infer_h=32,
        infer_w=32,
        batch_size=2,
        active_frames=2,
        device=torch.device("cpu"),
        return_skin_mask=True,
    )
    assert out.shape == (3, 32, 32)
    assert skin.shape == (3, 32, 32)
    assert float((out * skin).sum()) == 0.0  # strictly disjoint: never overlaps clothing
    assert torch.equal(out[2], out[1])
    assert torch.equal(skin[2], skin[1])


def test_sapiens2_node_schema_and_empty_selection():
    schema = Sapiens2SegFast.define_schema()
    assert schema.node_id == "Sapiens2SegFast"
    assert "sapiens2_0.4b_seg.safetensors" in _SAPIENS2_ARCH
    inputs = {i.id: i for i in schema.inputs}

    inc = inputs["include_classes"]
    prot = inputs["protect_regions"]
    assert inc.io_type == "COMBO" and inc.chip is True
    assert inc.default == ["upper_clothing", "lower_clothing", "apparel"]
    assert prot.io_type == "COMBO" and prot.chip is True
    assert prot.default == [
        "protect_head",
        "protect_hair",
        "protect_arms",
        "protect_hands",
        "protect_legs",
        "protect_feet",
    ]
    old_bools = {
        "upper_clothing", "lower_clothing", "apparel", "torso", "arms", "hands", "legs", "feet_shoes",
        "protect_head", "protect_hair", "protect_arms", "protect_hands", "protect_legs", "protect_feet",
    }
    assert old_bools.isdisjoint(inputs.keys())

    visible = {"image", "model", "infer_size", "include_classes", "protect_regions", "source_video_path"}
    assert {k for k, v in inputs.items() if not getattr(v, "advanced", False)} == visible
    assert all(getattr(inputs[k], "advanced", False) is True for k in inputs if k not in visible)

    for item in [*schema.inputs, *schema.outputs]:
        tt = getattr(item, "tooltip", "") or ""
        assert "Exp 1a" not in tt
        assert "Apparel(1)" not in tt

    images = torch.rand((2, 16, 16, 3), dtype=torch.float32)
    out = Sapiens2SegFast.execute(image=images, include_classes=[], protect_regions=[])
    assert out[0].shape == (2, 768, 576)
    assert out[1].shape == (2, 768, 576)
    assert out[2].shape == (2, 768, 576)
    assert float(out[0].sum()) == 0.0
    assert float(out[2].sum()) == 0.0

    out_full = Sapiens2SegFast.execute(image=images, include_classes=[], protect_regions=[], output_native_res=False)
    assert out_full[0].shape == (2, 16, 16)

    out_unknown = Sapiens2SegFast.execute(image=images, include_classes=["bogus"], protect_regions=["bogus"])
    assert float(out_unknown[0].sum()) == 0.0


def test_filter_apparel_components_exp1a():
    cls_map = np.zeros((40, 40), dtype=np.uint8)
    # Floating earring/clip (Apparel=1) touching Hair(4) only -> MOVED
    cls_map[2:6, 2:8] = 4
    cls_map[6:10, 4:7] = 1
    # Belt/strap (Apparel=1) touching Upper_Clothing(23) -> KEPT
    cls_map[20:30, 20:30] = 23
    cls_map[25:34, 22:26] = 1
    # Floating 2px noise speck touching Hair(4) -> ignored (< min_area=4)
    cls_map[6:7, 0:2] = 1

    moved = filter_apparel_components(cls_map, touch_px=3)
    assert bool(moved[7, 5]) is True
    assert bool(moved[32, 24]) is False
    assert bool(moved[6, 0]) is False


def test_sapiens2_default_infer_size_and_apparel_moved_output():
    schema = Sapiens2SegFast.define_schema()
    infer_inp = next(i for i in schema.inputs if i.id == "infer_size")
    assert infer_inp.default == "768x576"
    assert [o.display_name for o in schema.outputs] == ["mask", "skin_mask", "apparel_moved_mask"]
    assert any(i.id == "output_native_res" and i.default is True for i in schema.inputs)


def test_sapiens2_output_native_res():
    cfg = {
        "embed_dims": 64,
        "num_layers": 2,
        "num_heads": 4,
        "feedforward_channels": 128,
        "deconv_out_channels": (32, 16, 8, 8),
        "conv_out_channels": (8, 8),
        "num_classes": 29,
    }
    model = Sapiens2SegModel(cfg).eval()
    images = torch.rand((2, 64, 48, 3), dtype=torch.float32)
    out, skin, moved = run_sapiens2_masks(
        model,
        images,
        class_ids=[1, 13, 23],
        infer_h=32,
        infer_w=32,
        batch_size=2,
        device=torch.device("cpu"),
        return_skin_mask=True,
        apparel_cc_filter=True,
        return_apparel_moved=True,
        output_native_res=True,
    )
    assert out.shape == (2, 32, 32)
    assert skin.shape == (2, 32, 32)
    assert moved.shape == (2, 32, 32)
    assert float((out * skin).sum()) == 0.0


def test_sapiens2_protect_toggles_filter_skin_and_exp1a_anchors():
    from sapiens2_nodes import _SKIN_PROTECT_IDS, resolve_sapiens2_skin_ids

    all_skin, all_anchors = resolve_sapiens2_skin_ids()
    assert all_skin == sorted(_SKIN_PROTECT_IDS)
    assert set(all_anchors.tolist()) == {3, 4, 6, 7, 15, 16, 24, 25, 26, 27, 28}

    no_head_skin, no_head_anchors = resolve_sapiens2_skin_ids(protect_head=False)
    for cid in (3, 24, 25, 26, 27, 28):
        assert cid not in no_head_skin
        assert cid not in no_head_anchors.tolist()
    assert 4 in no_head_skin and 4 in no_head_anchors.tolist()

    # Floating Apparel(1) touching Face_Neck(3) moves when protect_head=True, stays when False.
    cls_map = np.zeros((32, 32), dtype=np.uint8)
    cls_map[4:8, 4:8] = 3
    cls_map[8:12, 4:8] = 1
    assert bool(filter_apparel_components(cls_map, touch_px=3, anatomy_anchor_ids=all_anchors)[9, 5]) is True
    assert bool(filter_apparel_components(cls_map, touch_px=3, anatomy_anchor_ids=no_head_anchors)[9, 5]) is False

    # Empty anchors returns all False immediately.
    _empty_skin, empty_anchors = resolve_sapiens2_skin_ids(
        protect_head=False, protect_hair=False, protect_arms=False, protect_hands=False, protect_legs=False, protect_feet=False
    )
    assert _empty_skin == [] and empty_anchors.size == 0
    assert not filter_apparel_components(cls_map, touch_px=3, anatomy_anchor_ids=empty_anchors).any()

    # Verify schema exposes protect_regions MultiCombo with all 6 enabled by default.
    schema = Sapiens2SegFast.define_schema()
    inputs = {i.id: i for i in schema.inputs}
    assert inputs["protect_regions"].default == [
        "protect_head",
        "protect_hair",
        "protect_arms",
        "protect_hands",
        "protect_legs",
        "protect_feet",
    ]


def test_sapiens2_cache_hit_skips_model_load_and_handles_res_and_native_toggle(tmp_path, monkeypatch):
    import folder_paths
    import sapiens2_nodes

    vid = tmp_path / "clip.mp4"
    vid.write_bytes(b"video-bytes")
    monkeypatch.setattr(folder_paths, "get_user_directory", lambda: str(tmp_path / "cache"))

    cfg = {
        "embed_dims": 64,
        "num_layers": 2,
        "num_heads": 4,
        "feedforward_channels": 128,
        "deconv_out_channels": (32, 16, 8, 8),
        "conv_out_channels": (8, 8),
        "num_classes": 29,
    }
    calls = {"load": 0}

    def _fake_load(model_name):
        calls["load"] += 1
        return Sapiens2SegModel(cfg).eval()

    monkeypatch.setattr(sapiens2_nodes, "_load_sapiens2_model", _fake_load)
    img1 = torch.rand((3, 32, 32, 3), dtype=torch.float32)
    m1, s1, mv1 = Sapiens2SegFast.execute(
        image=img1,
        infer_size="512x384",
        active_frames=2,
        output_native_res=True,
        disk_cache=True,
        source_video_path=str(vid),
    )
    assert calls["load"] == 1
    assert m1.shape == (3, 512, 384)
    assert s1.shape == (3, 512, 384)
    assert mv1.shape == (3, 512, 384)

    def _boom(model_name):
        raise AssertionError("model loader must not be called on cache hit")

    monkeypatch.setattr(sapiens2_nodes, "_load_sapiens2_model", _boom)
    # Exact pixel equality at native res before testing resized hit
    m1_hit, s1_hit, mv1_hit = Sapiens2SegFast.execute(
        image=img1,
        infer_size="512x384",
        batch_size=1,
        active_frames=2,
        output_native_res=True,
        keep_model_cached=True,
        disk_cache=True,
        source_video_path=str(vid),
    )
    assert torch.equal(m1_hit, m1)
    assert torch.equal(s1_hit, s1)
    assert torch.equal(mv1_hit, mv1)

    img2 = torch.rand((3, 64, 48, 3), dtype=torch.float32)
    m2, s2, mv2 = Sapiens2SegFast.execute(
        image=img2,
        infer_size="512x384",
        batch_size=1,
        active_frames=2,
        output_native_res=False,
        keep_model_cached=True,
        disk_cache=True,
        source_video_path=str(vid),
    )
    assert m2.shape == (3, 64, 48)
    assert s2.shape == (3, 64, 48)
    assert mv2.shape == (3, 64, 48)
    assert torch.equal(m2[2], m2[1])
    assert torch.equal(s2[2], s2[1])
    assert torch.equal(mv2[2], mv2[1])


def test_sapiens2_cache_image_only_fallback(tmp_path, monkeypatch):
    import folder_paths
    import sapiens2_nodes

    monkeypatch.setattr(folder_paths, "get_user_directory", lambda: str(tmp_path / "cache"))
    cfg = {
        "embed_dims": 64,
        "num_layers": 2,
        "num_heads": 4,
        "feedforward_channels": 128,
        "deconv_out_channels": (32, 16, 8, 8),
        "conv_out_channels": (8, 8),
        "num_classes": 29,
    }
    calls = {"load": 0}
    fixed = Sapiens2SegModel(cfg).eval()

    def _fake_load(model_name):
        calls["load"] += 1
        return fixed

    monkeypatch.setattr(sapiens2_nodes, "_load_sapiens2_model", _fake_load)
    img1 = torch.rand((3, 32, 32, 3), dtype=torch.float32)
    m1, s1, mv1 = Sapiens2SegFast.execute(
        image=img1,
        infer_size="512x384",
        active_frames=2,
        output_native_res=True,
        disk_cache=True,
    )
    assert calls["load"] == 1

    # Same image tensor (different padded tail frame & batch_size) -> cache hit + exact match
    monkeypatch.setattr(sapiens2_nodes, "_load_sapiens2_model", lambda *a: (_ for _ in ()).throw(AssertionError("hit")))
    img1_tail = img1.clone()
    img1_tail[2] = 1.0
    m2, s2, mv2 = Sapiens2SegFast.execute(
        image=img1_tail,
        infer_size="512x384",
        batch_size=1,
        active_frames=2,
        output_native_res=True,
        disk_cache=True,
    )
    assert torch.equal(m1, m2)
    assert torch.equal(s1, s2)
    assert torch.equal(mv1, mv2)

    # Resolution change without source_video_path -> cache miss
    monkeypatch.setattr(sapiens2_nodes, "_load_sapiens2_model", _fake_load)
    img_res = torch.rand((3, 64, 48, 3), dtype=torch.float32)
    Sapiens2SegFast.execute(
        image=img_res,
        infer_size="512x384",
        active_frames=2,
        output_native_res=True,
        disk_cache=True,
    )
    assert calls["load"] == 2


def test_sapiens2_cc_touch_px_independent_of_input_res():
    class _FixedLogitsModel(torch.nn.Module):
        def forward(self, x):
            b, _, h, w = x.shape
            logits = torch.full((b, 29, h, w), -5.0, device=x.device, dtype=torch.float32)
            logits[:, 4, 2:6, 2:8] = 5.0   # Hair
            logits[:, 1, 8:12, 4:7] = 5.0  # Apparel 2px below Hair
            return logits

    model = _FixedLogitsModel().eval()
    img_small = torch.zeros((1, 32, 32, 3), dtype=torch.float32)
    img_large = torch.zeros((1, 128, 128, 3), dtype=torch.float32)
    _, _, moved_small = run_sapiens2_masks(
        model,
        img_small,
        class_ids=[1, 13, 23],
        infer_h=32,
        infer_w=32,
        device=torch.device("cpu"),
        return_skin_mask=True,
        apparel_cc_filter=True,
        cc_touch_px=3,
        return_apparel_moved=True,
        output_native_res=True,
    )
    _, _, moved_large = run_sapiens2_masks(
        model,
        img_large,
        class_ids=[1, 13, 23],
        infer_h=32,
        infer_w=32,
        device=torch.device("cpu"),
        return_skin_mask=True,
        apparel_cc_filter=True,
        cc_touch_px=3,
        return_apparel_moved=True,
        output_native_res=True,
    )
    assert float(moved_small.sum()) > 0.0
    assert torch.equal(moved_small, moved_large)


def test_sapiens2_protect_only_empty_include_classes_and_free_memory(monkeypatch):
    import comfy.model_management as mm
    import sapiens2_nodes

    events: list[str] = []

    class _HeadModel(torch.nn.Module):
        def to(self, *args, **kwargs):
            events.append("to")
            return super().to(*args, **kwargs)

        def forward(self, x):
            b, _, h, w = x.shape
            logits = torch.full((b, 29, h, w), -5.0, device=x.device, dtype=torch.float32)
            logits[:, 3, :, :] = 5.0  # Face_Neck -> protect_head
            return logits

    monkeypatch.setattr(mm, "free_memory", lambda nbytes, dev: events.append("free"))
    monkeypatch.setattr(sapiens2_nodes, "_load_sapiens2_model", lambda model_name: _HeadModel().eval())

    img = torch.zeros((2, 32, 32, 3), dtype=torch.float32)
    mask, skin, moved = Sapiens2SegFast.execute(
        image=img,
        infer_size="512x384",
        include_classes=[],
        protect_regions=["protect_head"],
        output_native_res=False,
        disk_cache=False,
    )
    assert events[:2] == ["free", "to"]
    assert float(mask.sum()) == 0.0
    assert float(skin.mean()) == 1.0
    assert float(moved.sum()) == 0.0


def test_sapiens2_class_map_cache_toggle_hits_and_parity(tmp_path, monkeypatch):
    import folder_paths
    import sapiens2_nodes

    vid = tmp_path / "clip_toggle.mp4"
    vid.write_bytes(b"sapiens2-toggle-bytes")
    monkeypatch.setattr(folder_paths, "get_user_directory", lambda: str(tmp_path / "cache"))

    class _RichLogitsModel(torch.nn.Module):
        def forward(self, x):
            b, _, h, w = x.shape
            logits = torch.full((b, 29, h, w), -5.0, device=x.device, dtype=torch.float32)
            logits[:, 23, 20:40, 20:40] = 5.0  # Upper_Clothing
            logits[:, 13, 40:60, 20:40] = 5.0  # Lower_Clothing
            logits[:, 4, 2:6, 2:8] = 5.0       # Hair
            logits[:, 1, 8:12, 4:7] = 5.0      # Floating Apparel 2px below Hair
            logits[:, 9, 60:70, 20:30] = 5.0   # Left_Shoe (feet_shoes)
            logits[:, 3, 2:6, 12:18] = 5.0     # Face_Neck (protect_head)
            return logits

    calls = {"load": 0}

    def _fake_load(model_name):
        calls["load"] += 1
        return _RichLogitsModel().eval()

    monkeypatch.setattr(sapiens2_nodes, "_load_sapiens2_model", _fake_load)
    img = torch.zeros((3, 80, 64, 3), dtype=torch.float32)

    # First run populates class_map_v1 cache
    res_miss = Sapiens2SegFast.execute(
        image=img,
        infer_size="512x384",
        include_classes=["upper_clothing", "lower_clothing", "apparel"],
        protect_regions=["protect_head", "protect_hair", "protect_arms", "protect_hands", "protect_legs", "protect_feet"],
        apparel_cc_filter=True,
        cc_touch_px=3,
        active_frames=2,
        output_native_res=True,
        disk_cache=True,
        source_video_path=str(vid),
    )
    assert calls["load"] == 1
    assert res_miss.ui["minimax_cache"][0]["status"] == "miss"

    # Toggle include_classes, protect_regions, apparel_cc_filter, cc_touch_px -> 0 GPU calls!
    def _boom(model_name):
        raise AssertionError("model loader must not be called on class_map_v1 cache hit")

    configs = [
        dict(include_classes=["upper_clothing", "feet_shoes"], protect_regions=["protect_hair"], apparel_cc_filter=True, cc_touch_px=3, output_native_res=True),
        dict(include_classes=["upper_clothing", "apparel"], protect_regions=["protect_hair"], apparel_cc_filter=False, cc_touch_px=3, output_native_res=True),
        dict(include_classes=["upper_clothing", "apparel"], protect_regions=["protect_hair"], apparel_cc_filter=True, cc_touch_px=1, output_native_res=True),
        dict(include_classes=["upper_clothing", "apparel"], protect_regions=["protect_head", "protect_hair"], apparel_cc_filter=True, cc_touch_px=3, output_native_res=False),
    ]
    for cfg in configs:
        monkeypatch.setattr(sapiens2_nodes, "_load_sapiens2_model", _boom)
        hit = Sapiens2SegFast.execute(
            image=img,
            infer_size="512x384",
            active_frames=2,
            disk_cache=True,
            source_video_path=str(vid),
            **cfg,
        )
        assert hit.ui["minimax_cache"][0]["status"] == "hit"

        monkeypatch.setattr(sapiens2_nodes, "_load_sapiens2_model", lambda *a: _RichLogitsModel().eval())
        fresh = Sapiens2SegFast.execute(
            image=img,
            infer_size="512x384",
            active_frames=2,
            disk_cache=False,
            source_video_path=str(vid),
            **cfg,
        )
        for a, b_t in zip(hit.args, fresh.args):
            assert torch.equal(a, b_t)

    assert calls["load"] == 1
    assert float(
        Sapiens2SegFast.execute(
            image=img, infer_size="512x384", include_classes=["upper_clothing", "apparel"],
            protect_regions=["protect_hair"], apparel_cc_filter=True, cc_touch_px=1,
            active_frames=2, disk_cache=False,
        ).args[2].sum()
    ) == 0.0  # cc_touch_px=1 misses the 2px gap between Hair and Apparel


def test_sapiens2_disk_streaming_miss_and_zero_decode_hit(tmp_path: Path, monkeypatch):
    import pytest
    import subprocess
    import _mask_cache
    import sapiens2_nodes
    from _ffmpeg import find_ffmpeg, make_probe_image

    monkeypatch.setattr(_mask_cache, "get_cache_root", lambda base_dir=None: str(tmp_path / "cache"))
    vp = tmp_path / "s2.mp4"
    subprocess.run(
        [find_ffmpeg(), "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=blue:s=64x64:d=0.5:r=24", "-frames:v", "6", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(vp)],
        check=True,
    )

    seen_shapes = []
    class _SpyS2Model(torch.nn.Module):
        def forward(self, x):
            seen_shapes.append(tuple(x.shape))
            out = torch.zeros((x.shape[0], 29, x.shape[2], x.shape[3]), dtype=x.dtype, device=x.device)
            out[:, 23] = 5.0
            return out

    monkeypatch.setattr(sapiens2_nodes, "_load_sapiens2_model", lambda *a: _SpyS2Model().eval())
    miss = Sapiens2SegFast.execute(
        image=make_probe_image(),
        infer_size="512x384",
        include_classes=["upper_clothing"],
        protect_regions=[],
        batch_size=4,
        active_frames=4,
        target_frames=5,
        source_video_path=str(vp),
        target_fps=24.0,
        disk_cache=True,
    )
    assert miss.ui["minimax_cache"][0]["status"] == "miss"
    assert seen_shapes[0][2:] == (512, 384)
    assert miss.args[0].shape == (5, 512, 384)
    assert float(miss.args[0].mean()) == 1.0

    # Cache hit with image=None performs zero model load and zero ffmpeg decode
    monkeypatch.setattr(sapiens2_nodes, "_load_sapiens2_model", lambda *a: (_ for _ in ()).throw(AssertionError("hit")))
    monkeypatch.setattr(sapiens2_nodes, "FfmpegFrameReader", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("no decode")))
    hit = Sapiens2SegFast.execute(
        image=None,
        infer_size="512x384",
        include_classes=["upper_clothing"],
        protect_regions=[],
        active_frames=4,
        target_frames=5,
        source_video_path=str(vp),
        target_fps=24.0,
        disk_cache=True,
    )
    assert hit.ui["minimax_cache"][0]["status"] == "hit"
    assert torch.equal(hit.args[0], miss.args[0])

    with pytest.raises(ValueError, match="source_video_path"):
        Sapiens2SegFast.execute(image=None, disk_cache=False)


def test_sapiens2_keep_model_cached_false_evicts_prior_cache_and_global_clear(tmp_path, monkeypatch):
    import pytest
    import _mask_cache
    import sapiens2_nodes

    sapiens2_nodes._clear_sapiens2_model_cache()
    try:
        sapiens2_nodes._MODEL_CACHE = ("old_model", torch.nn.Linear(2, 2))
        monkeypatch.setattr(sapiens2_nodes, "_load_sapiens2_model", lambda name: (_ for _ in ()).throw(FileNotFoundError("missing")))
        with pytest.raises(FileNotFoundError):
            Sapiens2SegFast.execute(
                image=torch.zeros((1, 16, 16, 3)),
                keep_model_cached=False,
                disk_cache=False,
            )
        assert sapiens2_nodes._MODEL_CACHE is None

        # Same-model keep_model_cached=False reuses already-loaded weights once (no reload), then evicts in finally
        cfg = {
            "embed_dims": 64,
            "num_layers": 2,
            "num_heads": 4,
            "feedforward_channels": 128,
            "deconv_out_channels": (32, 16, 8, 8),
            "conv_out_channels": (8, 8),
            "num_classes": 29,
        }
        same_model = Sapiens2SegModel(cfg).eval()
        sapiens2_nodes._MODEL_CACHE = ("sapiens2_0.4b_seg.safetensors", same_model)
        monkeypatch.undo()
        monkeypatch.setattr(sapiens2_nodes, "_model_path", lambda name: (_ for _ in ()).throw(AssertionError("should reuse cached weights without disk load")))
        monkeypatch.setattr(sapiens2_nodes, "run_sapiens2_preds", lambda m, *a, **kw: torch.zeros((1, 8, 8), dtype=torch.uint8))
        Sapiens2SegFast.execute(
            image=torch.zeros((1, 16, 16, 3)),
            model="sapiens2_0.4b_seg.safetensors",
            keep_model_cached=False,
            disk_cache=False,
        )
        assert sapiens2_nodes._MODEL_CACHE is None

        sapiens2_nodes._MODEL_CACHE = ("cached_model", torch.nn.Linear(2, 2))
        _mask_cache.clear_cache(None, base_dir=str(tmp_path))
        assert sapiens2_nodes._MODEL_CACHE is None
    finally:
        sapiens2_nodes._clear_sapiens2_model_cache()
