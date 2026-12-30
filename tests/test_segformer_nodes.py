"""Unit tests for segformer_nodes.py (SegFormerClothesFast)."""

from __future__ import annotations

from types import SimpleNamespace

import torch

from segformer_nodes import (
    SegFormerClothesFast,
    resolve_protect_class_ids,
    resolve_selected_class_ids,
    run_segformer_masks,
)


class _FakeSegFormerModel:
    def __init__(self, num_labels: int, pred_class_left: int, pred_class_right: int):
        self.config = SimpleNamespace(num_labels=num_labels)
        self.pred_class_left = pred_class_left
        self.pred_class_right = pred_class_right
        self.last_device = None
        self.call_batches: list[int] = []

    def to(self, device=None, dtype=None):
        self.last_device = str(device)
        return self

    def __call__(self, pixel_values: torch.Tensor):
        b, _, h, w = pixel_values.shape
        self.call_batches.append(b)
        lh, lw = max(4, h // 4), max(4, w // 4)
        logits = torch.full((b, self.config.num_labels, lh, lw), -5.0, device=pixel_values.device, dtype=torch.float32)
        logits[:, self.pred_class_left, :, : lw // 2] = 5.0
        logits[:, self.pred_class_right, :, lw // 2 :] = 5.0
        return SimpleNamespace(logits=logits)


def test_resolve_selected_class_ids_clothes_and_fashion():
    clothes_ids = resolve_selected_class_ids(
        "mattmdjaga/segformer_b2_clothes",
        upper_clothes=True,
        dress=True,
        skirt=False,
        pants=False,
        arms=True,
    )
    assert clothes_ids == [4, 7, 14, 15]

    fashion_ids = resolve_selected_class_ids(
        "sayeed99/segformer-b3-fashion",
        upper_clothes=True,
        dress=False,
        trim_details=True,
        arms=True,
    )
    assert 1 in fashion_ids  # shirt, blouse
    assert 29 in fashion_ids  # collar
    assert 42 in fashion_ids  # ribbon
    assert 11 not in fashion_ids  # dress disabled

    fashn_ids = resolve_selected_class_ids(
        "fashn-ai/fashn-human-parser",
        upper_clothes=True,
        dress=True,
        skirt=True,
        pants=True,
        belt=True,
        scarf=True,
        trim_details=True,
        arms=False,
        legs=False,
    )
    assert fashn_ids == [3, 4, 5, 6, 7, 10]
    fashn_limbs = resolve_selected_class_ids(
        "fashn-ai/fashn-human-parser",
        upper_clothes=False,
        dress=False,
        arms=True,
        legs=True,
    )
    assert fashn_limbs == [12, 14]


def test_run_segformer_masks_batching_and_active_frames():
    model = _FakeSegFormerModel(num_labels=47, pred_class_left=1, pred_class_right=0)
    images = torch.rand((5, 32, 48, 3), dtype=torch.float32)

    out = run_segformer_masks(
        model,
        images,
        class_ids=[1, 2],
        infer_size=32,
        batch_size=2,
        active_frames=3,
        device=torch.device("cpu"),
    )
    assert out.shape == (5, 32, 48)
    assert model.call_batches == [2, 1]
    assert model.last_device == "cpu"
    assert float(out[:3, :, :20].mean()) == 1.0
    assert float(out[:3, :, 28:].mean()) == 0.0
    # Tail frames copy last active mask
    assert torch.equal(out[3], out[2])
    assert torch.equal(out[4], out[2])


def test_segformer_node_schema_and_empty_selection():
    schema = SegFormerClothesFast.define_schema()
    assert schema.node_id == "SegFormerClothesFast"
    assert [o.display_name for o in schema.outputs] == ["mask", "protect_mask"]
    inputs = {i.id: i for i in schema.inputs}

    assert inputs["model"].default == "fashn-ai/fashn-human-parser"
    assert inputs["infer_size"].default == "640"
    assert inputs["output_native_res"].default is True
    assert inputs["include_classes"].io_type == "COMBO" and inputs["include_classes"].chip is True
    assert inputs["include_classes"].default == ["upper_clothes", "dress", "skirt", "pants", "belt", "scarf"]
    assert inputs["protect_regions"].io_type == "COMBO" and inputs["protect_regions"].chip is True
    assert inputs["protect_regions"].default == ["protect_arms", "protect_hands", "protect_legs", "protect_feet"]

    old_bools = {
        "upper_clothes", "dress", "skirt", "pants", "belt", "scarf", "trim_details", "arms", "legs",
        "protect_arms", "protect_hands", "protect_legs", "protect_feet",
    }
    assert old_bools.isdisjoint(inputs.keys())

    visible = {"image", "model", "infer_size", "include_classes", "protect_regions", "source_video_path"}
    assert {k for k, v in inputs.items() if not getattr(v, "advanced", False)} == visible
    assert all(getattr(inputs[k], "advanced", False) is True for k in inputs if k not in visible)

    images = torch.rand((2, 16, 16, 3), dtype=torch.float32)
    out, prot = SegFormerClothesFast.execute(
        image=images,
        model="sayeed99/segformer-b3-fashion",
        include_classes=[],
        protect_regions=[],
    )
    assert out.shape == (2, 640, 640)
    assert prot.shape == (2, 640, 640)
    assert float(out.sum()) == 0.0
    assert float(prot.sum()) == 0.0

    out_full, prot_full = SegFormerClothesFast.execute(
        image=images,
        model="fashn-ai/fashn-human-parser",
        include_classes=["bogus"],
        protect_regions=["bogus"],
        output_native_res=False,
    )
    assert out_full.shape == (2, 16, 16)
    assert float(out_full.sum()) == 0.0
    assert float(prot_full.sum()) == 0.0


def test_resolve_protect_class_ids():
    assert resolve_protect_class_ids("fashn-ai/fashn-human-parser") == []
    assert resolve_protect_class_ids(
        "fashn-ai/fashn-human-parser", protect_arms=True, protect_legs=True
    ) == [12, 14]
    assert resolve_protect_class_ids(
        "fashn-ai/fashn-human-parser",
        protect_arms=True,
        protect_hands=True,
        protect_legs=True,
        protect_feet=True,
    ) == [12, 13, 14, 15]
    assert resolve_protect_class_ids(
        "sayeed99/segformer_b3_clothes", protect_arms=True, protect_legs=True, protect_hands=True
    ) == [12, 13, 14, 15]
    assert resolve_protect_class_ids(
        "sayeed99/segformer-b3-fashion", protect_arms=True, protect_legs=True
    ) == []


def test_run_segformer_masks_fused_protect_single_pass():
    model = _FakeSegFormerModel(num_labels=18, pred_class_left=3, pred_class_right=12)
    images = torch.rand((5, 32, 48, 3), dtype=torch.float32)

    mask, prot = run_segformer_masks(
        model,
        images,
        class_ids=[3],
        protect_class_ids=[12, 14],
        infer_size=32,
        batch_size=2,
        active_frames=3,
        device=torch.device("cpu"),
    )
    assert model.call_batches == [2, 1]  # single pass
    assert mask.shape == (5, 32, 48)
    assert prot.shape == (5, 32, 48)
    assert float(mask[:3, :, :20].mean()) == 1.0
    assert float(mask[:3, :, 28:].mean()) == 0.0
    assert float(prot[:3, :, :20].mean()) == 0.0
    assert float(prot[:3, :, 28:].mean()) == 1.0
    assert torch.equal(prot[3], prot[2])
    assert torch.equal(prot[4], prot[2])


def test_segformer_cache_hit_and_dual_mask_invalidation(tmp_path, monkeypatch):
    import folder_paths
    import segformer_nodes

    vid = tmp_path / "clip.mp4"
    vid.write_bytes(b"video-bytes")
    monkeypatch.setattr(folder_paths, "get_user_directory", lambda: str(tmp_path / "cache"))

    calls = {"load": 0}

    def _fake_load(model_name):
        calls["load"] += 1
        return _FakeSegFormerModel(num_labels=18, pred_class_left=3, pred_class_right=12)

    monkeypatch.setattr(segformer_nodes, "_load_segformer_model", _fake_load)
    img1 = torch.rand((4, 32, 48, 3), dtype=torch.float32)
    m1, p1 = SegFormerClothesFast.execute(
        image=img1,
        model="fashn-ai/fashn-human-parser",
        infer_size="64",
        include_classes=["upper_clothes", "dress"],
        protect_regions=["protect_arms"],
        active_frames=3,
        output_native_res=True,
        disk_cache=True,
        source_video_path=str(vid),
    )
    assert calls["load"] == 1
    assert m1.shape == (4, 64, 64)
    assert p1.shape == (4, 64, 64)
    assert float(m1[:3, :, :20].mean()) == 1.0
    assert float(p1[:3, :, 44:].mean()) == 1.0

    # Cache hit across batch_size / output_native_res / keep_model_cached / input res changes
    def _boom(*a, **kw):
        raise AssertionError("model loader must not be called on cache hit")

    monkeypatch.setattr(segformer_nodes, "_load_segformer_model", _boom)
    img2 = torch.rand((4, 80, 96, 3), dtype=torch.float32)
    m2, p2 = SegFormerClothesFast.execute(
        image=img2,
        model="fashn-ai/fashn-human-parser",
        infer_size="64",
        batch_size=2,
        include_classes=["upper_clothes", "dress"],
        protect_regions=["protect_arms"],
        active_frames=3,
        output_native_res=False,
        keep_model_cached=True,
        disk_cache=True,
        source_video_path=str(vid),
    )
    assert m2.shape == (4, 80, 96)
    assert p2.shape == (4, 80, 96)
    assert torch.equal(m2[3], m2[2])
    assert torch.equal(p2[3], p2[2])

    # Toggling protect_regions / include_classes hits class_map_v1 cache (0 extra loads) + exact parity
    def _exec_fresh(**kw):
        monkeypatch.setattr(segformer_nodes, "_load_segformer_model", _fake_load)
        return SegFormerClothesFast.execute(
            image=img2, model="fashn-ai/fashn-human-parser", infer_size="64",
            active_frames=3, disk_cache=False, source_video_path=str(vid), **kw
        )

    for cfg in (
        dict(include_classes=["upper_clothes", "dress"], protect_regions=[]),
        dict(include_classes=["upper_clothes"], protect_regions=["protect_arms"]),
        dict(include_classes=["upper_clothes"], protect_regions=[]),
    ):
        monkeypatch.setattr(segformer_nodes, "_load_segformer_model", _boom)
        hit = SegFormerClothesFast.execute(
            image=img2,
            model="fashn-ai/fashn-human-parser",
            infer_size="64",
            active_frames=3,
            disk_cache=True,
            source_video_path=str(vid),
            **cfg,
        )
        assert hit.ui["minimax_cache"][0]["status"] == "hit"
        fresh = _exec_fresh(**cfg)
        assert torch.equal(hit.args[0], fresh.args[0])
        assert torch.equal(hit.args[1], fresh.args[1])

    # Only infer_size change misses cache
    loads_before = calls["load"]
    SegFormerClothesFast.execute(
        image=img2,
        model="fashn-ai/fashn-human-parser",
        infer_size="128",
        include_classes=["upper_clothes"],
        protect_regions=[],
        active_frames=3,
        disk_cache=True,
        source_video_path=str(vid),
    )
    assert calls["load"] == loads_before + 1


def test_segformer_cache_protect_only_selection(tmp_path, monkeypatch):
    import folder_paths
    import segformer_nodes

    vid = tmp_path / "clip.mp4"
    vid.write_bytes(b"video-bytes-2")
    monkeypatch.setattr(folder_paths, "get_user_directory", lambda: str(tmp_path / "cache"))

    calls = {"load": 0}

    def _fake_load(model_name):
        calls["load"] += 1
        return _FakeSegFormerModel(num_labels=18, pred_class_left=3, pred_class_right=12)

    monkeypatch.setattr(segformer_nodes, "_load_segformer_model", _fake_load)
    img = torch.rand((3, 32, 32, 3), dtype=torch.float32)
    m1, p1 = SegFormerClothesFast.execute(
        image=img,
        model="fashn-ai/fashn-human-parser",
        infer_size="32",
        include_classes=[],
        protect_regions=["protect_arms"],
        output_native_res=True,
        disk_cache=True,
        source_video_path=str(vid),
    )
    assert calls["load"] == 1
    assert float(m1.sum()) == 0.0
    assert float(p1.sum()) > 0.0

    monkeypatch.setattr(segformer_nodes, "_load_segformer_model", lambda *a: (_ for _ in ()).throw(AssertionError("hit")))
    m2, p2 = SegFormerClothesFast.execute(
        image=img,
        model="fashn-ai/fashn-human-parser",
        infer_size="32",
        include_classes=[],
        protect_regions=["protect_arms"],
        output_native_res=True,
        disk_cache=True,
        source_video_path=str(vid),
    )
    assert torch.equal(m1, m2)
    assert torch.equal(p1, p2)


def test_segformer_include_wins_over_protect_and_cache_key(tmp_path, monkeypatch):
    import folder_paths
    import segformer_nodes

    vid = tmp_path / "clip.mp4"
    vid.write_bytes(b"video-bytes-overlap")
    monkeypatch.setattr(folder_paths, "get_user_directory", lambda: str(tmp_path / "cache"))

    calls = {"load": 0}

    def _fake_load(model_name):
        calls["load"] += 1
        return _FakeSegFormerModel(num_labels=18, pred_class_left=3, pred_class_right=12)

    monkeypatch.setattr(segformer_nodes, "_load_segformer_model", _fake_load)
    img = torch.rand((2, 32, 32, 3), dtype=torch.float32)

    # First run: upper_clothes only, protect arms+hands -> right half (class 12) in protect_mask
    m_base, p_base = SegFormerClothesFast.execute(
        image=img,
        model="fashn-ai/fashn-human-parser",
        infer_size="32",
        include_classes=["upper_clothes"],
        protect_regions=["protect_arms", "protect_hands"],
        output_native_res=True,
        disk_cache=True,
        source_video_path=str(vid),
    )
    assert calls["load"] == 1
    assert float(m_base[:, :, 24:].mean()) == 0.0
    assert float(p_base[:, :, 24:].mean()) == 1.0

    # Second run: add arms to include_classes -> include wins (class 12 moves to mask, dropped from protect_mask), cache HITS
    monkeypatch.setattr(segformer_nodes, "_load_segformer_model", lambda *a: (_ for _ in ()).throw(AssertionError("hit")))
    res_ov = SegFormerClothesFast.execute(
        image=img,
        model="fashn-ai/fashn-human-parser",
        infer_size="32",
        include_classes=["upper_clothes", "arms"],
        protect_regions=["protect_arms", "protect_hands"],
        output_native_res=True,
        disk_cache=True,
        source_video_path=str(vid),
    )
    m_ov, p_ov = res_ov.args[0], res_ov.args[1]
    assert res_ov.ui["minimax_cache"][0]["status"] == "hit"
    assert calls["load"] == 1
    assert float(m_ov[:, :, 24:].mean()) == 1.0
    assert float(p_ov[:, :, 24:].mean()) == 0.0


def test_segformer_calls_free_memory_before_to(monkeypatch):
    import comfy.model_management as mm

    events: list[str] = []

    class _SpySegFormer(_FakeSegFormerModel):
        def to(self, *args, **kwargs):
            events.append("to")
            return self

    monkeypatch.setattr(mm, "free_memory", lambda nbytes, dev: events.append("free"))
    model = _SpySegFormer(num_labels=18, pred_class_left=3, pred_class_right=12)
    run_segformer_masks(
        model,
        torch.zeros((1, 16, 16, 3)),
        class_ids=[3],
        infer_size=16,
        device=torch.device("cpu"),
    )
    assert events[:2] == ["free", "to"]


def test_segformer_disk_streaming_miss_and_zero_decode_hit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import subprocess
    import _mask_cache
    import segformer_nodes
    from _ffmpeg import find_ffmpeg, make_probe_image

    monkeypatch.setattr(_mask_cache, "get_cache_root", lambda base_dir=None: str(tmp_path / "cache"))
    vp = tmp_path / "sf.mp4"
    subprocess.run(
        [find_ffmpeg(), "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=green:s=64x64:d=0.5:r=24", "-frames:v", "6", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(vp)],
        check=True,
    )
    monkeypatch.setattr(segformer_nodes, "_load_segformer_model", lambda *a: _FakeSegFormerModel(num_labels=18, pred_class_left=3, pred_class_right=12))
    miss = SegFormerClothesFast.execute(
        image=make_probe_image(),
        model="fashn-ai/fashn-human-parser",
        infer_size="32",
        include_classes=["upper_clothes"],
        protect_regions=["protect_arms"],
        active_frames=4,
        target_frames=5,
        source_video_path=str(vp),
        target_fps=24.0,
        disk_cache=True,
    )
    assert miss.ui["minimax_cache"][0]["status"] == "miss"
    assert miss.args[0].shape == (5, 32, 32)
    assert miss.args[1].shape == (5, 32, 32)

    monkeypatch.setattr(segformer_nodes, "_load_segformer_model", lambda *a: (_ for _ in ()).throw(AssertionError("hit")))
    monkeypatch.setattr(segformer_nodes, "FfmpegFrameReader", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("no decode")))
    hit = SegFormerClothesFast.execute(
        image=None,
        model="fashn-ai/fashn-human-parser",
        infer_size="32",
        include_classes=["upper_clothes"],
        protect_regions=["protect_arms"],
        active_frames=4,
        target_frames=5,
        source_video_path=str(vp),
        target_fps=24.0,
        disk_cache=True,
    )
    assert hit.ui["minimax_cache"][0]["status"] == "hit"
    assert torch.equal(hit.args[0], miss.args[0])
    assert torch.equal(hit.args[1], miss.args[1])


def test_segformer_keep_model_cached_false_evicts_prior_cache_and_global_clear(tmp_path, monkeypatch):
    import pytest
    import _mask_cache
    import segformer_nodes

    segformer_nodes._clear_segformer_model_cache()
    try:
        segformer_nodes._MODEL_CACHE = ("old_model", torch.nn.Linear(2, 2))
        monkeypatch.setattr(segformer_nodes, "_load_segformer_model", lambda name: (_ for _ in ()).throw(FileNotFoundError("missing")))
        with pytest.raises(FileNotFoundError):
            SegFormerClothesFast.execute(
                image=torch.zeros((1, 16, 16, 3)),
                keep_model_cached=False,
                disk_cache=False,
            )
        assert segformer_nodes._MODEL_CACHE is None

        # Same-model keep_model_cached=False reuses already-loaded weights once (no reload), then evicts in finally
        same_model = _FakeSegFormerModel(num_labels=18, pred_class_left=3, pred_class_right=12)
        segformer_nodes._MODEL_CACHE = ("fashn-ai/fashn-human-parser", same_model)
        monkeypatch.undo()
        monkeypatch.setattr(segformer_nodes, "_model_local_dir", lambda name: (_ for _ in ()).throw(AssertionError("should reuse cached weights without disk load")))
        monkeypatch.setattr(segformer_nodes, "run_segformer_preds", lambda m, *a, **kw: torch.zeros((1, 8, 8), dtype=torch.uint8))
        SegFormerClothesFast.execute(
            image=torch.zeros((1, 16, 16, 3)),
            model="fashn-ai/fashn-human-parser",
            keep_model_cached=False,
            disk_cache=False,
        )
        assert segformer_nodes._MODEL_CACHE is None

        segformer_nodes._MODEL_CACHE = ("cached_model", torch.nn.Linear(2, 2))
        _mask_cache.clear_cache(None, base_dir=str(tmp_path))
        assert segformer_nodes._MODEL_CACHE is None
    finally:
        segformer_nodes._clear_segformer_model_cache()
