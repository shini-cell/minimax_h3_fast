"""Unit tests for SAM3_DetectFast pre-allocated buffer, stride bridging, and active_frames tail padding."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent


def _install_fallback_stubs() -> None:
    """Install minimal sys.modules stubs via setdefault only if conftest.py did not run."""
    if "comfy_api.latest" in sys.modules:
        return

    def _pkg(name: str) -> ModuleType:
        if name in sys.modules:
            return sys.modules[name]
        mod = ModuleType(name)
        mod.__path__ = []
        sys.modules.setdefault(name, mod)
        if "." in name:
            parent_name, attr = name.rsplit(".", 1)
            parent = _pkg(parent_name)
            if not hasattr(parent, attr):
                setattr(parent, attr, sys.modules[name])
        return sys.modules[name]

    def _mod(name: str) -> ModuleType:
        if name in sys.modules:
            return sys.modules[name]
        mod = ModuleType(name)
        sys.modules.setdefault(name, mod)
        if "." in name:
            parent_name, attr = name.rsplit(".", 1)
            parent = _pkg(parent_name)
            if not hasattr(parent, attr):
                setattr(parent, attr, sys.modules[name])
        return sys.modules[name]

    _pkg("comfy_api")
    latest = _pkg("comfy_api.latest")
    io_mod = _mod("comfy_api.latest.io")

    class _IOItem:
        def __init__(self, *args, **kwargs):
            self.id = args[0] if args else kwargs.get("id")
            for k, v in kwargs.items():
                setattr(self, k, v)

    class _Schema:
        def __init__(self, **kwargs):
            for k, v in kwargs.items():
                setattr(self, k, v)

    class _NodeOutput:
        def __init__(self, *args):
            self.args = args

        @property
        def result(self):
            return self.args

        def __getitem__(self, idx):
            return self.args[idx]

    class _ComfyNode:
        pass

    io_mod.Schema = _Schema
    io_mod.NodeOutput = _NodeOutput
    io_mod.ComfyNode = _ComfyNode
    for name in ("Model", "Image", "Conditioning", "Float", "Int", "Combo", "Boolean", "Mask"):
        setattr(io_mod, name, type(name, (), {"Input": _IOItem, "Output": _IOItem}))
    latest.io = io_mod
    latest.ComfyExtension = type("ComfyExtension", (), {})

    _pkg("comfy")
    mm = _mod("comfy.model_management")
    mm.intermediate_device = lambda: torch.device("cpu")
    mm.get_torch_device = lambda: torch.device("cpu")
    mm.load_model_gpu = lambda *a, **kw: None
    mm.throw_exception_if_processing_interrupted = lambda: None

    utils = _mod("comfy.utils")
    utils.ProgressBar = type("ProgressBar", (), {"__init__": lambda self, n: None, "update": lambda self, n=1: None})

    ops = _mod("comfy.ops")
    ops.cast_to_input = lambda w, inp, non_blocking=False: w.to(device=inp.device, dtype=inp.dtype)

    for mod_name in ("comfy.audio", "comfy.model_prefetch", "comfy.nested_tensor", "comfy.quant_ops"):
        _mod(mod_name)

    _pkg("comfy.ldm")
    _pkg("comfy.ldm.sam3")
    _mod("comfy.ldm.sam3.detector").box_cxcywh_to_xyxy = lambda x: x
    _mod("comfy.ldm.sam3.sam").rope_2d = lambda *a, **kw: None
    _mod("comfy.ldm.sam3.tracker")

    _pkg("comfy.text_encoders")
    _mod("comfy.text_encoders.llama").apply_rope = lambda *a, **kw: (None, None)
    mm_te = _mod("comfy.text_encoders.minimax")
    mm_te.QWEN_IMAGE_MEAN = (0.5, 0.5, 0.5)
    mm_te.QWEN_IMAGE_STD = (0.5, 0.5, 0.5)
    _mod("comfy.text_encoders.qwen_vl").smart_resize = lambda h, w, **kw: (h, w)

    _pkg("comfy_extras")
    sam3_ext = _mod("comfy_extras.nodes_sam3")
    sam3_ext._extract_text_prompts = lambda *a, **kw: []
    sam3_ext._refine_mask = lambda *a, **kw: None
    mh3 = _mod("comfy_extras.nodes_minimax_h3")
    mh3.CANVAS_MULTIPLE, mh3.FPS, mh3.REF_IMAGE_SHORT_EDGE = 32, 24, 768
    mh3._empty_av_latent = mh3._encode_ref_audio = lambda *a, **kw: None
    mh3._resize = lambda img, w, h: img
    mh3.adapt_canvas = lambda w, h: (w, h)

    _mod("nodes")
    _mod("node_helpers")


_install_fallback_stubs()


def _load_plugin():
    _install_fallback_stubs()
    pkg_name = "minimax_h3_fast"
    if pkg_name in sys.modules and hasattr(sys.modules[pkg_name], "SAM3_DetectFast"):
        return sys.modules[pkg_name]
    spec = importlib.util.spec_from_file_location(
        pkg_name,
        REPO_ROOT / "__init__.py",
        submodule_search_locations=[str(REPO_ROOT)],
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[pkg_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _expected_frame_mask(fidx: int, height: int = 64, width: int = 64) -> torch.Tensor:
    """Disjoint horizontal 3-row stripe per frame index so unions and tail copies are unambiguous."""
    m = torch.zeros((height, width), dtype=torch.float32)
    r0 = (fidx * 4) % (height - 4)
    m[r0:r0 + 3, :] = 1.0
    return m


def _build_mock_sam3(called_frames: list[int], empty_frames: set[int] | None = None):
    empty_frames = empty_frames or set()
    d_model = 8
    fh, fw = 4, 4

    def bb(batch_in: torch.Tensor):
        cur_b, _, sz, _ = batch_in.shape
        enc_feat = torch.zeros((cur_b, d_model, fh, fw), dtype=batch_in.dtype)
        enc_pos = torch.zeros((cur_b, d_model, fh, fw), dtype=batch_in.dtype)
        for i in range(cur_b):
            fidx = int(round(batch_in[i, 0, sz // 2, sz // 2].item() * 100.0)) - 1
            called_frames.append(fidx)
            enc_feat[i, 0, 0, 0] = float(fidx)
        return [enc_feat], [enc_pos], None, None

    bb.trunk = SimpleNamespace(freqs_cis=None, img_size=1008, patch_size=14, embed_dim=64, num_heads=8, pos_embed=None)

    def decoder(memory, pos_flat, text_embeddings, text_mask, _fh, _fw):
        cur_b = memory.shape[0]
        query_out = torch.zeros((cur_b, 2, d_model), dtype=memory.dtype)
        query_out[:, 0, 0] = memory[:, 0, 0]
        return {"decoder_output": query_out}

    def dot_prod_scoring(query_out, text_embeddings, text_mask):
        cur_b = query_out.shape[0]
        scores = torch.full((cur_b, 2), 5.0)
        for i in range(cur_b):
            fidx = int(round(query_out[i, 0, 0].item()))
            if fidx in empty_frames:
                scores[i] = -5.0
        return scores

    def mask_predictor(q_kept, inst_feat_i):
        fidx = int(round(inst_feat_i[0, 0, 0, 0].item()))
        stripe = _expected_frame_mask(fidx)
        logits = torch.where(stripe > 0, torch.tensor(10.0), torch.tensor(-10.0))
        return logits.unsqueeze(0).unsqueeze(0).expand(-1, q_kept.shape[1], -1, -1)

    geo_enc = SimpleNamespace(
        cls_embed=SimpleNamespace(weight=torch.zeros(1, d_model)),
        final_proj=lambda x: x,
        norm=lambda x: x,
        encode=[],
        encode_norm=lambda x: x,
    )
    seg_head = SimpleNamespace(
        d_model=d_model,
        cross_attn_norm=lambda x: x,
        cross_attend_prompt=lambda q, k, v, mask=None: torch.zeros_like(q),
        pixel_decoder=lambda bf: bf[-1],
        instance_seg_head=lambda x: x,
        mask_predictor=mask_predictor,
    )
    detector = SimpleNamespace(
        backbone={
            "vision_backbone": bb,
            "language_backbone": {"resizer": lambda emb: emb},
        },
        geometry_encoder=geo_enc,
        segmentation_head=seg_head,
        scalp=0,
        transformer=SimpleNamespace(
            encoder=lambda img_flat, pos_flat, te, tm: img_flat,
            decoder=decoder,
        ),
        dot_prod_scoring=dot_prod_scoring,
    )
    model = SimpleNamespace(
        model=SimpleNamespace(
            get_dtype=lambda: torch.float32,
            diffusion_model=SimpleNamespace(detector=detector),
        )
    )
    return model


def _encode_frame_indices(num_frames: int, height: int = 64, width: int = 64) -> torch.Tensor:
    image = torch.zeros((num_frames, height, width, 3), dtype=torch.float32)
    for t in range(num_frames):
        image[t, :, :, 0] = (t + 1) / 100.0
    return image


def test_sam3_fast_active_frames_tail_pad_and_no_stack(tmp_path, monkeypatch):
    import folder_paths

    plugin = _load_plugin()
    monkeypatch.setattr(folder_paths, "get_user_directory", lambda: str(tmp_path / "cache"))
    called_frames: list[int] = []
    model = _build_mock_sam3(called_frames)

    monkeypatch.setattr(
        plugin,
        "_extract_text_prompts",
        lambda cond, device, dtype: [(torch.ones(1, 2, 8, device=device, dtype=dtype), None, 5)],
    )

    def _forbid_stack(*args, **kwargs):
        raise AssertionError("torch.stack must not be called by SAM3_DetectFast.execute")

    monkeypatch.setattr(torch, "stack", _forbid_stack)

    image = _encode_frame_indices(22, 64, 64)
    result = plugin.SAM3_DetectFast.execute(
        model=model,
        image=image,
        conditioning=["dummy"],
        threshold=0.5,
        refine_iterations=0,
        batch_size=2,
        frame_stride=2,
        detect_size="672",
        presence_gating=False,
        active_frames=10,
    )
    out = result[0]

    # 1. Backbone called only for [0, 2, 4, 6, 8, 9], never >= 10
    assert called_frames == [0, 2, 4, 6, 8, 9]
    assert all(idx < 10 for idx in called_frames)

    # 2. Output shape & dtype
    assert out.shape == (22, 64, 64)
    assert out.dtype == torch.float32

    # Sampled frames match expected per-frame stripe
    for fidx in (0, 2, 4, 6, 8, 9):
        assert torch.equal(out[fidx], _expected_frame_mask(fidx))

    # 3. Tail frames out[10:] equal out[9] (not zeros, not out[8])
    assert torch.equal(out[10:], out[9].unsqueeze(0).expand(12, -1, -1))
    assert not torch.equal(out[10], out[8])

    # 4. Stride gap frames (1, 3, 5, 7) match neighbor union
    for gap_idx, s0, s1 in ((1, 0, 2), (3, 2, 4), (5, 4, 6), (7, 6, 8)):
        assert torch.equal(out[gap_idx], torch.maximum(out[s0], out[s1]))


def test_sam3_fast_schema_and_edge_cases(tmp_path, monkeypatch):
    import folder_paths

    plugin = _load_plugin()
    monkeypatch.setattr(folder_paths, "get_user_directory", lambda: str(tmp_path / "cache"))
    schema = plugin.SAM3_DetectFast.define_schema()
    active_inp = next(inp for inp in schema.inputs if inp.id == "active_frames")
    assert active_inp.default == 0
    assert active_inp.min == 0
    assert active_inp.max == 100000
    assert active_inp.optional is True

    def _forbid_stack(*args, **kwargs):
        raise AssertionError("torch.stack must not be called")

    monkeypatch.setattr(torch, "stack", _forbid_stack)

    # Empty conditioning returns zero float32 tensor without invoking backbone
    called_empty: list[int] = []
    model_empty = _build_mock_sam3(called_empty)
    monkeypatch.setattr(plugin, "_extract_text_prompts", lambda *a, **kw: [])
    out_empty = plugin.SAM3_DetectFast.execute(
        model=model_empty,
        image=_encode_frame_indices(6, 32, 32),
        conditioning=[],
        active_frames=4,
    )[0]
    assert called_empty == []
    assert out_empty.shape == (6, 32, 32)
    assert out_empty.dtype == torch.float32
    assert torch.count_nonzero(out_empty) == 0

    # Zero-frame batch returns empty (0, H, W) float32 tensor without error
    out_zero = plugin.SAM3_DetectFast.execute(
        model=model_empty,
        image=torch.zeros((0, 32, 32, 3), dtype=torch.float32),
        conditioning=["dummy"],
        active_frames=4,
    )[0]
    assert called_empty == []
    assert out_zero.shape == (0, 32, 32)
    assert out_zero.dtype == torch.float32

    # active_frames=0 processes all frames and handles None union cleanly
    called_all: list[int] = []
    model_all = _build_mock_sam3(called_all, empty_frames={2})
    monkeypatch.setattr(
        plugin,
        "_extract_text_prompts",
        lambda cond, device, dtype: [(torch.ones(1, 2, 8, device=device, dtype=dtype), None, 5)],
    )
    out_all = plugin.SAM3_DetectFast.execute(
        model=model_all,
        image=_encode_frame_indices(5, 64, 64),
        conditioning=["dummy"],
        frame_stride=2,
        active_frames=0,
    )[0]
    assert called_all == [0, 2, 4]
    assert out_all.shape == (5, 64, 64)
    assert torch.count_nonzero(out_all[2]) == 0
    assert torch.equal(out_all[1], torch.maximum(out_all[0], out_all[2]))
    assert torch.equal(out_all[3], torch.maximum(out_all[2], out_all[4]))


def test_sam3_fast_cache_hits_on_megapixels_change_and_invalidates(monkeypatch):
    plugin = _load_plugin()
    plugin._SAM3_MASK_CACHE = None

    called_frames: list[int] = []
    gpu_loads: list[object] = []
    model = _build_mock_sam3(called_frames)
    monkeypatch.setattr(plugin.comfy.model_management, "load_model_gpu", lambda m: gpu_loads.append(m))

    cond_val = [1.0]
    monkeypatch.setattr(
        plugin,
        "_extract_text_prompts",
        lambda cond, device, dtype: [(torch.full((1, 2, 8), cond_val[0], device=device, dtype=dtype), None, 5)],
    )

    src_key = ("/tmp/clip.mp4", 1234.0, 9999, 24.0, 0, 0)
    img_low = _encode_frame_indices(10, 64, 64)
    img_low._minimax_source_key = src_key

    out_low = plugin.SAM3_DetectFast.execute(
        model=model,
        image=img_low,
        conditioning=["p1"],
        threshold=0.5,
        refine_iterations=0,
        batch_size=2,
        frame_stride=2,
        detect_size="672",
        active_frames=6,
        keep_mask_cached=True,
        disk_cache=False,
    )[0]
    assert called_frames == [0, 2, 4, 5]
    assert len(gpu_loads) == 1
    assert out_low.shape == (10, 64, 64)

    # Same source key at higher resolution (simulating megapixels change): must hit cache
    called_frames.clear()
    img_high = _encode_frame_indices(10, 128, 128)
    img_high._minimax_source_key = src_key

    out_high = plugin.SAM3_DetectFast.execute(
        model=model,
        image=img_high,
        conditioning=["p1"],
        threshold=0.5,
        refine_iterations=0,
        batch_size=2,
        frame_stride=2,
        detect_size="672",
        active_frames=6,
        keep_mask_cached=True,
        disk_cache=False,
    )[0]
    assert called_frames == []
    assert len(gpu_loads) == 1  # did not even load model onto GPU
    assert out_high.shape == (10, 128, 128)
    assert out_high.dtype == torch.float32
    assert torch.count_nonzero(out_high[0]) > 0
    assert torch.equal(out_high[6:], out_high[5].unsqueeze(0).expand(4, -1, -1))

    # Changing conditioning embedding must miss cache and re-detect
    cond_val[0] = 2.0
    plugin.SAM3_DetectFast.execute(
        model=model,
        image=img_high,
        conditioning=["p2"],
        threshold=0.5,
        refine_iterations=0,
        batch_size=2,
        frame_stride=2,
        detect_size="672",
        active_frames=6,
        keep_mask_cached=True,
        disk_cache=False,
    )
    assert called_frames == [0, 2, 4, 5]
    assert len(gpu_loads) == 2

    # Changing source key (e.g. skip_first_frames changed) must miss cache
    called_frames.clear()
    img_shifted = _encode_frame_indices(10, 128, 128)
    img_shifted._minimax_source_key = ("/tmp/clip.mp4", 1234.0, 9999, 24.0, 0, 5)
    plugin.SAM3_DetectFast.execute(
        model=model,
        image=img_shifted,
        conditioning=["p2"],
        threshold=0.5,
        refine_iterations=0,
        batch_size=2,
        frame_stride=2,
        detect_size="672",
        active_frames=6,
        keep_mask_cached=True,
        disk_cache=False,
    )
    assert called_frames == [0, 2, 4, 5]
    assert len(gpu_loads) == 3

    # keep_mask_cached=False clears _SAM3_MASK_CACHE even on ram_hit
    assert plugin._SAM3_MASK_CACHE is not None
    called_frames.clear()
    plugin.SAM3_DetectFast.execute(
        model=model,
        image=img_shifted,
        conditioning=["p2"],
        threshold=0.5,
        refine_iterations=0,
        batch_size=2,
        frame_stride=2,
        detect_size="672",
        active_frames=6,
        keep_mask_cached=False,
        disk_cache=False,
    )
    assert called_frames == []
    assert plugin._SAM3_MASK_CACHE is None


def test_sam3_fast_disk_cache(tmp_path, monkeypatch):
    import folder_paths

    plugin = _load_plugin()
    plugin._SAM3_MASK_CACHE = None
    monkeypatch.setattr(folder_paths, "get_user_directory", lambda: str(tmp_path / "cache"))

    schema = plugin.SAM3_DetectFast.define_schema()
    dc_inp = next(inp for inp in schema.inputs if inp.id == "disk_cache")
    assert dc_inp.default is True

    vid = tmp_path / "clip.mp4"
    vid.write_bytes(b"fake-video-bytes")

    called_frames: list[int] = []
    gpu_loads: list[object] = []
    model = _build_mock_sam3(called_frames)
    monkeypatch.setattr(plugin.comfy.model_management, "load_model_gpu", lambda m: gpu_loads.append(m))

    cond_val = [1.0]
    monkeypatch.setattr(
        plugin,
        "_extract_text_prompts",
        lambda cond, device, dtype: [(torch.full((1, 2, 8), cond_val[0], device=device, dtype=dtype), None, 5)],
    )

    img1 = _encode_frame_indices(6, 64, 64)
    out1 = plugin.SAM3_DetectFast.execute(
        model=model,
        image=img1,
        conditioning=["p1"],
        threshold=0.5,
        batch_size=2,
        frame_stride=2,
        detect_size="672",
        active_frames=4,
        source_video_path=str(vid),
    )[0]
    assert called_frames == [0, 2, 3]
    assert len(gpu_loads) == 1
    assert out1.shape == (6, 64, 64)
    assert list((tmp_path / "cache" / "minimax_mask_cache" / "SAM3_DetectFast").glob("*.pmk"))

    # Warm hit across RAM-cache reset + different input res/batch_size
    called_frames.clear()
    plugin._SAM3_MASK_CACHE = None
    img2 = _encode_frame_indices(6, 96, 96)
    out2 = plugin.SAM3_DetectFast.execute(
        model=model,
        image=img2,
        conditioning=["p1"],
        threshold=0.5,
        batch_size=4,
        frame_stride=2,
        detect_size="672",
        active_frames=4,
        source_video_path=str(vid),
    )[0]
    assert called_frames == []
    assert len(gpu_loads) == 1
    assert out2.shape == (6, 96, 96)
    assert torch.equal(out2[4], out2[3])
    assert torch.equal(out2[5], out2[3])

    # Same res warm hit equals out1 exactly
    out1_hit = plugin.SAM3_DetectFast.execute(
        model=model,
        image=img1,
        conditioning=["p1"],
        threshold=0.5,
        batch_size=4,
        frame_stride=2,
        detect_size="672",
        active_frames=4,
        source_video_path=str(vid),
    )[0]
    assert called_frames == []
    assert torch.equal(out1_hit, out1)

    # Simulated ComfyUI restart: fresh random patches_uuid with 0 patches still hits disk cache
    model.patches = {}
    model.object_patches = {}
    model.patches_uuid = "uuid-restart-1"
    out1_restart = plugin.SAM3_DetectFast.execute(
        model=model,
        image=img1,
        conditioning=["p1"],
        threshold=0.5,
        batch_size=4,
        frame_stride=2,
        detect_size="672",
        active_frames=4,
        source_video_path=str(vid),
    )[0]
    assert called_frames == []
    assert len(gpu_loads) == 1
    assert torch.equal(out1_restart, out1)

    # Attaching actual patches invalidates disk cache
    model.patches = {"weight.a": [(1.0, "lora")]}
    model.patches_uuid = "uuid-patched-1"
    plugin.SAM3_DetectFast.execute(
        model=model,
        image=img1,
        conditioning=["p1"],
        threshold=0.5,
        batch_size=4,
        frame_stride=2,
        detect_size="672",
        active_frames=4,
        source_video_path=str(vid),
    )
    assert len(gpu_loads) == 2
    model.patches = {}
    model.patches_uuid = "uuid-restart-2"

    # Changing conditioning, threshold, or skip_first_frames invalidates cache
    cond_val[0] = 2.0
    plugin.SAM3_DetectFast.execute(
        model=model, image=img1, conditioning=["p2"], threshold=0.5, frame_stride=2,
        detect_size="672", active_frames=4, source_video_path=str(vid),
    )
    assert len(gpu_loads) == 3

    plugin.SAM3_DetectFast.execute(
        model=model, image=img1, conditioning=["p2"], threshold=0.6, frame_stride=2,
        detect_size="672", active_frames=4, source_video_path=str(vid),
    )
    assert len(gpu_loads) == 4

    plugin.SAM3_DetectFast.execute(
        model=model, image=img1, conditioning=["p2"], threshold=0.6, frame_stride=2,
        detect_size="672", active_frames=4, source_video_path=str(vid), skip_first_frames=5,
    )
    assert len(gpu_loads) == 5


def test_sam3_detect_v3_visibility_and_tooltips():
    plugin = _load_plugin()
    schema = plugin.SAM3_DetectFast.define_schema()
    inputs = {i.id: i for i in schema.inputs}

    visible = {"model", "image", "conditioning", "threshold", "detect_size", "source_video_path"}
    assert {k for k, v in inputs.items() if not getattr(v, "advanced", False)} == visible
    assert all(getattr(inputs[k], "advanced", False) is True for k in inputs if k not in visible)
    assert "5090" not in (inputs["batch_size"].tooltip or "")


def test_sam3_fast_custom_freqs_uses_exec_device(tmp_path, monkeypatch):
    import folder_paths

    plugin = _load_plugin()
    monkeypatch.setattr(folder_paths, "get_user_directory", lambda: str(tmp_path / "cache"))
    called_frames: list[int] = []
    model = _build_mock_sam3(called_frames)
    trunk = model.model.diffusion_model.detector.backbone["vision_backbone"].trunk
    orig_freqs = torch.ones((2, 2))
    trunk.freqs_cis = orig_freqs
    trunk.pos_embed = torch.zeros((1, 1 + 16, 64))

    seen_to_devices: list[torch.device] = []
    sentinel_device = torch.device("meta")

    class _FakeFreqs:
        def to(self, device=None, dtype=None):
            seen_to_devices.append(device)
            return torch.zeros((1, 1), dtype=dtype)

    monkeypatch.setattr(plugin, "rope_2d", lambda *a, **kw: _FakeFreqs())
    monkeypatch.setattr(plugin.comfy.model_management, "get_torch_device", lambda: sentinel_device)
    monkeypatch.setattr(
        plugin,
        "_extract_text_prompts",
        lambda cond, device, dtype: [(torch.ones(1, 2, 8, dtype=dtype), None, 5)],
    )
    # Fail right after swap (inside try/finally) or let it run; monkeypatch resizer to abort cleanly.
    class _Stop(Exception):
        pass

    model.model.diffusion_model.detector.backbone["language_backbone"]["resizer"] = lambda emb: (_ for _ in ()).throw(_Stop())
    plugin._SAM3_MASK_CACHE = (("stale",), torch.zeros((1, 2, 2), dtype=torch.bool))

    with pytest.raises(_Stop):
        plugin.SAM3_DetectFast.execute(
            model=model,
            image=torch.zeros((1, 16, 16, 3)),
            conditioning=["dummy"],
            detect_size="672",
            keep_mask_cached=False,
            disk_cache=False,
        )

    assert seen_to_devices == [sentinel_device]
    assert trunk.freqs_cis is orig_freqs
    assert plugin._SAM3_MASK_CACHE is None
