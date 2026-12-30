"""Unit tests for MiniMaxH3ReferenceToVideoFast Option A >1MP inpaint, chunked GPU resize, and recording_clip."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _ensure_pkg(name: str) -> ModuleType:
    existing = sys.modules.get(name)
    if existing is not None:
        return existing
    mod = ModuleType(name)
    mod.__path__ = []
    sys.modules.setdefault(name, mod)
    if "." in name:
        parent_name, attr = name.rsplit(".", 1)
        parent = _ensure_pkg(parent_name)
        if not hasattr(parent, attr):
            setattr(parent, attr, mod)
    return sys.modules[name]


def _ensure_mod(name: str) -> ModuleType:
    existing = sys.modules.get(name)
    if existing is not None:
        return existing
    mod = ModuleType(name)
    sys.modules.setdefault(name, mod)
    if "." in name:
        parent_name, attr = name.rsplit(".", 1)
        parent = _ensure_pkg(parent_name)
        if not hasattr(parent, attr):
            setattr(parent, attr, mod)
    return sys.modules[name]


def _install_local_stubs() -> None:
    """Install minimal stubs only if conftest.py has not already provided them."""
    if "comfy_api.latest" not in sys.modules:
        _ensure_pkg("comfy_api")
        latest = _ensure_pkg("comfy_api.latest")
        io_mod = _ensure_mod("comfy_api.latest.io")

        class _IOItem:
            def __init__(self, io_type: str, id: str | None = None, **kwargs):
                self.io_type = io_type
                self.id = id
                for k, v in kwargs.items():
                    setattr(self, k, v)

        def _make_io(type_name: str, io_type: str):
            class _Input(_IOItem):
                def __init__(self, id: str, *args, **kwargs):
                    if args and type_name == "Combo" and "options" not in kwargs:
                        kwargs["options"] = args[0]
                    super().__init__(io_type, id=id, **kwargs)

            class _Output(_IOItem):
                def __init__(self, id: str | None = None, *args, **kwargs):
                    super().__init__(io_type, id=id, **kwargs)

            return type(type_name, (), {"io_type": io_type, "Input": _Input, "Output": _Output})

        class _TemplatePrefix:
            def __init__(self, input, prefix: str, min: int = 1, max: int = 10):
                self.input = input
                self.prefix = prefix
                self.min = min
                self.max = max

        Autogrow = _make_io("Autogrow", "COMFY_AUTOGROW_V3")
        Autogrow.TemplatePrefix = _TemplatePrefix

        class Schema:
            def __init__(self, node_id, display_name=None, category="sd", inputs=None, outputs=None, **kwargs):
                self.node_id = node_id
                self.display_name = display_name
                self.category = category
                self.inputs = inputs or []
                self.outputs = outputs or []
                for k, v in kwargs.items():
                    setattr(self, k, v)

        class NodeOutput:
            def __init__(self, *args, **kwargs):
                self.args = args

            def __getitem__(self, idx):
                return self.args[idx]

        class ComfyNode:
            pass

        io_mod.Schema = Schema
        io_mod.NodeOutput = NodeOutput
        io_mod.ComfyNode = ComfyNode
        io_mod.Autogrow = Autogrow
        for name, io_str in [
            ("Clip", "CLIP"),
            ("Vae", "VAE"),
            ("String", "STRING"),
            ("Int", "INT"),
            ("Float", "FLOAT"),
            ("Combo", "COMBO"),
            ("Boolean", "BOOLEAN"),
            ("Image", "IMAGE"),
            ("Audio", "AUDIO"),
            ("Conditioning", "CONDITIONING"),
            ("Latent", "LATENT"),
        ]:
            setattr(io_mod, name, _make_io(name, io_str))
        latest.io = io_mod
        latest.ComfyExtension = type("ComfyExtension", (), {})

    nodes_mod = _ensure_mod("nodes")
    if not hasattr(nodes_mod, "MAX_RESOLUTION"):
        nodes_mod.MAX_RESOLUTION = 16384

    nh_mod = _ensure_mod("node_helpers")
    if not hasattr(nh_mod, "conditioning_set_values"):
        def _conditioning_set_values(cond, values):
            out = []
            for t in cond:
                meta = t[1].copy()
                meta.update(values)
                out.append([t[0], meta])
            return out

        nh_mod.conditioning_set_values = _conditioning_set_values

    _ensure_pkg("comfy")
    for sub in (
        "comfy.audio",
        "comfy.model_management",
        "comfy.model_prefetch",
        "comfy.nested_tensor",
        "comfy.ops",
        "comfy.quant_ops",
    ):
        _ensure_mod(sub)

    utils_mod = _ensure_mod("comfy.utils")
    if not hasattr(utils_mod, "ProgressBar"):
        utils_mod.ProgressBar = type(
            "ProgressBar",
            (),
            {
                "__init__": lambda self, total: setattr(self, "total", total),
                "update": lambda self, n=1: None,
                "update_absolute": lambda self, v, total=None: None,
            },
        )

    _ensure_pkg("comfy.ldm")
    _ensure_pkg("comfy.ldm.sam3")
    det = _ensure_mod("comfy.ldm.sam3.detector")
    if not hasattr(det, "box_cxcywh_to_xyxy"):
        det.box_cxcywh_to_xyxy = lambda x: x
    sam = _ensure_mod("comfy.ldm.sam3.sam")
    if not hasattr(sam, "rope_2d"):
        sam.rope_2d = lambda *a, **kw: None
    if not hasattr(sys.modules["comfy.ops"], "cast_to_input"):
        sys.modules["comfy.ops"].cast_to_input = lambda w, inp, non_blocking=False: w

    _ensure_pkg("comfy.text_encoders")
    llama = _ensure_mod("comfy.text_encoders.llama")
    if not hasattr(llama, "apply_rope"):
        llama.apply_rope = lambda q, k, pe: (q, k)
    mm_te = _ensure_mod("comfy.text_encoders.minimax")
    if not hasattr(mm_te, "QWEN_IMAGE_MEAN"):
        mm_te.QWEN_IMAGE_MEAN = (0.5, 0.5, 0.5)
    if not hasattr(mm_te, "QWEN_IMAGE_STD"):
        mm_te.QWEN_IMAGE_STD = (0.5, 0.5, 0.5)
    qvl = _ensure_mod("comfy.text_encoders.qwen_vl")
    if not hasattr(qvl, "smart_resize"):
        qvl.smart_resize = lambda h, w, **kw: (h, w)

    _ensure_pkg("comfy_extras")
    sam3 = _ensure_mod("comfy_extras.nodes_sam3")
    if not hasattr(sam3, "_extract_text_prompts"):
        sam3._extract_text_prompts = lambda *a, **kw: []
    if not hasattr(sam3, "_refine_mask"):
        sam3._refine_mask = lambda *a, **kw: None
    mh3 = _ensure_mod("comfy_extras.nodes_minimax_h3")
    for attr, val in {
        "CANVAS_MULTIPLE": 32,
        "FPS": 24,
        "REF_IMAGE_SHORT_EDGE": 768,
        "_empty_av_latent": lambda *a, **kw: None,
        "_encode_ref_audio": lambda *a, **kw: (None, 0),
        "_resize": lambda img, w, h, crop: img,
        "adapt_canvas": lambda w, h: (w, h),
    }.items():
        if not hasattr(mh3, attr):
            setattr(mh3, attr, val)


_install_local_stubs()

import comfy.model_management  # noqa: E402
import comfy.ops  # noqa: E402
import comfy.quant_ops  # noqa: E402
import node_helpers  # noqa: E402
import minimax_fast_ref  # noqa: E402
from minimax_fast_ref import MiniMaxH3ReferenceToVideoFast, _FastClipProxy  # noqa: E402


class _FakeNestedTensor:
    def __init__(self, tensors):
        self.tensors = tuple(tensors)
        self.is_nested = True


def _real_adapt_canvas(width: int, height: int) -> tuple[int, int]:
    ratio = width / height
    if ratio >= 1.0:
        nom_w, nom_h = 768 * ratio, 768
    else:
        nom_w, nom_h = 768, 768 / ratio
    max_pixels = 768 * 1344
    if nom_w * nom_h > max_pixels:
        s = math.sqrt(max_pixels / (nom_w * nom_h))
        nom_w, nom_h = nom_w * s, nom_h * s
    return (
        max(32, round(nom_w / 32) * 32),
        max(32, round(nom_h / 32) * 32),
    )


def _real_empty_av_latent(width: int, height: int, length: int):
    frame_count = max(5, length)
    while frame_count % 17 != 5:
        frame_count += 1
    latent_t = 2 if frame_count <= 5 else ((frame_count - 5) // 17) * 5 + 2
    audio_t = round((frame_count / 24.0) * 40)
    video = torch.zeros([1, 24, latent_t, height // 16, width // 16])
    audio = torch.zeros([1, 32, 2, audio_t])
    return {"samples": _FakeNestedTensor((video, audio))}, frame_count


class _FakeMixedPrecisionOp(nn.Module):
    def __init__(self, weight, quant_format="nvfp4"):
        super().__init__()
        self.weight = weight
        self.quant_format = quant_format
        self._full_precision_mm = True
        self._disabled_formats = set()
        self.comfy_force_cast_weights = True

    def can_use_quantized_matmul(self, disabled):
        return False


class _FakeQuantizedTensor:
    pass


class _FakeVideoFSM:
    comfy_has_chunked_io = True
    clip_length = 17
    token_drop = 3
    vae_ratio = 16
    tile_size = 256
    tile_overlap_min = 64

    def __init__(self):
        self.normalize_calls = []

    def _normalize_pixels(self, x):
        self.normalize_calls.append(tuple(x.shape))
        return x

    def _encode_moments(self, x):
        b, _, _, h, w = x.shape
        return torch.zeros((b, 48, 5, h // 16, w // 16), dtype=torch.float32)

    def _adaptive_encode(self, x):
        return self._encode_moments(x)

    def encode_temporal(self, x, device):
        z_list = []
        for i in range(math.ceil(x.shape[2] / self.clip_length)):
            clip_x = x[:, :, i * self.clip_length:(i + 1) * self.clip_length, :, :].to(device)
            if clip_x.shape[2] < self.clip_length:
                pad_frames = clip_x[:, :, -1:].repeat(1, 1, self.clip_length - clip_x.shape[2], 1, 1)
                clip_x = torch.cat([clip_x, pad_frames], dim=2)
            z_list.append(self._adaptive_encode(self._normalize_pixels(clip_x)))
        z = torch.cat(z_list, dim=2)
        if self.token_drop > 0:
            z = z[:, :, :-self.token_drop]
        return z

    def encode(self, x, device=None):
        moments = self.encode_temporal(x, device or x.device)
        return moments[:, :24]

    def split_tiles(self, input_len):
        return [0], [input_len], []


class _FakeVAE:
    def __init__(self):
        self.first_stage_model = _FakeVideoFSM()
        self.patcher = SimpleNamespace(model=self.first_stage_model)
        self.device = torch.device("cpu")
        self.output_device = torch.device("cpu")
        self.vae_dtype = torch.float32
        self.disable_offload = False
        self.crop_input = True
        self.output_channels = 3
        self.encode_calls = []

    def process_input(self, x):
        return x * 2.0 - 1.0

    def encode(self, pixel_samples):
        self.encode_calls.append(tuple(pixel_samples.shape))
        if self.crop_input:
            h = (pixel_samples.shape[1] // 16) * 16
            w = (pixel_samples.shape[2] // 16) * 16
            pixel_samples = pixel_samples[:, :h, :w, :]
        pixels = pixel_samples[..., :self.output_channels].movedim(-1, 1).movedim(1, 0).unsqueeze(0)
        pixels_in = self.process_input(pixels).to(self.vae_dtype)
        return self.first_stage_model.encode(pixels_in, device=self.device)


class _FakeClip:
    def __init__(self):
        self.patcher = SimpleNamespace(load_device=torch.device("cpu"))
        self.quant_layer = _FakeMixedPrecisionOp(_FakeQuantizedTensor(), quant_format="nvfp4")
        self.observed_encode_flags = []

        csm = nn.Module()
        csm.quant_layer = self.quant_layer
        csm.clip = "qwen3vl"
        csm.qwen3vl = SimpleNamespace(transformer=SimpleNamespace(model=None))
        self.cond_stage_model = csm
        self.load_model_calls = 0

    def clone(self):
        cloned = _FakeClip.__new__(_FakeClip)
        cloned.patcher = SimpleNamespace(load_device=self.patcher.load_device)
        cloned.quant_layer = self.quant_layer
        cloned.observed_encode_flags = self.observed_encode_flags
        cloned.cond_stage_model = self.cond_stage_model
        cloned.load_model_calls = 0
        return cloned

    def load_model(self, tokens={}):
        self.load_model_calls += 1
        # Simulate ComfyUI CLIP resetting comfy_force_cast_weights on reload.
        self.quant_layer.comfy_force_cast_weights = True
        return self.patcher

    def tokenize(self, prompt, minimax_ref_items=None, **kwargs):
        return {"prompt": prompt, "items": list(minimax_ref_items or [])}

    def encode_from_tokens_scheduled(self, tokens, *args, **kwargs):
        self.load_model(tokens)
        self.observed_encode_flags.append(
            (self.quant_layer._full_precision_mm, self.quant_layer.comfy_force_cast_weights)
        )
        return [[torch.ones((1, 4, 16)), {"minimax_token_tags": torch.zeros((1, 4), dtype=torch.long)}]]


def _make_recording_clip(clip, record_all=False):
    """Exact replica of h3_windows.py:936-963 recording_clip."""
    c = clip.clone()
    pending = {}

    def tokenize(text, return_word_ids=False, **kwargs):
        tokens = clip.tokenize(text, return_word_ids=return_word_ids, **kwargs)
        items = kwargs.get("minimax_ref_items")
        if items:
            pending[id(tokens)] = (tokens, {"clip": clip, "text": text, "items": list(items)})
        elif record_all and "minimax_ref_items" in kwargs:
            pending[id(tokens)] = (tokens, {"clip": clip, "text": text, "items": []})
        return tokens

    def encode_from_tokens_scheduled(tokens, *args, **kwargs):
        cond = clip.encode_from_tokens_scheduled(tokens, *args, **kwargs)
        entry = pending.pop(id(tokens), None)
        if entry is not None and entry[0] is tokens:
            cond = [[t[0], dict(t[1], **{"minimax_h3_text_source": entry[1]})] for t in cond]
        return cond

    c.tokenize = tokenize
    c.encode_from_tokens_scheduled = encode_from_tokens_scheduled
    return c


@pytest.fixture(autouse=True)
def _patch_runtime_env(monkeypatch):
    monkeypatch.setattr(minimax_fast_ref, "adapt_canvas", _real_adapt_canvas)
    monkeypatch.setattr(minimax_fast_ref, "_empty_av_latent", _real_empty_av_latent)
    monkeypatch.setattr(comfy.model_management, "get_torch_device", lambda: torch.device("cpu"), raising=False)
    monkeypatch.setattr(comfy.model_management, "intermediate_device", lambda: torch.device("cpu"), raising=False)
    monkeypatch.setattr(comfy.model_management, "should_use_bf16", lambda device=None: True, raising=False)
    monkeypatch.setattr(comfy.model_management, "get_total_memory", lambda device=None: 32 * 1024**3, raising=False)
    monkeypatch.setattr(comfy.model_management, "load_models_gpu", lambda *a, **kw: None, raising=False)
    monkeypatch.setattr(comfy.model_management, "get_free_memory", lambda *a, **kw: 24 * 1024**3, raising=False)
    monkeypatch.setattr(comfy.ops, "MixedPrecisionOp", _FakeMixedPrecisionOp, raising=False)
    monkeypatch.setattr(comfy.ops, "get_disabled_quant_formats", lambda device=None: set(), raising=False)
    monkeypatch.setattr(comfy.quant_ops, "QuantizedTensor", _FakeQuantizedTensor, raising=False)
    monkeypatch.setattr(comfy.quant_ops, "QUANT_ALGOS", {"nvfp4": {}}, raising=False)

    def _cond_set_values(cond, values):
        out = []
        for t in cond:
            meta = t[1].copy()
            meta.update(values)
            out.append([t[0], meta])
        return out

    monkeypatch.setattr(node_helpers, "conditioning_set_values", _cond_set_values, raising=False)


def test_option_a_1mp_runs_single_vae_encode():
    schema = MiniMaxH3ReferenceToVideoFast.define_schema()
    inpaint_inputs = [inp for inp in schema.inputs if inp.id == "encode_inpaint_latent"]
    assert len(inpaint_inputs) == 1
    assert inpaint_inputs[0].default is True
    assert inpaint_inputs[0].optional is True

    clip = _FakeClip()
    vae = _FakeVAE()
    video = torch.rand((22, 1344, 768, 3), dtype=torch.float32)

    cond, latent, ref_video_latent = MiniMaxH3ReferenceToVideoFast.execute(
        clip=clip,
        prompt="test prompt",
        width=768,
        height=1344,
        length=22,
        vae=vae,
        ref_videos={"ref_video_0": video},
    )

    assert len(vae.encode_calls) == 1
    assert vae.encode_calls[0] == (22, 1344, 768, 3)
    minimax_refs = cond[0][1]["minimax_refs"]
    assert len(minimax_refs) == 1
    assert minimax_refs[0]["latent"].shape == (1, 24, 7, 1344 // 16, 768 // 16)
    assert ref_video_latent["samples"] is minimax_refs[0]["latent"]
    assert latent["samples"].tensors[0].shape == (1, 24, 7, 1344 // 16, 768 // 16)


def test_option_a_2mp_inpaint_encodes_full_res_and_chunked_ref(monkeypatch):
    resize_batch_sizes = []
    orig_resize_fast = minimax_fast_ref._resize_fast

    def spy_resize_fast(image, width, height, mode="gpu_bicubic", chunk_size=64):
        resize_batch_sizes.append(image.shape[0])
        return orig_resize_fast(image, width, height, mode=mode, chunk_size=chunk_size)

    monkeypatch.setattr(minimax_fast_ref, "_resize_fast", spy_resize_fast)

    clip = _FakeClip()
    vae = _FakeVAE()
    video = torch.rand((22, 1920, 1088, 3), dtype=torch.float32)

    cond, _latent, ref_video_latent = MiniMaxH3ReferenceToVideoFast.execute(
        clip=clip,
        prompt="test prompt",
        width=1088,
        height=1920,
        length=22,
        encode_inpaint_latent=True,
        vae=vae,
        ref_videos={"ref_video_0": video},
    )

    assert resize_batch_sizes
    assert all(b <= 2 for b in resize_batch_sizes), f"Unexpected full-batch resize: {resize_batch_sizes}"
    assert 22 not in resize_batch_sizes

    minimax_refs = cond[0][1]["minimax_refs"]
    assert minimax_refs[0]["latent"].shape == (1, 24, 7, 1344 // 16, 768 // 16)
    assert ref_video_latent["samples"].shape == (1, 24, 7, 1920 // 16, 1088 // 16)
    assert len(vae.encode_calls) == 2
    # Chunked ref encode resized each 17-frame clip to (1344, 768); full-res encode used (1920, 1088) directly.
    assert vae.first_stage_model.normalize_calls == [
        (1, 3, 17, 1344, 768),
        (1, 3, 17, 1344, 768),
        (1, 3, 17, 1920, 1088),
        (1, 3, 17, 1920, 1088),
    ]
    assert "encode_temporal" not in vae.first_stage_model.__dict__
    assert vae.crop_input is True


def test_option_a_2mp_non_inpaint_skips_second_encode():
    clip = _FakeClip()
    vae = _FakeVAE()
    video = torch.rand((22, 1920, 1088, 3), dtype=torch.float32)

    cond, latent, ref_video_latent = MiniMaxH3ReferenceToVideoFast.execute(
        clip=clip,
        prompt="test prompt",
        width=1088,
        height=1920,
        length=22,
        encode_inpaint_latent=False,
        vae=vae,
        ref_videos={"ref_video_0": video},
    )

    assert len(vae.encode_calls) == 1
    assert vae.first_stage_model.normalize_calls == [
        (1, 3, 17, 1344, 768),
        (1, 3, 17, 1344, 768),
    ]
    minimax_refs = cond[0][1]["minimax_refs"]
    assert minimax_refs[0]["latent"].shape == (1, 24, 7, 1344 // 16, 768 // 16)
    assert ref_video_latent["samples"] is latent["samples"].tensors[0]


def test_recording_clip_window_reencode_uses_fast_context(monkeypatch):
    inner_clip = _FakeClip()
    outer_clip = _make_recording_clip(inner_clip)
    video = torch.rand((22, 1344, 768, 3), dtype=torch.float32)

    fast_ctx_entries = []
    orig_fast_clip_context = minimax_fast_ref._fast_clip_context

    def spy_fast_clip_context(clip_obj, tokens, qwen_precision, stats):
        fast_ctx_entries.append((clip_obj, qwen_precision))
        return orig_fast_clip_context(clip_obj, tokens, qwen_precision, stats)

    monkeypatch.setattr(minimax_fast_ref, "_fast_clip_context", spy_fast_clip_context)

    cond, _latent, _ref_latent = MiniMaxH3ReferenceToVideoFast.execute(
        clip=outer_clip,
        prompt="window 0",
        width=768,
        height=1344,
        length=22,
        qwen_precision="bf16_force_nvfp4",
        ref_videos={"ref_video_0": video},
    )

    # (a) Window 0 encode inside execute did NOT re-call inner_clip.load_model() during encode_from_tokens_scheduled,
    # and quantized flags stayed unlocked during encoding and were restored afterward.
    assert outer_clip.load_model_calls == 1
    assert inner_clip.load_model_calls == 0
    assert inner_clip.observed_encode_flags == [(False, False)]
    assert inner_clip.quant_layer._full_precision_mm is True
    assert inner_clip.quant_layer.comfy_force_cast_weights is True
    assert "load_model" not in inner_clip.__dict__
    assert len(fast_ctx_entries) == 1

    # (b) Window re-encode via minimax_h3_text_source["clip"] enters _fast_clip_context with _FastClipProxy.
    src_clip = cond[0][1]["minimax_h3_text_source"]["clip"]
    assert isinstance(src_clip, _FastClipProxy)
    re_tokens = src_clip.tokenize("window 1", minimax_ref_items=[])
    re_cond = src_clip.encode_from_tokens_scheduled(re_tokens)

    assert len(re_cond) == 1
    assert len(fast_ctx_entries) == 2
    assert fast_ctx_entries[1] == (inner_clip, "bf16_force_nvfp4")
    # Initial load inside _fast_clip_context ran once; internal encode_from_tokens_scheduled load was stubbed.
    assert inner_clip.load_model_calls == 1
    assert inner_clip.observed_encode_flags == [(False, False), (False, False)]
    assert inner_clip.quant_layer._full_precision_mm is True
    assert inner_clip.quant_layer.comfy_force_cast_weights is True
    assert "load_model" not in inner_clip.__dict__


def test_fast_ref_updates_progress_bar_to_100(monkeypatch):
    import comfy.utils

    bars = []

    class _SpyBar:
        def __init__(self, total: int):
            self.total = total
            self.updates: list[tuple[int, int]] = []
            bars.append(self)

        def update_absolute(self, value: int, total: int | None = None) -> None:
            if total is not None:
                self.total = total
            self.updates.append((value, self.total))

    monkeypatch.setattr(comfy.utils, "ProgressBar", _SpyBar)
    clip = _FakeClip()
    vae = _FakeVAE()
    video = torch.rand((22, 1344, 768, 3), dtype=torch.float32)

    MiniMaxH3ReferenceToVideoFast.execute(
        clip=clip,
        vae=vae,
        prompt="test progress",
        width=768,
        height=1344,
        length=22,
        ref_videos={"ref_video_0": video},
    )
    assert len(bars) == 1
    assert bars[0].total == 100
    assert (55, 100) in bars[0].updates
    assert bars[0].updates[-1] == (100, 100)


def test_fast_ref_cancels_before_vae_load(monkeypatch):
    import comfy.model_management as mm

    class _FakeInterrupt(BaseException):
        pass

    vae_loaded = []
    monkeypatch.setattr(mm, "load_models_gpu", lambda models, **kw: vae_loaded.extend(models), raising=False)

    calls = 0

    def _interrupt_before_vae():
        nonlocal calls
        calls += 1
        if calls >= 2:
            raise _FakeInterrupt()

    monkeypatch.setattr(mm, "throw_exception_if_processing_interrupted", _interrupt_before_vae, raising=False)
    clip = _FakeClip()
    vae = _FakeVAE()
    video = torch.rand((22, 1344, 768, 3), dtype=torch.float32)

    with pytest.raises(_FakeInterrupt):
        MiniMaxH3ReferenceToVideoFast.execute(
            clip=clip,
            vae=vae,
            prompt="test cancel",
            width=768,
            height=1344,
            length=22,
            ref_videos={"ref_video_0": video},
        )

    assert vae_loaded == []
    assert vae.encode_calls == []
    assert clip.quant_layer._full_precision_mm is True
    assert clip.quant_layer.comfy_force_cast_weights is True


def test_fast_process_tokens_chunks_vit_blocks(monkeypatch):
    seen_equal_blocks = []

    def _fake_process_video_block(frames):
        return torch.ones((4, 8), dtype=torch.float32), torch.tensor([[1, 2, 2]], dtype=torch.long)

    def _fake_vision_forward(visual, x, grid_thw, equal_blocks, use_prefetch=False, progress_fn=None):
        seen_equal_blocks.append(equal_blocks)
        merged = torch.arange(equal_blocks * 4, dtype=x.dtype).view(equal_blocks * 4, 1).expand(-1, 8).clone()
        return merged, []

    monkeypatch.setattr(minimax_fast_ref, "_fast_process_video_block", _fake_process_video_block)
    monkeypatch.setattr(minimax_fast_ref, "_fast_vision_forward", _fake_vision_forward)

    class _FakeVisual:
        def fast_pos_embed_interpolate(self, grid):
            return grid

    class _FakeEmbed(nn.Module):
        def forward(self, ids, out_dtype=None):
            return torch.zeros((ids.shape[0], ids.shape[1], 8), dtype=out_dtype or torch.float32)

    class _FakeSDClip:
        special_tokens = {"pad": 0, "end": 1}
        transformer = SimpleNamespace(visual=_FakeVisual(), get_input_embeddings=lambda: _FakeEmbed())

    tokens = [[{"type": "image", "minimax_video_block": True, "data": None} for _ in range(18)]]
    fn = minimax_fast_ref._make_fast_process_tokens(torch.float32, False, {"vit": 0.0, "vit_pct": 0})
    embeds, _masks, _nums, info = fn(_FakeSDClip(), tokens, torch.device("cpu"))
    assert seen_equal_blocks == [8, 8, 2]
    assert len(info) == 18
    assert embeds.shape == (1, 18 * 4, 8)


def test_vae_latent_cache_hits_on_prompt_change_and_skips_vae_load(monkeypatch):
    minimax_fast_ref._VAE_LATENT_CACHE.clear()
    try:
        vae_ctx_calls = 0
        orig_ctx = minimax_fast_ref._fast_vae_context

        def _counting_ctx(*args, **kwargs):
            nonlocal vae_ctx_calls
            vae_ctx_calls += 1
            return orig_ctx(*args, **kwargs)

        monkeypatch.setattr(minimax_fast_ref, "_fast_vae_context", _counting_ctx)

        clip = _FakeClip()
        vae = _FakeVAE()
        video = torch.rand((22, 1664, 928, 3), dtype=torch.float32)

        # First run: >0.98 MP triggers 2 encodes (ref + inpaint)
        out1 = MiniMaxH3ReferenceToVideoFast.execute(
            clip=clip,
            vae=vae,
            prompt="prompt one",
            width=928,
            height=1664,
            length=22,
            ref_videos={"ref_video_0": video},
            encode_inpaint_latent=True,
        )
        assert vae_ctx_calls == 1
        assert len(vae.encode_calls) == 2
        assert len(minimax_fast_ref._VAE_LATENT_CACHE) == 2

        # Mutate returned tensor to confirm cache returns clones
        out1[2]["samples"].fill_(999.0)

        # Second run: prompt-only change -> full cache hit, skips _fast_vae_context
        out2 = MiniMaxH3ReferenceToVideoFast.execute(
            clip=clip,
            vae=vae,
            prompt="prompt two",
            width=928,
            height=1664,
            length=22,
            ref_videos={"ref_video_0": video},
            encode_inpaint_latent=True,
        )
        assert vae_ctx_calls == 1
        assert len(vae.encode_calls) == 2
        assert not torch.all(out2[2]["samples"] == 999.0)
    finally:
        minimax_fast_ref._VAE_LATENT_CACHE.clear()


def test_vae_latent_cache_misses_on_shape_content_and_tiling():
    minimax_fast_ref._VAE_LATENT_CACHE.clear()
    try:
        clip = _FakeClip()
        vae = _FakeVAE()
        video = torch.rand((22, 1344, 768, 3), dtype=torch.float32)

        MiniMaxH3ReferenceToVideoFast.execute(
            clip=clip, vae=vae, prompt="a", width=768, height=1344, length=22,
            vae_tiling="tiled_768", ref_videos={"ref_video_0": video},
        )
        assert len(vae.encode_calls) == 1

        # Different tiling -> miss
        MiniMaxH3ReferenceToVideoFast.execute(
            clip=clip, vae=vae, prompt="a", width=768, height=1344, length=22,
            vae_tiling="tiled_512", ref_videos={"ref_video_0": video},
        )
        assert len(vae.encode_calls) == 2

        # Different content -> miss
        video2 = video.clone()
        video2[0, 0, 0, 0] = 1.0 - video2[0, 0, 0, 0]
        MiniMaxH3ReferenceToVideoFast.execute(
            clip=clip, vae=vae, prompt="a", width=768, height=1344, length=22,
            vae_tiling="tiled_512", ref_videos={"ref_video_0": video2},
        )
        assert len(vae.encode_calls) == 3

        # Different frame count -> miss
        MiniMaxH3ReferenceToVideoFast.execute(
            clip=clip, vae=vae, prompt="a", width=768, height=1344, length=5,
            vae_tiling="tiled_512", ref_videos={"ref_video_0": video2[:5]},
        )
        assert len(vae.encode_calls) == 4
    finally:
        minimax_fast_ref._VAE_LATENT_CACHE.clear()


def test_vae_latent_cache_evicts_lru_beyond_maxsize():
    minimax_fast_ref._VAE_LATENT_CACHE.clear()
    try:
        vae = _FakeVAE()
        keys = []
        for i in range(minimax_fast_ref._VAE_LATENT_CACHE_MAX + 2):
            data = torch.full((1, 16, 16, 3), float(i), dtype=torch.float32)
            key = minimax_fast_ref._vae_cache_key("image", data, 16, 16, vae, "tiled_768", True)
            keys.append(key)
            minimax_fast_ref._vae_cache_put(key, vae, torch.zeros((1, 24, 1, 1, 1)))
        assert len(minimax_fast_ref._VAE_LATENT_CACHE) == minimax_fast_ref._VAE_LATENT_CACHE_MAX
        assert minimax_fast_ref._vae_cache_get(keys[0], vae) is None
        assert minimax_fast_ref._vae_cache_get(keys[1], vae) is None
        assert minimax_fast_ref._vae_cache_get(keys[-1], vae) is not None
    finally:
        minimax_fast_ref._VAE_LATENT_CACHE.clear()


def test_fast_ref_v3_visibility_and_tooltips():
    schema = MiniMaxH3ReferenceToVideoFast.define_schema()
    inputs = {i.id: i for i in schema.inputs}

    advanced = {
        "ref_image_size", "qwen_precision", "qwen_video_scale",
        "vae_tiling", "vae_fp16_accum", "vae_tile_batch",
        "resize_mode", "encode_inpaint_latent",
        "ref_video_0_fps", "ref_video_0_skip_first_frames", "ref_video_0_orig_frames",
        "inpaint_mask_path",
    }
    assert {k for k, v in inputs.items() if getattr(v, "advanced", False)} == advanced
    assert "Option A" not in (inputs["encode_inpaint_latent"].tooltip or "")


def test_fast_ref_disk_streaming_qwen_subset_and_vae(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Disk-streaming ref_video_0 preserves 2fps Qwen ref_items and chunked 17f VAE tail repeat."""
    import subprocess
    from _ffmpeg import find_ffmpeg, make_probe_image

    vp = tmp_path / "ref.mp4"
    # 22 frames @ 24fps, 64x64 solid frames increasing in brightness
    cmd = [
        find_ffmpeg(), "-v", "error", "-y",
        "-f", "lavfi", "-i", "color=c=red:s=64x64:d=1.0:r=24",
        "-frames:v", "22", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(vp),
    ]
    subprocess.run(cmd, check=True)

    captured_items = []
    class _Clip:
        def tokenize(self, text, minimax_ref_items=None):
            captured_items.extend(minimax_ref_items or [])
            return {"text": text}
        def load_model(self, tokens=None):
            return None
        def encode_from_tokens_scheduled(self, tokens):
            return [[torch.zeros((1, 4, 8)), {"minimax_h3_text_source": {"clip": self}}]]

    class _StreamFSM:
        clip_length = 17
        token_drop = 3
        latents_mean = torch.zeros((24,))
        latents_std = torch.ones((24,))
        def _normalize_pixels(self, x):
            return x
        def _adaptive_encode(self, x):
            # Track how many chunks/frames enter the VAE; emit 5 latents per 17f chunk
            b, _, t, h, w = x.shape
            assert t == 17
            self.calls.append((b, t, h, w))
            return torch.full((b, 48, 5, h // 16, w // 16), float(x.mean().item()))

    class _StreamVAE:
        def __init__(self):
            self.first_stage_model = _StreamFSM()
            self.first_stage_model.calls = []
            self.device = torch.device("cpu")
            self.output_device = torch.device("cpu")
            self.vae_dtype = torch.float32
            self.disable_offload = False
            self.patcher = SimpleNamespace()
        def process_input(self, x):
            return x * 2.0 - 1.0
        def encode(self, frames):
            return frames.mean().view(1, 1, 1, 1, 1)
        def vae_output_dtype(self):
            return torch.float32

    minimax_fast_ref._VAE_LATENT_CACHE.clear()
    vae = _StreamVAE()
    clip = _Clip()
    try:
        # Use 17 real frames, length=22 -> 5 tail repeat frames -> 2 chunks of 17f -> 10-3=7 latents
        out = MiniMaxH3ReferenceToVideoFast.execute(
            clip=clip,
            prompt="test",
            width=64,
            height=64,
            length=22,
            vae=vae,
            ref_videos={"ref_video_0": make_probe_image()},
            ref_video_0_path=str(vp),
            ref_video_0_fps=24.0,
            ref_video_0_skip_first_frames=0,
            ref_video_0_orig_frames=17,
        )
        cond, av_lat, ref_lat = out[0], out[1], out[2]
        # 2 fps over 22f (indices 0, 12) => 2 frames with timestamps [0.0, 0.5]
        vid_items = [it for it in captured_items if it["type"] == "video"]
        assert len(vid_items) == 1
        assert vid_items[0]["data"].shape == (2, 64, 64, 3)
        assert vid_items[0]["timestamps"] == [0.0, 0.5]
        assert len(vae.first_stage_model.calls) == 2
        assert ref_lat["samples"].shape == (1, 24, 7, 4, 4)

        # Second call hits CPU VAE cache with zero _adaptive_encode calls
        vae.first_stage_model.calls.clear()
        captured_items.clear()
        out2 = MiniMaxH3ReferenceToVideoFast.execute(
            clip=clip,
            prompt="test2",
            width=64,
            height=64,
            length=22,
            vae=vae,
            ref_videos={"ref_video_0": make_probe_image()},
            ref_video_0_path=str(vp),
            ref_video_0_fps=24.0,
            ref_video_0_skip_first_frames=0,
            ref_video_0_orig_frames=17,
        )
        assert len(vae.first_stage_model.calls) == 0
        assert torch.equal(out2[2]["samples"], ref_lat["samples"])
        assert "vae hit" in out2.ui["minimax_status"][0]["text"]
    finally:
        minimax_fast_ref._VAE_LATENT_CACHE.clear()


def test_fast_adaptive_encode_no_double_count_free_vram(monkeypatch: pytest.MonkeyPatch):
    GiB = 2 ** 30
    stats = {"eff_mode": None, "eff_batch": 0}
    fsm = _FakeVideoFSM()
    # Real free = 12 GiB (budget = 9.6 GiB < 12.3 GiB for tiled_768, >= 5.5 GiB for tiled_512).
    # Even if CUDA reports 10 GiB (reserved - allocated), pre-flight must NOT double-count it.
    monkeypatch.setattr(comfy.model_management, "get_free_memory", lambda dev: 12 * GiB)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda dev: 12 * GiB)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda dev: 2 * GiB)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda dev: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda dev: 0)

    fn = minimax_fast_ref._make_fast_adaptive_encode("tiled_768", 1, stats).__get__(fsm, type(fsm))
    x = torch.zeros((1, 3, 17, 768, 768), dtype=torch.float32)
    # Create a lightweight CUDA-typed device sentinel via a fake tensor wrapper.
    class _FakeCudaDev:
        type = "cuda"

    class _FakeX:
        shape = x.shape
        device = _FakeCudaDev()

        def __getitem__(self, item):
            return x[item]

    fn(_FakeX())
    assert stats["eff_mode"] == "tiled_512"


def test_encode_video_resized_chunked_native_progress_and_cpu_lanczos(monkeypatch: pytest.MonkeyPatch):
    vae = _FakeVAE()
    seen_ranges = []
    orig_adapt = vae.first_stage_model._adaptive_encode

    def _spy_adapt(x):
        seen_ranges.append(stats.get("vae_range"))
        return orig_adapt(x)

    vae.first_stage_model._adaptive_encode = _spy_adapt
    stats = {"vae_job_range": (0.2, 0.8), "vae_range": None}
    frames = torch.zeros((22, 64, 64, 3), dtype=torch.float32)
    minimax_fast_ref._encode_video_resized_chunked(vae, frames, 64, 64, stats=stats)
    assert len(seen_ranges) == 2
    assert seen_ranges[0] == pytest.approx((0.2, 0.5))
    assert seen_ranges[1] == pytest.approx((0.5, 0.8))

    lanczos_calls = []
    norm_inputs = []
    orig_norm = vae.first_stage_model._normalize_pixels

    def _spy_norm(x):
        norm_inputs.append(x.detach().clone())
        return orig_norm(x)

    def _spy_resize(img, w, h, crop):
        lanczos_calls.append((tuple(img.shape), float(img.min()), float(img.max()), w, h, crop))
        # Mimic PIL Lanczos: expects [0, 1], clips to [0, 1], returns [0, 1]
        return torch.nn.functional.interpolate(
            img.clamp(0.0, 1.0).permute(0, 3, 1, 2), size=(h, w), mode="bilinear", align_corners=False
        ).permute(0, 2, 3, 1)

    monkeypatch.setattr(vae.first_stage_model, "_normalize_pixels", _spy_norm)
    monkeypatch.setattr(minimax_fast_ref, "_resize", _spy_resize)
    grad_frames = torch.linspace(0.1, 0.9, 22 * 64 * 64 * 3, dtype=torch.float32).reshape(22, 64, 64, 3)
    minimax_fast_ref._encode_video_resized_chunked(vae, grad_frames, 32, 32, stats=stats, resize_mode="cpu_lanczos")
    assert len(lanczos_calls) == 2
    assert lanczos_calls[0][3:] == (32, 32, "disabled")
    # _resize must receive [0, 1] pixels (not [-1, 1]) and _normalize_pixels must receive [-1, 1] back
    assert lanczos_calls[0][1] == pytest.approx(0.1, abs=1e-3)
    assert lanczos_calls[0][2] <= 0.9 + 1e-3
    assert len(norm_inputs) == 2
    assert float(norm_inputs[0].min()) == pytest.approx(-0.8, abs=2e-2)
    assert float(norm_inputs[1].max()) == pytest.approx(0.8, abs=2e-2)


def test_fast_vae_context_enters_cuda_device_context(monkeypatch: pytest.MonkeyPatch):
    import contextlib

    events: list[tuple[str, object]] = []
    target_dev = torch.device("cuda", 1)
    vae = _FakeVAE()
    vae.device = target_dev

    @contextlib.contextmanager
    def _fake_cuda_ctx(dev):
        events.append(("enter", dev))
        try:
            yield
        finally:
            events.append(("exit", dev))

    monkeypatch.setattr(comfy.model_management, "cuda_device_context", _fake_cuda_ctx, raising=False)
    monkeypatch.setattr(
        comfy.model_management,
        "load_models_gpu",
        lambda *a, **kw: events.append(("load", None)),
    )
    monkeypatch.setattr(comfy.model_management, "get_total_memory", lambda dev: 32 * (2 ** 30))
    monkeypatch.setattr(minimax_fast_ref, "_cuda_sync", lambda dev: None)

    stats = {"vae_load": 0.0, "vae_dtype": "", "fp16_conv3d": False}
    with minimax_fast_ref._fast_vae_context(vae, "tiled_768", 1, False, stats):
        events.append(("body", None))

    assert events == [
        ("enter", target_dev),
        ("load", None),
        ("body", None),
        ("exit", target_dev),
    ]


def test_execute_logs_active_gpu_device_name(monkeypatch: pytest.MonkeyPatch, caplog):
    import logging

    seen_indices: list[int] = []

    def _fake_get_name(idx=0):
        seen_indices.append(idx)
        return f"FakeGPU-{idx}"

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", _fake_get_name)
    monkeypatch.setattr(comfy.model_management, "get_torch_device", lambda: torch.device("cuda", 1))

    clip = _FakeClip()
    with caplog.at_level(logging.INFO, logger=minimax_fast_ref.logger.name):
        MiniMaxH3ReferenceToVideoFast.execute(
            clip=clip,
            prompt="test prompt",
            width=768,
            height=1344,
            length=22,
            vae=None,
        )
    assert seen_indices == [1]
    assert "[FakeGPU-1]" in caplog.text

    seen_indices.clear()
    caplog.clear()
    monkeypatch.setattr(comfy.model_management, "get_torch_device", lambda: torch.device("cpu"))
    with caplog.at_level(logging.INFO, logger=minimax_fast_ref.logger.name):
        MiniMaxH3ReferenceToVideoFast.execute(
            clip=clip,
            prompt="test prompt",
            width=768,
            height=1344,
            length=22,
            vae=None,
        )
    assert seen_indices == []
    assert "[cpu]" in caplog.text


def test_vae_cache_key_patches_uuid_and_source_key_memo(monkeypatch: pytest.MonkeyPatch):
    vae = _FakeVAE()
    vae.patcher = SimpleNamespace(patches_uuid="p-1")
    t = torch.zeros((22, 32, 32, 3), dtype=torch.float32)

    k1 = minimax_fast_ref._vae_cache_key("video", t, 32, 32, vae, "tiled_768", True)
    vae.patcher.patches_uuid = "p-2"
    k2 = minimax_fast_ref._vae_cache_key("video", t, 32, 32, vae, "tiled_768", True)
    assert k1 != k2
    k3 = minimax_fast_ref._vae_cache_key("video", t, 32, 32, vae, "tiled_768", True, resize_mode="cpu_lanczos")
    assert k2 != k3

    fp_a = minimax_fast_ref._tensor_fingerprint(t, source_key=("a.mp4", 1, 100))
    fp_b = minimax_fast_ref._tensor_fingerprint(t, source_key=("a.mp4", 2, 100))
    assert fp_a != fp_b

    # Verify >8 frame unkeyed fingerprint does not copy 8 full frames via fancy indexing
    calls: list[int] = []
    real_fp = minimax_fast_ref._tensor_fingerprint

    def _spy_fp(data, source_key=None):
        calls.append(id(data))
        return real_fp(data, source_key=source_key)

    monkeypatch.setattr(minimax_fast_ref, "_tensor_fingerprint", _spy_fp)
    monkeypatch.setattr(minimax_fast_ref, "_VAE_LATENT_CACHE", minimax_fast_ref.OrderedDict())
    monkeypatch.setattr(comfy_extras_mh3 := sys.modules["comfy_extras.nodes_minimax_h3"], "adapt_canvas", _real_adapt_canvas)
    monkeypatch.setattr(comfy_extras_mh3, "_empty_av_latent", _real_empty_av_latent)

    clip = _FakeClip()
    vid = torch.zeros((22, 64, 64, 3), dtype=torch.float32)
    vid._minimax_source_key = ("clip.mp4", 1.0, 123, 24.0, 0, 0)
    MiniMaxH3ReferenceToVideoFast.execute(
        clip=clip,
        prompt="memo test",
        width=256,
        height=256,
        length=22,
        vae=vae,
        encode_inpaint_latent=True,
        ref_videos={"ref_video_0": vid},
    )
    assert len(calls) == 1  # memoized across main + inpaint cache key checks


def test_estimate_vae_reserve_bytes_and_target_memory_used_encode(monkeypatch: pytest.MonkeyPatch):
    img_reserve = minimax_fast_ref._estimate_vae_reserve_bytes(
        [("image", None, 48, 48)], "off", 4, torch.float16
    )
    assert img_reserve < 2 ** 30  # < 1 GiB for image-only miss even when vae_tiling == "off"

    vid_reserve = minimax_fast_ref._estimate_vae_reserve_bytes(
        [("video", None, 48, 84)], "off", 4, torch.float16
    )
    assert vid_reserve == 16 * (2 ** 30)

    # _encode_video_resized_chunked reports target (ch, cw) to vae.memory_used_encode
    vae = _FakeVAE()
    seen_shapes: list[tuple[int, ...]] = []

    def _spy_mem_used(shape, dtype):
        seen_shapes.append(tuple(shape))
        return 1234

    vae.memory_used_encode = _spy_mem_used
    orig_encode = vae.encode

    def _encode_with_mem(pixels):
        b, h, w, c = pixels.shape
        vae.memory_used_encode((b, c, pixels.shape[0], h, w), vae.vae_dtype)
        return orig_encode(pixels)

    vae.encode = _encode_with_mem
    frames = torch.zeros((22, 128, 128, 3), dtype=torch.float32)
    minimax_fast_ref._encode_video_resized_chunked(vae, frames, 64, 32)
    assert seen_shapes and seen_shapes[0][-2:] == (32, 64)
    assert vae.memory_used_encode is _spy_mem_used  # restored in finally


def test_qwen_vit_cache_hits_and_invalidates(monkeypatch: pytest.MonkeyPatch):
    import _mask_cache

    minimax_fast_ref._clear_qwen_vit_cache()
    try:
        calls = {"n": 0}

        def _fake_process_video_block(frames):
            return torch.ones((4, 8), dtype=torch.float32), torch.tensor([[1, 2, 2]], dtype=torch.long)

        def _fake_process_qwen2vl_images(data, patch_size=16, image_mean=None, image_std=None):
            return torch.ones((2, 8), dtype=torch.float32), torch.tensor([[1, 1, 2]], dtype=torch.long)

        def _fake_vision_forward(visual, x, grid_thw, equal_blocks, use_prefetch=False, progress_fn=None):
            calls["n"] += 1
            val = float(calls["n"])
            merged = torch.full((x.shape[0], 8), val, dtype=x.dtype, device=x.device)
            ds = [torch.full((x.shape[0], 8), val + 10.0, dtype=x.dtype, device=x.device)]
            return merged, ds

        monkeypatch.setattr(minimax_fast_ref, "_fast_process_video_block", _fake_process_video_block)
        monkeypatch.setattr(minimax_fast_ref, "_fast_vision_forward", _fake_vision_forward)
        monkeypatch.setattr(
            sys.modules["comfy.text_encoders.qwen_vl"],
            "process_qwen2vl_images",
            _fake_process_qwen2vl_images,
            raising=False,
        )

        class _FakeVisual:
            def fast_pos_embed_interpolate(self, grid):
                return grid

        class _FakeEmbed(nn.Module):
            def forward(self, ids, out_dtype=None):
                return torch.zeros((ids.shape[0], ids.shape[1], 8), dtype=out_dtype or torch.float32)

        class _FakeSDClip:
            special_tokens = {"pad": 0, "end": 1}
            transformer = SimpleNamespace(
                visual=_FakeVisual(),
                get_input_embeddings=lambda: _FakeEmbed(),
                preprocess_embed=lambda emb, device=None: (None, None),
            )

        sdclip = _FakeSDClip()
        patcher = SimpleNamespace(patches=None, object_patches=None, patches_uuid="u1")
        v0 = torch.zeros((2, 16, 16, 3), dtype=torch.float32)
        v1 = torch.ones((2, 16, 16, 3), dtype=torch.float32)
        img = torch.full((1, 16, 16, 3), 0.5, dtype=torch.float32)
        tokens_p1 = [[10, {"type": "image", "minimax_video_block": True, "data": v0},
                      {"type": "image", "minimax_video_block": True, "data": v1},
                      {"type": "image", "data": img}, 11]]
        tokens_p2 = [[10, 12, 13, {"type": "image", "minimax_video_block": True, "data": v0},
                      {"type": "image", "minimax_video_block": True, "data": v1},
                      {"type": "image", "data": img}, 11]]

        stats1 = {"vit": 0.0, "vit_pct": 0}
        fn1 = minimax_fast_ref._make_fast_process_tokens(
            torch.float32, False, stats1, patcher=patcher, qwen_precision="bf16_force_nvfp4"
        )
        emb1, _, _, info1 = fn1(sdclip, tokens_p1, torch.device("cpu"))
        assert calls["n"] == 2  # 1 batched video call + 1 ref_image call
        assert stats1["vit_cache_total"] == 3 and stats1["vit_cache_hits"] == 0
        assert minimax_fast_ref._QWEN_VIT_CACHE_BYTES > 0

        # Prompt-only change hits all 3 cached visual items (0 ViT calls)
        stats2 = {"vit": 0.0, "vit_pct": 0}
        fn2 = minimax_fast_ref._make_fast_process_tokens(
            torch.float32, False, stats2, patcher=patcher, qwen_precision="bf16_force_nvfp4"
        )
        emb2, _, _, info2 = fn2(sdclip, tokens_p2, torch.device("cpu"))
        assert calls["n"] == 2
        assert stats2["vit_cache_total"] == 3 and stats2["vit_cache_hits"] == 3
        for i in range(3):
            assert torch.equal(info1[i]["extra"]["grid"], info2[i]["extra"]["grid"])
            assert torch.equal(info1[i]["extra"]["deepstack"][0], info2[i]["extra"]["deepstack"][0])
            s1, sz1 = info1[i]["index"], info1[i]["size"]
            s2, sz2 = info2[i]["index"], info2[i]["size"]
            assert torch.equal(emb1[:, s1 : s1 + sz1], emb2[:, s2 : s2 + sz2])

        # Precision change -> miss
        stats3 = {"vit": 0.0, "vit_pct": 0}
        fn3 = minimax_fast_ref._make_fast_process_tokens(
            torch.float32, False, stats3, patcher=patcher, qwen_precision="bf16"
        )
        fn3(sdclip, tokens_p1, torch.device("cpu"))
        assert calls["n"] == 4 and stats3["vit_cache_hits"] == 0

        # Patch change -> miss
        patcher.patches = {"lora": 1}
        patcher.patches_uuid = "u2"
        stats4 = {"vit": 0.0, "vit_pct": 0}
        fn4 = minimax_fast_ref._make_fast_process_tokens(
            torch.float32, False, stats4, patcher=patcher, qwen_precision="bf16"
        )
        fn4(sdclip, tokens_p1, torch.device("cpu"))
        assert calls["n"] == 6 and stats4["vit_cache_hits"] == 0

        # Video content change -> miss on modified block only (v0 + img hit, v1_mod misses)
        v1_mod = v1.clone()
        v1_mod[0, 0, 0, 0] = 0.0
        tokens_mod = [[10, {"type": "image", "minimax_video_block": True, "data": v0},
                       {"type": "image", "minimax_video_block": True, "data": v1_mod},
                       {"type": "image", "data": img}, 11]]
        stats5 = {"vit": 0.0, "vit_pct": 0}
        fn5 = minimax_fast_ref._make_fast_process_tokens(
            torch.float32, False, stats5, patcher=patcher, qwen_precision="bf16"
        )
        fn5(sdclip, tokens_mod, torch.device("cpu"))
        assert calls["n"] == 7 and stats5["vit_cache_total"] == 3 and stats5["vit_cache_hits"] == 2

        # Different visual instance (even if key forged) misses due to weakref identity check
        other_vis = _FakeVisual()
        ckey = next(iter(minimax_fast_ref._QWEN_VIT_CACHE.keys()))
        assert minimax_fast_ref._qwen_vit_cache_get(ckey, other_vis, torch.device("cpu"), torch.float32) is None

        # Clear hook: single-node clear keeps ViT cache; global clear(None) wipes it
        _mask_cache.clear_cache("RFDetrAccessoryFast")
        assert len(minimax_fast_ref._QWEN_VIT_CACHE) > 0
        _mask_cache.clear_cache(None)
        assert len(minimax_fast_ref._QWEN_VIT_CACHE) == 0
        assert minimax_fast_ref._QWEN_VIT_CACHE_BYTES == 0
    finally:
        minimax_fast_ref._clear_qwen_vit_cache()


def test_qwen_vit_cache_lru_cap_and_status_pill(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    assert minimax_fast_ref._QWEN_VIT_CACHE_MAX_BYTES == 128 * 1024 * 1024
    minimax_fast_ref._clear_qwen_vit_cache()
    try:
        class _Vis:
            pass

        vis = _Vis()
        grid = torch.tensor([[1, 2, 2]], dtype=torch.long)
        # 10 floats * 4 B = 40 B merged + 24 B grid = 64 B per entry
        monkeypatch.setattr(minimax_fast_ref, "_QWEN_VIT_CACHE_MAX_BYTES", 150)
        keys = []
        for i in range(3):
            d = torch.full((1, 2, 2, 3), float(i))
            k = minimax_fast_ref._qwen_vit_cache_key(vis, None, "bf16", torch.float32, "video_block", d, grid)
            keys.append(k)
            minimax_fast_ref._qwen_vit_cache_put(k, vis, torch.full((1, 10), float(i)), [], grid, torch.float32)

        assert minimax_fast_ref._QWEN_VIT_CACHE_BYTES <= 150
        assert minimax_fast_ref._qwen_vit_cache_get(keys[0], vis, torch.device("cpu"), torch.float32) is None
        assert minimax_fast_ref._qwen_vit_cache_get(keys[1], vis, torch.device("cpu"), torch.float32) is not None
        assert minimax_fast_ref._qwen_vit_cache_get(keys[2], vis, torch.device("cpu"), torch.float32) is not None

        # Touch key 1 so key 2 becomes LRU; inserting key 3 evicts key 2
        d3 = torch.full((1, 2, 2, 3), 3.0)
        k3 = minimax_fast_ref._qwen_vit_cache_key(vis, None, "bf16", torch.float32, "video_block", d3, grid)
        # Re-read key 1 to make it MRU
        assert minimax_fast_ref._qwen_vit_cache_get(keys[1], vis, torch.device("cpu"), torch.float32) is not None
        minimax_fast_ref._qwen_vit_cache_put(k3, vis, torch.full((1, 10), 3.0), [], grid, torch.float32)
        assert minimax_fast_ref._qwen_vit_cache_get(keys[2], vis, torch.device("cpu"), torch.float32) is None
        assert minimax_fast_ref._qwen_vit_cache_get(keys[1], vis, torch.device("cpu"), torch.float32) is not None

        # Oversized single entry is not cached
        big_k = minimax_fast_ref._qwen_vit_cache_key(vis, None, "bf16", torch.float32, "video_block", torch.zeros(1, 2, 2, 3), grid)
        minimax_fast_ref._qwen_vit_cache_put(big_k, vis, torch.zeros((10, 10)), [], grid, torch.float32)
        assert minimax_fast_ref._qwen_vit_cache_get(big_k, vis, torch.device("cpu"), torch.float32) is None

        # Status pill surfaces 'vit hit' on full ViT cache hit
        monkeypatch.setattr(minimax_fast_ref, "_QWEN_VIT_CACHE_MAX_BYTES", 128 * 1024 * 1024)
        minimax_fast_ref._clear_qwen_vit_cache()
        monkeypatch.setattr(minimax_fast_ref, "_fast_process_video_block", lambda f: (torch.ones((4, 8)), torch.tensor([[1, 2, 2]])))
        monkeypatch.setattr(minimax_fast_ref, "_fast_vision_forward", lambda *a, **kw: (torch.ones((4, 8)), []))
        monkeypatch.setattr(sys.modules["comfy_extras.nodes_minimax_h3"], "adapt_canvas", _real_adapt_canvas)
        monkeypatch.setattr(sys.modules["comfy_extras.nodes_minimax_h3"], "_empty_av_latent", _real_empty_av_latent)

        class _VClip(_FakeClip):
            def __init__(self):
                super().__init__()
                self.cond_stage_model.qwen3vl = SimpleNamespace(
                    special_tokens={"pad": 0, "end": 1},
                    transformer=SimpleNamespace(
                        model=None,
                        visual=_Vis(),
                        get_input_embeddings=lambda: (lambda ids, out_dtype=None: torch.zeros((ids.shape[0], ids.shape[1], 8), dtype=out_dtype or torch.float32)),
                    ),
                )
                self.cond_stage_model.qwen3vl.transformer.visual.fast_pos_embed_interpolate = lambda g: g
                self.cond_stage_model.qwen3vl.process_tokens = lambda tokens, dev: None

            def encode_from_tokens_scheduled(self, tokens, *args, **kwargs):
                self.load_model(tokens)
                self.cond_stage_model.qwen3vl.process_tokens(
                    [[{"type": "image", "minimax_video_block": True, "data": torch.zeros((2, 16, 16, 3))}]],
                    torch.device("cpu"),
                )
                return [[torch.ones((1, 4, 8)), {"minimax_token_tags": torch.zeros((1, 4), dtype=torch.long)}]]

        vc = _VClip()
        out1 = MiniMaxH3ReferenceToVideoFast.execute(clip=vc, prompt="p1", width=256, height=256, length=22, vae=None)
        assert "vit hit" not in out1.ui["minimax_status"][0]["text"]
        out2 = MiniMaxH3ReferenceToVideoFast.execute(clip=vc, prompt="p2", width=256, height=256, length=22, vae=None)
        assert "vit hit" in out2.ui["minimax_status"][0]["text"]
        assert out2.ui["minimax_status"][0]["tone"] == "ok"
    finally:
        minimax_fast_ref._clear_qwen_vit_cache()


def test_qwen_vit_cache_thread_safety_and_tight_storage():
    import threading

    minimax_fast_ref._clear_qwen_vit_cache()
    try:
        class _Vis:
            pass

        vis = _Vis()
        grid = torch.tensor([[1, 2, 2]], dtype=torch.long)

        # #6: sliced view of larger 8-block CPU buffer is cloned so storage == exact nbytes
        big = torch.arange(8 * 16, dtype=torch.float32).reshape(8, 16)
        sliced_view = big[2:3]
        assert sliced_view.is_contiguous()
        assert sliced_view.untyped_storage().nbytes() > minimax_fast_ref._tensor_nbytes(sliced_view)
        key_s = minimax_fast_ref._qwen_vit_cache_key(vis, None, "bf16", torch.float32, "video_block", torch.zeros(1, 2, 2, 3), grid)
        minimax_fast_ref._qwen_vit_cache_put(key_s, vis, sliced_view, [big[4:5]], grid, torch.float32)
        _, cached_m, cached_ds, cached_g, _ = minimax_fast_ref._QWEN_VIT_CACHE[key_s]
        assert cached_m.untyped_storage().nbytes() == minimax_fast_ref._tensor_nbytes(cached_m)
        assert cached_ds[0].untyped_storage().nbytes() == minimax_fast_ref._tensor_nbytes(cached_ds[0])
        assert cached_g.untyped_storage().nbytes() == minimax_fast_ref._tensor_nbytes(cached_g)

        # #3: concurrent get/put/clear must not raise KeyError/RuntimeError
        errors: list[BaseException] = []
        stop = threading.Event()
        keys = [
            minimax_fast_ref._qwen_vit_cache_key(vis, None, "bf16", torch.float32, "video_block", torch.full((1, 2, 2, 3), float(i)), grid)
            for i in range(6)
        ]

        def _rw():
            try:
                i = 0
                while not stop.is_set():
                    k = keys[i % len(keys)]
                    minimax_fast_ref._qwen_vit_cache_put(k, vis, torch.ones((1, 8)), [], grid, torch.float32)
                    minimax_fast_ref._qwen_vit_cache_get(k, vis, torch.device("cpu"), torch.float32)
                    i += 1
            except BaseException as exc:
                errors.append(exc)

        def _clr():
            try:
                while not stop.is_set():
                    minimax_fast_ref._clear_qwen_vit_cache()
            except BaseException as exc:
                errors.append(exc)

        t1 = threading.Thread(target=_rw)
        t2 = threading.Thread(target=_clr)
        t1.start()
        t2.start()
        threading.Event().wait(0.15)
        stop.set()
        t1.join()
        t2.join()
        assert not errors, f"Concurrent ViT cache errors: {errors}"
    finally:
        minimax_fast_ref._clear_qwen_vit_cache()


def test_vae_latent_cache_cleared_by_global_clear_hook(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import _mask_cache
    import folder_paths

    monkeypatch.setattr(folder_paths, "get_user_directory", lambda: str(tmp_path))
    minimax_fast_ref._clear_vae_latent_cache()
    minimax_fast_ref._clear_qwen_vit_cache()
    vae = SimpleNamespace(first_stage_model=SimpleNamespace())
    minimax_fast_ref._vae_cache_put(("k",), vae, torch.zeros((1, 4, 2, 2, 2)))
    assert len(minimax_fast_ref._VAE_LATENT_CACHE) == 1
    _mask_cache.clear_cache(None, base_dir=str(tmp_path))
    assert len(minimax_fast_ref._VAE_LATENT_CACHE) == 0


def test_vae_latent_disk_cache_persists_prunes_and_clears(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import os
    import time
    import _mask_cache
    import folder_paths

    monkeypatch.setattr(folder_paths, "get_user_directory", lambda: str(tmp_path))
    minimax_fast_ref._clear_vae_latent_cache()

    def _make_vae(ckpt: str, patches=None):
        patcher = SimpleNamespace(
            cached_patcher_init=(None, (f"/models/vae/{ckpt}",)),
            patches=patches or {},
            object_patches={},
            patches_uuid="uuid-1" if patches else "rand-uuid-" + str(id(ckpt)),
        )
        v = _FakeVAE()
        v.patcher = patcher
        return v

    vae1 = _make_vae("minimax_h3_video_vae_int8_convrot.safetensors")
    vae2 = _make_vae("minimax_h3_video_vae_int8_convrot.safetensors")  # fresh instance simulating restart
    vae_other = _make_vae("other_vae.safetensors")
    data = torch.full((1, 16, 16, 3), 0.25, dtype=torch.float32)
    latent = torch.arange(64, dtype=torch.float32).reshape(1, 4, 2, 2, 4)

    k1 = minimax_fast_ref._vae_cache_key("image", data, 16, 16, vae1, "tiled_768", True)
    minimax_fast_ref._vae_cache_put(k1, vae1, latent)
    disk_dir = Path(minimax_fast_ref._vae_disk_cache_dir())
    files = list(disk_dir.glob("*.safetensors"))
    assert len(files) == 1

    # Simulate restart: wipe RAM dict only, query with brand-new vae2 instance
    with minimax_fast_ref._VAE_LATENT_CACHE_LOCK:
        minimax_fast_ref._VAE_LATENT_CACHE.clear()
    k2 = minimax_fast_ref._vae_cache_key("image", data, 16, 16, vae2, "tiled_768", True)
    hit = minimax_fast_ref._vae_cache_get(k2, vae2)
    assert hit is not None and torch.equal(hit, latent)
    hit.zero_()
    assert torch.equal(minimax_fast_ref._vae_cache_get(k2, vae2), latent)

    # Different checkpoint must miss disk cache
    k_other = minimax_fast_ref._vae_cache_key("image", data, 16, 16, vae_other, "tiled_768", True)
    assert minimax_fast_ref._vae_cache_get(k_other, vae_other) is None

    # Corrupt file is removed and returns None cleanly
    files[0].write_bytes(b"not-a-safetensor")
    with minimax_fast_ref._VAE_LATENT_CACHE_LOCK:
        minimax_fast_ref._VAE_LATENT_CACHE.clear()
    assert minimax_fast_ref._vae_cache_get(k2, vae2) is None
    assert not files[0].exists()

    # LRU pruning trims oldest file first
    f_old = disk_dir / "old.safetensors"
    f_new = disk_dir / "new.safetensors"
    f_old.write_bytes(b"x" * 100)
    f_new.write_bytes(b"y" * 100)
    now = time.time()
    os.utime(f_old, (now - 60, now - 60))
    os.utime(f_new, (now, now))
    minimax_fast_ref._prune_vae_disk_cache(str(disk_dir), max_bytes=120)
    assert not f_old.exists() and f_new.exists()

    # Global clear removes disk .safetensors too
    minimax_fast_ref._vae_cache_put(k1, vae1, latent)
    _mask_cache.clear_cache(None, base_dir=str(tmp_path))
    assert list(disk_dir.glob("*.safetensors")) == []


def test_streamed_ref_video_caps_canvas_for_decode_images_parity(monkeypatch: pytest.MonkeyPatch):
    import _ffmpeg

    monkeypatch.setattr(sys.modules["comfy_extras.nodes_minimax_h3"], "adapt_canvas", _real_adapt_canvas)
    monkeypatch.setattr(sys.modules["comfy_extras.nodes_minimax_h3"], "_empty_av_latent", _real_empty_av_latent)

    for (raw_w, raw_h), (w, h), expect_cw_ch in [
        ((1920, 1080), (1024, 576), (1024, 576)),
        ((1920, 1080), (960, 544), (960, 544)),
        ((1080, 1920), (928, 1664), (768, 1376)),
        ((1080, 1920), (1088, 1920), (768, 1344)),
    ]:
        seen_qwen_sizes = []
        monkeypatch.setattr(
            minimax_fast_ref,
            "probe_video",
            lambda _p, rw=raw_w, rh=raw_h: {"width": rw, "height": rh, "fps": 24.0, "duration": 1.0, "nb_frames": 22, "has_audio": False, "rotation": 0},
        )
        monkeypatch.setattr(
            minimax_fast_ref,
            "_decode_qwen_video_subset",
            lambda _p, qw, qh, **_kw: seen_qwen_sizes.append((qw, qh)) or torch.zeros((2, qh, qw, 3)),
        )
        clip = _FakeClip()
        MiniMaxH3ReferenceToVideoFast.execute(
            clip=clip,
            prompt="p",
            width=w,
            height=h,
            length=22,
            vae=None,
            ref_videos={"ref_video_0": _ffmpeg.make_probe_image()},
            ref_video_0_path="dummy.mp4",
            ref_video_0_fps=24.0,
            ref_video_0_orig_frames=22,
        )
        assert seen_qwen_sizes == [expect_cw_ch], f"{(raw_w, raw_h)} @ {(w, h)}: got {seen_qwen_sizes}, expected {[expect_cw_ch]}"


def test_vit_batch_dedup_and_ref_image_source_key(monkeypatch: pytest.MonkeyPatch):
    minimax_fast_ref._clear_qwen_vit_cache()
    fwd_calls = []

    class _Vis:
        def fast_pos_embed_interpolate(self, g):
            return g

    def _fake_fwd(visual, cat_flatten, cat_grid, equal_blocks, **kw):
        fwd_calls.append(int(equal_blocks))
        return torch.arange(equal_blocks * 4, dtype=torch.float32).reshape(equal_blocks * 4, 1).expand(-1, 8).clone(), []

    monkeypatch.setattr(minimax_fast_ref, "_fast_process_video_block", lambda f: (torch.ones((4, 8)), torch.tensor([[1, 2, 2]])))
    monkeypatch.setattr(minimax_fast_ref, "_fast_vision_forward", _fake_fwd)
    monkeypatch.setattr(sys.modules["comfy_extras.nodes_minimax_h3"], "adapt_canvas", _real_adapt_canvas)
    monkeypatch.setattr(sys.modules["comfy_extras.nodes_minimax_h3"], "_empty_av_latent", _real_empty_av_latent)

    captured_ref_items = []
    class _DupClip(_FakeClip):
        def __init__(self):
            super().__init__()
            self.cond_stage_model.qwen3vl = SimpleNamespace(
                special_tokens={"pad": 0, "end": 1},
                transformer=SimpleNamespace(
                    model=None,
                    visual=_Vis(),
                    get_input_embeddings=lambda: (lambda ids, out_dtype=None: torch.zeros((ids.shape[0], ids.shape[1], 8), dtype=out_dtype or torch.float32)),
                ),
            )
            self.cond_stage_model.qwen3vl.process_tokens = lambda tokens, dev: None

        def tokenize(self, prompt, minimax_ref_items=None):
            captured_ref_items.extend(minimax_ref_items or [])
            return {"text": prompt}

        def encode_from_tokens_scheduled(self, tokens, *args, **kwargs):
            self.load_model(tokens)
            dup = torch.zeros((2, 16, 16, 3))
            self.cond_stage_model.qwen3vl.process_tokens(
                [[
                    {"type": "image", "minimax_video_block": True, "data": dup},
                    {"type": "image", "minimax_video_block": True, "data": dup.clone()},
                ]],
                torch.device("cpu"),
            )
            return [[torch.ones((1, 4, 8)), {"minimax_token_tags": torch.zeros((1, 4), dtype=torch.long)}]]

    try:
        ref_img = torch.zeros((1, 128, 128, 3))
        ref_img._minimax_source_key = ("img_file", 123)
        MiniMaxH3ReferenceToVideoFast.execute(
            clip=_DupClip(),
            prompt="dup",
            width=64,
            height=64,
            length=22,
            vae=None,
            ref_images={"ref_image_0": ref_img},
        )
        # Identical consecutive video blocks computed once, not twice
        assert fwd_calls == [1]
        # Resized ref_image carries _minimax_source_key with resized (tw, th, resize_mode) suffix
        img_item = next(it for it in captured_ref_items if it["type"] == "image")
        assert getattr(img_item["data"], "_minimax_source_key", None) == (("img_file", 123), "img", 64, 64, "gpu_bicubic")
    finally:
        minimax_fast_ref._clear_qwen_vit_cache()


def test_fast_ref_inpaint_fill_grey_streamed_and_cache_isolated(tmp_path: Path):
    import subprocess
    from _ffmpeg import find_ffmpeg, make_probe_image
    from mask_nodes import write_raw_mask_u8

    vp = tmp_path / "src_red.mp4"
    subprocess.run([
        find_ffmpeg(), "-v", "error", "-y",
        "-f", "lavfi", "-i", "color=c=red:s=64x64:d=1.0:r=24",
        "-frames:v", "22", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(vp),
    ], check=True)
    # Full mask == 1.0 -> every pixel filled to mid-grey (0.5 in [0,1] -> 0.0 in [-1,1]).
    rmk = tmp_path / "full.rmk"
    write_raw_mask_u8(torch.ones((22, 64, 64), dtype=torch.float32), str(rmk))

    seen_qwen = []
    class _Clip:
        def tokenize(self, text, minimax_ref_items=None):
            seen_qwen.extend([it["data"].clone() for it in (minimax_ref_items or []) if it["type"] == "video"])
            return {"text": text}
        def load_model(self, tokens=None):
            return None
        def encode_from_tokens_scheduled(self, tokens):
            return [[torch.zeros((1, 4, 8)), {"minimax_h3_text_source": {"clip": self}}]]

    class _FSM:
        clip_length = 17
        token_drop = 3
        latents_mean = torch.zeros((24,))
        latents_std = torch.ones((24,))
        def __init__(self):
            self.means = []
        def _normalize_pixels(self, x):
            return x
        def _adaptive_encode(self, x):
            self.means.append(float(x.abs().mean().item()))
            return torch.full((x.shape[0], 48, 5, x.shape[3] // 16, x.shape[4] // 16), float(x.mean().item()))

    class _VAE:
        def __init__(self):
            self.first_stage_model = _FSM()
            self.device = torch.device("cpu")
            self.output_device = torch.device("cpu")
            self.vae_dtype = torch.float32
            self.disable_offload = False
            self.patcher = SimpleNamespace()
        def process_input(self, x):
            return x * 2.0 - 1.0
        def encode(self, frames):
            return frames.mean().view(1, 1, 1, 1, 1)
        def vae_output_dtype(self):
            return torch.float32

    minimax_fast_ref._clear_vae_latent_cache()
    try:
        vae = _VAE()
        out_raw = MiniMaxH3ReferenceToVideoFast.execute(
            clip=_Clip(), prompt="t", width=64, height=64, length=22, vae=vae,
            ref_videos={"ref_video_0": make_probe_image()},
            ref_video_0_path=str(vp), ref_video_0_fps=24.0, ref_video_0_orig_frames=22,
            inpaint_mask_path=str(rmk), inpaint_fill_grey=False,
        )
        raw_abs = max(vae.first_stage_model.means)
        assert raw_abs > 0.5  # red video in [-1, 1]

        vae.first_stage_model.means.clear()
        seen_qwen.clear()
        out_grey = MiniMaxH3ReferenceToVideoFast.execute(
            clip=_Clip(), prompt="t", width=64, height=64, length=22, vae=vae,
            ref_videos={"ref_video_0": make_probe_image()},
            ref_video_0_path=str(vp), ref_video_0_fps=24.0, ref_video_0_orig_frames=22,
            inpaint_mask_path=str(rmk), inpaint_fill_grey=True,
        )
        # <Video 1> ref_blocks hits unmasked cache; only inpaint_latent encodes with neutral grey (0.0 in [-1, 1])!
        assert len(vae.first_stage_model.means) == 2
        assert max(vae.first_stage_model.means) == pytest.approx(0.0, abs=1e-6)
        raw_ref = out_raw[0][0][1]["minimax_refs"][0]["latent"]
        grey_ref = out_grey[0][0][1]["minimax_refs"][0]["latent"]
        assert torch.equal(raw_ref, grey_ref)
        assert not torch.equal(out_raw[2]["samples"], out_grey[2]["samples"])
        # Qwen3-VL still received the real red video (R >> G).
        assert float(seen_qwen[0][..., 0].mean()) > 0.8 and float(seen_qwen[0][..., 1].mean()) < 0.2
    finally:
        minimax_fast_ref._clear_vae_latent_cache()


def test_read_grey_fill_mask_erode_and_border_preserve(tmp_path: Path):
    from mask_nodes import RawMaskReader, write_raw_mask_u8

    # 80x80 mask: white block touching bottom edge (rows 30..79, cols 15..64)
    m = torch.zeros((2, 80, 80), dtype=torch.float32)
    m[:, 30:80, 15:65] = 1.0
    rmk = tmp_path / "edge.rmk"
    write_raw_mask_u8(m, str(rmk))

    mr0 = RawMaskReader(str(rmk))
    try:
        out0 = minimax_fast_ref._read_grey_fill_mask(mr0, 2, 80, 80, erode_px=0)
    finally:
        mr0.close()
    assert torch.equal(out0, m > 0.5)

    r = 10
    mr1 = RawMaskReader(str(rmk))
    try:
        out1 = minimax_fast_ref._read_grey_fill_mask(mr1, 2, 80, 80, erode_px=r)
    finally:
        mr1.close()
    # Interior shrinks inward by r px on non-border sides; bottom edge stays filled (replicate pad).
    expected = torch.zeros((2, 80, 80), dtype=torch.bool)
    expected[:, 30 + r : 80, 15 + r : 65 - r] = True
    assert torch.equal(out1, expected)


def test_fast_ref_inpaint_fill_grey_erode_invalidates_cache(tmp_path: Path):
    import subprocess
    from _ffmpeg import find_ffmpeg, make_probe_image
    from mask_nodes import write_raw_mask_u8

    vp = tmp_path / "src_red_e.mp4"
    subprocess.run([
        find_ffmpeg(), "-v", "error", "-y",
        "-f", "lavfi", "-i", "color=c=red:s=64x64:d=1.0:r=24",
        "-frames:v", "22", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(vp),
    ], check=True)
    m = torch.zeros((22, 64, 64), dtype=torch.float32)
    m[:, 16:48, 16:48] = 1.0
    rmk = tmp_path / "box.rmk"
    write_raw_mask_u8(m, str(rmk))

    class _Clip:
        def tokenize(self, text, minimax_ref_items=None):
            return {"text": text}
        def load_model(self, tokens=None):
            return None
        def encode_from_tokens_scheduled(self, tokens):
            return [[torch.zeros((1, 4, 8)), {"minimax_h3_text_source": {"clip": self}}]]

    class _FSM:
        clip_length = 17
        token_drop = 3
        latents_mean = torch.zeros((24,))
        latents_std = torch.ones((24,))
        def __init__(self):
            self.calls = 0
        def _normalize_pixels(self, x):
            return x
        def _adaptive_encode(self, x):
            self.calls += 1
            return torch.full((x.shape[0], 48, 5, x.shape[3] // 16, x.shape[4] // 16), float(x.mean().item()))

    class _VAE:
        def __init__(self):
            self.first_stage_model = _FSM()
            self.device = torch.device("cpu")
            self.output_device = torch.device("cpu")
            self.vae_dtype = torch.float32
            self.disable_offload = False
            self.patcher = SimpleNamespace()
        def process_input(self, x):
            return x * 2.0 - 1.0
        def encode(self, frames):
            return frames.mean().view(1, 1, 1, 1, 1)
        def vae_output_dtype(self):
            return torch.float32

    minimax_fast_ref._clear_vae_latent_cache()
    try:
        vae = _VAE()
        out0 = MiniMaxH3ReferenceToVideoFast.execute(
            clip=_Clip(), prompt="t", width=64, height=64, length=22, vae=vae,
            ref_videos={"ref_video_0": make_probe_image()},
            ref_video_0_path=str(vp), ref_video_0_fps=24.0, ref_video_0_orig_frames=22,
            inpaint_mask_path=str(rmk), inpaint_fill_grey=True, inpaint_fill_grey_erode=0,
        )
        calls_after_e0 = vae.first_stage_model.calls  # main (2 chunks) + inpaint (2 chunks) = 4
        assert calls_after_e0 == 4

        # Changing erode invalidates only inpaint latent (2 new chunks); main hits cache.
        out8 = MiniMaxH3ReferenceToVideoFast.execute(
            clip=_Clip(), prompt="t", width=64, height=64, length=22, vae=vae,
            ref_videos={"ref_video_0": make_probe_image()},
            ref_video_0_path=str(vp), ref_video_0_fps=24.0, ref_video_0_orig_frames=22,
            inpaint_mask_path=str(rmk), inpaint_fill_grey=True, inpaint_fill_grey_erode=8,
        )
        assert vae.first_stage_model.calls == calls_after_e0 + 2
        assert not torch.equal(out0[2]["samples"], out8[2]["samples"])

        # Also verify _encode_video_resized_chunked (in-memory tensor path) respects fill_mask_erode
        frames_mem = torch.ones((22, 64, 64, 3), dtype=torch.float32)
        z_mem_e0 = minimax_fast_ref._encode_video_resized_chunked(
            vae, frames_mem, 64, 64, fill_mask_path=str(rmk), fill_mask_erode=0
        )
        z_mem_e8 = minimax_fast_ref._encode_video_resized_chunked(
            vae, frames_mem, 64, 64, fill_mask_path=str(rmk), fill_mask_erode=8
        )
        assert not torch.equal(z_mem_e0, z_mem_e8)
    finally:
        minimax_fast_ref._clear_vae_latent_cache()


def test_qwen_vit_cache_cpu_non_aliasing_and_dead_weakref_eviction():
    import gc

    minimax_fast_ref._clear_qwen_vit_cache()
    try:
        class _Vis:
            pass

        vis1 = _Vis()
        grid = torch.tensor([[1, 2, 2]], dtype=torch.long)
        d = torch.zeros((1, 2, 2, 3), dtype=torch.float32)
        k1 = minimax_fast_ref._qwen_vit_cache_key(vis1, None, "bf16", torch.float32, "video_block", d, grid)
        minimax_fast_ref._qwen_vit_cache_put(
            k1, vis1, torch.ones((1, 8), dtype=torch.float32), [torch.full((1, 8), 2.0)], grid, torch.float32
        )

        # CPU hit with matching dtype must NOT alias cached tensors
        hit = minimax_fast_ref._qwen_vit_cache_get(k1, vis1, torch.device("cpu"), torch.float32)
        assert hit is not None
        m_hit, ds_hit, g_hit = hit
        m_hit.fill_(99.0)
        ds_hit[0].fill_(88.0)
        g_hit.fill_(77)

        hit2 = minimax_fast_ref._qwen_vit_cache_get(k1, vis1, torch.device("cpu"), torch.float32)
        assert hit2 is not None
        assert float(hit2[0].mean()) == 1.0
        assert float(hit2[1][0].mean()) == 2.0
        assert torch.equal(hit2[2], grid)

        # Unloading vis1 (GC) causes next put to sweep dead weakref entry and reclaim bytes
        del vis1, hit, hit2, m_hit, ds_hit, g_hit
        gc.collect()
        vis2 = _Vis()
        k2 = minimax_fast_ref._qwen_vit_cache_key(vis2, None, "bf16", torch.float32, "video_block", d, grid)
        minimax_fast_ref._qwen_vit_cache_put(k2, vis2, torch.ones((1, 4), dtype=torch.float32), [], grid, torch.float32)
        assert len(minimax_fast_ref._QWEN_VIT_CACHE) == 1
        assert k1 not in minimax_fast_ref._QWEN_VIT_CACHE
        assert minimax_fast_ref._QWEN_VIT_CACHE_BYTES == (
            minimax_fast_ref._tensor_nbytes(torch.ones((1, 4), dtype=torch.float32))
            + minimax_fast_ref._tensor_nbytes(grid)
        )
    finally:
        minimax_fast_ref._clear_qwen_vit_cache()
