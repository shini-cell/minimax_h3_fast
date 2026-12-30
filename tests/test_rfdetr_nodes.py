"""Unit tests for rfdetr_nodes.py (RFDetrAccessoryFast)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch

from rfdetr_nodes import (
    DEFAULT_ENABLED_CLASSES,
    RFDETR_CLASS_IDS,
    RFDetrAccessoryFast,
    filter_consecutive_runs,
    resolve_rfdetr_class_ids,
    run_rfdetr_accessory_masks,
)


def test_resolve_rfdetr_defaults_and_toggles():
    always, glove = resolve_rfdetr_class_ids()
    assert glove is True
    assert always == {13, 14, 15, 18}
    assert DEFAULT_ENABLED_CLASSES == {"glasses", "hat", "headband", "glove", "watch"}

    always2, glove2 = resolve_rfdetr_class_ids(glasses=False, glove=False, shoe=True, bag_wallet=True)
    assert glove2 is False
    assert 13 not in always2
    assert 23 in always2 and 24 in always2

    all_off = {k: False for k in RFDETR_CLASS_IDS}
    assert resolve_rfdetr_class_ids(**all_off) == (set(), False)


def test_resolve_rfdetr_selection_empty_and_unknown():
    from rfdetr_nodes import resolve_rfdetr_selection

    assert resolve_rfdetr_selection(None) == ({13, 14, 15, 18}, True)
    assert resolve_rfdetr_selection([]) == (set(), False)
    assert resolve_rfdetr_selection(["glasses", "unknown_class"]) == ({13}, False)


def test_filter_consecutive_runs():
    assert filter_consecutive_runs([True, False, True, True, False, True, True, True, False], min_run=3) == [
        False, False, False, False, False, True, True, True, False
    ]
    assert filter_consecutive_runs([True, False, True], min_run=1) == [True, False, True]
    assert filter_consecutive_runs([], min_run=3) == []


class _FakePredictor:
    def __init__(self, per_frame: list[SimpleNamespace]):
        self._per_frame = per_frame
        self._idx = 0
        self.batch_args: list[int | None] = []

    def predict(self, frames, threshold=0.30, include_source_image=False, batch=None):
        self.batch_args.append(batch)
        n = len(frames)
        out = self._per_frame[self._idx : self._idx + n]
        self._idx += n
        return out


class _FakeDet:
    def __init__(self, class_id, mask):
        self.class_id = class_id
        self.mask = mask

    def __len__(self) -> int:
        return len(self.class_id)


def test_run_rfdetr_accessory_masks_temporal_glove_and_active_frames():
    def _det(items: list[tuple[int, np.ndarray]]):
        if not items:
            return SimpleNamespace(detections=_FakeDet([], None))
        cids = np.array([c for c, _ in items], dtype=np.int32)
        masks = np.stack([m for _, m in items], axis=0)
        return SimpleNamespace(detections=_FakeDet(cids, masks))

    m_hat = np.zeros((16, 16), dtype=bool)
    m_hat[0:4, 0:4] = True
    m_glove = np.zeros((16, 16), dtype=bool)
    m_glove[8:12, 8:12] = True
    m_bag = np.zeros((16, 16), dtype=bool)
    m_bag[12:16, 0:4] = True

    # f0: 1-frame glove blip (dropped) + hat (kept) + bag (disabled)
    # f1: empty
    # f2..f4: 3-frame real glove run (kept)
    # f5: padded tail (copies f4)
    preds = [
        _det([(14, m_hat), (17, m_glove), (24, m_bag)]),
        _det([]),
        _det([(17, m_glove)]),
        _det([(17, m_glove)]),
        _det([(17, m_glove)]),
    ]
    images = torch.zeros((6, 16, 16, 3), dtype=torch.float32)
    out = run_rfdetr_accessory_masks(
        _FakePredictor(preds),
        images,
        always_ids={14},
        glove_enabled=True,
        threshold=0.30,
        batch_size=2,
        glove_min_consec_frames=3,
        active_frames=5,
        device=torch.device("cpu"),
    )
    assert out.shape == (6, 16, 16)
    assert out[0, 1, 1].item() == 1.0  # hat kept
    assert out[0, 10, 10].item() == 0.0  # 1-frame glove dropped
    assert out[0, 14, 1].item() == 0.0  # bag disabled
    assert out[1].sum().item() == 0.0
    for fi in (2, 3, 4, 5):
        assert out[fi, 10, 10].item() == 1.0  # 3-frame glove kept + f5 tail copied


def test_rfdetr_node_schema_and_all_off():
    schema = RFDetrAccessoryFast.define_schema()
    assert schema.node_id == "RFDetrAccessoryFast"
    inputs = {inp.id: inp for inp in schema.inputs}
    assert {"threshold", "batch_size", "glove_min_consec_frames", "active_frames", "protect_classes"}.issubset(inputs.keys())
    assert set(RFDETR_CLASS_IDS.keys()).isdisjoint(inputs.keys())

    pc = inputs["protect_classes"]
    assert pc.io_type == "COMBO"
    assert pc.chip is True
    assert pc.default == ["glasses", "hat", "headband", "glove", "watch"]
    assert inputs["output_native_res"].default is True
    assert inputs["disk_cache"].default is True

    visible = {"image", "model", "threshold", "protect_classes", "source_video_path"}
    assert {k for k, v in inputs.items() if not getattr(v, "advanced", False)} == visible
    assert all(getattr(inputs[k], "advanced", False) is True for k in inputs if k not in visible)

    images = torch.zeros((2, 16, 16, 3), dtype=torch.float32)
    out = RFDetrAccessoryFast.execute(image=images, protect_classes=[])[0]
    assert out.shape == (2, 16, 16)
    assert float(out.sum()) == 0.0

    out_unknown = RFDetrAccessoryFast.execute(image=images, protect_classes=["unknown_class"])[0]
    assert float(out_unknown.sum()) == 0.0


def test_run_rfdetr_output_native_res_and_chunked_copy():
    m_hat = np.zeros((420, 420), dtype=bool)
    m_hat[100:250, 100:250] = True
    preds = [SimpleNamespace(detections=_FakeDet(np.array([14], dtype=np.int32), m_hat[None])) for _ in range(18)]
    images = torch.zeros((18, 420, 420, 3), dtype=torch.float32)
    out = run_rfdetr_accessory_masks(
        _FakePredictor(preds),
        images,
        always_ids={14},
        glove_enabled=False,
        batch_size=8,
        device=torch.device("cpu"),
        output_native_res=True,
    )
    assert out.shape == (18, 384, 384)
    assert out[0, 160, 160].item() == 1.0
    assert out[17, 160, 160].item() == 1.0


def test_rfdetr_cache_hit_and_param_invalidation(tmp_path, monkeypatch):
    import folder_paths
    import rfdetr_nodes

    vid = tmp_path / "clip.mp4"
    vid.write_bytes(b"video-bytes")
    monkeypatch.setattr(folder_paths, "get_user_directory", lambda: str(tmp_path / "cache"))

    m_hat = np.zeros((384, 384), dtype=bool)
    m_hat[100:200, 100:200] = True
    calls = {"load": 0}

    def _fake_load(model_name, batch_size, run_dtype, run_device=None):
        calls["load"] += 1
        preds = [SimpleNamespace(detections=_FakeDet(np.array([14], dtype=np.int32), m_hat[None])) for _ in range(3)]
        return _FakePredictor(preds)

    monkeypatch.setattr(rfdetr_nodes, "_load_rfdetr_predictor", _fake_load)
    img1 = torch.zeros((3, 420, 420, 3), dtype=torch.float32)
    out1 = RFDetrAccessoryFast.execute(
        image=img1,
        output_native_res=True,
        active_frames=2,
        disk_cache=True,
        source_video_path=str(vid),
    )[0]
    assert calls["load"] == 1
    assert out1.shape == (3, 384, 384)
    assert out1[0, 150, 150].item() == 1.0

    # Cache hit even when batch_size / output_native_res / keep_model_cached / input res change
    def _boom(*a, **kw):
        raise AssertionError("predictor loader must not be called on cache hit")

    monkeypatch.setattr(rfdetr_nodes, "_load_rfdetr_predictor", _boom)
    out1_hit = RFDetrAccessoryFast.execute(
        image=img1,
        batch_size=2,
        output_native_res=True,
        keep_model_cached=True,
        active_frames=2,
        disk_cache=True,
        source_video_path=str(vid),
    )[0]
    assert torch.equal(out1_hit, out1)

    img2 = torch.zeros((3, 512, 512, 3), dtype=torch.float32)
    out2 = RFDetrAccessoryFast.execute(
        image=img2,
        batch_size=2,
        output_native_res=False,
        keep_model_cached=True,
        active_frames=2,
        disk_cache=True,
        source_video_path=str(vid),
    )[0]
    assert out2.shape == (3, 512, 512)
    assert torch.equal(out2[2], out2[1])

    # Changing threshold (>= 0.15), protect_classes, or glove_min_consec_frames HITS cache (0 extra loads)
    res_t45 = RFDetrAccessoryFast.execute(
        image=img2,
        threshold=0.45,
        active_frames=2,
        disk_cache=True,
        source_video_path=str(vid),
    )
    assert res_t45.ui["minimax_cache"][0]["status"] == "hit"
    assert torch.equal(res_t45.args[0], out1)

    res_no_hat = RFDetrAccessoryFast.execute(
        image=img2,
        protect_classes=["glasses", "headband", "glove", "watch"],
        active_frames=2,
        disk_cache=True,
        source_video_path=str(vid),
    )
    assert res_no_hat.ui["minimax_cache"][0]["status"] == "hit"
    assert float(res_no_hat.args[0].sum()) == 0.0

    # Lowering threshold BELOW cached floor (0.10 < 0.15) triggers cache miss and re-caches at 0.10
    monkeypatch.setattr(rfdetr_nodes, "_load_rfdetr_predictor", _fake_load)
    res_low = RFDetrAccessoryFast.execute(
        image=img2,
        threshold=0.10,
        active_frames=2,
        disk_cache=True,
        source_video_path=str(vid),
    )
    assert res_low.ui["minimax_cache"][0]["status"] == "miss"
    assert calls["load"] == 2

    # Subsequent run at 0.12 hits the re-cached 0.10 floor
    monkeypatch.setattr(rfdetr_nodes, "_load_rfdetr_predictor", _boom)
    res_12 = RFDetrAccessoryFast.execute(
        image=img2,
        threshold=0.12,
        active_frames=2,
        disk_cache=True,
        source_video_path=str(vid),
    )
    assert res_12.ui["minimax_cache"][0]["status"] == "hit"


def test_rfdetr_loads_on_cpu_and_frees_memory_before_device_move(tmp_path, monkeypatch):
    import sys
    from types import ModuleType
    import comfy.model_management as mm
    import folder_paths
    import rfdetr_nodes

    ckpt_dir = tmp_path / "models" / "rfdetr"
    ckpt_dir.mkdir(parents=True)
    ckpt = ckpt_dir / "rfdetr_seg.pth"
    ckpt.write_bytes(b"ckpt")
    monkeypatch.setattr(folder_paths, "models_dir", str(tmp_path / "models"))
    rfdetr_nodes._PREDICTOR_CACHE = None

    events: list[tuple] = []

    class _FakeRFDETR:
        @classmethod
        def from_checkpoint(cls, path, **kwargs):
            events.append(("from_checkpoint", kwargs.get("device")))
            return cls()

        def inference(self, compile=False, batch_size=1, dtype=None):
            return _FakePredictor([SimpleNamespace(detections=_FakeDet(np.array([], dtype=np.int32), np.zeros((0, 16, 16), dtype=bool)))])

    fake_mod = ModuleType("rfdetr")
    fake_mod.RFDETR = _FakeRFDETR
    monkeypatch.setitem(sys.modules, "rfdetr", fake_mod)

    pred = rfdetr_nodes._load_rfdetr_predictor("rfdetr_seg.pth", batch_size=2, run_dtype=torch.float32)
    assert events == [("from_checkpoint", "cpu")]

    events.clear()
    monkeypatch.setattr(mm, "free_memory", lambda nbytes, dev: events.append(("free", dev)))
    monkeypatch.setattr(rfdetr_nodes, "_set_predictor_device", lambda p, d: events.append(("set_dev", d)))
    run_rfdetr_accessory_masks(
        pred,
        torch.zeros((1, 16, 16, 3)),
        always_ids={14},
        glove_enabled=False,
        device=torch.device("cpu"),
    )
    assert events[:2] == [("free", torch.device("cpu")), ("set_dev", torch.device("cpu"))]
    assert pred.batch_args == [8]


def test_rfdetr_passes_batch_and_cache_key_ignores_batch_size(tmp_path, monkeypatch):
    import sys
    from types import ModuleType
    import folder_paths
    import rfdetr_nodes

    ckpt_dir = tmp_path / "models" / "rfdetr"
    ckpt_dir.mkdir(parents=True)
    (ckpt_dir / "rfdetr_seg.pth").write_bytes(b"ckpt")
    monkeypatch.setattr(folder_paths, "models_dir", str(tmp_path / "models"))
    rfdetr_nodes._PREDICTOR_CACHE = None

    loads = {"n": 0}

    class _FakeRFDETR:
        @classmethod
        def from_checkpoint(cls, path, **kwargs):
            loads["n"] += 1
            return cls()

        def inference(self, compile=False, batch_size=1, dtype=None):
            return _FakePredictor([SimpleNamespace(detections=_FakeDet(np.array([], dtype=np.int32), np.zeros((0, 16, 16), dtype=bool)))])

    fake_mod = ModuleType("rfdetr")
    fake_mod.RFDETR = _FakeRFDETR
    monkeypatch.setitem(sys.modules, "rfdetr", fake_mod)

    p1 = rfdetr_nodes._load_rfdetr_predictor("rfdetr_seg.pth", batch_size=8, run_dtype=torch.float32, run_device="cpu")
    p2 = rfdetr_nodes._load_rfdetr_predictor("rfdetr_seg.pth", batch_size=16, run_dtype=torch.float32, run_device="cpu")
    assert p1 is p2
    assert loads["n"] == 1

    # Different run_device misses cache
    p3 = rfdetr_nodes._load_rfdetr_predictor("rfdetr_seg.pth", batch_size=16, run_dtype=torch.float32, run_device="cuda:0")
    assert p3 is not p1
    assert loads["n"] == 2

    # batch=bs passed through to predictor.predict
    preds = [SimpleNamespace(detections=_FakeDet(np.array([], dtype=np.int32), np.zeros((0, 16, 16), dtype=bool))) for _ in range(12)]
    spy = _FakePredictor(preds)
    run_rfdetr_accessory_masks(
        spy,
        torch.zeros((12, 16, 16, 3)),
        always_ids={14},
        glove_enabled=False,
        batch_size=12,
        device=torch.device("cpu"),
    )
    assert spy.batch_args == [12]


def test_rfdetr_inplace_export_and_fallback(tmp_path, monkeypatch):
    import sys
    from types import ModuleType
    import folder_paths
    import rfdetr_nodes

    ckpt_dir = tmp_path / "models" / "rfdetr"
    ckpt_dir.mkdir(parents=True)
    (ckpt_dir / "rfdetr_seg.pth").write_bytes(b"ckpt")
    monkeypatch.setattr(folder_paths, "models_dir", str(tmp_path / "models"))
    rfdetr_nodes._PREDICTOR_CACHE = None

    events: list[str] = []

    class _InnerModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1))

        def export(self):
            events.append("export")

        def eval(self):
            events.append("eval")
            return super().eval()

        def forward(self, x):
            return x

    class _InplaceRFDETR:
        means = [0.485, 0.456, 0.406]
        stds = [0.229, 0.224, 0.225]

        def __init__(self):
            self.model = SimpleNamespace(
                model=_InnerModule(),
                inference_model=None,
                resolution=432,
                device=torch.device("cpu"),
                postprocess=SimpleNamespace(num_select=10),
                args=SimpleNamespace(use_grouppose_keypoints=False),
            )

        @classmethod
        def from_checkpoint(cls, path, **kwargs):
            events.append("from_checkpoint")
            return cls()

        def inference(self, **kwargs):
            raise AssertionError("model.inference() (deepcopy) must not be called when export() exists")

    class _FakeRFDETRInference:
        def __init__(self, native):
            self._native_model = native

        @classmethod
        def _from_owned_model(cls, native):
            events.append("wrap_owned")
            return cls(native)

    fake_detr = ModuleType("rfdetr.detr")
    fake_detr.RFDETRInference = _FakeRFDETRInference
    fake_mod = ModuleType("rfdetr")
    fake_mod.RFDETR = _InplaceRFDETR
    monkeypatch.setitem(sys.modules, "rfdetr", fake_mod)
    monkeypatch.setitem(sys.modules, "rfdetr.detr", fake_detr)

    pred = rfdetr_nodes._load_rfdetr_predictor("rfdetr_seg.pth", run_dtype=torch.float16, run_device="cpu")
    assert events == ["from_checkpoint", "eval", "export", "wrap_owned"]
    assert isinstance(pred, _FakeRFDETRInference)
    native = pred._native_model
    assert native._is_optimized_for_inference is True
    assert native._optimized_inplace is True
    assert native._optimized_resolution == 432
    assert native._optimized_dtype == torch.float16
    assert native.model.inference_model is native.model.model
    assert next(native.model.inference_model.parameters()).dtype == torch.float16
    # Only the original checkpoint exists (no sidecar safetensors created)
    assert [p.name for p in ckpt_dir.iterdir()] == ["rfdetr_seg.pth"]


def test_rfdetr_direct_forward_dynamic_res_parity_and_fallback(tmp_path, monkeypatch):
    import rfdetr_nodes

    seen_shapes: list[tuple[int, ...]] = []
    seen_vals: list[tuple[float, float]] = []

    class _FakeInfModel(torch.nn.Module):
        def __init__(self, mode: str = "tuple"):
            super().__init__()
            self.mode = mode
            self.offset = 0
            self.p = torch.nn.Parameter(torch.zeros(1))

        def forward(self, x):
            seen_shapes.append(tuple(x.shape))
            seen_vals.append((float(x.min()), float(x.max())))
            b = x.shape[0]
            logits = torch.full((b, 4, 30), -10.0, dtype=x.dtype, device=x.device)
            masks = torch.full((b, 4, 8, 8), -5.0, dtype=x.dtype, device=x.device)
            # q0: hat (14) score sigmoid(2.0) ~= 0.88, top-left quadrant
            logits[:, 0, 14] = 2.0
            masks[:, 0, 0:4, 0:4] = 5.0
            # q1: glove (17) only on f0 (1-frame blip dropped) and f2..f4 (real run kept)
            for bi in range(b):
                fidx = self.offset + bi
                if fidx in (0, 2, 3, 4):
                    logits[bi, 1, 17] = 2.0
            self.offset += b
            masks[:, 1, 4:8, 4:8] = 5.0
            # q2: hat (14) right at threshold 0.5 -> logit 0.0 -> strict '>' drops it
            logits[:, 2, 14] = 0.0
            masks[:, 2, 0:4, 4:8] = 5.0
            # q3: low-score disabled/ignored class 24
            logits[:, 3, 24] = 5.0
            masks[:, 3, :, :] = 5.0
            if self.mode == "tuple":
                return (torch.zeros((b, 4, 4)), logits, masks)
            if self.mode == "dict":
                return {"pred_logits": logits, "pred_masks": masks}
            return (torch.zeros((b, 4, 4)), logits)  # unsupported 2-tuple -> fallback

    class _FakeDirectPredictor:
        means = [0.5, 0.5, 0.5]
        stds = [0.5, 0.5, 0.5]

        def __init__(self, mode: str = "tuple", res: int = 432, num_select: int = 3, keypoints: bool = False):
            self.model = SimpleNamespace(
                inference_model=_FakeInfModel(mode),
                resolution=res,
                device=torch.device("cpu"),
                postprocess=SimpleNamespace(num_select=num_select),
                args=SimpleNamespace(use_grouppose_keypoints=keypoints),
            )
            self._optimized_dtype = torch.float32
            self.predict_calls = 0

        def predict(self, frames, threshold=0.30, include_source_image=False, batch=None):
            self.predict_calls += 1
            m = np.zeros((16, 16), dtype=bool)
            m[0:2, 0:2] = True
            return [SimpleNamespace(detections=_FakeDet(np.array([14], dtype=np.int32), m[None])) for _ in frames]

    images = torch.full((6, 16, 16, 3), 0.75, dtype=torch.float32)  # normalized = (0.75 - 0.5) / 0.5 = 0.5
    for mode in ("tuple", "dict"):
        seen_shapes.clear()
        seen_vals.clear()
        p = _FakeDirectPredictor(mode=mode, res=432, num_select=3)
        out = run_rfdetr_accessory_masks(
            p,
            images,
            always_ids={14},
            glove_enabled=True,
            threshold=0.5,
            batch_size=3,
            glove_min_consec_frames=3,
            active_frames=5,
            device=torch.device("cpu"),
            output_native_res=False,
        )
        assert p.predict_calls == 0
        assert seen_shapes == [(3, 3, 432, 432), (2, 3, 432, 432)]
        assert abs(seen_vals[0][0] - 0.5) < 1e-5 and abs(seen_vals[0][1] - 0.5) < 1e-5
        assert out.shape == (6, 16, 16)
        assert out[0, 2, 2].item() == 1.0   # hat kept
        assert out[0, 2, 12].item() == 0.0  # score == threshold dropped (strict >)
        assert out[0, 12, 12].item() == 0.0 # 1-frame glove blip dropped
        for fi in (2, 3, 4, 5):
            assert out[fi, 12, 12].item() == 1.0  # 3-frame glove kept + f5 tail copied

    # Unsupported model output falls back cleanly to predictor.predict()
    p_bad = _FakeDirectPredictor(mode="bad2")
    out_fb = run_rfdetr_accessory_masks(
        p_bad, images[:2], always_ids={14}, glove_enabled=False, device=torch.device("cpu")
    )
    assert p_bad.predict_calls == 1
    assert out_fb[0, 1, 1].item() == 1.0

    # Keypoint model skips direct path immediately
    p_kp = _FakeDirectPredictor(mode="tuple", keypoints=True)
    out_kp = run_rfdetr_accessory_masks(
        p_kp, images[:2], always_ids={14}, glove_enabled=False, device=torch.device("cpu")
    )
    assert p_kp.predict_calls == 1
    assert out_kp[0, 1, 1].item() == 1.0

    # keep_model_cached=False evicts _PREDICTOR_CACHE
    monkeypatch.setattr(rfdetr_nodes, "_load_rfdetr_predictor", lambda *a, **kw: p_bad)
    rfdetr_nodes._PREDICTOR_CACHE = (("k", torch.float32, "cpu"), p_bad)
    RFDetrAccessoryFast.execute(image=images[:2], keep_model_cached=False, disk_cache=False)
    assert rfdetr_nodes._PREDICTOR_CACHE is None


def test_rfdetr_sparse_dets_cache_toggles_direct_and_fallback_and_corrupt(tmp_path, monkeypatch):
    import folder_paths
    import rfdetr_nodes

    monkeypatch.setattr(folder_paths, "get_user_directory", lambda: str(tmp_path / "cache"))
    vid_d = tmp_path / "direct.mp4"
    vid_d.write_bytes(b"rfdetr-direct")

    class _RichInfModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.offset = 0
            self.p = torch.nn.Parameter(torch.zeros(1))

        def forward(self, x):
            b = x.shape[0]
            logits = torch.full((b, 6, 46), -10.0, dtype=x.dtype, device=x.device)
            masks = torch.full((b, 6, 16, 16), -5.0, dtype=x.dtype, device=x.device)
            # q0: hat (14) score 0.80 -> logit(0.80)
            logits[:, 0, 14] = float(torch.logit(torch.tensor(0.80)))
            masks[:, 0, 0:4, 0:4] = 5.0
            # q1: shoe (23, OFF by default) score 0.40
            logits[:, 1, 23] = float(torch.logit(torch.tensor(0.40)))
            masks[:, 1, 0:4, 12:16] = 5.0
            # q2: glove (17) f0 blip + f2..f4 3-frame run, score 0.60
            for bi in range(b):
                if (self.offset + bi) in (0, 2, 3, 4):
                    logits[bi, 2, 17] = float(torch.logit(torch.tensor(0.60)))
            self.offset += b
            masks[:, 2, 8:12, 8:12] = 5.0
            # q3: hat (14) score 0.22 (between 0.15 floor and 0.30 default)
            logits[:, 3, 14] = float(torch.logit(torch.tensor(0.22)))
            masks[:, 3, 12:16, 0:4] = 5.0
            # q4: non-accessory class 1 (shirt, NOT in RFDETR_CLASS_IDS) score 0.99 -> must NOT be stored
            logits[:, 4, 1] = 5.0
            masks[:, 4, :, :] = 5.0
            # q5: hat (14) score 0.12 (below 0.15 floor)
            logits[:, 5, 14] = float(torch.logit(torch.tensor(0.12)))
            masks[:, 5, 4:8, 4:8] = 5.0
            return (torch.zeros((b, 6, 4)), logits, masks)

    def _make_direct():
        return SimpleNamespace(
            means=[0.5, 0.5, 0.5],
            stds=[0.5, 0.5, 0.5],
            _optimized_dtype=torch.float32,
            model=SimpleNamespace(
                inference_model=_RichInfModel(),
                resolution=32,
                device=torch.device("cpu"),
                postprocess=SimpleNamespace(num_select=10),
                args=SimpleNamespace(use_grouppose_keypoints=False),
            ),
        )

    calls = {"load": 0}
    monkeypatch.setattr(
        rfdetr_nodes,
        "_load_rfdetr_predictor",
        lambda *a, **kw: (calls.__setitem__("load", calls["load"] + 1) or _make_direct()),
    )
    images = torch.zeros((6, 16, 16, 3), dtype=torch.float32)

    # First run caches at floor 0.15
    miss = RFDetrAccessoryFast.execute(
        image=images, threshold=0.30, active_frames=5, disk_cache=True, source_video_path=str(vid_d)
    )
    assert calls["load"] == 1
    assert miss.ui["minimax_cache"][0]["status"] == "miss"

    # Toggle chips, threshold (0.30 -> 0.45 -> 0.20), glove_min_consec_frames (3 -> 1): 0 GPU calls + exact torch.equal
    monkeypatch.setattr(
        rfdetr_nodes, "_load_rfdetr_predictor", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("hit"))
    )
    configs = [
        dict(threshold=0.30, protect_classes=["glasses", "hat", "headband", "glove", "watch"], glove_min_consec_frames=3),
        dict(threshold=0.45, protect_classes=["glasses", "hat", "headband", "glove", "watch"], glove_min_consec_frames=3),
        dict(threshold=0.20, protect_classes=["hat", "shoe", "glove"], glove_min_consec_frames=1),
        dict(threshold=0.30, protect_classes=["shoe"], glove_min_consec_frames=3),
    ]
    for cfg in configs:
        hit = RFDetrAccessoryFast.execute(
            image=images, active_frames=5, disk_cache=True, source_video_path=str(vid_d), **cfg
        )
        assert hit.ui["minimax_cache"][0]["status"] == "hit"
        fresh = run_rfdetr_accessory_masks(
            _make_direct(),
            images,
            *rfdetr_nodes.resolve_rfdetr_selection(cfg["protect_classes"])[:1],
            glove_enabled=rfdetr_nodes.resolve_rfdetr_selection(cfg["protect_classes"])[1],
            threshold=cfg["threshold"],
            glove_min_consec_frames=cfg["glove_min_consec_frames"],
            active_frames=5,
            device=torch.device("cpu"),
            output_native_res=True,
        )
        assert torch.equal(hit.args[0], fresh)

    # Verify non-accessory class 1 was NOT stored in the serialized blob
    from _mask_cache import load_packed_masks
    pmk_files = list((tmp_path / "cache" / "minimax_mask_cache" / "RFDetrAccessoryFast").glob("*.pmk"))
    assert len(pmk_files) == 1
    got, meta = load_packed_masks(str(pmk_files[0]))
    assert meta["min_thresh"] == 0.15
    parsed = rfdetr_nodes.deserialize_rfdetr_detections(got["dets"], expected_hw=(16, 16), max_frames=5)
    assert parsed is not None
    assert all(cid in RFDETR_CLASS_IDS.values() for _, cid, _, _ in parsed[0])

    # Lowering threshold to 0.10 (< 0.15) misses and re-caches q5 (0.12)
    monkeypatch.setattr(
        rfdetr_nodes,
        "_load_rfdetr_predictor",
        lambda *a, **kw: (calls.__setitem__("load", calls["load"] + 1) or _make_direct()),
    )
    res_10 = RFDetrAccessoryFast.execute(
        image=images, threshold=0.10, active_frames=5, disk_cache=True, source_video_path=str(vid_d)
    )
    assert calls["load"] == 2
    assert res_10.ui["minimax_cache"][0]["status"] == "miss"
    assert res_10.args[0][0, 5, 5].item() == 1.0  # q5 (0.12) now visible

    # Fallback predictor.predict() path with confidence scores
    vid_fb = tmp_path / "fallback.mp4"
    vid_fb.write_bytes(b"rfdetr-fb")
    seen_thresh: list[float] = []

    class _ConfDet:
        def __init__(self, cids, confs, masks):
            self.class_id = np.array(cids, dtype=np.int32)
            self.confidence = np.array(confs, dtype=np.float32)
            self.mask = masks

        def __len__(self):
            return len(self.class_id)

    class _ConfPredictor:
        def predict(self, frames, threshold=0.30, include_source_image=False, batch=None):
            seen_thresh.append(threshold)
            m1 = np.zeros((16, 16), dtype=bool)
            m1[0:4, 0:4] = True
            m2 = np.zeros((16, 16), dtype=bool)
            m2[8:12, 8:12] = True
            return [SimpleNamespace(detections=_ConfDet([14, 23], [0.50, 0.25], np.stack([m1, m2]))) for _ in frames]

    monkeypatch.setattr(rfdetr_nodes, "_load_rfdetr_predictor", lambda *a, **kw: _ConfPredictor())
    fb_miss = RFDetrAccessoryFast.execute(
        image=images[:2], threshold=0.30, disk_cache=True, source_video_path=str(vid_fb)
    )
    assert seen_thresh == [0.15]  # widened floor for disk_cache=True
    assert fb_miss.args[0][0, 1, 1].item() == 1.0
    assert fb_miss.args[0][0, 10, 10].item() == 0.0

    # disk_cache=False keeps caller threshold (does NOT widen to 0.15)
    seen_thresh.clear()
    RFDetrAccessoryFast.execute(image=images[:2], threshold=0.30, disk_cache=False)
    assert seen_thresh == [0.30]

    # Toggle shoe ON at threshold=0.20 hits fallback cache
    monkeypatch.setattr(
        rfdetr_nodes, "_load_rfdetr_predictor", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("hit"))
    )
    fb_hit = RFDetrAccessoryFast.execute(
        image=images[:2], threshold=0.20, protect_classes=["shoe"], disk_cache=True, source_video_path=str(vid_fb)
    )
    assert fb_hit.ui["minimax_cache"][0]["status"] == "hit"
    assert fb_hit.args[0][0, 1, 1].item() == 0.0
    assert fb_hit.args[0][0, 10, 10].item() == 1.0

    # Corrupt detection blob returns None
    assert rfdetr_nodes.deserialize_rfdetr_detections(b"short") is None
    assert rfdetr_nodes.deserialize_rfdetr_detections(b"\x01\x00\x00\x00\x10\x00\x00\x00\x10\x00\x00\x00" + b"bad") is None
    assert rfdetr_nodes.deserialize_rfdetr_detections(got["dets"], expected_hw=(32, 32)) is None


def test_rfdetr_disk_streaming_miss_and_zero_decode_hit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import subprocess
    import _mask_cache
    import rfdetr_nodes
    from _ffmpeg import find_ffmpeg, make_probe_image

    monkeypatch.setattr(_mask_cache, "get_cache_root", lambda base_dir=None: str(tmp_path / "cache"))
    vp = tmp_path / "rf.mp4"
    subprocess.run(
        [find_ffmpeg(), "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=white:s=400x400:d=0.5:r=24", "-frames:v", "6", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(vp)],
        check=True,
    )

    class _Det:
        def __init__(self):
            self.class_id = np.array([14], dtype=np.int32)
            self.confidence = np.array([0.8], dtype=np.float32)
            m = np.zeros((384, 384), dtype=bool)
            m[10:40, 10:40] = True
            self.mask = m[None]
        def __len__(self):
            return 1

    class _Pred:
        def predict(self, frames, threshold=0.30, include_source_image=False, batch=None):
            assert frames[0].shape == (384, 384, 3)
            return [SimpleNamespace(detections=_Det()) for _ in frames]

    monkeypatch.setattr(rfdetr_nodes, "_load_rfdetr_predictor", lambda *a, **kw: _Pred())
    miss = RFDetrAccessoryFast.execute(
        image=make_probe_image(),
        protect_classes=["hat"],
        active_frames=4,
        target_frames=5,
        source_video_path=str(vp),
        target_fps=24.0,
        disk_cache=True,
    )
    assert miss.ui["minimax_cache"][0]["status"] == "miss"
    assert miss.args[0].shape == (5, 384, 384)
    assert miss.args[0][0, 20, 20].item() == 1.0

    monkeypatch.setattr(rfdetr_nodes, "_load_rfdetr_predictor", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("hit")))
    monkeypatch.setattr(rfdetr_nodes, "FfmpegFrameReader", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("no decode")))
    hit = RFDetrAccessoryFast.execute(
        image=None,
        protect_classes=["hat"],
        active_frames=4,
        target_frames=5,
        source_video_path=str(vp),
        target_fps=24.0,
        disk_cache=True,
    )
    assert hit.ui["minimax_cache"][0]["status"] == "hit"
    assert torch.equal(hit.args[0], miss.args[0])


def test_rfdetr_small_video_hits_cache_first_lookup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import subprocess
    import _mask_cache
    import rfdetr_nodes
    from _ffmpeg import find_ffmpeg, make_probe_image

    monkeypatch.setattr(_mask_cache, "get_cache_root", lambda base_dir=None: str(tmp_path / "cache"))
    vp = tmp_path / "small.mp4"
    subprocess.run(
        [find_ffmpeg(), "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=white:s=240x320:d=0.5:r=24", "-frames:v", "6", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(vp)],
        check=True,
    )

    class _Det:
        def __init__(self):
            self.class_id = np.array([14], dtype=np.int32)
            self.confidence = np.array([0.8], dtype=np.float32)
            m = np.zeros((320, 240), dtype=bool)
            m[10:40, 10:40] = True
            self.mask = m[None]
        def __len__(self):
            return 1

    class _Pred:
        def predict(self, frames, threshold=0.30, include_source_image=False, batch=None):
            return [SimpleNamespace(detections=_Det()) for _ in frames]

    monkeypatch.setattr(rfdetr_nodes, "_load_rfdetr_predictor", lambda *a, **kw: _Pred())
    miss = RFDetrAccessoryFast.execute(
        image=make_probe_image(),
        protect_classes=["hat"],
        active_frames=4,
        target_frames=5,
        output_native_res=True,
        source_video_path=str(vp),
        target_fps=24.0,
        disk_cache=True,
    )
    assert miss.ui["minimax_cache"][0]["status"] == "miss"
    assert miss.args[0].shape == (5, 320, 240)

    load_calls = []
    real_load = rfdetr_nodes.load_packed_masks
    def _spy_load(*a, **kw):
        load_calls.append(a[0])
        return real_load(*a, **kw)

    monkeypatch.setattr(rfdetr_nodes, "load_packed_masks", _spy_load)
    monkeypatch.setattr(rfdetr_nodes, "_load_rfdetr_predictor", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("hit")))
    hit = RFDetrAccessoryFast.execute(
        image=make_probe_image(),
        protect_classes=["hat"],
        active_frames=4,
        target_frames=5,
        output_native_res=True,
        source_video_path=str(vp),
        target_fps=24.0,
        disk_cache=True,
    )
    assert hit.ui["minimax_cache"][0]["status"] == "hit"
    assert len(load_calls) == 1, f"Expected single cache lookup, got {len(load_calls)}"
    assert torch.equal(hit.args[0], miss.args[0])


def test_rfdetr_fp16_vs_fp32_postprocess_parity_highres(monkeypatch):
    import pytest
    import rfdetr_nodes

    class _DtypeInfModel(torch.nn.Module):
        def __init__(self, out_dtype: torch.dtype):
            super().__init__()
            self.out_dtype = out_dtype
            self.p = torch.nn.Parameter(torch.zeros(1, dtype=out_dtype))

        def forward(self, x):
            assert x.dtype == self.out_dtype
            b = x.shape[0]
            logits = torch.full((b, 2, 30), -10.0, dtype=self.out_dtype, device=x.device)
            logits[:, 0, 14] = torch.tensor(0.5, dtype=self.out_dtype)
            # Smooth diagonal ramp across 108x108 mask head crossing 0.0
            yy = torch.linspace(-1.0, 1.0, 108, dtype=torch.float32, device=x.device)[:, None]
            xx = torch.linspace(-1.0, 1.0, 108, dtype=torch.float32, device=x.device)[None, :]
            ramp = (yy + xx).to(self.out_dtype)
            masks = torch.full((b, 2, 108, 108), -5.0, dtype=self.out_dtype, device=x.device)
            masks[:, 0] = ramp
            return (torch.zeros((b, 2, 4), dtype=self.out_dtype, device=x.device), logits, masks)

    def _make_pred(out_dtype: torch.dtype):
        return SimpleNamespace(
            means=[0.5, 0.5, 0.5],
            stds=[0.5, 0.5, 0.5],
            _optimized_dtype=out_dtype,
            model=SimpleNamespace(
                inference_model=_DtypeInfModel(out_dtype),
                resolution=32,
                device=torch.device("cpu"),
                postprocess=SimpleNamespace(num_select=2),
                args=SimpleNamespace(use_grouppose_keypoints=False),
            ),
        )

    for h, w in [(1664, 928), (1920, 1088), (1088, 1920)]:
        img = torch.zeros((1, h, w, 3), dtype=torch.float32)
        out_fp16 = run_rfdetr_accessory_masks(
            _make_pred(torch.float16),
            img,
            always_ids={14},
            glove_enabled=False,
            threshold=0.30,
            device=torch.device("cpu"),
            output_native_res=False,
        )
        out_fp32 = run_rfdetr_accessory_masks(
            _make_pred(torch.float32),
            img,
            always_ids={14},
            glove_enabled=False,
            threshold=0.30,
            device=torch.device("cpu"),
            output_native_res=False,
        )
        assert out_fp16.shape == (1, h, w)
        assert out_fp16.dtype == torch.float32
        assert torch.equal(out_fp16, out_fp32)

        # Also check collect_dets=True path parity on fp16 vs fp32
        out_det16, blob16 = run_rfdetr_accessory_masks(
            _make_pred(torch.float16),
            img,
            always_ids={14},
            glove_enabled=False,
            threshold=0.30,
            device=torch.device("cpu"),
            output_native_res=False,
            collect_dets=True,
            cache_floor=0.15,
        )
        assert torch.equal(out_det16, out_fp16)
        assert len(blob16) > 12

    # Fallback predictor.predict() path promotes PostProcess inputs to fp32 and restores forward
    seen_dtypes: list[tuple[torch.dtype, torch.dtype, torch.dtype]] = []

    class _FakePP(torch.nn.Module):
        def forward(self, outputs, target_sizes, score_threshold=None):
            seen_dtypes.append((outputs["pred_logits"].dtype, outputs["pred_boxes"].dtype, outputs["pred_masks"].dtype))
            return [
                {
                    "scores": outputs["pred_logits"][0, :, 14].sigmoid(),
                    "labels": torch.tensor([14], dtype=torch.int64),
                    "boxes": outputs["pred_boxes"][0],
                    "masks": (outputs["pred_masks"][0:1, 0:1] > 0.0),
                }
            ]

    pp = _FakePP()

    class _FallbackPredictor:
        def __init__(self, should_raise: bool = False):
            self.model = SimpleNamespace(postprocess=pp)
            self.should_raise = should_raise

        def predict(self, frames, threshold=0.30, include_source_image=False, batch=None):
            raw = {
                "pred_logits": torch.full((1, 1, 30), 2.0, dtype=torch.float16),
                "pred_boxes": torch.zeros((1, 1, 4), dtype=torch.float16),
                "pred_masks": torch.ones((1, 1, 16, 16), dtype=torch.float16),
            }
            res = self.model.postprocess(raw, torch.tensor([[16, 16]]))
            if self.should_raise:
                raise RuntimeError("boom")
            return [SimpleNamespace(detections=_FakeDet(np.array([14], dtype=np.int32), res[0]["masks"][0].numpy()))]

    fb = _FallbackPredictor()
    out_fb = run_rfdetr_accessory_masks(
        fb,
        torch.zeros((1, 16, 16, 3)),
        always_ids={14},
        glove_enabled=False,
        device=torch.device("cpu"),
    )
    assert seen_dtypes == [(torch.float32, torch.float32, torch.float32)]
    assert out_fb.shape == (1, 16, 16)
    assert "forward" not in pp.__dict__

    with pytest.raises(RuntimeError, match="boom"):
        run_rfdetr_accessory_masks(
            _FallbackPredictor(should_raise=True),
            torch.zeros((1, 16, 16, 3)),
            always_ids={14},
            glove_enabled=False,
            device=torch.device("cpu"),
        )
    assert "forward" not in pp.__dict__

    if torch.cuda.is_available():
        try:
            from rfdetr.models.postprocess import PostProcess
        except ImportError:
            PostProcess = None
        if PostProcess is not None:
            dev = torch.device("cuda")
            torch.manual_seed(0)
            real_pp = PostProcess(num_select=5)
            l32 = torch.randn((1, 5, 30), device=dev, dtype=torch.float32)
            b32 = torch.rand((1, 5, 4), device=dev, dtype=torch.float32)
            m32 = torch.randn((1, 5, 108, 108), device=dev, dtype=torch.float32)
            sizes = torch.tensor([[1664, 928]], device=dev)
            ref = real_pp({"pred_logits": l32, "pred_boxes": b32, "pred_masks": m32}, sizes)[0]
            wrapped_pred = SimpleNamespace(model=SimpleNamespace(postprocess=real_pp))
            with rfdetr_nodes._promote_postprocess_fp32(wrapped_pred):
                got = real_pp({"pred_logits": l32.half(), "pred_boxes": b32.half(), "pred_masks": m32.half()}, sizes)[0]
                # Promoted fp32 matches fp32 PostProcess on identical fp16-quantized inputs
                ref_q = real_pp(
                    {"pred_logits": l32.half().float(), "pred_boxes": b32.half().float(), "pred_masks": m32.half().float()},
                    sizes,
                )[0]
                assert torch.equal(got["masks"], ref_q["masks"])
                assert torch.equal(got["scores"], ref_q["scores"])
                assert torch.equal(got["boxes"], ref_q["boxes"])
            assert ref["masks"].shape == (5, 1, 1664, 928)
            assert "forward" not in real_pp.__dict__


def test_rfdetr_boundary_1frame_empty_allwhite_odd_dims(tmp_path, monkeypatch):
    import folder_paths
    import rfdetr_nodes

    monkeypatch.setattr(folder_paths, "get_user_directory", lambda: str(tmp_path / "cache"))

    class _OddInfModel(torch.nn.Module):
        def __init__(self, fill_logit: float, mask_val: float):
            super().__init__()
            self.fill_logit = fill_logit
            self.mask_val = mask_val
            self.p = torch.nn.Parameter(torch.zeros(1))

        def forward(self, x):
            b = x.shape[0]
            logits = torch.full((b, 2, 30), -10.0, dtype=torch.float32)
            logits[:, 0, 14] = self.fill_logit  # hat
            logits[:, 1, 17] = self.fill_logit  # glove
            masks = torch.full((b, 2, 16, 16), self.mask_val, dtype=torch.float32)
            return (torch.zeros((b, 2, 4)), logits, masks)

    def _pred(fill_logit: float, mask_val: float):
        return SimpleNamespace(
            means=[0.5, 0.5, 0.5],
            stds=[0.5, 0.5, 0.5],
            _optimized_dtype=torch.float32,
            model=SimpleNamespace(
                inference_model=_OddInfModel(fill_logit, mask_val),
                resolution=32,
                device=torch.device("cpu"),
                postprocess=SimpleNamespace(num_select=2),
                args=SimpleNamespace(use_grouppose_keypoints=False),
            ),
        )

    # 1-frame + odd dimensions (129x95 -> 12255 bits, non-byte-aligned) + all-white mask
    img_odd = torch.zeros((1, 129, 95, 3), dtype=torch.float32)
    vid_white = tmp_path / "odd_white.mp4"
    vid_white.write_bytes(b"odd-white")
    monkeypatch.setattr(rfdetr_nodes, "_load_rfdetr_predictor", lambda *a, **kw: _pred(5.0, 5.0))
    res_w = RFDetrAccessoryFast.execute(
        image=img_odd,
        protect_classes=["hat", "glove"],
        glove_min_consec_frames=3,
        output_native_res=False,
        disk_cache=True,
        source_video_path=str(vid_white),
    )
    assert res_w.args[0].shape == (1, 129, 95)
    assert torch.equal(res_w.args[0], torch.ones((1, 129, 95), dtype=torch.float32))

    # Cache hit on 1-frame odd-dim all-white
    monkeypatch.setattr(rfdetr_nodes, "_load_rfdetr_predictor", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("hit")))
    res_w_hit = RFDetrAccessoryFast.execute(
        image=img_odd,
        protect_classes=["hat", "glove"],
        glove_min_consec_frames=3,
        output_native_res=False,
        disk_cache=True,
        source_video_path=str(vid_white),
    )
    assert res_w_hit.ui["minimax_cache"][0]["status"] == "hit"
    assert torch.equal(res_w_hit.args[0], res_w.args[0])

    # 1-frame glove only with min_consec=3 drops, min_consec=1 keeps
    res_g3 = RFDetrAccessoryFast.execute(
        image=img_odd,
        protect_classes=["glove"],
        glove_min_consec_frames=3,
        output_native_res=False,
        disk_cache=True,
        source_video_path=str(vid_white),
    )
    assert float(res_g3.args[0].sum()) == 0.0
    res_g1 = RFDetrAccessoryFast.execute(
        image=img_odd,
        protect_classes=["glove"],
        glove_min_consec_frames=1,
        output_native_res=False,
        disk_cache=True,
        source_video_path=str(vid_white),
    )
    assert torch.equal(res_g1.args[0], torch.ones((1, 129, 95), dtype=torch.float32))

    # Empty mask (0 detections) roundtrip through cache miss + hit on odd dims
    vid_empty = tmp_path / "odd_empty.mp4"
    vid_empty.write_bytes(b"odd-empty")
    monkeypatch.setattr(rfdetr_nodes, "_load_rfdetr_predictor", lambda *a, **kw: _pred(-10.0, -5.0))
    res_e = RFDetrAccessoryFast.execute(
        image=img_odd,
        output_native_res=False,
        disk_cache=True,
        source_video_path=str(vid_empty),
    )
    assert res_e.args[0].shape == (1, 129, 95)
    assert float(res_e.args[0].sum()) == 0.0
    monkeypatch.setattr(rfdetr_nodes, "_load_rfdetr_predictor", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("hit")))
    res_e_hit = RFDetrAccessoryFast.execute(
        image=img_odd,
        output_native_res=False,
        disk_cache=True,
        source_video_path=str(vid_empty),
    )
    assert res_e_hit.ui["minimax_cache"][0]["status"] == "hit"
    assert float(res_e_hit.args[0].sum()) == 0.0


def test_rfdetr_skip_first_frames_past_end_and_corrupt_pmk_recovery(tmp_path, monkeypatch):
    import struct
    import subprocess
    import pytest
    import _mask_cache
    import rfdetr_nodes
    from _ffmpeg import find_ffmpeg, make_probe_image

    monkeypatch.setattr(_mask_cache, "get_cache_root", lambda base_dir=None: str(tmp_path / "cache"))
    vp = tmp_path / "clip6.mp4"
    subprocess.run(
        [find_ffmpeg(), "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=white:s=64x64:d=0.25:r=24", "-frames:v", "6", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(vp)],
        check=True,
    )

    class _Det:
        def __init__(self):
            self.class_id = np.array([14], dtype=np.int32)
            self.confidence = np.array([0.8], dtype=np.float32)
            m = np.zeros((64, 64), dtype=bool)
            m[4:12, 4:12] = True
            self.mask = m[None]

        def __len__(self):
            return 1

    class _Pred:
        def predict(self, frames, threshold=0.30, include_source_image=False, batch=None):
            return [SimpleNamespace(detections=_Det()) for _ in frames]

    # skip_first_frames >= total_frames raises ValueError cleanly
    monkeypatch.setattr(rfdetr_nodes, "_load_rfdetr_predictor", lambda *a, **kw: _Pred())
    with pytest.raises(ValueError, match="No video frames remaining"):
        RFDetrAccessoryFast.execute(
            image=make_probe_image(),
            source_video_path=str(vp),
            target_fps=24.0,
            skip_first_frames=6,
            disk_cache=False,
        )

    # Direct fallback path preserves exact skip_first_frames + start offset in FfmpegFrameReader
    seen_reader_kwargs: list[dict] = []
    real_reader = rfdetr_nodes.FfmpegFrameReader

    def _spy_reader(*args, **kwargs):
        seen_reader_kwargs.append(dict(kwargs))
        return real_reader(*args, **kwargs)

    class _UnsupportedInf(torch.nn.Module):
        def forward(self, x):
            return ("unsupported",)

    class _FallbackDirect:
        means = [0.5, 0.5, 0.5]
        stds = [0.5, 0.5, 0.5]
        _optimized_dtype = torch.float32

        def __init__(self):
            self.model = SimpleNamespace(
                inference_model=_UnsupportedInf(),
                resolution=32,
                device=torch.device("cpu"),
                postprocess=SimpleNamespace(num_select=2),
                args=SimpleNamespace(use_grouppose_keypoints=False),
            )

        def predict(self, frames, threshold=0.30, include_source_image=False, batch=None):
            return [SimpleNamespace(detections=_Det()) for _ in frames]

    monkeypatch.setattr(rfdetr_nodes, "FfmpegFrameReader", _spy_reader)
    out_fb = run_rfdetr_accessory_masks(
        _FallbackDirect(),
        make_probe_image(),
        always_ids={14},
        glove_enabled=False,
        active_frames=2,
        target_frames=5,
        source_video_path=str(vp),
        target_fps=24.0,
        skip_first_frames=3,
        device=torch.device("cpu"),
    )
    assert out_fb.shape == (5, 64, 64)
    assert [kw["skip_first_frames"] for kw in seen_reader_kwargs] == [3, 3]
    monkeypatch.setattr(rfdetr_nodes, "FfmpegFrameReader", real_reader)

    # Corrupt .pmk recovery: bad magic, truncated header, zlib corruption, and corrupt dets blob
    monkeypatch.setattr(rfdetr_nodes, "_load_rfdetr_predictor", lambda *a, **kw: _Pred())
    first = RFDetrAccessoryFast.execute(
        image=make_probe_image(),
        protect_classes=["hat"],
        active_frames=2,
        target_frames=5,
        source_video_path=str(vp),
        target_fps=24.0,
        disk_cache=True,
    )
    assert first.ui["minimax_cache"][0]["status"] == "miss"
    pmk_files = list((tmp_path / "cache" / "RFDetrAccessoryFast").glob("*.pmk"))
    assert len(pmk_files) == 1
    pmk_path = pmk_files[0]

    for corrupt_bytes in (
        b"BAD!1234",
        b"PMK1\x10\x00\x00\x00{trunc",
        b"PMK1" + struct.pack("<I", 4) + b"bad!",
    ):
        pmk_path.write_bytes(corrupt_bytes)
        rec = RFDetrAccessoryFast.execute(
            image=make_probe_image(),
            protect_classes=["hat"],
            active_frames=2,
            target_frames=5,
            source_video_path=str(vp),
            target_fps=24.0,
            disk_cache=True,
        )
        assert rec.ui["minimax_cache"][0]["status"] == "miss"
        assert torch.equal(rec.args[0], first.args[0])

    # Valid PMK1 wrapping a corrupt rfdetr_dets_v1 payload also recovers cleanly
    _mask_cache.save_packed_masks(
        str(pmk_path),
        {"dets": b"corrupt-dets-blob"},
        meta={"saved_n": 2, "min_thresh": 0.15, "h": 64, "w": 64},
    )
    rec2 = RFDetrAccessoryFast.execute(
        image=make_probe_image(),
        protect_classes=["hat"],
        active_frames=2,
        target_frames=5,
        source_video_path=str(vp),
        target_fps=24.0,
        disk_cache=True,
    )
    assert rec2.ui["minimax_cache"][0]["status"] == "miss"
    assert torch.equal(rec2.args[0], first.args[0])

    # Repaired cache now hits cleanly
    monkeypatch.setattr(rfdetr_nodes, "_load_rfdetr_predictor", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("hit")))
    hit_after = RFDetrAccessoryFast.execute(
        image=make_probe_image(),
        protect_classes=["hat"],
        active_frames=2,
        target_frames=5,
        source_video_path=str(vp),
        target_fps=24.0,
        disk_cache=True,
    )
    assert hit_after.ui["minimax_cache"][0]["status"] == "hit"
    assert torch.equal(hit_after.args[0], first.args[0])


def test_rfdetr_promote_postprocess_fp32_disables_active_autocast():
    import rfdetr_nodes

    seen: dict[str, object] = {}

    class _FakePP:
        def forward(self, outputs, target_sizes):
            seen["logits_dtype"] = outputs["pred_logits"].dtype
            seen["autocast_cpu"] = torch.is_autocast_enabled("cpu")
            # Inside disabled autocast, linear/matmul on fp32 stays fp32
            y = outputs["pred_logits"] @ outputs["pred_logits"].T
            seen["matmul_dtype"] = y.dtype
            return y

    pred = SimpleNamespace(model=SimpleNamespace(postprocess=_FakePP()))
    out_bf16 = {"pred_logits": torch.ones((2, 2), dtype=torch.bfloat16)}
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        assert torch.is_autocast_enabled("cpu")
        with rfdetr_nodes._promote_postprocess_fp32(pred):
            res = pred.model.postprocess.forward(out_bf16, torch.tensor([[64, 64]]))

    assert seen["logits_dtype"] == torch.float32
    assert seen["autocast_cpu"] is False
    assert seen["matmul_dtype"] == torch.float32
    assert res.dtype == torch.float32
