"""Unit tests for foreground_gate_nodes.py (ForegroundGateFast disk cache)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch

import folder_paths
from comfy.ldm.sam3.tracker import pack_masks
import foreground_gate_nodes
from foreground_gate_nodes import ForegroundGateFast


def _make_fake_sam3(called: dict[str, int]):
    class _FakeDiffusion:
        def forward_video(self, images, initial_masks, **kwargs):
            called["sam3"] += 1
            n = int(images.shape[0])
            raw = torch.zeros((n, 1, 16, 16), dtype=torch.float32)
            raw[:, 0, 4:12, 4:12] = 1.0
            return {"packed_masks": pack_masks(raw)}

    class _FakeInner:
        diffusion_model = _FakeDiffusion()
        model_config = SimpleNamespace()

        def get_dtype(self):
            return torch.float32

    return SimpleNamespace(model=_FakeInner(), cached_patcher_init=(None, ("sam3.1_multiplex_fp16.safetensors",)))


def test_fg_gate_cache_hit_skips_decode_yolo_sam3_and_reapplies_feather(tmp_path, monkeypatch):
    vid = tmp_path / "clip.mp4"
    vid.write_bytes(b"video-bytes")
    monkeypatch.setattr(folder_paths, "get_user_directory", lambda: str(tmp_path / "cache"))

    called = {"decode": 0, "yolo": 0, "sam3": 0}
    model = _make_fake_sam3(called)

    def _fake_decode(path, target_fps=0.0, skip_first_frames=0, frame_load_cap=0):
        called["decode"] += 1
        return np.zeros((4, 24, 32, 3), dtype=np.uint8)

    def _fake_yolo_masks(ym, frame, imgsz=640, conf=0.25, target_mode="center_largest"):
        m = np.zeros((1, frame.shape[0], frame.shape[1]), dtype=bool)
        m[0, 6:18, 8:24] = True
        return m

    monkeypatch.setattr(foreground_gate_nodes, "_load_video_u8", _fake_decode)
    monkeypatch.setattr(foreground_gate_nodes, "_load_yolo", lambda path, use_cache: called.__setitem__("yolo", called["yolo"] + 1) or object())
    monkeypatch.setattr(foreground_gate_nodes, "_yolo_person_masks", _fake_yolo_masks)
    monkeypatch.setattr(foreground_gate_nodes, "probe_video", lambda path: {"width": 32, "height": 24})

    out1 = ForegroundGateFast.execute(
        model=model,
        source_video_path=str(vid),
        backward_fix_frames=0,
        feather_px=0,
        disk_cache=True,
    )[0]
    assert called == {"decode": 1, "yolo": 1, "sam3": 1}
    assert out1.shape == (4, 24, 32)
    assert float(out1[0, 12, 16]) == 1.0
    assert float(out1[0, 0, 0]) == 0.0

    # Cache hit skips decode, YOLO, and SAM 3.1, and re-applies feather_px
    def _boom(*a, **kw):
        raise AssertionError("must not run on cache hit")

    monkeypatch.setattr(foreground_gate_nodes, "_load_video_u8", _boom)
    monkeypatch.setattr(foreground_gate_nodes, "_load_yolo", _boom)
    monkeypatch.setattr(model.model.diffusion_model, "forward_video", _boom)
    out2 = ForegroundGateFast.execute(
        model=model,
        source_video_path=str(vid),
        backward_fix_frames=0,
        feather_px=2,
        keep_model_cached=True,
        disk_cache=True,
    )[0]
    assert out2.shape == (4, 24, 32)
    assert not torch.equal(out1, out2)  # feather blur applied on hit
    assert 0.0 < float(out2[0].mean()) < 1.0


def test_fg_gate_cache_empty_f0_and_stride(tmp_path, monkeypatch):
    vid = tmp_path / "clip2.mp4"
    vid.write_bytes(b"video-bytes-2")
    monkeypatch.setattr(folder_paths, "get_user_directory", lambda: str(tmp_path / "cache"))

    called = {"yolo": 0, "sam3": 0}
    model = _make_fake_sam3(called)
    monkeypatch.setattr(foreground_gate_nodes, "_load_video_u8", lambda *a, **kw: np.zeros((4, 24, 32, 3), dtype=np.uint8))
    monkeypatch.setattr(foreground_gate_nodes, "_load_yolo", lambda path, use_cache: called.__setitem__("yolo", called["yolo"] + 1) or object())
    monkeypatch.setattr(
        foreground_gate_nodes,
        "_yolo_person_masks",
        lambda ym, frame, imgsz=640, conf=0.25, target_mode="center_largest": np.zeros((0, frame.shape[0], frame.shape[1]), dtype=bool),
    )
    monkeypatch.setattr(foreground_gate_nodes, "probe_video", lambda path: {"width": 32, "height": 24})

    out1 = ForegroundGateFast.execute(model=model, source_video_path=str(vid), frame_stride=1, disk_cache=True)[0]
    assert called == {"yolo": 1, "sam3": 0}
    assert out1.shape == (4, 24, 32)
    assert float(out1.sum()) == 0.0

    # Cache hit on empty f0 skips YOLO
    monkeypatch.setattr(foreground_gate_nodes, "_load_yolo", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("hit")))
    out2 = ForegroundGateFast.execute(model=model, source_video_path=str(vid), frame_stride=1, disk_cache=True)[0]
    assert out2.shape == (4, 24, 32)
    assert float(out2.sum()) == 0.0

    # Changing frame_stride invalidates cache
    monkeypatch.setattr(foreground_gate_nodes, "_load_yolo", lambda path, use_cache: called.__setitem__("yolo", called["yolo"] + 1) or object())
    ForegroundGateFast.execute(model=model, source_video_path=str(vid), frame_stride=2, disk_cache=True)
    assert called["yolo"] == 2


def test_fg_gate_cache_with_image_tensor_input(tmp_path, monkeypatch):
    monkeypatch.setattr(folder_paths, "get_user_directory", lambda: str(tmp_path / "cache"))
    called = {"yolo": 0, "sam3": 0}
    model = _make_fake_sam3(called)

    def _fake_yolo_masks(ym, frame, imgsz=640, conf=0.25, target_mode="center_largest"):
        m = np.zeros((1, frame.shape[0], frame.shape[1]), dtype=bool)
        m[0, 4:20, 6:26] = True
        return m

    monkeypatch.setattr(foreground_gate_nodes, "_load_yolo", lambda path, use_cache: called.__setitem__("yolo", called["yolo"] + 1) or object())
    monkeypatch.setattr(foreground_gate_nodes, "_yolo_person_masks", _fake_yolo_masks)

    img1 = torch.zeros((4, 24, 32, 3), dtype=torch.float32)
    out1 = ForegroundGateFast.execute(
        model=model,
        image=img1,
        backward_fix_frames=0,
        feather_px=0,
        disk_cache=True,
    )[0]
    assert called == {"yolo": 1, "sam3": 1}
    assert out1.shape == (4, 24, 32)

    # Same image= tensor -> cache hit (exact match at feather_px=0, skips YOLO + SAM 3.1)
    def _boom(*a, **kw):
        raise AssertionError("must not run on cache hit")

    monkeypatch.setattr(foreground_gate_nodes, "_load_yolo", _boom)
    monkeypatch.setattr(model.model.diffusion_model, "forward_video", _boom)
    out1_hit = ForegroundGateFast.execute(
        model=model,
        image=img1,
        backward_fix_frames=0,
        feather_px=0,
        disk_cache=True,
    )[0]
    assert torch.equal(out1_hit, out1)

    # Different resolution image= tensor -> cache miss
    model2 = _make_fake_sam3(called)
    monkeypatch.setattr(foreground_gate_nodes, "_load_yolo", lambda path, use_cache: called.__setitem__("yolo", called["yolo"] + 1) or object())
    img2 = torch.zeros((4, 32, 48, 3), dtype=torch.float32)
    out2 = ForegroundGateFast.execute(
        model=model2,
        image=img2,
        backward_fix_frames=0,
        feather_px=0,
        disk_cache=True,
    )[0]
    assert called == {"yolo": 2, "sam3": 2}
    assert out2.shape == (4, 32, 48)


def test_fg_gate_caps_4k_and_1080p_source_decode_at_1008(tmp_path, monkeypatch):
    assert foreground_gate_nodes._capped_dims(2160, 3840) == (568, 1008)
    assert foreground_gate_nodes._capped_dims(1080, 1920) == (568, 1008)
    assert foreground_gate_nodes._capped_dims(1920, 1080) == (1008, 568)
    assert foreground_gate_nodes._capped_dims(640, 480) == (640, 480)

    vid = tmp_path / "clip4k.mp4"
    vid.write_bytes(b"4k-bytes")
    monkeypatch.setattr(folder_paths, "get_user_directory", lambda: str(tmp_path / "cache"))
    monkeypatch.setattr(foreground_gate_nodes, "probe_video", lambda path: {"width": 2160, "height": 3840})
    seen_dims: list[tuple[int, int]] = []

    def _fake_decode(path, target_fps=0.0, skip_first_frames=0, frame_load_cap=0, max_dim=1008):
        w, h = foreground_gate_nodes._capped_dims(2160, 3840, max_dim=max_dim)
        seen_dims.append((h, w))
        return np.zeros((3, h, w, 3), dtype=np.uint8)

    called = {"yolo": 0, "sam3": 0}
    model = _make_fake_sam3(called)
    monkeypatch.setattr(foreground_gate_nodes, "_load_video_u8", _fake_decode)
    monkeypatch.setattr(foreground_gate_nodes, "_load_yolo", lambda path, use_cache: called.__setitem__("yolo", called["yolo"] + 1) or object())
    monkeypatch.setattr(
        foreground_gate_nodes,
        "_yolo_person_masks",
        lambda ym, frame, imgsz=640, conf=0.25, target_mode="center_largest": np.ones((1, frame.shape[0], frame.shape[1]), dtype=bool),
    )

    out1 = ForegroundGateFast.execute(model=model, source_video_path=str(vid), backward_fix_frames=0, disk_cache=True)[0]
    assert seen_dims == [(1008, 568)]
    assert out1.shape == (3, 1008, 568)

    # Cache hit also returns capped (1008, 568), not raw 4K
    monkeypatch.setattr(foreground_gate_nodes, "_load_video_u8", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("hit")))
    monkeypatch.setattr(foreground_gate_nodes, "_load_yolo", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("hit")))
    monkeypatch.setattr(model.model.diffusion_model, "forward_video", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("hit")))
    out2 = ForegroundGateFast.execute(model=model, source_video_path=str(vid), backward_fix_frames=0, disk_cache=True)[0]
    assert out2.shape == (3, 1008, 568)
    assert torch.equal(out1, out2)


def test_fg_gate_v3_visibility_and_tooltips():
    schema = ForegroundGateFast.define_schema()
    inputs = {i.id: i for i in schema.inputs}

    visible = {"model", "image", "source_video_path", "yolo_conf", "target_mode"}
    assert {k for k, v in inputs.items() if not getattr(v, "advanced", False)} == visible
    assert all(getattr(inputs[k], "advanced", False) is True for k in inputs if k not in visible)
    assert inputs["skip_fill_holes"].default is True
    assert inputs["disk_cache"].default is True
    assert inputs["reseed_on_empty"].default is True
    assert inputs["reseed_on_shot_cut"].default is False


def test_fg_gate_empty_backward_seed_preserves_forward_masks(monkeypatch):
    calls: list[str] = []

    class _FakeDiffusion:
        def forward_video(self, images, initial_masks, **kwargs):
            n = int(images.shape[0])
            if not calls:
                calls.append("fwd")
                raw = torch.zeros((n, 1, 16, 16), dtype=torch.float32)
                raw[0, 0, 4:12, 4:12] = 1.0  # valid f0
                raw[n - 1] = 0.0  # empty/occluded seed frame
                return {"packed_masks": pack_masks(raw)}
            calls.append("rev")
            raise AssertionError("backward tracker must not run when seed_bin is all zeros")

    model = SimpleNamespace(
        model=SimpleNamespace(diffusion_model=_FakeDiffusion(), model_config=SimpleNamespace(), get_dtype=lambda: torch.float32),
        cached_patcher_init=(None, ("sam3.1.safetensors",)),
    )
    monkeypatch.setattr(foreground_gate_nodes, "_load_yolo", lambda path, use_cache: object())
    monkeypatch.setattr(
        foreground_gate_nodes,
        "_yolo_person_masks",
        lambda ym, frame, imgsz=640, conf=0.25, target_mode="center_largest": np.ones((1, frame.shape[0], frame.shape[1]), dtype=bool),
    )

    img = torch.zeros((4, 16, 16, 3), dtype=torch.float32)
    out = ForegroundGateFast.execute(
        model=model,
        image=img,
        backward_fix_frames=4,
        feather_px=0,
        disk_cache=False,
    )[0]
    assert calls == ["fwd"]
    assert float(out[0, 8, 8]) == 1.0
    assert float(out[3].sum()) == 0.0


def test_fg_gate_empty_backward_result_does_not_wipe_forward_masks(monkeypatch):
    calls: list[str] = []

    class _FakeDiffusion:
        def forward_video(self, images, initial_masks, **kwargs):
            n = int(images.shape[0])
            if not calls:
                calls.append("fwd")
                raw = torch.zeros((n, 1, 16, 16), dtype=torch.float32)
                raw[0, 0, 4:12, 4:12] = 1.0
                raw[n - 1, 0, 4:12, 4:12] = 1.0
                return {"packed_masks": pack_masks(raw)}
            calls.append("rev")
            return {"packed_masks": pack_masks(torch.zeros((n, 1, 16, 16), dtype=torch.float32))}

    model = SimpleNamespace(
        model=SimpleNamespace(diffusion_model=_FakeDiffusion(), model_config=SimpleNamespace(), get_dtype=lambda: torch.float32),
        cached_patcher_init=(None, ("sam3.1.safetensors",)),
    )
    monkeypatch.setattr(foreground_gate_nodes, "_load_yolo", lambda path, use_cache: object())
    monkeypatch.setattr(
        foreground_gate_nodes,
        "_yolo_person_masks",
        lambda ym, frame, imgsz=640, conf=0.25, target_mode="center_largest": np.ones((1, frame.shape[0], frame.shape[1]), dtype=bool),
    )

    img = torch.zeros((4, 16, 16, 3), dtype=torch.float32)
    out = ForegroundGateFast.execute(
        model=model,
        image=img,
        backward_fix_frames=4,
        feather_px=0,
        disk_cache=False,
    )[0]
    assert calls == ["fwd", "rev"]
    assert float(out[0, 8, 8]) == 1.0


def test_uint8_chw_view_checks_interrupted(monkeypatch):
    class _FakeInterrupt(BaseException):
        pass

    monkeypatch.setattr(foreground_gate_nodes, "check_interrupted", lambda: (_ for _ in ()).throw(_FakeInterrupt()))
    view = foreground_gate_nodes._Uint8CHWView(np.zeros((3, 8, 8, 3), dtype=np.uint8))
    try:
        _ = view[0]
    except _FakeInterrupt:
        return
    raise AssertionError("expected interrupt to propagate")


def test_yolo_f0_frees_memory_and_passes_device(monkeypatch):
    import comfy.model_management as mm

    events: list[tuple] = []
    target_dev = torch.device("cpu")
    monkeypatch.setattr(mm, "get_torch_device", lambda: target_dev)
    monkeypatch.setattr(mm, "free_memory", lambda nbytes, dev: events.append(("free", nbytes, dev)))

    class _FakeYolo:
        def predict(self, img, **kwargs):
            events.append(("predict", kwargs.get("device")))
            return [SimpleNamespace(boxes=None, masks=None)]

    mask = foreground_gate_nodes._yolo_f0_person_mask(_FakeYolo(), np.zeros((16, 16, 3), dtype=np.uint8))
    assert mask.shape == (16, 16)
    assert events[0][0] == "free" and events[0][1] > 0 and events[0][2] == target_dev
    assert events[1] == ("predict", str(target_dev))


def test_fg_gate_patches_uuid_cross_restart_and_invalidation(tmp_path, monkeypatch):
    vid = tmp_path / "clip_patch.mp4"
    vid.write_bytes(b"video-bytes-patch")
    monkeypatch.setattr(folder_paths, "get_user_directory", lambda: str(tmp_path / "cache"))

    called = {"yolo": 0, "sam3": 0}
    model = _make_fake_sam3(called)
    model.patches = {}
    model.object_patches = {}
    model.patches_uuid = "uuid-proc-1"

    monkeypatch.setattr(foreground_gate_nodes, "_load_video_u8", lambda *a, **kw: np.zeros((3, 16, 16, 3), dtype=np.uint8))
    monkeypatch.setattr(foreground_gate_nodes, "_load_yolo", lambda path, use_cache: called.__setitem__("yolo", called["yolo"] + 1) or object())
    monkeypatch.setattr(
        foreground_gate_nodes,
        "_yolo_person_masks",
        lambda ym, frame, imgsz=640, conf=0.25, target_mode="center_largest": np.ones((1, frame.shape[0], frame.shape[1]), dtype=bool),
    )
    monkeypatch.setattr(foreground_gate_nodes, "probe_video", lambda path: {"width": 16, "height": 16})

    ForegroundGateFast.execute(model=model, source_video_path=str(vid), backward_fix_frames=0, disk_cache=True)
    assert called == {"yolo": 1, "sam3": 1}

    # Simulated ComfyUI restart: fresh random patches_uuid with 0 patches MUST hit disk cache
    model.patches_uuid = "uuid-proc-2"
    ForegroundGateFast.execute(model=model, source_video_path=str(vid), backward_fix_frames=0, disk_cache=True)
    assert called == {"yolo": 1, "sam3": 1}

    # Changing any inference setting (e.g. yolo_conf) MUST miss cache 1-for-1
    ForegroundGateFast.execute(model=model, source_video_path=str(vid), yolo_conf=0.30, backward_fix_frames=0, disk_cache=True)
    assert called == {"yolo": 2, "sam3": 2}

    # Attaching actual patches MUST invalidate cache, and changing patches_uuid while patched MUST miss
    model.patches = {"weight.a": [(1.0, "lora")]}
    model.patches_uuid = "uuid-patched-a"
    ForegroundGateFast.execute(model=model, source_video_path=str(vid), backward_fix_frames=0, disk_cache=True)
    assert called == {"yolo": 3, "sam3": 3}

    model.patches_uuid = "uuid-patched-b"
    ForegroundGateFast.execute(model=model, source_video_path=str(vid), backward_fix_frames=0, disk_cache=True)
    assert called == {"yolo": 4, "sam3": 4}


def test_fg_gate_empty_image_batch_returns_zero_tensor(monkeypatch):
    monkeypatch.setattr(
        foreground_gate_nodes,
        "_load_yolo",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("must not load YOLO on empty batch")),
    )
    called = {"sam3": 0}
    model = _make_fake_sam3(called)
    out = ForegroundGateFast.execute(model=model, image=torch.zeros((0, 64, 64, 3)), disk_cache=False)[0]
    assert out.shape == (0, 64, 64)
    assert out.dtype == torch.float32
    assert called["sam3"] == 0


def test_fg_gate_output_native_res_and_meta_hw_skips_probe(tmp_path, monkeypatch):
    schema = ForegroundGateFast.define_schema()
    inputs = list(schema.inputs)
    ids = [i.id for i in inputs]
    onr_idx = ids.index("output_native_res")
    assert inputs[onr_idx].default is False
    assert inputs[onr_idx].optional is True
    assert inputs[onr_idx].advanced is True
    # Batch 3 inputs must be appended after output_native_res with optional=True to preserve widget indices.
    assert ids[onr_idx + 1 :] == ["target_mode", "reseed_on_empty", "reseed_on_shot_cut"]
    assert all(inputs[i].optional is True for i in range(onr_idx + 1, len(inputs)))

    vid = tmp_path / "clip_meta.mp4"
    vid.write_bytes(b"video-meta-bytes")
    monkeypatch.setattr(folder_paths, "get_user_directory", lambda: str(tmp_path / "cache"))
    called = {"yolo": 0, "sam3": 0, "probe": 0}
    model = _make_fake_sam3(called)

    monkeypatch.setattr(foreground_gate_nodes, "_load_video_u8", lambda *a, **kw: np.zeros((3, 1008, 568, 3), dtype=np.uint8))
    monkeypatch.setattr(foreground_gate_nodes, "_load_yolo", lambda path, use_cache: called.__setitem__("yolo", called["yolo"] + 1) or object())
    monkeypatch.setattr(
        foreground_gate_nodes,
        "_yolo_person_masks",
        lambda ym, frame, imgsz=640, conf=0.25, target_mode="center_largest": np.ones((1, frame.shape[0], frame.shape[1]), dtype=bool),
    )
    monkeypatch.setattr(
        foreground_gate_nodes,
        "probe_video",
        lambda path: called.__setitem__("probe", called["probe"] + 1) or {"width": 568, "height": 1008},
    )

    out_full = ForegroundGateFast.execute(
        model=model,
        source_video_path=str(vid),
        backward_fix_frames=0,
        feather_px=0,
        disk_cache=True,
        output_native_res=False,
    )[0]
    assert out_full.shape == (3, 1008, 568)
    assert called["probe"] == 0

    # Cache hit uses stored meta h/w (no probe_video) and supports output_native_res=True
    monkeypatch.setattr(foreground_gate_nodes, "_load_video_u8", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("hit")))
    monkeypatch.setattr(foreground_gate_nodes, "_load_yolo", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("hit")))
    monkeypatch.setattr(model.model.diffusion_model, "forward_video", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("hit")))

    out_compact = ForegroundGateFast.execute(
        model=model,
        source_video_path=str(vid),
        backward_fix_frames=0,
        feather_px=0,
        disk_cache=True,
        output_native_res=True,
    )[0]
    assert called["probe"] == 0
    assert out_compact.shape == (3, 288, 162)

    # feather_px > 0 stays full resolution even with output_native_res=True
    out_feathered = ForegroundGateFast.execute(
        model=model,
        source_video_path=str(vid),
        backward_fix_frames=0,
        feather_px=2,
        disk_cache=True,
        output_native_res=True,
    )[0]
    assert out_feathered.shape == (3, 1008, 568)
    assert called["probe"] == 0



def _make_fake_yolo_multi(boxes_xyxy: list[tuple[float, float, float, float]], h: int = 100, w: int = 100):
    masks_arr = np.zeros((len(boxes_xyxy), h, w), dtype=np.float32)
    for i, (x0, y0, x1, y1) in enumerate(boxes_xyxy):
        masks_arr[i, int(y0) : int(y1), int(x0) : int(x1)] = 1.0
    boxes_t = torch.tensor(boxes_xyxy, dtype=torch.float32)
    masks_t = torch.from_numpy(masks_arr)

    class _FakeBoxes:
        def __init__(self, xyxy):
            self.xyxy = xyxy

        def __len__(self):
            return int(self.xyxy.shape[0])

    class _FakeYolo:
        def predict(self, img, **kwargs):
            return [SimpleNamespace(boxes=_FakeBoxes(boxes_t), masks=SimpleNamespace(data=masks_t))]

    return _FakeYolo()


def test_yolo_person_masks_target_modes(monkeypatch):
    import comfy.model_management as mm

    monkeypatch.setattr(mm, "get_torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(mm, "free_memory", lambda nbytes, dev: None)

    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    # 0: tiny far-left background speck (area=25, <0.15*max_area=300)
    # 1: medium leftmost foreground person (area=800, x=20)
    # 2: center-weighted person (area=1200, x=50 -> score=1200)
    # 3: largest rightmost person (area=2000, x=90 -> score=2000*0.52=1040)
    ym = _make_fake_yolo_multi(
        [
            (0, 45, 5, 50),
            (10, 30, 30, 70),
            (40, 20, 60, 80),
            (80, 0, 100, 100),
        ]
    )
    m_center = foreground_gate_nodes._yolo_person_masks(ym, frame, target_mode="center_largest")
    assert m_center.shape == (1, 100, 100) and m_center[0, 50, 50] and not m_center[0, 50, 90]

    m_largest = foreground_gate_nodes._yolo_person_masks(ym, frame, target_mode="largest")
    assert m_largest.shape == (1, 100, 100) and m_largest[0, 50, 90]

    # Ignores tiny speck at x=2 (< 0.15 * 2000), picks person 1 at x=20
    m_left = foreground_gate_nodes._yolo_person_masks(ym, frame, target_mode="leftmost")
    assert m_left.shape == (1, 100, 100) and m_left[0, 50, 20] and not m_left[0, 47, 2]

    m_right = foreground_gate_nodes._yolo_person_masks(ym, frame, target_mode="rightmost")
    assert m_right.shape == (1, 100, 100) and m_right[0, 50, 90]

    # all_foreground keeps >= 0.35 * 2000 = 700 -> indices 3, 2, 1 sorted descending
    m_all = foreground_gate_nodes._yolo_person_masks(ym, frame, target_mode="all_foreground")
    assert m_all.shape == (3, 100, 100)
    assert m_all[0, 50, 90] and m_all[1, 50, 50] and m_all[2, 50, 20]

    # Capped at SAM 3.1 multiplex limit (16)
    boxes_20 = [(i * 4, 10, i * 4 + 4, 50) for i in range(20)]
    ym20 = _make_fake_yolo_multi(boxes_20, h=100, w=100)
    m_cap = foreground_gate_nodes._yolo_person_masks(ym20, frame, target_mode="all_foreground")
    assert m_cap.shape == (16, 100, 100)


def test_fg_gate_all_foreground_multi_object_backward_fix_and_union(monkeypatch):
    seen_calls: list[tuple[str, int, int]] = []

    class _FakeDiffusion:
        def forward_video(self, images, initial_masks, max_objects=0, **kwargs):
            n = int(images.shape[0])
            k = int(initial_masks.shape[0])
            assert max_objects == k
            if not seen_calls:
                seen_calls.append(("fwd", n, k))
                raw = torch.zeros((n, 2, 16, 16), dtype=torch.float32)
                raw[:, 0, 2:6, 2:6] = 1.0  # object 0 survives all frames
                raw[:3, 1, 10:14, 10:14] = 1.0  # object 1 vanishes before seed_idx=3
                return {"packed_masks": pack_masks(raw)}
            seen_calls.append(("rev", n, k))
            raw_rev = torch.zeros((n, 1, 16, 16), dtype=torch.float32)
            raw_rev[:, 0, 2:8, 2:8] = 1.0  # expanded drape for surviving object 0
            return {"packed_masks": pack_masks(raw_rev)}

    model = SimpleNamespace(
        model=SimpleNamespace(diffusion_model=_FakeDiffusion(), model_config=SimpleNamespace(), get_dtype=lambda: torch.float32),
        cached_patcher_init=(None, ("sam3.1.safetensors",)),
    )
    two_masks = np.zeros((2, 16, 16), dtype=bool)
    two_masks[0, 2:6, 2:6] = True
    two_masks[1, 10:14, 10:14] = True
    monkeypatch.setattr(foreground_gate_nodes, "_load_yolo", lambda path, use_cache: object())
    monkeypatch.setattr(
        foreground_gate_nodes,
        "_yolo_person_masks",
        lambda ym, frame, imgsz=640, conf=0.25, target_mode="center_largest": two_masks,
    )

    out = ForegroundGateFast.execute(
        model=model,
        image=torch.zeros((6, 16, 16, 3), dtype=torch.float32),
        target_mode="all_foreground",
        backward_fix_frames=4,
        reseed_on_empty=False,
        disk_cache=False,
    )[0]
    assert seen_calls == [("fwd", 6, 2), ("rev", 4, 1)]
    assert out.shape == (6, 16, 16)
    # Surviving object 0 gets expanded backward-fix pixels on f0
    assert float(out[0, 7, 7]) == 1.0
    # Vanished object 1 is preserved on f0..f2 when k_active < orig_k
    assert float(out[0, 12, 12]) == 1.0
    assert float(out[2, 12, 12]) == 1.0
    assert float(out[3, 12, 12]) == 0.0


def test_fg_gate_empty_intro_recovery_coarse_to_fine(monkeypatch):
    probed_luma: list[int] = []
    sam_lens: list[int] = []

    class _FakeDiffusion:
        def forward_video(self, images, initial_masks, **kwargs):
            n = int(images.shape[0])
            sam_lens.append(n)
            raw = torch.zeros((n, 1, 16, 16), dtype=torch.float32)
            raw[:, 0, 4:12, 4:12] = 1.0
            return {"packed_masks": pack_masks(raw)}

    model = SimpleNamespace(
        model=SimpleNamespace(diffusion_model=_FakeDiffusion(), model_config=SimpleNamespace(), get_dtype=lambda: torch.float32),
        cached_patcher_init=(None, ("sam3.1.safetensors",)),
    )

    def _fake_yolo(ym, frame, imgsz=640, conf=0.25, target_mode="center_largest"):
        t = int(frame[0, 0, 0])
        probed_luma.append(t)
        if t >= 10:
            m = np.zeros((1, frame.shape[0], frame.shape[1]), dtype=bool)
            m[0, 4:12, 4:12] = True
            return m
        return np.zeros((0, frame.shape[0], frame.shape[1]), dtype=bool)

    monkeypatch.setattr(foreground_gate_nodes, "_load_yolo", lambda path, use_cache: object())
    monkeypatch.setattr(foreground_gate_nodes, "_yolo_person_masks", _fake_yolo)

    # Encode frame index in pixel[0,0,0]
    frames = torch.arange(20, dtype=torch.float32).view(20, 1, 1, 1).expand(20, 16, 16, 3) / 255.0
    out = ForegroundGateFast.execute(
        model=model,
        image=frames,
        backward_fix_frames=0,
        reseed_on_empty=True,
        disk_cache=False,
    )[0]
    # Coarse stride=4 probes 0, 4, 8, 12 (hit), then refines 9 (empty), 10 (hit)
    assert probed_luma == [0, 4, 8, 12, 9, 10]
    assert sam_lens == [10]
    assert float(out[:10].sum()) == 0.0
    assert float(out[10:, 8, 8].mean()) == 1.0


def test_fg_gate_midtrack_abort_hook_and_lazy_yolo_reload(monkeypatch):
    from comfy.ldm.sam3 import tracker as sam3_tracker

    yolo_loads = {"n": 0}
    processed_luma: list[list[int]] = []

    class _FakeDiffusion:
        # Presence of track_video_with_detection enables the pack_masks early-abort hook
        tracker = SimpleNamespace(track_video_with_detection=True)

        def forward_video(self, images, initial_masks, **kwargs):
            n = int(images.shape[0])
            run_id = len(processed_luma)
            seen: list[int] = []
            processed_luma.append(seen)
            out_frames: list[torch.Tensor] = []
            for i in range(n):
                t = int(round(float(images[i][0, 0, 0, 0]) * 255.0))
                seen.append(t)
                frame_m = torch.zeros((1, 16, 16), dtype=torch.float32)
                # First pass drops empty at t=5..end; second pass (reseeded at t=12) tracks cleanly
                if run_id > 0 or t < 5:
                    frame_m[0, 4:12, 4:12] = 1.0
                out_frames.append(sam3_tracker.pack_masks(frame_m))
            return {"packed_masks": torch.stack(out_frames, dim=0)}

    model = SimpleNamespace(
        model=SimpleNamespace(diffusion_model=_FakeDiffusion(), model_config=SimpleNamespace(), get_dtype=lambda: torch.float32),
        cached_patcher_init=(None, ("sam3.1.safetensors",)),
    )

    def _fake_yolo(ym, frame, imgsz=640, conf=0.25, target_mode="center_largest"):
        t = int(frame[0, 0, 0])
        if t == 0 or t >= 12:
            m = np.zeros((1, frame.shape[0], frame.shape[1]), dtype=bool)
            m[0, 4:12, 4:12] = True
            return m
        return np.zeros((0, frame.shape[0], frame.shape[1]), dtype=bool)

    monkeypatch.setattr(foreground_gate_nodes, "_load_yolo", lambda path, use_cache: yolo_loads.__setitem__("n", yolo_loads["n"] + 1) or object())
    monkeypatch.setattr(foreground_gate_nodes, "_yolo_person_masks", _fake_yolo)

    frames = torch.arange(20, dtype=torch.float32).view(20, 1, 1, 1).expand(20, 16, 16, 3) / 255.0
    out = ForegroundGateFast.execute(
        model=model,
        image=frames,
        backward_fix_frames=0,
        reseed_on_empty=True,
        keep_model_cached=False,
        disk_cache=False,
    )[0]
    # Pass 0 MUST abort at t=8 (4 empty frames: 5,6,7,8) without processing tail 9..19!
    assert processed_luma[0] == [0, 1, 2, 3, 4, 5, 6, 7, 8]
    # Reseeded pass 1 starts at t=12 and runs to t=19
    assert processed_luma[1] == [12, 13, 14, 15, 16, 17, 18, 19]
    assert yolo_loads["n"] == 2
    assert float(out[:5, 8, 8].mean()) == 1.0
    assert float(out[5:12].sum()) == 0.0
    assert float(out[12:, 8, 8].mean()) == 1.0


def test_fg_gate_postpass_fallback_and_max_reseeds_cap(monkeypatch):
    calls: list[int] = []

    class _FakeDiffusion:
        # No .tracker -> bypasses pack_masks abort hook and tests post-pass fallback
        def forward_video(self, images, initial_masks, **kwargs):
            n = int(images.shape[0])
            calls.append(n)
            raw = torch.zeros((n, 1, 16, 16), dtype=torch.float32)
            # Only frame 0 valid; remaining frames empty -> triggers reseed on every pass
            raw[0, 0, 4:12, 4:12] = 1.0
            return {"packed_masks": pack_masks(raw)}

    model = SimpleNamespace(
        model=SimpleNamespace(diffusion_model=_FakeDiffusion(), model_config=SimpleNamespace(), get_dtype=lambda: torch.float32),
        cached_patcher_init=(None, ("sam3.1.safetensors",)),
    )
    monkeypatch.setattr(foreground_gate_nodes, "_load_yolo", lambda path, use_cache: object())
    monkeypatch.setattr(
        foreground_gate_nodes,
        "_yolo_person_masks",
        lambda ym, frame, imgsz=640, conf=0.25, target_mode="center_largest": np.ones((1, 16, 16), dtype=bool),
    )

    out = ForegroundGateFast.execute(
        model=model,
        image=torch.zeros((30, 16, 16, 3), dtype=torch.float32),
        backward_fix_frames=0,
        reseed_on_empty=True,
        disk_cache=False,
    )[0]
    # 1 initial pass + _MAX_RESEEDS (4) re-seeds = 5 total calls, no infinite loop
    assert len(calls) == 1 + foreground_gate_nodes._MAX_RESEEDS
    assert float(out[0, 8, 8]) == 1.0


def test_detect_shot_cuts_splits_2_shots_and_ignores_1f_flash():
    rng = np.random.default_rng(0)
    shot_a = np.tile(np.array([[[20, 40, 180]]], dtype=np.uint8), (15, 64, 64, 1))
    shot_a = np.clip(shot_a.astype(np.int16) + rng.integers(-5, 6, size=shot_a.shape), 0, 255).astype(np.uint8)
    shot_b = np.tile(np.array([[[210, 180, 20]]], dtype=np.uint8), (15, 64, 64, 1))
    shot_b = np.clip(shot_b.astype(np.int16) + rng.integers(-5, 6, size=shot_b.shape), 0, 255).astype(np.uint8)
    frames = np.concatenate([shot_a, shot_b], axis=0)
    # Insert 1-frame bright white flash inside shot_a at t=10
    frames[10] = 255
    spans = foreground_gate_nodes._detect_shot_cuts(frames, min_shot_len=8)
    assert spans == [(0, 15), (15, 30)]


def test_fg_gate_stride2_reseed_and_shot_cut_parity(tmp_path, monkeypatch):
    seen_runs: dict[str, list[list[int]]] = {}

    def _run(mode_name: str, use_path: bool):
        runs: list[list[int]] = []
        seen_runs[mode_name] = runs

        class _FakeDiffusion:
            def forward_video(self, images, initial_masks, **kwargs):
                seq = [int(round(float(images[i][0, 0, 0, 0]) * 255.0)) for i in range(int(images.shape[0]))]
                runs.append(seq)
                raw = torch.zeros((len(seq), 1, 16, 16), dtype=torch.float32)
                raw[:, 0, 4:12, 4:12] = 1.0
                return {"packed_masks": pack_masks(raw)}

        model = SimpleNamespace(
            model=SimpleNamespace(diffusion_model=_FakeDiffusion(), model_config=SimpleNamespace(), get_dtype=lambda: torch.float32),
            cached_patcher_init=(None, ("sam3.1.safetensors",)),
        )
        # Build 32-frame 2-shot video (cut at logical t=16); encode logical index in pixel[0,0,0]
        full = np.zeros((32, 32, 32, 3), dtype=np.uint8)
        full[:16] = (20, 40, 200)
        full[16:] = (220, 180, 20)
        for i in range(32):
            full[i, 0, 0, 0] = i

        def _fake_yolo(ym, frame, imgsz=640, conf=0.25, target_mode="center_largest"):
            m = np.zeros((1, frame.shape[0], frame.shape[1]), dtype=bool)
            m[0, 8:24, 8:24] = True
            return m

        monkeypatch.setattr(foreground_gate_nodes, "_load_yolo", lambda path, use_cache: object())
        monkeypatch.setattr(foreground_gate_nodes, "_yolo_person_masks", _fake_yolo)
        if use_path:
            vid = tmp_path / "strided.mp4"
            vid.write_bytes(b"strided")
            monkeypatch.setattr(
                foreground_gate_nodes,
                "_load_video_u8_counted",
                lambda *a, frame_stride=1, **kw: (full[::frame_stride].copy(), 32),
            )
            return ForegroundGateFast.execute(
                model=model,
                source_video_path=str(vid),
                frame_stride=2,
                backward_fix_frames=0,
                reseed_on_empty=True,
                reseed_on_shot_cut=True,
                disk_cache=False,
            )[0]
        return ForegroundGateFast.execute(
            model=model,
            image=torch.from_numpy(full).float() / 255.0,
            frame_stride=2,
            backward_fix_frames=0,
            reseed_on_empty=True,
            reseed_on_shot_cut=True,
            disk_cache=False,
        )[0]

    out_path = _run("path", True)
    out_img = _run("img", False)
    assert seen_runs["path"] == seen_runs["img"]
    assert seen_runs["path"] == [list(range(0, 16, 2)), list(range(16, 32, 2))]
    assert torch.equal(out_path, out_img)


def test_fg_gate_cache_key_invalidates_on_batch3_inputs(tmp_path, monkeypatch):
    vid = tmp_path / "clip_b3.mp4"
    vid.write_bytes(b"video-b3")
    monkeypatch.setattr(folder_paths, "get_user_directory", lambda: str(tmp_path / "cache"))
    called = {"yolo": 0, "sam3": 0}
    model = _make_fake_sam3(called)
    monkeypatch.setattr(foreground_gate_nodes, "_load_video_u8", lambda *a, **kw: np.zeros((4, 16, 16, 3), dtype=np.uint8))
    monkeypatch.setattr(foreground_gate_nodes, "_load_yolo", lambda path, use_cache: called.__setitem__("yolo", called["yolo"] + 1) or object())
    monkeypatch.setattr(
        foreground_gate_nodes,
        "_yolo_person_masks",
        lambda ym, frame, imgsz=640, conf=0.25, target_mode="center_largest": np.ones((1, 16, 16), dtype=bool),
    )
    monkeypatch.setattr(foreground_gate_nodes, "probe_video", lambda path: {"width": 16, "height": 16})

    base = dict(model=model, source_video_path=str(vid), backward_fix_frames=0, disk_cache=True)
    ForegroundGateFast.execute(**base, target_mode="center_largest", reseed_on_empty=True, reseed_on_shot_cut=False)
    assert called == {"yolo": 1, "sam3": 1}

    ForegroundGateFast.execute(**base, target_mode="largest", reseed_on_empty=True, reseed_on_shot_cut=False)
    assert called == {"yolo": 2, "sam3": 2}

    ForegroundGateFast.execute(**base, target_mode="largest", reseed_on_empty=False, reseed_on_shot_cut=False)
    assert called == {"yolo": 3, "sam3": 3}

    ForegroundGateFast.execute(**base, target_mode="largest", reseed_on_empty=False, reseed_on_shot_cut=True)
    assert called == {"yolo": 4, "sam3": 4}


def test_fg_gate_lock_pbar_total_and_no_slice_aliasing(monkeypatch):
    import threading
    import time
    from comfy.ldm.sam3 import tracker as sam3_tracker
    from comfy.ldm.sam3.tracker import pack_masks

    # #8: _watch_empty_track serializes concurrent patching & restores orig cleanly
    orig_pack = sam3_tracker.pack_masks
    active = []
    overlap = []

    def _worker(idx: int):
        with foreground_gate_nodes._watch_empty_track(True, 4, 0.002):
            active.append(idx)
            if len(active) > 1:
                overlap.append(len(active))
            time.sleep(0.05)
            active.remove(idx)

    t1 = threading.Thread(target=_worker, args=(1,))
    t2 = threading.Thread(target=_worker, args=(2,))
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    assert not overlap
    assert sam3_tracker.pack_masks is orig_pack

    # #11 & #12: pbar.total expands on reseed and first full slice is cloned (no aliasing)
    seen_pbars = []
    held_packed = []
    call_i = [0]

    class _Sam:
        def forward_video(self, images, initial_masks, pbar=None, **kw):
            call_i[0] += 1
            n = images.shape[0]
            raw = torch.zeros((n, 1, 16, 16), dtype=torch.float32)
            raw[0, 0, 4:12, 4:12] = 1.0
            if call_i[0] == 1:
                # 1st call valid for 2 frames then empty -> triggers reseed on remaining 6
                raw[1, 0, 4:12, 4:12] = 1.0
            else:
                raw[:, 0, 4:12, 4:12] = 1.0
            for _ in range(n):
                if pbar is not None:
                    pbar.update(1)
            seen_pbars.append((pbar.current, pbar.total))
            pk = pack_masks(raw)
            held_packed.append(pk)
            return {"packed_masks": pk}

    model = SimpleNamespace(
        model=SimpleNamespace(get_dtype=lambda: torch.float32, diffusion_model=_Sam()),
        patches=None,
        object_patches=None,
        patches_uuid="u",
    )
    imgs = torch.zeros((10, 16, 16, 3), dtype=torch.float32)
    monkeypatch.setattr(foreground_gate_nodes, "_load_yolo", lambda *a, **kw: object())
    monkeypatch.setattr(
        foreground_gate_nodes,
        "_yolo_person_masks",
        lambda ym, frame, imgsz=640, conf=0.25, target_mode="center_largest": np.ones((1, 16, 16), dtype=bool),
    )
    ForegroundGateFast.execute(
        model=model,
        image=imgs,
        backward_fix_frames=0,
        reseed_on_empty=True,
        reseed_on_shot_cut=False,
        disk_cache=False,
    )
    assert len(seen_pbars) >= 2
    assert seen_pbars[-1][1] > 10, f"Expected pbar.total > 10 after reseed, got {seen_pbars}"

    # Single full slice clone check
    call_i[0] = 0
    held_packed.clear()
    class _SingleSam:
        def forward_video(self, images, initial_masks, pbar=None, **kw):
            raw = torch.ones((images.shape[0], 1, 16, 16), dtype=torch.float32)
            pk = pack_masks(raw)
            held_packed.append(pk)
            return {"packed_masks": pk}

    s_model = SimpleNamespace(
        model=SimpleNamespace(get_dtype=lambda: torch.float32, diffusion_model=_SingleSam()),
        patches=None,
        object_patches=None,
        patches_uuid="u2",
    )
    out_s = ForegroundGateFast.execute(
        model=s_model,
        image=torch.zeros((4, 16, 16, 3)),
        backward_fix_frames=0,
        reseed_on_empty=False,
        reseed_on_shot_cut=False,
        disk_cache=False,
    )[0]
    assert held_packed[0].data_ptr() != 0
    held_packed[0].zero_()
    assert float(out_s.mean()) == 1.0


def test_detect_shot_cuts_catches_matching_studio_bg_cuts():
    # Studio shots sharing bright white wall (~55-65%) with distinct subject palettes
    # (hist_corr ~0.56-0.70, l1 ~0.18-0.25): old thresholds (0.55/0.22) missed yua.mp4 cuts.
    frames = np.full((48, 64, 64, 3), 230, dtype=np.uint8)
    frames[:18, 8:56, 6:34] = (25, 35, 70)        # shot 1: dark navy subject
    frames[18:35, 8:56, 24:58] = (70, 150, 200)   # shot 2: sky-blue subject (distinct bin from 230 wall)
    frames[35:, 8:56, 6:28] = (180, 60, 50)       # shot 3: two distinct subjects
    frames[35:, 8:56, 36:58] = (60, 140, 70)
    spans = foreground_gate_nodes._detect_shot_cuts(frames)
    assert spans == [(0, 18), (18, 35), (35, 48)], f"Expected 3 shots, got {spans}"


def test_fg_gate_releases_yolo_on_error_and_clears_on_global_clear(tmp_path, monkeypatch):
    import pytest
    import _mask_cache

    dropped: list[object] = []
    fake_ym = object()
    monkeypatch.setattr(foreground_gate_nodes, "_load_yolo", lambda path, use_cache: fake_ym)
    monkeypatch.setattr(foreground_gate_nodes, "_drop_yolo", lambda ym: dropped.append(ym))
    monkeypatch.setattr(
        foreground_gate_nodes,
        "_scan_next_seed",
        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("yolo scan interrupted")),
    )

    model = _make_fake_sam3({"sam3": 0})
    with pytest.raises(RuntimeError, match="yolo scan interrupted"):
        ForegroundGateFast.execute(
            model=model,
            image=torch.zeros((4, 16, 16, 3), dtype=torch.float32),
            keep_model_cached=False,
            disk_cache=False,
        )
    assert dropped == [fake_ym]

    dropped.clear()
    foreground_gate_nodes._YOLO_CACHE = ("yolo.pt", fake_ym)
    _mask_cache.clear_cache(None, base_dir=str(tmp_path))
    assert foreground_gate_nodes._YOLO_CACHE is None
    assert dropped == [fake_ym]


def test_split_packed_target_and_other_excludes_target():
    """Tier 1: other_people_mask is bitwise-OR of slots 1..K-1 minus slot 0."""
    # [L=2, K=3, Hp=2, Wp=1] uint8 packed masks
    packed = torch.tensor(
        [
            [[[0b1100_0000], [0b0000_0000]], [[0b0110_0000], [0b0000_0000]], [[0b0000_0011], [0b0000_0000]]],
            [[[0b0000_1111], [0b0000_0000]], [[0b1111_0000], [0b0000_0000]], [[0b0000_0001], [0b0000_0000]]],
        ],
        dtype=torch.uint8,
    )
    fg, oth = foreground_gate_nodes._split_packed_target_and_other(packed, single_target=True)
    assert fg.shape == (2, 1, 2, 1)
    assert oth is not None and oth.shape == (2, 1, 2, 1)
    # Frame 0: slot0=0b1100_0000, OR(1,2)=0b0110_0011 -> oth = 0b0010_0011 (overlap bit cleared)
    assert int(fg[0, 0, 0, 0]) == 0b1100_0000
    assert int(oth[0, 0, 0, 0]) == 0b0010_0011
    # Frame 1: slot0=0b0000_1111, OR(1,2)=0b1111_0001 -> oth = 0b1111_0000
    assert int(oth[1, 0, 0, 0]) == 0b1111_0000
    # all_foreground returns unioned fg and None other
    fg_all, oth_all = foreground_gate_nodes._split_packed_target_and_other(packed, single_target=False)
    assert oth_all is None
    assert int(fg_all[0, 0, 0, 0]) == 0b1110_0011


def test_reid_positive_vs_negative_prototypes_and_hysteresis():
    """Tier 3/4: multi-view pos_bank vs neg_bank separation and track-broken hysteresis."""
    ref = (np.array([1.0, 0.0], dtype=np.float32), np.array([1.0, 0.0], dtype=np.float32))
    pos_bank = {"dino": [np.array([1.0, 0.0], dtype=np.float32), np.array([0.8, 0.6], dtype=np.float32)],
                "color": [np.array([1.0, 0.0], dtype=np.float32), np.array([0.8, 0.6], dtype=np.float32)]}
    neg_bank = {"dino": [np.array([0.0, 1.0], dtype=np.float32)], "color": [np.array([0.0, 1.0], dtype=np.float32)]}
    c_emb = (
        np.array([[0.8, 0.6], [0.1, 0.995]], dtype=np.float32),
        np.array([[0.8, 0.6], [0.1, 0.995]], dtype=np.float32),
    )
    pos, mar = foreground_gate_nodes._reid_margin_scores(ref, neg_bank, c_emb, pos_bank=pos_bank)
    assert float(pos[0]) > 0.99 and float(mar[0]) > 0.35
    assert foreground_gate_nodes._reid_passes(float(pos[0]), float(mar[0]), has_neg=True)
    assert not foreground_gate_nodes._reid_track_broken(float(pos[0]), float(mar[0]), has_neg=True)
    # Distractor candidate fails both re-acquire and live-track check
    assert not foreground_gate_nodes._reid_passes(float(pos[1]), float(mar[1]), has_neg=True)
    assert foreground_gate_nodes._reid_track_broken(float(pos[1]), float(mar[1]), has_neg=True)


def test_find_clean_initial_seed_picks_zero_iou_frame(monkeypatch):
    """Tier 4: _find_clean_initial_seed picks earliest frame where target has zero IoU with distractors."""
    frames = np.zeros((25, 16, 16, 3), dtype=np.uint8)
    seg_idx = np.arange(25, dtype=np.int64)
    # Frame 0: overlapping bboxes; Frame 8: zero-IoU separated bboxes
    m_overlap = np.zeros((2, 16, 16), dtype=bool)
    m_overlap[0, 2:10, 2:10] = True
    m_overlap[1, 6:14, 6:14] = True
    m_clean = np.zeros((2, 16, 16), dtype=bool)
    m_clean[0, 0:6, 0:6] = True
    m_clean[1, 10:16, 10:16] = True

    calls = []

    def fake_yolo(ym, fr, **kw):
        idx = len(calls)
        calls.append(idx)
        return m_overlap if idx == 0 else m_clean

    monkeypatch.setattr(foreground_gate_nodes, "_call_yolo_person_masks", fake_yolo)
    hit = foreground_gate_nodes._find_clean_initial_seed(
        object(), frames, seg_idx, imgsz=640, conf=0.25, target_mode="center_largest", include_distractors=True
    )
    assert hit is not None
    assert hit[0] == 8  # second offset in _CLEAN_SEED_OFFSETS = (0, 8, 16, 24)


def test_patch_sam31_empty_slot_mem_biases_unused_slots_and_restores_on_error(monkeypatch):
    """Exp #1 (sam3#661): unused multiplex slots get bias (-1.0) instead of 0.0, and hooks clean up on error."""
    import pytest
    import torch.nn as nn
    from comfy.ldm.sam3 import tracker as sam3_tracker

    seen: list[torch.Tensor] = []

    class _FakeMemBB(nn.Module):
        def forward(self, img_f, mask_for_mem, skip_mask_sigmoid=False):
            seen.append(mask_for_mem.detach().clone())
            return {"vision_features": img_f, "vision_pos_enc": [img_f]}

    class _FakeMux:
        multiplex_count = 4

        def get_valid_object_mask(self):
            return torch.tensor([[True, True, False, False]])

    class _FakeTracker(nn.Module):
        def __init__(self):
            super().__init__()
            self.sigmoid_bias_for_mem_enc = -1.0
            self.maskmem_backbone = _FakeMemBB()

        def _encode_new_memory(self, pix_feat, pred_masks_high_res, object_score_logits, is_mask_from_pts=False,
                               multiplex_state=None, is_conditioning=False, cond_obj_mask=None):
            mux_in = torch.zeros((1, 8, 4, 4), dtype=torch.float32)
            mux_in[:, :2] = 0.75
            if is_conditioning:
                self.maskmem_backbone(pix_feat, mask_for_mem=mux_in, skip_mask_sigmoid=True)
                raise RuntimeError("boom")
            self.maskmem_backbone(pix_feat, mux_in, skip_mask_sigmoid=True)
            return pix_feat, [pix_feat]

    monkeypatch.setattr(sam3_tracker, "SAM31Tracker", _FakeTracker, raising=False)
    tr = _FakeTracker()
    orig_enc = _FakeTracker._encode_new_memory
    pix = torch.zeros((1, 4, 4, 4))
    with foreground_gate_nodes._patch_sam31_empty_slot_mem(True):
        tr._encode_new_memory(pix, pix, pix, multiplex_state=_FakeMux())
        assert float(seen[-1][0, 0].mean()) == 0.75
        assert float(seen[-1][0, 2].mean()) == -1.0
        assert float(seen[-1][0, 3].mean()) == -1.0
        assert float(seen[-1][0, 4:].abs().max()) == 0.0  # conditioning channels untouched
        with pytest.raises(RuntimeError, match="boom"):
            tr._encode_new_memory(pix, pix, pix, multiplex_state=_FakeMux(), is_conditioning=True)
        assert float(seen[-1][0, 2].mean()) == -1.0  # kwargs path also masked
    assert _FakeTracker._encode_new_memory is orig_enc
    assert len(tr.maskmem_backbone._forward_pre_hooks) == 0


def test_split_packed_target_and_other_with_slot_history_and_empty_crop():
    """Hook 2 slot_history swap (-1 empty + slot 1 active) and _letterbox_masked_crop empty guard."""
    packed = torch.tensor(
        [
            [[[0b1100_0000]], [[0b0011_0000]]],
            [[[0b1010_0000]], [[0b0101_0000]]],
        ],
        dtype=torch.uint8,
    )
    fg, oth = foreground_gate_nodes._split_packed_target_and_other(packed, single_target=True, slot_history=[1, -1])
    assert int(fg[0, 0, 0, 0]) == 0b0011_0000
    assert int(oth[0, 0, 0, 0]) == 0b1100_0000
    assert int(fg[1, 0, 0, 0]) == 0
    assert int(oth[1, 0, 0, 0]) == 0b1111_0000

    empty_canvas = foreground_gate_nodes._letterbox_masked_crop(
        np.zeros((16, 16, 3), dtype=np.uint8), np.zeros((16, 16), dtype=bool), size=32
    )
    assert empty_canvas.shape == (32, 32, 3) and tuple(empty_canvas[0, 0]) == (124, 116, 104)


def test_fg_gate_two_output_pmk_cache_hit_miss_parity_and_reid_clear(tmp_path, monkeypatch):
    """Verify PMK1 cache persists both fg_gate and other_people_mask identically, and global clear drops _REID_CACHE."""
    import _mask_cache

    vid = tmp_path / "two_out.mp4"
    vid.write_bytes(b"two-out-video")
    monkeypatch.setattr(folder_paths, "get_user_directory", lambda: str(tmp_path / "cache"))
    calls = {"sam3": 0}

    class _TwoObjSam:
        def forward_video(self, images, initial_masks, **kwargs):
            calls["sam3"] += 1
            n = int(images.shape[0])
            raw = torch.zeros((n, 2, 16, 16), dtype=torch.float32)
            raw[:, 0, 2:8, 2:8] = 1.0
            raw[:, 1, 8:14, 8:14] = 1.0
            return {"packed_masks": pack_masks(raw)}

    model = SimpleNamespace(
        model=SimpleNamespace(diffusion_model=_TwoObjSam(), model_config=SimpleNamespace(), get_dtype=lambda: torch.float32),
        cached_patcher_init=(None, ("sam3.1.safetensors",)),
    )
    two_masks = np.zeros((2, 16, 16), dtype=bool)
    two_masks[0, 2:8, 2:8] = True
    two_masks[1, 8:14, 8:14] = True
    monkeypatch.setattr(foreground_gate_nodes, "_load_video_u8", lambda *a, **kw: np.zeros((4, 16, 16, 3), dtype=np.uint8))
    monkeypatch.setattr(foreground_gate_nodes, "_load_yolo", lambda path, use_cache: object())
    monkeypatch.setattr(foreground_gate_nodes, "_yolo_person_masks", lambda *a, **kw: two_masks)
    monkeypatch.setattr(foreground_gate_nodes, "probe_video", lambda path: {"width": 16, "height": 16})

    r1 = ForegroundGateFast.execute(
        model=model, source_video_path=str(vid), backward_fix_frames=0, reseed_on_empty=False, disk_cache=True
    )
    r2 = ForegroundGateFast.execute(
        model=model, source_video_path=str(vid), backward_fix_frames=0, reseed_on_empty=False, disk_cache=True
    )
    assert calls["sam3"] == 1
    assert torch.equal(r1[0], r2[0])
    assert torch.equal(r1[1], r2[1])
    assert float(r1[0][:, 4, 4].mean()) == 1.0 and float(r1[1][:, 10, 10].mean()) == 1.0
    assert float(r1[1][:, 4, 4].max()) == 0.0

    # Global cache clear drops _REID_CACHE
    foreground_gate_nodes._REID_CACHE = object()
    _mask_cache.clear_cache(None, base_dir=str(tmp_path))
    assert foreground_gate_nodes._REID_CACHE is None
