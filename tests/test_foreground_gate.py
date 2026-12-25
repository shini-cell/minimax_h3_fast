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
    monkeypatch.setattr(folder_paths, "get_temp_directory", lambda: str(tmp_path / "cache"))

    called = {"decode": 0, "yolo": 0, "sam3": 0}
    model = _make_fake_sam3(called)

    def _fake_decode(path, target_fps=0.0, skip_first_frames=0, frame_load_cap=0):
        called["decode"] += 1
        return np.zeros((4, 24, 32, 3), dtype=np.uint8)

    def _fake_yolo_mask(ym, frame, imgsz=640, conf=0.25):
        m = np.zeros(frame.shape[:2], dtype=bool)
        m[6:18, 8:24] = True
        return m

    monkeypatch.setattr(foreground_gate_nodes, "_load_video_u8", _fake_decode)
    monkeypatch.setattr(foreground_gate_nodes, "_load_yolo", lambda path, use_cache: called.__setitem__("yolo", called["yolo"] + 1) or object())
    monkeypatch.setattr(foreground_gate_nodes, "_yolo_f0_person_mask", _fake_yolo_mask)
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
    monkeypatch.setattr(folder_paths, "get_temp_directory", lambda: str(tmp_path / "cache"))

    called = {"yolo": 0, "sam3": 0}
    model = _make_fake_sam3(called)
    monkeypatch.setattr(foreground_gate_nodes, "_load_video_u8", lambda *a, **kw: np.zeros((4, 24, 32, 3), dtype=np.uint8))
    monkeypatch.setattr(foreground_gate_nodes, "_load_yolo", lambda path, use_cache: called.__setitem__("yolo", called["yolo"] + 1) or object())
    monkeypatch.setattr(foreground_gate_nodes, "_yolo_f0_person_mask", lambda ym, frame, imgsz=640, conf=0.25: np.zeros(frame.shape[:2], dtype=bool))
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
    monkeypatch.setattr(folder_paths, "get_temp_directory", lambda: str(tmp_path / "cache"))
    called = {"yolo": 0, "sam3": 0}
    model = _make_fake_sam3(called)

    def _fake_yolo_mask(ym, frame, imgsz=640, conf=0.25):
        m = np.zeros(frame.shape[:2], dtype=bool)
        m[4:20, 6:26] = True
        return m

    monkeypatch.setattr(foreground_gate_nodes, "_load_yolo", lambda path, use_cache: called.__setitem__("yolo", called["yolo"] + 1) or object())
    monkeypatch.setattr(foreground_gate_nodes, "_yolo_f0_person_mask", _fake_yolo_mask)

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
    monkeypatch.setattr(folder_paths, "get_temp_directory", lambda: str(tmp_path / "cache"))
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
    monkeypatch.setattr(foreground_gate_nodes, "_yolo_f0_person_mask", lambda ym, frame, imgsz=640, conf=0.25: np.ones(frame.shape[:2], dtype=bool))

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

    visible = {"model", "image", "source_video_path", "yolo_model", "yolo_imgsz", "yolo_conf"}
    assert {k for k, v in inputs.items() if not getattr(v, "advanced", False)} == visible
    assert all(getattr(inputs[k], "advanced", False) is True for k in inputs if k not in visible)
    assert inputs["skip_fill_holes"].default is True
    assert inputs["disk_cache"].default is True
