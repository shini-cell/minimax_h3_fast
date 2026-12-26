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
    monkeypatch.setattr(folder_paths, "get_user_directory", lambda: str(tmp_path / "cache"))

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
    monkeypatch.setattr(folder_paths, "get_user_directory", lambda: str(tmp_path / "cache"))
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
        "_yolo_f0_person_mask",
        lambda ym, frame, imgsz=640, conf=0.25: np.ones(frame.shape[:2], dtype=bool),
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
        "_yolo_f0_person_mask",
        lambda ym, frame, imgsz=640, conf=0.25: np.ones(frame.shape[:2], dtype=bool),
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
    monkeypatch.setattr(foreground_gate_nodes, "_yolo_f0_person_mask", lambda ym, frame, imgsz=640, conf=0.25: np.ones(frame.shape[:2], dtype=bool))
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
    assert inputs[-1].id == "output_native_res"
    assert inputs[-1].default is False
    assert inputs[-1].optional is True
    assert inputs[-1].advanced is True

    vid = tmp_path / "clip_meta.mp4"
    vid.write_bytes(b"video-meta-bytes")
    monkeypatch.setattr(folder_paths, "get_user_directory", lambda: str(tmp_path / "cache"))
    called = {"yolo": 0, "sam3": 0, "probe": 0}
    model = _make_fake_sam3(called)

    monkeypatch.setattr(foreground_gate_nodes, "_load_video_u8", lambda *a, **kw: np.zeros((3, 1008, 568, 3), dtype=np.uint8))
    monkeypatch.setattr(foreground_gate_nodes, "_load_yolo", lambda path, use_cache: called.__setitem__("yolo", called["yolo"] + 1) or object())
    monkeypatch.setattr(foreground_gate_nodes, "_yolo_f0_person_mask", lambda ym, frame, imgsz=640, conf=0.25: np.ones(frame.shape[:2], dtype=bool))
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
