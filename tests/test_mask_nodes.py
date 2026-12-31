"""Unit and real-ffmpeg integration tests for MaskPrepFast and MaskVideoPreviewFast."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

from _ffmpeg import probe_video
from mask_nodes import (
    MaskPrepFast,
    MaskVideoPreviewFast,
    prep_mask_single_channel,
    render_mask_preview_video,
)


def test_prep_mask_accepts_3d_and_4d_resizes_pads_grows():
    m3 = torch.zeros(10, 32, 32)
    m3[:, 14:18, 14:18] = 1.0
    out3 = prep_mask_single_channel(
        m3, target_width=64, target_height=64, target_frames=22, grow=4, blur=2
    )
    assert out3.shape == (22, 64, 64) and out3.dtype == torch.float32
    assert out3[0].sum() > (8 * 8)  # dilated beyond scaled 4x4 box
    assert torch.equal(out3[21], out3[9])  # tail padded

    m4 = m3.unsqueeze(-1).repeat(1, 1, 1, 3)
    out4 = prep_mask_single_channel(
        m4, target_width=64, target_height=64, target_frames=22, grow=4, blur=2
    )
    assert torch.allclose(out3, out4)


def test_prep_mask_erode_invert_bchw_and_node_execute():
    bchw = torch.zeros(3, 1, 32, 32)
    bchw[:, :, 8:24, 8:24] = 1.0
    eroded = prep_mask_single_channel(bchw, grow=-2, blur=0, invert=False)
    assert eroded.shape == (3, 32, 32)
    assert eroded[0].sum() < (16 * 16)

    inverted = prep_mask_single_channel(bchw, grow=0, blur=0, invert=True)
    assert inverted[0, 16, 16].item() == pytest.approx(0.0)
    assert inverted[0, 0, 0].item() == pytest.approx(1.0)

    schema = MaskPrepFast.define_schema()
    assert schema.node_id == "MaskPrepFast"
    node_out = MaskPrepFast.execute(
        mask=bchw,
        grow=2,
        blur=0,
        threshold=0.5,
        invert=False,
        target_width=48,
        target_height=48,
        target_frames=5,
        save_mask_path=False,
    )
    assert node_out[0].shape == (5, 48, 48)
    assert torch.equal(node_out[0][4], node_out[0][2])


def test_render_mask_preview_overlay_and_raw_bw(tmp_path: Path):
    vid = torch.full((22, 64, 96, 3), 0.25)
    msk = torch.zeros(22, 64, 96)
    msk[:, 16:48, 24:72] = 1.0
    p_overlay = tmp_path / "overlay.mp4"
    p_raw = tmp_path / "raw.mp4"
    render_mask_preview_video(msk, str(p_overlay), 24.0, video=vid, active_frames=12)
    render_mask_preview_video(msk, str(p_raw), 24.0, video=None, active_frames=12)
    assert probe_video(str(p_overlay))["width"] == 96
    assert probe_video(str(p_raw))["width"] == 96
    assert abs(probe_video(str(p_raw))["duration"] - 0.5) < 0.1


def test_mask_video_preview_node_execute_temp_and_saved(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import folder_paths

    temp_dir = tmp_path / "temp"
    out_dir = tmp_path / "output"
    temp_dir.mkdir()
    out_dir.mkdir()
    monkeypatch.setattr(folder_paths, "get_temp_directory", lambda: str(temp_dir))
    monkeypatch.setattr(folder_paths, "get_output_directory", lambda: str(out_dir))

    schema = MaskVideoPreviewFast.define_schema()
    assert schema.node_id == "MaskVideoPreviewFast"
    assert schema.is_output_node is True

    msk = torch.zeros(6, 32, 48)
    msk[:, 8:24, 12:36] = 1.0
    res_temp = MaskVideoPreviewFast.execute(
        mask=msk,
        fps=24.0,
        filename_prefix="sub/mask_prev",
        save_output=False,
        active_frames=4,
    )
    temp_path = res_temp[0]
    assert os.path.isfile(temp_path)
    assert str(temp_dir) in temp_path
    ui_temp = res_temp.ui.as_dict()
    assert ui_temp["images"][0]["type"] == "temp"
    assert ui_temp["images"][0]["subfolder"] == "sub"

    vid = torch.full((6, 64, 64, 3), 0.2)
    res_out = MaskVideoPreviewFast.execute(
        mask=msk,
        fps=24.0,
        filename_prefix="saved_mask",
        save_output=True,
        video=vid,
        color="255, 0, 128",
        active_frames=6,
    )
    out_path = res_out[0]
    assert os.path.isfile(out_path)
    assert str(out_dir) in out_path
    probed = probe_video(out_path)
    assert (probed["width"], probed["height"]) == (64, 64)
    assert res_out.ui.as_dict()["images"][0]["type"] == "output"


def test_render_mask_preview_resizes_mismatched_mask_and_validates_inputs(tmp_path: Path):
    vid = torch.full((4, 64, 96, 3), 0.25)
    small_msk = torch.ones(4, 32, 48)
    out = tmp_path / "resized_overlay.mp4"
    render_mask_preview_video(small_msk, str(out), 24.0, video=vid, chunk_size=2)
    probed = probe_video(str(out))
    assert (probed["width"], probed["height"]) == (96, 64)
    assert probed["nb_frames"] == 4

    with pytest.raises(ValueError):
        render_mask_preview_video(small_msk, str(tmp_path / "bad.mp4"), 24.0, video=vid, color="bad")
    with pytest.raises(ValueError):
        render_mask_preview_video(torch.zeros(0, 32, 32), str(tmp_path / "empty.mp4"), 24.0)


def test_prep_mask_cpu_and_cuda_match_morph_blur(monkeypatch: pytest.MonkeyPatch):
    import cv2
    import numpy as np
    import mask_nodes

    rng = torch.Generator().manual_seed(7)
    x = torch.rand(6, 48, 64, generator=rng)
    k = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))

    def ref_impl(src, tw, th, tf, thresh, grow, blur, invert):
        out_n = tf if tf > 0 else src.shape[0]
        out_h = th if th > 0 else src.shape[1]
        out_w = tw if tw > 0 else src.shape[2]
        out = torch.empty((out_n, out_h, out_w), dtype=torch.float32)
        for i in range(min(src.shape[0], out_n)):
            f = src[i].numpy().astype(np.float32)
            if (src.shape[1], src.shape[2]) != (out_h, out_w):
                f = cv2.resize(f, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
            f = (f > thresh).astype(np.float32)
            if grow > 0:
                f = cv2.dilate(f, k, iterations=grow)
            elif grow < 0:
                f = cv2.erode(f, k, iterations=-grow)
            if blur > 0:
                f = cv2.GaussianBlur(f, (blur * 2 + 1, blur * 2 + 1), 0)
            if invert:
                f = 1.0 - f
            out[i].copy_(torch.from_numpy(f))
        if out_n > src.shape[0]:
            out[src.shape[0] :] = out[src.shape[0] - 1]
        return out

    cases = [
        (80, 60, 8, 0.5, 5, 4, False),
        (0, 0, 4, 0.5, -3, 6, True),
        (0, 0, 0, 0.5, 0, 0, True),
        (32, 32, 0, 0.5, 2, 40, False),  # blur >= min(H, W) CPU fallback
    ]
    for tw, th, tf, thresh, grow, blur, invert in cases:
        expected = ref_impl(x, tw, th, tf, thresh, grow, blur, invert)
        got_default = prep_mask_single_channel(
            x, target_width=tw, target_height=th, target_frames=tf,
            threshold=thresh, grow=grow, blur=blur, invert=invert,
        )
        assert torch.allclose(got_default, expected, atol=1e-4)

        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        got_cpu = prep_mask_single_channel(
            x, target_width=tw, target_height=th, target_frames=tf,
            threshold=thresh, grow=grow, blur=blur, invert=invert,
        )
        assert torch.allclose(got_cpu, expected, atol=1e-5)
        monkeypatch.undo()


def test_mask_nodes_update_progress_bars(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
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
    msk = torch.zeros(10, 32, 48)
    prep_mask_single_channel(msk, grow=2, blur=1)
    render_mask_preview_video(msk, str(tmp_path / "m.mp4"), 24.0, chunk_size=4)
    assert len(bars) == 2
    assert bars[0].updates[-1] == (10, 10)
    assert bars[1].updates == [(4, 10), (8, 10), (10, 10)]


def test_prep_mask_cpu_cancels_mid_execution(monkeypatch: pytest.MonkeyPatch):
    import comfy.model_management as mm
    import mask_nodes

    class _FakeInterrupt(BaseException):
        pass

    monkeypatch.setattr(mask_nodes.torch.cuda, "is_available", lambda: False)
    calls = 0

    def _interrupt_after_two():
        nonlocal calls
        calls += 1
        if calls >= 3:
            raise _FakeInterrupt()

    monkeypatch.setattr(mm, "throw_exception_if_processing_interrupted", _interrupt_after_two)

    with pytest.raises(_FakeInterrupt):
        prep_mask_single_channel(torch.zeros(20, 32, 32), grow=2, blur=1)


def test_render_mask_preview_cancels_mid_stream_and_cleans_mp4(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import comfy.model_management as mm
    import mask_nodes

    class _FakeInterrupt(BaseException):
        pass

    procs = []
    real_popen = mask_nodes.subprocess.Popen

    def _spy_popen(*args, **kwargs):
        p = real_popen(*args, **kwargs)
        procs.append(p)
        return p

    monkeypatch.setattr(mask_nodes.subprocess, "Popen", _spy_popen)
    calls = 0

    def _interrupt_second_chunk():
        nonlocal calls
        calls += 1
        if calls >= 3:
            raise _FakeInterrupt()

    monkeypatch.setattr(mm, "throw_exception_if_processing_interrupted", _interrupt_second_chunk)
    out_mp4 = tmp_path / "cancelled_preview.mp4"

    with pytest.raises(_FakeInterrupt):
        render_mask_preview_video(torch.zeros(10, 32, 48), str(out_mp4), 24.0, chunk_size=2)

    assert len(procs) == 1
    assert procs[0].poll() is not None
    assert not out_mp4.exists()




def test_prep_mask_temporal_max_fills_single_frame_dropout():
    msk = torch.zeros((5, 32, 32), dtype=torch.float32)
    msk[:, 14:16, 4:28] = 1.0  # thin 2px strap
    msk[2] = 0.0  # 1-frame flicker dropout

    without_tmax = prep_mask_single_channel(msk, grow=0, blur=0, temporal_max=0)
    with_tmax = prep_mask_single_channel(msk, grow=0, blur=0, temporal_max=3)

    assert float(without_tmax[2].sum()) == 0.0
    assert torch.equal(with_tmax[2], with_tmax[1])
    assert float(with_tmax[2, 14:16, 4:28].mean()) == 1.0


def test_prep_mask_extra_mask_union_and_resize():
    base = torch.zeros((3, 32, 32), dtype=torch.float32)
    base[:, 4:10, 4:10] = 1.0
    extra = torch.zeros((3, 16, 16), dtype=torch.float32)
    extra[:, 10:14, 10:14] = 1.0

    out = MaskPrepFast.execute(
        mask=base,
        grow=0,
        blur=0,
        post_subtract_grow=0, post_subtract_blur=0, subtract_after=True,
        threshold=0.5,
        extra_mask=extra,
        temporal_max=0,
    )[0]
    assert out.shape == (3, 32, 32)
    assert float(out[:, 4:10, 4:10].mean()) == 1.0
    assert float(out[:, 22:26, 22:26].mean()) == 1.0


def test_render_mask_preview_saves_mp4_and_png_metadata(tmp_path: Path):
    import json
    import subprocess
    from PIL import Image
    from _ffmpeg import find_ffprobe

    msk = torch.zeros((4, 32, 48), dtype=torch.float32)
    msk[:, 8:24, 12:36] = 1.0
    vid = torch.full((4, 32, 48, 3), 0.3, dtype=torch.float32)
    prompt = {"1": {"class_type": "MaskVideoPreviewFast"}}
    extra = {"workflow": {"nodes": [{"id": 1}]}}

    out_mp4 = tmp_path / "meta_overlay.mp4"
    render_mask_preview_video(
        msk,
        str(out_mp4),
        24.0,
        video=vid,
        prompt=prompt,
        extra_pnginfo=extra,
        save_metadata=True,
    )
    png_path = tmp_path / "meta_overlay.png"
    assert png_path.is_file()
    with Image.open(png_path) as im:
        assert json.loads(im.info["prompt"]) == prompt
        assert json.loads(im.info["workflow"]) == extra["workflow"]

    raw = subprocess.check_output(
        [find_ffprobe(), "-v", "error", "-show_format", "-of", "json", str(out_mp4)],
        text=True,
    )
    tags = json.loads(raw)["format"].get("tags", {})
    assert "prompt" in tags or "comment" in tags

    # Also verify save_metadata=False skips PNG and tags
    out_nometa = tmp_path / "no_meta.mp4"
    render_mask_preview_video(
        msk,
        str(out_nometa),
        24.0,
        video=None,
        prompt=prompt,
        extra_pnginfo=extra,
        save_metadata=False,
    )
    assert not (tmp_path / "no_meta.png").exists()


def test_prep_mask_subtract_twice_and_post_grow():
    # Clothing block on left; protected skin block right next to it (within grow=8).
    cloth = torch.zeros((1, 48, 48), dtype=torch.float32)
    cloth[:, 16:32, 8:24] = 1.0
    skin = torch.zeros((1, 48, 48), dtype=torch.float32)
    skin[:, 16:32, 24:36] = 1.0

    # subtract_before=True, subtract_after=True, post_subtract_grow=0 -> skin strictly 0
    out_clean = prep_mask_single_channel(
        cloth, grow=8, blur=0, skin_mask=skin, subtract_before=True, subtract_after=True, post_subtract_grow=0
    )
    assert out_clean[0, 24, 16].item() == 1.0
    assert out_clean[0, 24, 24].item() == 0.0
    assert out_clean[0, 24, 28].item() == 0.0

    # subtract_after=False -> grow spills into skin edge at x=24
    out_no_after = prep_mask_single_channel(
        cloth, grow=8, blur=0, skin_mask=skin, subtract_before=True, subtract_after=False, post_subtract_grow=0
    )
    assert out_no_after[0, 24, 24].item() == 1.0

    # post_subtract_grow=3 -> expands 3 px into subtracted skin seam, not 8 px
    out_post = prep_mask_single_channel(
        cloth, grow=8, blur=0, skin_mask=skin, subtract_before=True, subtract_after=True, post_subtract_grow=3
    )
    assert out_post[0, 24, 25].item() == 1.0
    assert out_post[0, 24, 30].item() == 0.0

    # post_subtract_grow=3 + post_subtract_blur=2 -> feathers edge beyond hard dilate
    out_post_blur = prep_mask_single_channel(
        cloth,
        grow=8,
        blur=0,
        skin_mask=skin,
        subtract_before=True,
        subtract_after=True,
        post_subtract_grow=3,
        post_subtract_blur=2,
    )
    assert 0.0 < out_post_blur[0, 24, 27].item() < 1.0

    # post_subtract_blur only (grow=0) must still run (not zero-copy no-op)
    src_hard = torch.zeros((2, 32, 32), dtype=torch.float32)
    src_hard[:, 12:20, 12:20] = 1.0
    out_blur_only = prep_mask_single_channel(
        src_hard, grow=0, blur=0, post_subtract_grow=0, post_subtract_blur=2
    )
    assert out_blur_only is not src_hard
    assert 0.0 < out_blur_only[0, 16, 11].item() < 1.0


def test_prep_mask_extra_overrides_skin_respects_moved_and_protect():
    cloth = torch.zeros((1, 32, 32), dtype=torch.float32)
    fashn = torch.zeros((1, 32, 32), dtype=torch.float32)
    fashn[:, 4:20, 4:20] = 1.0  # covers 3 sub-regions below

    raw_skin = torch.zeros((1, 32, 32), dtype=torch.float32)
    raw_skin[:, 4:10, 4:10] = 1.0  # hair-loop sliver: overridden by fashn -> INPAINT

    moved = torch.zeros((1, 32, 32), dtype=torch.float32)
    moved[:, 12:18, 4:10] = 1.0  # Exp 1a floating earring: stays PROTECTED even if fashn overlaps

    rf_acc = torch.zeros((1, 32, 32), dtype=torch.float32)
    rf_acc[:, 12:18, 12:18] = 1.0  # RF-DETR accessory: stays PROTECTED

    skin_combined = torch.maximum(raw_skin, moved)
    out = prep_mask_single_channel(
        cloth,
        grow=0,
        blur=0,
        extra_mask=fashn,
        skin_mask=skin_combined,
        apparel_moved_mask=moved,
        protect_mask=rf_acc,
        extra_overrides_skin=True,
        subtract_before=True,
        subtract_after=True,
        post_subtract_grow=0,
    )
    assert out[0, 6, 6].item() == 1.0    # raw_skin overridden by fashn
    assert out[0, 14, 6].item() == 0.0   # moved stays locked
    assert out[0, 14, 14].item() == 0.0  # rf_acc stays locked
    assert out[0, 6, 14].item() == 1.0   # pure fashn cloth kept


def test_prep_mask_post_grow_inside_inference_mode_multiframe():
    cloth = torch.zeros((4, 32, 32), dtype=torch.float32)
    cloth[:, 12:20, 12:20] = 1.0
    skin = torch.zeros((4, 32, 32), dtype=torch.float32)
    skin[:, 12:20, 20:28] = 1.0
    with torch.inference_mode():
        out = prep_mask_single_channel(
            cloth, grow=4, blur=2, skin_mask=skin, subtract_before=True, subtract_after=True, post_subtract_grow=3
        )
    assert out.shape == (4, 32, 32)
    assert out[0, 16, 16].item() == 1.0
    assert out[0, 16, 21].item() > 0.0


def test_temporal_max_ring_buffer_matches_reference():
    from mask_nodes import _apply_temporal_max

    gen = torch.Generator().manual_seed(42)
    for n in (1, 2, 5, 11, 20):
        base = torch.rand((n, 16, 16), generator=gen, dtype=torch.float32)
        for w in (1, 3, 5, 7):
            ref = _apply_temporal_max(base, w, inplace=False)
            got = _apply_temporal_max(base.clone(), w, inplace=True)
            assert torch.equal(ref, got), f"mismatch for n={n}, w={w}"


def test_prep_mask_noop_passthrough_zero_copy():
    src = torch.rand((4, 16, 16), dtype=torch.float32)
    out = prep_mask_single_channel(
        src,
        grow=0,
        blur=0,
        invert=False,
        temporal_max=0,
        post_subtract_grow=0,
        post_subtract_blur=0,
    )
    assert out is src


def test_prep_mask_chunked_union_and_protect_crosses_chunk_boundary():
    # n=20 spans two 16-frame chunks.
    cloth = torch.zeros((20, 16, 16), dtype=torch.float32)
    fashn = torch.zeros((20, 16, 16), dtype=torch.float32)
    skin = torch.zeros((20, 16, 16), dtype=torch.float32)
    moved = torch.zeros((20, 16, 16), dtype=torch.float32)
    rf = torch.zeros((20, 16, 16), dtype=torch.float32)

    fashn[:, 0:8, 0:8] = 1.0
    skin[:, 0:4, 0:4] = 1.0    # overridden by fashn
    moved[:, 4:8, 0:4] = 1.0   # stays protected
    skin[:, 4:8, 0:4] = 1.0
    rf[:, 0:4, 4:8] = 1.0      # stays protected

    out = prep_mask_single_channel(
        cloth,
        grow=0,
        blur=0,
        extra_mask=fashn,
        skin_mask=skin,
        apparel_moved_mask=moved,
        protect_mask=rf,
        extra_overrides_skin=True,
        subtract_before=True,
        subtract_after=True,
        post_subtract_grow=0,
    )
    for fi in (0, 15, 16, 19):
        assert out[fi, 2, 2].item() == 1.0
        assert out[fi, 6, 2].item() == 0.0
        assert out[fi, 2, 6].item() == 0.0
        assert out[fi, 6, 6].item() == 1.0


def test_prep_mask_chunked_tmax_matches_ref_and_avoids_full_clone(monkeypatch: pytest.MonkeyPatch):
    from mask_nodes import _apply_temporal_max

    torch.manual_seed(11)
    n = 72  # exceeds max CUDA chunk (64) and CPU chunk (16)
    src = (torch.rand((n, 16, 20), dtype=torch.float32) > 0.85).float()
    extra = (torch.rand((n, 16, 20), dtype=torch.float32) > 0.90).float()
    skin = (torch.rand((n, 16, 20), dtype=torch.float32) > 0.88).float()

    ref = torch.maximum(src, extra)
    ref.masked_fill_(skin > 0.5, 0.0)
    ref = _apply_temporal_max(ref, 5, inplace=False)
    ref_out = prep_mask_single_channel(ref, target_width=40, target_height=32, grow=0, blur=0, temporal_max=0)
    p_up = (
        torch.nn.functional.interpolate(
            (skin > 0.5).float().unsqueeze(1), size=(32, 40), mode="bilinear", align_corners=False
        ).squeeze(1)
        > 0.5
    )
    ref_out.masked_fill_(p_up, 0.0)

    clone_sizes: list[tuple[int, ...]] = []
    real_clone = torch.Tensor.clone

    def _spy_clone(self, *args, **kwargs):
        clone_sizes.append(tuple(self.shape))
        return real_clone(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "clone", _spy_clone)
    got = prep_mask_single_channel(
        src,
        target_width=40,
        target_height=32,
        grow=0,
        blur=0,
        extra_mask=extra,
        skin_mask=skin,
        temporal_max=5,
        subtract_before=True,
        subtract_after=True,
    )
    assert torch.equal(got, ref_out)
    assert not any(s[0] == n for s in clone_sizes if len(s) == 3), f"Unexpected full clone: {clone_sizes}"

    # Verify CPU 16-frame chunk path too.
    clone_sizes.clear()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    got_cpu = prep_mask_single_channel(
        src,
        target_width=40,
        target_height=32,
        grow=0,
        blur=0,
        extra_mask=extra,
        skin_mask=skin,
        temporal_max=5,
        subtract_before=True,
        subtract_after=True,
    )
    assert torch.equal(got_cpu, ref_out)
    assert not any(s[0] > 20 for s in clone_sizes if len(s) == 3), f"Unexpected large CPU clone: {clone_sizes}"


def test_render_mask_preview_source_video_path_and_no_input_mutation(sample_mp4: Path, tmp_path: Path):
    msk = torch.zeros((8, 48, 64), dtype=torch.float32)
    msk[:, 12:36, 16:48] = 0.5
    msk_before = msk.clone()

    p_raw = tmp_path / "raw_nomut.mp4"
    render_mask_preview_video(msk, str(p_raw), 24.0, video=None, save_metadata=False)
    assert torch.equal(msk, msk_before)

    p_path = tmp_path / "overlay_from_path.mp4"
    res = MaskVideoPreviewFast.execute(
        mask=msk,
        fps=24.0,
        filename_prefix="path_prev",
        save_output=True,
        active_frames=8,
        save_metadata=False,
        source_video_path=str(sample_mp4),
        skip_first_frames=0,
    )
    probed = probe_video(res[0])
    # Matches probed source_video_path display size (128x96), not smaller mask shape (64x48)
    assert (probed["width"], probed["height"]) == (128, 96)
    assert probed["nb_frames"] == 8


def test_render_mask_preview_min_dim_and_frame_stride(sample_mp4: Path, tmp_path: Path):
    from _ffmpeg import video_encoder_args
    from mask_nodes import _compute_preview_size

    assert _compute_preview_size(1920, 1080, 768) == (1364, 768)
    assert _compute_preview_size(1080, 1920, 768) == (768, 1364)
    assert _compute_preview_size(1080, 1080, 768) == (768, 768)
    assert _compute_preview_size(1440, 1080, 768) == (1024, 768)
    assert _compute_preview_size(640, 480, 768) == (640, 480)

    _, enc_x264 = video_encoder_args("h264-8bit", 23, 64, 64, use_gpu=False, fast_preview=True)
    assert "ultrafast" in enc_x264
    assert "zerolatency" in enc_x264

    msk = torch.zeros((8, 48, 64), dtype=torch.float32)
    msk[:, 12:36, 16:48] = 0.5
    out = tmp_path / "preview_scaled_strided.mp4"
    render_mask_preview_video(
        msk,
        str(out),
        24.0,
        source_video_path=str(sample_mp4),
        skip_first_frames=0,
        min_dim=24,
        frame_stride=2,
        use_gpu_codec=False,
        save_metadata=False,
    )
    probed = probe_video(str(out))
    assert (probed["width"], probed["height"]) == (32, 24)
    assert probed["nb_frames"] == 4
    assert abs(probed["fps"] - 12.0) < 0.5


def test_maskprep_defaults_visibility_and_tooltips():
    from comfy_api.latest import io

    schema = MaskPrepFast.define_schema()
    inputs = {i.id: i for i in schema.inputs}

    expected = {"grow": 42, "blur": 21, "temporal_max": 5, "post_subtract_grow": 16, "post_subtract_blur": 16, "gate_grow": 12, "gate_blur": 24}
    for name in expected:
        assert inputs[name].default == expected[name], f"{name} default should be {expected[name]}"
    assert inputs["subtract_after"].default is False
    assert inputs["skip_mask_tensor"].default is False
    assert inputs["save_mask_path"].default is True
    assert io.Hidden.unique_id in (schema.hidden or [])

    visible_widgets = {
        "grow", "blur", "temporal_max", "subtract_before", "subtract_after",
        "post_subtract_grow", "post_subtract_blur",
    }
    for name in visible_widgets:
        assert not getattr(inputs[name], "advanced", False), f"{name} must stay visible"

    advanced_widgets = {
        "gate_grow", "gate_blur", "post_temporal_smooth",
        "threshold", "invert", "target_width", "target_height", "target_frames",
        "extra_overrides_skin", "save_mask_path", "skip_mask_tensor",
    }
    for name in advanced_widgets:
        assert getattr(inputs[name], "advanced", False) is True, f"{name} must be advanced"

    for item in [*schema.inputs, *schema.outputs]:
        tt = getattr(item, "tooltip", "") or ""
        assert "Exp 1a" not in tt
        assert "post0 -> sub -> post_grow" not in tt


def test_maskprep_rmk_fingerprint_regenerates_when_deleted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from types import SimpleNamespace
    import folder_paths
    import mask_nodes

    monkeypatch.setattr(folder_paths, "get_temp_directory", lambda: str(tmp_path))
    monkeypatch.setattr(mask_nodes, "_MASK_FILE_STATE", {})
    monkeypatch.setattr(MaskPrepFast, "hidden", SimpleNamespace(unique_id="9916"))

    assert MaskPrepFast.fingerprint_inputs(save_mask_path=False) == 0

    g1 = MaskPrepFast.fingerprint_inputs(save_mask_path=True)
    assert g1 == 1

    msk = torch.ones((2, 8, 8), dtype=torch.float32)
    _, path1 = MaskPrepFast.execute(mask=msk, save_mask_path=True)
    assert os.path.isfile(path1)
    assert MaskPrepFast.fingerprint_inputs(save_mask_path=True) == g1  # live file stays cached

    # Deleting .rmk externally must bump generation counter exactly once
    os.unlink(path1)
    g2 = MaskPrepFast.fingerprint_inputs(save_mask_path=True)
    assert g2 == g1 + 1

    _, path2 = MaskPrepFast.execute(mask=msk, save_mask_path=True)
    assert os.path.isfile(path2)
    assert path2 != path1
    assert MaskPrepFast.fingerprint_inputs(save_mask_path=True) == g2  # stable again

    # Re-executing with new params creates fresh .rmk and unlinks superseded .rmk
    _, path3 = MaskPrepFast.execute(mask=msk, grow=1, save_mask_path=True)
    assert os.path.isfile(path3)
    assert not os.path.exists(path2)

    # Truncating .rmk past header size (>= 16 bytes, < full payload) still busts fingerprint
    with open(path3, "r+b") as f:
        f.truncate(20)
    g3 = MaskPrepFast.fingerprint_inputs(save_mask_path=True)
    assert g3 == g2 + 1

    # Missing unique_id must not collide in _MASK_FILE_STATE or unlink another anonymous run's .rmk
    monkeypatch.setattr(MaskPrepFast, "hidden", SimpleNamespace(unique_id=None))
    assert MaskPrepFast.fingerprint_inputs(save_mask_path=True) == 0
    _, anon1 = MaskPrepFast.execute(mask=msk, save_mask_path=True)
    _, anon2 = MaskPrepFast.execute(mask=msk, grow=1, save_mask_path=True)
    assert os.path.isfile(anon1) and os.path.isfile(anon2)
    assert "_default" not in mask_nodes._MASK_FILE_STATE


def test_maskprep_keeps_cached_rmk_alive_while_output_tensor_held(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Simulate ComfyUI RAMPressureCache holding outputs for inputs A while running inputs B."""
    import gc
    from types import SimpleNamespace
    import folder_paths
    import mask_nodes

    monkeypatch.setattr(folder_paths, "get_temp_directory", lambda: str(tmp_path))
    monkeypatch.setattr(mask_nodes, "_MASK_FILE_STATE", {})
    monkeypatch.setattr(mask_nodes, "_LIVE_RMK_FILES", {})
    monkeypatch.setattr(MaskPrepFast, "hidden", SimpleNamespace(unique_id="9916"))

    msk = torch.ones((2, 8, 8), dtype=torch.float32)

    # Cache holds (out_a, path_a) for inputs A
    out_a, path_a = MaskPrepFast.execute(mask=msk, grow=0, save_mask_path=True, skip_mask_tensor=True)
    assert os.path.isfile(path_a)

    # User tweaks widget to inputs B; cache holds (out_b, path_b) alongside A
    out_b, path_b = MaskPrepFast.execute(mask=msk, grow=2, save_mask_path=True, skip_mask_tensor=True)
    assert os.path.isfile(path_b)
    # Reverting to A hits cached path_a â€” it must still exist while out_a is alive
    assert os.path.isfile(path_a)

    # When cache evicts A (out_a drops), path_a is unlinked automatically
    del out_a
    gc.collect()
    assert not os.path.exists(path_a)
    assert os.path.isfile(path_b)

    del out_b
    gc.collect()
    assert not os.path.exists(path_b)


def test_maskprep_rmk_byte_cap_evicts_oldest_still_held(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Cap live .rmk bytes per node so repeated tweaks with tiny stubs cannot fill disk."""
    from types import SimpleNamespace
    import folder_paths
    import mask_nodes

    monkeypatch.setattr(folder_paths, "get_temp_directory", lambda: str(tmp_path))
    monkeypatch.setattr(mask_nodes, "_MASK_FILE_STATE", {})
    monkeypatch.setattr(mask_nodes, "_LIVE_RMK_FILES", {})
    # Each 2x8x8 RMK1 file is 16 + 128 = 144 bytes; cap at 300 bytes -> keep at most 2.
    monkeypatch.setattr(mask_nodes, "_MAX_LIVE_RMK_BYTES", 300)
    monkeypatch.setattr(MaskPrepFast, "hidden", SimpleNamespace(unique_id="9916"))

    msk = torch.ones((2, 8, 8), dtype=torch.float32)
    held = [
        MaskPrepFast.execute(mask=msk, grow=g, save_mask_path=True, skip_mask_tensor=True)
        for g in (0, 1, 2)
    ]
    assert not os.path.exists(held[0][1])
    assert os.path.isfile(held[1][1])
    assert os.path.isfile(held[2][1])
    del held


def test_mask_preview_defaults_and_visibility():
    schema = MaskVideoPreviewFast.define_schema()
    inputs = {i.id: i for i in schema.inputs}

    assert inputs["min_dim"].default == 512
    assert inputs["use_gpu_codec"].default is False

    visible = {"mask", "mask_path", "video", "source_video_path", "fps", "filename_prefix", "save_output", "color"}
    assert {k for k, v in inputs.items() if not getattr(v, "advanced", False)} == visible
    assert all(getattr(inputs[k], "advanced", False) is True for k in inputs if k not in visible)


def test_maskprep_skip_mask_tensor_and_preview_rmk_streaming(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from types import SimpleNamespace
    import folder_paths
    import mask_nodes
    from _ffmpeg import is_mask_stub, probe_video
    from mask_nodes import RawMaskReader

    monkeypatch.setattr(folder_paths, "get_temp_directory", lambda: str(tmp_path))
    monkeypatch.setattr(mask_nodes, "_MASK_FILE_STATE", {})
    monkeypatch.setattr(MaskPrepFast, "hidden", SimpleNamespace(unique_id="9916"))

    src = torch.zeros((6, 32, 32), dtype=torch.float32)
    src[:, 8:24, 8:24] = 1.0

    # save_mask_path=False ignores skip_mask_tensor so downstream never loses its mask
    full_m, empty_p = MaskPrepFast.execute(mask=src, save_mask_path=False, skip_mask_tensor=True)
    assert full_m.shape == (6, 32, 32)
    assert empty_p == ""

    # Full path reference vs skip_mask_tensor=True stub + .rmk parity (separate ids so ref_p is not unlinked)
    monkeypatch.setattr(MaskPrepFast, "hidden", SimpleNamespace(unique_id="9916_ref"))
    ref_m, ref_p = MaskPrepFast.execute(mask=src, grow=2, blur=1, target_frames=10, save_mask_path=True, skip_mask_tensor=False)
    monkeypatch.setattr(MaskPrepFast, "hidden", SimpleNamespace(unique_id="9916_str"))
    stub_m, stream_p = MaskPrepFast.execute(mask=src, grow=2, blur=1, target_frames=10, save_mask_path=True, skip_mask_tensor=True)
    assert is_mask_stub(stub_m)
    assert stub_m.shape == (1, 1, 1)
    assert os.path.isfile(stream_p)

    r_ref = RawMaskReader(ref_p)
    r_str = RawMaskReader(stream_p)
    try:
        assert (r_str.frames, r_str.height, r_str.width) == (10, 32, 32)
        assert torch.allclose(r_str.read_chunk(10), r_ref.read_chunk(10), atol=1e-6)
    finally:
        r_ref.close()
        r_str.close()

    # MaskVideoPreviewFast streams directly from .rmk with stub mask (and stride=2)
    pv_out = MaskVideoPreviewFast.execute(
        mask=stub_m,
        mask_path=stream_p,
        fps=24.0,
        filename_prefix="rmk_pv",
        min_dim=0,
        frame_stride=2,
        save_metadata=False,
    )[0]
    assert os.path.isfile(pv_out)
    info = probe_video(pv_out)
    assert (info["width"], info["height"]) == (32, 32)
    assert info["nb_frames"] == 5

    # Missing mask_path with stub mask raises FileNotFoundError
    with pytest.raises(FileNotFoundError):
        MaskVideoPreviewFast.execute(mask=stub_m, mask_path=str(tmp_path / "missing.rmk"), fps=24.0, save_metadata=False)


def test_compute_preview_size_always_even_and_renders_odd_mask(tmp_path: Path):
    from mask_nodes import _compute_preview_size

    assert _compute_preview_size(735, 1311, 0) == (734, 1310)
    assert _compute_preview_size(383, 383, 512) == (382, 382)
    assert _compute_preview_size(1, 1, 0) == (2, 2)

    odd_mask = torch.zeros((3, 63, 75), dtype=torch.float32)
    odd_mask[:, 10:40, 10:50] = 1.0
    out_mp4 = tmp_path / "odd_preview.mp4"
    render_mask_preview_video(odd_mask, str(out_mp4), 24.0, min_dim=0, use_gpu_codec=False, save_metadata=False)
    assert out_mp4.is_file() and out_mp4.stat().st_size > 0


def test_mask_preview_probes_source_video_aspect(tmp_path: Path, rotated_mp4: Path, monkeypatch: pytest.MonkeyPatch):
    import folder_paths
    import mask_nodes
    from _ffmpeg import probe_video

    probe_calls = {"n": 0}
    real_probe = mask_nodes.probe_video

    def _spy_probe(path):
        probe_calls["n"] += 1
        return real_probe(path)

    monkeypatch.setattr(mask_nodes, "probe_video", _spy_probe)
    monkeypatch.setattr(folder_paths, "get_temp_directory", lambda: str(tmp_path))
    square_mask = torch.ones((4, 64, 64), dtype=torch.float32)
    res = MaskVideoPreviewFast.execute(
        mask=square_mask,
        source_video_path=str(rotated_mp4),
        fps=24.0,
        min_dim=0,
        use_gpu_codec=False,
        save_metadata=False,
    )
    assert probe_calls["n"] == 1
    info = res.ui.as_dict()["images"][0]
    out_mp4 = tmp_path / info["subfolder"] / info["filename"] if info["subfolder"] else tmp_path / info["filename"]
    probed = probe_video(str(out_mp4))
    assert (probed["width"], probed["height"]) == (64, 128)


def test_raw_mask_reader_validates_size_and_dims_in_init(tmp_path: Path):
    from mask_nodes import RawMaskReader, _RAW_MASK_HEADER, _RAW_MASK_MAGIC

    trunc = tmp_path / "trunc.rmk"
    trunc.write_bytes(_RAW_MASK_HEADER.pack(_RAW_MASK_MAGIC, 4, 8, 8) + b"\x00" * 10)
    with pytest.raises(ValueError, match="expected"):
        RawMaskReader(str(trunc))

    zero_dim = tmp_path / "zero.rmk"
    zero_dim.write_bytes(_RAW_MASK_HEADER.pack(_RAW_MASK_MAGIC, 0, 8, 8))
    with pytest.raises(ValueError, match="header="):
        RawMaskReader(str(zero_dim))


def test_mask_nodes_use_comfy_get_torch_device(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    import comfy.model_management as mm
    import mask_nodes

    seen: list[str] = []
    monkeypatch.setattr(mm, "get_torch_device", lambda: seen.append("get") or torch.device("cpu"))
    render_mask_preview_video(
        torch.zeros((2, 16, 16)),
        str(tmp_path / "dev.mp4"),
        24.0,
        use_gpu_codec=False,
        save_metadata=False,
    )
    assert "get" in seen


def test_make_gaussian_1d_is_cached():
    import mask_nodes

    mask_nodes._make_gaussian_1d_cached.cache_clear()
    g1 = mask_nodes._make_gaussian_1d(4, torch.device("cpu"))
    g2 = mask_nodes._make_gaussian_1d(4, torch.device("cpu"))
    assert g1[0] is g2[0] and g1[1] is g2[1]
    assert mask_nodes._make_gaussian_1d_cached.cache_info().hits >= 1


def test_render_mask_preview_video_uses_gpu_yuv_pipe_and_metadata_png(tmp_path, monkeypatch):
    import mask_nodes

    yuv_calls = {"n": 0}
    real_yuv = mask_nodes.rgb_to_yuv_bytes

    def _spy_yuv(rgb, fmt):
        yuv_calls["n"] += 1
        assert fmt == "yuv420p"
        return real_yuv(rgb, fmt)

    monkeypatch.setattr(mask_nodes, "rgb_to_yuv_bytes", _spy_yuv)
    out = tmp_path / "preview_yuv.mp4"
    video = torch.full((4, 32, 48, 3), 0.25, dtype=torch.float32)
    mask = torch.zeros((4, 32, 48), dtype=torch.float32)
    mask[:, 8:24, 12:36] = 1.0
    mask_nodes.render_mask_preview_video(
        mask=mask,
        out_path=str(out),
        fps=24.0,
        video=video,
        color="8, 143, 143",
        crf=23,
        prompt={"1": {}},
        save_metadata=True,
        use_gpu_codec=False,
    )
    assert yuv_calls["n"] == 1
    assert out.is_file() and out.stat().st_size > 0
    assert (tmp_path / "preview_yuv.png").is_file()

    # Sidecar PNG write failure must not delete the rendered preview MP4.
    monkeypatch.setattr(mask_nodes, "write_metadata_png", lambda *a, **kw: (_ for _ in ()).throw(OSError("disk full")))
    out2 = tmp_path / "preview_png_fail.mp4"
    mask_nodes.render_mask_preview_video(
        mask=mask,
        out_path=str(out2),
        fps=24.0,
        video=video,
        prompt={"1": {}},
        save_metadata=True,
        use_gpu_codec=False,
    )
    assert out2.is_file() and out2.stat().st_size > 0


def test_maskprep_qa_anomaly_telemetry(monkeypatch: pytest.MonkeyPatch, caplog):
    import logging
    import mask_nodes

    assert mask_nodes._format_frame_ranges([]) == ""
    assert mask_nodes._format_frame_ranges([73]) == "f73"
    assert mask_nodes._format_frame_ranges([1, 2, 3, 7, 9, 10]) == "f1-3, f7, f9-10"

    # Clean run (both GPU and CPU paths): info pill, no detail, no warning
    clean = torch.zeros((6, 32, 32), dtype=torch.float32)
    clean[:, 8:24, 8:24] = 1.0  # 25% coverage every frame
    with caplog.at_level(logging.WARNING, logger=mask_nodes.logger.name):
        res_clean = MaskPrepFast.execute(mask=clean, save_mask_path=False, grow=0, blur=0, post_subtract_grow=0, post_subtract_blur=0, temporal_max=0, subtract_after=True,)
    st_clean = res_clean.ui["minimax_status"][0]
    assert st_clean["tone"] == "info"
    assert "masked" in st_clean["text"]
    assert "detail" not in st_clean
    assert caplog.text == ""

    # Empty range + sharp jump (GPU path, zero-copy noop too)
    bad = clean.clone()
    bad[2:5] = 0.0  # f2-4 empty + jump f2 (-25%), f5 (+25%)
    with caplog.at_level(logging.WARNING, logger=mask_nodes.logger.name):
        res_bad = MaskPrepFast.execute(mask=bad, save_mask_path=False, grow=0, blur=0, post_subtract_grow=0, post_subtract_blur=0, temporal_max=0, subtract_after=True)
    st_bad = res_bad.ui["minimax_status"][0]
    assert st_bad["tone"] == "warn"
    assert "QA alerts" in st_bad["text"]
    assert "empty: f2-4 (3f)" in st_bad["detail"]
    assert "jump: f2 (-25%), f5 (+25%)" in st_bad["detail"]
    assert "QA alert:" in caplog.text

    # Non-noop GPU path (grow=1) populates _cov_out and _pct_out without rmk_file
    cov_gpu: list[float] = []
    pct_gpu: list[float] = []
    mask_nodes.prep_mask_single_channel(bad, grow=1, _pct_out=pct_gpu, _cov_out=cov_gpu)
    assert len(cov_gpu) == 6
    assert cov_gpu[2] == 0.0 and cov_gpu[3] == 0.0 and cov_gpu[4] == 0.0
    assert cov_gpu[0] > 0.25
    assert pct_gpu and abs(pct_gpu[0] - sum(cov_gpu) / len(cov_gpu) * 100.0) < 1e-4

    # Single empty range keeps compact pill <= 28 chars (CPU path)
    caplog.clear()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    ramp = torch.zeros((6, 10, 10), dtype=torch.float32)
    ramp[0, :2, :] = 1.0  # 0.20
    ramp[1, :1, :] = 1.0  # 0.10
    ramp[2:] = 0.0        # empty f2-5, max step 0.10 < 0.25
    res_empty = MaskPrepFast.execute(mask=ramp, invert=False, save_mask_path=False, grow=0, blur=0, post_subtract_grow=0, post_subtract_blur=0, temporal_max=0, subtract_after=True)
    st_empty = res_empty.ui["minimax_status"][0]
    assert st_empty["tone"] == "warn"
    assert st_empty["text"] == "5% \u2022 empty f2-5"
    assert len(st_empty["text"]) <= 28
    assert st_empty["detail"] == "empty: f2-5 (4f)"

    # Full-frame spike (> 0.95)
    full_spike = torch.zeros((5, 10, 10), dtype=torch.float32)
    full_spike[:, :2, :] = 1.0  # 0.20
    full_spike[2] = 1.0         # 1.00 -> full + jump
    res_full = MaskPrepFast.execute(mask=full_spike, save_mask_path=False, grow=0, blur=0, post_subtract_grow=0, post_subtract_blur=0, temporal_max=0, subtract_after=True, post_temporal_smooth=0)
    st_full = res_full.ui["minimax_status"][0]
    assert st_full["tone"] == "warn"
    assert "full: f2 (1f)" in st_full["detail"]

    # Existing EMPTY 0% and FULL 100% pill text preserved
    res_all_empty = MaskPrepFast.execute(mask=torch.zeros((4, 8, 8)), save_mask_path=False, grow=0, blur=0, post_subtract_grow=0, post_subtract_blur=0, temporal_max=0, subtract_after=True)
    assert res_all_empty.ui["minimax_status"][0]["text"].startswith("EMPTY 0%")
    assert res_all_empty.ui["minimax_status"][0]["tone"] == "warn"
    res_all_full = MaskPrepFast.execute(mask=torch.ones((4, 8, 8)), save_mask_path=False, grow=0, blur=0, post_subtract_grow=0, post_subtract_blur=0, temporal_max=0, subtract_after=True)
    assert res_all_full.ui["minimax_status"][0]["text"].startswith("FULL 100%")
    assert res_all_full.ui["minimax_status"][0]["tone"] == "warn"

    # CPU fallback with post-subtract modifies coverage before QA runs
    cov_cpu: list[float] = []
    cloth = torch.zeros((3, 16, 16), dtype=torch.float32)
    cloth[:, 0:8, 0:8] = 1.0  # 25%
    skin = torch.zeros((3, 16, 16), dtype=torch.float32)
    skin[1] = 1.0             # wipes frame 1 to 0%
    mask_nodes.prep_mask_single_channel(
        cloth, grow=1, blur=0, skin_mask=skin, subtract_before=False, subtract_after=True, _cov_out=cov_cpu
    )
    assert len(cov_cpu) == 3
    assert cov_cpu[1] == 0.0
    assert cov_cpu[0] > 0.25


def test_maskprep_exact_half_and_tail_pad_pct_qa_parity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import mask_nodes
    import comfy.model_management as mm

    # Exact 0.5 boundary: > 0.5 is False (0%), while round(0.5 * 255) == 128 > 127 used to report 100%!
    # Use target_frames=6 on src_n=4 with frame 3 = 1.0 so tail-pad (frames 4,5) = 1.0 (50% overall if padded).
    src = torch.full((4, 16, 16), 0.5, dtype=torch.float32)
    src[3] = 1.0

    # CPU path (skip_mask_tensor=False and True)
    orig_get_dev = mm.get_torch_device
    monkeypatch.setattr(mm, "get_torch_device", lambda: torch.device("cpu"))
    res_cpu = MaskPrepFast.execute(
        mask=src, target_frames=6, blur=1, save_mask_path=True, skip_mask_tensor=False
    )
    pct_cpu = res_cpu.ui["minimax_status"][0]["text"].split("%")[0]
    res_cpu_skip = MaskPrepFast.execute(
        mask=src, target_frames=6, blur=1, save_mask_path=True, skip_mask_tensor=True
    )
    pct_cpu_skip = res_cpu_skip.ui["minimax_status"][0]["text"].split("%")[0]
    assert pct_cpu == pct_cpu_skip

    # Direct exact 0.5 with threshold=0.4? Wait: with threshold=0.5, b=(f>0.5) is 0 for 0.5;
    # test exact 0.5 post-op via invert=False, blur=0, grow=0 on zero-copy AND CUDA/rmk without cov_out
    half = torch.full((2, 16, 16), 0.5, dtype=torch.float32)
    cov_zc: list[float] = []
    pct_zc: list[float] = []
    mask_nodes.prep_mask_single_channel(half, _cov_out=cov_zc, _pct_out=pct_zc)
    assert cov_zc == [0.0, 0.0]
    assert pct_zc == [0.0]

    # Verify _prep_mask_cuda (when CUDA is available) matches > 0.5 on exact 0.5 values with rmk_file
    monkeypatch.setattr(mm, "get_torch_device", orig_get_dev)
    if torch.cuda.is_available():
        rmk_p = tmp_path / "half.rmk"
        # Use target_width=32 to bypass zero-copy noop; half.shape=(2,16,16) stays 0.5 after bilinear resize!
        # Wait: threshold=0.4 gives 1.0 before blur; invert=False, threshold=0.5 gives 0.0.
        # Directly call _prep_mask_cuda with a 0.5 frame via gate_mask=0.5!
        ones = torch.ones((2, 16, 16), dtype=torch.float32)
        rmk_fh = open(rmk_p, "wb")
        try:
            pct_only = mask_nodes._prep_mask_cuda(
                ones, None, 2, 16, 16, 16, 16, 0.5, 0, 0, False,
                gate_ext=half, rmk_file=rmk_fh, cov_out=None,
            )
        finally:
            rmk_fh.close()
        assert pct_only == 0.0, f"Expected 0.0% at exact 0.5 boundary, got {pct_only}"

        cov_both: list[float] = []
        pct_both: list[float] = []
        mask_nodes.prep_mask_single_channel(
            ones, gate_mask=half, target_frames=4,
            _rmk_out_path=str(tmp_path / "half2.rmk"), skip_out_tensor=True,
            _cov_out=cov_both, _pct_out=pct_both,
        )
        assert cov_both == [0.0, 0.0, 0.0, 0.0]
        assert pct_both == [0.0]

    # Tail-padded CPU path: pct_out matches cov_out (including padded frames)
    cov_pad: list[float] = []
    pct_pad: list[float] = []
    monkeypatch.setattr(mm, "get_torch_device", lambda: torch.device("cpu"))
    mask_nodes.prep_mask_single_channel(
        src, target_frames=6, _rmk_out_path=str(tmp_path / "pad.rmk"),
        skip_out_tensor=True, _cov_out=cov_pad, _pct_out=pct_pad,
    )
    assert len(cov_pad) == 6
    assert pct_pad == [sum(cov_pad) / len(cov_pad) * 100.0]


def test_post_temporal_smooth_kills_blip_and_dropout_cpu_and_cuda(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import comfy.model_management as mm
    import mask_nodes

    # 5 frames: f2 has a 1-frame speck blip AND a 1-frame dropout hole.
    m = torch.zeros((5, 32, 32), dtype=torch.float32)
    m[:, 8:16, 8:16] = 1.0  # persistent square
    m[2, 8:16, 8:16] = 0.0  # 1-frame dropout
    m[2, 24:28, 24:28] = 1.0  # 1-frame speck blip

    orig_dev = mm.get_torch_device
    # CPU non-streaming
    monkeypatch.setattr(mm, "get_torch_device", lambda: torch.device("cpu"))
    out_cpu = mask_nodes.prep_mask_single_channel(m, post_temporal_smooth=3)
    assert float(out_cpu[2, 8:16, 8:16].mean()) == 1.0
    assert float(out_cpu[2, 24:28, 24:28].mean()) == 0.0
    assert torch.equal(out_cpu[0], out_cpu[1])

    # CPU streaming (.rmk)
    rmk_cpu = tmp_path / "ptmed_cpu.rmk"
    cov_cpu: list[float] = []
    stub = mask_nodes.prep_mask_single_channel(
        m, target_frames=6, post_temporal_smooth=3,
        _rmk_out_path=str(rmk_cpu), skip_out_tensor=True, _cov_out=cov_cpu,
    )
    assert stub.shape == (1, 1, 1)
    assert len(cov_cpu) == 6
    reader = mask_nodes.RawMaskReader(str(rmk_cpu))
    try:
        arr = reader.read_chunk(6)
    finally:
        reader.close()
    assert float(arr[2, 8:16, 8:16].mean()) == 1.0
    assert float(arr[2, 24:28, 24:28].mean()) == 0.0
    assert torch.equal(arr[5], arr[4])  # tail-padded from filtered last frame

    # Window=5 kills 2-frame blip? (5 frames: [0,0,1,1,0] -> median at t=2 is 0!)
    m5 = torch.zeros((5, 16, 16), dtype=torch.float32)
    m5[2:4, 4:8, 4:8] = 1.0
    out_w5 = mask_nodes.prep_mask_single_channel(m5, post_temporal_smooth=5)
    assert float(out_w5[2, 4:8, 4:8].mean()) == 0.0

    # CUDA streaming parity if available
    monkeypatch.setattr(mm, "get_torch_device", orig_dev)
    if torch.cuda.is_available():
        rmk_cu = tmp_path / "ptmed_cu.rmk"
        out_cu = mask_nodes.prep_mask_single_channel(m, post_temporal_smooth=3, _rmk_out_path=str(rmk_cu))
        assert torch.allclose(out_cu, out_cpu, atol=1e-5)

    # Confirm post_temporal_smooth & other_people_mask sit at end of schema inputs (no positional shift)
    schema = mask_nodes.MaskPrepFast.define_schema()
    assert [i.id for i in schema.inputs[-2:]] == ["post_temporal_smooth", "other_people_mask"]


def test_mask_prep_other_people_mask_post_subtract_and_pre_temporal_max(tmp_path: Path):
    """Tier 1 + Tier 2: other_people_mask zeroes pre-temporal_max union (no ±2f ghosting) and post-Step 8 halo."""
    import mask_nodes
    # 5 frames, 32x32: target garment at left [4:12, 4:12], passerby at right [10:20, 10:20] on frame 2 only
    m = torch.zeros((5, 32, 32), dtype=torch.float32)
    m[:, 4:12, 4:12] = 1.0
    m[2, 12:22, 12:22] = 1.0  # passerby clothing on frame 2
    other = torch.zeros((5, 32, 32), dtype=torch.float32)
    other[2, 12:22, 12:22] = 1.0  # passerby mask on frame 2

    out_no_other = mask_nodes.prep_mask_single_channel(m, grow=4, blur=0, temporal_max=5)
    out_with_other = mask_nodes.prep_mask_single_channel(
        m, grow=4, blur=0, temporal_max=5, other_people_mask=other
    )
    # Without other_people_mask, passerby clothing smears to frames 0..4 via temporal_max=5
    assert float(out_no_other[1, 16, 16]) > 0.5
    assert float(out_no_other[2, 16, 16]) > 0.5
    # With other_people_mask, passerby is zeroed both on frame 2 (post-Step 8) AND frames 1/3 (pre-Step 3)
    assert float(out_with_other[2, 16, 16]) == 0.0
    assert float(out_with_other[1, 16, 16]) == 0.0
    assert float(out_with_other[3, 16, 16]) == 0.0
    # Target garment itself remains intact
    assert float(out_with_other[2, 7, 7]) > 0.9


def test_raw_mask_reader_context_manager_and_del_closes_fd(tmp_path: Path):
    import gc
    from mask_nodes import RawMaskReader, write_raw_mask_u8

    rmk = tmp_path / "ctx.rmk"
    write_raw_mask_u8(torch.ones((3, 8, 8), dtype=torch.float32), str(rmk))

    with RawMaskReader(str(rmk)) as r:
        assert r.read_chunk(1).shape == (1, 8, 8)
    assert r._f.closed

    r2 = RawMaskReader(str(rmk))
    f2 = r2._f
    assert not f2.closed
    del r2
    gc.collect()
    assert f2.closed
    rmk.unlink()
    assert not rmk.exists()


def test_mask_prep_fingerprint_gc_rmk_race_no_leak(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import gc
    import threading
    from types import SimpleNamespace
    import folder_paths
    import mask_nodes

    monkeypatch.setattr(folder_paths, "get_temp_directory", lambda: str(tmp_path))
    monkeypatch.setattr(mask_nodes, "_MASK_FILE_STATE", {})
    monkeypatch.setattr(mask_nodes, "_LIVE_RMK_FILES", {})
    orig_hidden = getattr(MaskPrepFast, "hidden", None)
    MaskPrepFast.hidden = SimpleNamespace(unique_id="rmk_race_node")
    stop = threading.Event()
    fp_errors: list[BaseException] = []

    def _fp_loop():
        try:
            while not stop.is_set():
                MaskPrepFast.fingerprint_inputs(save_mask_path=True)
        except BaseException as exc:
            fp_errors.append(exc)

    t = threading.Thread(target=_fp_loop, daemon=True)
    t.start()
    try:
        for i in range(40):
            res = MaskPrepFast.execute(
                mask=torch.rand((2, 16, 16), dtype=torch.float32),
                grow=0,
                blur=0,
                temporal_max=0,
                post_temporal_smooth=0,
                save_mask_path=True,
                skip_mask_tensor=True,
            )
            del res
            if i % 2 == 0:
                gc.collect()
    finally:
        stop.set()
        t.join(timeout=5.0)
        MaskPrepFast.hidden = orig_hidden

    gc.collect()
    assert not fp_errors
    assert mask_nodes._LIVE_RMK_FILES == {}
    leftover = sorted(p.name for p in tmp_path.glob("*.rmk"))
    assert leftover == [], f"Orphaned .rmk files leaked on disk: {leftover}"


def test_pending_rmk_unlinks_bounded_retries_and_force_drain(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import mask_nodes

    locked = str(tmp_path / "locked.rmk")
    monkeypatch.setattr(mask_nodes, "_PENDING_RMK_UNLINKS", {})
    monkeypatch.setattr(mask_nodes, "_LIVE_RMK_FILES", {})
    attempts = {"n": 0}
    allow_unlink = {"ok": False}

    def _fake_try(p: str) -> bool:
        attempts["n"] += 1
        return allow_unlink["ok"]

    monkeypatch.setattr(mask_nodes, "_try_unlink_rmk", _fake_try)
    mask_nodes._unlink_rmk_quietly(locked)
    for _ in range(20):
        mask_nodes._drain_pending_rmk_unlinks()
    # Initial fail + retries up to _MAX_PENDING_RMK_RETRIES, then stopped burning syscalls
    assert attempts["n"] == mask_nodes._MAX_PENDING_RMK_RETRIES
    assert locked in mask_nodes._PENDING_RMK_UNLINKS

    # force=True (atexit) retries once more and cleans up when unlocked
    allow_unlink["ok"] = True
    mask_nodes._drain_pending_rmk_unlinks(force=True)
    assert attempts["n"] == mask_nodes._MAX_PENDING_RMK_RETRIES + 1
    assert locked not in mask_nodes._PENDING_RMK_UNLINKS


def test_mask_prep_other_people_mask_cpu_cuda_and_length_mismatch_parity(monkeypatch: pytest.MonkeyPatch):
    """Verify other_people_mask pre-temporal_max clamp + post-Step 8 subtract match on CPU & CUDA, incl. length/size mismatch."""
    import mask_nodes

    src = torch.zeros((4, 32, 32), dtype=torch.float32)
    src[:, 8:20, 4:14] = 1.0       # target garment
    src[1, 8:20, 18:28] = 1.0      # passerby garment on frame 1 only
    # Shorter + half-res other_people_mask to exercise length clamp & spatial upsample
    other = torch.zeros((2, 16, 16), dtype=torch.float32)
    other[:, 3:12, 8:15] = 1.0     # passerby region on right half

    kw = dict(
        mask=src,
        target_width=32,
        target_height=32,
        target_frames=4,
        threshold=0.5,
        grow=4,
        blur=3,
        invert=False,
        temporal_max=3,
        post_subtract_grow=2,
        post_subtract_blur=2,
        post_temporal_smooth=0,
        save_mask_path=False,
        other_people_mask=other,
    )
    has_cuda = torch.cuda.is_available()
    out_cuda = mask_nodes.MaskPrepFast.execute(**kw)[0] if has_cuda else None
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    out_cpu = mask_nodes.MaskPrepFast.execute(**kw)[0]
    # Passerby garment on frame 1 (clamped before temporal_max) does not smear to frame 0 or survive on frame 1
    assert float(out_cpu[1, 14, 22]) == 0.0
    assert float(out_cpu[0, 14, 22]) == 0.0
    # Target garment on left stays intact
    assert float(out_cpu[:, 14, 9].min()) > 0.9
    if out_cuda is not None:
        assert float(out_cuda[1, 14, 22]) == 0.0
        assert float(out_cuda[0, 14, 22]) == 0.0
        assert float((out_cpu - out_cuda).abs().max()) < 0.05

