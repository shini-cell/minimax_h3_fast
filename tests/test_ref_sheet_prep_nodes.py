"""Tests for RefSheetPrepFast (<Picture 1> zero-shot reference preprocessor)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from ref_sheet_prep_nodes import (
    RefSheetPrepFast,
    auto_crop_solid_margin,
    mask_secondary_faces_soft,
    neutralize_solid_backdrop,
    prep_ref_sheet_image,
    resize_long_edge,
)


def test_neutralize_white_and_black_backdrop_preserves_white_outfit_with_edge():
    # White studio backdrop (255) with a dark-outlined white shirt in the center
    img = np.full((128, 128, 3), 255, dtype=np.uint8)
    # Dark outline around white shirt (y=40..90, x=40..90)
    img[40:90, 40:90] = 60
    img[43:87, 43:87] = 252  # bright white outfit inside outline

    out = neutralize_solid_backdrop(img, tolerance=14)
    # Outer studio corners converted to neutral #808080 (128)
    assert abs(int(out[5, 5, 0]) - 128) <= 2
    assert abs(int(out[122, 122, 1]) - 128) <= 2
    # Interior of white outfit preserved (edge guard blocked flood-fill!)
    assert int(out[65, 65, 0]) >= 248

    # Solid black backdrop (5) with colorful subject in middle
    black_img = np.full((128, 128, 3), 5, dtype=np.uint8)
    black_img[36:92, 36:92] = (200, 120, 80)
    out_blk = neutralize_solid_backdrop(black_img, tolerance=14)
    assert abs(int(out_blk[4, 4, 0]) - 128) <= 2
    assert abs(int(out_blk[64, 64, 0]) - 200) <= 2


def test_neutralize_skips_natural_textured_background():
    rng = np.random.default_rng(7)
    # Natural mid-tone textured photo
    img = rng.integers(60, 190, size=(128, 128, 3), dtype=np.uint8)
    out = neutralize_solid_backdrop(img, tolerance=14)
    assert np.array_equal(out, img)


def test_auto_crop_solid_margin_trims_dead_border_and_keeps_padding():
    img = np.full((200, 300, 3), 245, dtype=np.uint8)
    img[50:150, 80:220] = (40, 110, 180)
    cropped = auto_crop_solid_margin(img, tolerance=14, padding=6)
    # Expect height = (150-50) + 12 = 112, width = (220-80) + 12 = 152
    assert cropped.shape == (112, 152, 3)

    # Textured non-uniform border is NOT cropped
    rng = np.random.default_rng(42)
    noisy = rng.integers(20, 230, size=(100, 100, 3), dtype=np.uint8)
    assert auto_crop_solid_margin(noisy).shape == (100, 100, 3)


def test_mask_secondary_faces_keeps_primary_and_masks_smaller_faces():
    img = np.full((200, 300, 3), 220, dtype=np.uint8)
    # Primary face box (80x80) at (20, 40) painted red; secondary face box (40x40) at (200, 60) painted blue
    img[40:120, 20:100] = (230, 50, 50)
    img[60:100, 200:240] = (40, 60, 240)
    faces = [(20, 40, 80, 80), (200, 60, 40, 40)]

    out = mask_secondary_faces_soft(img, faces=faces)
    # Primary face center untouched
    assert tuple(int(c) for c in out[80, 60]) == (230, 50, 50)
    # Secondary face center blended to neutral mid-grey (#808080)
    sec_px = out[80, 220]
    assert all(abs(int(c) - 128) <= 2 for c in sec_px)

    # Single face -> untouched
    out_single = mask_secondary_faces_soft(img, faces=[(20, 40, 80, 80)])
    assert np.array_equal(out_single, img)


def test_mask_secondary_faces_graceful_fallback_when_cascades_missing(monkeypatch: pytest.MonkeyPatch):
    import ref_sheet_prep_nodes as rsp

    monkeypatch.setattr(rsp, "_FACE_CASCADES_CACHE", [])
    img = np.full((128, 128, 3), 180, dtype=np.uint8)
    out = mask_secondary_faces_soft(img, faces=None)
    assert np.array_equal(out, img)


def test_resize_long_edge_downscale_upscale_and_zero_keep():
    img = np.zeros((400, 800, 3), dtype=np.uint8)
    assert resize_long_edge(img, 0).shape == (400, 800, 3)
    assert resize_long_edge(img, 400).shape == (200, 400, 3)
    assert resize_long_edge(img, 1600).shape == (800, 1600, 3)


def test_ref_sheet_prep_node_schema_and_execute():
    schema = RefSheetPrepFast.define_schema()
    assert schema.node_id == "RefSheetPrepFast"
    assert schema.display_name == "Ref Sheet Prep (Fast)"
    assert schema.category == "shini/minimax"
    assert [inp.id for inp in schema.inputs] == [
        "image",
        "neutralize_solid_bg",
        "auto_crop_margin",
        "mask_secondary_faces",
        "target_long_edge",
        "bg_tolerance",
        "crop_padding",
    ]
    assert schema.inputs[1].default is False  # neutralize_solid_bg conservative default
    assert schema.inputs[2].default is True   # auto_crop_margin
    assert schema.inputs[3].default is False  # mask_secondary_faces
    assert schema.inputs[4].default == 1536

    # Run on synthetic white-bordered portrait batch (2 frames, RGBA)
    arr = np.full((2, 240, 180, 4), 1.0, dtype=np.float32)
    arr[:, 40:200, 30:150, :3] = np.array([0.2, 0.5, 0.8], dtype=np.float32)
    t_in = torch.from_numpy(arr)

    out = RefSheetPrepFast.execute(
        image=t_in,
        neutralize_solid_bg=True,
        auto_crop_margin=True,
        mask_secondary_faces=False,
        target_long_edge=512,
        bg_tolerance=14,
        crop_padding=8,
    )[0]

    assert out.shape[0] == 2
    assert out.shape[-1] == 4
    assert max(out.shape[1], out.shape[2]) == 512
    assert out.dtype == torch.float32
    # Corner backdrop neutralized near 0.5
    assert 0.48 <= float(out[0, 1, 1, 0]) <= 0.52
    # Subject center preserved
    cy, cx = out.shape[1] // 2, out.shape[2] // 2
    assert abs(float(out[0, cy, cx, 0]) - 0.2) < 0.05
    assert abs(float(out[0, cy, cx, 2]) - 0.8) < 0.05


def test_prep_ref_sheet_image_combined_pipeline():
    img = np.full((200, 200, 3), 255, dtype=np.uint8)
    img[30:170, 30:170] = (90, 130, 170)
    out = prep_ref_sheet_image(
        img,
        neutralize_solid_bg=True,
        auto_crop_margin=True,
        mask_secondary_faces=True,
        target_long_edge=256,
        _faces_override=[(40, 40, 60, 60), (110, 50, 24, 24)],
    )
    assert out.shape == (256, 256, 3)


def test_execute_1ch_grayscale_and_2ch_images_do_not_crash():
    """Regression: 1-channel grayscale and 2-channel IMAGE tensors must expand cleanly to 3-ch RGB."""
    gray = torch.full((1, 128, 128, 1), 0.75, dtype=torch.float32)
    gray[:, 32:96, 32:96, :] = 0.25
    out1 = RefSheetPrepFast.execute(
        image=gray,
        neutralize_solid_bg=False,
        auto_crop_margin=True,
        target_long_edge=0,
        crop_padding=4,
    )[0]
    assert out1.shape[-1] == 3
    assert out1.shape[1] < 128 and out1.shape[2] < 128
    # Grayscale replicated identically across R, G, B
    assert torch.allclose(out1[..., 0], out1[..., 1])
    assert torch.allclose(out1[..., 1], out1[..., 2])

    two_ch = torch.zeros((1, 100, 100, 2), dtype=torch.float32)
    two_ch[:, 20:80, 20:80, 0] = 0.6
    two_ch[:, 20:80, 20:80, 1] = 0.4
    out2 = RefSheetPrepFast.execute(
        image=two_ch,
        neutralize_solid_bg=False,
        auto_crop_margin=False,
        target_long_edge=0,
    )[0]
    assert out2.shape == (1, 100, 100, 3)
    assert float(out2[0, 50, 50, 2]) == 0.0
    assert abs(float(out2[0, 50, 50, 0]) - 0.6) < 0.02


def test_execute_rgba_transparent_cutout_composites_over_mid_grey():
    """Regression: transparent RGBA pixels must composite over #808080 instead of exposing hidden RGB."""
    arr = np.zeros((1, 120, 120, 4), dtype=np.float32)
    # Hidden neon-green RGB under alpha=0
    arr[:, :, :, :3] = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    arr[:, :, :, 3] = 0.0
    # Opaque red subject in center
    arr[:, 30:90, 30:90, :3] = np.array([0.9, 0.1, 0.1], dtype=np.float32)
    arr[:, 30:90, 30:90, 3] = 1.0

    out = RefSheetPrepFast.execute(
        image=torch.from_numpy(arr),
        neutralize_solid_bg=False,
        auto_crop_margin=False,
        target_long_edge=0,
    )[0]
    assert out.shape == (1, 120, 120, 4)
    # Transparent corner is composited to #808080 (~0.502), NOT hidden neon green!
    corner = out[0, 5, 5, :3].numpy()
    assert np.allclose(corner, 128.0 / 255.0, atol=0.02)
    # Opaque subject center stays red
    center = out[0, 60, 60, :3].numpy()
    assert center[0] > 0.85 and center[1] < 0.15


def test_pure_white_and_pure_black_full_frames_handled_safely():
    """Regression: uniform pure-white and pure-black full frames must not crash on crop/neutralize."""
    for fill_val in (0, 255):
        img = np.full((128, 128, 3), fill_val, dtype=np.uint8)
        out_neut = prep_ref_sheet_image(
            img,
            neutralize_solid_bg=True,
            auto_crop_margin=True,
            target_long_edge=0,
            crop_padding=0,
        )
        assert out_neut.shape == (128, 128, 3)
        assert abs(int(out_neut[64, 64, 0]) - 128) <= 2

        out_no_neut = prep_ref_sheet_image(
            img,
            neutralize_solid_bg=False,
            auto_crop_margin=True,
            target_long_edge=0,
            crop_padding=0,
        )
        assert out_no_neut.shape == (128, 128, 3)
        assert int(out_no_neut[64, 64, 0]) == fill_val


def test_crop_padding_zero_still_neutralizes_white_backdrop_pockets():
    """Regression: neutralize_solid_backdrop must run BEFORE auto_crop_solid_margin when crop_padding=0."""
    # L-shaped dark subject on white studio backdrop: tight crop_padding=0 leaves a large white pocket
    # in the upper-right corner of the bounding box that is border-connected before cropping.
    img = np.full((200, 200, 3), 255, dtype=np.uint8)
    img[40:160, 40:80] = (50, 80, 120)    # vertical bar of L
    img[120:160, 40:160] = (50, 80, 120)  # horizontal bar of L

    out = prep_ref_sheet_image(
        img,
        neutralize_solid_bg=True,
        auto_crop_margin=True,
        target_long_edge=0,
        bg_tolerance=14,
        crop_padding=0,
    )
    # Cropped tightly to L bounding box (120 + ~3px edge-guard feather per side) from 200x200
    assert 120 <= out.shape[0] <= 128 and 120 <= out.shape[1] <= 128
    # Upper-right open pocket (inside cropped box, originally white studio backdrop) MUST be neutralized to #808080
    # (Before running neutralize before crop, crop_padding=0 left 50% dark L on border and aborted neutralization.)
    pocket_px = out[20, out.shape[1] - 20]
    assert all(abs(int(c) - 128) <= 2 for c in pocket_px)
    # Subject bar untouched
    subj_px = out[out.shape[0] - 20, 20]
    assert abs(int(subj_px[0]) - 50) <= 2


def test_detect_faces_bidirectional_profile_mirrors_coordinates(monkeypatch: pytest.MonkeyPatch):
    """Regression: profileface cascade runs on horizontally flipped grayscale and mirrors x = work_w - x - bw."""
    import ref_sheet_prep_nodes as rsp

    # Asymmetric image: bright marker only on the right half so flipped image has it on the left half
    img = np.zeros((200, 300, 3), dtype=np.uint8)
    img[50:110, 210:270] = 240  # right side (x=210..270)

    class _FakeProfileCascade:
        def detectMultiScale(self, gray, **kwargs):
            # Only triggers when bright marker is on the LEFT side (i.e. on the flipped image!)
            if float(gray[50:110, 30:90].mean()) > 100.0 and float(gray[50:110, 210:270].mean()) < 20.0:
                return np.array([[30, 50, 60, 60]], dtype=np.int32)
            return np.empty((0, 4), dtype=np.int32)

    monkeypatch.setattr(rsp, "_FACE_CASCADES_CACHE", [(_FakeProfileCascade(), True)])
    boxes = rsp.detect_faces_lightweight(img)
    # Mirrored x = 300 - 30 - 60 = 210
    assert boxes == [(210, 50, 60, 60)]
