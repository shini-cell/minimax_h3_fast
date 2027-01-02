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
