"""Unit tests for sapiens2_nodes.py (Sapiens2SegFast)."""

from __future__ import annotations

import torch

from sapiens2_nodes import (
    Sapiens2SegFast,
    Sapiens2SegModel,
    _SAPIENS2_ARCH,
    resolve_sapiens2_class_ids,
    run_sapiens2_masks,
)


def test_resolve_sapiens2_class_ids_garments_and_body_parts():
    assert resolve_sapiens2_class_ids() == [1, 13, 23]
    assert resolve_sapiens2_class_ids(
        upper_clothing=True,
        lower_clothing=True,
        apparel=True,
        torso=True,
        arms=True,
        hands=True,
        legs=True,
        feet_shoes=True,
    ) == [1, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23]
    assert resolve_sapiens2_class_ids(
        upper_clothing=False,
        lower_clothing=False,
        apparel=False,
    ) == []


def test_sapiens2_tiny_forward_and_batching():
    cfg = {
        "embed_dims": 64,
        "num_layers": 2,
        "num_heads": 4,
        "feedforward_channels": 128,
        "deconv_out_channels": (32, 16, 8, 8),
        "conv_out_channels": (8, 8),
        "num_classes": 29,
    }
    model = Sapiens2SegModel(cfg).eval()
    images = torch.rand((3, 32, 32, 3), dtype=torch.float32)
    out, skin = run_sapiens2_masks(
        model,
        images,
        class_ids=[1, 13, 23],
        infer_h=32,
        infer_w=32,
        batch_size=2,
        active_frames=2,
        device=torch.device("cpu"),
        return_skin_mask=True,
    )
    assert out.shape == (3, 32, 32)
    assert skin.shape == (3, 32, 32)
    assert float((out * skin).sum()) == 0.0  # strictly disjoint: never overlaps clothing
    assert torch.equal(out[2], out[1])
    assert torch.equal(skin[2], skin[1])


def test_sapiens2_node_schema_and_empty_selection():
    schema = Sapiens2SegFast.define_schema()
    assert schema.node_id == "Sapiens2SegFast"
    assert "sapiens2_0.4b_seg.safetensors" in _SAPIENS2_ARCH
    images = torch.rand((2, 16, 16, 3), dtype=torch.float32)
    out = Sapiens2SegFast.execute(
        image=images,
        upper_clothing=False,
        lower_clothing=False,
        apparel=False,
        torso=False,
        arms=False,
        hands=False,
        legs=False,
        feet_shoes=False,
    )[0]
    assert out.shape == (2, 16, 16)
    assert float(out.sum()) == 0.0
