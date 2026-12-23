"""Unit tests for segformer_nodes.py (SegFormerClothesFast)."""

from __future__ import annotations

from types import SimpleNamespace

import torch

from segformer_nodes import (
    SegFormerClothesFast,
    resolve_protect_class_ids,
    resolve_selected_class_ids,
    run_segformer_masks,
)


class _FakeSegFormerModel:
    def __init__(self, num_labels: int, pred_class_left: int, pred_class_right: int):
        self.config = SimpleNamespace(num_labels=num_labels)
        self.pred_class_left = pred_class_left
        self.pred_class_right = pred_class_right
        self.last_device = None
        self.call_batches: list[int] = []

    def to(self, device=None, dtype=None):
        self.last_device = str(device)
        return self

    def __call__(self, pixel_values: torch.Tensor):
        b, _, h, w = pixel_values.shape
        self.call_batches.append(b)
        lh, lw = max(4, h // 4), max(4, w // 4)
        logits = torch.full((b, self.config.num_labels, lh, lw), -5.0, device=pixel_values.device, dtype=torch.float32)
        logits[:, self.pred_class_left, :, : lw // 2] = 5.0
        logits[:, self.pred_class_right, :, lw // 2 :] = 5.0
        return SimpleNamespace(logits=logits)


def test_resolve_selected_class_ids_clothes_and_fashion():
    clothes_ids = resolve_selected_class_ids(
        "mattmdjaga/segformer_b2_clothes",
        upper_clothes=True,
        dress=True,
        skirt=False,
        pants=False,
        arms=True,
    )
    assert clothes_ids == [4, 7, 14, 15]

    fashion_ids = resolve_selected_class_ids(
        "sayeed99/segformer-b3-fashion",
        upper_clothes=True,
        dress=False,
        trim_details=True,
        arms=True,
    )
    assert 1 in fashion_ids  # shirt, blouse
    assert 29 in fashion_ids  # collar
    assert 42 in fashion_ids  # ribbon
    assert 11 not in fashion_ids  # dress disabled

    fashn_ids = resolve_selected_class_ids(
        "fashn-ai/fashn-human-parser",
        upper_clothes=True,
        dress=True,
        skirt=True,
        pants=True,
        belt=True,
        scarf=True,
        trim_details=True,
        arms=False,
        legs=False,
    )
    assert fashn_ids == [3, 4, 5, 6, 7, 10]
    fashn_limbs = resolve_selected_class_ids(
        "fashn-ai/fashn-human-parser",
        upper_clothes=False,
        dress=False,
        arms=True,
        legs=True,
    )
    assert fashn_limbs == [12, 14]


def test_run_segformer_masks_batching_and_active_frames():
    model = _FakeSegFormerModel(num_labels=47, pred_class_left=1, pred_class_right=0)
    images = torch.rand((5, 32, 48, 3), dtype=torch.float32)

    out = run_segformer_masks(
        model,
        images,
        class_ids=[1, 2],
        infer_size=32,
        batch_size=2,
        active_frames=3,
        device=torch.device("cpu"),
    )
    assert out.shape == (5, 32, 48)
    assert model.call_batches == [2, 1]
    assert model.last_device == "cpu"
    assert float(out[:3, :, :20].mean()) == 1.0
    assert float(out[:3, :, 28:].mean()) == 0.0
    # Tail frames copy last active mask
    assert torch.equal(out[3], out[2])
    assert torch.equal(out[4], out[2])


def test_segformer_node_schema_and_empty_selection():
    schema = SegFormerClothesFast.define_schema()
    assert schema.node_id == "SegFormerClothesFast"
    assert [o.display_name for o in schema.outputs] == ["mask", "protect_mask"]

    images = torch.rand((2, 16, 16, 3), dtype=torch.float32)
    out, prot = SegFormerClothesFast.execute(
        image=images,
        model="sayeed99/segformer-b3-fashion",
        upper_clothes=False,
        dress=False,
        skirt=False,
        pants=False,
        belt=False,
        scarf=False,
        trim_details=False,
        arms=False,
        legs=False,
    )
    assert out.shape == (2, 16, 16)
    assert prot.shape == (2, 16, 16)
    assert float(out.sum()) == 0.0
    assert float(prot.sum()) == 0.0


def test_resolve_protect_class_ids():
    assert resolve_protect_class_ids("fashn-ai/fashn-human-parser") == []
    assert resolve_protect_class_ids(
        "fashn-ai/fashn-human-parser", protect_arms=True, protect_legs=True
    ) == [12, 14]
    assert resolve_protect_class_ids(
        "fashn-ai/fashn-human-parser",
        protect_arms=True,
        protect_hands=True,
        protect_legs=True,
        protect_feet=True,
    ) == [12, 13, 14, 15]
    assert resolve_protect_class_ids(
        "sayeed99/segformer_b3_clothes", protect_arms=True, protect_legs=True, protect_hands=True
    ) == [12, 13, 14, 15]
    assert resolve_protect_class_ids(
        "sayeed99/segformer-b3-fashion", protect_arms=True, protect_legs=True
    ) == []


def test_run_segformer_masks_fused_protect_single_pass():
    model = _FakeSegFormerModel(num_labels=18, pred_class_left=3, pred_class_right=12)
    images = torch.rand((5, 32, 48, 3), dtype=torch.float32)

    mask, prot = run_segformer_masks(
        model,
        images,
        class_ids=[3],
        protect_class_ids=[12, 14],
        infer_size=32,
        batch_size=2,
        active_frames=3,
        device=torch.device("cpu"),
    )
    assert model.call_batches == [2, 1]  # single pass
    assert mask.shape == (5, 32, 48)
    assert prot.shape == (5, 32, 48)
    assert float(mask[:3, :, :20].mean()) == 1.0
    assert float(mask[:3, :, 28:].mean()) == 0.0
    assert float(prot[:3, :, :20].mean()) == 0.0
    assert float(prot[:3, :, 28:].mean()) == 1.0
    assert torch.equal(prot[3], prot[2])
    assert torch.equal(prot[4], prot[2])
