"""Tests for MiniMaxH3FusedModulation bit-exact Triton AdaLN kernels and ModelPatcher wrapper."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

import comfy.ldm.minimax.model as mm_model
import comfy.patcher_extension
from fused_modulation_nodes import (
    MiniMaxH3FusedModulation,
    _TRITON_AVAILABLE,
    apply_fused_modulation,
    eager_mod_gate,
    eager_mod_scale_shift,
    fused_mod_gate,
    fused_mod_scale_shift,
)
from mask_token_skip_nodes import compact_mod_segments


class _FakeModelPatcher:
    def __init__(self, dm):
        self.dm = dm
        self.wrappers: dict[tuple, dict] = {}

    def clone(self):
        c = _FakeModelPatcher(self.dm)
        c.wrappers = {k: dict(v) for k, v in self.wrappers.items()}
        return c

    def get_model_object(self, name: str):
        if name == "diffusion_model":
            return self.dm
        raise KeyError(name)

    def remove_wrappers_with_key(self, wrapper_type, key):
        self.wrappers.setdefault(wrapper_type, {}).pop(key, None)

    def add_wrapper_with_key(self, wrapper_type, key, fn):
        self.wrappers.setdefault(wrapper_type, {})[key] = fn


@pytest.mark.skipif(not (torch.cuda.is_available() and _TRITON_AVAILABLE), reason="CUDA + Triton required")
@pytest.mark.parametrize("h_dtype", [torch.bfloat16, torch.float32, torch.float16])
@pytest.mark.parametrize("adaln_dtype", [torch.bfloat16, torch.float32])
def test_triton_mod_scale_shift_and_gate_bit_exact_cuda(h_dtype, adaln_dtype):
    """Verify exact torch.equal parity vs eager on strided AdalnProj chunks and scalar + tensor rows."""
    torch.manual_seed(1234)
    s_len, d, m_rows = 512, 1536, 24
    h0 = torch.randn(s_len, d, device="cuda", dtype=h_dtype)
    other = torch.randn(s_len, d, device="cuda", dtype=h_dtype)
    # Match AdalnProj.forward(): x.chunk(6, dim=-1) -> non-contiguous row stride 6 * d
    adaln = torch.randn(m_rows, 6 * d, device="cuda", dtype=adaln_dtype)
    shift, scale, gate, *_ = adaln.chunk(6, dim=-1)
    assert shift.stride(0) == 6 * d and shift.stride(1) == 1

    vid_rows = torch.randint(0, m_rows, (256,), device="cuda", dtype=torch.long)
    segments = [
        (0, 64, 2),
        (64, 64, 5),  # empty segment edge case
        (64, 256, 9),
        (256, 512, vid_rows),
    ]

    h_ref = eager_mod_scale_shift(h0.clone(), shift, scale, segments)
    h_got = fused_mod_scale_shift(h0.clone(), shift, scale, segments)
    assert torch.equal(h_ref, h_got)

    x_ref = eager_mod_gate(h0.clone(), gate, other, segments)
    x_got = fused_mod_gate(h0.clone(), gate, other, segments)
    assert torch.equal(x_ref, x_got)


@pytest.mark.skipif(not (torch.cuda.is_available() and _TRITON_AVAILABLE), reason="CUDA + Triton required")
def test_triton_mod_with_compacted_mask_token_skip_segments():
    """Verify bit-exact parity when paired with #9933 MiniMaxH3MaskTokenSkip compacted mod_segments."""
    torch.manual_seed(7)
    d, m_rows = 5376, 18
    vid_rows = torch.randint(0, m_rows, (200,), device="cuda", dtype=torch.long)
    orig_segs = [(0, 32, 1), (32, 96, 4), (96, 296, vid_rows)]
    keep_vid = torch.tensor([0, 3, 7, 15, 42, 99, 150, 199], device="cuda", dtype=torch.long)
    compacted = compact_mod_segments(orig_segs, {(96, 296): keep_vid})
    s_comp = compacted[-1][1]
    assert s_comp == 32 + 64 + 8

    h0 = torch.randn(s_comp, d, device="cuda", dtype=torch.bfloat16)
    other = torch.randn(s_comp, d, device="cuda", dtype=torch.bfloat16)
    adaln = torch.randn(m_rows, 6 * d, device="cuda", dtype=torch.float32)
    shift, scale, gate, *_ = adaln.chunk(6, dim=-1)

    assert torch.equal(
        eager_mod_scale_shift(h0.clone(), shift, scale, compacted),
        fused_mod_scale_shift(h0.clone(), shift, scale, compacted),
    )
    assert torch.equal(
        eager_mod_gate(h0.clone(), gate, other, compacted),
        fused_mod_gate(h0.clone(), gate, other, compacted),
    )


def test_eager_fallback_cpu_and_triton_disabled(monkeypatch: pytest.MonkeyPatch):
    import fused_modulation_nodes as fmn

    torch.manual_seed(99)
    h0 = torch.randn(32, 64, dtype=torch.float32)
    other = torch.randn(32, 64, dtype=torch.float32)
    shift = torch.randn(6, 64, dtype=torch.float32)
    scale = torch.randn(6, 64, dtype=torch.float32)
    gate = torch.randn(6, 64, dtype=torch.float32)
    rows = torch.randint(0, 6, (20,), dtype=torch.long)
    segs = [(0, 12, 1), (12, 32, rows)]

    # CPU always uses eager fallback
    assert torch.equal(
        eager_mod_scale_shift(h0.clone(), shift, scale, segs),
        fused_mod_scale_shift(h0.clone(), shift, scale, segs),
    )
    assert torch.equal(
        eager_mod_gate(h0.clone(), gate, other, segs),
        fused_mod_gate(h0.clone(), gate, other, segs),
    )

    # Monkeypatch _TRITON_AVAILABLE = False even if CUDA is present
    monkeypatch.setattr(fmn, "_TRITON_AVAILABLE", False)
    if torch.cuda.is_available():
        hc = h0.cuda().to(torch.bfloat16)
        oc = other.cuda().to(torch.bfloat16)
        shc = shift.cuda().to(torch.bfloat16)
        scc = scale.cuda().to(torch.bfloat16)
        gc = gate.cuda().to(torch.bfloat16)
        segsc = [(0, 12, 1), (12, 32, rows.cuda())]
        assert torch.equal(
            eager_mod_scale_shift(hc.clone(), shc, scc, segsc),
            fused_mod_scale_shift(hc.clone(), shc, scc, segsc),
        )
        assert torch.equal(
            eager_mod_gate(hc.clone(), gc, oc, segsc),
            fused_mod_gate(hc.clone(), gc, oc, segsc),
        )


def test_apply_fused_modulation_wrapper_scope_and_restore(monkeypatch: pytest.MonkeyPatch):
    orig_ss = lambda h, sh, sc, segs: eager_mod_scale_shift(h, sh, sc, segs)
    orig_g = lambda x, g, o, segs: eager_mod_gate(x, g, o, segs)
    monkeypatch.setattr(mm_model, "_mod_scale_shift", orig_ss, raising=False)
    monkeypatch.setattr(mm_model, "_mod_gate", orig_g, raising=False)

    dm = SimpleNamespace(_run_blocks=lambda *a, **kw: None)
    patcher = _FakeModelPatcher(dm)

    # enable=False returns exact same model untouched
    assert apply_fused_modulation(patcher, enable=False) is patcher

    # Non-H3 model raises ValueError
    with pytest.raises(ValueError, match="MiniMax H3"):
        apply_fused_modulation(_FakeModelPatcher(SimpleNamespace()), enable=True)

    # Schema check + enable=True via ComfyNode.execute
    schema = MiniMaxH3FusedModulation.define_schema()
    assert schema.node_id == "MiniMaxH3FusedModulation"
    assert schema.category == "shini/minimax"
    assert [inp.id for inp in schema.inputs] == ["model", "enable"]

    patched = MiniMaxH3FusedModulation.execute(patcher, enable=True)[0]
    assert patched is not patcher
    wrap = patched.wrappers[comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL]["shini_fused_modulation"]

    seen = {}

    def _exec(x, t, c, to, **kw):
        seen["ss"] = mm_model._mod_scale_shift
        seen["g"] = mm_model._mod_gate
        return "ok"

    assert wrap(_exec, None, None, None, {}) == "ok"
    assert seen["ss"] is fused_mod_scale_shift
    assert seen["g"] is fused_mod_gate
    # Restored after normal exit
    assert mm_model._mod_scale_shift is orig_ss
    assert mm_model._mod_gate is orig_g

    # Restored even on exception
    def _boom(*a, **kw):
        assert mm_model._mod_scale_shift is fused_mod_scale_shift
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        wrap(_boom, None, None, None, {})
    assert mm_model._mod_scale_shift is orig_ss
    assert mm_model._mod_gate is orig_g


@pytest.mark.skipif(not (torch.cuda.is_available() and _TRITON_AVAILABLE), reason="CUDA + Triton required")
def test_triton_broadcast_row_and_unclamped_slice_bounds():
    """Regression: 0-D/(1,) broadcast row tensors and unclamped a:b slices must never OOB GPU read."""
    torch.manual_seed(2027)
    s_len, d, m_rows = 32, 256, 8
    h0 = torch.randn(s_len, d, device="cuda", dtype=torch.bfloat16)
    other = torch.randn(s_len, d, device="cuda", dtype=torch.bfloat16)
    adaln = torch.randn(m_rows, 6 * d, device="cuda", dtype=torch.float32)
    shift, scale, gate, *_ = adaln.chunk(6, dim=-1)

    row_0d = torch.tensor(3, device="cuda", dtype=torch.long)
    row_1d_single = torch.tensor([5], device="cuda", dtype=torch.int32)
    row_cpu_single = torch.tensor([2], device="cpu", dtype=torch.long)
    row_tail = torch.randint(0, m_rows, (6,), device="cuda", dtype=torch.long)

    segments = [
        (0, 8, row_0d),            # 0-D broadcast tensor -> scalar Triton path
        (8, 16, row_1d_single),    # (1,) broadcast tensor -> scalar Triton path
        (16, 20, row_cpu_single),  # CPU (1,) tensor -> scalar Triton path
        (-12, -6, -1),             # negative a:b slice + negative scalar row
        (26, 999, row_tail),       # b > h.shape[0] -> n clamped to 6
        (100, 200, 0),             # completely past end -> n == 0 skipped safely
    ]

    assert torch.equal(
        eager_mod_scale_shift(h0.clone(), shift, scale, segments),
        fused_mod_scale_shift(h0.clone(), shift, scale, segments),
    )
    assert torch.equal(
        eager_mod_gate(h0.clone(), gate, other, segments),
        fused_mod_gate(h0.clone(), gate, other, segments),
    )


@pytest.mark.skipif(not (torch.cuda.is_available() and _TRITON_AVAILABLE), reason="CUDA + Triton required")
def test_triton_unsupported_mod_dtype_and_non_int_row_fallback():
    """Regression: float64 modulation tables and non-int/boolean row tensors fall back cleanly to eager."""
    torch.manual_seed(303)
    h0 = torch.randn(16, 128, device="cuda", dtype=torch.float32)
    other = torch.randn(16, 128, device="cuda", dtype=torch.float32)
    shift64 = torch.randn(4, 128, device="cuda", dtype=torch.float64)
    scale64 = torch.randn(4, 128, device="cuda", dtype=torch.float64)
    gate64 = torch.randn(4, 128, device="cuda", dtype=torch.float64)
    segs = [(0, 16, 1)]

    assert torch.equal(
        eager_mod_scale_shift(h0.clone(), shift64, scale64, segs),
        fused_mod_scale_shift(h0.clone(), shift64, scale64, segs),
    )
    assert torch.equal(
        eager_mod_gate(h0.clone(), gate64, other, segs),
        fused_mod_gate(h0.clone(), gate64, other, segs),
    )

    # Boolean mask row tensor must NOT be treated as integer row index (falls back to eager)
    shift32 = shift64.to(torch.float32)
    scale32 = scale64.to(torch.float32)
    gate32 = gate64.to(torch.float32)
    bool_row = torch.tensor([False, True, False, False], device="cuda", dtype=torch.bool)
    bool_segs = [(0, 16, bool_row)]
    assert torch.equal(
        eager_mod_scale_shift(h0.clone(), shift32, scale32, bool_segs),
        fused_mod_scale_shift(h0.clone(), shift32, scale32, bool_segs),
    )
    assert torch.equal(
        eager_mod_gate(h0.clone(), gate32, other, bool_segs),
        fused_mod_gate(h0.clone(), gate32, other, bool_segs),
    )


def test_apply_fused_modulation_missing_mm_model_attrs_returns_unchanged(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    """Regression: missing _mod_scale_shift/_mod_gate logs warning and returns model unchanged."""
    monkeypatch.delattr(mm_model, "_mod_scale_shift", raising=False)
    dm = SimpleNamespace(_run_blocks=lambda *a, **kw: None)
    patcher = _FakeModelPatcher(dm)

    with caplog.at_level("WARNING", logger="fused_modulation_nodes"):
        out = apply_fused_modulation(patcher, enable=True)

    assert out is patcher
    assert not patcher.wrappers
    assert any("_mod_scale_shift" in rec.message for rec in caplog.records)
