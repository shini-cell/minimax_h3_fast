"""Bit-exact Triton AdaLN modulation fusion for MiniMax H3 DiT blocks."""

from __future__ import annotations

import logging
import torch

import comfy.model_management
import comfy.patcher_extension
from comfy_api.latest import io

logger = logging.getLogger(__name__)

_DIFFUSION_WRAPPER_KEY = "shini_fused_modulation"

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
    try:
        from triton.backends.nvidia.compiler import CUDAOptions as _TritonCUDAOptions

        _TRITON_HAS_FP_FUSION_OPT = "enable_fp_fusion" in getattr(_TritonCUDAOptions, "__dataclass_fields__", {})
    except Exception:
        _TRITON_HAS_FP_FUSION_OPT = False
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _TRITON_AVAILABLE = False
    _TRITON_HAS_FP_FUSION_OPT = False


_TRITON_NO_FUSE_KW = {"enable_fp_fusion": False} if _TRITON_HAS_FP_FUSION_OPT else {}
_TRITON_FUSE_KW = {"enable_fp_fusion": True} if _TRITON_HAS_FP_FUSION_OPT else {}
_SUPPORTED_TRITON_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_INT_ROW_DTYPES = (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)


if _TRITON_AVAILABLE:

    @triton.jit
    def _fused_mod_scale_shift_kernel(
        h_ptr,
        shift_ptr,
        scale_ptr,
        row_ptr,
        row_scalar,
        N,
        D,
        stride_h_n,
        stride_shift_r,
        stride_scale_r,
        HAS_ROW_TENSOR: tl.constexpr,
        IS_LOW_PREC: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_d = tl.program_id(1)
        if pid_n >= N:
            return

        if HAS_ROW_TENSOR:
            r = tl.load(row_ptr + pid_n).to(tl.int64)
        else:
            r = tl.full([], row_scalar, tl.int64)

        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask = offs_d < D

        h_offs = pid_n.to(tl.int64) * stride_h_n + offs_d
        sh_offs = r * stride_shift_r + offs_d
        sc_offs = r * stride_scale_r + offs_d

        h_val = tl.load(h_ptr + h_offs, mask=mask)
        sc_val = tl.load(scale_ptr + sc_offs, mask=mask).to(tl.float32).to(h_val.dtype)
        sh_val = tl.load(shift_ptr + sh_offs, mask=mask).to(tl.float32).to(h_val.dtype)

        if IS_LOW_PREC:
            # Match eager PyTorch step-by-step BF16/FP16 rounding:
            # uint16 bitcast barrier prevents Triton MLIR canonicalizer from eliding
            # intermediate .to(bf16/fp16).to(fp32) round-trips.
            one_plus_s = (1.0 + sc_val.to(tl.float32)).to(h_val.dtype)
            one_plus_s = one_plus_s.to(tl.uint16, bitcast=True).to(h_val.dtype, bitcast=True)
            prod = (h_val.to(tl.float32) * one_plus_s.to(tl.float32)).to(h_val.dtype)
            prod = prod.to(tl.uint16, bitcast=True).to(h_val.dtype, bitcast=True)
            out = (prod.to(tl.float32) + sh_val.to(tl.float32)).to(h_val.dtype)
        else:
            # Separate IEEE FP32 mul then add (enable_fp_fusion=False prevents FMA contraction).
            one_plus_s = 1.0 + sc_val
            prod = h_val * one_plus_s
            out = prod + sh_val

        tl.store(h_ptr + h_offs, out, mask=mask)

    @triton.jit
    def _fused_mod_gate_kernel(
        x_ptr,
        gate_ptr,
        other_ptr,
        row_ptr,
        row_scalar,
        N,
        D,
        stride_x_n,
        stride_other_n,
        stride_gate_r,
        HAS_ROW_TENSOR: tl.constexpr,
        IS_LOW_PREC: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_d = tl.program_id(1)
        if pid_n >= N:
            return

        if HAS_ROW_TENSOR:
            r = tl.load(row_ptr + pid_n).to(tl.int64)
        else:
            r = tl.full([], row_scalar, tl.int64)

        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask = offs_d < D

        x_offs = pid_n.to(tl.int64) * stride_x_n + offs_d
        o_offs = pid_n.to(tl.int64) * stride_other_n + offs_d
        g_offs = r * stride_gate_r + offs_d

        x_val = tl.load(x_ptr + x_offs, mask=mask)
        o_val = tl.load(other_ptr + o_offs, mask=mask)
        g_val = tl.load(gate_ptr + g_offs, mask=mask).to(tl.float32).to(x_val.dtype)

        if IS_LOW_PREC:
            # PyTorch CUDA addcmul_ promotes operands to fp32 opmath_t, computes x + other * gate,
            # then rounds once to x.dtype (BF16/FP16).
            out = (x_val.to(tl.float32) + o_val.to(tl.float32) * g_val.to(tl.float32)).to(x_val.dtype)
        else:
            out = x_val + o_val * g_val

        tl.store(x_ptr + x_offs, out, mask=mask)


def eager_mod_scale_shift(h: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor, segments) -> torch.Tensor:
    """Reference eager MiniMax H3 AdaLN scale+shift matching comfy.ldm.minimax.model."""
    for a, b, row in segments:
        if b <= a:
            continue
        h[a:b].mul_(1.0 + scale[row].to(h.dtype)).add_(shift[row].to(h.dtype))
    return h


def eager_mod_gate(x: torch.Tensor, gate: torch.Tensor, other: torch.Tensor, segments) -> torch.Tensor:
    """Reference eager MiniMax H3 gated residual add matching comfy.ldm.minimax.model."""
    if getattr(comfy.model_management, "in_training", False):
        x = x.clone()
    for a, b, row in segments:
        if b <= a:
            continue
        x[a:b].addcmul_(other[a:b], gate[row].to(x.dtype))
    return x


def _can_use_triton(*tensors: torch.Tensor) -> bool:
    if not _TRITON_AVAILABLE:
        return False
    if getattr(comfy.model_management, "in_training", False):
        return False
    dev = tensors[0].device
    if dev.type != "cuda":
        return False
    for t in tensors:
        if t.device != dev or t.ndim != 2 or t.stride(-1) != 1 or t.requires_grad:
            return False
    return True


def _pick_block_d(d: int) -> int:
    if d <= 256:
        return 256
    if d <= 512:
        return 512
    return 1024


def _classify_row_index(row, n: int, *tables: torch.Tensor):
    """Return ('scalar', idx), ('tensor', row_c), or ('eager', None) for safe Triton dispatch."""
    dev = tables[0].device
    if isinstance(row, torch.Tensor):
        if row.dtype not in _INT_ROW_DTYPES:
            return "eager", None
        if row.ndim <= 1 and row.numel() == 1:
            idx = int(row.item())
        elif row.ndim == 1 and int(row.shape[0]) == n:
            if row.device != dev or not row.is_contiguous():
                row_c = row.to(device=dev).contiguous()
            else:
                row_c = row
            return "tensor", row_c
        else:
            return "eager", None
    elif isinstance(row, int) and not isinstance(row, bool):
        idx = int(row)
    else:
        return "eager", None

    # Normalize negative scalar indices safely; fall back to eager if out of bounds or mismatched table rows.
    if idx < 0:
        first_rows = int(tables[0].shape[0])
        if all(int(t.shape[0]) == first_rows for t in tables) and -first_rows <= idx < 0:
            idx += first_rows
        else:
            return "eager", None
    if any(idx < 0 or idx >= int(t.shape[0]) for t in tables):
        return "eager", None
    return "scalar", idx


def fused_mod_scale_shift(
    h: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    segments,
) -> torch.Tensor:
    """In-place AdaLN scale+shift using Triton indexed register loads (auto-falls back to eager)."""
    if (
        not _can_use_triton(h, shift, scale)
        or h.dtype not in _SUPPORTED_TRITON_DTYPES
        or shift.dtype not in _SUPPORTED_TRITON_DTYPES
        or scale.dtype not in _SUPPORTED_TRITON_DTYPES
        or shift.shape[-1] != h.shape[-1]
        or scale.shape[-1] != h.shape[-1]
    ):
        return eager_mod_scale_shift(h, shift, scale, segments)

    d = int(h.shape[1])
    if d == 0:
        return h

    block_d = _pick_block_d(d)
    grid_d = (d + block_d - 1) // block_d
    is_low_prec = h.dtype in (torch.bfloat16, torch.float16)
    stride_h_n = int(h.stride(0))
    stride_shift_r = int(shift.stride(0))
    stride_scale_r = int(scale.stride(0))
    dummy_row = h  # unused pointer when HAS_ROW_TENSOR=False

    for a, b, row in segments:
        if b <= a:
            continue
        h_seg = h[a:b]
        n = int(h_seg.shape[0])
        if n <= 0:
            continue
        kind, row_val = _classify_row_index(row, n, shift, scale)
        if kind == "eager":
            eager_mod_scale_shift(h, shift, scale, [(a, b, row)])
        elif kind == "tensor":
            _fused_mod_scale_shift_kernel[(n, grid_d)](
                h_seg,
                shift,
                scale,
                row_val,
                0,
                n,
                d,
                stride_h_n,
                stride_shift_r,
                stride_scale_r,
                HAS_ROW_TENSOR=True,
                IS_LOW_PREC=is_low_prec,
                BLOCK_D=block_d,
                **_TRITON_NO_FUSE_KW,
            )
        else:
            _fused_mod_scale_shift_kernel[(n, grid_d)](
                h_seg,
                shift,
                scale,
                dummy_row,
                row_val,
                n,
                d,
                stride_h_n,
                stride_shift_r,
                stride_scale_r,
                HAS_ROW_TENSOR=False,
                IS_LOW_PREC=is_low_prec,
                BLOCK_D=block_d,
                **_TRITON_NO_FUSE_KW,
            )
    return h


def fused_mod_gate(
    x: torch.Tensor,
    gate: torch.Tensor,
    other: torch.Tensor,
    segments,
) -> torch.Tensor:
    """In-place gated residual add using Triton indexed register loads (auto-falls back to eager)."""
    if (
        not _can_use_triton(x, gate, other)
        or x.dtype not in _SUPPORTED_TRITON_DTYPES
        or gate.dtype not in _SUPPORTED_TRITON_DTYPES
        or other.dtype != x.dtype
        or other.shape != x.shape
        or gate.shape[-1] != x.shape[-1]
    ):
        return eager_mod_gate(x, gate, other, segments)

    d = int(x.shape[1])
    if d == 0:
        return x

    block_d = _pick_block_d(d)
    grid_d = (d + block_d - 1) // block_d
    is_low_prec = x.dtype in (torch.bfloat16, torch.float16)
    stride_x_n = int(x.stride(0))
    stride_o_n = int(other.stride(0))
    stride_gate_r = int(gate.stride(0))
    dummy_row = x

    for a, b, row in segments:
        if b <= a:
            continue
        x_seg = x[a:b]
        o_seg = other[a:b]
        n = int(x_seg.shape[0])
        if n <= 0:
            continue
        kind, row_val = _classify_row_index(row, n, gate)
        if kind == "eager":
            eager_mod_gate(x, gate, other, [(a, b, row)])
        elif kind == "tensor":
            _fused_mod_gate_kernel[(n, grid_d)](
                x_seg,
                gate,
                o_seg,
                row_val,
                0,
                n,
                d,
                stride_x_n,
                stride_o_n,
                stride_gate_r,
                HAS_ROW_TENSOR=True,
                IS_LOW_PREC=is_low_prec,
                BLOCK_D=block_d,
                **_TRITON_FUSE_KW,
            )
        else:
            _fused_mod_gate_kernel[(n, grid_d)](
                x_seg,
                gate,
                o_seg,
                dummy_row,
                row_val,
                n,
                d,
                stride_x_n,
                stride_o_n,
                stride_gate_r,
                HAS_ROW_TENSOR=False,
                IS_LOW_PREC=is_low_prec,
                BLOCK_D=block_d,
                **_TRITON_FUSE_KW,
            )
    return x


def apply_fused_modulation(model, *, enable: bool = True):
    """Patch a cloned MiniMax H3 ModelPatcher to use fused Triton AdaLN modulation."""
    if not enable:
        return model

    m = model.clone()
    dm = m.get_model_object("diffusion_model")
    if getattr(dm, "_run_blocks", None) is None:
        raise ValueError("MiniMaxH3FusedModulation requires a MiniMax H3 model")

    import comfy.ldm.minimax.model as mm_model

    if not (hasattr(mm_model, "_mod_scale_shift") and hasattr(mm_model, "_mod_gate")):
        logger.warning(
            "MiniMaxH3FusedModulation: comfy.ldm.minimax.model missing _mod_scale_shift/_mod_gate; "
            "returning model unchanged."
        )
        return model

    if not _TRITON_AVAILABLE:
        logger.info("MiniMaxH3FusedModulation: Triton not available; will run eager fallback.")

    def diffusion_model_wrapper(executor, x, timestep, context, transformer_options={}, **kwargs):
        prev_scale_shift = getattr(mm_model, "_mod_scale_shift", None)
        prev_gate = getattr(mm_model, "_mod_gate", None)
        mm_model._mod_scale_shift = fused_mod_scale_shift
        mm_model._mod_gate = fused_mod_gate
        try:
            return executor(x, timestep, context, transformer_options, **kwargs)
        finally:
            if prev_scale_shift is not None:
                mm_model._mod_scale_shift = prev_scale_shift
            if prev_gate is not None:
                mm_model._mod_gate = prev_gate

    m.remove_wrappers_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, _DIFFUSION_WRAPPER_KEY)
    m.add_wrapper_with_key(
        comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL,
        _DIFFUSION_WRAPPER_KEY,
        diffusion_model_wrapper,
    )
    return m


class MiniMaxH3FusedModulation(io.ComfyNode):
    """Bit-exact Triton AdaLN modulation fusion for MiniMax H3 DiT blocks."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MiniMaxH3FusedModulation",
            display_name="MiniMax H3 Fused Modulation",
            category="shini/minimax",
            description=(
                "Replaces eager per-token AdaLN scale/shift/gate gathers in MiniMax H3 DiT blocks "
                "with bit-exact Triton kernels indexing modulation rows in registers. Eliminates "
                "300 full-sequence [L_vid, 5376] allocations per step (-2.0 to -3.8 GiB peak VRAM). "
                "Wire inline on the MODEL chain before MiniMaxH3MaskTokenSkip."
            ),
            search_aliases=["minimax", "adaln", "fused", "modulation", "triton", "vram", "h3"],
            inputs=[
                io.Model.Input(
                    "model",
                    tooltip="MiniMax H3 MODEL (wire inline before MiniMaxH3MaskTokenSkip).",
                ),
                io.Boolean.Input(
                    "enable",
                    default=True,
                    tooltip="Enable bit-exact Triton AdaLN fusion (auto-falls back to eager if Triton/CUDA unavailable).",
                ),
            ],
            outputs=[
                io.Model.Output(
                    "model",
                    tooltip="Patched MiniMax H3 MODEL with fused AdaLN modulation.",
                ),
            ],
        )

    @classmethod
    def execute(cls, model, enable: bool = True) -> io.NodeOutput:
        return io.NodeOutput(apply_fused_modulation(model, enable=enable))
