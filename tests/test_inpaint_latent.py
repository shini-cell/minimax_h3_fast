"""Unit tests for MiniMaxH3InpaintLatentFast parity, AV NestedTensor packing, and .rmk streaming."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import comfy.nested_tensor
import pytest
import torch

from _ffmpeg import make_mask_stub
from inpaint_latent_nodes import MiniMaxH3InpaintLatentFast
from mask_nodes import write_raw_mask_u8


class _FakeNestedTensor:
    is_nested = True

    def __init__(self, tensors):
        self.tensors = tuple(tensors)

    def unbind(self):
        return self.tensors


@pytest.fixture(autouse=True)
def _stub_nested_tensor(monkeypatch):
    monkeypatch.setattr(comfy.nested_tensor, "NestedTensor", _FakeNestedTensor, raising=False)


def _make_h3_vae():
    fsm = SimpleNamespace(vae_ratio_t=4, tokens_chunk_size=5, frame_pre_padding=3, token_drop=3)
    return SimpleNamespace(
        first_stage_model=fsm,
        spacial_compression_encode=lambda: 16,
        temporal_compression_decode=lambda: 4,
    )


def _load_mvex_node():
    mvex_path = Path(r"E:\ComfyUI\custom_nodes\MaskVidExperiments\nodes_mask_to_latent.py")
    if not mvex_path.is_file():
        pytest.skip("MaskVidExperiments not installed")
    spec = importlib.util.spec_from_file_location("_mvex_ref", mvex_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.MVEx_MaskToLatentSpaceNode


@pytest.mark.parametrize("t", [5, 22, 81, 90])
@pytest.mark.parametrize("spatial_method,temporal_method", [("max", "max"), ("min", "min"), ("mean", "mean"), ("nearest", "first"), ("max", "last")])
def test_inpaint_latent_exact_parity_with_mvex(t: int, spatial_method: str, temporal_method: str):
    mvex = _load_mvex_node()
    vae = _make_h3_vae()
    torch.manual_seed(0)
    mask = (torch.rand((t, 96, 64), dtype=torch.float32) > 0.7).float()

    ref_m = mvex.execute(
        masks=mask,
        compression={"compression": "auto"},
        spatial_method=spatial_method,
        temporal_method=temporal_method,
        grow_spatial=0,
        grow_temporal=0,
        grow_temp_mode="both",
        vae=vae,
    )[0]
    t_lat = int(ref_m.shape[0])
    av_latent = {
        "samples": comfy.nested_tensor.NestedTensor((
            torch.zeros((1, 24, t_lat, 6, 4)),
            torch.randn((1, 32, 2, 10)),
        )),
        "custom_meta": "keep_me",
    }
    ref_video_latent = {"samples": torch.randn((1, 24, t_lat, 6, 4)), "ref_meta": 42}

    out = MiniMaxH3InpaintLatentFast.execute(
        av_latent=av_latent,
        ref_video_latent=ref_video_latent,
        vae=vae,
        mask=mask,
        spatial_method=spatial_method,
        temporal_method=temporal_method,
        token_snap=True,
        grow_spatial=0,
        grow_temporal=0,
        grow_temp_mode="both",
        binarize_threshold=0.0,
    )[0]

    assert out["samples"].is_nested
    v_out, a_out = out["samples"].unbind()
    assert torch.equal(v_out, ref_video_latent["samples"])
    assert torch.equal(a_out, av_latent["samples"].unbind()[1])
    vm, am = out["noise_mask"].unbind()
    assert vm.shape == (t_lat, 1, 6, 4)
    assert am.shape == (1, 32, 2, 10)
    assert torch.equal(am, torch.ones_like(a_out))
    assert torch.allclose(vm[:, 0], ref_m, atol=1e-6)
    assert out["custom_meta"] == "keep_me"
    assert out["ref_meta"] == 42


def test_inpaint_latent_grow_and_rmk_streaming_parity(tmp_path: Path):
    mvex = _load_mvex_node()
    vae = _make_h3_vae()
    torch.manual_seed(1)
    mask = (torch.rand((22, 96, 64), dtype=torch.float32) > 0.85).float()
    rmk = tmp_path / "m.rmk"
    write_raw_mask_u8(mask, str(rmk))

    t_lat = 7
    av_latent = {
        "samples": comfy.nested_tensor.NestedTensor((
            torch.zeros((1, 24, t_lat, 6, 4)),
            torch.zeros((1, 32, 2, 8)),
        ))
    }
    ref_video_latent = {"samples": torch.ones((1, 24, t_lat, 6, 4))}

    for mode in ("both", "forward", "backward", "chunks"):
        gs, gt = 1, 1
        ref_m = mvex.execute(
            masks=mask,
            compression={"compression": "auto"},
            spatial_method="max",
            temporal_method="max",
            grow_spatial=gs,
            grow_temporal=gt,
            grow_temp_mode=mode,
            vae=vae,
        )[0]
        # Prefer mask_path even when stub mask is connected
        out_rmk = MiniMaxH3InpaintLatentFast.execute(
            av_latent=av_latent,
            ref_video_latent=ref_video_latent,
            vae=vae,
            mask=make_mask_stub(),
            mask_path=str(rmk),
            grow_spatial=gs,
            grow_temporal=gt,
            grow_temp_mode=mode,
            spatial_method="max", token_snap=True, binarize_threshold=0.35,
        )[0]
        out_ten = MiniMaxH3InpaintLatentFast.execute(
            av_latent=av_latent,
            ref_video_latent=ref_video_latent,
            vae=vae,
            mask=mask,
            grow_spatial=gs,
            grow_temporal=gt,
            grow_temp_mode=mode,
            spatial_method="max", token_snap=True, binarize_threshold=0.35,
        )[0]
        vm_rmk = out_rmk["noise_mask"].unbind()[0][:, 0]
        vm_ten = out_ten["noise_mask"].unbind()[0][:, 0]
        assert torch.equal(vm_rmk, vm_ten), f"rmk vs tensor mismatch for mode={mode}"
        assert torch.equal(vm_ten, ref_m), f"MVEx mismatch for mode={mode}"


def test_inpaint_latent_plain_video_and_passthrough(tmp_path: Path):
    vae = _make_h3_vae()
    plain_av = {"samples": torch.zeros((1, 24, 7, 4, 4))}
    ref_v = {"samples": torch.ones((1, 24, 7, 4, 4))}
    mask = torch.ones((22, 64, 64), dtype=torch.float32)

    # enable=False returns exact av_latent untouched
    assert MiniMaxH3InpaintLatentFast.execute(av_latent=plain_av, ref_video_latent=ref_v, vae=vae, mask=mask, enable=False)[0] is plain_av
    # stub mask returns exact av_latent untouched
    assert MiniMaxH3InpaintLatentFast.execute(av_latent=plain_av, ref_video_latent=ref_v, vae=vae, mask=make_mask_stub())[0] is plain_av

    # Audio OFF plain video latent attaches 4D noise_mask directly
    out = MiniMaxH3InpaintLatentFast.execute(av_latent=plain_av, ref_video_latent=ref_v, vae=vae, mask=mask)[0]
    assert isinstance(out["samples"], torch.Tensor)
    assert torch.equal(out["samples"], ref_v["samples"])
    assert out["noise_mask"].shape == (7, 1, 4, 4)

    # Missing mask_path raises with stub, falls back with real tensor
    missing = str(tmp_path / "nope.rmk")
    with pytest.raises(FileNotFoundError):
        MiniMaxH3InpaintLatentFast.execute(av_latent=plain_av, ref_video_latent=ref_v, vae=vae, mask=make_mask_stub(), mask_path=missing)
    fb = MiniMaxH3InpaintLatentFast.execute(av_latent=plain_av, ref_video_latent=ref_v, vae=vae, mask=mask, mask_path=missing)[0]
    assert fb["noise_mask"].shape == (7, 1, 4, 4)


def test_inpaint_latent_non_commuting_grow_temporal_fuzz_vs_mvex():
    mvex = _load_mvex_node()
    vae = _make_h3_vae()
    torch.manual_seed(123)
    mask = (torch.rand((22, 64, 64), dtype=torch.float32) > 0.65).float()
    ref_v = {"samples": torch.ones((1, 24, 7, 4, 4))}
    av_lat = {"samples": torch.zeros((1, 24, 7, 4, 4))}

    mismatches = 0
    max_diff = 0.0
    for spatial_method in ("max", "min", "mean", "nearest"):
        for grow_temporal in (-2, -1, 0, 1, 2):
            for mode in ("both", "forward", "backward"):
                gs = -1 if (grow_temporal == 1 and spatial_method == "mean") else 0
                ref_m = mvex.execute(
                    masks=mask,
                    compression={"compression": "auto"},
                    spatial_method=spatial_method,
                    temporal_method="max",
                    grow_spatial=gs,
                    grow_temporal=grow_temporal,
                    grow_temp_mode=mode,
                    vae=vae,
                )[0]
                got = MiniMaxH3InpaintLatentFast.execute(
                    av_latent=av_lat,
                    ref_video_latent=ref_v,
                    vae=vae,
                    mask=mask,
                    spatial_method=spatial_method,
                    temporal_method="max",
                    token_snap=True,
                    grow_spatial=gs,
                    grow_temporal=grow_temporal,
                    grow_temp_mode=mode,
                    binarize_threshold=0.0,
                )[0]["noise_mask"][:, 0]
                diff = float((got - ref_m).abs().max().item())
                if diff > 0.0:
                    mismatches += 1
                    max_diff = max(max_diff, diff)
                    raise AssertionError(
                        f"Mismatch spatial={spatial_method} gs={gs} gt={grow_temporal} mode={mode}: max_diff={diff}"
                    )
    assert mismatches == 0 and max_diff == 0.0


def test_inpaint_latent_batch_gt_1_preserves_5d():
    vae = _make_h3_vae()
    mask = torch.ones((22, 64, 64), dtype=torch.float32)

    # B=1 stays 4D [T_lat, 1, H_lat, W_lat]
    av1 = {"samples": torch.zeros((1, 24, 7, 4, 4))}
    ref1 = {"samples": torch.ones((1, 24, 7, 4, 4))}
    out1 = MiniMaxH3InpaintLatentFast.execute(av_latent=av1, ref_video_latent=ref1, vae=vae, mask=mask)[0]
    assert out1["noise_mask"].shape == (7, 1, 4, 4)

    # B=2 preserves 5D [2, 1, T_lat, H_lat, W_lat] instead of collapsing batch into temporal
    av2 = {
        "samples": comfy.nested_tensor.NestedTensor((
            torch.zeros((2, 24, 7, 4, 4)),
            torch.randn((2, 32, 2, 8)),
        ))
    }
    ref2 = {"samples": torch.ones((2, 24, 7, 4, 4))}
    out2 = MiniMaxH3InpaintLatentFast.execute(av_latent=av2, ref_video_latent=ref2, vae=vae, mask=mask)[0]
    vm2, am2 = out2["noise_mask"].unbind()
    assert vm2.shape == (2, 1, 7, 4, 4)
    assert am2.shape == (2, 32, 2, 8)


def test_inpaint_latent_binarize_threshold():
    vae = _make_h3_vae()
    mask = torch.zeros((22, 64, 64), dtype=torch.float32)
    mask[:, :32, :32] = 0.25  # below 0.4
    mask[:, 32:, 32:] = 0.65  # above 0.4
    av = {"samples": torch.zeros((1, 24, 7, 4, 4))}
    ref = {"samples": torch.ones((1, 24, 7, 4, 4))}

    soft = MiniMaxH3InpaintLatentFast.execute(av_latent=av, ref_video_latent=ref, vae=vae, mask=mask, spatial_method="max", token_snap=True, binarize_threshold=0.0)[0]["noise_mask"]
    assert float(soft[:, 0, 0, 0].mean()) == pytest.approx(0.25)
    assert float(soft[:, 0, 3, 3].mean()) == pytest.approx(0.65)

    hard = MiniMaxH3InpaintLatentFast.execute(av_latent=av, ref_video_latent=ref, vae=vae, mask=mask, spatial_method="max", token_snap=True, binarize_threshold=0.4)[0]["noise_mask"]
    assert set(hard.unique().tolist()) == {0.0, 1.0}
    assert float(hard[:, 0, 0, 0].mean()) == 0.0
    assert float(hard[:, 0, 3, 3].mean()) == 1.0


def test_inpaint_latent_boundary_1frame_empty_allwhite_odd_dims():
    vae = _make_h3_vae()

    # 1-frame input (T=1), plain video and AV NestedTensor, with grow_spatial & grow_temporal
    m1 = torch.zeros((1, 64, 64), dtype=torch.float32)
    m1[0, :32, :32] = 1.0
    av1 = {"samples": comfy.nested_tensor.NestedTensor((torch.zeros((1, 24, 1, 4, 4)), torch.randn((1, 32, 1, 4))))}
    ref1 = {"samples": torch.ones((1, 24, 1, 4, 4))}
    for mode in ("both", "chunks"):
        out1 = MiniMaxH3InpaintLatentFast.execute(
            av_latent=av1,
            ref_video_latent=ref1,
            vae=vae,
            mask=m1,
            token_snap=True,
            grow_spatial=1,
            grow_temporal=1,
            grow_temp_mode=mode,
            binarize_threshold=0.35,
        )[0]
        vm1 = out1["noise_mask"].unbind()[0]
        assert vm1.shape == (1, 1, 4, 4)
        assert float(vm1[0, 0, 1, 1]) == 1.0
        assert float(vm1[0, 0, 3, 3]) == 0.0

    # Empty (all zeros) and all-white (all ones) masks across grow/erode and threshold=0.35/1.0
    av22 = {"samples": torch.zeros((1, 24, 7, 4, 4))}
    ref22 = {"samples": torch.ones((1, 24, 7, 4, 4))}
    for fill, gs, gt, thr, exp in [
        (0.0, 2, 2, 0.35, 0.0),
        (0.0, -2, -2, 0.0, 0.0),
        (1.0, -2, -2, 0.35, 1.0),
        (1.0, 2, 2, 1.0, 1.0),
    ]:
        m_const = torch.full((22, 64, 64), fill, dtype=torch.float32)
        out_c = MiniMaxH3InpaintLatentFast.execute(
            av_latent=av22,
            ref_video_latent=ref22,
            vae=vae,
            mask=m_const,
            spatial_method="mean",
            token_snap=True,
            grow_spatial=gs,
            grow_temporal=gt,
            binarize_threshold=thr,
        )[0]["noise_mask"]
        assert out_c.shape == (7, 1, 4, 4)
        assert torch.equal(out_c, torch.full((7, 1, 4, 4), exp, dtype=torch.float32))

    # Odd dimensions (129x95 -> latent 8x5, odd width for 2x2 token_snap) and sub-stride (15x9 -> 1x1)
    for mh, mw, lh, lw in [(129, 95, 8, 5), (15, 9, 1, 1)]:
        m_odd = torch.zeros((5, mh, mw), dtype=torch.float32)
        m_odd[:, mh // 2 :, mw // 2 :] = 1.0
        av_odd = {"samples": torch.zeros((1, 24, 2, lh, lw))}
        ref_odd = {"samples": torch.ones((1, 24, 2, lh, lw))}
        for method in ("max", "min", "mean", "nearest"):
            out_odd = MiniMaxH3InpaintLatentFast.execute(
                av_latent=av_odd,
                ref_video_latent=ref_odd,
                vae=vae,
                mask=m_odd,
                spatial_method=method,
                token_snap=True,
                grow_spatial=1,
            )[0]["noise_mask"]
            assert out_odd.shape == (2, 1, lh, lw)


def test_inpaint_latent_corrupt_rmk_recovery_and_cpu_retry_seek(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import struct
    import inpaint_latent_nodes

    vae = _make_h3_vae()
    mask = torch.zeros((22, 64, 64), dtype=torch.float32)
    mask[:, 16:48, 16:48] = 1.0
    av = {"samples": torch.zeros((1, 24, 7, 4, 4))}
    ref = {"samples": torch.ones((1, 24, 7, 4, 4))}
    expected = MiniMaxH3InpaintLatentFast.execute(av_latent=av, ref_video_latent=ref, vae=vae, mask=mask)[0]["noise_mask"]

    bad_rmk = tmp_path / "corrupt.rmk"
    valid_prefix = struct.pack("<4sIII", b"RMK1", 22, 64, 64) + b"\xff" * 10
    for payload in (
        b"",
        b"RMK1\x01\x00",
        b"BAD!" + struct.pack("<III", 22, 64, 64) + b"\x00" * (22 * 64 * 64),
        struct.pack("<4sIII", b"RMK1", 0, 64, 64),
        valid_prefix,
    ):
        bad_rmk.write_bytes(payload)
        # Stub mask must raise ValueError immediately (no silent retry on non-CPU)
        init_calls = {"n": 0}
        real_reader = inpaint_latent_nodes.RawMaskReader

        def _spy_reader(p, _r=real_reader):
            init_calls["n"] += 1
            return _r(p)

        monkeypatch.setattr(inpaint_latent_nodes, "RawMaskReader", _spy_reader)
        monkeypatch.setattr(inpaint_latent_nodes.comfy.model_management, "get_torch_device", lambda: torch.device("cuda", 0))
        with pytest.raises(ValueError):
            MiniMaxH3InpaintLatentFast.execute(
                av_latent=av, ref_video_latent=ref, vae=vae, mask=make_mask_stub(), mask_path=str(bad_rmk)
            )
        assert init_calls["n"] == 1

        # Real mask tensor wired alongside corrupt .rmk recovers cleanly via fallback
        monkeypatch.setattr(inpaint_latent_nodes, "RawMaskReader", real_reader)
        fb = MiniMaxH3InpaintLatentFast.execute(
            av_latent=av, ref_video_latent=ref, vae=vae, mask=mask, mask_path=str(bad_rmk)
        )[0]["noise_mask"]
        assert torch.equal(fb, expected)

    # Valid .rmk failing mid-stream on GPU resets reader via seek(0) before CPU retry
    good_rmk = tmp_path / "good.rmk"
    write_raw_mask_u8(mask, str(good_rmk))
    real_reduce = inpaint_latent_nodes._reduce_mask_streamed
    attempts: list[tuple[torch.device, int]] = []

    def _fail_gpu_after_read(read_slice, *args, **kwargs):
        dev = args[-1]
        if dev.type == "cuda":
            _ = read_slice(0, 2)  # advance reader._pos past 0 before failing
            attempts.append((dev, 1))
            raise RuntimeError("simulated CUDA failure")
        attempts.append((dev, 2))
        return real_reduce(read_slice, *args, **kwargs)

    monkeypatch.setattr(inpaint_latent_nodes.comfy.model_management, "get_torch_device", lambda: torch.device("cuda", 0))
    monkeypatch.setattr(inpaint_latent_nodes, "_reduce_mask_streamed", _fail_gpu_after_read)
    recovered = MiniMaxH3InpaintLatentFast.execute(
        av_latent=av, ref_video_latent=ref, vae=vae, mask=make_mask_stub(), mask_path=str(good_rmk)
    )[0]["noise_mask"]
    assert [d.type for d, _ in attempts] == ["cuda", "cpu"]
    assert torch.equal(recovered, expected)
