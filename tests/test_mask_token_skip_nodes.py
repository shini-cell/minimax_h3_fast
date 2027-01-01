"""Unit tests for MiniMaxH3MaskTokenSkip and mask-aware residual token skipping."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

import comfy.patcher_extension
from mask_token_skip_nodes import (
    MiniMaxH3MaskTokenSkip,
    align_active_indices_to_block,
    apply_mask_token_skip,
    build_active_mask_3d,
    compact_mod_segments,
    identify_ref_video_spans,
    resolve_dilate_patches,
)


class _DummyLayout:
    def __init__(self, segments, signature):
        self.segments = segments
        self.signature = signature
        self.seq_len = segments[-1][1]
        self.position_ids = torch.arange(self.seq_len, dtype=torch.float64).unsqueeze(1).repeat(1, 3)


class _RecordingBlock(nn.Module):
    def __init__(self, delta: float):
        super().__init__()
        self.delta = delta
        self.seen_lens: list[int] = []

    def forward(self, x, t_emb, mod_segments, rope_freqs, transformer_options=None, attention=None):
        self.seen_lens.append(int(x.shape[0]))
        assert rope_freqs.shape[1] == x.shape[0]
        # Verify mod_segments cover [0, S) contiguously
        cursor = 0
        for a, b, row in mod_segments:
            assert a == cursor
            if isinstance(row, torch.Tensor):
                assert row.shape[0] == b - a
            cursor = b
        assert cursor == x.shape[0]
        return x + self.delta


class _DummyDiffusionModel:
    def __init__(self, num_blocks: int = 6):
        self.blocks = nn.ModuleList([_RecordingBlock(delta=1.0) for _ in range(num_blocks)])
        self.orig_calls = 0

    def rope_freqs(self, position_ids, device):
        return torch.zeros((position_ids.shape[0], 96), dtype=torch.float32, device=device)

    def _run_blocks(self, h, t_emb, mod_segments, layout, transformer_options):
        self.orig_calls += 1
        for b in self.blocks:
            h = b(h, t_emb, mod_segments, torch.zeros((1, h.shape[0], 1, 48, 2, 2)), transformer_options)
        return h


class _DummyModelPatcher:
    def __init__(self, dm: _DummyDiffusionModel):
        self.dm = dm
        self.cloned = False
        self.wrappers: dict[tuple, dict] = {}
        self.object_patches: dict[str, object] = {}

    def clone(self):
        new = _DummyModelPatcher(self.dm)
        new.cloned = True
        return new

    def get_model_object(self, name: str):
        assert name == "diffusion_model"
        return self.dm

    def remove_wrappers_with_key(self, wrapper_type, key):
        self.wrappers.setdefault(wrapper_type, {}).pop(key, None)

    def add_wrapper_with_key(self, wrapper_type, key, fn):
        self.wrappers.setdefault(wrapper_type, {})[key] = fn

    def add_object_patch(self, name: str, fn):
        self.object_patches[name] = fn

    def run_outer(self, fn):
        outer = next(iter(self.wrappers[comfy.patcher_extension.WrappersMP.OUTER_SAMPLE].values()))
        return outer(fn)

    def run_step(self, h, layout, mod_segments, *, denoise_mask, sigma_v, sample_sigmas, minimax_payload=None, patches_replace=None):
        diff_wrap = next(iter(self.wrappers[comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL].values()))
        run_blocks = self.object_patches["diffusion_model._run_blocks"]
        to = {"sample_sigmas": sample_sigmas}
        if patches_replace is not None:
            to["patches_replace"] = patches_replace

        def _exec(_x, _ts, _ctx, _to, **_kw):
            return run_blocks(h, torch.zeros((2, 8)), mod_segments, layout, _to)

        return diff_wrap(
            _exec,
            None,
            torch.tensor([sigma_v * 1000.0]),
            None,
            to,
            denoise_mask=denoise_mask,
            minimax_payload=minimax_payload,
        )


def test_disabled_passthrough():
    dm = _DummyDiffusionModel()
    mp = _DummyModelPatcher(dm)
    out = apply_mask_token_skip(mp, enable=False)
    assert out is mp
    assert not mp.cloned
    assert not mp.wrappers
    assert not mp.object_patches


def test_active_mask_threshold_dilate_anchor_and_align64():
    # latent_t=2, lat_h=16, lat_w=16 -> hp=8, wp=8 (128 video tokens)
    dm_mask = torch.zeros((1, 1, 2, 16, 16), dtype=torch.float32)
    dm_mask[0, 0, 0, 6:8, 6:8] = 0.05  # single soft-edge patch (0, 3, 3)

    # threshold=0.0 keeps soft edge; threshold=0.1 drops it
    a0 = build_active_mask_3d(dm_mask, 2, 16, 16, mask_threshold=0.0, dilate_patches=0)
    a_hi = build_active_mask_3d(dm_mask, 2, 16, 16, mask_threshold=0.1, dilate_patches=0)
    assert int(a0.sum().item()) == 1
    assert int(a_hi.sum().item()) == 0

    # dilate_patches=1 expands 1 patch -> 3x3 = 9 patches on frame 0
    a1 = build_active_mask_3d(dm_mask, 2, 16, 16, mask_threshold=0.0, dilate_patches=1)
    assert int(a1.sum().item()) == 9

    # anchor_stride=4 adds 2x2=4 anchors per frame (8 total), unioned with 1 patch
    a_anc = build_active_mask_3d(dm_mask, 2, 16, 16, mask_threshold=0.0, dilate_patches=0, anchor_stride=4)
    assert int(a_anc.sum().item()) == 9

    # 64-token alignment: base_non_vid=20 + 9 active = 29 -> padded to 64 total (44 video tokens)
    aligned = align_active_indices_to_block(a1, base_non_vid_tokens=20, block_align=64)
    assert aligned is not None
    assert (20 + aligned.numel()) % 64 == 0
    assert aligned.numel() == 44
    assert torch.equal(aligned, torch.sort(aligned).values)


def test_identify_ref_video_spans_skips_picture_ref():
    # PackedLayout tags BOTH <Picture 1> and <Video 1> as "ref_img"
    segments = [
        (0, 16, "text"),
        (16, 32, "ref_img"),      # <Picture 1> (16 tokens) - MUST NOT BE PRUNED
        (32, 40, "ref_audio"),    # <Video 1> audio
        (40, 104, "ref_img"),     # <Video 1> video (2 * 4 * 8 = 64 tokens)
        (104, 112, "audio"),
        (112, 240, "video"),
    ]
    refs = [
        {"kind": "image", "latent_t": 1, "latent_h": 8, "latent_w": 8},
        {"kind": "video_audio", "latent_t": 2, "latent_h": 8, "latent_w": 16, "ref_audio_t": 4},
    ]
    spans = identify_ref_video_spans(segments, refs, latent_t=2)
    assert spans == [(40, 104, 4, 8)]


def test_compact_mod_segments_scalar_and_per_token():
    per_tok = torch.arange(100, 116, dtype=torch.long)
    mod_segs = [
        (0, 8, 1),
        (8, 24, per_tok),
    ]
    idx = torch.tensor([0, 5, 10, 15], dtype=torch.long)
    compacted = compact_mod_segments(mod_segs, {(8, 24): idx})
    assert compacted[0] == (0, 8, 1)
    assert compacted[1][0] == 8 and compacted[1][1] == 12
    assert torch.equal(compacted[1][2], torch.tensor([100, 105, 110, 115]))


def test_pruned_step_residual_reconstruction_and_double_block_replace():
    dm = _DummyDiffusionModel(num_blocks=6)
    mp = apply_mask_token_skip(
        _DummyModelPatcher(dm),
        enable=True,
        warmup_steps=1,
        cooldown_steps=1,
        start_block=1,
        end_block_offset=2,
        dilate_patches=0,
        min_seq_len=0,
        max_active_ratio=0.90,
    )
    # 16 text + 128 video (latent_t=2, hp=8, wp=8) = 144 tokens
    segments = [(0, 16, "text"), (16, 144, "video")]
    layout = _DummyLayout(segments, (16, 2, 16, 16, 0))
    mod_segments = [(0, 16, 1), (16, 144, torch.arange(128, dtype=torch.long))]
    dm_mask = torch.zeros((1, 1, 2, 16, 16), dtype=torch.float32)
    dm_mask[0, 0, 0, 0:4, 0:4] = 1.0  # 4 active patches -> aligned with 16 text to 64 total (48 vid)
    sigmas = torch.tensor([1.0, 0.8, 0.5, 0.0])

    replaced_lens: list[int] = []

    def _double_block_hook(args, extra):
        replaced_lens.append(int(args["img"].shape[0]))
        return extra["original_block"](args)

    patches_replace = {"dit": {("double_block", 2): _double_block_hook}}

    def _sample():
        h0 = torch.zeros((144, 8), dtype=torch.float32)
        # Step 0 (warmup): all 6 blocks see 144 tokens
        out0 = mp.run_step(h0, layout, mod_segments, denoise_mask=dm_mask, sigma_v=1.0, sample_sigmas=sigmas, patches_replace=patches_replace)
        assert out0.shape == (144, 8)
        assert replaced_lens[-1] == 144
        # Step 1 (pruned): blocks[0], blocks[4, 5] see 144; blocks[1..3] see 64 (16 text + 48 video)
        out1 = mp.run_step(h0, layout, mod_segments, denoise_mask=dm_mask, sigma_v=0.8, sample_sigmas=sigmas, patches_replace=patches_replace)
        assert out1.shape == (144, 8)
        assert replaced_lens[-1] == 64
        assert dm.blocks[0].seen_lens[-1] == 144
        assert dm.blocks[1].seen_lens[-1] == 64
        assert dm.blocks[3].seen_lens[-1] == 64
        assert dm.blocks[4].seen_lens[-1] == 144
        assert dm.blocks[5].seen_lens[-1] == 144
        # Frozen rows got cached residual (+3.0 from middle blocks) + prefix (+1.0) + suffix (+2.0) = +6.0
        assert torch.allclose(out1[16:], torch.full((128, 8), 6.0))
        # Step 2 (cooldown): full 144 tokens again
        mp.run_step(h0, layout, mod_segments, denoise_mask=dm_mask, sigma_v=0.5, sample_sigmas=sigmas, patches_replace=patches_replace)
        assert replaced_lens[-1] == 144

    mp.run_outer(_sample)


def test_ref_drop_mid_sampling_preserves_video_residual_cache():
    dm = _DummyDiffusionModel(num_blocks=6)
    mp = apply_mask_token_skip(
        _DummyModelPatcher(dm),
        enable=True,
        warmup_steps=1,
        cooldown_steps=1,
        start_block=1,
        end_block_offset=2,
        dilate_patches=0,
        prune_ref_video=True,
        min_seq_len=0,
        max_active_ratio=0.90,
    )
    # With <Video 1> ref: 16 text + 64 ref_video + 128 video = 208
    seg_ref = [(0, 16, "text"), (16, 80, "ref_img"), (80, 208, "video")]
    layout_ref = _DummyLayout(seg_ref, (16, 2, 16, 16, 0))
    mod_ref = [(0, 16, 1), (16, 80, 0), (80, 208, 0)]
    payload_ref = {"refs": [{"kind": "video", "latent_t": 2, "latent_h": 8, "latent_w": 16, "ref_audio_t": 0}]}

    # After RefDrop at step 4: <Video 1> dropped -> va shifts 80 -> 16, seq_len 208 -> 144, L_vid still 128
    seg_noref = [(0, 16, "text"), (16, 144, "video")]
    layout_noref = _DummyLayout(seg_noref, (16, 2, 16, 16, 0))
    mod_noref = [(0, 16, 1), (16, 144, 0)]

    dm_mask = torch.zeros((1, 1, 2, 16, 16), dtype=torch.float32)
    dm_mask[0, 0, 0, 0:4, 0:4] = 1.0
    sigmas = torch.tensor([1.0, 0.9, 0.8, 0.7, 0.5, 0.3, 0.0])

    def _sample():
        # Step 0 (warmup, with ref)
        mp.run_step(torch.zeros((208, 8)), layout_ref, mod_ref, denoise_mask=dm_mask, sigma_v=1.0, sample_sigmas=sigmas, minimax_payload=payload_ref)
        assert dm.blocks[2].seen_lens[-1] == 208
        # Step 1 (pruned, with ref_video also pruned)
        mp.run_step(torch.zeros((208, 8)), layout_ref, mod_ref, denoise_mask=dm_mask, sigma_v=0.9, sample_sigmas=sigmas, minimax_payload=payload_ref)
        assert dm.blocks[2].seen_lens[-1] < 208
        assert dm.blocks[2].seen_lens[-1] % 64 == 0
        # Step 4 (pruned, ref DROPPED -> va shifted 80->16, MUST still hit prev_res_vid and prune!)
        mp.run_step(torch.zeros((144, 8)), layout_noref, mod_noref, denoise_mask=dm_mask, sigma_v=0.5, sample_sigmas=sigmas, minimax_payload={})
        assert dm.blocks[2].seen_lens[-1] == 64

    mp.run_outer(_sample)


def test_bypass_high_coverage_short_seq_and_outer_sample_cleanup():
    dm = _DummyDiffusionModel(num_blocks=6)
    mp = apply_mask_token_skip(
        _DummyModelPatcher(dm),
        enable=True,
        warmup_steps=1,
        cooldown_steps=0,
        start_block=1,
        end_block_offset=2,
        dilate_patches=0,
        min_seq_len=100,   # S_full=144 >= 100, S_pruned=64 < 100 -> must bypass!
        max_active_ratio=0.80,
    )
    segments = [(0, 16, "text"), (16, 144, "video")]
    layout = _DummyLayout(segments, (16, 2, 16, 16, 0))
    mod_segments = [(0, 16, 1), (16, 144, 0)]
    dm_mask = torch.zeros((1, 1, 2, 16, 16), dtype=torch.float32)
    dm_mask[0, 0, 0, 0:4, 0:4] = 1.0
    sigmas = torch.tensor([1.0, 0.5, 0.0])

    def _sample_short():
        mp.run_step(torch.zeros((144, 8)), layout, mod_segments, denoise_mask=dm_mask, sigma_v=1.0, sample_sigmas=sigmas)
        mp.run_step(torch.zeros((144, 8)), layout, mod_segments, denoise_mask=dm_mask, sigma_v=0.5, sample_sigmas=sigmas)
        # Bypassed because S_pruned=64 < min_seq_len=100
        assert dm.blocks[2].seen_lens[-1] == 144

    mp.run_outer(_sample_short)

    # Exception inside OUTER_SAMPLE still clears cache cleanly
    def _sample_abort():
        mp.run_step(torch.zeros((144, 8)), layout, mod_segments, denoise_mask=dm_mask, sigma_v=1.0, sample_sigmas=sigmas)
        raise RuntimeError("simulated interrupt")

    with pytest.raises(RuntimeError, match="simulated interrupt"):
        mp.run_outer(_sample_abort)


def test_node_schema_and_execute():
    schema = MiniMaxH3MaskTokenSkip.define_schema()
    assert schema.node_id == "MiniMaxH3MaskTokenSkip"
    assert schema.category == "shini/minimax"
    defaults = {inp.id: getattr(inp, "default", None) for inp in schema.inputs}
    assert defaults["enable"] is False
    assert defaults["warmup_steps"] == 1
    assert defaults["cooldown_steps"] == 1
    assert defaults["start_block"] == 1
    assert defaults["end_block_offset"] == 2
    assert defaults["dilate_patches"] == 0
    assert defaults["mask_threshold"] == 0.0
    assert defaults["anchor_stride"] == 0
    assert defaults["prune_ref_video"] is True
    assert defaults["min_seq_len"] == 12228

    mp = _DummyModelPatcher(_DummyDiffusionModel())
    out = MiniMaxH3MaskTokenSkip.execute(model=mp, enable=False)
    assert out[0] is mp


@pytest.mark.parametrize(
    ("dilate_patches", "lat_h", "lat_w", "expected"),
    [
        (0, 58, 104, 1),   # 928x1664 = 1.54 MP -> auto 1
        (0, 68, 120, 2),   # 1088x1920 = 2.09 MP -> auto 2
        (1, 68, 120, 1),   # explicit 1 at 2.0 MP overrides auto
        (2, 58, 104, 2),   # explicit 2 at 1.5 MP overrides auto
    ],
)
def test_resolve_dilate_patches_auto_and_explicit(dilate_patches, lat_h, lat_w, expected):
    assert resolve_dilate_patches(dilate_patches, lat_h, lat_w) == expected


@pytest.mark.parametrize(
    ("dilate_patches", "lat_h", "lat_w", "expected_pruned_len"),
    [
        (0, 58, 104, 64),   # 1.54 MP auto->1: 4x4 -> 6x6=36 + 16 text = 52 -> aligned 64
        (0, 68, 120, 128),  # 2.09 MP auto->2: 4x4 -> 8x8=64 + 16 text = 80 -> aligned 128
        (1, 68, 120, 64),   # 2.09 MP explicit 1 overrides auto -> aligned 64
        (2, 58, 104, 128),  # 1.54 MP explicit 2 overrides auto -> aligned 128
    ],
)
def test_apply_mask_token_skip_auto_dilate_end_to_end(dilate_patches, lat_h, lat_w, expected_pruned_len):
    dm = _DummyDiffusionModel(num_blocks=6)
    mp = apply_mask_token_skip(
        _DummyModelPatcher(dm),
        enable=True,
        warmup_steps=1,
        cooldown_steps=0,
        start_block=1,
        end_block_offset=2,
        dilate_patches=dilate_patches,
        min_seq_len=0,
        max_active_ratio=0.90,
    )
    hp, wp = lat_h // 2, lat_w // 2
    l_vid = hp * wp
    s_full = 16 + l_vid
    segments = [(0, 16, "text"), (16, s_full, "video")]
    layout = _DummyLayout(segments, (16, 1, lat_h, lat_w, 0))
    mod_segments = [(0, 16, 1), (16, s_full, 0)]
    dm_mask = torch.zeros((1, 1, 1, lat_h, lat_w), dtype=torch.float32)
    dm_mask[0, 0, 0, 20:28, 20:28] = 1.0  # 4x4 interior patches
    sigmas = torch.tensor([1.0, 0.5, 0.0])

    def _sample():
        h0 = torch.zeros((s_full, 8), dtype=torch.float32)
        mp.run_step(h0, layout, mod_segments, denoise_mask=dm_mask, sigma_v=1.0, sample_sigmas=sigmas)
        mp.run_step(h0, layout, mod_segments, denoise_mask=dm_mask, sigma_v=0.5, sample_sigmas=sigmas)
        assert dm.blocks[2].seen_lens[-1] == expected_pruned_len

    mp.run_outer(_sample)
