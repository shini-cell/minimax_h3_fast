"""Unit tests for MiniMaxH3MaskTokenSkip and mask-aware residual token skipping."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

import comfy.patcher_extension
from mask_token_skip_nodes import (
    MiniMaxH3MaskTokenSkip,
    _pool_context_mask_to_grid,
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
    def __init__(self, delta: float = 1.0, delta_fn=None):
        super().__init__()
        self.delta = delta
        self.delta_fn = delta_fn
        self.seen_lens: list[int] = []
        self.seen_layouts: list = []

    def forward(self, x, t_emb, mod_segments, rope_freqs, transformer_options=None, attention=None):
        self.seen_lens.append(int(x.shape[0]))
        self.seen_layouts.append(None if transformer_options is None else transformer_options.get("minimax_h3_layout"))
        assert rope_freqs.shape[1] == x.shape[0]
        # Verify mod_segments cover [0, S) contiguously
        cursor = 0
        for a, b, row in mod_segments:
            assert a == cursor
            if isinstance(row, torch.Tensor):
                assert row.shape[0] == b - a
            cursor = b
        assert cursor == x.shape[0]
        if self.delta_fn is not None:
            return x + self.delta_fn(x, transformer_options)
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

    def run_step(
        self,
        h,
        layout,
        mod_segments,
        *,
        denoise_mask,
        sigma_v,
        sample_sigmas,
        minimax_payload=None,
        patches_replace=None,
        extra_to: dict | None = None,
    ):
        diff_wrap = next(iter(self.wrappers[comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL].values()))
        run_blocks = self.object_patches["diffusion_model._run_blocks"]
        to = {}
        if sample_sigmas is not None:
            to["sample_sigmas"] = sample_sigmas
        if patches_replace is not None:
            to["patches_replace"] = patches_replace
        if extra_to is not None:
            to.update(extra_to)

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
    dm_mask[0, 0, 0, 0:4, 0:4] = 1.0  # 4 active patches -> dilate_patches=0 auto-dilates to 1 (9 active) -> aligned with 16 text to 64 total (48 vid)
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

    # Confirm finally: cleared res_cache (calling run_step directly past warmup without run_outer must run full)
    mp.run_step(torch.zeros((144, 8)), layout, mod_segments, denoise_mask=dm_mask, sigma_v=0.5, sample_sigmas=sigmas)
    assert dm.blocks[2].seen_lens[-1] == 144

    # High active coverage bypasses pruning via max_active_ratio
    dm_hi = _DummyDiffusionModel(num_blocks=6)
    mp_hi = apply_mask_token_skip(
        _DummyModelPatcher(dm_hi),
        enable=True,
        warmup_steps=1,
        cooldown_steps=0,
        start_block=1,
        end_block_offset=2,
        dilate_patches=1,
        min_seq_len=0,
        max_active_ratio=0.50,
    )
    dm_mask_big = torch.zeros((1, 1, 2, 16, 16), dtype=torch.float32)
    dm_mask_big[0, 0, :, :12, :] = 1.0  # >75% active (> 0.50 max_active_ratio)

    def _sample_big():
        mp_hi.run_step(torch.zeros((144, 8)), layout, mod_segments, denoise_mask=dm_mask_big, sigma_v=1.0, sample_sigmas=sigmas)
        mp_hi.run_step(torch.zeros((144, 8)), layout, mod_segments, denoise_mask=dm_mask_big, sigma_v=0.5, sample_sigmas=sigmas)
        assert dm_hi.blocks[2].seen_lens[-1] == 144

    mp_hi.run_outer(_sample_big)


def test_node_schema_and_execute():
    schema = MiniMaxH3MaskTokenSkip.define_schema()
    assert schema.node_id == "MiniMaxH3MaskTokenSkip"
    assert schema.category == "shini/minimax"
    defaults = {inp.id: getattr(inp, "default", None) for inp in schema.inputs}
    assert defaults["enable"] is True
    assert defaults["warmup_steps"] == 1
    assert defaults["cooldown_steps"] == 1
    assert defaults["start_block"] == 1
    assert defaults["end_block_offset"] == 2
    assert defaults["dilate_patches"] == 0
    assert defaults["mask_threshold"] == 0.0
    assert defaults["anchor_stride"] == 0
    assert defaults["prune_ref_video"] is True
    assert defaults["min_seq_len"] == 12228

    advanced_ids = {inp.id for inp in schema.inputs if getattr(inp, "advanced", False)}
    assert advanced_ids == {
        "warmup_steps",
        "cooldown_steps",
        "start_block",
        "end_block_offset",
        "mask_threshold",
        "anchor_stride",
        "max_active_ratio",
        "min_seq_len",
    }

    mp = _DummyModelPatcher(_DummyDiffusionModel())
    out_off = MiniMaxH3MaskTokenSkip.execute(model=mp, enable=False)
    assert out_off[0] is mp
    out_default = MiniMaxH3MaskTokenSkip.execute(model=mp)
    assert out_default[0] is not mp
    assert out_default[0].cloned is True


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


def test_cfg_cond_uncond_residual_cache_isolation():
    def _branch_delta(x, to):
        branch = tuple((to or {}).get("cond_or_uncond", ()))
        return 10.0 if branch == (1,) else 1.0

    dm = _DummyDiffusionModel(num_blocks=6)
    dm.blocks = nn.ModuleList([_RecordingBlock(delta_fn=_branch_delta) for _ in range(6)])
    mp = apply_mask_token_skip(
        _DummyModelPatcher(dm),
        enable=True,
        warmup_steps=1,
        cooldown_steps=0,
        start_block=1,
        end_block_offset=2,
        dilate_patches=0,
        min_seq_len=0,
        max_active_ratio=0.90,
    )
    segments = [(0, 16, "text"), (16, 144, "video")]
    layout = _DummyLayout(segments, (16, 2, 16, 16, 0))
    mod_segments = [(0, 16, 1), (16, 144, 0)]
    dm_mask = torch.zeros((1, 1, 2, 16, 16), dtype=torch.float32)
    dm_mask[0, 0, 0, 0:4, 0:4] = 1.0
    sigmas = torch.tensor([1.0, 0.8, 0.5, 0.0])

    def _sample():
        h0 = torch.zeros((144, 8), dtype=torch.float32)
        # Step 0 (warmup): populate separate caches for cond [0] (+1/block) and uncond [1] (+10/block)
        out_c0 = mp.run_step(
            h0, layout, mod_segments, denoise_mask=dm_mask, sigma_v=1.0, sample_sigmas=sigmas,
            extra_to={"cond_or_uncond": [0], "uuids": ["cond-hi"]},
        )
        out_u0 = mp.run_step(
            h0, layout, mod_segments, denoise_mask=dm_mask, sigma_v=1.0, sample_sigmas=sigmas,
            extra_to={"cond_or_uncond": [1], "uuids": ["uncond-hi"]},
        )
        assert dm.blocks[2].seen_lens[-2:] == [144, 144]
        assert torch.allclose(out_c0[16:], torch.full((128, 8), 6.0))
        assert torch.allclose(out_u0[16:], torch.full((128, 8), 60.0))

        # Step 1 (pruned): cond and uncond use their own isolated caches; changing uuids still cache-hits
        out_c1 = mp.run_step(
            h0, layout, mod_segments, denoise_mask=dm_mask, sigma_v=0.8, sample_sigmas=sigmas,
            extra_to={"cond_or_uncond": [0], "uuids": ["cond-low"]},
        )
        out_u1 = mp.run_step(
            h0, layout, mod_segments, denoise_mask=dm_mask, sigma_v=0.8, sample_sigmas=sigmas,
            extra_to={"cond_or_uncond": [1], "uuids": ["uncond-low"]},
        )
        assert dm.blocks[2].seen_lens[-2:] == [64, 64]
        # Cond frozen rows: prefix(1) + cached middle(3) + suffix(2) = 6.0
        assert torch.allclose(out_c1[16:], torch.full((128, 8), 6.0))
        # Uncond frozen rows: prefix(10) + cached middle(30) + suffix(20) = 60.0
        assert torch.allclose(out_u1[16:], torch.full((128, 8), 60.0))

    mp.run_outer(_sample)


def test_multi_ref_video_cache_key_isolation():
    def _span_delta(x, to):
        # Differentiate ref0 vs ref1 by their segment position in layout
        ly = to["minimax_h3_layout"]
        d = torch.ones_like(x)
        ref_seen = 0
        for a, b, k in ly.segments:
            if k == "ref_img":
                d[a:b] = 2.0 if ref_seen == 0 else 7.0
                ref_seen += 1
        return d

    dm = _DummyDiffusionModel(num_blocks=6)
    dm.blocks = nn.ModuleList([_RecordingBlock(delta_fn=_span_delta) for _ in range(6)])
    mp = apply_mask_token_skip(
        _DummyModelPatcher(dm),
        enable=True,
        warmup_steps=1,
        cooldown_steps=0,
        start_block=1,
        end_block_offset=2,
        dilate_patches=0,
        prune_ref_video=True,
        min_seq_len=0,
        max_active_ratio=0.90,
    )
    # Two identical-shape ref_video spans: [16..80) and [80..144)
    segments = [(0, 16, "text"), (16, 80, "ref_img"), (80, 144, "ref_img"), (144, 272, "video")]
    layout = _DummyLayout(segments, (16, 2, 16, 16, 0))
    mod_segments = [(0, 16, 1), (16, 80, 0), (80, 144, 0), (144, 272, 0)]
    payload = {
        "refs": [
            {"kind": "video", "latent_t": 2, "latent_h": 8, "latent_w": 16, "ref_audio_t": 0},
            {"kind": "video", "latent_t": 2, "latent_h": 8, "latent_w": 16, "ref_audio_t": 0},
        ]
    }
    dm_mask = torch.zeros((1, 1, 2, 16, 16), dtype=torch.float32)
    dm_mask[0, 0, 0, 0:4, 0:4] = 1.0
    sigmas = torch.tensor([1.0, 0.5, 0.0])

    def _sample():
        h0 = torch.zeros((272, 8), dtype=torch.float32)
        out0 = mp.run_step(
            h0, layout, mod_segments, denoise_mask=dm_mask, sigma_v=1.0, sample_sigmas=sigmas,
            minimax_payload=payload, extra_to={"minimax_h3_layout": layout},
        )
        assert torch.allclose(out0[16:80], torch.full((64, 8), 12.0))
        assert torch.allclose(out0[80:144], torch.full((64, 8), 42.0))

        out1 = mp.run_step(
            h0, layout, mod_segments, denoise_mask=dm_mask, sigma_v=0.5, sample_sigmas=sigmas,
            minimax_payload=payload, extra_to={"minimax_h3_layout": layout},
        )
        assert dm.blocks[2].seen_lens[-1] < 272
        assert dm.blocks[2].seen_lens[-1] % 64 == 0
        # Ref 0 frozen rows stay +12.0 (2*6), Ref 1 frozen rows stay +42.0 (7*6) — no key collision
        assert torch.allclose(out1[16:80], torch.full((64, 8), 12.0))
        assert torch.allclose(out1[80:144], torch.full((64, 8), 42.0))

    mp.run_outer(_sample)


def test_compacted_layout_proxy_passed_and_restored():
    dm = _DummyDiffusionModel(num_blocks=6)
    mp = apply_mask_token_skip(
        _DummyModelPatcher(dm),
        enable=True,
        warmup_steps=1,
        cooldown_steps=0,
        start_block=1,
        end_block_offset=2,
        dilate_patches=0,
        min_seq_len=0,
        max_active_ratio=0.90,
    )
    segments = [(0, 16, "text"), (16, 144, "video")]
    layout = _DummyLayout(segments, (16, 2, 16, 16, 0))
    mod_segments = [(0, 16, 1), (16, 144, 0)]
    dm_mask = torch.zeros((1, 1, 2, 16, 16), dtype=torch.float32)
    dm_mask[0, 0, 0, 0:4, 0:4] = 1.0
    sigmas = torch.tensor([1.0, 0.8, 0.5, 0.0])

    hook_layouts = []

    def _double_block_hook(args, extra):
        hook_layouts.append((args["layout"], args["transformer_options"].get("minimax_h3_layout")))
        return extra["original_block"](args)

    patches_replace = {"dit": {("double_block", 2): _double_block_hook}}
    to_with_layout = {"minimax_h3_layout": layout}

    def _sample():
        h0 = torch.zeros((144, 8), dtype=torch.float32)
        mp.run_step(
            h0, layout, mod_segments, denoise_mask=dm_mask, sigma_v=1.0, sample_sigmas=sigmas,
            patches_replace=patches_replace, extra_to=to_with_layout,
        )
        # Step 1 (pruned): verify middle blocks get compacted layout and prefix/suffix keep original
        diff_wrap = next(iter(mp.wrappers[comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL].values()))
        run_blocks = mp.object_patches["diffusion_model._run_blocks"]
        to_live = {"sample_sigmas": sigmas, "patches_replace": patches_replace, "minimax_h3_layout": layout}

        def _exec(_x, _ts, _ctx, _to, **_kw):
            return run_blocks(h0, torch.zeros((2, 8)), mod_segments, layout, _to)

        diff_wrap(_exec, None, torch.tensor([800.0]), None, to_live, denoise_mask=dm_mask)
        assert to_live["minimax_h3_layout"] is layout
        assert dm.blocks[0].seen_layouts[-1] is layout
        mid_layout = dm.blocks[2].seen_layouts[-1]
        assert mid_layout is not layout
        assert mid_layout.seq_len == 64
        assert mid_layout.segments == [(0, 16, "text"), (16, 64, "video")]
        assert mid_layout.signature == layout.signature
        assert hook_layouts[-1][0] is mid_layout and hook_layouts[-1][1] is mid_layout
        assert dm.blocks[4].seen_layouts[-1] is layout
        assert dm.blocks[5].seen_layouts[-1] is layout

        # Exception inside middle block must still restore transformer_options["minimax_h3_layout"]
        def _boom_hook(args, extra):
            assert args["transformer_options"]["minimax_h3_layout"].seq_len == 64
            raise RuntimeError("mid-block boom")

        to_err = {
            "sample_sigmas": sigmas,
            "patches_replace": {"dit": {("double_block", 2): _boom_hook}},
            "minimax_h3_layout": layout,
        }
        with pytest.raises(RuntimeError, match="mid-block boom"):
            diff_wrap(_exec, None, torch.tensor([500.0]), None, to_err, denoise_mask=dm_mask)
        assert to_err["minimax_h3_layout"] is layout

        # Also when minimax_h3_layout was initially absent, it is removed on exit/error
        to_absent = {
            "sample_sigmas": sigmas,
            "patches_replace": {"dit": {("double_block", 2): _boom_hook}},
        }
        with pytest.raises(RuntimeError, match="mid-block boom"):
            diff_wrap(_exec, None, torch.tensor([500.0]), None, to_absent, denoise_mask=dm_mask)
        assert "minimax_h3_layout" not in to_absent

    mp.run_outer(_sample)


def test_inplace_reconstruction_and_cooldown_skips_cache_write():
    cur_delta = [1.0]
    dm = _DummyDiffusionModel(num_blocks=6)
    dm.blocks = nn.ModuleList([_RecordingBlock(delta_fn=lambda x, to: cur_delta[0]) for _ in range(6)])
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
    segments = [(0, 16, "text"), (16, 144, "video")]
    layout = _DummyLayout(segments, (16, 2, 16, 16, 0))
    mod_segments = [(0, 16, 1), (16, 144, 0)]
    dm_mask = torch.zeros((1, 1, 2, 16, 16), dtype=torch.float32)
    dm_mask[0, 0, 0, 0:4, 0:4] = 1.0
    sigmas = torch.tensor([1.0, 0.8, 0.5, 0.0])  # 3 steps: 0=warmup, 1=pruned, 2=cooldown

    def _sample():
        h0 = torch.arange(144 * 8, dtype=torch.float32).reshape(144, 8) * 1e-3
        # Step 0 (warmup, delta=1.0): populates res_cache with +3.0 middle residual
        cur_delta[0] = 1.0
        mp.run_step(h0, layout, mod_segments, denoise_mask=dm_mask, sigma_v=1.0, sample_sigmas=sigmas)
        assert dm.blocks[2].seen_lens[-1] == 144

        # Step 1 (pruned, delta=5.0): active & text get 6*5=30.0, frozen get prefix(5)+cached(3)+suffix(10)=18.0
        cur_delta[0] = 5.0
        out1 = mp.run_step(h0, layout, mod_segments, denoise_mask=dm_mask, sigma_v=0.8, sample_sigmas=sigmas)
        assert dm.blocks[2].seen_lens[-1] == 64
        assert torch.allclose(out1[:16] - h0[:16], torch.full((16, 8), 30.0))
        vid_diff = out1[16:] - h0[16:]
        # Exactly 48 active rows got +30.0, 80 frozen rows got +18.0
        is_active = torch.isclose(vid_diff[:, 0], torch.tensor(30.0))
        is_frozen = torch.isclose(vid_diff[:, 0], torch.tensor(18.0))
        assert int(is_active.sum().item()) == 48
        assert int(is_frozen.sum().item()) == 80

        # Step 2 (cooldown, delta=100.0): runs full 144, skips cache write
        cur_delta[0] = 100.0
        out2 = mp.run_step(h0, layout, mod_segments, denoise_mask=dm_mask, sigma_v=0.5, sample_sigmas=sigmas)
        assert dm.blocks[2].seen_lens[-1] == 144
        assert torch.allclose(out2 - h0, torch.full((144, 8), 600.0))

        # Verify cooldown did NOT overwrite cache: a hypothetical pruned step at step 1 sees cached +15.0 on
        # previously-active rows and +3.0 on frozen rows (never +300.0 from cooldown).
        cur_delta[0] = 2.0
        out_check = mp.run_step(h0, layout, mod_segments, denoise_mask=dm_mask, sigma_v=0.8, sample_sigmas=sigmas)
        assert dm.blocks[2].seen_lens[-1] == 64
        frozen_diff = (out_check[16:] - h0[16:])[is_frozen]
        assert torch.allclose(frozen_diff, torch.full_like(frozen_diff, 2.0 + 3.0 + 4.0))

    mp.run_outer(_sample)


def test_pool_context_mask_4d_layouts():
    # latent_t=2 corresponds to 5 pixel frames (FRAME_PER_TOKEN = 1 + 4)
    base = torch.zeros((5, 16, 16), dtype=torch.float32)
    base[0, 0:4, 0:4] = 1.0
    base[4, 12:16, 12:16] = 1.0
    ref = _pool_context_mask_to_grid(base, latent_t=2, hp=8, wp=8, device=torch.device("cpu"))
    assert ref is not None and tuple(ref.shape) == (2, 8, 8)

    # [1, T, H, W], [T, 1, H, W], [T, H, W, 1], [T, H, W, 3]
    for variant in (
        base.unsqueeze(0),
        base.unsqueeze(1),
        base.unsqueeze(-1),
        base.unsqueeze(-1).expand(5, 16, 16, 3),
    ):
        pooled = _pool_context_mask_to_grid(variant, latent_t=2, hp=8, wp=8, device=torch.device("cpu"))
        assert pooled is not None
        assert torch.equal(pooled, ref)

    # Single-frame [1, H, W, 1] (latent_t=1) must use channel-last before batch-0
    f1 = torch.zeros((1, 16, 16, 1), dtype=torch.float32)
    f1[0, 0:4, 0:4, 0] = 1.0
    pooled_f1 = _pool_context_mask_to_grid(f1, latent_t=1, hp=8, wp=8, device=torch.device("cpu"))
    assert pooled_f1 is not None and tuple(pooled_f1.shape) == (1, 8, 8)
    assert int(pooled_f1.sum().item()) == 4

    # Ambiguous 4D shape returns None
    assert _pool_context_mask_to_grid(torch.zeros((2, 3, 16, 16)), 2, 8, 8, torch.device("cpu")) is None


def test_missing_sample_sigmas_still_prunes_with_cooldown():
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
    segments = [(0, 16, "text"), (16, 144, "video")]
    layout = _DummyLayout(segments, (16, 2, 16, 16, 0))
    mod_segments = [(0, 16, 1), (16, 144, 0)]
    dm_mask = torch.zeros((1, 1, 2, 16, 16), dtype=torch.float32)
    dm_mask[0, 0, 0, 0:4, 0:4] = 1.0

    def _sample():
        h0 = torch.zeros((144, 8), dtype=torch.float32)
        mp.run_step(h0, layout, mod_segments, denoise_mask=dm_mask, sigma_v=1.0, sample_sigmas=None)
        assert dm.blocks[2].seen_lens[-1] == 144
        mp.run_step(h0, layout, mod_segments, denoise_mask=dm_mask, sigma_v=0.8, sample_sigmas=None)
        assert dm.blocks[2].seen_lens[-1] == 64

    mp.run_outer(_sample)


def test_non_minimax_h3_model_raises_clear_value_error():
    class _OtherDiffusionModel:
        pass

    mp = _DummyModelPatcher(_OtherDiffusionModel())
    with pytest.raises(ValueError, match="MiniMaxH3MaskTokenSkip requires a MiniMax H3 model"):
        apply_mask_token_skip(mp, enable=True)
