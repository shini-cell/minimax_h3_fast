"""Mask-aware residual-only DiT token skipping node for MiniMax H3 inpainting."""

from __future__ import annotations

from contextlib import nullcontext
import logging
from types import SimpleNamespace
import torch
import torch.nn.functional as F

import comfy.model_prefetch
import comfy.patcher_extension
from comfy.ldm.minimax.model import FRAME_PER_TOKEN, mask_row_values, rope_rotation_table
from comfy_api.latest import io

logger = logging.getLogger(__name__)

_DIFFUSION_WRAPPER_KEY = "shini_mask_token_skip"
_OUTER_WRAPPER_KEY = "shini_mask_token_skip_reset"
_SPARK_BLOCK_ALIGN = 64
_VIDEO_REF_KINDS = ("video", "video_audio")
_AUTO_DILATE_PIXEL_THRESHOLD = 1_600_000
_LATENT_SPATIAL_STRIDE = 16
_MISSING = object()


def resolve_dilate_patches(dilate_patches: int, lat_h: int, lat_w: int) -> int:
    """Resolve dilate_patches (0 = auto: 1 for <=1.6MP, 2 for >1.6MP; >=1 = explicit)."""
    d = int(dilate_patches)
    if d >= 1:
        return d
    pixel_area = (int(lat_h) * _LATENT_SPATIAL_STRIDE) * (int(lat_w) * _LATENT_SPATIAL_STRIDE)
    return 1 if pixel_area <= _AUTO_DILATE_PIXEL_THRESHOLD else 2


def _pause_malloc_graph():
    fn = getattr(comfy.model_prefetch, "pause_malloc_graph", None)
    return fn() if callable(fn) else nullcontext()


def _resolve_step_index(
    transformer_options: dict,
    sigma_v: float | None,
    fallback_counter: int,
) -> tuple[int, int | None]:
    sample_sigmas = transformer_options.get("sample_sigmas")
    if sample_sigmas is not None and isinstance(sample_sigmas, torch.Tensor) and sample_sigmas.numel() >= 2 and sigma_v is not None:
        total_steps = int(sample_sigmas.numel()) - 1
        step_idx = int((sample_sigmas[:-1].float() - float(sigma_v)).abs().argmin().item())
        return step_idx, total_steps
    return fallback_counter, None


def _pool_context_mask_to_grid(
    context_mask: torch.Tensor,
    latent_t: int,
    hp: int,
    wp: int,
    device: torch.device,
) -> torch.Tensor | None:
    """Pool pixel-space MASK [T, H, W] (or 4D [1,T,H,W] / [T,1,H,W] / [T,H,W,C]) causally to [latent_t, hp, wp] bool."""
    m = context_mask
    if m.ndim == 4:
        if m.shape[-1] in (1, 3, 4):
            m = m[..., 0]
        elif m.shape[0] == 1:
            m = m[0]
        elif m.shape[1] == 1:
            m = m[:, 0]
        else:
            return None
    if m.ndim == 2:
        m = m.unsqueeze(0)
    if m.ndim != 3:
        return None
    n_pix = int(m.shape[0])
    groups = []
    idx = 0
    k = 0
    while idx < n_pix:
        g = FRAME_PER_TOKEN[k % 5]
        groups.append((idx, min(idx + g, n_pix)))
        idx += g
        k += 1
    if len(groups) != latent_t:
        return None
    m_f = m.to(device=device, dtype=torch.float32)
    pooled_t = torch.stack([m_f[s:e].amax(dim=0) for s, e in groups], dim=0)
    pooled_hw = F.adaptive_max_pool2d(pooled_t.unsqueeze(1), (hp, wp)).squeeze(1)
    return pooled_hw > 0.0


def identify_ref_video_spans(
    segments: list[tuple[int, int, str]],
    refs: list[dict] | None,
    latent_t: int,
) -> list[tuple[int, int, int, int]]:
    """Return [(a, b, ref_hp, ref_wp)] for video/video_audio ref blocks matching latent_t.

    PackedLayout labels both image refs (<Picture 1>) and video refs (<Video 1>) as
    ``"ref_img"``. Walking ``refs`` in order guarantees image refs are never pruned.
    """
    if not refs:
        return []
    ref_img_segs = [(a, b) for a, b, kind in segments if kind == "ref_img"]
    vis_refs = [blk for blk in refs if isinstance(blk, dict) and blk.get("kind") in ("image", *_VIDEO_REF_KINDS)]
    if len(ref_img_segs) != len(vis_refs):
        return []
    matched: list[tuple[int, int, int, int]] = []
    for (a, b), blk in zip(ref_img_segs, vis_refs):
        if blk.get("kind") not in _VIDEO_REF_KINDS:
            continue
        vt = int(blk.get("latent_t", 0))
        rh = int(blk.get("latent_h", 0))
        rw = int(blk.get("latent_w", 0))
        if vt != latent_t or rh < 2 or rw < 2:
            continue
        ref_hp, ref_wp = rh // 2, rw // 2
        if (b - a) == vt * ref_hp * ref_wp:
            matched.append((a, b, ref_hp, ref_wp))
    return matched


def align_active_indices_to_block(
    active_3d: torch.Tensor,
    base_non_vid_tokens: int,
    block_align: int = _SPARK_BLOCK_ALIGN,
) -> torch.Tensor | None:
    """Flatten [T, hp, wp] bool mask to sorted 1D LongTensor, padded so total S % block_align == 0.

    Returns None if padding requires more tokens than exist in the video grid.
    """
    device = active_3d.device
    flat = active_3d.reshape(-1)
    l_vid = int(flat.numel())
    if l_vid == 0:
        return None
    active_idx = torch.nonzero(flat, as_tuple=False).reshape(-1)
    if active_idx.numel() == 0:
        active_idx = torch.zeros(1, dtype=torch.long, device=device)
        flat = flat.clone()
        flat[0] = True

    total = base_non_vid_tokens + int(active_idx.numel())
    rem = total % block_align if block_align > 1 else 0
    if rem == 0:
        return active_idx

    need = block_align - rem
    inactive_mask = ~flat
    n_inactive = int(inactive_mask.sum().item())
    if need > n_inactive:
        return None

    def _pick_uniform(cand: torch.Tensor, count: int) -> torch.Tensor:
        n = int(cand.numel())
        if n == count:
            return cand
        idx = (torch.arange(count, device=device) * (n - 1)) // max(1, count - 1)
        return cand.index_select(0, idx)

    # Prefer 1-ring spatial neighbors of active tokens first for seam stability, then uniform strided fill.
    dil1 = F.max_pool2d(active_3d.float().unsqueeze(1), kernel_size=3, stride=1, padding=1).squeeze(1) > 0.5
    ring_candidates = torch.nonzero((dil1 & (~active_3d)).reshape(-1), as_tuple=False).reshape(-1)
    chosen: list[torch.Tensor] = []
    if ring_candidates.numel() >= need:
        chosen.append(_pick_uniform(ring_candidates, need))
    else:
        if ring_candidates.numel() > 0:
            chosen.append(ring_candidates)
        rem_need = need - int(ring_candidates.numel())
        other_mask = inactive_mask.clone()
        if ring_candidates.numel() > 0:
            other_mask.index_fill_(0, ring_candidates, False)
        other_candidates = torch.nonzero(other_mask, as_tuple=False).reshape(-1)
        if other_candidates.numel() < rem_need:
            return None
        chosen.append(_pick_uniform(other_candidates, rem_need))

    merged = torch.cat([active_idx, *chosen], dim=0)
    merged, _ = torch.sort(merged)
    return merged


def build_active_mask_3d(
    denoise_mask: torch.Tensor | None,
    latent_t: int,
    lat_h: int,
    lat_w: int,
    mask_threshold: float = 0.0,
    dilate_patches: int = 1,
    anchor_stride: int = 0,
    context_mask: torch.Tensor | None = None,
    device: torch.device | None = None,
    warned_ctx: list[bool] | None = None,
) -> torch.Tensor | None:
    """Build [latent_t, hp, wp] bool active-token mask from denoise_mask (+ optional context_mask)."""
    if denoise_mask is None:
        return None
    hp, wp = lat_h // 2, lat_w // 2
    vals = mask_row_values(denoise_mask[0, 0].to(torch.float32), latent_t, lat_h, lat_w)
    if vals is None:
        return None
    active = (vals > float(mask_threshold)).reshape(latent_t, hp, wp)
    if device is not None and active.device != device:
        active = active.to(device)

    if context_mask is not None:
        ctx_3d = _pool_context_mask_to_grid(context_mask, latent_t, hp, wp, active.device)
        if ctx_3d is not None:
            active = active | ctx_3d
        elif warned_ctx is not None and not warned_ctx[0]:
            warned_ctx[0] = True
            logger.warning(
                "MiniMaxH3MaskTokenSkip: context_mask temporal length does not match window latent_t=%d; "
                "falling back to denoise_mask for this window.",
                latent_t,
            )

    if dilate_patches > 0:
        cur = active.float().unsqueeze(1)
        for _ in range(int(dilate_patches)):
            cur = F.max_pool2d(cur, kernel_size=3, stride=1, padding=1)
        active = cur.squeeze(1) > 0.5

    if anchor_stride > 0:
        active = active.clone()
        active[:, :: int(anchor_stride), :: int(anchor_stride)] = True

    return active


def compact_mod_segments(
    mod_segments: list[tuple[int, int, int | torch.Tensor]],
    pruned_spans: dict[tuple[int, int], torch.Tensor],
) -> list[tuple[int, int, int | torch.Tensor]]:
    """Remap mod_segments to compacted contiguous offsets, slicing per-token tensors on pruned spans."""
    out: list[tuple[int, int, int | torch.Tensor]] = []
    cursor = 0
    for a, b, row in mod_segments:
        idx = pruned_spans.get((a, b))
        if idx is not None:
            new_len = int(idx.numel())
            new_row = row.index_select(0, idx) if isinstance(row, torch.Tensor) else row
            out.append((cursor, cursor + new_len, new_row))
            cursor += new_len
        else:
            n = b - a
            out.append((cursor, cursor + n, row))
            cursor += n
    return out


def build_compaction_indices(
    segments: list[tuple[int, int, str]],
    pruned_spans: dict[tuple[int, int], torch.Tensor],
    device: torch.device,
) -> tuple[torch.Tensor, dict[tuple[int, int], tuple[int, int]]]:
    """Build global keep_idx [S_pruned] and map each original (a, b) -> compacted (c_a, c_b)."""
    parts: list[torch.Tensor] = []
    span_map: dict[tuple[int, int], tuple[int, int]] = {}
    cursor = 0
    for a, b, _kind in segments:
        idx = pruned_spans.get((a, b))
        if idx is not None:
            parts.append(idx + a)
            n = int(idx.numel())
        else:
            n = b - a
            parts.append(torch.arange(a, b, dtype=torch.long, device=device))
        span_map[(a, b)] = (cursor, cursor + n)
        cursor += n
    return torch.cat(parts, dim=0), span_map


class _TokenSkipState:
    """Mutable per-model closure state cleared on OUTER_SAMPLE exit."""

    def __init__(self) -> None:
        self.denoise_mask: torch.Tensor | None = None
        self.sigma_v: float | None = None
        self.minimax_payload: dict | None = None
        self.fallback_step: int = 0
        self.res_cache: dict[tuple, torch.Tensor] = {}
        self.ref_res_cache: dict[tuple, torch.Tensor] = {}
        self.warned_ctx: list[bool] = [False]

    def clear_step(self) -> None:
        self.denoise_mask = None
        self.sigma_v = None
        self.minimax_payload = None

    def clear_all(self) -> None:
        self.clear_step()
        self.fallback_step = 0
        self.res_cache.clear()
        self.ref_res_cache.clear()
        self.warned_ctx[0] = False


def _exec_block(block, i, h, t_emb, mod_segments, rope_freqs, layout, transformer_options, blocks_replace):
    transformer_options["block_index"] = i
    if ("double_block", i) in blocks_replace:
        def block_wrap(args):
            return {
                "img": block(
                    args["img"],
                    args["t_emb"],
                    args["mod_segments"],
                    args["rope_freqs"],
                    transformer_options=args["transformer_options"],
                    attention=args.get("attention"),
                )
            }

        return blocks_replace[("double_block", i)](
            {
                "img": h,
                "t_emb": t_emb,
                "mod_segments": mod_segments,
                "rope_freqs": rope_freqs,
                "layout": layout,
                "transformer_options": transformer_options,
            },
            {"original_block": block_wrap},
        )["img"]
    return block(h, t_emb, mod_segments, rope_freqs, transformer_options=transformer_options)


def apply_mask_token_skip(
    model,
    *,
    enable: bool = True,
    warmup_steps: int = 1,
    cooldown_steps: int = 1,
    start_block: int = 1,
    end_block_offset: int = 2,
    dilate_patches: int = 0,
    mask_threshold: float = 0.0,
    anchor_stride: int = 0,
    prune_ref_video: bool = True,
    max_active_ratio: float = 0.80,
    min_seq_len: int = 12228,
    context_mask: torch.Tensor | None = None,
):
    """Patch a cloned MiniMax H3 ModelPatcher with residual-only mask token skipping."""
    if not enable:
        return model

    m = model.clone()
    dm = m.get_model_object("diffusion_model")
    orig_run_blocks = getattr(dm, "_run_blocks", None)
    if orig_run_blocks is None:
        raise ValueError("MiniMaxH3MaskTokenSkip requires a MiniMax H3 model")
    state = _TokenSkipState()

    def outer_sample_wrapper(executor, *args, **kwargs):
        state.clear_all()
        try:
            return executor(*args, **kwargs)
        finally:
            state.clear_all()

    def diffusion_model_wrapper(executor, x, timestep, context, transformer_options={}, **kwargs):
        state.denoise_mask = kwargs.get("denoise_mask")
        state.minimax_payload = kwargs.get("minimax_payload")
        if timestep is not None and isinstance(timestep, torch.Tensor) and timestep.numel() > 0:
            state.sigma_v = float((timestep.flatten()[0] / 1000.0).float().clamp(min=1e-6).item())
        else:
            state.sigma_v = None
        try:
            return executor(x, timestep, context, transformer_options, **kwargs)
        finally:
            state.clear_step()

    def patched_run_blocks(h, t_emb, mod_segments, layout, transformer_options):
        num_blocks = len(dm.blocks)
        s_blk = max(0, min(int(start_block), num_blocks))
        e_blk = max(s_blk, num_blocks - max(0, int(end_block_offset)))

        # Bypass cleanly on seamless_tiling, empty middle range, or missing denoise_mask.
        if (
            transformer_options.get("seamless_tiling")
            or s_blk >= e_blk
            or state.denoise_mask is None
        ):
            return orig_run_blocks(h, t_emb, mod_segments, layout, transformer_options)

        vid_segs = [(a, b) for a, b, k in layout.segments if k == "video"]
        if not vid_segs:
            return orig_run_blocks(h, t_emb, mod_segments, layout, transformer_options)
        va, vb = vid_segs[-1]
        l_vid = vb - va
        _, latent_t, lat_h, lat_w, _ = layout.signature
        hp, wp = lat_h // 2, lat_w // 2
        if l_vid != latent_t * hp * wp:
            return orig_run_blocks(h, t_emb, mod_segments, layout, transformer_options)

        step_idx, total_steps = _resolve_step_index(transformer_options, state.sigma_v, state.fallback_step)
        state.fallback_step += 1

        # Key video residual cache on CFG branch + target video shape (never uuids)
        # so RefDrop meta_hi -> meta_low transitions within cond stay cache-hit while CFG>1 stays isolated.
        branch = tuple(transformer_options.get("cond_or_uncond", ()))
        vid_key = (branch, l_vid, latent_t, hp, wp)
        is_cooldown = total_steps is not None and step_idx >= (total_steps - int(cooldown_steps))
        is_full_step = (
            step_idx < int(warmup_steps)
            or is_cooldown
            or vid_key not in state.res_cache
        )

        device = h.device
        active_3d = None
        pruned_spans: dict[tuple[int, int], torch.Tensor] = {}
        ref_meta: list[tuple[int, int, tuple, torch.Tensor]] = []

        if not is_full_step:
            eff_dilate = resolve_dilate_patches(dilate_patches, lat_h, lat_w)
            active_3d = build_active_mask_3d(
                state.denoise_mask,
                latent_t,
                lat_h,
                lat_w,
                mask_threshold=mask_threshold,
                dilate_patches=eff_dilate,
                anchor_stride=anchor_stride,
                context_mask=context_mask,
                device=device,
                warned_ctx=state.warned_ctx,
            )
            if active_3d is None:
                is_full_step = True

        if not is_full_step and active_3d is not None:
            ref_pruned_tokens = 0
            ref_total_tokens = 0
            if prune_ref_video:
                payload = state.minimax_payload or {}
                for ref_i, (ra, rb, rhp, rwp) in enumerate(
                    identify_ref_video_spans(layout.segments, payload.get("refs"), latent_t)
                ):
                    rkey = (branch, ref_i, rb - ra, latent_t, rhp, rwp)
                    if rkey not in state.ref_res_cache:
                        continue
                    ref_act = F.adaptive_max_pool2d(active_3d.float().unsqueeze(1), (rhp, rwp)).squeeze(1) > 0.5
                    r_idx = torch.nonzero(ref_act.reshape(-1), as_tuple=False).reshape(-1)
                    if r_idx.numel() == 0:
                        r_idx = torch.zeros(1, dtype=torch.long, device=device)
                    pruned_spans[(ra, rb)] = r_idx
                    ref_meta.append((ra, rb, rkey, r_idx))
                    ref_pruned_tokens += int(r_idx.numel())
                    ref_total_tokens += rb - ra

            s_full = int(h.shape[0])
            base_non_vid = (s_full - l_vid - ref_total_tokens) + ref_pruned_tokens
            active_vid_idx = align_active_indices_to_block(active_3d, base_non_vid, _SPARK_BLOCK_ALIGN)

            if active_vid_idx is None:
                is_full_step = True
            else:
                k_vid = int(active_vid_idx.numel())
                s_pruned = base_non_vid + k_vid
                if (k_vid / float(l_vid)) > float(max_active_ratio):
                    is_full_step = True
                elif s_full >= int(min_seq_len) and s_pruned < int(min_seq_len):
                    is_full_step = True
                else:
                    pruned_spans[(va, vb)] = active_vid_idx

        angles = dm.rope_freqs(layout.position_ids, device)
        rope_freqs = rope_rotation_table(angles, h.dtype)
        blocks_replace = transformer_options.get("patches_replace", {}).get("dit", {})
        prefetch_queue = comfy.model_prefetch.make_prefetch_queue(list(dm.blocks), device, transformer_options)

        # Prefix blocks [0 .. s_blk - 1]: always 100% tokens
        for i in range(s_blk):
            block = dm.blocks[i]
            comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, device, block, malloc_scope="block")
            h = _exec_block(block, i, h, t_emb, mod_segments, rope_freqs, layout, transformer_options, blocks_replace)

        if is_full_step:
            if is_cooldown:
                for i in range(s_blk, e_blk):
                    block = dm.blocks[i]
                    comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, device, block, malloc_scope="block")
                    h = _exec_block(block, i, h, t_emb, mod_segments, rope_freqs, layout, transformer_options, blocks_replace)
            else:
                x_in_vid = h[va:vb].detach().clone()
                x_in_refs: list[tuple[int, int, tuple, torch.Tensor]] = []
                if prune_ref_video:
                    payload = state.minimax_payload or {}
                    for ref_i, (ra, rb, rhp, rwp) in enumerate(
                        identify_ref_video_spans(layout.segments, payload.get("refs"), latent_t)
                    ):
                        x_in_refs.append((ra, rb, (branch, ref_i, rb - ra, latent_t, rhp, rwp), h[ra:rb].detach().clone()))

                for i in range(s_blk, e_blk):
                    block = dm.blocks[i]
                    comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, device, block, malloc_scope="block")
                    h = _exec_block(block, i, h, t_emb, mod_segments, rope_freqs, layout, transformer_options, blocks_replace)

                with _pause_malloc_graph():
                    state.res_cache[vid_key] = (h[va:vb] - x_in_vid).detach().to(torch.bfloat16)
                    for ra, rb, rkey, x_in_r in x_in_refs:
                        state.ref_res_cache[rkey] = (h[ra:rb] - x_in_r).detach().to(torch.bfloat16)
                del x_in_vid, x_in_refs
        else:
            keep_idx, span_map = build_compaction_indices(layout.segments, pruned_spans, device)
            h_c = h.index_select(0, keep_idx)
            rope_c = rope_freqs.index_select(1, keep_idx)
            mod_c = compact_mod_segments(mod_segments, pruned_spans)
            compacted_layout = SimpleNamespace(
                segments=[
                    (span_map[(a, b)][0], span_map[(a, b)][1], k)
                    for a, b, k in layout.segments
                    if (a, b) in span_map
                ],
                seq_len=int(keep_idx.numel()),
                signature=layout.signature,
            )

            prev_layout = transformer_options.get("minimax_h3_layout", _MISSING)
            transformer_options["minimax_h3_layout"] = compacted_layout
            try:
                for i in range(s_blk, e_blk):
                    block = dm.blocks[i]
                    comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, device, block, malloc_scope="block")
                    h_c = _exec_block(
                        block, i, h_c, t_emb, mod_c, rope_c, compacted_layout, transformer_options, blocks_replace
                    )
            finally:
                if prev_layout is _MISSING:
                    transformer_options.pop("minimax_h3_layout", None)
                else:
                    transformer_options["minimax_h3_layout"] = prev_layout

            for a, b, _kind in layout.segments:
                if (a, b) not in pruned_spans:
                    ca, cb = span_map[(a, b)]
                    h[a:b].copy_(h_c[ca:cb])

            # Refresh active residual rows against pre-middle h[va:vb], then reconstruct video in-place
            v_idx = pruned_spans[(va, vb)]
            vca, vcb = span_map[(va, vb)]
            prev_res_vid = state.res_cache[vid_key]
            h_vid = h[va:vb]
            with _pause_malloc_graph():
                prev_res_vid.index_copy_(
                    0,
                    v_idx,
                    (h_c[vca:vcb] - h_vid.index_select(0, v_idx)).detach().to(prev_res_vid.dtype),
                )
            h_vid.add_(prev_res_vid)
            h_vid.index_copy_(0, v_idx, h_c[vca:vcb])

            # Refresh active residual rows & reconstruct pruned ref_video spans in-place
            for ra, rb, rkey, r_idx in ref_meta:
                rca, rcb = span_map[(ra, rb)]
                prev_res_r = state.ref_res_cache[rkey]
                h_r = h[ra:rb]
                with _pause_malloc_graph():
                    prev_res_r.index_copy_(
                        0,
                        r_idx,
                        (h_c[rca:rcb] - h_r.index_select(0, r_idx)).detach().to(prev_res_r.dtype),
                    )
                h_r.add_(prev_res_r)
                h_r.index_copy_(0, r_idx, h_c[rca:rcb])

            del h_c, rope_c

        # Suffix blocks [e_blk .. num_blocks - 1]: always 100% tokens
        for i in range(e_blk, num_blocks):
            block = dm.blocks[i]
            comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, device, block, malloc_scope="block")
            h = _exec_block(block, i, h, t_emb, mod_segments, rope_freqs, layout, transformer_options, blocks_replace)

        comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, device, None, malloc_scope="block")
        return h

    m.remove_wrappers_with_key(comfy.patcher_extension.WrappersMP.OUTER_SAMPLE, _OUTER_WRAPPER_KEY)
    m.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.OUTER_SAMPLE, _OUTER_WRAPPER_KEY, outer_sample_wrapper)
    m.remove_wrappers_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, _DIFFUSION_WRAPPER_KEY)
    m.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, _DIFFUSION_WRAPPER_KEY, diffusion_model_wrapper)
    m.add_object_patch("diffusion_model._run_blocks", patched_run_blocks)
    return m


class MiniMaxH3MaskTokenSkip(io.ComfyNode):
    """Residual-only mask-aware DiT token skipping for MiniMax H3 inpainting."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MiniMaxH3MaskTokenSkip",
            display_name="MiniMax H3 Mask Token Skip",
            category="shini/minimax",
            description=(
                "Skips frozen background tokens inside middle MiniMax H3 DiT blocks (blocks[1..47]) "
                "using 1-bank bf16 residual caching. Wire after H3SLAAttention and before MiniMaxH3V2V. "
                "When prune_ref_video=True with H3SLAAttention, requires protect_audio=False and reference_protection='Off'."
            ),
            search_aliases=["minimax", "token skip", "mask skip", "speedup", "h3", "inpaint"],
            inputs=[
                io.Model.Input(
                    "model",
                    tooltip="MiniMax H3 MODEL (wire after H3SLAAttention and before MiniMaxH3V2V).",
                ),
                io.Boolean.Input(
                    "enable",
                    default=True,
                    tooltip="Enable mask-aware token skipping. False returns model untouched.",
                ),
                io.Int.Input(
                    "warmup_steps",
                    default=1,
                    min=1,
                    max=4,
                    advanced=True,
                    tooltip="Full-token initial steps to populate the residual cache.",
                ),
                io.Int.Input(
                    "cooldown_steps",
                    default=1,
                    min=0,
                    max=3,
                    advanced=True,
                    tooltip="Full-token final steps for seam and detail refinement.",
                ),
                io.Int.Input(
                    "start_block",
                    default=1,
                    min=0,
                    max=10,
                    advanced=True,
                    tooltip="First DiT block eligible for compaction (blocks[0..start_block-1] stay 100%).",
                ),
                io.Int.Input(
                    "end_block_offset",
                    default=2,
                    min=0,
                    max=10,
                    advanced=True,
                    tooltip="Trailing DiT blocks kept at 100% tokens (default 2 -> blocks[48, 49]).",
                ),
                io.Int.Input(
                    "dilate_patches",
                    default=0,
                    min=0,
                    max=2,
                    tooltip="2D spatial dilation in 32x32 px DiT patches. 0 = auto (1 for <=1.6MP, 2 for >1.6MP); >=1 = explicit ring count.",
                ),
                io.Float.Input(
                    "mask_threshold",
                    default=0.0,
                    min=0.0,
                    max=0.5,
                    step=0.01,
                    advanced=True,
                    tooltip="Token is active when denoise_mask > threshold (0.0 preserves all soft feather edges).",
                ),
                io.Int.Input(
                    "anchor_stride",
                    default=0,
                    min=0,
                    max=8,
                    advanced=True,
                    tooltip="Optional uniform background anchor stride (0 = off, 4 = ~6% sparse anchors).",
                ),
                io.Boolean.Input(
                    "prune_ref_video",
                    default=True,
                    tooltip=(
                        "Also skip background tokens in <Video 1> ref stream (never prunes <Picture 1>). "
                        "With H3SLAAttention, requires protect_audio=False and reference_protection='Off'."
                    ),
                ),
                io.Float.Input(
                    "max_active_ratio",
                    default=0.80,
                    min=0.20,
                    max=1.00,
                    step=0.05,
                    advanced=True,
                    tooltip="Bypass pruning for the step when active video token ratio exceeds this value.",
                ),
                io.Int.Input(
                    "min_seq_len",
                    default=12228,
                    min=0,
                    max=65536,
                    step=64,
                    advanced=True,
                    tooltip="Bypass pruning if S_full >= min_seq_len and compaction would drop S_pruned below it.",
                ),
                io.Mask.Input(
                    "context_mask",
                    optional=True,
                    tooltip="Optional whole-person mask kept live in middle DiT blocks (noise_mask stays garment-only).",
                ),
            ],
            outputs=[
                io.Model.Output(
                    "model",
                    tooltip="Patched MiniMax H3 MODEL for MiniMaxH3V2V / SamplerCustomAdvanced.",
                ),
            ],
        )

    @classmethod
    def execute(
        cls,
        model,
        enable: bool = True,
        warmup_steps: int = 1,
        cooldown_steps: int = 1,
        start_block: int = 1,
        end_block_offset: int = 2,
        dilate_patches: int = 0,
        mask_threshold: float = 0.0,
        anchor_stride: int = 0,
        prune_ref_video: bool = True,
        max_active_ratio: float = 0.80,
        min_seq_len: int = 12228,
        context_mask: torch.Tensor | None = None,
    ) -> io.NodeOutput:
        return io.NodeOutput(
            apply_mask_token_skip(
                model,
                enable=enable,
                warmup_steps=warmup_steps,
                cooldown_steps=cooldown_steps,
                start_block=start_block,
                end_block_offset=end_block_offset,
                dilate_patches=dilate_patches,
                mask_threshold=mask_threshold,
                anchor_stride=anchor_stride,
                prune_ref_video=prune_ref_video,
                max_active_ratio=max_active_ratio,
                min_seq_len=min_seq_len,
                context_mask=context_mask,
            )
        )
