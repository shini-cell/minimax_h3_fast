"""Single-node streaming pixel-mask -> latent noise_mask + AV latent packer.

Replaces the 4-node LTXVSeparateAVLatent -> MVEx_MaskToLatentSpace ->
SetLatentNoiseMask -> LTXVConcatAVLatent subgraph (#9807) and removes the
MaskVidExperiments dependency while keeping <15 MiB peak GPU VRAM via .rmk streaming.
"""

from __future__ import annotations

import logging
import math
import os
from typing import Callable

import comfy.model_management
import comfy.nested_tensor
import torch
import torch.nn.functional as F
from comfy_api.latest import io

if __package__:
    from ._ffmpeg import is_mask_stub
    from .mask_nodes import RawMaskReader, _to_3d_mask
else:
    from _ffmpeg import is_mask_stub
    from mask_nodes import RawMaskReader, _to_3d_mask

logger = logging.getLogger("MiniMaxH3InpaintLatentFast")

_TEMPORAL_REDUCE: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
    "max": lambda g: g.amax(0),
    "min": lambda g: g.amin(0),
    "mean": lambda g: g.mean(0),
    "first": lambda g: g[0],
    "last": lambda g: g[-1],
}


def _grow_spatial(mask: torch.Tensor, steps: int) -> torch.Tensor:
    """Grey dilate (+) or erode (-) each frame with a cross kernel (MVEx parity)."""
    x = mask[:, None]
    for _ in range(abs(steps)):
        if steps > 0:
            x = torch.maximum(
                F.max_pool2d(x, (3, 1), 1, (1, 0)),
                F.max_pool2d(x, (1, 3), 1, (0, 1)),
            )
        else:
            x = -torch.maximum(
                F.max_pool2d(-x, (3, 1), 1, (1, 0)),
                F.max_pool2d(-x, (1, 3), 1, (0, 1)),
            )
    return x[:, 0]


def _grow_temporal(mask: torch.Tensor, steps: int, mode: str = "both") -> torch.Tensor:
    """Grey dilate (+) or erode (-) along time (MVEx parity)."""
    t, h, w = mask.shape
    x = mask.reshape(t, h * w).transpose(0, 1)[None]
    pad = {"both": (1, 1), "forward": (1, 0), "backward": (0, 1)}[mode]
    kernel = pad[0] + pad[1] + 1
    for _ in range(abs(steps)):
        if steps > 0:
            x = F.max_pool1d(F.pad(x, pad), kernel, 1)
        else:
            x = -F.max_pool1d(F.pad(-x, pad, value=-1.0), kernel, 1)
    return x[0].transpose(0, 1).reshape(t, h, w)


def _token_snap(x: torch.Tensor, token: int, method: str) -> torch.Tensor:
    """Unify each token x token latent block so the whole DiT patch shares one value."""
    _, h, w = x.shape
    x = F.pad(x[:, None], (0, -w % token, 0, -h % token), mode="replicate")
    if method == "max":
        x = F.max_pool2d(x, token)
    elif method == "min":
        x = -F.max_pool2d(-x, token)
    elif method == "mean":
        x = F.avg_pool2d(x, token)
    else:
        x = F.interpolate(x, (x.shape[-2] // token, x.shape[-1] // token), mode="nearest-exact")
    x = x.repeat_interleave(token, dim=-2).repeat_interleave(token, dim=-1)
    return x[:, 0, :h, :w]


def _pattern_groups(pattern: list[int], t: int, drop: int = 0) -> list[tuple[int, int]]:
    """Frame ranges feeding each latent frame on a repeating causal cycle (MVEx parity)."""
    starts = [0]
    for p in pattern:
        starts.append(starts[-1] + p)
    chunk, n = starts[-1], len(pattern)
    total = n * math.ceil(t / chunk)
    if drop > 0:
        kept = max(1, total - drop)
    else:
        kept = sum(1 for k in range(total) if (k // n) * chunk + starts[k % n] < t)
    groups: list[tuple[int, int]] = []
    for k in range(kept):
        s = (k // n) * chunk + starts[k % n]
        groups.append((min(s, t - 1), min(s + pattern[k % n], t)))
    if drop > 0:
        groups[-1] = (groups[-1][0], t)
    return groups


def _manual_frame_formula(head_frames: int, head_latents: int, chunk_frames: int, chunk_latents: int):
    def formula(t: int) -> int:
        if head_frames > 0 and t <= head_frames:
            return max(1, math.ceil(t * head_latents / head_frames))
        return head_latents + (t - head_frames) // chunk_frames * chunk_latents

    return formula


def _temporal_groups(formula: Callable[[int], int], t: int) -> list[tuple[int, int]]:
    groups: list[tuple[int, int]] = []
    prev_t = 0
    prev_l = 0
    for tp in range(1, t + 1):
        latents = formula(tp)
        if latents <= prev_l:
            continue
        d = latents - prev_l
        span = tp - prev_t
        for j in range(d):
            s = prev_t + round(j * span / d)
            e = prev_t + round((j + 1) * span / d)
            if e > s:
                groups.append((s, e))
        prev_t = tp
        prev_l = latents
    if not groups:
        return [(0, t)]
    if prev_t < t:
        groups[-1] = (groups[-1][0], t)
    return groups


def _resolve_vae_geometry(vae, token_snap: bool = True):
    """Return (spatial, groups_fn_or_None, token_size, chunk_latents_or_None)."""
    if vae is None:
        raise ValueError("MiniMaxH3InpaintLatentFast requires a VAE to be connected")
    spatial = vae.spacial_compression_encode()
    inner = getattr(vae, "first_stage_model", None)
    ratio_t = getattr(inner, "vae_ratio_t", None)
    chunk_latents = getattr(inner, "tokens_chunk_size", None)
    if ratio_t is not None and chunk_latents is not None and ratio_t > 1:
        pre_pad = getattr(inner, "frame_pre_padding", 0)
        drop = getattr(inner, "token_drop", 0) or 0
        pattern = [ratio_t - pre_pad] + [ratio_t] * (chunk_latents - 1)
        token = 2 if token_snap else 1
        if max(pattern) == 1 and drop == 0:
            return spatial, None, token, chunk_latents
        return spatial, (lambda t: _pattern_groups(pattern, t, drop)), token, chunk_latents

    down = getattr(vae, "downscale_ratio", None)
    if isinstance(down, (tuple, list)) and down and callable(down[0]):
        formula = down[0]
    else:
        temporal = vae.temporal_compression_decode()
        if temporal is None or temporal <= 1:
            return spatial, None, 1, None
        formula = _manual_frame_formula(1, 1, temporal, 1)
    return spatial, (lambda t: _temporal_groups(formula, t)), 1, None


def _spatial_reduce_chunk(
    chunk: torch.Tensor,
    lh: int,
    lw: int,
    token: int,
    spatial_method: str,
    grow_spatial: int,
) -> torch.Tensor:
    """Apply optional spatial grow, spatial pool to (lh, lw), and token snap on a small chunk."""
    x = chunk
    if grow_spatial != 0:
        x = _grow_spatial(x, grow_spatial)
    x = x[:, None]
    if spatial_method == "max":
        x = F.adaptive_max_pool2d(x, (lh, lw))
    elif spatial_method == "min":
        x = -F.adaptive_max_pool2d(-x, (lh, lw))
    elif spatial_method == "mean":
        x = F.adaptive_avg_pool2d(x, (lh, lw))
    else:
        x = F.interpolate(x, (lh, lw), mode="nearest-exact")
    x = x[:, 0]
    if token > 1:
        x = _token_snap(x, token, spatial_method)
    return x


def _apply_chunk_grow(x: torch.Tensor, grow_temporal: int, chunk_latents: int | None) -> torch.Tensor:
    if grow_temporal > 0 and chunk_latents and x.shape[0] > 1:
        ahead = grow_temporal // 2
        behind = (grow_temporal - 1) // 2
        starts = list(range(0, x.shape[0], chunk_latents))
        unions = [x[s : s + chunk_latents].amax(dim=0) for s in starts]
        for i, s in enumerate(starts):
            window = unions[max(0, i - behind) : i + ahead + 1]
            x[s : s + chunk_latents] = torch.stack(window).amax(dim=0)
    return x


def _reduce_mask_streamed(
    read_slice: Callable[[int, int], torch.Tensor],
    t: int,
    h: int,
    w: int,
    spatial: int,
    groups_fn,
    token: int,
    chunk_latents: int | None,
    spatial_method: str,
    temporal_method: str,
    grow_spatial: int,
    grow_temporal: int,
    grow_temp_mode: str,
    device: torch.device,
    target_hw: tuple[int, int] | None = None,
) -> torch.Tensor:
    """Stream frames in micro-batches so peak GPU VRAM stays <15 MiB regardless of clip length."""
    if t <= 0:
        raise ValueError("Mask has 0 frames")
    lh = max(1, h // spatial)
    lw = max(1, w // spatial)
    if target_hw is not None and (lh, lw) != target_hw:
        logger.warning(
            "[MiniMaxH3InpaintLatentFast] Mask latent spatial size (%dx%d) != ref_video_latent (%dx%d); pooling to target.",
            lw, lh, target_hw[1], target_hw[0],
        )
        lh, lw = target_hw

    # Bound GPU working chunk to <= 2 frames at 1.5 MP (~12 MiB fp32) for <15 MiB peak VRAM.
    frame_bytes = max(1, h * w * 4)
    micro_b = max(1, min(4, (12 * 1024 * 1024) // frame_bytes))
    reduce_fn = _TEMPORAL_REDUCE[temporal_method]

    with torch.no_grad():
        if grow_temporal != 0 and grow_temp_mode != "chunks":
            commutes_with_pool = (
                (spatial_method == "max" and grow_temporal > 0)
                or (spatial_method == "min" and grow_temporal < 0)
            )
            if commutes_with_pool:
                # Pool spatially first into tiny [T, lh, lw] (<5 MiB at 300f 1.5 MP), then grow temporally.
                pooled = torch.empty((t, lh, lw), dtype=torch.float32, device=device)
                for s in range(0, t, micro_b):
                    e = min(s + micro_b, t)
                    c = read_slice(s, e).to(device=device, dtype=torch.float32)
                    pooled[s:e] = _spatial_reduce_chunk(c, lh, lw, token, spatial_method, grow_spatial)
                    del c
                pooled = _grow_temporal(pooled, grow_temporal, grow_temp_mode)
            else:
                # Non-commuting combo: apply _grow_spatial + _grow_temporal in pixel space over a
                # minimal rolling window matching MVEx_MaskToLatentSpace boundary semantics.
                r = abs(grow_temporal)
                pad_left = r if grow_temp_mode in ("both", "forward") else 0
                pad_right = r if grow_temp_mode in ("both", "backward") else 0
                win_dev = device if (pad_left + micro_b + pad_right) * frame_bytes <= 12 * 1024 * 1024 else torch.device("cpu")

                def _read_spatial(rs: int, re: int) -> torch.Tensor:
                    if grow_spatial == 0:
                        return read_slice(rs, re).to(device=win_dev, dtype=torch.float32)
                    if win_dev == device:
                        return _grow_spatial(read_slice(rs, re).to(device=device, dtype=torch.float32), grow_spatial)
                    parts = []
                    for cs in range(rs, re, micro_b):
                        ce = min(cs + micro_b, re)
                        c = read_slice(cs, ce).to(device=device, dtype=torch.float32)
                        parts.append(_grow_spatial(c, grow_spatial).to(device=win_dev, dtype=torch.float32))
                        del c
                    return torch.cat(parts, dim=0)

                pooled = torch.empty((t, lh, lw), dtype=torch.float32, device=device)
                win_start = 0
                win_end = 0
                win_buf: torch.Tensor | None = None
                for s in range(0, t, micro_b):
                    e = min(s + micro_b, t)
                    ws = max(0, s - pad_left)
                    we = min(t, e + pad_right)
                    if win_buf is None or ws >= win_end:
                        win_buf = _read_spatial(ws, we)
                    else:
                        keep_from = ws - win_start
                        if we > win_end:
                            win_buf = torch.cat([win_buf[keep_from:], _read_spatial(win_end, we)], dim=0)
                        else:
                            win_buf = win_buf[keep_from:]
                    win_start, win_end = ws, we
                    grown = _grow_temporal(win_buf, grow_temporal, grow_temp_mode)[s - ws : e - ws]
                    for ps in range(0, grown.shape[0], micro_b):
                        pe = min(ps + micro_b, grown.shape[0])
                        fg = grown[ps:pe].to(device=device, dtype=torch.float32)
                        pooled[s + ps : s + pe] = _spatial_reduce_chunk(fg, lh, lw, token, spatial_method, 0)
                    del grown
                del win_buf
            if groups_fn is None or t <= 1:
                return pooled.cpu()
            out = torch.stack([reduce_fn(pooled[s:e]) for s, e in groups_fn(t)])
            return out.cpu()

        if groups_fn is None or t <= 1:
            out = torch.empty((t, lh, lw), dtype=torch.float32, device=device)
            for s in range(0, t, micro_b):
                e = min(s + micro_b, t)
                c = read_slice(s, e).to(device=device, dtype=torch.float32)
                out[s:e] = _spatial_reduce_chunk(c, lh, lw, token, spatial_method, grow_spatial)
                del c
            return out.cpu()

        groups = groups_fn(t)
        out = torch.empty((len(groups), lh, lw), dtype=torch.float32, device=device)
        for gi, (s, e) in enumerate(groups):
            glen = e - s
            if glen <= micro_b:
                c = read_slice(s, e).to(device=device, dtype=torch.float32)
                g_sp = _spatial_reduce_chunk(c, lh, lw, token, spatial_method, grow_spatial)
                del c
                out[gi] = reduce_fn(g_sp)
            else:
                acc: torch.Tensor | None = None
                for ms in range(s, e, micro_b):
                    me = min(ms + micro_b, e)
                    c = read_slice(ms, me).to(device=device, dtype=torch.float32)
                    g_sp = _spatial_reduce_chunk(c, lh, lw, token, spatial_method, grow_spatial)
                    del c
                    if temporal_method == "max":
                        cur = g_sp.amax(0)
                        acc = cur if acc is None else torch.maximum(acc, cur)
                    elif temporal_method == "min":
                        cur = g_sp.amin(0)
                        acc = cur if acc is None else torch.minimum(acc, cur)
                    elif temporal_method == "mean":
                        cur = g_sp.sum(0)
                        acc = cur if acc is None else (acc + cur)
                    elif temporal_method == "first":
                        if acc is None:
                            acc = g_sp[0]
                    else:  # last
                        acc = g_sp[-1]
                assert acc is not None
                out[gi] = acc / glen if temporal_method == "mean" else acc

        if grow_temp_mode == "chunks" and grow_temporal > 0:
            out = _apply_chunk_grow(out, grow_temporal, chunk_latents)
        return out.cpu()


def _reduce_mask_tensor_or_path(
    *,
    mask: torch.Tensor | None,
    mask_path: str | None,
    vae,
    spatial_method: str,
    temporal_method: str,
    token_snap: bool,
    grow_spatial: int,
    grow_temporal: int,
    grow_temp_mode: str,
    target_thw: tuple[int, int, int] | None = None,
    binarize_threshold: float = 0.35,
) -> torch.Tensor | None:
    """Resolve mask_path (preferred) or mask tensor and reduce to latent noise_mask [T_lat, H_lat, W_lat]."""
    raw_path = str(mask_path).strip() if mask_path else ""
    use_path = False
    if raw_path:
        if os.path.isfile(raw_path):
            use_path = True
        elif not is_mask_stub(mask):
            logger.warning(
                "[MiniMaxH3InpaintLatentFast] mask_path not found (%s); falling back to mask tensor.",
                raw_path,
            )
        else:
            raise FileNotFoundError(f"MiniMaxH3InpaintLatentFast: mask_path does not exist: {raw_path}")

    reader: RawMaskReader | None = None
    if use_path:
        try:
            reader = RawMaskReader(raw_path)
        except (OSError, ValueError, EOFError) as exc:
            if not is_mask_stub(mask):
                logger.warning(
                    "[MiniMaxH3InpaintLatentFast] Corrupt/unreadable mask_path (%s: %s); falling back to mask tensor.",
                    raw_path,
                    exc,
                )
                use_path = False
                reader = None
            else:
                raise

    if not use_path and is_mask_stub(mask):
        return None

    try:
        spatial, groups_fn, token, chunk_latents = _resolve_vae_geometry(vae, token_snap=token_snap)
        if grow_temp_mode == "chunks":
            if chunk_latents is None:
                raise ValueError(
                    "grow_temp_mode 'chunks' requires a chunked encoder (e.g. stock MiniMax H3 VAE)"
                )
            if grow_temporal < 0:
                raise ValueError("grow_temp_mode 'chunks' requires grow_temporal >= 0")

        target_hw = (target_thw[1], target_thw[2]) if target_thw is not None else None

        def _run_on_device(dev: torch.device) -> torch.Tensor:
            if reader is not None:
                reader.seek(0)
                cur_pos = [0]

                def _read_rmk(s: int, e: int) -> torch.Tensor:
                    if s != cur_pos[0]:
                        reader.seek(s)
                        cur_pos[0] = s
                    chunk = reader.read_chunk(e - s)
                    cur_pos[0] = e
                    return chunk

                return _reduce_mask_streamed(
                    _read_rmk,
                    reader.frames,
                    reader.height,
                    reader.width,
                    spatial,
                    groups_fn,
                    token,
                    chunk_latents,
                    spatial_method,
                    temporal_method,
                    grow_spatial,
                    grow_temporal,
                    grow_temp_mode,
                    dev,
                    target_hw=target_hw,
                )

            assert mask is not None
            m3 = _to_3d_mask(mask)
            t, h, w = int(m3.shape[0]), int(m3.shape[1]), int(m3.shape[2])
            return _reduce_mask_streamed(
                lambda s, e: m3[s:e],
                t,
                h,
                w,
                spatial,
                groups_fn,
                token,
                chunk_latents,
                spatial_method,
                temporal_method,
                grow_spatial,
                grow_temporal,
                grow_temp_mode,
                dev,
                target_hw=target_hw,
            )

        device = comfy.model_management.get_torch_device()
        reduced: torch.Tensor | None = None
        if device.type != "cpu":
            try:
                reduced = _run_on_device(device)
            except Exception as exc:
                logger.warning(
                    "[MiniMaxH3InpaintLatentFast] mask reduction on %s failed (%s), retrying on CPU",
                    device,
                    exc,
                )
                comfy.model_management.soft_empty_cache()
        if reduced is None:
            reduced = _run_on_device(torch.device("cpu"))
    finally:
        if reader is not None:
            reader.close()

    if target_thw is not None:
        target_t = target_thw[0]
        if reduced.shape[0] > 1 and reduced.shape[0] != target_t:
            logger.warning(
                "[MiniMaxH3InpaintLatentFast] Reduced mask has %d latent frames != ref_video_latent %d; aligning.",
                reduced.shape[0],
                target_t,
            )
            if reduced.shape[0] > target_t:
                reduced = reduced[:target_t]
            else:
                pad = reduced[-1:].expand(target_t - reduced.shape[0], -1, -1)
                reduced = torch.cat([reduced, pad], dim=0)
    if binarize_threshold > 0.0:
        reduced = (reduced >= float(binarize_threshold)).to(reduced.dtype)
    return reduced


def _pack_inpaint_latent(av_latent: dict, ref_video_latent: dict, reduced_mask: torch.Tensor) -> dict:
    """Match LTXVSeparateAVLatent -> SetLatentNoiseMask -> LTXVConcatAVLatent output dict exactly."""
    ref_samples = ref_video_latent["samples"]
    batch_size = int(ref_samples.shape[0]) if isinstance(ref_samples, torch.Tensor) and ref_samples.ndim >= 1 else 1
    t_lat, h_lat, w_lat = int(reduced_mask.shape[-3]), int(reduced_mask.shape[-2]), int(reduced_mask.shape[-1])
    if batch_size > 1:
        if reduced_mask.ndim == 5 and reduced_mask.shape[0] == batch_size:
            video_noise_mask = reduced_mask
        elif reduced_mask.ndim == 4 and reduced_mask.shape[0] == batch_size:
            video_noise_mask = reduced_mask.unsqueeze(1)
        else:
            video_noise_mask = (
                reduced_mask.reshape((1, 1, t_lat, h_lat, w_lat))
                .expand((batch_size, 1, t_lat, h_lat, w_lat))
                .contiguous()
            )
    else:
        video_noise_mask = reduced_mask.reshape((-1, 1, h_lat, w_lat))
    av_samples = av_latent["samples"]

    if getattr(av_samples, "is_nested", False):
        streams = av_samples.unbind()
        audio_samples = streams[1]
        audio_noise_mask = None
        if av_latent.get("noise_mask") is not None:
            audio_noise_mask = av_latent["noise_mask"].unbind()[1]
        else:
            audio_noise_mask = torch.ones_like(audio_samples)

        output = {}
        output.update(ref_video_latent)
        output.update(av_latent)
        output["samples"] = comfy.nested_tensor.NestedTensor((ref_samples, audio_samples))
        output["noise_mask"] = comfy.nested_tensor.NestedTensor((video_noise_mask, audio_noise_mask))
        return output

    output = {}
    output.update(ref_video_latent)
    output.update(av_latent)
    output["samples"] = ref_samples
    output["noise_mask"] = video_noise_mask
    return output


class MiniMaxH3InpaintLatentFast(io.ComfyNode):
    """Streaming replacement for SeparateAV + MVEx_MaskToLatentSpace + SetLatentNoiseMask + ConcatAV."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MiniMaxH3InpaintLatentFast",
            display_name="MiniMax H3 Inpaint Latent (Fast)",
            category="model/conditioning/minimax",
            description=(
                "Applies a pixel-space mask (or disk .rmk mask_path) to ref_video_latent with "
                "MiniMax H3 causal VAE geometry ([1,4,4,4,4], 2x2 token snap) and repacks with "
                "the audio stream from av_latent. Uses <15 MiB peak GPU VRAM when streaming mask_path."
            ),
            search_aliases=["inpaint", "inpaint latent", "noise mask", "latent mask", "minimax"],
            inputs=[
                io.Latent.Input("av_latent", tooltip="Main AV or video latent from MiniMax H3 Reference to Video (Fast)."),
                io.Latent.Input("ref_video_latent", tooltip="Encoded reference video latent from MiniMax H3 Reference to Video (Fast)."),
                io.Vae.Input("vae", tooltip="Video VAE used to auto-detect causal frame cycle and spatial factor."),
                io.Mask.Input("mask", optional=True, tooltip="Optional pixel-space mask tensor (ignored when mask_path is provided)."),
                io.String.Input(
                    "mask_path",
                    force_input=True,
                    optional=True,
                    tooltip="Optional .rmk mask file from Prep Mask (Fast). Streams in <15 MiB GPU VRAM without holding the full mask in RAM.",
                ),
                io.Boolean.Input(
                    "enable",
                    default=True,
                    tooltip="Apply inpaint noise_mask. Turn off (or leave mask unwired) to pass av_latent through unchanged.",
                ),
                io.Combo.Input(
                    "spatial_method",
                    options=["max", "min", "mean", "nearest"],
                    default="mean",
                    advanced=True,
                    tooltip="How each spatial pixel block reduces to one latent pixel.",
                ),
                io.Combo.Input(
                    "temporal_method",
                    options=["max", "min", "mean", "first", "last"],
                    default="max",
                    advanced=True,
                    tooltip="How each causal frame group reduces to one latent frame.",
                ),
                io.Boolean.Input(
                    "token_snap",
                    default=False,
                    advanced=True,
                    tooltip="Unify each 2x2 latent patch token to match MiniMax H3 DiT patchify.",
                ),
                io.Int.Input(
                    "grow_spatial",
                    default=0,
                    min=-256,
                    max=256,
                    advanced=True,
                    tooltip="Grow (+) or shrink (-) mask pixels before reduction.",
                ),
                io.Int.Input(
                    "grow_temporal",
                    default=0,
                    min=-64,
                    max=64,
                    advanced=True,
                    tooltip="Grow (+) or shrink (-) mask frames before reduction.",
                ),
                io.Combo.Input(
                    "grow_temp_mode",
                    options=["both", "forward", "backward", "chunks"],
                    default="both",
                    advanced=True,
                    tooltip="Direction of grow_temporal ('chunks' grows by whole VAE encoder chunks).",
                ),
                io.Float.Input(
                    "binarize_threshold",
                    default=0.0,
                    min=0.0,
                    max=1.0,
                    step=0.05,
                    optional=True,
                    advanced=True,
                    tooltip="Snap latent noise_mask to 0/1 at this threshold to stop partial-noise mushy halos (0 = off, try 0.3-0.5).",
                ),
            ],
            outputs=[
                io.Latent.Output(display_name="latent", tooltip="Inpaint-masked AV (or plain video) latent for sampling."),
            ],
        )

    @classmethod
    def execute(
        cls,
        av_latent: dict,
        ref_video_latent: dict,
        vae,
        mask: torch.Tensor | None = None,
        mask_path: str | None = None,
        enable: bool = True,
        spatial_method: str = "mean",
        temporal_method: str = "max",
        token_snap: bool = False,
        grow_spatial: int = 0,
        grow_temporal: int = 0,
        grow_temp_mode: str = "both",
        binarize_threshold: float = 0.0,
    ) -> io.NodeOutput:
        if not enable:
            return io.NodeOutput(av_latent)

        ref_samples = ref_video_latent["samples"]
        target_thw = (
            (int(ref_samples.shape[2]), int(ref_samples.shape[3]), int(ref_samples.shape[4]))
            if isinstance(ref_samples, torch.Tensor) and ref_samples.ndim == 5
            else None
        )
        reduced = _reduce_mask_tensor_or_path(
            mask=mask,
            mask_path=mask_path,
            vae=vae,
            spatial_method=spatial_method,
            temporal_method=temporal_method,
            token_snap=token_snap,
            grow_spatial=grow_spatial,
            grow_temporal=grow_temporal,
            grow_temp_mode=grow_temp_mode,
            target_thw=target_thw,
            binarize_threshold=binarize_threshold,
        )
        if reduced is None:
            return io.NodeOutput(av_latent)
        return io.NodeOutput(_pack_inpaint_latent(av_latent, ref_video_latent, reduced))
