"""Single-sampler MiniMax H3 reference-drop scheduling node."""

from __future__ import annotations

from comfy_api.latest import io

_VIDEO_REF_KINDS = ("video", "video_audio")


def _filter_refs(refs: list, keep_ref_images: bool) -> list:
    drop_kinds = _VIDEO_REF_KINDS if keep_ref_images else (*_VIDEO_REF_KINDS, "image")
    return [b for b in refs if not (isinstance(b, dict) and b.get("kind") in drop_kinds)]


def schedule_ref_drop(
    conditioning: list,
    drop_at_percent: float = 0.61,
    keep_ref_images: bool = True,
    enable: bool = True,
) -> list:
    """Split MiniMax H3 CONDITIONING at ``drop_at_percent`` so late steps drop ``<Video 1>`` refs.

    Uses ComfyUI's native ``start_percent`` / ``end_percent`` keys inside a single sampler,
    preserving clean ``KSamplerX0Inpaint`` latents, ``MiniMaxH3V2V`` multi-window handoffs,
    ``er_sde`` multistep state, and shared ``minimax_h3_text_source`` object identity.
    """
    if not enable or drop_at_percent >= 1.0 or not conditioning:
        return conditioning

    split = float(drop_at_percent)
    out = []

    for entry in conditioning:
        emb, meta = entry[0], entry[1]
        refs = meta.get("minimax_refs")
        if not refs:
            out.append(entry)
            continue

        kept_refs = _filter_refs(refs, keep_ref_images=keep_ref_images)
        if len(kept_refs) == len(refs):
            out.append(entry)
            continue

        if split <= 0.0:
            meta_low = dict(meta)
            if kept_refs:
                meta_low["minimax_refs"] = kept_refs
            else:
                meta_low.pop("minimax_refs", None)
            out.append([emb, meta_low])
            continue

        orig_start = float(meta.get("start_percent", 0.0))
        orig_end = float(meta.get("end_percent", 1.0))
        if orig_start >= orig_end:
            out.append(entry)
            continue

        hi_start = orig_start
        hi_end = min(orig_end, split)
        if hi_end == split:
            hi_end = min(orig_end, split - 1e-4)
        if hi_start < hi_end:
            meta_hi = dict(meta)
            meta_hi["start_percent"] = hi_start
            meta_hi["end_percent"] = hi_end
            out.append([emb, meta_hi])

        lo_start = max(orig_start, split)
        lo_end = orig_end
        if lo_start < lo_end:
            meta_low = dict(meta)
            meta_low["start_percent"] = lo_start
            meta_low["end_percent"] = lo_end
            if kept_refs:
                meta_low["minimax_refs"] = kept_refs
            else:
                meta_low.pop("minimax_refs", None)
            out.append([emb, meta_low])

    return out


class MiniMaxH3RefDropSchedule(io.ComfyNode):
    """Drop <Video 1> reference latent after a chosen sampling percent inside one sampler."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MiniMaxH3RefDropSchedule",
            display_name="MiniMax H3 Ref Drop Schedule",
            category="shini/minimax",
            description=(
                "Splits MiniMax H3 conditioning into a high-noise phase with <Video 1> reference "
                "and a low-noise phase without <Video 1> inside a single SamplerCustomAdvanced."
            ),
            search_aliases=["minimax", "ref drop", "schedule", "speedup", "h3"],
            inputs=[
                io.Conditioning.Input(
                    "conditioning",
                    tooltip="Conditioning from MiniMax H3 Reference To Video (Fast).",
                ),
                io.Boolean.Input(
                    "enable",
                    default=False,
                    tooltip="Toggle ref-drop scheduling. False passes conditioning through bit-identically.",
                ),
                io.Float.Input(
                    "drop_at_percent",
                    default=0.61,
                    min=0.0,
                    max=1.0,
                    step=0.01,
                    tooltip=(
                        "Sampling percent at which to drop <Video 1> ref (0.0 = drop on all steps, 1.0 = never drop). "
                        "beta 6-step (shift=12) midpoints: 0.39 (3+3), 0.61 (4+2), 0.82 (5+1). "
                        "manual 6-step midpoints: 0.63 (3+3), 0.83 (4+2), 0.93 (5+1)."
                    ),
                ),
                io.Boolean.Input(
                    "keep_ref_images",
                    default=True,
                    tooltip="Keep <Picture 1> image refs (and audio refs) after dropping <Video 1>.",
                ),
            ],
            outputs=[
                io.Conditioning.Output(
                    "conditioning",
                    tooltip="Scheduled conditioning for BasicGuider / SamplerCustomAdvanced.",
                ),
            ],
        )

    @classmethod
    def execute(
        cls,
        conditioning: list,
        enable: bool = False,
        drop_at_percent: float = 0.61,
        keep_ref_images: bool = True,
    ) -> io.NodeOutput:
        return io.NodeOutput(
            schedule_ref_drop(
                conditioning,
                drop_at_percent=drop_at_percent,
                keep_ref_images=keep_ref_images,
                enable=enable,
            )
        )
