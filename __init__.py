"""Fast native SAM 3.1 detector: shared ViT, dynamic resolution, presence gating, pruned seg head."""

from typing_extensions import override

import hashlib
import threading
import time
import torch
import torch.nn.functional as F
import comfy.model_management
import comfy.utils
from comfy.ldm.sam3.detector import box_cxcywh_to_xyxy
from comfy.ldm.sam3.sam import rope_2d
from comfy.ops import cast_to_input
from comfy_api.latest import ComfyExtension, io
from comfy_extras.nodes_sam3 import (
    _extract_text_prompts,
    _refine_mask,
)
from ._mask_cache import (
    build_cache_key,
    cache_path,
    file_size_safe,
    get_cache_epoch,
    get_cache_root,
    load_packed_masks,
    make_cache_ui,
    model_patches_key,
    register_clear_hook,
    register_mask_cache_routes,
    save_packed_masks,
    video_identity,
)
from .foreground_gate_nodes import _sam3_model_signature


def _hash_cond_list(cond_list) -> bytes:
    h = hashlib.blake2b(digest_size=16)
    for emb, mask, max_det in cond_list:
        h.update(str(tuple(emb.shape)).encode())
        h.update(emb.detach().cpu().float().contiguous().numpy().tobytes())
        if mask is not None:
            h.update(b"1")
            h.update(str(tuple(mask.shape)).encode())
            h.update(mask.detach().cpu().bool().contiguous().numpy().tobytes())
        else:
            h.update(b"0")
        h.update(str(int(max_det)).encode())
    return h.digest()


_SAM3_MASK_CACHE_LOCK = threading.Lock()
_SAM3_MASK_CACHE: tuple[tuple, torch.Tensor] | None = None


def _clear_sam3_ram_cache() -> None:
    global _SAM3_MASK_CACHE
    with _SAM3_MASK_CACHE_LOCK:
        _SAM3_MASK_CACHE = None


register_clear_hook("SAM3_DetectFast", _clear_sam3_ram_cache)


class SAM3_DetectFast(io.ComfyNode):
    """Optimized native SAM 3.1 text detector."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SAM3_DetectFast",
            display_name="SAM3 Detect (Fast)",
            category="shini/mask",
            has_intermediate_output=True,
            search_aliases=["sam3", "sam3 fast", "detect", "segment"],
            inputs=[
                io.Model.Input("model", display_name="model", tooltip="Loaded SAM 3.1 model."),
                io.Image.Input("image", display_name="image", tooltip="Video frames to detect objects in."),
                io.Conditioning.Input("conditioning", display_name="conditioning", tooltip="Text prompt conditioning for what to detect."),
                io.Float.Input(
                    "threshold",
                    display_name="threshold",
                    default=0.5,
                    min=0.0,
                    max=1.0,
                    step=0.01,
                    tooltip="Detection confidence cutoff. Lower catches more; higher reduces false matches.",
                ),
                io.Combo.Input(
                    "detect_size",
                    display_name="detect_size",
                    options=["672", "840", "1008"],
                    default="672",
                    tooltip="Working resolution. 672 is fastest; 840 is balanced; 1008 is sharpest and slowest.",
                ),
                io.String.Input(
                    "source_video_path",
                    force_input=True,
                    optional=True,
                    tooltip="Optional video file path from Load Video (Fast). Lets the disk cache stay valid when you change video resolution.",
                ),
                io.Int.Input(
                    "refine_iterations",
                    display_name="refine_iterations",
                    default=0,
                    min=0,
                    max=5,
                    advanced=True,
                    tooltip="Extra mask edge cleanup passes per detected box (0 = fastest, recommended for video).",
                ),
                io.Int.Input(
                    "batch_size",
                    display_name="batch_size",
                    default=2,
                    min=1,
                    max=16,
                    advanced=True,
                    tooltip="How many frames to scan at once (1-2 for 8 GB GPUs, 4-8 on 24-32 GB GPUs).",
                ),
                io.Int.Input(
                    "frame_stride",
                    display_name="frame_stride",
                    default=1,
                    min=1,
                    max=8,
                    advanced=True,
                    tooltip="Scan every Nth frame and fill skipped frames from neighbors (1 = every frame).",
                ),
                io.Boolean.Input(
                    "presence_gating",
                    display_name="presence_gating",
                    default=False,
                    advanced=True,
                    tooltip="Suppress weak detections when the model is unsure the object is visible in the frame.",
                ),
                io.Int.Input(
                    "active_frames",
                    display_name="active_frames",
                    default=0,
                    min=0,
                    max=100000,
                    optional=True,
                    advanced=True,
                    tooltip="Only scan the first N frames; later padded frames copy the last mask (0 = all frames).",
                ),
                io.Boolean.Input(
                    "keep_mask_cached",
                    display_name="keep_mask_cached",
                    default=False,
                    optional=True,
                    advanced=True,
                    tooltip="Keep the previous mask tensor in RAM between runs. Turn off to free RAM before generation.",
                ),
                io.Boolean.Input(
                    "disk_cache",
                    default=True,
                    optional=True,
                    advanced=True,
                    tooltip="Save masks to disk so reruns skip this node when you only change the prompt, mask prep, or resolution.",
                ),
                io.Float.Input(
                    "target_fps",
                    default=0.0,
                    min=0.0,
                    max=120.0,
                    step=0.5,
                    optional=True,
                    advanced=True,
                    tooltip="Connect Load Video (Fast) fps so the disk cache knows which clip timing was used (0 = unset).",
                ),
                io.Int.Input(
                    "skip_first_frames",
                    default=0,
                    min=0,
                    max=100000,
                    optional=True,
                    advanced=True,
                    tooltip="Connect Load Video (Fast) skip_first_frames so the disk cache matches the trimmed start frame.",
                ),
            ],
            outputs=[
                io.Mask.Output("masks", tooltip="Detected object masks."),
            ],
        )

    @classmethod
    def fingerprint_inputs(cls, **kwargs):
        return get_cache_epoch("SAM3_DetectFast")

    @classmethod
    def execute(
        cls,
        model,
        image,
        conditioning,
        threshold=0.5,
        refine_iterations=0,
        batch_size=2,
        frame_stride=1,
        detect_size="672",
        presence_gating=False,
        active_frames=0,
        keep_mask_cached=False,
        disk_cache=True,
        source_video_path=None,
        target_fps=0.0,
        skip_first_frames=0,
    ) -> io.NodeOutput:
        try:
            return cls._execute_impl(
                model=model,
                image=image,
                conditioning=conditioning,
                threshold=threshold,
                refine_iterations=refine_iterations,
                batch_size=batch_size,
                frame_stride=frame_stride,
                detect_size=detect_size,
                presence_gating=presence_gating,
                active_frames=active_frames,
                keep_mask_cached=keep_mask_cached,
                disk_cache=disk_cache,
                source_video_path=source_video_path,
                target_fps=target_fps,
                skip_first_frames=skip_first_frames,
            )
        finally:
            if not keep_mask_cached:
                _clear_sam3_ram_cache()

    @classmethod
    def _execute_impl(
        cls,
        model,
        image,
        conditioning,
        threshold=0.5,
        refine_iterations=0,
        batch_size=2,
        frame_stride=1,
        detect_size="672",
        presence_gating=False,
        active_frames=0,
        keep_mask_cached=False,
        disk_cache=True,
        source_video_path=None,
        target_fps=0.0,
        skip_first_frames=0,
    ) -> io.NodeOutput:
        global _SAM3_MASK_CACHE
        t0 = time.perf_counter()
        B, H, W, _ = image.shape
        idev = comfy.model_management.intermediate_device()
        sz = int(detect_size)
        eff_b = B if not active_frames or active_frames <= 0 else min(active_frames, B)
        out = torch.zeros((B, H, W), dtype=torch.float32, device=idev)
        if eff_b == 0:
            return io.NodeOutput(out, ui=make_cache_ui("off", (time.perf_counter() - t0) * 1000.0))

        cond_list_cpu = _extract_text_prompts(conditioning, torch.device("cpu"), torch.float32) if conditioning else []
        if not cond_list_cpu:
            return io.NodeOutput(out, ui=make_cache_ui("off", (time.perf_counter() - t0) * 1000.0))

        sam3_model = model.model.diffusion_model
        cond_hash = _hash_cond_list(cond_list_cpu)
        source_key = getattr(image, "_minimax_source_key", None)
        cache_key = None
        if source_key is not None and refine_iterations == 0:
            cache_key = (
                source_key,
                eff_b,
                sz,
                float(threshold),
                int(frame_stride),
                bool(presence_gating),
                id(sam3_model),
                getattr(model, "patches_uuid", None),
                cond_hash,
            )
            cached = None
            with _SAM3_MASK_CACHE_LOCK:
                if _SAM3_MASK_CACHE is not None and _SAM3_MASK_CACHE[0] == cache_key:
                    cached = _SAM3_MASK_CACHE
            if cached is not None:
                cached_masks = cached[1]
                ch, cw = int(cached_masks.shape[1]), int(cached_masks.shape[2])
                if (ch, cw) == (H, W):
                    out[:eff_b] = cached_masks.to(dtype=torch.float32, device=idev)
                else:
                    for start in range(0, eff_b, 16):
                        end = min(start + 16, eff_b)
                        chunk_m = cached_masks[start:end].float().unsqueeze(1)
                        up = F.interpolate(chunk_m, size=(H, W), mode="bilinear", align_corners=False)[:, 0]
                        out[start:end] = (up > 0.5).to(dtype=torch.float32, device=idev)
                if 0 < eff_b < B:
                    out[eff_b:] = out[eff_b - 1]
                return io.NodeOutput(out, ui=make_cache_ui("ram_hit", (time.perf_counter() - t0) * 1000.0))

        cpath: str | None = None
        if disk_cache:
            vid_id = video_identity(
                source_video_path,
                image,
                target_fps=target_fps,
                skip_first_frames=skip_first_frames,
                active_frames=eff_b,
            )
            if vid_id is not None:
                dkey = build_cache_key(
                    "SAM3_DetectFast",
                    {
                        "vid": vid_id,
                        "model": _sam3_model_signature(model),
                        "patches_uuid": model_patches_key(model),
                        "cond": cond_hash.hex(),
                        "detect_size": sz,
                        "threshold": round(float(threshold), 6),
                        "refine_iterations": int(refine_iterations),
                        "frame_stride": int(frame_stride),
                        "presence_gating": bool(presence_gating),
                        "active_frames": int(active_frames),
                    },
                )
                cpath = cache_path("SAM3_DetectFast", dkey)
                loaded = load_packed_masks(cpath, out_size=(H, W), target_frames=B)
                if loaded is not None:
                    got, _ = loaded
                    if "masks" in got:
                        return io.NodeOutput(
                            (got["masks"] > 0.5).to(dtype=torch.float32, device=idev),
                            ui=make_cache_ui("hit", (time.perf_counter() - t0) * 1000.0, file_size_safe(cpath)),
                        )

        comfy.model_management.load_model_gpu(model)
        device = comfy.model_management.get_torch_device()
        dtype = model.model.get_dtype()
        detector = sam3_model.detector
        bb = detector.backbone["vision_backbone"]
        trunk = bb.trunk
        resizer = detector.backbone["language_backbone"]["resizer"]
        geo_enc = detector.geometry_encoder
        seg_head = detector.segmentation_head

        cond_list = [
            (emb.to(device=device, dtype=dtype), mask.to(device) if mask is not None else None, max_det)
            for emb, mask, max_det in cond_list_cpu
        ]

        sample_indices = list(range(0, eff_b, frame_stride))
        if eff_b > 1 and sample_indices[-1] != eff_b - 1:
            sample_indices.append(eff_b - 1)

        pbar = comfy.utils.ProgressBar(len(sample_indices))
        box_scale = torch.tensor([W, H, W, H], dtype=torch.float32)

        # Swap ViT global RoPE buffer temporarily when running at non-1008 resolution
        orig_freqs = trunk.freqs_cis
        custom_freqs = None
        if orig_freqs is not None and sz != trunk.img_size:
            g = sz // trunk.patch_size
            pretrain_grid = int(round((trunk.pos_embed.shape[1] - 1) ** 0.5))
            custom_freqs = rope_2d(
                g, g, trunk.embed_dim // trunk.num_heads, scale_pos=pretrain_grid / g
            ).to(device=device, dtype=orig_freqs.dtype)
            trunk.freqs_cis = custom_freqs

        try:
            with torch.no_grad():
                resized_conds = [
                    (resizer(emb), mask.bool() if mask is not None else None, max_det)
                    for emb, mask, max_det in cond_list
                ]

                for start in range(0, len(sample_indices), batch_size):
                    comfy.model_management.throw_exception_if_processing_interrupted()
                    chunk_idx = sample_indices[start:start + batch_size]
                    cur_b = len(chunk_idx)

                    chunk = image[chunk_idx, :, :, :3].to(device=device, dtype=dtype).movedim(-1, 1)
                    batch_in = F.interpolate(chunk, size=(sz, sz), mode="bicubic", align_corners=False).clamp_(0.0, 1.0)
                    del chunk

                    # Single ViT + detector FPN pass (skips unused tracker FPN)
                    features, positions, _, _ = bb(batch_in)
                    del batch_in

                    seg_features = features[:-detector.scalp] if detector.scalp > 0 else features
                    seg_positions = positions[:-detector.scalp] if detector.scalp > 0 else positions
                    enc_feat, enc_pos = seg_features[-1], seg_positions[-1]
                    _, _, fh, fw = enc_feat.shape
                    img_flat = enc_feat.flatten(2).permute(0, 2, 1)
                    pos_flat = enc_pos.flatten(2).permute(0, 2, 1)

                    # Compute geo_cls once per chunk (independent of text prompt)
                    geo_cls = geo_enc.norm(geo_enc.final_proj(
                        cast_to_input(geo_enc.cls_embed.weight, img_flat).view(1, 1, -1).expand(cur_b, -1, -1)
                    ))
                    for layer in geo_enc.encode:
                        geo_cls = detector._run_geo_layer(layer, geo_cls, img_flat, pos_flat)
                    geo_cls = geo_enc.encode_norm(geo_cls)

                    unions = [None] * cur_b
                    ones_col = torch.ones(cur_b, 1, dtype=torch.bool, device=device)

                    for emb, tmask, max_det in resized_conds:
                        t_emb = emb.expand(cur_b, -1, -1)
                        text_embeddings = torch.cat([t_emb, geo_cls], dim=1)
                        if tmask is not None:
                            text_mask = torch.cat([tmask.expand(cur_b, -1), ones_col], dim=1)
                        else:
                            text_mask = torch.ones(cur_b, text_embeddings.shape[1], dtype=torch.bool, device=device)

                        memory = detector.transformer.encoder(img_flat, pos_flat, text_embeddings, text_mask)
                        dec_out = detector.transformer.decoder(memory, pos_flat, text_embeddings, text_mask, fh, fw)
                        query_out = dec_out["decoder_output"]

                        scores = detector.dot_prod_scoring(query_out, text_embeddings, text_mask)
                        probs = scores.sigmoid()
                        if presence_gating and dec_out.get("presence") is not None:
                            probs = probs * dec_out["presence"].sigmoid()

                        kept_per_frame = []
                        active = []
                        for i in range(cur_b):
                            keep_idx = torch.nonzero(probs[i] > threshold, as_tuple=False).squeeze(1)
                            if keep_idx.numel() == 0:
                                kept_per_frame.append(None)
                                continue
                            order = probs[i][keep_idx].argsort(descending=True)[:max_det]
                            sel = keep_idx[order]
                            if sel.numel() == 0:
                                kept_per_frame.append(None)
                                continue
                            kept_per_frame.append(sel)
                            active.append(i)

                        if not active:
                            continue

                        # Run PixelDecoder only for frames with detections, and MaskPredictor only for kept queries
                        act_t = torch.tensor(active, device=device, dtype=torch.long)
                        mem_a = memory[act_t]
                        te_a = text_embeddings[act_t]
                        tm_a = text_mask[act_t]

                        enc_normed = seg_head.cross_attn_norm(mem_a)
                        enc_hs = seg_head.cross_attend_prompt(enc_normed, te_a, te_a, mask=tm_a) + mem_a
                        enc_visual = enc_hs[:, :fh * fw].permute(0, 2, 1).view(len(active), seg_head.d_model, fh, fw)
                        bf = [f[act_t] for f in seg_features]
                        bf[-1] = enc_visual
                        inst_feat = seg_head.instance_seg_head(seg_head.pixel_decoder(bf))

                        pred_boxes_xyxy = box_cxcywh_to_xyxy(dec_out["pred_boxes"]) if refine_iterations > 0 else None

                        for pos_a, i in enumerate(active):
                            sel = kept_per_frame[i]
                            q_kept = query_out[i:i + 1, sel]  # [1, K, C]
                            kept_masks = seg_head.mask_predictor(q_kept, inst_feat[pos_a:pos_a + 1])[0]  # [K, Hm, Wm]

                            if refine_iterations == 0:
                                up = F.interpolate(
                                    kept_masks.unsqueeze(1), size=(H, W), mode="bilinear", align_corners=False
                                )[:, 0]
                                m_bin = (up > 0).any(dim=0)
                            else:
                                kept_boxes = pred_boxes_xyxy[i, sel].float().cpu() * box_scale
                                orig_frame = image[chunk_idx[i]]
                                m_bin = torch.zeros(H, W, dtype=torch.bool, device=device)
                                if custom_freqs is not None:
                                    trunk.freqs_cis = orig_freqs
                                try:
                                    for m, box in zip(kept_masks, kept_boxes):
                                        refined = _refine_mask(
                                            sam3_model, orig_frame, m, box, H, W, device, dtype, refine_iterations
                                        )
                                        m_bin |= refined[0] > 0
                                finally:
                                    if custom_freqs is not None:
                                        trunk.freqs_cis = custom_freqs

                            unions[i] = m_bin if unions[i] is None else (unions[i] | m_bin)

                    del features, positions, seg_features, seg_positions, geo_cls

                    for i, fidx in enumerate(chunk_idx):
                        if unions[i] is not None:
                            out[fidx] = unions[i].float().to(idev)
                        pbar.update(1)
        finally:
            if custom_freqs is not None:
                trunk.freqs_cis = orig_freqs

        if frame_stride > 1 and len(sample_indices) > 1:
            for idx_pos in range(len(sample_indices) - 1):
                s0, s1 = sample_indices[idx_pos], sample_indices[idx_pos + 1]
                if s1 - s0 > 1:
                    out[s0 + 1:s1] = torch.maximum(out[s0], out[s1])

        cached_buf = None
        if (cache_key is not None and keep_mask_cached) or cpath is not None:
            active_masks = out[:eff_b].detach().cpu()
            if H > sz or W > sz:
                cached_buf = torch.empty((eff_b, sz, sz), dtype=torch.bool)
                for start in range(0, eff_b, 16):
                    end = min(start + 16, eff_b)
                    down = F.interpolate(
                        active_masks[start:end].unsqueeze(1), size=(sz, sz), mode="bilinear", align_corners=False
                    )[:, 0]
                    cached_buf[start:end] = down > 0.5
            else:
                cached_buf = (active_masks > 0.5).contiguous()

        if cpath is not None and cached_buf is not None:
            save_packed_masks(cpath, {"masks": cached_buf}, meta={"saved_n": eff_b}, prune_base_dir=get_cache_root())

        if cache_key is not None and keep_mask_cached and cached_buf is not None:
            with _SAM3_MASK_CACHE_LOCK:
                _SAM3_MASK_CACHE = (cache_key, cached_buf)

        if 0 < eff_b < B:
            out[eff_b:] = out[eff_b - 1]

        status = "miss" if cpath is not None else "off"
        return io.NodeOutput(
            out,
            ui=make_cache_ui(status, (time.perf_counter() - t0) * 1000.0, file_size_safe(cpath) if cpath else 0),
        )


from .minimax_fast_ref import MiniMaxH3ReferenceToVideoFast
from .video_io import LoadVideoFast, VideoCompareFilesFast, VideoSaveFast
from .mask_nodes import MaskPrepFast, MaskVideoPreviewFast
from .segformer_nodes import SegFormerClothesFast
from .sapiens2_nodes import Sapiens2SegFast
from .rfdetr_nodes import RFDetrAccessoryFast
from .foreground_gate_nodes import ForegroundGateFast
from .stream_decode import MiniMaxH3StreamDecodeSave
from .inpaint_latent_nodes import MiniMaxH3InpaintLatentFast
from .ref_drop_nodes import MiniMaxH3RefDropSchedule
from .mask_token_skip_nodes import MiniMaxH3MaskTokenSkip
from .fused_modulation_nodes import MiniMaxH3FusedModulation
from .ref_sheet_prep_nodes import RefSheetPrepFast


from ._ram_stats import register_ram_stats_routes


WEB_DIRECTORY = "./web"
register_mask_cache_routes()
register_ram_stats_routes()

class MiniMaxH3FastExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [
            SAM3_DetectFast,
            MiniMaxH3ReferenceToVideoFast,
            LoadVideoFast,
            VideoCompareFilesFast,
            VideoSaveFast,
            MaskPrepFast,
            MaskVideoPreviewFast,
            SegFormerClothesFast,
            Sapiens2SegFast,
            RFDetrAccessoryFast,
            ForegroundGateFast,
            MiniMaxH3StreamDecodeSave,
            MiniMaxH3InpaintLatentFast,
            MiniMaxH3RefDropSchedule,
            MiniMaxH3MaskTokenSkip,
            MiniMaxH3FusedModulation,
            RefSheetPrepFast,
        ]


async def comfy_entrypoint() -> MiniMaxH3FastExtension:
    return MiniMaxH3FastExtension()
