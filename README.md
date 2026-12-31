# minimax_h3_fast (`v4.12.0`)

Drop-in fast ComfyUI custom nodes for **MiniMax H3 Reference-to-Video / Inpainting**, **zero-prompt garment/accessory masking** (`ForegroundGateFast`, `Sapiens2SegFast`, `RFDetrAccessoryFast`, `SegFormerClothesFast`), **native SAM 3.1 detection**, and **low-RAM streaming video/mask I/O**. All optimizations are scoped to node execution with zero ComfyUI core edits.

**Jump to:** [Nodes](#nodes) · [Caching Overview](#caching-overview) · [Mask Disk Cache](#per-node-mask-disk-cache-disk_cachetrue) · [Progress Bars](#node-progress-bars) · [UI Controls](#ui-controls--status-indicators) · [Installation](#installation) · [Requirements](#requirements) · [Breaking Changes (v4.0.0)](#breaking-changes-in-v400) · [(v3.0.0)](#breaking-changes-in-v300)

## Nodes

### MiniMax H3 Generation & Inpainting

#### `MiniMaxH3ReferenceToVideoFast` — *MiniMax H3 Reference to Video (Fast)*
Drop-in faster replacement for ComfyUI's `MiniMaxH3ReferenceToVideo` (`model/conditioning/minimax`).

- **Fast preprocessing:** Trims reference video to `17k + 5` length, samples only 2 fps frames for Qwen3-VL, and resizes 17-frame reference clips on GPU inside `encode_temporal` instead of allocating a resized full video in CPU RAM.
- **Batched Qwen3-VL + native quant matmuls:** Batches equal-size video blocks into chunked ViT forwards (capped at 8 blocks per forward to bound activation VRAM, with within-batch dedup), caches Qwen3-VL ViT embeddings in a thread-safe 128 MiB CPU LRU (`_QWEN_VIT_CACHE`, keyed incl. `resize_mode`, cleared alongside `_VAE_LATENT_CACHE` by **Clear all mask caches**, surfacing `vit hit` in the status pill on prompt-only tweaks), replaces dense LM causal masks with native `is_causal=True` SDPA, runs in BF16, unlocks native NVFP4/INT8 quantized matmuls (`qwen_precision="bf16_force_nvfp4"` / `"bf16_quant"`), and hooks `MiniMaxH3V2V`'s `recording_clip` so temporal-window re-encodes stay fast.
- **Faster Video VAE encode & >1 MP Option A inpaint:** Runs Qwen3-VL before Video VAE with fused `fp16_conv3d`, configurable spatial tiling (`tiled_768` / `tiled_512` / `tiled_256` / `off`) with pre-flight VRAM tier prediction (`0.80` budget against `1400 MB × tile_area` + peak VRAM log for calibration) and `try/except OOM` fallback, `encode_inpaint_latent` support for full-res `ref_video_latent` (>768x1344) while keeping `minimax_refs` at 768x1344, and persistent **2 GiB LRU VAE latent disk cache** (`<comfy_user_dir>/minimax_vae_cache/<sha256>.safetensors`, `v4.6.0`, atomic write, `safe_open(...).clone()`, cleared alongside the 2 GiB mask cache by **Clear all mask caches** — **4 GiB max total disk cache**).
- **Opt-in disk-streaming (`v4.5.0`) & eroded grey-fill (`v4.9.0`):** Optional `ref_video_0_path` + `ref_video_0_fps` / `ref_video_0_skip_first_frames` / `ref_video_0_orig_frames` decodes only the 2 fps Qwen subset (preserving `minimax_ref_items` for `#171 MiniMaxH3V2V`) and streams 17-frame chunks straight into `MiniMaxH3VideoVAE` with tail-frame repeat parity (zero decode on CPU VAE cache hits). Optional `inpaint_fill_grey` (`default=True` since `v4.10.0`) + `inpaint_fill_grey_erode` (`default=24`, `advanced=True`, `0` = full grey) erodes the grey-fill mask inward on GPU/CPU before painting `0.5` grey on `inpaint_latent` only—wiping original garment cores to prevent floating scraps while keeping real background borders intact for soft spatial `MiniMaxH3InpaintLatentFast` masks (now the `v4.10.0` node defaults: `spatial_method="mean", temporal_method="max", token_snap=False, binarize_threshold=0.0`).

#### `MiniMaxH3InpaintLatentFast` — *MiniMax H3 Inpaint Latent (Fast)*
Single-node streaming replacement for `LTXVSeparateAVLatent` → `MVEx_MaskToLatentSpace` → `SetLatentNoiseMask` → `LTXVConcatAVLatent` (`model/conditioning/minimax`, drops the `MaskVidExperiments` dependency).

- **Exact H3 causal geometry & AV packing:** Auto-detects stock causal MiniMax H3 VAE (`[1,4,4,4,4]`, `spatial=16`, `token_snap=2×2`) and generic VAEs, matches `SetLatentNoiseMask` + `LTXVConcatAVLatent` `NestedTensor` `noise_mask` propagation (plus plain video latent when Audio is off), and passes `av_latent` through untouched when `enable=False` or no mask is provided.
- **Sub-15 MiB `.rmk` streaming:** Streams `mask_path` `uint8` chunks via `RawMaskReader` in micro-batches (for commuting `grow_temporal` pools spatially first; for non-commuting combos streams a chunked pixel-space rolling window for exact `MVEx` parity; preserves 5D `noise_mask` when `batch > 1`).
- **Latent mask binarization (`v4.7.0`–`v4.7.1`):** Optional `binarize_threshold` (`default=0.0` since `v4.10.0`, was `0.35`; `advanced=True`; `0.0` = off) snaps the reduced `noise_mask` to `{0, 1}` after spatial/temporal pooling and `2×2` `token_snap` to eliminate partial-noise border halos while leaving the pixel `.rmk` used by `StreamDecodeSave` soft.

#### `MiniMaxH3StreamDecodeSave` — *MiniMax H3 Stream Decode & Save*
Streams Sol-VAE (`noncausal=True`) and stock MiniMax VAE (`noncausal=False`) 17-frame blocks through 4-frame sub-chunked optional unmasked-region color matching (`color_match` / `color_match_strength`, `color_match_mode`: `"local_ring"` (default until `v4.9.x`; `"pull_push"` is the default since `v4.10.0`) using a 4× downsampled seam ring + per-frame EMA `alpha=0.25`, `"global"`, or `"pull_push"` in `v4.9.0` interpolating a smooth 6-level 2D boundary offset from unmasked pixels to lock wall/floor regions independently), GPU masked composite (`blend_mode`: `"laplacian_2band"` (default until `v4.9.x`; `"flow_guided_linear_light"` is the default since `v4.10.0`) with `blend_band_radius=32` / `blend_hf_sharpness=4.0`, `"linear"`, or `"flow_guided_linear_light"` in `v4.9.0` running a 5-frame streaming cut-aware GPU Farnebäck window for `SRC` mask stabilization + multiplicative `Y_low` deflicker with black-level preservation + subsampled guided mask + sRGB linear-light blend with zero new deps; reading source frames from disk via optional `source_video_path` + `skip_first_frames` so `LoadVideoFast.images` can be evicted during sampling, or from `source_video` tensor fallback, and optionally streaming raw `uint8` masks from disk via `mask_path` so full `float32` masks are not pinned during sampling), and `ffmpeg` (`h265-10bit` `hevc_nvenc`/`libx265` or `h264-8bit` `h264_nvenc`/`libx264` via `use_gpu_codec`), with BT.709 tags, `apad` audio muxing, and embedded + companion `.png` workflow metadata (`video/minimax`). Optional `decode_fp16_accum` (scoped to decode).

### Masking & Detection

#### `ForegroundGateFast` — *Foreground Gate (YOLO+SAM3.1 Fast)*
Zero-prompt main foreground-person gate (`mask/minimax`) chaining `YOLO11l` into native ComfyUI `SAM 3.1` `forward_video` (forward + optional `backward_fix_frames` drape restoration). Streams frames as `uint8` (via `image` or optional `source_video_path`, ~4× less RAM than `float32`), splices fwd+bwd tracks directly in bit-packed space, skips tracker CPU hole-fill by default (`skip_fill_holes=True`, ~2.6% faster, `IoU=0.9999`), unloads YOLO/ReID/VRAM caches by default (`keep_model_cached=False`, also cleared by **Clear all mask caches**), and supports:
- **`target_mode`** (`center_largest` default, `largest`, `leftmost`, `rightmost`, `all_foreground` multiplex up to 16 people, unioned to 1 channel after backward fix),
- **Multiplex target lock + `other_people_mask` output (`v4.12.0`):** Single-target modes multiplex the target (slot `0`) alongside up to 7 YOLO distractors (`>= 10%` of largest area) in slots `1..K-1`, outputting a second bit-packed `other_people_mask = OR(slots 1..K-1) & ~slot_0` to wire into `MaskPrepFast.other_people_mask`. Includes a scoped `SAM31Tracker` memory-encoder pre-hook (`sam3#661`) that sets unused multiplex slots to `-1.0` instead of `0.0` (`p=0.5`), eliminating memory-attention bleed during heavy occlusion.
- **ReID target lock & mid-clip newcomers (`v4.12.0`, when `reseed_on_empty=True`):** Fused `0.35 * facebook/dinov2-small` (~86 MB, automatic torso-color fallback if offline) + `0.65 * torso-band HS/Lab` multi-view positive/negative gallery (`pos_bank` / `neg_bank`, reset on hard shot cuts) powers identity-locked relay reseeds, overlap/area-jump silent-swap recovery, strided YOLO newcomer re-multiplexing (every 12 frames), clean zero-IoU initial seed selection (`t=0,8,16,24` + backward backfill), and 120-frame adaptive backward backfill down to `0.02%` slivers.
- **`reseed_on_empty`** (default `True`, `advanced=True`: coarse-to-fine empty-intro recovery + scoped `sam3_tracker.pack_masks` early-abort hook with lazy YOLO reload and `4` max re-seeds per clip),
- **`reseed_on_shot_cut`** (default `False`, `advanced=True`: pure-OpenCV/NumPy RGB-histogram + L1 hard shot-cut pre-split with 1-frame flash rejection),
- plus optional `frame_stride` (`1`–`4` with neighbor `max` union fill), `feather_px`, and `output_native_res` (`default=False`, compact `288px`-max output when `feather_px == 0` for GPU rescale in `MaskPrepFast`). `.pmk` cache persists across ComfyUI restarts for unpatched models, keys on `target_mode`/`reseed_on_empty`/`reseed_on_shot_cut`/`multiplex_distractors`/`reid_lock`/`newcomer_probe_stride`, stores both `packed` and `other_packed` plus `(h, w)` metadata to skip `ffprobe` on cache hits.

#### `Sapiens2SegFast` — *Sapiens2 Body-Part Seg (Fast)*
Pure-PyTorch batched GPU `Sapiens2-0.4B` 29-class body-part segmentation (`mask/minimax`, auto `fp16` on pre-Ampere / `bf16` on Ampere+, `768x576` default, `1024x768` native, `output_native_res=True` default, fp16/bf16 CPU weight cache). Outputs `mask`, strictly disjoint `skin_mask` (configured via `include_classes` and `protect_regions` `MultiCombo` widgets; defaults keep all 6 body protection regions ON), and `apparel_moved_mask`, with optional connected-component accessory filter (`apparel_cc_filter=True`, `cc_touch_px=3`, anchors matching enabled `protect_regions`) moving floating apparel pieces (earrings, hair clips, wrist cuffs, bucket hats) touching head/hair/hands/lower arms into `skin_mask`. Optional `keep_model_cached=False` (default) drops `_MODEL_CACHE` after execution to free RAM before sampling.

#### `SegFormerClothesFast` — *SegFormer Clothes (Fast)*
Batched `fp16` GPU semantic garment parser (`mask/minimax`) using ComfyUI's bundled `transformers` (`fashn-ai/fashn-human-parser` default @ `640`, plus `sayeed99/segformer-b3-fashion`, `sayeed99/segformer_b3_clothes`, `mattmdjaga/segformer_b2_clothes`, cached under `models/segformer/`), with configurable `infer_size` (`512`–`1024`), `output_native_res=True` default, `include_classes` `MultiCombo` (default: `upper_clothes`, `dress`, `skirt`, `pants`, `belt`, `scarf`), single-pass `protect_mask` output via `protect_regions` `MultiCombo` (default: all 4 `protect_arms`/`protect_hands`/`protect_legs`/`protect_feet`, computed from the same `argmax` pass with zero extra GPU inference; `include_classes` wins on overlap), `active_frames` tail copy, `keep_model_cached=False` (default, drops `_MODEL_CACHE` after execution), and automatic `fp16` CPU offload after inference.

#### `RFDetrAccessoryFast` — *RF-DETR Accessory Protect (Fast)*
Batched GPU `RF-DETR-Seg-Small` (`resoa/garment-detector-seg`, 46-class Fashionpedia) accessory protection mask (`mask/minimax`) using in-place `eval()` + `export()` (no `deepcopy`) and direct GPU tensor forward + GPU postprocess (dynamic model resolution, falling back to `predictor.predict()` on unsupported `rfdetr` outputs), CPU offload after inference, `threshold=0.30`, `glove_min_consec_frames=3` temporal persistence filter, `output_native_res=True` (`384x384` default), `keep_model_cached=False` (default, drops `_PREDICTOR_CACHE` after execution), and a `protect_classes` `MultiCombo` covering 17 classes (defaults ON: `glasses`, `hat`, `headband`, `glove`, `watch`).

#### `SAM3_DetectFast` — *SAM3 Detect (Fast)*
Optimized native SAM 3.1 text detector for image/video batches (`image/detection`).

- **Shared ViT + pre-allocated 1-ch mask buffer:** Single ViT + detector FPN pass (skips tracker FPN), writes directly into a pre-allocated `[B, H, W]` buffer (no `torch.stack` spike), and skips ViT on padded tail frames via `active_frames`.
- **Dynamic ViT resolution & striding:** `detect_size` (`672`, `840`, `1008`), `frame_stride` gap bridging, pruned segmentation head, and optional `presence_gating`.
- **`megapixels`-invariant mask cache:** When fed by `LoadVideoFast` (`refine_iterations=0`), caches compact `bool` masks at `detect_size` keyed by source video + frame/detector/conditioning params (`_minimax_source_key`), so changing `LoadVideoFast` `megapixels` resizes the cached mask without re-running SAM 3.1. Optional `keep_mask_cached=False` (default) clears the cache right after execution to free RAM before sampling.

#### `MaskPrepFast` — *Prep Mask (Fast 1-ch)*
Single-channel mask/image resize, chunk-fused `extra_mask` union (`max`), windowed sliding `temporal_max` gap-fill (zero full-tensor clone; e.g. `3`–`5` fills brief limb-occlusion/strap dropouts without eroding thin lines), optional two-pass protection subtraction (`skin_mask`, `protect_mask`, `apparel_moved_mask`, `extra_overrides_skin`, `subtract_before`, `subtract_after`, chunked Pass 2 upsample without full-res `prot_out`), optional `gate_mask` multiplied after `grow/blur` and before Pass 2 `subtract_after`, optional `other_people_mask` (`v4.12.0`, clamped on raw `mask | extra_mask` union before `temporal_max` to stop ±2f crossover ghosting and hard-subtracted after `post_subtract_grow/blur` and before `post_temporal_smooth` to block dilation halo bleed onto passersby), elliptical `post_subtract_grow` + Gaussian `post_subtract_blur`, streaming post-subtract temporal median (`post_temporal_smooth`, `default=3` in `v4.7.1`, `0` = off; kills 1-frame edge jitter, dropouts, and specks after `subtract_after` + `post_subtract_grow/blur` on both CUDA and CPU paths), `17k + 5` pad/trim, threshold, cross-kernel grow/erode, Gaussian blur, and invert into one `[padded, H, W]` float32 buffer (`mask/minimax`), using chunked depthwise CUDA conv ops when CUDA is available and multi-threaded `cv2.distanceTransform` + `GaussianBlur` on CPU fallback. Since `v4.10.0` grow/blur/temporal defaults match the verified `v43` workflow (`grow=42`, `blur=21`, `temporal_max=5`, `post_subtract_grow/blur=16`, `gate_grow=12`, `gate_blur=24`, `subtract_after=False`, `post_temporal_smooth=3`); `skip_mask_tensor` stays `False`. `save_mask_path=True` (default) atomically writes the prepared mask to a temp raw `uint8` `.rmk` file (`mask_path` output) for ~4 MiB streaming in `MiniMaxH3StreamDecodeSave`, `MaskVideoPreviewFast`, and `MiniMaxH3InpaintLatentFast`, keeps `.rmk` files alive via `weakref.finalize` while ComfyUI caches `out_mask` (`4 GiB` per-node cap, `v4.6.1`, unlinking on eviction/exit so `--cache-ram` reverts don't hit deleted files), and uses `fingerprint_inputs` to auto-regenerate if the file disappears externally between cached runs. Opt-in `skip_mask_tensor=True` (`v4.5.0`, when `save_mask_path=True`) writes `.rmk` directly chunk-by-chunk and returns a tagged `1×1×1` stub mask to eliminate `0.5–1.8 GiB` RAM.

### Video I/O & Previews

#### `LoadVideoFast` — *Load Video (Fast)*
Fused `ffmpeg` load + rotation-aware resize + `17k + 5` tail-pad node (`video/minimax`) with `as_mask` 1-channel grayscale mode, reusable read-buffer decoding (`readinto`), zero-copy in-place storage shrink on over-estimated duration (no 2× copy spike), VFR drift handling, `skip_first_frames` / `frame_load_cap`, silence-padded audio extraction, opt-in `decode_images=False` (`v4.5.0`/`v4.5.1`, returns a tagged `1×1×1×3` probe stub while computing exact `orig_frames`/`padded_frames`/`width`/`height`/`fps`/`audio`, using `-count_packets` on MKV/WebM without video-stream duration and raising `ValueError` if `skip_first_frames >= total`, for disk-streaming workflows with 1-toggle UX), and per-node change-epoch fingerprinting (toggling and reverting params like `frame_load_cap`: `0 -> N -> 0` forces a fresh reload instead of hitting older RAM-cache entries, while unchanged runs stay cached and `megapixels`-only changes still hit `SAM3_DetectFast`'s `_SAM3_MASK_CACHE`). Preview filenames unsafe for ComfyUI `/view` (`..`, leading `/` or `blake3:`, trailing `[input]`/`[output]`/`[temp]`, or control chars) are aliased to a deterministic ASCII hardlink in `temp/` (with atomic copy fallback on `EXDEV`, `v4.6.2`/`v4.6.3`) while keeping `video_path` pointing to the original file.

#### `MaskVideoPreviewFast` — *Mask Video Preview (Fast)*
Streams 16-frame GPU opaque mask overlay previews (via optional `source_video_path` + `skip_first_frames` from disk with reused-buffer `uint8` `FfmpegFrameReader.read_chunk_u8` and `fast_bilinear` decode, or `video` tensor) or raw B&W mask videos directly to `ffmpeg` via a GPU BT.709 YUV420p pipe + background writer (`fast_preview=True`: `libx264 -preset ultrafast -tune zerolatency` default via `use_gpu_codec=False` — faster and smaller than `h264_nvenc -preset p1` at 768p+, optional NVENC via `use_gpu_codec=True`, BT.709 tags, `active_frames` trim). Adds optional `min_dim` (default `512`, caps shortest edge across all aspect ratios; `0` = full res) and `frame_stride` (default `1`, exact `select` frame skip). Embeds ComfyUI prompt/workflow metadata in both `.mp4` and companion `.png` (`save_metadata=True`) with native UI preview (`mask/minimax`).

#### `VideoSaveFast` — *Save Video (Fast)*
Streaming chunked `IMAGE`-batch FFmpeg video saver (`video/minimax`, lightweight VHS Video Combine alternative) supporting `h264-8bit` / `h265-10bit`, GPU NVENC (`use_gpu_codec=True` with automatic CPU fallback), optional `audio` muxing, and embedded + companion `.png` workflow metadata (`save_metadata=True`).

#### `VideoCompareFilesFast` — *Compare Video Files (Fast)*
Disk-to-disk `ffmpeg hstack` side-by-side comparison normalizing fps, resolution, rotation, and `skip_first_frames` with zero tensor RAM and optional NVENC GPU encoding (`use_gpu_codec=True`, `h264_nvenc` with `libx264` fallback) (`video/minimax`).

## Caching Overview

**Total max disk cache:** **`4 GiB`** (`2 GiB` mask + `2 GiB` VAE). Right-click any cached mask node → **Clear all mask caches** clears every disk and RAM cache below.

| Cache | Nodes | Location | Max Size | Persists Restart? | Notes |
|---|---|---|---|---|---|
| **Mask Disk (`PMK1`)** | `Sapiens2SegFast`, `SegFormerClothesFast`, `RFDetrAccessoryFast`, `ForegroundGateFast`, `SAM3_DetectFast` | `user/minimax_mask_cache/<node>/*.pmk` | **`2 GiB` LRU** | **Yes** | Toggle-invariant raw class maps / sparse dets (`v4.3.0`), `cv2.LUT` fast rebuild (`v4.5.2`) |
| **VAE Latent Disk** | `MiniMaxH3ReferenceToVideoFast` | `user/minimax_vae_cache/*.safetensors` | **`2 GiB` LRU** | **Yes** | Video & image latents (`v4.6.0`), `safe_open` atomic write, skips re-encode across restarts |
| **VAE Latent RAM** | `MiniMaxH3ReferenceToVideoFast` | CPU RAM (`_VAE_LATENT_CACHE`) | `4` entries | No | Hot L1 cache in front of disk cache |
| **Qwen3-VL ViT RAM** | `MiniMaxH3ReferenceToVideoFast` | CPU RAM (`_QWEN_VIT_CACHE`) | `128 MiB` LRU | No | Skips ViT forward on prompt-only tweaks (`vit hit` pill) |
| **SAM3 Mask RAM** | `SAM3_DetectFast` | CPU RAM (`_SAM3_MASK_CACHE`) | `keep_mask_cached=False` | No | Opt-in in-RAM `megapixels`-invariant mask cache |

## Per-Node Mask Disk Cache (`disk_cache=True`)

`Sapiens2SegFast`, `RFDetrAccessoryFast`, `SegFormerClothesFast`, `ForegroundGateFast`, and `SAM3_DetectFast` support optional `disk_cache=True` (default `True`), storing lossless `PMK1` entries under `<comfy_user_dir>/minimax_mask_cache/<node>/<sha256>.pmk` with atomic writes and LRU pruning (`2 GiB` cap). `Sapiens2SegFast` and `SegFormerClothesFast` store `zlib -1` compressed `uint8` class maps (`u8_zlib`, `class_map_v1`) and `RFDetrAccessoryFast` stores `zlib -1` sparse accessory detections (`zlib_blob`, `rfdetr_dets_v1`, floor `0.15` across all 17 exposed classes), while `ForegroundGateFast` and `SAM3_DetectFast` keep 1-bit packed / raw `uint8` masks.

- To survive target-resolution changes (`megapixels` / `width` / `height`), wire `LoadVideoFast.video_path` → `source_video_path`, `fps` → `target_fps`, `skip_first_frames` → `skip_first_frames`, and `orig_frames` → `active_frames` (or `frame_load_cap` on `ForegroundGateFast`).
- Excluded from cache key (no rerun): `batch_size`, `output_native_res`, `keep_model_cached`, and `feather_px` on `ForegroundGateFast`.
- Toggle-invariant reconstruction (`v4.3.0`, threaded `cv2.LUT` fast rebuild in `v4.5.2`): `Sapiens2SegFast` (`include_classes`, `protect_regions`, `apparel_cc_filter`, `cc_touch_px`), `SegFormerClothesFast` (`include_classes`, `protect_regions`), and `RFDetrAccessoryFast` (`protect_classes`, `glove_min_consec_frames`, `threshold >= 0.15`; lowering below cached floor misses and re-caches) all hit disk cache without GPU inference.
- Persistent VAE latent disk cache (`v4.6.0`): `MiniMaxH3ReferenceToVideoFast` also caches encoded video/image latents under `<comfy_user_dir>/minimax_vae_cache/<sha256>.safetensors` with its own `2 GiB` LRU cap (keyed by checkpoint basename, class, `vae_dtype`, and `model_patches_key`), making total max disk cache **`4 GiB`** (`2 GiB` mask + `2 GiB` VAE). Both disk caches and RAM caches (`_QWEN_VIT_CACHE` `128 MiB`, `_VAE_LATENT_CACHE` `4` entries) clear together on **Clear all mask caches**.
- `Sapiens2SegFast` `cc_touch_px` is evaluated directly at `infer_size` (independent of input resolution).
- **Full disk-streaming (`v4.5.0`):** `Sapiens2SegFast`, `SegFormerClothesFast`, and `RFDetrAccessoryFast` make `image` optional (plus `target_frames`); when unwired or given a `LoadVideoFast(decode_images=False)` probe stub, `PMK1` cache hits skip video decode entirely and misses stream `uint8` chunks directly at inference resolution (`576×768`, `640×640`, `384×384`). `MaskVideoPreviewFast` accepts optional `mask_path` (`.rmk`) alongside optional `mask`.
- `ForegroundGateFast` caps `source_video_path` decode to `max_dim=1008` (aspect-preserving, even dims; matches SAM 3.1's `1008×1008` tracker size and cuts 4K decode RAM ~14.5×).
- **UI cache visibility & clear (`v3.1.0`, `web/js/mask_cache_ui.js`):** Each cached mask node shows a compact bottom-right canvas pill after execution (`cache hit • 14ms`, `ram hit`, `ran 2.4s • cached`, or `cache off`) and adds right-click **Clear mask cache (this node)**, **Clear all mask caches** (bumping per-node `fingerprint_inputs` epochs + clearing `SAM3_DetectFast` RAM cache so the next Queue actually reruns), and **Mask cache info...** (on-demand `/minimax_h3_fast/mask_cache/stats` toast).

## Node Progress Bars

Slow processing nodes report live execution progress via ComfyUI's native `comfy.utils.ProgressBar` (green bar under the node title):

- **`MiniMaxH3ReferenceToVideoFast`:** Tracks Qwen3-VL ViT blocks, LM layers, and Video VAE temporal chunks / spatial tile batches (`0–100%`).
- **`SAM3_DetectFast`, `ForegroundGateFast`, `Sapiens2SegFast`, `RFDetrAccessoryFast` & `SegFormerClothesFast`:** Tracks sampled detection / tracking / segmentation frame batches.
- **`LoadVideoFast` & `VideoSaveFast`:** Tracks decoded / encoded `ffmpeg` frame batches.
- **`MaskPrepFast` & `MaskVideoPreviewFast`:** Tracks CUDA chunks / CPU frames and streamed `ffmpeg` preview chunks.
- **`MiniMaxH3StreamDecodeSave`:** Tracks decoded VAE frame blocks through audio/metadata muxing.

## UI Controls & Status Indicators

Frontend extensions under `web/js/` (loaded via `WEB_DIRECTORY = "./web"`):

- **Classic canvas `Show Advanced` toggle (`v3.0.1`, `web/js/advanced_canvas.js`):** Collapses unlinked `advanced=True` widgets on classic LiteGraph canvases behind a non-serialized `Show Advanced (N)` toggle while keeping linked sockets visible and deferring to native Vue advanced toggles in Vue Nodes 2.0.
- **Mask disk cache pill & right-click clear (`v3.1.0`, `v4.0.0` adaptive placement, `web/js/mask_cache_ui.js`):** Shows cache hit/miss/off pills on the 5 cached mask nodes (inside bottom-right when the bottom row is a linked socket with room, else centered just below the node border for zero added height) and adds **Clear mask cache (this node)**, **Clear all mask caches**, and **Mask cache info...** to their context menu (backed by `GET /minimax_h3_fast/mask_cache/stats` and `POST /minimax_h3_fast/mask_cache/clear`).
- **Node status indicators (`v3.2.2`–`v4.2.0`, `web/js/status_ui.js`):** Non-video nodes (`MaskPrepFast`, `MiniMaxH3ReferenceToVideoFast`) show an adaptive zero-height canvas pill (`28% masked • 0.4s • rmk`, amber `EMPTY 0%` / `FULL 100%` and per-frame QA alerts for empty frames `<0.1%`, full spikes `>95%`, or `>=25%` single-frame jumps with logged breakdown + non-blocking toast, `vae hit • vit hit • qwen 1.2s`, `qwen 1.2s • no refs`, OOM tiling fallback warnings); all 5 video-preview nodes show a fixed 18 px canvas status bar directly above the video preview (`768×1344 • 141f (124+17p) • 24fps`, codec/size/duration) with zero video occlusion or clipping.
- **Preview controls (`web/js/preview_toggle.js`, all 5 preview nodes: `LoadVideoFast`, `MaskVideoPreviewFast`, `MiniMaxH3StreamDecodeSave`, `VideoCompareFilesFast`, `VideoSaveFast`):**
  - **Reset-to-0 widget buttons (`LoadVideoFast`):** VHS-style circular reset icons beside `frame_load_cap` and `skip_first_frames` reset non-zero values to `0` in one click.
  - **Hide / Show preview:** Right-click menu toggles and persists `node.properties.hidePreview`, hiding async-created DOM previews and shrinking node height.
  - **Resizable previews:** Caps preview `computeLayoutSize` min-height to `60 px` with `object-fit: contain` so you can drag-resize nodes freely.
  - **Default preview volume:** Initializes `<video>` preview volume to `15%` (`0.15`) once per element without overriding manual slider adjustments.
  - **Layout placeholders:** Right-click **Show / Hide layout placeholder** (or **Show all / Clear all layout placeholders**) overlays a non-serialized aspect-fitted `768×1344` (`1536×1344` for `VideoCompareFilesFast`, or loaded media dimensions when present) box using CSS container queries (`object-fit: contain` parity with letterbox/pillarbox margins) for arranging workflows before running (`v4.9.1`).
- **Top-bar Real RAM / Cache monitor (`v4.11.0`, `web/js/ram_monitor_ui.js` + `ram_monitor_ui.css`):** Compact two-bar top-bar pill (`Real RAM` + `Cache`, matte `instrument-dark` styling) backed by `GET /minimax_h3_fast/ram_stats` (`_ram_stats.py`: cgroup v2 → cgroup v1 → `/proc/meminfo` → `psutil` fallback, plus `/proc/self/status` process breakdown). Separates real working-set RAM (`anon + shmem + max(0, kernel - slab_reclaimable)`) from reclaimable page cache (`#60a5fa`), polls every `2s` while the tab is visible, shows full breakdown on hover, and toggles via Settings (`minimax_h3_fast.show_true_ram`). On Windows (`psutil`), `Cache` reports `0.0G`; Linux/WSL2 report both bars.

## Installation

Clone into your ComfyUI `custom_nodes` directory and restart ComfyUI:

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/shini-cell/minimax_h3_fast.git
```

## Requirements

- ComfyUI with `comfy_api.latest`, native MiniMax H3 nodes (`comfy_extras.nodes_minimax_h3`), and native SAM 3 nodes (`comfy_extras.nodes_sam3`).
- `opencv-python-headless` (in `requirements.txt`).
- Optional: `rfdetr` (`pip install rfdetr`) only if using `RFDetrAccessoryFast` (lazy-imported).
- Optional: `ultralytics` (`pip install ultralytics`) only if using `ForegroundGateFast` (lazy-imported).

## Breaking Changes in `v4.0.0`

- **Schema cleanups:**
  - `MaskPrepFast`: `threshold` and `invert` are now `optional=True` (`advanced=True`) so all visible knobs stay contiguous above `Show Advanced (7)` instead of splitting mid-node.
  - Removed redundant `frame_load_cap` input from `Sapiens2SegFast`, `SegFormerClothesFast`, `RFDetrAccessoryFast`, and `SAM3_DetectFast` (their disk cache keys already use `active_frames` / loaded frame count; `ForegroundGateFast` keeps `frame_load_cap` since it decodes `source_video_path` directly).

## Breaking Changes in `v3.0.0`

- **Schema:** Per-class / per-region boolean toggles on `RFDetrAccessoryFast`, `Sapiens2SegFast`, and `SegFormerClothesFast` are replaced with `io.MultiCombo(..., chip=True)` widgets (`protect_classes`, `include_classes`, `protect_regions`). Migrate saved workflows by replacing those 3 nodes (or running a JSON migrator).
- **UI decluttering:** Secondary engine/tuning/cache inputs across all 12 nodes now use `advanced=True` (UI-only collapse; serialized values and wired links remain active). Hover tooltips across all inputs/outputs are rewritten in plain English.
- **Updated defaults:**
  - `SegFormerClothesFast`: `model="fashn-ai/fashn-human-parser"`, `infer_size="640"`, `include_classes=["upper_clothes", "dress", "skirt", "pants", "belt", "scarf"]`, `protect_regions=["protect_arms", "protect_hands", "protect_legs", "protect_feet"]`, `output_native_res=True`. `include_classes` now wins over `protect_regions` within the same node (matching `Sapiens2SegFast`).
  - `Sapiens2SegFast`: `output_native_res=True`.
  - `RFDetrAccessoryFast`: `output_native_res=True`; `leg_warmer` removed from default `protect_classes` (now `glasses`, `hat`, `headband`, `glove`, `watch`).
  - `MaskPrepFast`: defaults match the verified `v43` pipeline since `v4.10.0` (`grow=42`, `blur=21`, `temporal_max=5`, `subtract_after=False`, `post_subtract_grow=16`, `post_subtract_blur=16`, `gate_grow=12`, `gate_blur=24`); `save_mask_path=True` by default with atomic `.rmk` writes, `weakref.finalize` cache-lifetime cleanup (`4 GiB` per-node cap, `v4.6.1`), and `fingerprint_inputs` regeneration if the temp `.rmk` file vanishes between cached runs.
  - `MaskVideoPreviewFast`: `min_dim=512`.
  - `MiniMaxH3StreamDecodeSave`: `color_match=True`, `anti_brick=True`; missing `mask_path` falls back to `mask` tensor with a warning (or raises a clear `FileNotFoundError` when `mask` is unwired).
