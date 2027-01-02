# shini_nodes (`v4.18.1`)

Fast, low-RAM ComfyUI custom nodes for **zero-prompt garment/accessory masking**, **streaming video I/O**, and **MiniMax H3 generation & inpainting**. Zero ComfyUI core edits required.

**Jump to:** [Benchmarks](#benchmarks-speed--ram) · [Nodes](#nodes) · [Caching](#caching) · [UI Extras](#ui-extras) · [Installation](#installation) · [Requirements](#requirements)

## Benchmarks (Speed & RAM)

Measured on RTX 5090 & RTX 2060 Super (`1.5 MP` `928×1664`).

### First Run (vs stock / tensor-based nodes)

| What | Stock / Tensor Pipeline | `shini_nodes` (Cold) | Gain |
|---|---|---|---|
| **Masking pipeline RAM** (`81f`, disk-streaming) | `5.09 GiB` PeakWSS | **`3.02 GiB`** PeakWSS | **`-2.07 GiB` (`-41%` RAM)** |
| **Latent mask prep VRAM** (`MiniMaxH3InpaintLatentFast` vs `MVEx`) | `536.4 MiB` VRAM | **`12.6 MiB`** VRAM | **`42.5×` lower VRAM** |
| **`RF-DETR` inference** (`81f`, batched `fp16` vs `fp32`, 2060S) | `3.39s` | **`1.63s`** | **`2.08×` faster** (`~0.33s` on 5090) |
| **Foreground video decode RAM** (`1008px uint8` vs 4K `float32`) | Full 4K `float32` | Capped `1008px uint8` | **`~14.5×` less RAM** (`~4×` on 1080p) |
| **`MiniMaxH3MaskTokenSkip`** (`1.5 MP`, `90f` / `209f` 2-win, `Spark 0.9`) | `56s` / `166s` | **`39s` / `100s`** | **`1.44×` / `1.66×` faster** (`SSIM 0.9131`) |
| **`MiniMaxH3MaskTokenSkip`** (`2.0 MP`, `90f` / `209f` 2-win, `auto` dilate) | `74s` / `210s` | **`45s` / `127s`** | **`1.64×` / `1.65×` faster** (`28.4 GiB`, `ten_cloth +1.0%`) |
| **`MiniMaxH3RefDropSchedule`** (`1.5 MP`, `4+2` / stacked w/ TokenSkip) | `56s` / `166s` | **`49s` / `151s`** (stacked: `32s` / `88s`) | **`1.14×` / `1.10×`** (stacked **`1.75×` / `1.89×`**) |
| **`anti_brick_v2`** (`v2_adaptive` vs `v1`, `fast-motion clip` `1.5 MP crf=12`) | `b32 p95 1.402` / `46.0 dB` clean | **`b32 p95 1.219` / `67.5 dB` clean** | **`-0.183` `b32 p95`, `+21.5 dB` clean** (`2.1–2.9 ms/f`) |

### Repeat Runs & Tweaks (persistent cache vs re-running from scratch)

| What | Re-running from Scratch | `shini_nodes` (Cache Hit) | Gain |
|---|---|---|---|
| **Full masking pipeline** (`81f` Gate ON, RTX 5090) | `13.9s` | **`1.20s`** | **`11.6×` faster** (survives restart) |
| **Long clip masking** (`300f` Gate ON, RTX 5090) | `35.4s` | **`3.78s`** | **`9.4×` faster** |
| **Mask class/region toggle tweaks** (`Sapiens2` / `FASHN` / `RF-DETR`) | `10.4s` / `8.7s` / `3.0s` | **`0.3s` / `0.2s` / `0.04s`** | **`15–75×` faster** |
| **Masking pipeline RAM** (`81f` cache hit) | `5.09 GiB` PeakWSS | **`2.27 GiB`** PeakWSS | **`-2.82 GiB` (`-56%` RAM)** |
| **MiniMax H3 prompt tweaks** (`22f`, VAE + ViT cache hit) | `10.0s` | **`1.16s`** | **`8.6×` faster** |

## Nodes

<details>
<summary><strong>General</strong></summary>

<blockquote>

<details>
<summary><strong>Masking &amp; Detection</strong></summary>

#### `ForegroundGateFast` — *Foreground Gate (YOLO + SAM 3.1 Fast)*
Zero-prompt person tracker (`shini/mask`) chaining `YOLO11l` into native `SAM 3.1` video tracking.
- **Single-target lock:** Tracks the main subject alongside up to 7 bystanders (`other_people_mask`) so passersby don't hijack the mask or catch dilation halos.
- **Occlusion & newcomer handling:** Uses `DINOv2-small` + outfit color ReID to re-lock onto the same person after full occlusions, detects mid-clip newcomers, and back-tracks peeking slivers.
- **Low RAM:** Streams `uint8` frames from disk (`source_video_path`), keeps tracks bit-packed, and unloads models after execution by default.

#### `Sapiens2SegFast` — *Sapiens2 Body-Part Seg (Fast)*
Batched GPU `Sapiens2-0.4B` 29-class body-part segmentation (`shini/mask`).
- Outputs garment `mask`, disjoint `skin_mask`, and `apparel_moved_mask` with configurable `MultiCombo` class/region selectors.
- Connected-component filter automatically protects earrings, hair clips, wrist cuffs, and hats touching head/hair/hands without punching holes in belts or straps.

#### `SegFormerClothesFast` — *SegFormer Clothes (Fast)*
Batched `fp16` garment parser (`shini/mask`) supporting `fashn-human-parser` (default) and `SegFormer` fashion/clothes models.
- Outputs both clothing `mask` and body `protect_mask` in a single GPU pass with zero extra inference cost.

#### `RFDetrAccessoryFast` — *RF-DETR Accessory Protect (Fast)*
Batched GPU `RF-DETR-Seg-Small` accessory protection (`shini/mask`) covering 17 classes (default: `glasses`, `hat`, `headband`, `glove`, `watch`).
- Includes a 3-frame persistence filter on `glove` to eliminate single-frame false positives.

#### `SAM3_DetectFast` — *SAM3 Detect (Fast)*
Fast native SAM 3.1 text detector for image/video batches (`shini/mask`).
- Supports dynamic ViT sizing (`672` / `840` / `1008`), `frame_stride` gap bridging, and resolution-independent mask caching when fed by `LoadVideoFast`.

#### `MaskPrepFast` — *Prep Mask (Fast 1-ch)*
All-in-one GPU/CPU mask post-processor (`shini/mask`) matching the recommended garment masking pipeline.
- Supports `extra_mask` union, `temporal_max` gap-fill, two-pass skin/accessory subtraction, `gate_mask`, `other_people_mask` anti-bleed clamping, post-subtract grow/blur, and temporal median smoothing.
- Writes a compact raw `uint8` `.rmk` file (`mask_path`) for low-RAM streaming into downstream nodes, with optional `skip_mask_tensor=True` to skip allocating full `float32` masks.

</details>

<details>
<summary><strong>Video I/O &amp; Previews</strong></summary>

#### `LoadVideoFast` — *Load Video (Fast)*
Fast `ffmpeg` video loader (`shini/video`) with rotation-aware resizing, `17k + 5` frame padding, `skip_first_frames` / `frame_load_cap`, and audio extraction.
- Supports `decode_images=False` for disk-streaming workflows (returns exact metadata/audio with near-zero RAM).
- Includes an interactive visual trim bar on the preview (`f142 / 311`, `←`/`→` 1-frame stepping, and undo-safe `[In]`/`[Out]` buttons writing directly to `skip_first_frames` and `frame_load_cap`).

#### `MaskVideoPreviewFast` — *Mask Video Preview (Fast)*
GPU-accelerated mask overlay or B&W mask video preview (`shini/mask`) streaming directly to `ffmpeg`.
- Reads from disk (`source_video_path` + `mask_path`) or tensors, with configurable `min_dim` and `frame_stride` for fast previews.

#### `VideoSaveFast` — *Save Video (Fast)*
Streaming `ffmpeg` video saver (`shini/video`) supporting `h264-8bit` / `h265-10bit`, optional NVENC GPU encoding, audio muxing, and embedded workflow metadata.

#### `VideoCompareFilesFast` — *Compare Video Files (Fast)*
Instant zero-encode interactive A/B video comparison (`shini/video`) when `save_output=False` (draggable wipe slider, synced side-by-side, hold-to-flick, amplified `|A - B| * gain` diff, `←`/`→` 1-frame step, `Space` play/pause, automatic `skip_first_frames` offset).
- Set `save_output=True` to encode and save a normalized `ffmpeg` side-by-side (`hstack`) MP4 to `output/`.

</details>

</blockquote>

</details>

<details>
<summary><strong>MiniMax H3</strong></summary>

#### `MiniMaxH3ReferenceToVideoFast` — *MiniMax H3 Reference to Video (Fast)*
Drop-in faster replacement for `MiniMaxH3ReferenceToVideo` (`shini/minimax`).
- Batches Qwen3-VL ViT forwards with a `128 MiB` CPU embedding cache (skips ViT on prompt-only tweaks), native SDPA, and optional NVFP4/INT8 quantized matmuls.
- Streams `17`-frame chunks into Video VAE with configurable spatial tiling + OOM fallback, persistent `2 GiB` VAE latent disk cache, and eroded grey-fill (`inpaint_fill_grey_erode`) for cleaner inpainting.

#### `MiniMaxH3InpaintLatentFast` — *MiniMax H3 Inpaint Latent (Fast)*
Single-node streaming replacement for `MVEx_MaskToLatentSpace` + `SetLatentNoiseMask` + AV latent split/concat (`shini/minimax`).
- Streams `.rmk` masks directly into causal MiniMax H3 latent space in `<15 MiB` VRAM, with optional latent mask binarization.

#### `MiniMaxH3StreamDecodeSave` — *MiniMax H3 Stream Decode & Save*
Chunked VAE decoder, compositor, and `ffmpeg` encoder (`shini/video`) for Sol-VAE and stock MiniMax VAE.
- Includes `pull_push` unmasked color matching, `flow_guided_linear_light` compositing (GPU Farnebäck optical flow + luminance deflicker), and adaptive mask-scoped `anti_brick_mode="v2_adaptive"` (`16px`+`32px` post-Pass-A seam lifting, zero-copy on clean frames; `v1` fallback).
- Streams source video and `.rmk` masks from disk so full tensors aren't pinned during sampling.

#### `MiniMaxH3MaskTokenSkip` — *MiniMax H3 Mask Token Skip*
Residual-only mask-aware DiT token skipping (`shini/minimax`) that stacks with `H3SLAAttention` (`Spark 0.9`).
- Drops frozen background tokens in middle DiT blocks (`blocks[1..47]`) across both target video and `<Video 1>` ref streams (never prunes `<Picture 1>`), keeping `noise_mask` garment-only.
- **Recommended quality-to-speed balance (default `enable=True`):** verified `T3` auto defaults (`warmup_steps=1`, `cooldown_steps=1`, `start_block=1`, `end_block_offset=2`, `dilate_patches=0` auto: `1` at `≤1.6 MP`, `2` at `>1.6 MP`, `prune_ref_video=True`, `anchor_stride=0`) delivering **`1.44×–1.65×`** speedup on RTX 5090 (pair with `anti_brick_mode="v2_adaptive"` on `MiniMaxH3StreamDecodeSave`). Tuning knobs are tucked under **Show Advanced**.
- **`H3SLAAttention` compatibility:** when `prune_ref_video=True`, set `protect_audio=False` and `reference_protection="Off"` on `H3SLAAttention`.

#### `MiniMaxH3RefDropSchedule` — *MiniMax H3 Ref Drop Schedule*
Single-sampler `<Video 1>` reference-latent drop scheduler (`shini/minimax`).
- **Default `enable=False`** (bit-identical passthrough) for maximum fidelity; optionally enable and stack with `MiniMaxH3MaskTokenSkip` at `drop_at_percent=0.61` (4+2 steps) for an extra **`~1.10×–1.14×`** speedup (total **`1.75×–1.89×`** stacked) while keeping `<Picture 1>` refs live.

#### `MiniMaxH3FusedModulation` — *MiniMax H3 Fused Modulation*
Standalone `MODEL -> MODEL` bit-exact Triton AdaLN modulation fusion (`shini/minimax`).
- Replaces eager `_mod_scale_shift` and `_mod_gate` gathers in MiniMax H3 DiT blocks with register-indexed Triton kernels (`torch.equal` bit-exact on BF16/FP16/FP32; auto-falls back to eager when Triton/CUDA is unavailable).
- Eliminates 300 full-sequence `[L_vid, 5376]` temporary allocations per step (`-2.0` to `-3.8 GiB` peak VRAM on `1.5–2.0 MP` `209f` runs) and handles scalar rows, per-token `LongTensor` video rows, and `MiniMaxH3MaskTokenSkip` compacted segments.

#### `RefSheetPrepFast` — *Ref Sheet Prep (Fast)*
Zero-shot `<Picture 1>` reference image and multi-angle sheet preprocessor (`shini/minimax`, `0 MiB` VRAM).
- Independent toggles for `auto_crop_margin` (trim dead solid borders), `neutralize_solid_bg` (default `False`, edge-guarded border-only flood-fill converting solid white/black studio backdrops to `#808080` mid-grey), `mask_secondary_faces` (default `False`, soft neutral `#808080` disc over smaller secondary faces using bundled OpenCV cascades), and crisp `target_long_edge` Lanczos/Area resizing.

</details>

## Caching

Up to **`4 GiB`** persistent disk cache (`2 GiB` masks + `2 GiB` VAE latents) stored under `<ComfyUI>/user/`. Right-click any cached mask node → **Clear all mask caches** to wipe both disk and RAM caches.

| Cache | Nodes | Location | Cap | Survives Restart |
|---|---|---|---|---|
| **Mask Disk (`PMK1`)** | `Sapiens2SegFast`, `SegFormerClothesFast`, `RFDetrAccessoryFast`, `ForegroundGateFast`, `SAM3_DetectFast` | `user/shini_mask_cache/` | `2 GiB` LRU | Yes |
| **VAE Latent Disk** | `MiniMaxH3ReferenceToVideoFast` | `user/shini_vae_cache/` | `2 GiB` LRU | Yes |
| **RAM Caches** | `MiniMaxH3ReferenceToVideoFast`, `SAM3_DetectFast` | CPU RAM | `128 MiB` ViT / 4 VAE | No |

- Wire `LoadVideoFast.video_path` → `source_video_path` so mask caches survive resolution changes (`megapixels` / `width` / `height`).
- Changing class/region toggles on `Sapiens2SegFast`, `SegFormerClothesFast`, or `RFDetrAccessoryFast` rebuilds masks from cache without re-running GPU inference.

## UI Extras

- **Unified top-bar RAM + GPU / VRAM / Temp / Power monitor:** Compact instrument-dark telemetry bar showing cgroup-aware Real RAM / Page Cache alongside cached-NVML GPU% · VRAM (used/peak) · Temp · Watts (independently toggled in Settings: `shini_nodes.show_true_ram` and `shini_nodes.show_gpu_stats`, piggybacked on a single 2 s poll with zero background threads or NVML queries when disabled/backgrounded).
- **Frontend execution profiler:** Easy-Use-style per-node timing pill above every executed node's title bar (including stock/3rd-party nodes & subgraph totals) plus a compact 1-line end-of-run stage breakdown (`Mask | Qwen+VAE | Sample | Decode`), toggled via `shini_nodes.show_node_timings` (`0 ms` GPU overhead).
- **Interactive zero-encode A/B video compare & visual trim bar:** Wipe / Side / Flick / Diff compare widget on `VideoCompareFilesFast` (`save_output=False`) and live frame readout + `[In]`/`[Out]` trim overlay on `LoadVideoFast`.
- **Cache & status pills:** Shows cache hit/miss timing, mask coverage %, QA alerts (empty/full frames or sudden jumps), and right-click cache clear/stats menus.
- **Classic canvas `Show Advanced`:** Collapses unlinked advanced widgets cleanly while keeping wired sockets visible.
- **Video preview controls:** Hide/show preview, free drag-resize, 15% default volume, one-click reset-to-0 buttons on `LoadVideoFast`, and aspect-fitted layout placeholders.
- **Live progress bars:** All heavy nodes report native ComfyUI progress bars.

## Installation

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/shini-cell/shini_nodes.git
```

Restart ComfyUI after cloning.

## Requirements

- ComfyUI with `comfy_api.latest`, native MiniMax H3 nodes, and native SAM 3 nodes.
- `opencv-python-headless` (installed via `requirements.txt`).
- Optional: `rfdetr` (only for `RFDetrAccessoryFast`), `ultralytics` (only for `ForegroundGateFast`).

<details>
<summary><strong>Changelog Highlights (v3.0 – v4.18)</strong></summary>

- **`v4.18.1`:** Review-hardening pass across `v4.18.0`: clamped `MiniMaxH3FusedModulation` slice bounds, broadcast `row` dispatch, Triton 3.10+ `enable_fp_fusion=True` on `_fused_mod_gate_kernel`, dtype/attribute guards; added `1`/`2`-channel & RGBA transparent cutout compositing, neutralize-before-crop ordering, bidirectional `profileface` flip, and upscale/downscale batch interpolation on `RefSheetPrepFast`; guarded CUDA lazy init (`torch.cuda.is_initialized()`), added `nvidia-ml-py` dependency, NVML cooldown recovery, and compact `@media (max-width: 1360px)` top-bar styling; hardened `VideoCompareFilesFast` A/B Side-by-Side sizing, uniform Diff scaling, padded-tail sync, codec error UI & teardown; fixed `LoadVideoFast` trim bar video-swap rebinding, live `force_rate`, `[Out]` clamp, and `top: 6px` positioning; fixed `profiler_ui.js` object `executing` payloads, prototype-chain re-entrancy, 100%-cached toast suppression, and titleless badges.
- **`v4.18.0`:** Added `MiniMaxH3FusedModulation` (bit-exact Triton AdaLN fusion eliminating 300 full-sequence gathers/step) and `RefSheetPrepFast` (zero-shot `<Picture 1>` backdrop/crop/secondary-face/resize prep); upgraded `VideoCompareFilesFast` with instant zero-encode interactive A/B compare (`save_output=False`), `LoadVideoFast` with a visual `[In]`/`[Out]` frame trim bar, the top-bar monitor with minimal-overhead cached-NVML GPU/VRAM/Temp/Power telemetry (retiring `ComfyUI-Crystools`), and added `profiler_ui.js` for Easy-Use-style per-node execution timings & run stage breakdown (retiring `ComfyUI-Easy-Use`).
- **`v4.17.2`:** Hardened `MiniMaxH3MaskTokenSkip` (CFG-branch & multi-ref cache isolation, compacted `minimax_h3_layout` proxy, in-place `h` reconstruction + cooldown clone skip, 4D `context_mask` layouts, missing `sample_sigmas` fallback, non-H3 guard), fixed `MiniMaxH3RefDropSchedule` exact-boundary half-open split, guarded redundant post-Pass-A `s32` re-measure, folded 8 TokenSkip tuning inputs into `advanced=True`, and aligned defaults (`MaskTokenSkip` ON, `RefDropSchedule` OFF).
- **`v4.16.0`–`v4.17.1`:** Adaptive mask-scoped `anti_brick_v2` (`anti_brick_mode="v2_adaptive"`, post-Pass-A `s32` gate fix, `2.1–2.9 ms/f` on RTX 5090), auto-scaled `dilate_patches=0` (`1` @ `≤1.6 MP`, `2` @ `>1.6 MP`), and updated `T3` defaults on `MiniMaxH3MaskTokenSkip`.
- **`v4.14.0`–`v4.15.0`:** Added `MiniMaxH3RefDropSchedule` (single-sampler `<Video 1>` ref drop) and `MiniMaxH3MaskTokenSkip` (residual-only mask-aware DiT token skipping stacking cleanly with `Spark 0.9`).
- **`v4.13.0`:** Renamed package/repo/routes/caches from `minimax_h3_fast` to `shini_nodes` and organized categories under `shini/mask`, `shini/video`, `shini/minimax` (all `node_id`s unchanged for full workflow compatibility).
- **`v4.12.0`:** Multi-person target lock in `ForegroundGateFast` (`other_people_mask`, `DINOv2-small` + torso-color ReID, newcomer probe, `sam3#661` empty-slot memory fix) and anti-bleed clamping in `MaskPrepFast`.
- **`v4.11.0`–`v4.11.1`:** Top-bar Real RAM / Cache monitor and full RAM/VRAM lifecycle hardening.
- **`v4.9.0`–`v4.10.0`:** Eroded grey-fill, `pull_push` color match, `flow_guided_linear_light` compositing, and updated defaults matching the verified inpaint workflow.
- **`v4.5.0`–`v4.6.0`:** `MiniMaxH3InpaintLatentFast`, full disk-streaming video/mask I/O, and persistent `2 GiB` VAE latent disk cache.
- **`v3.0.0`–`v4.0.0`:** `MultiCombo` class/region widgets, `advanced=True` UI decluttering, and `PMK1` per-node mask disk cache.

</details>
