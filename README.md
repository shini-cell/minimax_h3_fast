# minimax_h3_fast

Drop-in fast ComfyUI custom nodes for **MiniMax H3 Reference-to-Video / Inpainting**, **native SAM 3.1 detection**, and **low-RAM streaming video/mask I/O**. All optimizations are scoped to node execution with zero ComfyUI core edits and no extra dependencies.

## Nodes

### `MiniMaxH3ReferenceToVideoFast` — *MiniMax H3 Reference to Video (Fast)*
Drop-in faster replacement for ComfyUI's `MiniMaxH3ReferenceToVideo` (`model/conditioning/minimax`).

- **Fast preprocessing:** Trims reference video to `17k + 5` length, samples only 2 fps frames for Qwen3-VL, and resizes 17-frame reference clips on GPU inside `encode_temporal` instead of allocating a resized full video in CPU RAM.
- **Batched Qwen3-VL + native quant matmuls:** Batches equal-size video blocks into one ViT forward, replaces dense LM causal masks with native `is_causal=True` SDPA, runs in BF16, unlocks native NVFP4/INT8 quantized matmuls (`qwen_precision="bf16_force_nvfp4"` / `"bf16_quant"`), and hooks `MiniMaxH3V2V`'s `recording_clip` so temporal-window re-encodes stay fast.
- **Faster Video VAE encode & >1 MP Option A inpaint:** Runs Qwen3-VL before Video VAE with fused `fp16_conv3d`, configurable spatial tiling (`tiled_768` / `tiled_512` / `tiled_256` / `off`), and `encode_inpaint_latent` support for full-res `ref_video_latent` (>768x1344) while keeping `minimax_refs` at 768x1344.

### `SAM3_DetectFast` — *SAM3 Detect (Fast)*
Optimized native SAM 3.1 text detector for image/video batches (`image/detection`).

- **Shared ViT + pre-allocated 1-ch mask buffer:** Single ViT + detector FPN pass (skips tracker FPN), writes directly into a pre-allocated `[B, H, W]` buffer (no `torch.stack` spike), and skips ViT on padded tail frames via `active_frames`.
- **Dynamic ViT resolution & striding:** `detect_size` (`672`, `840`, `1008`), `frame_stride` gap bridging, pruned segmentation head, and optional `presence_gating`.
- **`megapixels`-invariant mask cache:** When fed by `LoadVideoFast` (`refine_iterations=0`), caches compact `bool` masks at `detect_size` keyed by source video + frame/detector/conditioning params (`_minimax_source_key`), so changing `LoadVideoFast` `megapixels` resizes the cached mask without re-running SAM 3.1.

### `LoadVideoFast` — *Load Video (Fast)*
Fused `ffmpeg` load + rotation-aware resize + `17k + 5` tail-pad node (`video/minimax`) with `as_mask` 1-channel grayscale mode, VFR drift handling, `skip_first_frames` / `frame_load_cap`, silence-padded audio extraction, and per-node change-epoch fingerprinting (toggling and reverting params like `frame_load_cap`: `0 -> N -> 0` forces a fresh reload instead of hitting older RAM-cache entries, while unchanged runs stay cached and `megapixels`-only changes still hit `SAM3_DetectFast`'s `_SAM3_MASK_CACHE`).

### `MaskPrepFast` — *Prep Mask (Fast 1-ch)*
Single-channel mask/image resize, `17k + 5` pad/trim, threshold, cross-kernel grow/erode, Gaussian blur, and invert into one `[padded, H, W]` float32 buffer (`mask/minimax`), using chunked depthwise CUDA conv ops when CUDA is available and multi-threaded `cv2.distanceTransform` + `GaussianBlur` on CPU fallback.

### `MaskVideoPreviewFast` — *Mask Video Preview (Fast)*
Streams 16-frame GPU opaque mask overlay previews (when `video` is connected) or raw B&W mask videos directly to `ffmpeg` (`h264`, BT.709 tags, `active_frames` trim) with native UI preview (`mask/minimax`).

### `MiniMaxH3StreamDecodeSave` — *MiniMax H3 Stream Decode & Save*
Streams Sol-VAE (`noncausal=True`) and stock MiniMax VAE (`noncausal=False`) 17-frame blocks directly to GPU masked composite and `ffmpeg` (`h265-10bit` `yuv420p10le` / `h264-8bit`), with BT.709 tags, `apad` audio muxing, and embedded + companion `.png` workflow metadata (`video/minimax`).

### `VideoCompareFilesFast` — *Compare Video Files (Fast)*
Disk-to-disk `ffmpeg hstack` side-by-side comparison normalizing fps, resolution, rotation, and `skip_first_frames` with zero tensor RAM (`video/minimax`).

## Node Progress Bars

Slow processing nodes report live execution progress via ComfyUI's native `comfy.utils.ProgressBar` (green bar under the node title):

- **`MiniMaxH3ReferenceToVideoFast`:** Tracks Qwen3-VL ViT blocks, LM layers, and Video VAE temporal chunks / spatial tile batches (`0–100%`).
- **`SAM3_DetectFast`:** Tracks sampled detection frame batches.
- **`LoadVideoFast`:** Tracks decoded `ffmpeg` frames against the probed estimate.
- **`MaskPrepFast` & `MaskVideoPreviewFast`:** Tracks CUDA chunks / CPU frames and streamed `ffmpeg` preview chunks.
- **`MiniMaxH3StreamDecodeSave`:** Tracks decoded VAE frame blocks through audio/metadata muxing.

## UI Preview Controls

All four preview-capable nodes (`LoadVideoFast`, `MaskVideoPreviewFast`, `MiniMaxH3StreamDecodeSave`, `VideoCompareFilesFast`) load a lightweight frontend extension (`web/js/preview_toggle.js`) via `WEB_DIRECTORY = "./web"`:

- **Hide / Show preview:** Right-click menu toggles and persists `node.properties.hidePreview`, hiding async-created DOM previews and shrinking node height.
- **Resizable previews:** Caps preview `computeLayoutSize` min-height to `60 px` with `object-fit: contain` so you can drag-resize nodes freely.
- **Default preview volume:** Initializes `<video>` preview volume to `15%` (`0.15`) once per element without overriding manual slider adjustments.
- **Layout placeholders:** Right-click **Show / Hide layout placeholder** (or **Show all / Clear all layout placeholders**) overlays a non-serialized `768×1344` (`1536×1344` for `VideoCompareFilesFast`) box for arranging workflows before running.

## Installation

Clone into your ComfyUI `custom_nodes` directory and restart ComfyUI:

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/shini-cell/minimax_h3_fast.git
```

## Requirements

- ComfyUI with `comfy_api.latest`, native MiniMax H3 nodes (`comfy_extras.nodes_minimax_h3`), and native SAM 3 nodes (`comfy_extras.nodes_sam3`).
- No additional Python dependencies.
