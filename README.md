# minimax_h3_fast

Drop-in fast ComfyUI custom nodes for **MiniMax H3 Reference-to-Video / Inpainting** and **native SAM 3.1 detection**. All optimizations are scoped to node execution with zero ComfyUI core edits and no extra dependencies.

## Nodes

### `MiniMaxH3ReferenceToVideoFast` — *MiniMax H3 Reference to Video (Fast)*
Drop-in faster replacement for ComfyUI's `MiniMaxH3ReferenceToVideo` (`model/conditioning/minimax`).

- **Fast preprocessing:** Trims reference video to `17k + 5` length before resizing, skips no-op resizes, and uses chunked GPU bicubic antialias resize (`resize_mode="gpu_bicubic"`).
- **Batched Qwen3-VL + native quant matmuls:** Batches equal-size video blocks into one ViT forward, replaces dense LM causal masks with native `is_causal=True` SDPA, runs in BF16, and unlocks native NVFP4/INT8 quantized matmuls (`qwen_precision="bf16_force_nvfp4"` / `"bf16_quant"`). Optional `qwen_video_scale` downscales only the 2 fps frames sent to Qwen3-VL while keeping Video VAE latents full-res.
- **Faster Video VAE encode:** Runs Qwen3-VL before Video VAE so the VAE stays hot in VRAM, enables fused `fp16_conv3d` (`vae_fp16_accum=True`), and supports `tiled_768` / `tiled_512` / `tiled_256` / `off` with batched tile encoding (`vae_tile_batch`) and automatic OOM fallback.
- **Reusable `ref_video_latent` output:** Exposes `ref_video_0`'s encoded latent directly so inpaint workflows can connect it to `SetLatentNoiseMask` and skip a duplicate `VAEEncode`.

### `SAM3_DetectFast` — *SAM3 Detect (Fast)*
Optimized native SAM 3.1 text detector for image/video batches (`image/detection`).

- **Shared ViT + batched frames:** Single ViT + detector FPN pass (skips unused tracker FPN) over configurable `batch_size` chunks, computing geometry class embeddings once per chunk.
- **Dynamic ViT resolution:** `detect_size` (`672`, `840`, `1008`) with temporary 2D RoPE scaling for non-native resolutions.
- **Frame striding:** `frame_stride` samples every Nth frame and bridges gaps via neighbor mask union.
- **Pruned segmentation head:** Runs `PixelDecoder` only on frames with detections and `MaskPredictor` only on kept queries (`refine_iterations=0` uses raw detector masks for fastest throughput).
- **Presence gating:** Optional `presence_gating` multiplies query scores by image presence score to suppress false positives on occluded/absent frames.

## Installation

Clone into your ComfyUI `custom_nodes` directory and restart ComfyUI:

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/shini-cell/minimax_h3_fast.git
```

## Requirements

- ComfyUI with `comfy_api.latest`, native MiniMax H3 nodes (`comfy_extras.nodes_minimax_h3`), and native SAM 3 nodes (`comfy_extras.nodes_sam3`).
- No additional Python dependencies.
