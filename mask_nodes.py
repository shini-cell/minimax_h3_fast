"""Single-channel mask preparation and chunked GPU mask preview nodes."""

from __future__ import annotations

import os
import re
import subprocess

import cv2
import folder_paths
import numpy as np
import torch
import torch.nn.functional as F
from comfy_api.latest import io, ui

if __package__:
    from ._ffmpeg import (
        bt709_input_args,
        bt709_output_vf_args,
        expand_filename_prefix,
        find_ffmpeg,
    )
else:
    from _ffmpeg import (
        bt709_input_args,
        bt709_output_vf_args,
        expand_filename_prefix,
        find_ffmpeg,
    )


def _to_3d_mask(mask_or_image: torch.Tensor) -> torch.Tensor:
    """Normalize a 2D/3D/4D mask or image tensor to 3D [N, H, W]."""
    if mask_or_image.ndim == 2:
        return mask_or_image.unsqueeze(0)
    if mask_or_image.ndim == 3:
        return mask_or_image
    if mask_or_image.ndim == 4:
        if mask_or_image.shape[1] in (1, 3, 4) and mask_or_image.shape[-1] not in (1, 3, 4):
            return mask_or_image[:, 0]
        return mask_or_image[..., 0]
    raise ValueError(f"Expected 2D, 3D, or 4D tensor, got {mask_or_image.ndim}D")


def _normalize_video(video: torch.Tensor) -> torch.Tensor:
    """Normalize a 3D [H, W, C] or 4D [N, H, W, C] video tensor to 4D."""
    if video.ndim == 3:
        return video.unsqueeze(0)
    if video.ndim == 4:
        return video
    raise ValueError(f"Expected 3D or 4D video tensor, got {video.ndim}D")


def _parse_rgb_color(color: str) -> tuple[float, float, float]:
    parts = [p for p in re.split(r"[,\s]+", color.strip("()[] ")) if p]
    if len(parts) != 3:
        raise ValueError(f"Expected 'R, G, B' color string, got {color!r}")
    vals = [max(0.0, min(255.0, float(p))) / 255.0 for p in parts]
    return vals[0], vals[1], vals[2]


def prep_mask_single_channel(
    mask_or_image: torch.Tensor,
    target_width: int = 0,
    target_height: int = 0,
    target_frames: int = 0,
    threshold: float = 0.5,
    grow: int = 32,
    blur: int = 16,
    invert: bool = False,
) -> torch.Tensor:
    """Resize, threshold, morph, blur, and tail-pad a mask into one [N, H, W] buffer."""
    src = _to_3d_mask(mask_or_image)
    src_n, src_h, src_w = int(src.shape[0]), int(src.shape[1]), int(src.shape[2])
    out_h = target_height if target_height > 0 else src_h
    out_w = target_width if target_width > 0 else src_w
    out_n = target_frames if target_frames > 0 else src_n

    out = torch.empty((out_n, out_h, out_w), dtype=torch.float32)
    if src_n == 0:
        out.zero_()
        return out

    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3)) if grow != 0 else None
    copy_n = min(src_n, out_n)
    blur_k = blur * 2 + 1 if blur > 0 else 0

    for i in range(copy_n):
        f = np.ascontiguousarray(src[i].detach().cpu().float().numpy(), dtype=np.float32)
        if (src_h, src_w) != (out_h, out_w):
            f = cv2.resize(f, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
        f = (f > threshold).astype(np.float32)
        if grow > 0:
            f = cv2.dilate(f, kernel, iterations=grow)
        elif grow < 0:
            f = cv2.erode(f, kernel, iterations=-grow)
        if blur_k > 0:
            f = cv2.GaussianBlur(f, (blur_k, blur_k), 0)
        if invert:
            f = 1.0 - f
        out[i].copy_(torch.from_numpy(np.ascontiguousarray(f)))

    if out_n > src_n and src_n > 0:
        out[src_n:out_n] = out[src_n - 1]
    return out


def render_mask_preview_video(
    mask: torch.Tensor,
    out_path: str,
    fps: float,
    video: torch.Tensor | None = None,
    active_frames: int = 0,
    color: str = "8, 143, 143",
    crf: int = 23,
    chunk_size: int = 16,
) -> str:
    """Stream mask overlay (with video) or raw B&W mask (without video) to an H.264 MP4."""
    mask3 = _to_3d_mask(mask)
    n = min(int(mask3.shape[0]), active_frames) if active_frames > 0 else int(mask3.shape[0])

    if video is not None:
        video = _normalize_video(video)
        n = min(n, int(video.shape[0]))
        w, h = int(video.shape[2]), int(video.shape[1])
    else:
        w, h = int(mask3.shape[2]), int(mask3.shape[1])

    if n <= 0:
        raise ValueError("render_mask_preview_video requires at least 1 frame")

    chunk_size = max(1, int(chunk_size))
    parent = os.path.dirname(os.path.abspath(out_path))
    if parent:
        os.makedirs(parent, exist_ok=True)

    pix_fmt = "rgb24" if video is not None else "gray"
    cmd = [
        find_ffmpeg(),
        *bt709_input_args(w, h, fps, pix_fmt),
        *bt709_output_vf_args(),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        str(crf),
        "-preset",
        "fast",
        "-movflags",
        "+faststart",
        "-y",
        str(out_path),
    ]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    color_t = (
        torch.tensor(_parse_rgb_color(color), dtype=torch.float32, device=device).view(1, 1, 1, 3)
        if video is not None
        else None
    )

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    broken_pipe = False
    try:
        with torch.no_grad():
            for start in range(0, n, chunk_size):
                end = min(start + chunk_size, n)
                if video is not None:
                    vid_c = video[start:end, :, :, :3].to(device=device, dtype=torch.float32)
                    if vid_c.shape[-1] == 1:
                        vid_c = vid_c.expand(-1, -1, -1, 3)
                    m_c = mask3[start:end].to(device=device, dtype=torch.float32)
                    if (int(m_c.shape[1]), int(m_c.shape[2])) != (h, w):
                        m_c = F.interpolate(
                            m_c.unsqueeze(1), size=(h, w), mode="bilinear", align_corners=False
                        ).squeeze(1)
                    alpha = m_c.clamp(0.0, 1.0).unsqueeze(-1) * 0.5
                    chunk_t = vid_c * (1.0 - alpha) + color_t * alpha
                else:
                    chunk_t = mask3[start:end].float()
                raw_bytes = (
                    (chunk_t.clamp(0.0, 1.0) * 255.0)
                    .round()
                    .to(torch.uint8)
                    .cpu()
                    .contiguous()
                    .numpy()
                    .tobytes()
                )
                try:
                    assert proc.stdin is not None
                    proc.stdin.write(raw_bytes)
                except BrokenPipeError:
                    broken_pipe = True
                    break

        if proc.stdin is not None and not proc.stdin.closed:
            proc.stdin.close()
        stderr_data = proc.stderr.read() if proc.stderr is not None else b""
        if proc.stderr is not None and not proc.stderr.closed:
            proc.stderr.close()
        rc = proc.wait()
    except Exception:
        if proc.stdin is not None and not proc.stdin.closed:
            try:
                proc.stdin.close()
            except OSError:
                pass
        if proc.poll() is None:
            proc.kill()
        if proc.stderr is not None and not proc.stderr.closed:
            proc.stderr.close()
        proc.wait()
        raise

    if broken_pipe or rc != 0:
        err = stderr_data.decode(errors="replace").strip()
        raise RuntimeError(f"ffmpeg mask preview failed ({rc}): {err}")
    return str(out_path)


class MaskPrepFast(io.ComfyNode):
    """Single-channel mask resize, threshold, grow/erode, blur, invert, and tail padding."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MaskPrepFast",
            display_name="Prep Mask (Fast 1-ch)",
            category="mask/minimax",
            inputs=[
                io.AnyType.Input("mask"),
                io.Int.Input("grow", default=32, min=-512, max=512),
                io.Int.Input("blur", default=16, min=0, max=512),
                io.Float.Input("threshold", default=0.5, min=0.0, max=1.0, step=0.01),
                io.Boolean.Input("invert", default=False),
                io.Int.Input("target_width", default=0, min=0, max=8192, optional=True),
                io.Int.Input("target_height", default=0, min=0, max=8192, optional=True),
                io.Int.Input("target_frames", default=0, min=0, max=100000, optional=True),
            ],
            outputs=[io.Mask.Output(display_name="mask")],
        )

    @classmethod
    def execute(
        cls,
        mask: torch.Tensor,
        grow: int = 32,
        blur: int = 16,
        threshold: float = 0.5,
        invert: bool = False,
        target_width: int = 0,
        target_height: int = 0,
        target_frames: int = 0,
    ) -> io.NodeOutput:
        return io.NodeOutput(
            prep_mask_single_channel(
                mask,
                target_width=target_width,
                target_height=target_height,
                target_frames=target_frames,
                threshold=threshold,
                grow=grow,
                blur=blur,
                invert=invert,
            )
        )


class MaskVideoPreviewFast(io.ComfyNode):
    """Streaming chunked GPU mask overlay preview or raw B&W mask MP4 saver."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MaskVideoPreviewFast",
            display_name="Mask Video Preview (Fast)",
            category="mask/minimax",
            is_output_node=True,
            inputs=[
                io.Mask.Input("mask"),
                io.Float.Input("fps", default=24.0, min=0.1, max=240.0, step=0.1),
                io.String.Input("filename_prefix", default="preview"),
                io.Int.Input("crf", default=23, min=0, max=51),
                io.Boolean.Input("save_output", default=False),
                io.String.Input("color", default="8, 143, 143"),
                io.Image.Input("video", optional=True),
                io.Int.Input("active_frames", default=0, min=0, max=100000, optional=True),
            ],
            outputs=[io.String.Output(display_name="video_path")],
        )

    @classmethod
    def execute(
        cls,
        mask: torch.Tensor,
        fps: float = 24.0,
        filename_prefix: str = "preview",
        crf: int = 23,
        save_output: bool = False,
        color: str = "8, 143, 143",
        video: torch.Tensor | None = None,
        active_frames: int = 0,
    ) -> io.NodeOutput:
        mask3 = _to_3d_mask(mask)
        if video is not None:
            video = _normalize_video(video)
            w, h = int(video.shape[2]), int(video.shape[1])
        else:
            w, h = int(mask3.shape[2]), int(mask3.shape[1])

        folder_type = io.FolderType.output if save_output else io.FolderType.temp
        base_dir = folder_paths.get_output_directory() if save_output else folder_paths.get_temp_directory()
        prefix = expand_filename_prefix(filename_prefix or "preview")
        full_output_folder, filename, counter, subfolder, _ = folder_paths.get_save_image_path(
            prefix, base_dir, w, h
        )
        file = f"{filename}_{counter:05}_.mp4"
        out_path = os.path.join(full_output_folder, file)

        render_mask_preview_video(
            mask3,
            out_path,
            fps=fps,
            video=video,
            active_frames=active_frames,
            color=color,
            crf=crf,
        )
        return io.NodeOutput(out_path, ui=ui.PreviewVideo([ui.SavedResult(file, subfolder, folder_type)]))
