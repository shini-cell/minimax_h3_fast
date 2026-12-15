"""Fused FFmpeg video/mask loading and 17k+5 temporal padding nodes."""

from __future__ import annotations

import math
import os
import subprocess

import comfy.utils
import folder_paths
import numpy as np
import torch
from comfy_api.latest import io, ui

try:
    from ._ffmpeg import (
        check_interrupted,
        compute_target_size,
        expand_filename_prefix,
        find_ffmpeg,
        pad_17k5,
        probe_video,
        run_cancellable_subprocess,
    )
except ImportError:
    from _ffmpeg import (
        check_interrupted,
        compute_target_size,
        expand_filename_prefix,
        find_ffmpeg,
        pad_17k5,
        probe_video,
        run_cancellable_subprocess,
    )

_VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v", ".gif"}

# Per-node (last_fingerprint_key, epoch) so toggling & reverting params (e.g. cap 0 -> 50 -> 0)
# invalidates stale ComfyUI RAMPressureCache entries without breaking caching on unchanged runs.
_LOAD_VIDEO_FAST_EPOCHS: dict[str, tuple[tuple, int]] = {}


def _read_exact(stream, size: int) -> bytes:
    chunk = stream.read(size)
    if not chunk or len(chunk) == size:
        return chunk
    buf = bytearray(chunk)
    while len(buf) < size:
        more = stream.read(size - len(buf))
        if not more:
            break
        buf.extend(more)
    return bytes(buf)


def _estimate_frame_count(
    probe: dict,
    out_fps: float,
    skip_first_frames: int,
    frame_load_cap: int,
) -> int:
    dur = float(probe.get("duration") or 0.0)
    if dur > 0.0:
        est_total = int(math.ceil(dur * out_fps))
    elif probe.get("nb_frames"):
        src_fps = float(probe.get("fps") or out_fps)
        est_total = int(math.ceil(float(probe["nb_frames"]) * out_fps / max(src_fps, 1e-6)))
    else:
        est_total = frame_load_cap if frame_load_cap > 0 else 1

    est_frames = max(1, est_total - max(0, skip_first_frames))
    if frame_load_cap > 0:
        est_frames = min(est_frames, frame_load_cap)
    return max(1, est_frames)


def _extract_audio(
    video_path: str,
    out_fps: float,
    skip_first_frames: int,
    orig_frames: int,
    padded_frames: int,
) -> dict | None:
    cmd = [find_ffmpeg(), "-v", "error"]
    if skip_first_frames > 0:
        cmd.extend(["-ss", f"{skip_first_frames / out_fps:.6f}"])
    cmd.extend([
        "-t",
        f"{orig_frames / out_fps:.6f}",
        "-i",
        str(video_path),
        "-vn",
        "-f",
        "f32le",
        "-ac",
        "2",
        "-ar",
        "44100",
        "pipe:1",
    ])
    proc = run_cancellable_subprocess(cmd, capture_stdout=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"ffmpeg audio decode failed ({proc.returncode}): {proc.stderr.decode(errors='replace').strip()}"
        )
    raw = proc.stdout
    usable = (len(raw) // 8) * 8
    if usable == 0:
        return None

    arr = np.frombuffer(raw[:usable], dtype="<f4").copy().reshape(-1, 2).T
    wav = torch.from_numpy(arr).to(dtype=torch.float32).unsqueeze(0).contiguous()
    target_samples = round(padded_frames / out_fps * 44100)
    if wav.shape[-1] < target_samples:
        pad = torch.zeros((1, 2, target_samples - wav.shape[-1]), dtype=torch.float32)
        wav = torch.cat([wav, pad], dim=-1)
    return {"waveform": wav, "sample_rate": 44100}


def load_video_frames_padded(
    video_path: str,
    megapixels: float,
    force_rate: float = 24.0,
    frame_load_cap: int = 0,
    skip_first_frames: int = 0,
    multiple: int = 32,
    pad_to_17k5: bool = True,
    as_mask: bool = False,
) -> tuple[torch.Tensor, int, int, int, int, dict | None, float]:
    """Decode, resize, and optionally 17k+5-pad video/mask frames in one FFmpeg pipe pass."""
    check_interrupted()
    probe = probe_video(video_path)
    tw, th = compute_target_size(probe["width"], probe["height"], megapixels, multiple)
    out_fps = float(force_rate) if force_rate and force_rate > 0 else float(probe["fps"] or 24.0)

    est_frames = _estimate_frame_count(probe, out_fps, skip_first_frames, frame_load_cap)
    est_pad = pad_17k5(est_frames) if pad_to_17k5 else est_frames
    pbar = comfy.utils.ProgressBar(est_frames)

    frame_shape = (th, tw) if as_mask else (th, tw, 3)
    frame_bytes = th * tw * (1 if as_mask else 3)
    buf = torch.empty((est_pad, *frame_shape), dtype=torch.float32)

    vf_parts: list[str] = []
    if force_rate and force_rate > 0:
        vf_parts.append(f"fps={force_rate}")
    if skip_first_frames > 0:
        vf_parts.append(f"trim=start_frame={skip_first_frames},setpts=PTS-STARTPTS")
    vf_parts.append(f"scale={tw}:{th}:flags=bicubic")

    pix_fmt = "gray" if as_mask else "rgb24"
    cmd = [find_ffmpeg(), "-v", "error", "-i", str(video_path), "-vf", ",".join(vf_parts)]
    if frame_load_cap > 0:
        cmd.extend(["-frames:v", str(frame_load_cap)])
    cmd.extend(["-f", "rawvideo", "-pix_fmt", pix_fmt, "pipe:1"])

    overflow: list[torch.Tensor] = []
    actual = 0
    truncated_len: int | None = None
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        assert proc.stdout is not None and proc.stderr is not None
        while True:
            check_interrupted()
            raw = _read_exact(proc.stdout, frame_bytes)
            if not raw:
                break
            if len(raw) != frame_bytes:
                truncated_len = len(raw)
                break
            arr = np.frombuffer(bytearray(raw), dtype=np.uint8).reshape(frame_shape)
            frame_u8 = torch.from_numpy(arr)
            if actual < est_pad:
                buf[actual].copy_(frame_u8).div_(255.0)
            else:
                overflow.append(frame_u8)
            actual += 1
            pbar.update_absolute(actual, total=max(est_frames, actual))
        proc.stdout.close()
        stderr_bytes = proc.stderr.read()
        proc.stderr.close()
        returncode = proc.wait()
    except BaseException:
        if proc.stdout is not None and not proc.stdout.closed:
            proc.stdout.close()
        if proc.poll() is None:
            proc.kill()
        if proc.stderr is not None and not proc.stderr.closed:
            proc.stderr.close()
        proc.wait()
        raise

    if returncode != 0:
        raise RuntimeError(
            f"ffmpeg decode failed ({returncode}): {stderr_bytes.decode(errors='replace').strip()}"
        )
    if truncated_len is not None:
        raise RuntimeError(f"ffmpeg emitted truncated frame ({truncated_len} != {frame_bytes} bytes)")
    if actual == 0:
        raise ValueError(f"No video frames decoded from {video_path}")

    if actual != est_frames:
        pbar.update_absolute(actual, total=actual)

    padded_frames = pad_17k5(actual) if pad_to_17k5 else actual
    if overflow or padded_frames != est_pad:
        out = torch.empty((padded_frames, *frame_shape), dtype=torch.float32)
        keep = min(actual, est_pad)
        out[:keep].copy_(buf[:keep])
        for i, ov in enumerate(overflow):
            out[est_pad + i].copy_(ov).div_(255.0)
        del buf, overflow
    else:
        out = buf
        del overflow

    if padded_frames > actual:
        out[actual:padded_frames] = out[actual - 1]

    check_interrupted()
    audio = (
        _extract_audio(video_path, out_fps, skip_first_frames, actual, padded_frames)
        if probe["has_audio"] and not as_mask
        else None
    )
    return out, actual, padded_frames, tw, th, audio, out_fps


def _list_input_videos() -> list[str]:
    input_dir = folder_paths.get_input_directory()
    if not input_dir or not os.path.isdir(input_dir):
        return []
    files = [f for f in os.listdir(input_dir) if os.path.isfile(os.path.join(input_dir, f))]
    filter_fn = getattr(folder_paths, "filter_files_content_types", None)
    if filter_fn is not None:
        return filter_fn(files, ["video"])
    return [f for f in files if os.path.splitext(f)[1].lower() in _VIDEO_EXTENSIONS]


class LoadVideoFast(io.ComfyNode):
    """Fused FFmpeg video/mask loader with pre-allocated 17k+5 temporal padding."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        files = _list_input_videos()
        return io.Schema(
            node_id="LoadVideoFast",
            display_name="Load Video (Fast)",
            category="video/minimax",
            has_intermediate_output=True,
            inputs=[
                io.Combo.Input("video", options=sorted(files), upload=io.UploadType.video),
                io.Float.Input("megapixels", default=0.98, min=0.05, max=16.0, step=0.02),
                io.Float.Input("force_rate", default=24.0, min=0.0, max=240.0, step=1.0),
                io.Int.Input("frame_load_cap", default=0, min=0, max=100000),
                io.Int.Input("skip_first_frames", default=0, min=0, max=100000),
                io.Boolean.Input("pad_to_17k5", default=True),
                io.Boolean.Input("as_mask", default=False),
                io.Int.Input("resolution_steps", default=32, min=8, max=128, step=8),
            ],
            hidden=[io.Hidden.unique_id],
            outputs=[
                io.Image.Output("images"),
                io.Mask.Output("mask"),
                io.Int.Output("orig_frames"),
                io.Int.Output("padded_frames"),
                io.Int.Output("width"),
                io.Int.Output("height"),
                io.Audio.Output("audio"),
                io.Float.Output("fps"),
                io.Float.Output("megapixels"),
                io.String.Output("video_path"),
            ],
        )

    @classmethod
    def execute(
        cls,
        video: str,
        megapixels: float = 0.98,
        force_rate: float = 24.0,
        frame_load_cap: int = 0,
        skip_first_frames: int = 0,
        pad_to_17k5: bool = True,
        as_mask: bool = False,
        resolution_steps: int = 32,
    ) -> io.NodeOutput:
        video_path = folder_paths.get_annotated_filepath(video)
        tensor, orig_frames, padded_frames, width, height, audio, fps = load_video_frames_padded(
            video_path=video_path,
            megapixels=megapixels,
            force_rate=force_rate,
            frame_load_cap=frame_load_cap,
            skip_first_frames=skip_first_frames,
            multiple=resolution_steps,
            pad_to_17k5=pad_to_17k5,
            as_mask=as_mask,
        )

        if as_mask:
            images = torch.zeros((1, 1, 1, 3), dtype=torch.float32)
            mask = tensor
        else:
            images = tensor
            try:
                st = os.stat(video_path)
                file_sig = (st.st_mtime, st.st_size)
            except OSError:
                file_sig = (None, None)
            images._minimax_source_key = (
                os.path.abspath(video_path),
                *file_sig,
                float(force_rate),
                int(frame_load_cap),
                int(skip_first_frames),
            )
            mask = torch.zeros((1, 1, 1), dtype=torch.float32)

        annotated_fn = getattr(folder_paths, "annotated_filepath", None)
        rel_name, _ = annotated_fn(video) if annotated_fn is not None else (video, None)
        subfolder, _, filename = rel_name.replace("\\", "/").rpartition("/")
        preview = ui.PreviewVideo([ui.SavedResult(filename, subfolder, io.FolderType.input)])

        return io.NodeOutput(
            images,
            mask,
            orig_frames,
            padded_frames,
            width,
            height,
            audio,
            fps,
            float(megapixels),
            video_path,
            ui=preview,
        )

    @classmethod
    def fingerprint_inputs(cls, video: str, **kwargs):
        video_path = folder_paths.get_annotated_filepath(video)
        try:
            st = os.stat(video_path)
            file_sig = (st.st_mtime, st.st_size)
        except OSError:
            file_sig = (None, None)
        key = (os.path.abspath(video_path), *file_sig, tuple(sorted(kwargs.items())))
        hidden = getattr(cls, "hidden", None)
        node_key = str(getattr(hidden, "unique_id", None) or "_default")
        prev = _LOAD_VIDEO_FAST_EPOCHS.get(node_key)
        if prev is None or prev[0] != key:
            epoch = 1 if prev is None else prev[1] + 1
            _LOAD_VIDEO_FAST_EPOCHS[node_key] = (key, epoch)
        else:
            epoch = prev[1]
        return (*key, epoch)

    @classmethod
    def validate_inputs(cls, video: str, **kwargs):
        if not video or not folder_paths.exists_annotated_filepath(video):
            return f"Invalid video file: {video}"
        return True


def compare_video_files(
    source_path: str,
    output_path: str,
    dest_path: str,
    skip_first_frames: int = 0,
    crf: int = 23,
) -> str:
    """Normalize source to output fps/size/SAR and encode side-by-side hstack MP4."""
    check_interrupted()
    out_info = probe_video(output_path)
    out_w = int(out_info["width"])
    out_h = int(out_info["height"])
    out_fps = float(out_info["fps"] or 24.0)

    out_dir = os.path.dirname(os.path.abspath(dest_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    trim_part = f",trim=start_frame={int(skip_first_frames)}" if skip_first_frames and skip_first_frames > 0 else ""
    pad_even = ",pad=ceil(iw/2)*2:ceil(ih/2)*2" if out_h % 2 else ""
    fc = (
        f"[0:v]fps={out_fps}{trim_part},scale={out_w}:{out_h}:flags=bicubic,setsar=1,setpts=PTS-STARTPTS[left];"
        f"[1:v]setsar=1,setpts=PTS-STARTPTS[right];"
        f"[left][right]hstack=inputs=2:shortest=1{pad_even}[v]"
    )

    cmd = [
        find_ffmpeg(),
        "-v",
        "error",
        "-y",
        "-i",
        str(source_path),
        "-i",
        str(output_path),
        "-filter_complex",
        fc,
        "-map",
        "[v]",
        "-map",
        "1:a?",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        str(int(crf)),
        "-preset",
        "fast",
    ]
    if out_info["has_audio"]:
        cmd.extend(["-c:a", "copy"])
    cmd.extend(["-shortest", "-movflags", "+faststart", str(dest_path)])

    try:
        proc = run_cancellable_subprocess(cmd)
        if proc.returncode != 0:
            raise RuntimeError(
                f"ffmpeg compare failed ({proc.returncode}): {proc.stderr.decode(errors='replace').strip()}"
            )
    except BaseException:
        if os.path.exists(dest_path):
            os.unlink(dest_path)
        raise
    return dest_path


class VideoCompareFilesFast(io.ComfyNode):
    """Disk-to-disk normalized FFmpeg horizontal side-by-side video comparison."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="VideoCompareFilesFast",
            display_name="Compare Video Files (Fast)",
            category="video/minimax",
            is_output_node=True,
            inputs=[
                io.String.Input("source_video_path", force_input=True),
                io.String.Input("output_video_path", force_input=True),
                io.String.Input("filename_prefix", default="comparison"),
                io.Int.Input("crf", default=23, min=0, max=51),
                io.Int.Input("skip_first_frames", default=0, min=0, max=100000),
                io.Boolean.Input("save_output", default=False),
            ],
            outputs=[io.String.Output(display_name="video_path")],
        )

    @classmethod
    def execute(
        cls,
        source_video_path: str,
        output_video_path: str,
        filename_prefix: str = "comparison",
        crf: int = 23,
        skip_first_frames: int = 0,
        save_output: bool = False,
    ) -> io.NodeOutput:
        out_info = probe_video(output_video_path)
        out_w = int(out_info["width"])
        out_h = int(out_info["height"])

        folder_type = io.FolderType.output if save_output else io.FolderType.temp
        base_dir = folder_paths.get_output_directory() if save_output else folder_paths.get_temp_directory()
        prefix = expand_filename_prefix(filename_prefix or "comparison")
        full_output_folder, filename, counter, subfolder, _ = folder_paths.get_save_image_path(
            prefix, base_dir, out_w * 2, out_h
        )
        file = f"{filename}_{counter:05}_.mp4"
        dest_path = os.path.join(full_output_folder, file)

        compare_video_files(
            source_video_path,
            output_video_path,
            dest_path,
            skip_first_frames=skip_first_frames,
            crf=crf,
        )
        return io.NodeOutput(dest_path, ui=ui.PreviewVideo([ui.SavedResult(file, subfolder, folder_type)]))
