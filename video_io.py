"""Fused FFmpeg video/mask loading and 17k+5 temporal padding nodes."""

from __future__ import annotations

import hashlib
import math
import os
import re
import shutil
import subprocess
import tempfile
import time

import comfy.model_management
import comfy.utils
import folder_paths
import numpy as np
import torch
from comfy_api.latest import io, ui

try:
    from ._ffmpeg import (
        _PipeWriter,
        bt709_color_tags,
        bt709_input_args,
        bt709_output_vf_args,
        bt709_yuv_input_args,
        build_decode_video_cmd,
        check_interrupted,
        compute_target_size,
        encoder_yuv_pix_fmt,
        expand_filename_prefix,
        find_ffmpeg,
        make_probe_image,
        mux_audio_and_metadata,
        pad_17k5,
        probe_exact_frame_count,
        probe_video,
        read_exact_into,
        rgb_to_yuv_bytes,
        run_cancellable_subprocess,
        video_encoder_args,
        wait_process_cancellable,
        write_ffmetadata_file,
        write_metadata_png,
    )
    from ._mask_cache import file_size_safe, format_bytes_short, format_duration_short, preview_with_status
except ImportError:
    from _ffmpeg import (
        _PipeWriter,
        bt709_color_tags,
        bt709_input_args,
        bt709_output_vf_args,
        bt709_yuv_input_args,
        build_decode_video_cmd,
        check_interrupted,
        compute_target_size,
        encoder_yuv_pix_fmt,
        expand_filename_prefix,
        find_ffmpeg,
        make_probe_image,
        mux_audio_and_metadata,
        pad_17k5,
        probe_exact_frame_count,
        probe_video,
        read_exact_into,
        rgb_to_yuv_bytes,
        run_cancellable_subprocess,
        video_encoder_args,
        wait_process_cancellable,
        write_ffmetadata_file,
        write_metadata_png,
    )
    from _mask_cache import file_size_safe, format_bytes_short, format_duration_short, preview_with_status

_VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v", ".gif"}

# Per-node (last_fingerprint_key, epoch) so toggling & reverting params (e.g. cap 0 -> 50 -> 0)
# invalidates stale ComfyUI RAMPressureCache entries without breaking caching on unchanged runs.
_LOAD_VIDEO_FAST_EPOCHS: dict[str, tuple[tuple, int]] = {}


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


def _available_ram_bytes() -> int:
    """Return available system RAM in bytes, or 0 if unavailable."""
    try:
        import psutil
        return int(psutil.virtual_memory().available)
    except Exception:
        return 0


def _extract_audio(
    video_path: str,
    out_fps: float,
    skip_first_frames: int,
    orig_frames: int,
    padded_frames: int,
) -> dict | None:
    dur_s = orig_frames / out_fps
    if skip_first_frames > 0:
        start_s = skip_first_frames / out_fps
        af = f"atrim=start={start_s:.6f}:duration={dur_s:.6f},asetpts=PTS-STARTPTS"
    else:
        af = f"atrim=duration={dur_s:.6f},asetpts=PTS-STARTPTS"
    cmd = [
        find_ffmpeg(),
        "-v",
        "error",
        "-i",
        str(video_path),
        "-vn",
        "-af",
        af,
        "-f",
        "f32le",
        "-ac",
        "2",
        "-ar",
        "44100",
        "pipe:1",
    ]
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
    if wav.shape[-1] > target_samples:
        wav = wav[..., :target_samples].contiguous()
    elif wav.shape[-1] < target_samples:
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
    avail_ram = _available_ram_bytes()
    prealloc_budget = max(256 * 1024**2, avail_ram // 2) if avail_ram > 0 else 2 * 1024**3
    est_bytes = est_pad * frame_bytes * 4
    if est_bytes <= prealloc_budget:
        buf: torch.Tensor | None = torch.empty((est_pad, *frame_shape), dtype=torch.float32)
        est_pad_alloc = est_pad
    else:
        buf = None
        est_pad_alloc = 0

    pix_fmt = "gray" if as_mask else "rgb24"
    cmd = build_decode_video_cmd(
        video_path,
        tw,
        th,
        force_rate=force_rate,
        skip_first_frames=skip_first_frames,
        frame_load_cap=frame_load_cap,
        pix_fmt=pix_fmt,
    )

    chunk_frames = 4
    raw_buf = bytearray(frame_bytes * chunk_frames)
    mv = memoryview(raw_buf)
    u8_view = np.frombuffer(raw_buf, dtype=np.uint8).reshape(chunk_frames, *frame_shape)
    chunk_t = torch.from_numpy(u8_view)

    overflow: list[torch.Tensor] = []
    actual = 0
    truncated_len: int | None = None
    stderr_file = tempfile.TemporaryFile()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=stderr_file)
    try:
        assert proc.stdout is not None
        while True:
            check_interrupted()
            got = read_exact_into(proc.stdout, mv)
            if got == 0:
                break
            got_f = got // frame_bytes
            rem = got % frame_bytes
            if got_f > 0:
                fit = min(got_f, max(0, est_pad_alloc - actual)) if buf is not None else 0
                if fit > 0 and buf is not None:
                    buf[actual : actual + fit].copy_(chunk_t[:fit]).div_(255.0)
                if fit < got_f:
                    for i in range(fit, got_f):
                        overflow.append(chunk_t[i].clone())
                for k in range(1, got_f + 1):
                    pbar.update_absolute(actual + k, total=max(est_frames, actual + k))
                actual += got_f
            if rem != 0:
                truncated_len = rem
                break
            if got < len(mv):
                break
        proc.stdout.close()
        returncode = proc.wait()
        stderr_file.seek(0)
        stderr_bytes = stderr_file.read()
    except BaseException:
        if proc.stdout is not None and not proc.stdout.closed:
            proc.stdout.close()
        if proc.poll() is None:
            proc.kill()
        proc.wait()
        raise
    finally:
        stderr_file.close()
        mv.release()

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
    if buf is None:
        out = torch.empty((padded_frames, *frame_shape), dtype=torch.float32)
        for i, ov in enumerate(overflow):
            out[i].copy_(ov).div_(255.0)
        del overflow
    elif overflow or padded_frames > est_pad_alloc:
        out = torch.empty((padded_frames, *frame_shape), dtype=torch.float32)
        keep = min(actual, est_pad_alloc)
        out[:keep].copy_(buf[:keep])
        for i, ov in enumerate(overflow):
            out[est_pad_alloc + i].copy_(ov).div_(255.0)
        del buf, overflow
    elif padded_frames < est_pad_alloc:
        # Shrink unshared buffer storage in-place (avoids 2x RAM spike on over-estimated duration).
        buf.untyped_storage().resize_(padded_frames * frame_bytes * 4)
        out = buf[:padded_frames]
        del overflow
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


def _needs_preview_alias(filename: str) -> bool:
    """Return True if ComfyUI /view rejects or misparses filename."""
    return (
        ".." in filename
        or filename.startswith(("blake3:", "/"))
        or filename.endswith(("[input]", "[output]", "[temp]"))
        or any(ord(c) < 0x20 or ord(c) == 0x7F for c in filename)
    )


def _alias_video_to_temp(video_path: str, filename: str) -> ui.SavedResult:
    """Create a deterministic hardlink (or copy fallback) of video_path inside ComfyUI's temp directory."""
    try:
        st = os.stat(video_path)
        key = f"{os.path.abspath(video_path)}|{st.st_size}|{st.st_mtime_ns}"
    except OSError:
        key = os.path.abspath(video_path)
    ext = os.path.splitext(filename)[1].lower()
    if not ext or not re.fullmatch(r"\.[a-z0-9]{1,8}", ext):
        ext = ".mp4"
    digest = hashlib.blake2b(key.encode("utf-8", errors="surrogateescape"), digest_size=8).hexdigest()
    alias_name = f"minimax_preview_{digest}{ext}"
    tmp_dir = folder_paths.get_temp_directory()
    os.makedirs(tmp_dir, exist_ok=True)
    alias_path = os.path.join(tmp_dir, alias_name)
    if not os.path.isfile(alias_path):
        try:
            os.link(video_path, alias_path)
        except FileExistsError:
            pass
        except OSError:
            tmp_copy = f"{alias_path}.tmp.{os.getpid()}.{time.time_ns()}"
            try:
                shutil.copy2(video_path, tmp_copy)
                os.replace(tmp_copy, alias_path)
            except BaseException:
                try:
                    os.unlink(tmp_copy)
                except OSError:
                    pass
                raise
    return ui.SavedResult(alias_name, "", io.FolderType.temp)


def _preview_video_result(video_path: str, filename: str, subfolder: str) -> ui.SavedResult:
    """Return a /view-safe SavedResult, aliasing problematic names into temp/ via hardlink (copy fallback)."""
    if not _needs_preview_alias(filename):
        return ui.SavedResult(filename, subfolder, io.FolderType.input)
    if not os.path.isfile(video_path):
        return ui.SavedResult(filename, subfolder, io.FolderType.input)
    return _alias_video_to_temp(video_path, filename)


def _view_result_for_path(video_path: str) -> ui.SavedResult:
    """Resolve an arbitrary local video path to a /view-safe SavedResult with zero copy when inside ComfyUI dirs."""
    abs_path = os.path.realpath(video_path)
    base_name = os.path.basename(video_path) or "video.mp4"
    candidates = (
        (folder_paths.get_output_directory(), io.FolderType.output),
        (folder_paths.get_input_directory(), io.FolderType.input),
        (folder_paths.get_temp_directory(), io.FolderType.temp),
    )
    for root, folder_type in candidates:
        if not root:
            continue
        try:
            abs_root = os.path.realpath(root)
            if os.path.commonpath([abs_root, abs_path]) == abs_root:
                rel = os.path.relpath(abs_path, abs_root).replace("\\", "/")
                if rel and not rel.startswith(".."):
                    sub, _, fname = rel.rpartition("/")
                    if fname and not _needs_preview_alias(fname) and not _needs_preview_alias(sub):
                        return ui.SavedResult(fname, sub, folder_type)
        except (OSError, ValueError):
            continue
    return _alias_video_to_temp(video_path, base_name)


class LoadVideoFast(io.ComfyNode):
    """Fused FFmpeg video/mask loader with pre-allocated 17k+5 temporal padding."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        files = _list_input_videos()
        return io.Schema(
            node_id="LoadVideoFast",
            display_name="Load Video (Fast)",
            category="shini/video",
            has_intermediate_output=True,
            inputs=[
                io.Combo.Input(
                    "video",
                    options=sorted(files),
                    upload=io.UploadType.video,
                    tooltip="Video file to load from the ComfyUI input folder.",
                ),
                io.Float.Input(
                    "megapixels",
                    default=1.5,
                    min=0.05,
                    max=16.0,
                    step=0.02,
                    tooltip="Target video size in megapixels (0.98 ~ 768x1344 portrait; higher is sharper but slower).",
                ),
                io.Float.Input(
                    "force_rate",
                    default=24.0,
                    min=0.0,
                    max=240.0,
                    step=1.0,
                    tooltip="Convert video to this frame rate (0 = keep original frame rate).",
                ),
                io.Int.Input(
                    "frame_load_cap",
                    default=0,
                    min=0,
                    max=100000,
                    tooltip="Maximum frames to load (0 = load full clip).",
                ),
                io.Int.Input(
                    "skip_first_frames",
                    default=0,
                    min=0,
                    max=100000,
                    tooltip="Number of frames to skip at the start of the video.",
                ),
                io.Boolean.Input(
                    "pad_to_17k5",
                    default=True,
                    advanced=True,
                    tooltip="Repeat the last frame so total length fits MiniMax H3's expected frame counts (17k+5).",
                ),
                io.Boolean.Input(
                    "as_mask",
                    default=False,
                    advanced=True,
                    tooltip="Load the video as a black-and-white mask instead of color frames.",
                ),
                io.Int.Input(
                    "resolution_steps",
                    default=32,
                    min=8,
                    max=128,
                    step=8,
                    advanced=True,
                    tooltip="Round output width and height to a multiple of this number.",
                ),
                io.Boolean.Input(
                    "decode_images",
                    default=True,
                    optional=True,
                    advanced=True,
                    tooltip="Decode full video frames into RAM. Turn off for disk-streaming workflows to save 5-14 GiB RAM (returns a 1x1 probe placeholder in images).",
                ),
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
                io.Int.Output("skip_first_frames"),
            ],
        )

    @classmethod
    def execute(
        cls,
        video: str,
        megapixels: float = 1.5,
        force_rate: float = 24.0,
        frame_load_cap: int = 0,
        skip_first_frames: int = 0,
        pad_to_17k5: bool = True,
        as_mask: bool = False,
        resolution_steps: int = 32,
        decode_images: bool = True,
    ) -> io.NodeOutput:
        video_path = folder_paths.get_annotated_filepath(video)
        stream_tag = ""
        source_probe: dict | None = None
        if not decode_images and not as_mask:
            check_interrupted()
            source_probe = probe_video(video_path)
            width, height = compute_target_size(source_probe["width"], source_probe["height"], megapixels, resolution_steps)
            fps = float(force_rate) if force_rate and force_rate > 0 else float(source_probe["fps"] or 24.0)
            orig_frames = probe_exact_frame_count(video_path, source_probe, fps, skip_first_frames, frame_load_cap)
            padded_frames = pad_17k5(orig_frames) if pad_to_17k5 else orig_frames
            audio = (
                _extract_audio(video_path, fps, skip_first_frames, orig_frames, padded_frames)
                if source_probe["has_audio"]
                else None
            )
            images = make_probe_image()
            mask = torch.zeros((1, 1, 1), dtype=torch.float32)
            stream_tag = " \u2022 stream"
        else:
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
        pad_n = padded_frames - orig_frames
        pad_str = f" ({orig_frames}+{pad_n}p)" if pad_n > 0 else ""
        preview = preview_with_status(
            ui.PreviewVideo([_preview_video_result(video_path, filename, subfolder)]),
            f"{width}\u00d7{height} \u2022 {padded_frames}f{pad_str} \u2022 {fps:g}fps{stream_tag}",
            "info",
        )
        if source_probe is not None:
            source_frames = _estimate_frame_count(source_probe, fps, 0, 0)
        elif frame_load_cap and frame_load_cap > 0:
            try:
                source_frames = _estimate_frame_count(probe_video(video_path), fps, 0, 0)
            except Exception:
                source_frames = orig_frames + max(0, int(skip_first_frames))
        else:
            source_frames = orig_frames + max(0, int(skip_first_frames))

        _orig_pv_as_dict = preview.as_dict
        _video_meta = [
            {
                "fps": float(fps),
                "orig_frames": int(orig_frames),
                "source_frames": int(max(orig_frames, source_frames)),
                "skip_first_frames": int(skip_first_frames),
                "frame_load_cap": int(frame_load_cap),
            }
        ]

        def _pv_as_dict_with_meta():
            d = dict(_orig_pv_as_dict())
            d["minimax_video_meta"] = _video_meta
            return d

        preview.as_dict = _pv_as_dict_with_meta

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
            int(skip_first_frames),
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
    use_gpu_codec: bool = True,
    out_info: dict | None = None,
) -> str:
    """Normalize source to output fps/size/SAR and encode side-by-side hstack MP4."""
    check_interrupted()
    if out_info is None:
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

    _, enc_args = video_encoder_args("h264-8bit", crf, out_w * 2, out_h, use_gpu=use_gpu_codec)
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
        *enc_args,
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
            category="shini/video",
            is_output_node=True,
            inputs=[
                io.String.Input("source_video_path", force_input=True, tooltip="Original video file path (left side)."),
                io.String.Input("output_video_path", force_input=True, tooltip="Generated video file path (right side)."),
                io.String.Input("filename_prefix", default="comparison", tooltip="Name prefix for the side-by-side MP4."),
                io.Int.Input(
                    "skip_first_frames",
                    default=0,
                    min=0,
                    max=100000,
                    tooltip="Match Load Video (Fast) skip_first_frames so left and right stay in sync.",
                ),
                io.Boolean.Input(
                    "save_output",
                    default=False,
                    tooltip="False = instant zero-encode interactive A/B compare; True = encode & save side-by-side hstack MP4 to output/.",
                ),
                io.Int.Input(
                    "crf",
                    default=23,
                    min=0,
                    max=51,
                    advanced=True,
                    tooltip="Video compression quality (lower = sharper, larger file).",
                ),
                io.Boolean.Input(
                    "use_gpu_codec",
                    default=True,
                    optional=True,
                    advanced=True,
                    tooltip="Use NVIDIA hardware encoding when available; falls back to CPU automatically.",
                ),
            ],
            outputs=[io.String.Output(display_name="video_path", tooltip="Path to the side-by-side comparison MP4.")],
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
        use_gpu_codec: bool = True,
    ) -> io.NodeOutput:
        t0 = time.perf_counter()
        out_info = probe_video(output_video_path)
        out_w = int(out_info["width"])
        out_h = int(out_info["height"])
        out_fps = float(out_info["fps"] or 24.0)

        if not save_output:
            src_info = probe_video(source_video_path)
            src_fps = float(src_info["fps"] or out_fps)
            out_frames = _estimate_frame_count(out_info, out_fps, 0, 0)
            src_frames = _estimate_frame_count(src_info, out_fps, 0, 0)
            src_view = _view_result_for_path(source_video_path)
            out_view = _view_result_for_path(output_video_path)
            dur = format_duration_short(time.perf_counter() - t0)
            status_text = f"A/B {out_w}\u00d7{out_h} \u2022 {out_fps:g}fps \u2022 {dur} (zero-encode)"
            ui_payload = {
                "minimax_compare": [
                    {
                        "source": dict(src_view),
                        "output": dict(out_view),
                        "skip_first_frames": int(skip_first_frames),
                        "fps": out_fps,
                        "source_fps": src_fps,
                        "width": out_w,
                        "height": out_h,
                        "output_frames": int(out_frames),
                        "source_frames": int(src_frames),
                    }
                ],
                "minimax_status": [{"text": status_text, "tone": "info"}],
            }
            return io.NodeOutput(output_video_path, ui=ui_payload)

        folder_type = io.FolderType.output
        base_dir = folder_paths.get_output_directory()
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
            use_gpu_codec=use_gpu_codec,
            out_info=out_info,
        )
        dur = format_duration_short(time.perf_counter() - t0)
        sz = format_bytes_short(file_size_safe(dest_path))
        pv = preview_with_status(
            ui.PreviewVideo([ui.SavedResult(file, subfolder, folder_type)]),
            f"{out_w * 2}\u00d7{out_h} \u2022 {sz} \u2022 {dur}",
            "info",
        )
        return io.NodeOutput(dest_path, ui=pv)


def save_video_fast(
    images: torch.Tensor,
    out_path: str,
    fps: float = 24.0,
    codec: str = "h264-8bit",
    crf: int = 19,
    audio: dict | None = None,
    prompt: dict | None = None,
    extra_pnginfo: dict | None = None,
    save_metadata: bool = True,
    use_gpu_codec: bool = True,
    chunk_size: int = 16,
) -> str:
    """Stream an IMAGE batch [N, H, W, C] directly to MP4 with optional NVENC, audio, and metadata."""
    if images.ndim == 3:
        images = images.unsqueeze(0)
    if images.ndim != 4 or int(images.shape[0]) <= 0:
        raise ValueError(f"Expected non-empty 4D IMAGE tensor, got shape {tuple(images.shape)}")

    n, h, w = int(images.shape[0]), int(images.shape[1]), int(images.shape[2])
    pix_fmt, enc_args = video_encoder_args(codec, crf, w, h, use_gpu=use_gpu_codec)

    parent = os.path.dirname(os.path.abspath(out_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    has_audio = bool(audio and audio.get("waveform") is not None and audio["waveform"].numel() > 0)
    single_pass = not has_audio
    tmp_mp4 = out_path + ".tmp.mp4"
    meta_path: str | None = (
        write_ffmetadata_file(prompt, extra_pnginfo)
        if single_pass and save_metadata and (prompt or extra_pnginfo)
        else None
    )
    yuv_fmt = encoder_yuv_pix_fmt(enc_args) if (w % 2 == 0 and h % 2 == 0) else None
    if yuv_fmt is not None:
        in_args = bt709_yuv_input_args(w, h, fps, yuv_fmt)
        out_color_args = bt709_color_tags()
    else:
        in_args = bt709_input_args(w, h, fps, pix_fmt)
        out_color_args = bt709_output_vf_args()

    cmd = [find_ffmpeg(), *in_args]
    if single_pass and meta_path is not None:
        cmd.extend(["-f", "ffmetadata", "-i", meta_path, "-map", "0:v", "-map_metadata", "1"])
    cmd.extend([
        *out_color_args,
        *enc_args,
        "-movflags",
        "+faststart+use_metadata_tags" if (single_pass and meta_path is not None) else "+faststart",
        "-y",
        str(out_path) if single_pass else tmp_mp4,
    ])

    pbar = comfy.utils.ProgressBar(n)
    check_interrupted()
    stderr_file = tempfile.TemporaryFile()
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=stderr_file)
    assert proc.stdin is not None
    pipe_writer: _PipeWriter | None = _PipeWriter(proc.stdin, qsize=2)
    broken_pipe = False
    first_frame_u8: np.ndarray | None = None
    step = max(1, int(chunk_size))
    conv_dev = comfy.model_management.get_torch_device()
    try:
        with torch.no_grad():
            for start in range(0, n, step):
                check_interrupted()
                end = min(start + step, n)
                chunk = images[start:end, :, :, :3].to(device=conv_dev, dtype=torch.float32).clamp_(0.0, 1.0)
                if chunk.shape[-1] == 1:
                    chunk = chunk.expand(-1, -1, -1, 3)
                if save_metadata and first_frame_u8 is None and (prompt or extra_pnginfo):
                    first_frame_u8 = (chunk[0] * 255.0).round().to(torch.uint8).cpu().numpy()
                if yuv_fmt is not None:
                    arr = rgb_to_yuv_bytes(chunk, yuv_fmt)
                elif codec == "h265-10bit":
                    arr = chunk.mul_(65535.0).round_().to(torch.uint16).cpu().numpy().astype("<u2", copy=False)
                else:
                    arr = chunk.mul_(255.0).round_().to(torch.uint8).cpu().numpy()
                if not arr.flags.c_contiguous:
                    arr = np.ascontiguousarray(arr)
                if not pipe_writer.write(arr):
                    broken_pipe = True
                    break
                pbar.update_absolute(end, total=n)

        pipe_writer.close()
        if pipe_writer.broken_pipe:
            broken_pipe = True
        pipe_writer = None
        if proc.stdin is not None and not proc.stdin.closed:
            proc.stdin.close()
        rc = wait_process_cancellable(proc)
        stderr_file.seek(0)
        stderr_data = stderr_file.read()
        if broken_pipe or rc != 0:
            err = stderr_data.decode(errors="replace").strip()
            raise RuntimeError(f"ffmpeg save video failed ({rc}): {err}")

        if not single_pass:
            mux_audio_and_metadata(
                tmp_mp4,
                out_path,
                audio,
                n / float(fps),
                prompt if save_metadata else None,
                extra_pnginfo if save_metadata else None,
            )
        if save_metadata and (prompt or extra_pnginfo) and first_frame_u8 is not None:
            write_metadata_png(first_frame_u8, os.path.splitext(out_path)[0] + ".png", prompt, extra_pnginfo)
        pbar.update_absolute(n, total=n)
        return str(out_path)
    except BaseException:
        if single_pass and os.path.exists(out_path):
            try:
                os.unlink(out_path)
            except OSError:
                pass
        raise
    finally:
        if proc.poll() is None:
            proc.kill()
        if pipe_writer is not None:
            pipe_writer.abort()
        if proc.stdin is not None and not proc.stdin.closed:
            try:
                proc.stdin.close()
            except OSError:
                pass
        proc.wait()
        stderr_file.close()
        if meta_path is not None and os.path.exists(meta_path):
            os.unlink(meta_path)
        if os.path.exists(tmp_mp4):
            os.unlink(tmp_mp4)


class VideoSaveFast(io.ComfyNode):
    """Streaming FFmpeg video saver (VHS Video Combine alternative) with NVENC and metadata."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="VideoSaveFast",
            display_name="Save Video (Fast)",
            category="shini/video",
            search_aliases=["save video", "video combine", "vhs", "mp4"],
            is_output_node=True,
            inputs=[
                io.Image.Input("images", tooltip="Video frames to save."),
                io.Audio.Input("audio", optional=True, tooltip="Optional soundtrack to include."),
                io.Float.Input(
                    "fps",
                    default=24.0,
                    min=0.1,
                    max=240.0,
                    step=0.1,
                    tooltip="Playback frame rate of the saved video.",
                ),
                io.String.Input("filename_prefix", default="video-%date:MMdd%", tooltip="Name prefix for the saved MP4."),
                io.Combo.Input(
                    "codec",
                    options=["h264-8bit", "h265-10bit"],
                    default="h264-8bit",
                    tooltip="Video format. h264-8bit plays everywhere; h265-10bit keeps smoother gradients.",
                ),
                io.Int.Input(
                    "crf",
                    default=19,
                    min=0,
                    max=51,
                    tooltip="Video quality (lower = sharper, larger file).",
                ),
                io.Boolean.Input(
                    "save_output",
                    default=True,
                    tooltip="Save to the output folder instead of the temporary preview folder.",
                ),
                io.Boolean.Input(
                    "save_metadata",
                    default=True,
                    advanced=True,
                    tooltip="Embed workflow metadata in the MP4 and a sidecar PNG.",
                ),
                io.Boolean.Input(
                    "use_gpu_codec",
                    default=True,
                    optional=True,
                    advanced=True,
                    tooltip="Use NVIDIA hardware encoding when available; falls back to CPU automatically.",
                ),
            ],
            hidden=[io.Hidden.prompt, io.Hidden.extra_pnginfo],
            outputs=[io.String.Output(display_name="video_path", tooltip="Path to the saved MP4 video.")],
        )

    @classmethod
    def execute(
        cls,
        images: torch.Tensor,
        fps: float = 24.0,
        filename_prefix: str = "video-%date:MMdd%",
        codec: str = "h264-8bit",
        crf: int = 19,
        save_output: bool = True,
        save_metadata: bool = True,
        use_gpu_codec: bool = True,
        audio: dict | None = None,
    ) -> io.NodeOutput:
        t0 = time.perf_counter()
        if images.ndim == 3:
            images = images.unsqueeze(0)
        h, w = int(images.shape[1]), int(images.shape[2])
        folder_type = io.FolderType.output if save_output else io.FolderType.temp
        base_dir = folder_paths.get_output_directory() if save_output else folder_paths.get_temp_directory()
        prefix = expand_filename_prefix(filename_prefix or "video-%date:MMdd%")
        full_output_folder, filename, counter, subfolder, _ = folder_paths.get_save_image_path(
            prefix, base_dir, w, h
        )
        file = f"{filename}_{counter:05}_.mp4"
        out_path = os.path.join(full_output_folder, file)

        hidden = getattr(cls, "hidden", None)
        prompt = getattr(hidden, "prompt", None) if hidden is not None else None
        extra_pnginfo = getattr(hidden, "extra_pnginfo", None) if hidden is not None else None

        save_video_fast(
            images,
            out_path,
            fps=fps,
            codec=codec,
            crf=crf,
            audio=audio,
            prompt=prompt,
            extra_pnginfo=extra_pnginfo,
            save_metadata=save_metadata,
            use_gpu_codec=use_gpu_codec,
        )
        dur = format_duration_short(time.perf_counter() - t0)
        sz = format_bytes_short(file_size_safe(out_path))
        pv = preview_with_status(
            ui.PreviewVideo([ui.SavedResult(file, subfolder, folder_type)]),
            f"{w}\u00d7{h} \u2022 {int(images.shape[0])}f \u2022 {codec} \u2022 {sz} \u2022 {dur}",
            "info",
        )
        return io.NodeOutput(out_path, ui=pv)
