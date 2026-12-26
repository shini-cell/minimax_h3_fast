"""Shared FFmpeg discovery, stream probing, geometry, color-tag, and mux utilities."""

from __future__ import annotations

import ctypes
import json
import math
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from datetime import datetime
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from PIL.PngImagePlugin import PngInfo

_LIBC_MALLOC_TRIM: Any = None
_LIBC_TRIED = False


def trim_malloc() -> None:
    """Ask glibc on Linux to return freed heap arenas to the OS/cgroup immediately."""
    global _LIBC_MALLOC_TRIM, _LIBC_TRIED
    if not sys.platform.startswith("linux"):
        return
    if not _LIBC_TRIED:
        _LIBC_TRIED = True
        try:
            libc = ctypes.CDLL("libc.so.6")
            fn = getattr(libc, "malloc_trim", None)
            if fn is not None:
                fn.argtypes = [ctypes.c_size_t]
                fn.restype = ctypes.c_int
                _LIBC_MALLOC_TRIM = fn
        except OSError:
            _LIBC_MALLOC_TRIM = None
    if _LIBC_MALLOC_TRIM is not None:
        try:
            _LIBC_MALLOC_TRIM(0)
        except Exception:
            pass

_DATE_TOKEN_MAP = {
    "yyyy": "%Y",
    "yy": "%y",
    "MM": "%m",
    "dd": "%d",
    "HH": "%H",
    "hh": "%H",
    "mm": "%M",
    "ss": "%S",
}
_DATE_TOKEN_RE = re.compile(r"yyyy|yy|MM|dd|HH|hh|mm|ss")
_DATE_BLOCK_RE = re.compile(r"%date:([^%]+)%")


def check_interrupted() -> None:
    """Raise ComfyUI's InterruptProcessingException if processing was interrupted."""
    try:
        import comfy.model_management as mm
    except ImportError:
        return
    fn = getattr(mm, "throw_exception_if_processing_interrupted", None)
    if fn is not None:
        fn()


def wait_process_cancellable(proc: subprocess.Popen[Any], poll_interval: float = 0.1) -> int:
    """Wait for a Popen process while polling ComfyUI's interrupt flag."""
    while True:
        check_interrupted()
        try:
            return proc.wait(timeout=poll_interval)
        except subprocess.TimeoutExpired:
            continue


def run_cancellable_subprocess(
    cmd: list[str],
    *,
    input_bytes: bytes | None = None,
    capture_stdout: bool = False,
    poll_interval: float = 0.1,
) -> subprocess.CompletedProcess[bytes]:
    """Run a subprocess, polling for ComfyUI interrupts without pipe deadlocks."""
    check_interrupted()
    stdin_file = tempfile.TemporaryFile() if input_bytes is not None else None
    stdout_file = tempfile.TemporaryFile() if capture_stdout else None
    stderr_file = tempfile.TemporaryFile()
    proc: subprocess.Popen[bytes] | None = None
    try:
        if stdin_file is not None and input_bytes is not None:
            stdin_file.write(input_bytes)
            stdin_file.seek(0)
        proc = subprocess.Popen(
            cmd,
            stdin=stdin_file if stdin_file is not None else subprocess.DEVNULL,
            stdout=stdout_file if stdout_file is not None else subprocess.DEVNULL,
            stderr=stderr_file,
        )
        rc = wait_process_cancellable(proc, poll_interval=poll_interval)
        stdout_data = b""
        if stdout_file is not None:
            stdout_file.seek(0)
            stdout_data = stdout_file.read()
        stderr_file.seek(0)
        stderr_data = stderr_file.read()
        return subprocess.CompletedProcess(cmd, rc, stdout=stdout_data, stderr=stderr_data)
    except BaseException:
        if proc is not None and proc.poll() is None:
            proc.kill()
            proc.wait()
        raise
    finally:
        if stdin_file is not None:
            stdin_file.close()
        if stdout_file is not None:
            stdout_file.close()
        stderr_file.close()


def find_ffmpeg() -> str:
    """Locate ffmpeg executable via PATH or imageio_ffmpeg fallback."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and os.path.isfile(exe):
            return exe
    except Exception:
        pass
    raise RuntimeError("ffmpeg binary not found on PATH or via imageio_ffmpeg")


def find_ffprobe() -> str:
    """Locate ffprobe executable via PATH or next to find_ffmpeg()."""
    exe = shutil.which("ffprobe")
    if exe:
        return exe
    try:
        ffmpeg_dir = os.path.dirname(find_ffmpeg())
    except RuntimeError:
        ffmpeg_dir = ""
    if ffmpeg_dir:
        for name in ("ffprobe.exe", "ffprobe"):
            candidate = os.path.join(ffmpeg_dir, name)
            if os.path.isfile(candidate):
                return candidate
    raise RuntimeError("ffprobe binary not found on PATH or alongside ffmpeg")


def pad_17k5(n: int) -> int:
    """Pad frame count up to the MiniMax H3 17k+5 temporal grid."""
    return 5 if n <= 5 else 17 * math.ceil((n - 5) / 17) + 5


def make_probe_image() -> torch.Tensor:
    """Create a tagged 1x1x1x3 placeholder IMAGE tensor for probe-only LoadVideoFast."""
    t = torch.zeros((1, 1, 1, 3), dtype=torch.float32)
    t._minimax_probe_only = True
    return t


def is_probe_image(image: Any) -> bool:
    """Return True if image is None, tagged _minimax_probe_only, or a 1x1x1x3 placeholder."""
    if image is None:
        return True
    if getattr(image, "_minimax_probe_only", False):
        return True
    return isinstance(image, torch.Tensor) and image.ndim == 4 and tuple(image.shape) == (1, 1, 1, 3)


def make_mask_stub() -> torch.Tensor:
    """Create a tagged 1x1x1 placeholder MASK tensor when MaskPrepFast skips full allocation."""
    t = torch.zeros((1, 1, 1), dtype=torch.float32)
    t._minimax_mask_stub = True
    return t


def is_mask_stub(mask: Any) -> bool:
    """Return True if mask is None, tagged _minimax_mask_stub, or a 1x1x1 placeholder."""
    if mask is None:
        return True
    if getattr(mask, "_minimax_mask_stub", False):
        return True
    return isinstance(mask, torch.Tensor) and mask.ndim == 3 and tuple(mask.shape) == (1, 1, 1)


def compute_target_size(src_w: int, src_h: int, megapixels: float, multiple: int = 32) -> tuple[int, int]:
    """Compute binary-megapixel target size matching ComfyUI ImageScaleToTotalPixels."""
    if src_w <= 0 or src_h <= 0 or megapixels <= 0 or multiple <= 0:
        raise ValueError(
            f"Invalid target size parameters: src=({src_w}, {src_h}), megapixels={megapixels}, multiple={multiple}"
        )
    total = megapixels * 1024 * 1024
    scale = math.sqrt(total / (src_w * src_h))
    w = max(multiple, round(src_w * scale / multiple) * multiple)
    h = max(multiple, round(src_h * scale / multiple) * multiple)
    return int(w), int(h)


def expand_filename_prefix(prefix: str) -> str:
    """Expand VHS-style %date:<fmt>% tokens in filename prefixes."""
    now = datetime.now()

    def _replace_block(match: re.Match[str]) -> str:
        strftime_fmt = _DATE_TOKEN_RE.sub(lambda tok: _DATE_TOKEN_MAP[tok.group(0)], match.group(1))
        return now.strftime(strftime_fmt)

    return _DATE_BLOCK_RE.sub(_replace_block, prefix)


def _parse_rate(rate_str: Any) -> float:
    if not rate_str or rate_str == "0/0":
        return 0.0
    s = str(rate_str)
    if "/" in s:
        num_s, den_s = s.split("/", 1)
        den = float(den_s)
        return float(num_s) / den if den > 0 else 0.0
    return float(s)


def _parse_float(value: Any) -> float | None:
    if value is None or value == "N/A":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _parse_int(value: Any) -> int | None:
    if value is None or value == "N/A":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _extract_rotation(vstream: dict[str, Any]) -> int:
    tags = vstream.get("tags") or {}
    rot = _parse_float(tags.get("rotate"))
    if rot is not None:
        return int(round(rot))
    for side_data in vstream.get("side_data_list") or []:
        rot = _parse_float(side_data.get("rotation"))
        if rot is not None:
            return int(round(rot))
    return 0


def _count_video_packets(video_path: str) -> int:
    cmd = [
        find_ffprobe(),
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-count_packets",
        "-show_entries",
        "stream=nb_read_packets",
        "-of",
        "csv=p=0",
        str(video_path),
    ]
    res = subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace")
    raw = res.stdout.strip().splitlines()
    return int(raw[0].strip()) if res.returncode == 0 and raw and raw[0].strip().isdigit() else 0


def probe_exact_frame_count(
    video_path: str,
    probe: dict[str, Any],
    out_fps: float,
    skip_first_frames: int = 0,
    frame_load_cap: int = 0,
) -> int:
    """Compute frame count matching LoadVideoFast without decoding video pixels."""
    src_fps = float(probe.get("fps") or out_fps)
    dur = float(probe.get("duration") or 0.0)
    nb_frames = probe.get("nb_frames")
    has_stream_dur = probe.get("has_stream_duration")
    same_fps = abs(out_fps - src_fps) <= 1e-3

    if same_fps:
        if nb_frames and int(nb_frames) > 0:
            total = int(nb_frames)
        else:
            parsed = _count_video_packets(video_path)
            if parsed > 0:
                total = parsed
            elif dur > 0.0:
                total = int(round(dur * out_fps))
            else:
                total = frame_load_cap if frame_load_cap > 0 else 1
    elif has_stream_dur is False:
        if nb_frames and int(nb_frames) > 0:
            total = max(1, int(round(float(nb_frames) * out_fps / max(src_fps, 1e-6))))
        else:
            parsed = _count_video_packets(video_path)
            if parsed > 0:
                total = max(1, int(round(parsed * out_fps / max(src_fps, 1e-6))))
            elif dur > 0.0:
                total = max(1, int(round(dur * out_fps)))
            else:
                total = frame_load_cap if frame_load_cap > 0 else 1
    elif dur > 0.0:
        total = int(round(dur * out_fps))
    elif nb_frames and int(nb_frames) > 0:
        total = int(round(float(nb_frames) * out_fps / max(src_fps, 1e-6)))
    else:
        total = frame_load_cap if frame_load_cap > 0 else 1

    remaining = total - max(0, int(skip_first_frames))
    if remaining <= 0:
        raise ValueError(
            f"No video frames remaining in {video_path} after skip_first_frames={skip_first_frames} (total={total})"
        )
    frames = min(remaining, int(frame_load_cap)) if frame_load_cap > 0 else remaining
    return max(1, frames)


def probe_video(path: str) -> dict[str, Any]:
    """Probe video dimensions (post-rotation display size), fps, duration, frames, audio, rotation."""
    cmd = [
        find_ffprobe(),
        "-v",
        "error",
        "-show_streams",
        "-show_format",
        "-of",
        "json",
        str(path),
    ]
    proc = subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe failed for {path}: {proc.stderr.strip()}")

    data = json.loads(proc.stdout)
    streams = data.get("streams") or []
    fmt = data.get("format") or {}

    vstream = next((s for s in streams if s.get("codec_type") == "video"), None)
    if vstream is None:
        raise RuntimeError(f"No video stream found in {path}")

    has_audio = any(s.get("codec_type") == "audio" for s in streams)
    rotation = _extract_rotation(vstream)

    width = int(vstream["width"])
    height = int(vstream["height"])
    if abs(rotation) % 180 == 90:
        width, height = height, width

    fps = _parse_rate(vstream.get("avg_frame_rate"))
    if fps <= 0:
        fps = _parse_rate(vstream.get("r_frame_rate"))

    nb_frames = _parse_int(vstream.get("nb_frames"))
    vstream_duration = _parse_float(vstream.get("duration"))
    duration = vstream_duration
    if duration is None:
        duration = _parse_float(fmt.get("duration"))
    if duration is None:
        duration = (nb_frames / fps) if (nb_frames is not None and fps > 0) else 0.0

    return {
        "width": width,
        "height": height,
        "fps": fps,
        "duration": duration,
        "has_stream_duration": vstream_duration is not None,
        "nb_frames": nb_frames,
        "has_audio": has_audio,
        "rotation": rotation,
    }


def bt709_input_args(w: int, h: int, fps: float, pix_fmt: str) -> list[str]:
    """Build rawvideo stdin input arguments with BT.709 / full-range RGB tags."""
    args = [
        "-f",
        "rawvideo",
        "-pix_fmt",
        pix_fmt,
        "-s",
        f"{w}x{h}",
        "-r",
        f"{fps}",
        "-color_range",
        "pc",
    ]
    if pix_fmt != "gray":
        args.extend(["-colorspace", "rgb"])
    args.extend(["-color_primaries", "bt709", "-color_trc", "bt709", "-i", "-"])
    return args


def bt709_color_tags() -> list[str]:
    """Build BT.709 TV-range stream color tags without invoking CPU libswscale."""
    return [
        "-color_range",
        "tv",
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
    ]


def bt709_yuv_input_args(w: int, h: int, fps: float, pix_fmt: str) -> list[str]:
    """Build rawvideo stdin input args for pre-converted BT.709 TV-range YUV frames."""
    return [
        "-f",
        "rawvideo",
        "-pix_fmt",
        pix_fmt,
        "-s",
        f"{w}x{h}",
        "-r",
        f"{fps}",
        *bt709_color_tags(),
        "-i",
        "-",
    ]


def encoder_yuv_pix_fmt(enc_args: list[str]) -> str | None:
    """Extract target YUV pixel format ('yuv420p', 'yuv420p10le', 'p010le') from encoder args."""
    for i in range(len(enc_args) - 1):
        if enc_args[i] == "-pix_fmt":
            fmt = enc_args[i + 1]
            if fmt in ("yuv420p", "yuv420p10le", "p010le"):
                return fmt
    return None


def rgb_to_yuv_bytes(clamped_rgb: torch.Tensor, pix_fmt: str) -> np.ndarray:
    """Convert [N, H, W, 3] float32 RGB in [0, 1] to packed BT.709 TV-range YUV bytes on tensor's device."""
    n = int(clamped_rgb.shape[0])
    r = clamped_rgb[..., 0]
    g = clamped_rgb[..., 1]
    b = clamped_rgb[..., 2]
    y_f = 0.2126 * r + 0.7152 * g + 0.0722 * b

    rgb_half = F.avg_pool2d(clamped_rgb.permute(0, 3, 1, 2), kernel_size=2, stride=2)
    rh, gh, bh = rgb_half[:, 0], rgb_half[:, 1], rgb_half[:, 2]
    cb_f = -0.114572106 * rh - 0.385427894 * gh + 0.5 * bh
    cr_f = 0.5 * rh - 0.454152908 * gh - 0.045847092 * bh

    if pix_fmt == "yuv420p":
        y8 = y_f.mul_(219.0).add_(16.0).round_().clamp_(16.0, 235.0).to(torch.uint8)
        u8 = cb_f.mul_(224.0).add_(128.0).round_().clamp_(16.0, 240.0).to(torch.uint8)
        v8 = cr_f.mul_(224.0).add_(128.0).round_().clamp_(16.0, 240.0).to(torch.uint8)
        packed = torch.cat([y8.reshape(n, -1), u8.reshape(n, -1), v8.reshape(n, -1)], dim=1)
        return packed.cpu().contiguous().numpy()

    y10 = y_f.mul_(876.0).add_(64.0).round_().clamp_(64.0, 940.0).to(torch.int32)
    u10 = cb_f.mul_(896.0).add_(512.0).round_().clamp_(64.0, 960.0).to(torch.int32)
    v10 = cr_f.mul_(896.0).add_(512.0).round_().clamp_(64.0, 960.0).to(torch.int32)
    if pix_fmt == "p010le":
        y10 = y10.bitwise_left_shift_(6).to(torch.uint16)
        uv10 = torch.stack(
            [u10.bitwise_left_shift_(6).to(torch.uint16), v10.bitwise_left_shift_(6).to(torch.uint16)],
            dim=-1,
        )
        packed = torch.cat([y10.reshape(n, -1), uv10.reshape(n, -1)], dim=1)
        return packed.cpu().contiguous().numpy().astype("<u2", copy=False)
    if pix_fmt == "yuv420p10le":
        packed = torch.cat(
            [y10.to(torch.uint16).reshape(n, -1), u10.to(torch.uint16).reshape(n, -1), v10.to(torch.uint16).reshape(n, -1)],
            dim=1,
        )
        return packed.cpu().contiguous().numpy().astype("<u2", copy=False)
    raise ValueError(f"Unsupported YUV pixel format: {pix_fmt!r}")


def bt709_output_vf_args() -> list[str]:
    """Build RGB->YUV BT.709 TV-range filter (padded to even dims) and stream color tags."""
    return [
        "-vf",
        "scale=out_color_matrix=bt709,pad=ceil(iw/2)*2:ceil(ih/2)*2",
        *bt709_color_tags(),
    ]


def write_metadata_png(
    frame_u8: np.ndarray,
    png_path: str,
    prompt: dict | None,
    extra_pnginfo: dict | None,
) -> None:
    """Save a companion PNG frame carrying ComfyUI prompt and extra_pnginfo metadata."""
    parent = os.path.dirname(os.path.abspath(png_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    pnginfo = PngInfo()
    has_meta = False
    if prompt:
        pnginfo.add_text("prompt", json.dumps(prompt))
        has_meta = True
    if extra_pnginfo:
        for key, value in extra_pnginfo.items():
            pnginfo.add_text(str(key), json.dumps(value))
            has_meta = True
    img = Image.fromarray(np.asarray(frame_u8, dtype=np.uint8))
    img.save(png_path, pnginfo=pnginfo if has_meta else None)


def _escape_ffmetadata(value: str) -> str:
    value = str(value).replace("\r\n", "\n").replace("\r", "\n")
    value = value.replace("\\", "\\\\")
    value = value.replace(";", "\\;")
    value = value.replace("#", "\\#")
    value = value.replace("=", "\\=")
    value = value.replace("\n", "\\\n")
    return value


def write_ffmetadata_file(prompt: dict | None, extra_pnginfo: dict | None) -> str | None:
    """Write escaped ;FFMETADATA1 tags to a closed temp file, or None when empty."""
    if not prompt and not extra_pnginfo:
        return None

    lines = [";FFMETADATA1"]
    comment_obj: dict[str, Any] = {}
    if prompt:
        lines.append(f"prompt={_escape_ffmetadata(json.dumps(prompt))}")
        comment_obj["prompt"] = prompt
    if extra_pnginfo:
        for key, value in extra_pnginfo.items():
            lines.append(f"{_escape_ffmetadata(str(key))}={_escape_ffmetadata(json.dumps(value))}")
            comment_obj[key] = value
    if "comment" not in (extra_pnginfo or {}):
        lines.append(f"comment={_escape_ffmetadata(json.dumps(comment_obj))}")

    fd, path = tempfile.mkstemp(prefix="ffmeta_", suffix=".txt")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write("\n".join(lines) + "\n")
    except BaseException:
        if os.path.exists(path):
            os.unlink(path)
        raise
    return path


def _encode_audio_f32le(audio: dict | None) -> tuple[bytes, int, int] | None:
    if not audio:
        return None
    wav = audio.get("waveform")
    if wav is None or wav.numel() == 0:
        return None
    if wav.ndim == 1:
        wav = wav.unsqueeze(0).unsqueeze(0)
    elif wav.ndim == 2:
        wav = wav.unsqueeze(0)
    wav0 = wav[0]
    channels = int(wav0.shape[0])
    sample_rate = int(audio.get("sample_rate", 44100))
    raw = wav0.detach().cpu().float().transpose(0, 1).contiguous().numpy().astype("<f4", copy=False).tobytes()
    return raw, sample_rate, channels


def mux_audio_and_metadata(
    video_path: str,
    out_path: str,
    audio: dict | None,
    video_duration: float,
    prompt: dict | None,
    extra_pnginfo: dict | None,
) -> str:
    """Stream-copy video while muxing padded AAC audio and MP4 metadata."""
    out_dir = os.path.dirname(os.path.abspath(out_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    same_path = os.path.abspath(video_path) == os.path.abspath(out_path)
    target_path = out_path
    tmp_out: str | None = None
    if same_path:
        fd, tmp_out = tempfile.mkstemp(prefix="mux_", suffix=".mp4", dir=out_dir or None)
        os.close(fd)
        target_path = tmp_out

    meta_path = write_ffmetadata_file(prompt, extra_pnginfo)
    encoded_audio = _encode_audio_f32le(audio)

    try:
        cmd = [find_ffmpeg(), "-y", "-i", str(video_path)]
        next_idx = 1
        maps = ["-map", "0:v:0"]
        audio_args: list[str] = []
        audio_bytes: bytes | None = None

        if encoded_audio is not None:
            audio_bytes, sr, ch = encoded_audio
            cmd.extend(["-f", "f32le", "-ar", str(sr), "-ac", str(ch), "-i", "-"])
            maps.extend(["-map", f"{next_idx}:a:0"])
            next_idx += 1
            if video_duration > 0:
                audio_args.extend(["-af", f"apad=whole_dur={video_duration:.6f}"])
            audio_args.extend(["-c:a", "aac", "-b:a", "192k", "-shortest"])

        meta_args: list[str] = []
        if meta_path is not None:
            cmd.extend(["-f", "ffmetadata", "-i", meta_path])
            meta_args.extend(["-map_metadata", str(next_idx), "-movflags", "+faststart+use_metadata_tags"])
        else:
            meta_args.extend(["-movflags", "+faststart"])

        cmd.extend([*maps, "-c:v", "copy", *audio_args, *meta_args, str(target_path)])
        proc = run_cancellable_subprocess(cmd, input_bytes=audio_bytes)
        if proc.returncode != 0:
            raise RuntimeError(
                f"ffmpeg mux failed ({proc.returncode}): {proc.stderr.decode(errors='replace')}"
            )
        if tmp_out is not None:
            os.replace(tmp_out, out_path)
            tmp_out = None
        return str(out_path)
    except BaseException:
        if tmp_out is None and os.path.exists(out_path):
            os.unlink(out_path)
        raise
    finally:
        if meta_path is not None and os.path.exists(meta_path):
            os.unlink(meta_path)
        if tmp_out is not None and os.path.exists(tmp_out):
            os.unlink(tmp_out)


_NVENC_PROBE_CACHE: dict[tuple[str, str, int | None], bool] = {}
_NVENC_MIN_DIM = 256


def _active_cuda_index() -> int | None:
    """Return active CUDA device index from ComfyUI (or None on CPU/non-CUDA)."""
    try:
        import comfy.model_management as mm

        dev = torch.device(mm.get_torch_device())
        if dev.type == "cuda":
            return dev.index if dev.index is not None else 0
        return None
    except Exception:
        return 0 if torch.cuda.is_available() else None


def nvenc_available(encoder: str = "h264_nvenc", gpu_idx: int | None = None) -> bool:
    """Return True if ffmpeg can actually encode with the given NVENC encoder on the target GPU."""
    if gpu_idx is None:
        gpu_idx = _active_cuda_index()
        if gpu_idx is None:
            return False
    else:
        gpu_idx = int(gpu_idx)
    ff = find_ffmpeg()
    key = (ff, encoder, gpu_idx)
    cached = _NVENC_PROBE_CACHE.get(key)
    if cached is not None:
        return cached
    pix_fmt = "p010le" if encoder == "hevc_nvenc" else "yuv420p"
    cmd = [
        ff,
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"color=black:s={_NVENC_MIN_DIM}x{_NVENC_MIN_DIM}:d=0.05:r=24",
        "-frames:v",
        "1",
        "-c:v",
        encoder,
        "-gpu",
        str(gpu_idx),
        "-pix_fmt",
        pix_fmt,
        "-f",
        "null",
        "-",
    ]
    try:
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=5)
        ok = res.returncode == 0
    except (OSError, subprocess.SubprocessError):
        ok = False
    _NVENC_PROBE_CACHE[key] = ok
    return ok


def video_encoder_args(
    codec: str,
    crf: int,
    width: int,
    height: int,
    use_gpu: bool = True,
    fast_preview: bool = False,
    gpu_idx: int | None = None,
) -> tuple[str, list[str]]:
    """Return (raw_input_pix_fmt, ffmpeg_encoder_args) with optional NVENC auto-fallback."""
    q = str(int(crf))
    can_gpu = use_gpu and width >= _NVENC_MIN_DIM and height >= _NVENC_MIN_DIM
    resolved_gpu: int | None = None
    if can_gpu:
        resolved_gpu = _active_cuda_index() if gpu_idx is None else int(gpu_idx)
        can_gpu = resolved_gpu is not None
    if codec == "h265-10bit":
        if can_gpu and nvenc_available("hevc_nvenc", gpu_idx=resolved_gpu):
            return "rgb48le", [
                "-c:v",
                "hevc_nvenc",
                "-gpu",
                str(resolved_gpu),
                "-preset",
                "p4",
                "-rc",
                "vbr",
                "-cq",
                q,
                "-b:v",
                "0",
                "-pix_fmt",
                "p010le",
                "-tag:v",
                "hvc1",
            ]
        return "rgb48le", [
            "-c:v",
            "libx265",
            "-pix_fmt",
            "yuv420p10le",
            "-tag:v",
            "hvc1",
            "-crf",
            q,
            "-preset",
            "medium",
            "-x265-params",
            "log-level=error",
        ]
    if codec == "h264-8bit":
        if can_gpu and nvenc_available("h264_nvenc", gpu_idx=resolved_gpu):
            return "rgb24", [
                "-c:v",
                "h264_nvenc",
                "-gpu",
                str(resolved_gpu),
                "-preset",
                "p1" if fast_preview else "p4",
                "-rc",
                "vbr",
                "-cq",
                q,
                "-b:v",
                "0",
                "-pix_fmt",
                "yuv420p",
            ]
        if fast_preview:
            return "rgb24", [
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                q,
                "-preset",
                "ultrafast",
                "-tune",
                "zerolatency",
            ]
        return "rgb24", [
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            q,
            "-preset",
            "fast",
        ]
    raise ValueError(f"Unsupported codec: {codec!r}")


def build_decode_video_cmd(
    video_path: str,
    width: int,
    height: int,
    *,
    force_rate: float = 0.0,
    skip_first_frames: int = 0,
    frame_load_cap: int = 0,
    pix_fmt: str = "rgb24",
    scale_flags: str = "bicubic",
    frame_stride: int = 1,
) -> list[str]:
    """Build ffmpeg rawvideo decode command matching LoadVideoFast's exact filterchain."""
    vf_parts: list[str] = []
    if force_rate and force_rate > 0:
        vf_parts.append(f"fps={force_rate}")
    if skip_first_frames and skip_first_frames > 0:
        vf_parts.append(f"trim=start_frame={int(skip_first_frames)},setpts=PTS-STARTPTS")
    stride = max(1, int(frame_stride))
    if stride > 1:
        vf_parts.append(f"select=not(mod(n\\,{stride})),setpts=N/FRAME_RATE/TB")
    vf_parts.append(f"scale={int(width)}:{int(height)}:flags={scale_flags}")
    cmd = [find_ffmpeg(), "-v", "error", "-i", str(video_path), "-vf", ",".join(vf_parts)]
    if frame_load_cap and frame_load_cap > 0:
        cmd.extend(["-frames:v", str(int(frame_load_cap))])
    cmd.extend(["-f", "rawvideo", "-pix_fmt", pix_fmt, "pipe:1"])
    return cmd


def read_exact_into(stream: Any, mv: memoryview) -> int:
    """Read up to len(mv) bytes from stream into mv, returning total bytes read."""
    got = 0
    total = len(mv)
    while got < total:
        n = stream.readinto(mv[got:])
        if not n:
            break
        got += n
    return got


class FfmpegFrameReader:
    """Streaming ffmpeg RGB frame reader with reusable read buffer and tail-frame padding."""

    def __init__(
        self,
        video_path: str,
        width: int,
        height: int,
        *,
        fps: float = 0.0,
        skip_first_frames: int = 0,
        frame_load_cap: int = 0,
        scale_flags: str = "bicubic",
        frame_stride: int = 1,
    ) -> None:
        self.video_path = str(video_path)
        self.width = int(width)
        self.height = int(height)
        self._frame_bytes = self.height * self.width * 3
        self._raw_buf = bytearray(self._frame_bytes)
        self._mv = memoryview(self._raw_buf)
        self._u8_view = np.frombuffer(self._raw_buf, dtype=np.uint8).reshape(self.height, self.width, 3)
        self._last_frame: torch.Tensor | None = None
        self._last_frame_u8: torch.Tensor | None = None
        self._eof = False
        self._eof_checked = False
        self._closed = False
        self._stderr_file = tempfile.TemporaryFile()
        cmd = build_decode_video_cmd(
            self.video_path,
            self.width,
            self.height,
            force_rate=fps,
            skip_first_frames=skip_first_frames,
            frame_load_cap=frame_load_cap,
            pix_fmt="rgb24",
            scale_flags=scale_flags,
            frame_stride=frame_stride,
        )
        try:
            self._proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=self._stderr_file)
        except BaseException:
            self._mv.release()
            self._stderr_file.close()
            raise

    def read_chunk(self, count: int) -> torch.Tensor:
        """Read exactly `count` float32 RGB frames [count, H, W, 3] in [0, 1], padding last frame at EOF."""
        out = torch.empty((count, self.height, self.width, 3), dtype=torch.float32)
        filled = 0
        assert self._proc.stdout is not None
        while filled < count and not self._eof:
            check_interrupted()
            got = read_exact_into(self._proc.stdout, self._mv)
            if got == 0:
                self._eof = True
                break
            if got != self._frame_bytes:
                raise RuntimeError(f"ffmpeg emitted truncated frame ({got} != {self._frame_bytes} bytes)")
            out[filled].copy_(torch.from_numpy(self._u8_view)).div_(255.0)
            filled += 1
        if filled > 0:
            self._last_frame = out[filled - 1].clone()
        elif self._last_frame is None:
            raise ValueError(f"No video frames decoded from {self.video_path}")
        if filled < count:
            assert self._last_frame is not None
            out[filled:] = self._last_frame
        if self._eof:
            self._check_eof_status()
        return out

    def read_chunk_u8(self, count: int) -> torch.Tensor:
        """Read exactly `count` uint8 RGB frames [count, H, W, 3] in [0, 255], padding last frame at EOF."""
        out = torch.empty((count, self.height, self.width, 3), dtype=torch.uint8)
        filled = 0
        if not self._eof:
            assert self._proc.stdout is not None
            check_interrupted()
            mv = memoryview(out.numpy()).cast("B")
            got = read_exact_into(self._proc.stdout, mv)
            if got == 0:
                self._eof = True
            elif got % self._frame_bytes != 0:
                raise RuntimeError(
                    f"ffmpeg emitted truncated frame ({got % self._frame_bytes} != {self._frame_bytes} bytes)"
                )
            else:
                filled = got // self._frame_bytes
                if filled < count:
                    self._eof = True
        if filled > 0:
            self._last_frame_u8 = out[filled - 1].clone()
        elif self._last_frame_u8 is None:
            raise ValueError(f"No video frames decoded from {self.video_path}")
        if filled < count:
            assert self._last_frame_u8 is not None
            out[filled:] = self._last_frame_u8
        if self._eof:
            self._check_eof_status()
        return out

    def _check_eof_status(self) -> None:
        if self._eof_checked:
            return
        self._eof_checked = True
        if self._proc.stdout is not None and not self._proc.stdout.closed:
            self._proc.stdout.close()
        rc = self._proc.wait()
        if rc != 0:
            self._stderr_file.seek(0)
            err = self._stderr_file.read().decode(errors="replace").strip()
            raise RuntimeError(f"ffmpeg stream decode failed ({rc}): {err}")

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self._proc.stdout is not None and not self._proc.stdout.closed:
                try:
                    self._proc.stdout.close()
                except OSError:
                    pass
            if self._proc.poll() is None:
                self._proc.kill()
                self._proc.wait()
        finally:
            self._mv.release()
            self._stderr_file.close()

    def __enter__(self) -> FfmpegFrameReader:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


class _PipeWriter:
    """1-thread bounded interrupt-aware writer to an FFmpeg stdin pipe."""

    def __init__(self, stream, qsize: int = 2) -> None:
        self._stream = stream
        self._q: queue.Queue = queue.Queue(maxsize=max(1, int(qsize)))
        self._stop = threading.Event()
        self.broken_pipe = False
        self.error: BaseException | None = None
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        try:
            while True:
                try:
                    arr = self._q.get(timeout=0.1)
                except queue.Empty:
                    if self._stop.is_set():
                        break
                    continue
                if arr is None:
                    break
                try:
                    self._stream.write(memoryview(arr))
                except (BrokenPipeError, OSError):
                    self.broken_pipe = True
                    break
        except BaseException as exc:
            self.error = exc

    def write(self, arr: np.ndarray) -> bool:
        if self.broken_pipe or self._stop.is_set():
            return False
        if self.error is not None:
            raise self.error
        while True:
            if self.broken_pipe or self._stop.is_set():
                return False
            if self.error is not None:
                raise self.error
            try:
                self._q.put(arr, timeout=0.1)
                return True
            except queue.Full:
                check_interrupted()
                continue

    def close(self) -> None:
        while not self.broken_pipe and self.error is None and not self._stop.is_set():
            try:
                self._q.put(None, timeout=0.1)
                break
            except queue.Full:
                check_interrupted()
                continue
        while self._thread.is_alive():
            self._thread.join(timeout=0.1)
            if self._thread.is_alive():
                check_interrupted()
        if self.error is not None:
            raise self.error

    def abort(self, timeout: float = 2.0) -> None:
        self._stop.set()
        while True:
            try:
                self._q.get_nowait()
            except queue.Empty:
                break
        try:
            self._q.put_nowait(None)
        except queue.Full:
            pass
        self._thread.join(timeout=timeout)
