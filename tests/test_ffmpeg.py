"""Unit and real-ffmpeg integration tests for _ffmpeg.py."""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from _ffmpeg import (
    bt709_input_args,
    bt709_output_vf_args,
    compute_target_size,
    expand_filename_prefix,
    find_ffmpeg,
    find_ffprobe,
    mux_audio_and_metadata,
    pad_17k5,
    probe_video,
    write_ffmetadata_file,
    write_metadata_png,
)


def test_pad_17k5():
    assert pad_17k5(1) == 5
    assert pad_17k5(5) == 5
    assert pad_17k5(6) == 22
    assert pad_17k5(124) == 124
    assert pad_17k5(300) == 311
    assert pad_17k5(600) == 600


def test_compute_target_size_matches_comfy_binary_mp():
    assert compute_target_size(1080, 1920, 0.98, 32) == (768, 1344)
    assert compute_target_size(1080, 1920, 2.0, 32) == (1088, 1920)
    assert compute_target_size(1920, 1080, 2.0, 32) == (1920, 1088)
    assert compute_target_size(64, 64, 0.0001, 32) == (32, 32)


def test_expand_filename_prefix():
    assert expand_filename_prefix("plain_name") == "plain_name"
    expanded = expand_filename_prefix("out/%date:yyyy-MM-dd%/clip_%date:HH-mm-ss%_%date:yy%%date:hh%")
    assert "%date:" not in expanded
    assert re.fullmatch(r"out/\d{4}-\d{2}-\d{2}/clip_\d{2}-\d{2}-\d{2}_\d{4}", expanded)


def test_probe_video_normal_and_rotated(sample_mp4: Path, rotated_mp4: Path, short_audio_mp4: Path):
    info = probe_video(str(sample_mp4))
    assert (info["width"], info["height"]) == (128, 96)
    assert info["fps"] == pytest.approx(30.0, abs=0.1)
    assert info["duration"] >= 0.95
    assert info["nb_frames"] == 30
    assert info["has_audio"] is True
    assert info["rotation"] == 0

    rinfo = probe_video(str(rotated_mp4))
    assert (rinfo["width"], rinfo["height"]) == (64, 128)
    assert abs(rinfo["rotation"]) in (90, 270)
    assert rinfo["has_audio"] is False

    sinfo = probe_video(str(short_audio_mp4))
    assert (sinfo["width"], sinfo["height"]) == (128, 96)
    assert sinfo["has_audio"] is True
    assert sinfo["duration"] >= 0.95


@pytest.mark.parametrize(
    "pix_fmt,shape,dtype",
    [
        ("gray", (64, 64), np.uint8),
        ("rgb24", (64, 64, 3), np.uint8),
        ("rgb48le", (64, 64, 3), "<u2"),
    ],
)
def test_bt709_args_encode_with_ffmpeg(tmp_path: Path, pix_fmt: str, shape: tuple[int, ...], dtype):
    out = tmp_path / f"{pix_fmt}.mp4"
    frame = np.zeros(shape, dtype=dtype).tobytes() * 2
    cmd = [
        find_ffmpeg(),
        "-y",
        *bt709_input_args(64, 64, 24.0, pix_fmt),
        *bt709_output_vf_args(),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(out),
    ]
    proc = subprocess.run(cmd, input=frame, capture_output=True)
    assert proc.returncode == 0, proc.stderr.decode(errors="replace")
    probed = probe_video(str(out))
    assert (probed["width"], probed["height"]) == (64, 64)


def test_write_metadata_png_and_ffmetadata_file(tmp_path: Path):
    frame = np.zeros((16, 16, 3), dtype=np.uint8)
    png_path = tmp_path / "meta.png"
    prompt = {"1": {"inputs": {"text": "a=b;c#d\\e"}}}
    extra = {"workflow": {"nodes": [{"id": 1}]}}

    write_metadata_png(frame, str(png_path), prompt, extra)
    with Image.open(png_path) as img:
        assert json.loads(img.info["prompt"]) == prompt
        assert json.loads(img.info["workflow"]) == extra["workflow"]

    assert write_ffmetadata_file(None, None) is None
    assert write_ffmetadata_file({}, {}) is None

    meta_path = write_ffmetadata_file(prompt, extra)
    assert meta_path is not None
    try:
        text = Path(meta_path).read_text(encoding="utf-8")
        assert text.startswith(";FFMETADATA1\n")
        assert "prompt=" in text
        assert "workflow=" in text
        assert "comment=" in text
    finally:
        if os.path.exists(meta_path):
            os.unlink(meta_path)


def test_mux_audio_short_does_not_truncate_video(sample_mp4: Path, tmp_path: Path):
    short_audio = {"waveform": torch.zeros(1, 2, 16000), "sample_rate": 44100}
    out = tmp_path / "muxed.mp4"
    result_path = mux_audio_and_metadata(
        str(sample_mp4),
        str(out),
        short_audio,
        1.0,
        {"1": {}},
        {"workflow": {"nodes": []}},
    )
    assert result_path == str(out)
    probed = probe_video(str(out))
    assert probed["duration"] >= 0.95
    assert probed["has_audio"] is True

    raw = subprocess.check_output(
        [find_ffprobe(), "-v", "error", "-show_format", "-of", "json", str(out)],
        text=True,
    )
    tags = json.loads(raw)["format"].get("tags", {})
    assert "prompt" in tags
    assert "workflow" in tags

    # Verify audio=None and empty metadata path works cleanly too
    out_silent = tmp_path / "silent.mp4"
    mux_audio_and_metadata(str(sample_mp4), str(out_silent), None, 1.0, None, None)
    probed_silent = probe_video(str(out_silent))
    assert probed_silent["has_audio"] is False
    assert probed_silent["duration"] >= 0.95


def test_find_ffmpeg_and_ffprobe_fallbacks(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    import _ffmpeg

    assert os.path.isfile(find_ffmpeg())
    assert os.path.isfile(find_ffprobe())

    # Sibling ffprobe lookup next to find_ffmpeg() when ffprobe is not on PATH
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake_ffmpeg = fake_bin / "ffmpeg.exe"
    fake_ffprobe = fake_bin / "ffprobe.exe"
    fake_ffmpeg.write_bytes(b"")
    fake_ffprobe.write_bytes(b"")
    monkeypatch.setattr(_ffmpeg.shutil, "which", lambda name: None)
    monkeypatch.setattr(_ffmpeg, "find_ffmpeg", lambda: str(fake_ffmpeg))
    assert find_ffprobe() == str(fake_ffprobe)

    # Missing ffprobe raises RuntimeError
    fake_ffprobe.unlink()
    with pytest.raises(RuntimeError):
        find_ffprobe()


def test_probe_video_utf8_metadata(sample_mp4: Path, tmp_path: Path):
    # "원희 🎵" encodes byte 0x90 in UTF-8, which fails cp1252 subprocess decoding on Windows
    import sys

    tagged = tmp_path / "utf8_meta.mp4"
    cmd = [
        find_ffmpeg(),
        "-y",
        "-i",
        str(sample_mp4),
        "-c",
        "copy",
        "-metadata",
        "title=원희 🎵",
        str(tagged),
    ]
    proc = subprocess.run(cmd, capture_output=True)
    assert proc.returncode == 0, proc.stderr.decode(errors="replace")

    env = os.environ.copy()
    env["PYTHONUTF8"] = "0"
    pkg_dir = str(Path(__file__).resolve().parent.parent)
    code = (
        f"import sys; sys.path.insert(0, {pkg_dir!r}); "
        f"import _ffmpeg; print(_ffmpeg.probe_video({str(tagged)!r})['width'])"
    )
    sub = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
    )
    assert sub.returncode == 0, sub.stderr
    assert sub.stdout.strip() == "128"


def test_video_encoder_args_gpu_fallback_and_small_dims():
    from _ffmpeg import video_encoder_args

    # Small frames (<256) always fall back to CPU even when use_gpu=True
    pix, args = video_encoder_args("h264-8bit", 23, 64, 64, use_gpu=True)
    assert pix == "rgb24"
    assert "libx264" in args

    pix10, args10 = video_encoder_args("h265-10bit", 20, 512, 512, use_gpu=False)
    assert pix10 == "rgb48le"
    assert "libx265" in args10


def test_bt709_output_vf_args_pads_odd_dims(tmp_path: Path):
    from video_io import save_video_fast

    frames = torch.full((4, 65, 63, 3), 0.5, dtype=torch.float32)
    for codec in ("h264-8bit", "h265-10bit"):
        out = tmp_path / f"odd_{codec}.mp4"
        save_video_fast(frames, str(out), fps=24.0, codec=codec, crf=23, save_metadata=False, use_gpu_codec=False)
        probed = probe_video(str(out))
        assert (probed["width"], probed["height"]) == (64, 66)


def test_mux_uses_ffmetadata_flag(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    import _ffmpeg

    seen_cmds: list[list[str]] = []

    def _fake_run(cmd, input_bytes=None):
        seen_cmds.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, b"", b"")

    monkeypatch.setattr(_ffmpeg, "run_cancellable_subprocess", _fake_run)
    mux_audio_and_metadata(str(tmp_path / "in.mp4"), str(tmp_path / "out.mp4"), None, 1.0, {"1": {}}, None)
    assert seen_cmds
    cmd = seen_cmds[0]
    i_idx = cmd.index("-i", cmd.index("-i") + 1)
    assert cmd[i_idx - 2 : i_idx] == ["-f", "ffmetadata"]


def test_frame_reader_init_cleans_up_on_popen_error(monkeypatch: pytest.MonkeyPatch):
    import _ffmpeg

    created_files = []
    real_tmp = _ffmpeg.tempfile.TemporaryFile

    def _spy_tmp(*args, **kwargs):
        f = real_tmp(*args, **kwargs)
        created_files.append(f)
        return f

    def _boom(*args, **kwargs):
        raise OSError("missing ffmpeg")

    monkeypatch.setattr(_ffmpeg.tempfile, "TemporaryFile", _spy_tmp)
    monkeypatch.setattr(_ffmpeg.subprocess, "Popen", _boom)
    with pytest.raises(OSError, match="missing ffmpeg"):
        _ffmpeg.FfmpegFrameReader("dummy.mp4", 64, 64)
    assert len(created_files) == 1
    assert created_files[0].closed is True


def test_nvenc_probe_and_encode_honor_cuda_device_and_cache_key(monkeypatch: pytest.MonkeyPatch):
    import _ffmpeg
    import comfy.model_management as mm

    cache: dict[tuple[str, str, int | None], bool] = {}
    monkeypatch.setattr(_ffmpeg, "_NVENC_PROBE_CACHE", cache)
    monkeypatch.setattr(_ffmpeg, "find_ffmpeg", lambda: "ffmpeg")

    seen_cmds: list[list[str]] = []

    def _fake_run(cmd, stdout=None, stderr=None, timeout=None):
        seen_cmds.append(list(cmd))
        # Simulate GPU 0 busy/unavailable, GPU 1 available.
        gpu_arg = cmd[cmd.index("-gpu") + 1]
        rc = 0 if gpu_arg == "1" else 1
        return subprocess.CompletedProcess(cmd, rc, b"", b"")

    monkeypatch.setattr(_ffmpeg.subprocess, "run", _fake_run)

    monkeypatch.setattr(mm, "get_torch_device", lambda: torch.device("cuda", 0))
    assert _ffmpeg.nvenc_available("h264_nvenc") is False
    pix0, args0 = _ffmpeg.video_encoder_args("h264-8bit", 23, 512, 512, use_gpu=True)
    assert pix0 == "rgb24"
    assert "libx264" in args0

    monkeypatch.setattr(mm, "get_torch_device", lambda: torch.device("cuda", 1))
    assert _ffmpeg.nvenc_available("h264_nvenc") is True
    pix1, args1 = _ffmpeg.video_encoder_args("h264-8bit", 23, 512, 512, use_gpu=True)
    assert pix1 == "rgb24"
    assert "h264_nvenc" in args1
    assert args1[args1.index("-gpu") : args1.index("-gpu") + 2] == ["-gpu", "1"]

    pix10, args10 = _ffmpeg.video_encoder_args("h265-10bit", 20, 512, 512, use_gpu=True)
    assert pix10 == "rgb48le"
    assert "hevc_nvenc" in args10
    assert args10[args10.index("-gpu") : args10.index("-gpu") + 2] == ["-gpu", "1"]

    assert ("ffmpeg", "h264_nvenc", 0) in cache and cache[("ffmpeg", "h264_nvenc", 0)] is False
    assert ("ffmpeg", "h264_nvenc", 1) in cache and cache[("ffmpeg", "h264_nvenc", 1)] is True
    assert ("ffmpeg", "hevc_nvenc", 1) in cache and cache[("ffmpeg", "hevc_nvenc", 1)] is True
    assert seen_cmds[0][seen_cmds[0].index("-gpu") : seen_cmds[0].index("-gpu") + 2] == ["-gpu", "0"]
    assert seen_cmds[1][seen_cmds[1].index("-gpu") : seen_cmds[1].index("-gpu") + 2] == ["-gpu", "1"]

    # Cache hit on GPU 1 does not re-probe.
    assert len(seen_cmds) == 3
    assert _ffmpeg.nvenc_available("h264_nvenc") is True
    assert len(seen_cmds) == 3

    # CPU mode skips NVENC probing completely.
    monkeypatch.setattr(mm, "get_torch_device", lambda: torch.device("cpu"))
    assert _ffmpeg.nvenc_available("h264_nvenc") is False
    pix_cpu, args_cpu = _ffmpeg.video_encoder_args("h264-8bit", 23, 512, 512, use_gpu=True)
    assert pix_cpu == "rgb24"
    assert "libx264" in args_cpu
    assert len(seen_cmds) == 3


def test_probe_exact_frame_count_mkv_audio_longer_and_skip_past_end(tmp_path: Path):
    from _ffmpeg import probe_exact_frame_count

    mkv = tmp_path / "longer_audio.mkv"
    cmd = [
        find_ffmpeg(),
        "-v",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        "color=c=blue:s=64x64:d=1.0:r=24",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=3.0",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        str(mkv),
    ]
    subprocess.run(cmd, check=True)
    probe = probe_video(str(mkv))
    assert probe["has_stream_duration"] is False
    assert probe["nb_frames"] is None
    assert probe["duration"] > 2.5

    assert probe_exact_frame_count(str(mkv), probe, 24.0, 0, 0) == 24
    assert probe_exact_frame_count(str(mkv), probe, 12.0, 0, 0) == 12
    assert probe_exact_frame_count(str(mkv), probe, 24.0, 10, 0) == 14
    assert probe_exact_frame_count(str(mkv), probe, 24.0, 10, 5) == 5

    with pytest.raises(ValueError, match="No video frames remaining"):
        probe_exact_frame_count(str(mkv), probe, 24.0, 24, 0)
    with pytest.raises(ValueError, match="No video frames remaining"):
        probe_exact_frame_count(str(mkv), probe, 24.0, 100, 0)


def test_probe_exact_frame_count_mocked_missing_stream_duration(monkeypatch: pytest.MonkeyPatch):
    import _ffmpeg

    monkeypatch.setattr(_ffmpeg, "_count_video_packets", lambda _p: 48)
    probe = {
        "width": 64,
        "height": 64,
        "fps": 24.0,
        "duration": 10.0,  # container audio duration much longer than video
        "has_stream_duration": False,
        "nb_frames": None,
        "has_audio": True,
        "rotation": 0,
    }
    assert _ffmpeg.probe_exact_frame_count("dummy.mkv", probe, 12.0, 0, 0) == 24
    assert _ffmpeg.probe_exact_frame_count("dummy.mkv", probe, 24.0, 0, 0) == 48
    with pytest.raises(ValueError, match="No video frames remaining"):
        _ffmpeg.probe_exact_frame_count("dummy.mkv", probe, 12.0, 24, 0)
