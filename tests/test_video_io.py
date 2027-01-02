"""Integration and unit tests for video_io.py (LoadVideoFast, VideoCompareFilesFast)."""

from __future__ import annotations

import os
from pathlib import Path

import folder_paths
import pytest
import torch

from _ffmpeg import pad_17k5, probe_video
from video_io import (
    LoadVideoFast,
    VideoCompareFilesFast,
    compare_video_files,
    load_video_frames_padded,
)


def test_load_video_rgb_pads_to_17k5_in_single_alloc(sample_mp4: Path, monkeypatch: pytest.MonkeyPatch):
    import video_io

    alloc_shapes: list[tuple[int, ...]] = []
    real_empty = torch.empty

    def _spy_empty(size, *args, **kwargs):
        if isinstance(size, (tuple, list)) and len(size) == 4:
            alloc_shapes.append(tuple(size))
        return real_empty(size, *args, **kwargs)

    monkeypatch.setattr(video_io.torch, "empty", _spy_empty)

    tensor, orig_frames, padded_frames, width, height, audio, fps = load_video_frames_padded(
        str(sample_mp4),
        megapixels=0.02,
        force_rate=24.0,
        multiple=32,
        pad_to_17k5=True,
        as_mask=False,
    )

    assert orig_frames in (24, 25)
    assert padded_frames == pad_17k5(orig_frames) == 39
    assert fps == pytest.approx(24.0)
    assert width % 32 == 0 and height % 32 == 0
    assert tensor.shape == (padded_frames, height, width, 3)
    assert tensor.dtype == torch.float32
    assert 0.0 <= float(tensor.min()) <= float(tensor.max()) <= 1.0
    assert tensor.untyped_storage().nbytes() == tensor.numel() * 4
    assert alloc_shapes == [(padded_frames, height, width, 3)]

    for idx in range(orig_frames, padded_frames):
        assert torch.equal(tensor[idx], tensor[orig_frames - 1])

    assert audio is not None
    assert audio["sample_rate"] == 44100
    wav = audio["waveform"]
    assert wav.shape == (1, 2, round(padded_frames / 24.0 * 44100))
    assert wav.dtype == torch.float32
    assert wav[:, :, :1000].abs().max().item() > 0.0
    active_samples = round(orig_frames / 24.0 * 44100)
    assert wav[:, :, active_samples + 16 :].abs().max().item() == 0.0


def test_load_video_as_mask_returns_3d_gray(rotated_mp4: Path, monkeypatch: pytest.MonkeyPatch):
    tensor, orig_frames, padded_frames, width, height, audio, fps = load_video_frames_padded(
        str(rotated_mp4),
        megapixels=0.01,
        force_rate=24.0,
        multiple=16,
        pad_to_17k5=True,
        as_mask=True,
    )

    assert tensor.ndim == 3
    assert height > width
    assert orig_frames in (12, 13)
    assert padded_frames == pad_17k5(orig_frames) == 22
    assert tensor.shape == (padded_frames, height, width)
    assert tensor.dtype == torch.float32
    assert 0.0 <= float(tensor.min()) <= float(tensor.max()) <= 1.0
    assert tensor.untyped_storage().nbytes() == tensor.numel() * 4
    assert audio is None
    assert fps == pytest.approx(24.0)

    monkeypatch.setattr(folder_paths, "get_input_directory", lambda: str(rotated_mp4.parent))
    monkeypatch.setattr(folder_paths, "get_annotated_filepath", lambda name: str(rotated_mp4.parent / name))
    monkeypatch.setattr(folder_paths, "exists_annotated_filepath", lambda name: (rotated_mp4.parent / name).exists())

    schema = LoadVideoFast.define_schema()
    assert schema.node_id == "LoadVideoFast"
    assert schema.has_intermediate_output is True
    assert len(schema.outputs) == 11
    assert rotated_mp4.name in schema.inputs[0].options
    assert LoadVideoFast.validate_inputs(rotated_mp4.name) is True
    assert isinstance(LoadVideoFast.validate_inputs("missing_video.mp4"), str)

    res = LoadVideoFast.execute(
        video=rotated_mp4.name,
        megapixels=0.01,
        force_rate=24.0,
        frame_load_cap=0,
        skip_first_frames=0,
        pad_to_17k5=True,
        as_mask=True,
        resolution_steps=16,
    )
    images, mask, n_orig, n_pad, out_w, out_h, out_audio, out_fps, out_mp, out_path, out_skip = res.args
    assert images.shape == (1, 1, 1, 3)
    assert mask.shape == (padded_frames, height, width)
    assert (n_orig, n_pad, out_w, out_h, out_audio) == (orig_frames, padded_frames, width, height, None)
    assert out_fps == pytest.approx(24.0)
    assert out_mp == pytest.approx(0.01)
    assert out_path == str(rotated_mp4)
    assert out_skip == 0
    assert res.ui.as_dict()["images"][0]["filename"] == rotated_mp4.name
    meta = res.ui.as_dict()["minimax_video_meta"][0]
    assert meta["fps"] == pytest.approx(24.0)
    assert meta["orig_frames"] == orig_frames
    assert meta["source_frames"] >= orig_frames


def test_load_video_vfr_extra_frames_no_overflow(sample_mp4: Path, monkeypatch: pytest.MonkeyPatch):
    import video_io

    real_probe = probe_video(str(sample_mp4))

    def _under_duration_probe(path: str):
        info = dict(real_probe)
        info["duration"] = real_probe["duration"] * 0.5
        return info

    monkeypatch.setattr(video_io, "probe_video", _under_duration_probe)

    tensor, orig_frames, padded_frames, width, height, audio, _ = load_video_frames_padded(
        str(sample_mp4),
        megapixels=0.02,
        force_rate=24.0,
        multiple=32,
        pad_to_17k5=True,
        as_mask=False,
    )

    assert orig_frames in (24, 25)
    assert padded_frames == pad_17k5(orig_frames) == 39
    assert tensor.shape == (padded_frames, height, width, 3)
    assert tensor.untyped_storage().nbytes() == tensor.numel() * 4
    assert torch.equal(tensor[padded_frames - 1], tensor[orig_frames - 1])
    assert audio is not None

    # Also verify over-estimated duration trims storage cleanly rather than pinning oversized buffer
    def _over_duration_probe(path: str):
        info = dict(real_probe)
        info["duration"] = real_probe["duration"] * 3.0
        return info

    alloc_shapes: list[tuple[int, ...]] = []
    real_empty = torch.empty

    def _spy_empty(size, *args, **kwargs):
        if isinstance(size, (tuple, list)) and len(size) == 4:
            alloc_shapes.append(tuple(size))
        return real_empty(size, *args, **kwargs)

    monkeypatch.setattr(video_io, "probe_video", _over_duration_probe)
    monkeypatch.setattr(video_io.torch, "empty", _spy_empty)
    trimmed, orig2, pad2, w2, h2, _, _ = load_video_frames_padded(
        str(sample_mp4),
        megapixels=0.02,
        force_rate=24.0,
        multiple=32,
        pad_to_17k5=True,
        as_mask=False,
    )
    assert orig2 == orig_frames and pad2 == padded_frames
    assert trimmed.shape == (pad2, h2, w2, 3)
    assert trimmed.untyped_storage().nbytes() == trimmed.numel() * 4
    assert len(alloc_shapes) == 1


def test_load_video_skip_and_cap(sample_mp4: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(folder_paths, "get_input_directory", lambda: str(sample_mp4.parent))
    monkeypatch.setattr(folder_paths, "get_annotated_filepath", lambda name: str(sample_mp4.parent / name))
    monkeypatch.setattr(folder_paths, "exists_annotated_filepath", lambda name: (sample_mp4.parent / name).exists())

    fp1 = LoadVideoFast.fingerprint_inputs(sample_mp4.name, skip_first_frames=5, frame_load_cap=10)
    fp2 = LoadVideoFast.fingerprint_inputs(sample_mp4.name, skip_first_frames=6, frame_load_cap=10)
    assert fp1 != fp2

    res = LoadVideoFast.execute(
        video=sample_mp4.name,
        megapixels=0.02,
        force_rate=24.0,
        frame_load_cap=10,
        skip_first_frames=5,
        pad_to_17k5=True,
        as_mask=False,
        resolution_steps=32,
    )
    images, mask, orig_frames, padded_frames, width, height, audio, fps, mp, video_path, skip_out = res.args

    assert orig_frames == 10
    assert padded_frames == pad_17k5(10) == 22
    assert images.shape == (22, height, width, 3)
    assert images.untyped_storage().nbytes() == images.numel() * 4
    assert mask.shape == (1, 1, 1)
    assert torch.equal(images[21], images[9])
    assert audio is not None
    assert audio["sample_rate"] == 44100
    assert audio["waveform"].shape == (1, 2, round(22 / 24.0 * 44100))
    assert fps == pytest.approx(24.0)
    assert mp == pytest.approx(0.02)
    assert video_path == str(sample_mp4)
    assert skip_out == 5


def test_load_video_fingerprint_epoch_invalidates_reverted_params(sample_mp4: Path, monkeypatch: pytest.MonkeyPatch):
    from types import SimpleNamespace
    from comfy_api.latest import io
    import video_io

    monkeypatch.setattr(folder_paths, "get_annotated_filepath", lambda name: str(sample_mp4.parent / name))
    video_io._LOAD_VIDEO_FAST_EPOCHS.clear()

    schema = LoadVideoFast.define_schema()
    assert io.Hidden.unique_id in schema.hidden

    node_a = type("LoadVideoFastA", (LoadVideoFast,), {"hidden": SimpleNamespace(unique_id="9913")})
    node_b = type("LoadVideoFastB", (LoadVideoFast,), {"hidden": SimpleNamespace(unique_id="9788")})

    base = dict(megapixels=0.98, force_rate=24.0, skip_first_frames=0, pad_to_17k5=True, as_mask=False, resolution_steps=32)
    fp_a0_first = node_a.fingerprint_inputs(sample_mp4.name, frame_load_cap=0, **base)
    fp_a0_repeat = node_a.fingerprint_inputs(sample_mp4.name, frame_load_cap=0, **base)
    assert fp_a0_first == fp_a0_repeat  # unchanged inputs hit cache

    # Other node changing params must not perturb node_a's epoch
    fp_b10 = node_b.fingerprint_inputs(sample_mp4.name, frame_load_cap=10, **base)
    assert fp_b10 != fp_a0_first
    assert node_a.fingerprint_inputs(sample_mp4.name, frame_load_cap=0, **base) == fp_a0_first

    fp_a10 = node_a.fingerprint_inputs(sample_mp4.name, frame_load_cap=10, **base)
    fp_a0_reverted = node_a.fingerprint_inputs(sample_mp4.name, frame_load_cap=0, **base)
    fp_a0_reverted_repeat = node_a.fingerprint_inputs(sample_mp4.name, frame_load_cap=0, **base)
    assert fp_a10 != fp_a0_first
    assert fp_a0_reverted != fp_a0_first
    assert fp_a0_reverted == fp_a0_reverted_repeat

    video_io._LOAD_VIDEO_FAST_EPOCHS.clear()


def test_compare_video_files_mismatched_res_fps_and_rotation(rotated_mp4: Path, sample_mp4: Path, tmp_path: Path):
    dest = tmp_path / "compare.mp4"
    returned = compare_video_files(str(rotated_mp4), str(sample_mp4), str(dest))
    assert returned == str(dest)
    assert dest.is_file()
    info = probe_video(str(dest))
    # output (sample_mp4) is 128x96 @ 30fps; hstack must produce 256x96 with audio from output
    assert (info["width"], info["height"]) == (256, 96)
    assert info["has_audio"] is True
    assert info["fps"] == pytest.approx(30.0, abs=0.5)

    # Reverse roles + skip_first_frames: rotated_mp4 output is 64x128 @ 24fps without audio
    dest_no_audio = tmp_path / "compare_no_audio.mp4"
    compare_video_files(str(sample_mp4), str(rotated_mp4), str(dest_no_audio), skip_first_frames=2, crf=28)
    info2 = probe_video(str(dest_no_audio))
    assert (info2["width"], info2["height"]) == (128, 128)
    assert info2["has_audio"] is False
    assert info2["fps"] == pytest.approx(24.0, abs=0.5)
    assert info2["duration"] == pytest.approx(0.5, abs=0.1)


def test_video_compare_node_execute_temp_output(
    rotated_mp4: Path, sample_mp4: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    temp_dir = tmp_path / "temp"
    out_dir = tmp_path / "output"
    in_dir = tmp_path / "input"
    temp_dir.mkdir()
    out_dir.mkdir()
    in_dir.mkdir()
    monkeypatch.setattr(folder_paths, "get_temp_directory", lambda: str(temp_dir))
    monkeypatch.setattr(folder_paths, "get_output_directory", lambda: str(out_dir))
    monkeypatch.setattr(folder_paths, "get_input_directory", lambda: str(in_dir))

    schema = VideoCompareFilesFast.define_schema()
    assert schema.node_id == "VideoCompareFilesFast"
    assert schema.display_name == "Compare Video Files (Fast)"
    assert schema.category == "shini/video"
    assert schema.is_output_node is True
    assert [inp.id for inp in schema.inputs] == [
        "source_video_path",
        "output_video_path",
        "filename_prefix",
        "skip_first_frames",
        "save_output",
        "crf",
        "use_gpu_codec",
    ]
    assert schema.inputs[0].force_input is True
    assert schema.inputs[1].force_input is True
    assert len(schema.outputs) == 1
    assert schema.outputs[0].display_name == "video_path"

    import video_io

    # save_output=False: zero-encode interactive A/B mode skips ffmpeg completely
    def _fail_compare(*a, **kw):
        raise AssertionError("compare_video_files must NOT be called when save_output=False")

    monkeypatch.setattr(video_io, "compare_video_files", _fail_compare)
    res_zero = VideoCompareFilesFast.execute(
        source_video_path=str(rotated_mp4),
        output_video_path=str(sample_mp4),
        filename_prefix="cmp_sub/side_by_side",
        crf=23,
        skip_first_frames=3,
        save_output=False,
    )
    assert res_zero[0] == str(sample_mp4)
    ui_dict = res_zero.ui
    assert "images" not in ui_dict
    assert len(ui_dict["minimax_compare"]) == 1
    cmp_meta = ui_dict["minimax_compare"][0]
    assert cmp_meta["skip_first_frames"] == 3
    assert cmp_meta["width"] == 128 and cmp_meta["height"] == 96
    assert cmp_meta["fps"] == pytest.approx(30.0, abs=0.5)
    assert cmp_meta["output_frames"] >= 24
    # Both source and output are /view-aliased into temp/ because fixtures live outside ComfyUI dirs
    assert cmp_meta["source"]["type"] == "temp"
    assert cmp_meta["output"]["type"] == "temp"
    assert (temp_dir / cmp_meta["source"]["filename"]).is_file()
    assert (temp_dir / cmp_meta["output"]["filename"]).is_file()
    assert "zero-encode" in ui_dict["minimax_status"][0]["text"]

    # When files already live inside input/ or output/ dirs, no temp alias copy is created
    in_copy = in_dir / "clean_src.mp4"
    out_copy = out_dir / "sub" / "clean_out.mp4"
    out_copy.parent.mkdir(parents=True, exist_ok=True)
    in_copy.write_bytes(rotated_mp4.read_bytes())
    out_copy.write_bytes(sample_mp4.read_bytes())
    res_direct = VideoCompareFilesFast.execute(
        source_video_path=str(in_copy),
        output_video_path=str(out_copy),
        save_output=False,
    )
    direct_meta = res_direct.ui["minimax_compare"][0]
    assert direct_meta["source"] == {"filename": "clean_src.mp4", "subfolder": "", "type": "input"}
    assert direct_meta["output"] == {"filename": "clean_out.mp4", "subfolder": "sub", "type": "output"}

    # save_output=True: restores real compare_video_files and writes hstack MP4 to output/
    monkeypatch.setattr(video_io, "compare_video_files", compare_video_files)
    res_saved = VideoCompareFilesFast.execute(
        source_video_path=str(rotated_mp4),
        output_video_path=str(sample_mp4),
        filename_prefix="saved_cmp",
        save_output=True,
    )
    saved_path = res_saved[0]
    assert saved_path.endswith(".mp4")
    assert os.path.isfile(saved_path)
    assert str(out_dir) in saved_path
    probed = probe_video(saved_path)
    assert (probed["width"], probed["height"]) == (256, 96)
    assert res_saved.ui.as_dict()["images"][0]["type"] == "output"


def test_load_video_updates_progress_bar_to_completion(sample_mp4: Path, monkeypatch: pytest.MonkeyPatch):
    import comfy.utils

    bars = []

    class _SpyBar:
        def __init__(self, total: int):
            self.total = total
            self.updates: list[tuple[int, int]] = []
            bars.append(self)

        def update_absolute(self, value: int, total: int | None = None) -> None:
            if total is not None:
                self.total = total
            self.updates.append((value, self.total))

    monkeypatch.setattr(comfy.utils, "ProgressBar", _SpyBar)
    _tensor, orig_frames, *_ = load_video_frames_padded(
        str(sample_mp4), megapixels=0.02, force_rate=24.0, as_mask=True
    )
    assert len(bars) == 1
    assert bars[0].updates[-1] == (orig_frames, orig_frames)
    assert len(bars[0].updates) >= orig_frames


def test_load_video_cancels_mid_decode_and_kills_ffmpeg(
    sample_mp4: Path, monkeypatch: pytest.MonkeyPatch
):
    import comfy.model_management as mm
    import video_io

    class _FakeInterrupt(BaseException):
        pass

    ffmpeg_procs = []
    real_popen = video_io.subprocess.Popen

    def _spy_popen(*args, **kwargs):
        p = real_popen(*args, **kwargs)
        cmd = args[0] if args else kwargs.get("args", [])
        if cmd and "ffprobe" not in os.path.basename(str(cmd[0])).lower():
            ffmpeg_procs.append(p)
        return p

    monkeypatch.setattr(video_io.subprocess, "Popen", _spy_popen)

    calls = 0

    def _interrupt_mid_loop():
        nonlocal calls
        calls += 1
        if calls >= 5:
            raise _FakeInterrupt()

    monkeypatch.setattr(mm, "throw_exception_if_processing_interrupted", _interrupt_mid_loop)

    with pytest.raises(_FakeInterrupt):
        load_video_frames_padded(str(sample_mp4), megapixels=0.02, force_rate=24.0, as_mask=True)

    assert len(ffmpeg_procs) == 1
    assert ffmpeg_procs[0].poll() is not None


def test_compare_video_files_cancels_and_cleans_partial_output(
    sample_mp4: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import comfy.model_management as mm

    class _FakeInterrupt(BaseException):
        pass

    calls = 0

    def _interrupt_during_poll():
        nonlocal calls
        calls += 1
        if calls >= 3:
            raise _FakeInterrupt()

    monkeypatch.setattr(mm, "throw_exception_if_processing_interrupted", _interrupt_during_poll)
    dest = tmp_path / "cancelled_compare.mp4"

    with pytest.raises(_FakeInterrupt):
        compare_video_files(str(sample_mp4), str(sample_mp4), str(dest))

    assert not dest.exists()


def test_video_save_fast_encodes_with_metadata_and_nvenc_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import folder_paths
    from PIL import Image
    from video_io import VideoSaveFast, save_video_fast

    out_dir = tmp_path / "output"
    out_dir.mkdir()
    monkeypatch.setattr(folder_paths, "get_output_directory", lambda: str(out_dir))

    schema = VideoSaveFast.define_schema()
    assert schema.node_id == "VideoSaveFast"
    assert schema.is_output_node is True

    frames = torch.rand((6, 256, 256, 3), dtype=torch.float32)
    out_mp4 = tmp_path / "saved_gpu.mp4"
    save_video_fast(
        frames,
        str(out_mp4),
        fps=24.0,
        codec="h264-8bit",
        crf=20,
        prompt={"1": {"class_type": "VideoSaveFast"}},
        extra_pnginfo={"workflow": {"nodes": []}},
        save_metadata=True,
        use_gpu_codec=True,
    )
    assert out_mp4.is_file()
    probed = probe_video(str(out_mp4))
    assert probed["width"] == 256 and probed["height"] == 256
    png_path = tmp_path / "saved_gpu.png"
    assert png_path.is_file()
    with Image.open(png_path) as im:
        assert "prompt" in im.info and "workflow" in im.info

    node_out = VideoSaveFast.execute(
        images=frames,
        fps=24.0,
        filename_prefix="test_vid",
        codec="h264-8bit",
        crf=21,
        save_output=True,
        save_metadata=False,
        use_gpu_codec=False,
    )
    assert os.path.isfile(node_out[0])


def test_load_video_large_stderr_no_deadlock(monkeypatch: pytest.MonkeyPatch):
    import sys
    import video_io

    fake_probe = {"width": 32, "height": 32, "fps": 24.0, "duration": 0.1, "nb_frames": 2, "has_audio": False, "rotation": 0}
    monkeypatch.setattr(video_io, "probe_video", lambda p: fake_probe)
    # Child emits 200 KB to stderr BEFORE writing 2 raw gray frames to stdout.
    script = (
        "import sys; "
        "sys.stderr.write('E' * 200000); sys.stderr.flush(); "
        "sys.stdout.buffer.write(b'\\x80' * (32 * 32 * 2)); sys.stdout.buffer.flush()"
    )
    monkeypatch.setattr(video_io, "build_decode_video_cmd", lambda *a, **kw: [sys.executable, "-c", script])

    out, actual, padded, w, h, audio, fps = load_video_frames_padded(
        "dummy.mp4", megapixels=0.001, force_rate=24.0, multiple=32, pad_to_17k5=False, as_mask=True
    )
    assert (actual, padded, w, h, audio) == (2, 2, 32, 32, None)
    assert out.shape == (2, 32, 32)
    assert fps == pytest.approx(24.0)


def test_extract_audio_skip_and_trim_alignment(tmp_path: Path):
    import subprocess
    from _ffmpeg import find_ffmpeg
    from video_io import _extract_audio

    # Build 1s 24fps clip: silent 0.0-0.4s, loud 440Hz beep 0.4-1.0s
    clip = tmp_path / "beep.mp4"
    cmd = [
        find_ffmpeg(),
        "-y",
        "-f", "lavfi", "-i", "color=c=black:s=64x64:r=24:d=1",
        "-f", "lavfi", "-i", "aevalsrc='if(gte(t,0.4),0.8*sin(2*PI*440*t),0)':s=44100:d=1",
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "128k",
        str(clip),
    ]
    proc = subprocess.run(cmd, capture_output=True)
    assert proc.returncode == 0, proc.stderr.decode(errors="replace")

    # Skip first 6 frames (0.25s); beep starts at 0.15s in trimmed audio (~6615 samples).
    audio = _extract_audio(str(clip), out_fps=24.0, skip_first_frames=6, orig_frames=12, padded_frames=12)
    assert audio is not None
    wav = audio["waveform"]
    assert wav.shape == (1, 2, round(12 / 24.0 * 44100))
    energy = wav[0, 0].abs()
    onset = int((energy > 0.1).nonzero()[0].item())
    expected = round(0.15 * 44100)
    assert abs(onset - expected) < 44100 // 24  # within 1 video frame


def test_load_video_bogus_huge_duration_uses_chunk_fallback(sample_mp4: Path, monkeypatch: pytest.MonkeyPatch):
    import video_io

    real_probe = probe_video(str(sample_mp4))
    bogus = dict(real_probe)
    bogus["duration"] = 360000.0  # would attempt TB-scale pre-alloc without guard
    monkeypatch.setattr(video_io, "probe_video", lambda p: bogus)

    out, actual, padded, w, h, _, _ = load_video_frames_padded(
        str(sample_mp4), megapixels=0.02, force_rate=24.0, multiple=32, pad_to_17k5=True, as_mask=False
    )
    assert actual in (24, 25)
    assert padded == pad_17k5(actual) == 39
    assert out.shape == (padded, h, w, 3)


def test_save_video_fast_honors_get_torch_device(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import video_io
    from video_io import save_video_fast

    seen_devices: list[torch.device] = []
    real_to = torch.Tensor.to

    def _spy_to(self, *args, **kwargs):
        dev = kwargs.get("device")
        if dev is not None:
            d = torch.device(dev)
            seen_devices.append(d)
            if d.type == "cuda":
                kwargs = dict(kwargs)
                kwargs["device"] = torch.device("cpu")
        return real_to(self, *args, **kwargs)

    frames = torch.full((2, 64, 64, 3), 0.5, dtype=torch.float32)
    monkeypatch.setattr(torch.Tensor, "to", _spy_to)

    for target in (torch.device("cuda", 1), torch.device("cpu")):
        seen_devices.clear()
        monkeypatch.setattr(video_io.comfy.model_management, "get_torch_device", lambda t=target: t)
        out = tmp_path / f"dev_{target.type}_{target.index}.mp4"
        save_video_fast(frames, str(out), fps=24.0, codec="h264-8bit", crf=23, save_metadata=False, use_gpu_codec=False)
        assert target in seen_devices
        assert out.exists() and out.stat().st_size > 0


def test_save_video_fast_encodes_audio_at_most_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import _ffmpeg
    from video_io import save_video_fast

    calls = {"n": 0}
    real_enc = _ffmpeg._encode_audio_f32le

    def _spy_enc(audio):
        calls["n"] += 1
        return real_enc(audio)

    monkeypatch.setattr(_ffmpeg, "_encode_audio_f32le", _spy_enc)
    frames = torch.full((4, 64, 64, 3), 0.5, dtype=torch.float32)
    audio = {"waveform": torch.zeros((1, 2, 8000), dtype=torch.float32), "sample_rate": 44100}
    out = tmp_path / "save_audio_once.mp4"
    save_video_fast(frames, str(out), fps=24.0, codec="h264-8bit", crf=23, audio=audio, save_metadata=False, use_gpu_codec=False)
    assert out.exists() and out.stat().st_size > 0
    assert calls["n"] == 1


def test_load_video_fast_decode_images_false_parity(sample_mp4: Path, monkeypatch: pytest.MonkeyPatch):
    from _ffmpeg import is_probe_image
    import folder_paths
    from video_io import LoadVideoFast

    monkeypatch.setattr(folder_paths, "get_annotated_filepath", lambda name: str(sample_mp4))
    monkeypatch.setattr(folder_paths, "annotated_filepath", lambda name: (sample_mp4.name, None), raising=False)

    schema = LoadVideoFast.define_schema()
    inputs = {i.id: i for i in schema.inputs}
    assert inputs["decode_images"].default is True
    assert inputs["decode_images"].optional is True
    assert inputs["decode_images"].advanced is True

    ram = LoadVideoFast.execute(video=sample_mp4.name, megapixels=0.02, force_rate=24.0, frame_load_cap=10, decode_images=True)
    probe = LoadVideoFast.execute(video=sample_mp4.name, megapixels=0.02, force_rate=24.0, frame_load_cap=10, decode_images=False)

    assert not is_probe_image(ram[0])
    assert is_probe_image(probe[0])
    assert getattr(probe[0], "_minimax_probe_only", False) is True
    assert probe[0].shape == (1, 1, 1, 3)
    # orig_frames, padded_frames, width, height, fps, video_path, skip_first_frames must match exactly
    for idx in (2, 3, 4, 5, 7, 9, 10):
        assert probe[idx] == ram[idx], f"mismatch at output slot {idx}"
    assert probe[6]["waveform"].shape == ram[6]["waveform"].shape
    assert "stream" in probe.ui.as_dict()["minimax_status"][0]["text"]


def test_preview_video_result_aliases_unsafe_filenames(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import folder_paths
    from comfy_api.latest import io
    from video_io import _needs_preview_alias, _preview_video_result

    tmp_dir = tmp_path / "temp"
    monkeypatch.setattr(folder_paths, "get_temp_directory", lambda: str(tmp_dir))

    # Normal name stays direct in input/
    clean = _preview_video_result(str(tmp_path / "yua.mp4"), "yua.mp4", "")
    assert clean.filename == "yua.mp4"
    assert clean.subfolder == ""
    assert clean.type == io.FolderType.input

    # Every server.py / folder_paths.annotated_filepath edge case triggers aliasing
    for bad in (
        "ILLIT - #체포하겠어 🚨 with #아이유 #..._1080p.mp4",
        "foo..bar.mp4",
        "blake3:deadbeef.mp4",
        "clip[input]",
        "clip[output]",
        "clip[temp]",
        "/abs.mp4",
        "line\nbreak.mp4",
    ):
        assert _needs_preview_alias(bad), f"expected alias for {bad!r}"
    assert not _needs_preview_alias("ILLIT - #체포하겠어 🚨 #You_re_Under_Arrest_1080p.mp4")

    # End-to-end hardlink alias for ellipsis filename + reuse on repeat call
    src = tmp_path / "ILLIT - #..._1080p.mp4"
    src.write_bytes(b"fake-mp4-bytes")
    r1 = _preview_video_result(str(src), src.name, "sub")
    r2 = _preview_video_result(str(src), src.name, "sub")
    assert r1.type == io.FolderType.temp
    assert r1.subfolder == ""
    assert r1.filename == r2.filename
    assert ".." not in r1.filename
    assert r1.filename.isascii()
    assert r1.filename.endswith(".mp4")
    alias = tmp_dir / r1.filename
    assert alias.read_bytes() == b"fake-mp4-bytes"
    assert len(list(tmp_dir.iterdir())) == 1

    # Fallback to atomic copy when os.link fails (e.g. EXDEV cross-device)
    alias.unlink()
    monkeypatch.setattr(os, "link", lambda *a, **kw: (_ for _ in ()).throw(OSError("EXDEV")))
    r3 = _preview_video_result(str(src), src.name, "")
    assert r3.filename == r1.filename
    assert alias.read_bytes() == b"fake-mp4-bytes"
    assert len(list(tmp_dir.iterdir())) == 1

    # Concurrent os.link race (FileExistsError) must not fall through to shutil.copy2
    import shutil

    alias.unlink()
    monkeypatch.setattr(os, "link", lambda *a, **kw: (_ for _ in ()).throw(FileExistsError("exists")))
    copy_called = []
    monkeypatch.setattr(shutil, "copy2", lambda *a, **kw: copy_called.append(True))
    r4 = _preview_video_result(str(src), src.name, "")
    assert r4.filename == r1.filename
    assert copy_called == []


def test_video_io_boundary_1frame_odd_dim_and_skip_past_end(
    sample_mp4: Path, short_audio_mp4: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import subprocess
    from _ffmpeg import find_ffmpeg
    from video_io import _extract_audio, save_video_fast

    # 1-frame MP4: pad_to_17k5=True -> 5f, pad_to_17k5=False -> 1f, decode_images=False parity
    one_frame_mp4 = tmp_path / "one_frame.mp4"
    subprocess.run(
        [
            find_ffmpeg(),
            "-y",
            "-f", "lavfi", "-i", "color=c=blue:s=64x64:r=24:d=0.2",
            "-frames:v", "1",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            str(one_frame_mp4),
        ],
        check=True,
        capture_output=True,
    )
    t_pad, orig1, pad1, w1, h1, _, _ = load_video_frames_padded(
        str(one_frame_mp4), megapixels=0.005, force_rate=24.0, multiple=32, pad_to_17k5=True
    )
    assert (orig1, pad1) == (1, 5)
    assert t_pad.shape == (5, h1, w1, 3)
    for k in range(1, 5):
        assert torch.equal(t_pad[k], t_pad[0])

    t_nopad, orig_np, pad_np, *_ = load_video_frames_padded(
        str(one_frame_mp4), megapixels=0.005, force_rate=24.0, multiple=32, pad_to_17k5=False
    )
    assert (orig_np, pad_np) == (1, 1)
    assert t_nopad.shape == (1, h1, w1, 3)

    monkeypatch.setattr(folder_paths, "get_annotated_filepath", lambda name: str(one_frame_mp4))
    monkeypatch.setattr(folder_paths, "annotated_filepath", lambda name: (one_frame_mp4.name, None), raising=False)
    lv_probe = LoadVideoFast.execute(video=one_frame_mp4.name, megapixels=0.005, force_rate=24.0, decode_images=False)
    assert (lv_probe[2], lv_probe[3], lv_probe[4], lv_probe[5]) == (1, 5, w1, h1)

    # Save 1-frame MP4 and odd-dimension (129x95) MP4 across h264-8bit & h265-10bit + audio
    saved_1f = tmp_path / "out_1f.mp4"
    save_video_fast(torch.full((1, 64, 64, 3), 0.4), str(saved_1f), fps=24.0, save_metadata=False, use_gpu_codec=False)
    assert probe_video(str(saved_1f))["nb_frames"] == 1

    odd_frames = torch.full((3, 129, 95, 3), 0.5, dtype=torch.float32)
    odd_audio = {"waveform": torch.zeros((1, 2, 5512), dtype=torch.float32), "sample_rate": 44100}
    for codec, out_name in [("h264-8bit", "odd_h264.mp4"), ("h265-10bit", "odd_h265.mp4")]:
        dest = tmp_path / out_name
        save_video_fast(odd_frames, str(dest), fps=24.0, codec=codec, audio=odd_audio, save_metadata=False, use_gpu_codec=False)
        info = probe_video(str(dest))
        assert (info["width"], info["height"]) == (96, 130)  # even-padded for yuv420p/10le
        assert info["has_audio"] is True

    # Odd-height compare_video_files pads hstack output to even height
    cmp_odd = tmp_path / "cmp_odd.mp4"
    odd_src = tmp_path / "odd_src.mp4"
    save_video_fast(odd_frames, str(odd_src), fps=24.0, save_metadata=False, use_gpu_codec=False)
    compare_video_files(str(sample_mp4), str(odd_src), str(cmp_odd), use_gpu_codec=False)
    assert probe_video(str(cmp_odd))["height"] % 2 == 0

    # skip_first_frames > 0 parity between decode_images=True and decode_images=False
    monkeypatch.setattr(folder_paths, "get_annotated_filepath", lambda name: str(sample_mp4))
    monkeypatch.setattr(folder_paths, "annotated_filepath", lambda name: (sample_mp4.name, None), raising=False)
    ram_skip = LoadVideoFast.execute(
        video=sample_mp4.name, megapixels=0.02, force_rate=24.0, skip_first_frames=5, frame_load_cap=0, decode_images=True
    )
    probe_skip = LoadVideoFast.execute(
        video=sample_mp4.name, megapixels=0.02, force_rate=24.0, skip_first_frames=5, frame_load_cap=0, decode_images=False
    )
    assert ram_skip[2] == probe_skip[2]  # orig_frames
    assert ram_skip[3] == probe_skip[3]  # padded_frames
    assert ram_skip[6]["waveform"].shape == probe_skip[6]["waveform"].shape

    # skip_first_frames >= total_frames raises ValueError in both decode_images=True and False
    with pytest.raises(ValueError, match="No video frames"):
        LoadVideoFast.execute(
            video=sample_mp4.name, megapixels=0.02, force_rate=24.0, skip_first_frames=35, decode_images=True
        )
    with pytest.raises(ValueError, match="No video frames remaining"):
        LoadVideoFast.execute(
            video=sample_mp4.name, megapixels=0.02, force_rate=24.0, skip_first_frames=35, decode_images=False
        )

    # Skipping past end of shorter audio stream returns None cleanly
    assert _extract_audio(str(short_audio_mp4), out_fps=24.0, skip_first_frames=14, orig_frames=10, padded_frames=10) is None
