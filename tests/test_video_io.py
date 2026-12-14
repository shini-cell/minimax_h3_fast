"""Integration and unit tests for video_io.py (LoadVideoFast)."""

from __future__ import annotations

from pathlib import Path

import folder_paths
import pytest
import torch

from _ffmpeg import pad_17k5, probe_video
from video_io import LoadVideoFast, load_video_frames_padded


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
    assert len(schema.outputs) == 10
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
    images, mask, n_orig, n_pad, out_w, out_h, out_audio, out_fps, out_mp, out_path = res.args
    assert images.shape == (1, 1, 1, 3)
    assert mask.shape == (padded_frames, height, width)
    assert (n_orig, n_pad, out_w, out_h, out_audio) == (orig_frames, padded_frames, width, height, None)
    assert out_fps == pytest.approx(24.0)
    assert out_mp == pytest.approx(0.01)
    assert out_path == str(rotated_mp4)
    assert res.ui.as_dict()["images"][0]["filename"] == rotated_mp4.name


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

    monkeypatch.setattr(video_io, "probe_video", _over_duration_probe)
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
    images, mask, orig_frames, padded_frames, width, height, audio, fps, mp, video_path = res.args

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
