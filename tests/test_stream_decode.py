"""Unit and real-ffmpeg integration tests for stream_decode.py (MiniMaxH3StreamDecodeSave)."""

from __future__ import annotations

import json
import math
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import folder_paths
import numpy as np
import pytest
import torch
from PIL import Image

from _ffmpeg import find_ffmpeg, find_ffprobe, probe_video
from stream_decode import (
    MiniMaxH3StreamDecodeSave,
    _unwrap_video_latent,
    iter_vae_decode_blocks,
    stream_decode_composite_save,
)


class _FakeNestedTensor:
    def __init__(self, tensors: list[torch.Tensor]):
        self._tensors = list(tensors)
        self.is_nested = True

    def unbind(self) -> list[torch.Tensor]:
        return list(self._tensors)


def _decode_mp4_rgb24(path: str, width: int, height: int) -> np.ndarray:
    cmd = [
        find_ffmpeg(),
        "-v",
        "error",
        "-i",
        str(path),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]
    raw = subprocess.check_output(cmd)
    arr = np.frombuffer(raw, dtype=np.uint8)
    return arr.reshape(-1, height, width, 3).astype(np.float32) / 255.0


def _ffprobe_json(path: str) -> dict:
    raw = subprocess.check_output(
        [
            find_ffprobe(),
            "-v",
            "error",
            "-show_streams",
            "-show_format",
            "-of",
            "json",
            str(path),
        ],
        text=True,
    )
    return json.loads(raw)


def _make_fake_sol_vae(decoded_rgb: tuple[float, float, float], block_frames: tuple[int, ...] = (17, 5)):
    r, g, b = decoded_rgb
    color = torch.tensor([r, g, b], dtype=torch.float32).view(1, 3, 1, 1, 1)

    class _SolDecoder:
        block = 5

        def iter_decode(self, z: torch.Tensor):
            _, _, _t, h_lat, w_lat = z.shape
            h, w = h_lat * 16, w_lat * 16
            f0 = 0
            for nf in block_frames:
                part = color.expand(1, 3, nf, h, w).clone()
                yield f0, part
                f0 += nf

    class _SolFirstStage:
        noncausal = True
        latents_mean = torch.zeros(24, dtype=torch.float32)
        latents_std = torch.ones(24, dtype=torch.float32)
        decoder = _SolDecoder()

        def __init__(self):
            self.tiling = True
            self.tile_size = 256

        def post_quant_conv(self, z: torch.Tensor) -> torch.Tensor:
            return z

        def _finalize_pixels(self, part: torch.Tensor) -> torch.Tensor:
            return part.float().clamp(0.0, 1.0)

    expected_mem = 123_456_789
    patcher = object()
    return SimpleNamespace(
        device=torch.device("cpu"),
        vae_dtype=torch.float32,
        disable_offload=False,
        patcher=patcher,
        upscale_ratio=(lambda a: 4 * a - 3 * -(-a // 5), 16, 16),
        first_stage_model=_SolFirstStage(),
        memory_used_decode=lambda shape, dtype: expected_mem,
    ), expected_mem


def _make_fake_stock_vae(
    decoded_rgb: tuple[float, float, float],
    still_frame: int | None = None,
    oom_on: tuple[tuple[bool, int], ...] = (),
):
    r, g, b = decoded_rgb
    color = torch.tensor([r, g, b], dtype=torch.float32).view(1, 3, 1, 1, 1)

    class _StockFirstStage:
        noncausal = False
        vae_ratio = 16
        vae_ratio_t = 4
        clip_length = 17
        token_drop = 3
        frame_pre_padding = (-clip_length) % vae_ratio_t  # 3
        tokens_chunk_size = math.ceil(clip_length / vae_ratio_t)  # 5
        token_overlap = (-token_drop) % tokens_chunk_size  # 2
        frame_overlap = max(token_overlap * vae_ratio_t - frame_pre_padding, 0)  # 5
        latents_mean = torch.zeros(24, dtype=torch.float32)
        latents_std = torch.ones(24, dtype=torch.float32)
        decoder = SimpleNamespace(out_channels=3)

        def __init__(self):
            self.still_frame = still_frame
            self.adaptive_calls: list[tuple[tuple[int, ...], slice]] = []
            self.tiling = True
            self.tile_size = 256
            self.tile_settings_calls: list[tuple[bool, int]] = []
            self.fp16_seen: list[bool] = []
            self.oom_on = list(oom_on)

        def _decode_temporal_pad_frames(self, z_len: int, pad_tokens: int) -> int:
            if pad_tokens <= 0:
                return 0
            intra_tail = self.clip_length % self.vae_ratio_t
            if intra_tail == 0:
                return pad_tokens * self.vae_ratio_t
            z_len_before_pad = z_len - pad_tokens
            return sum(
                (intra_tail if (z_len_before_pad + k) % self.tokens_chunk_size == 0 else self.vae_ratio_t)
                for k in range(pad_tokens)
            )

        def _decode_temporal_frame_plan(self, z_len: int, num_chunks: int, pad_tokens: int) -> int:
            chunk_dec = self.tokens_chunk_size * self.vae_ratio_t
            split_count = int(self.token_drop > 0) + 1
            total_frames = 0
            final_overlap_frames = 0
            for i in range(num_chunks):
                t_start = i * self.tokens_chunk_size
                t_end = t_start + self.tokens_chunk_size + self.token_overlap
                clip_token_len = max(0, min(t_end, z_len) - min(t_start, z_len))
                clip_frame_len = clip_token_len * self.vae_ratio_t
                for j in range(split_count):
                    f_start = j * chunk_dec
                    f_end = min(f_start + chunk_dec, clip_frame_len)
                    chunk_frames = max(0, f_end - f_start - self.frame_pre_padding)
                    if j == 0:
                        total_frames += chunk_frames
                    else:
                        final_overlap_frames = chunk_frames
            total_frames += final_overlap_frames
            return total_frames - self._decode_temporal_pad_frames(z_len, pad_tokens)

        def _decode_temporal_chunks(self, z_len: int) -> tuple[int, int]:
            pseudo_total = z_len + self.token_drop
            pad_tokens = (-pseudo_total) % self.tokens_chunk_size
            pseudo_total += pad_tokens
            num_chunks = pseudo_total // self.tokens_chunk_size - int(self.token_drop > 0)
            if num_chunks < 1:
                pad_tokens += self.tokens_chunk_size
                num_chunks += 1
            return pad_tokens, num_chunks

        def decode_output_shape(self, input_shape):
            b, _c, t, h, w = input_shape
            if t == 1:
                frames = 1
            else:
                pad_tokens, num_chunks = self._decode_temporal_chunks(t)
                frames = self._decode_temporal_frame_plan(t + pad_tokens, num_chunks, pad_tokens)
            return (b, self.decoder.out_channels, frames, h * self.vae_ratio, w * self.vae_ratio)

        def _adaptive_decode(self, z: torch.Tensor, frames: slice = slice(None)) -> torch.Tensor:
            self.adaptive_calls.append((tuple(z.shape), frames))
            self.tile_settings_calls.append((self.tiling, self.tile_size))
            self.fp16_seen.append(getattr(torch.backends.cuda.matmul, "allow_fp16_accumulation", False))
            if (self.tiling, self.tile_size) in self.oom_on:
                raise RuntimeError("CUDA out of memory")
            b, _c, t, h_lat, w_lat = z.shape
            out = color.expand(b, 3, t * self.vae_ratio_t, h_lat * self.vae_ratio, w_lat * self.vae_ratio).clone()
            return out[:, :, frames]

        def blend(self, a: torch.Tensor, b: torch.Tensor, blend_extent: int, dim: int) -> torch.Tensor:
            blend_extent = min(a.shape[dim], b.shape[dim], blend_extent)
            pos = torch.arange(blend_extent, device=b.device, dtype=b.dtype)
            shape = [1] * a.ndim
            shape[dim] = blend_extent
            wa = (1.0 - pos / blend_extent).view(shape)
            wb = (pos / blend_extent).view(shape)
            sa = [slice(None)] * a.ndim
            sa[dim] = slice(-blend_extent, None)
            sb = [slice(None)] * b.ndim
            sb[dim] = slice(0, blend_extent)
            blended = a[tuple(sa)] * wa + b[tuple(sb)] * wb
            if blend_extent < b.shape[dim]:
                sb_rest = [slice(None)] * b.ndim
                sb_rest[dim] = slice(blend_extent, None)
                return torch.cat([blended, b[tuple(sb_rest)]], dim=dim)
            return blended

        def _finalize_pixels(self, part: torch.Tensor) -> torch.Tensor:
            return part.float().clamp(0.0, 1.0)

        def decode_temporal(self, z, output_buffer=None):
            raise AssertionError("decode_temporal must not be called; stream chunks instead")

    fsm = _StockFirstStage()
    return SimpleNamespace(
        device=torch.device("cpu"),
        vae_dtype=torch.float32,
        disable_offload=False,
        patcher=object(),
        upscale_ratio=(lambda a: max(1, (a - 2) // 5 * 17 + 5), 16, 16),
        first_stage_model=fsm,
        memory_used_decode=lambda shape, dtype: 55_000_000,
    )


@pytest.mark.parametrize(
    ("mode", "expected"),
    [("default", (True, 256)), ("512", (True, 512)), ("768", (True, 768)), ("untiled", (False, 256))],
)
def test_decode_tiling_modes_apply_and_restore(mode: str, expected: tuple[bool, int]):
    vae = _make_fake_stock_vae((0.3, 0.6, 0.8))
    fsm = vae.first_stage_model
    z = torch.zeros((1, 24, 12, 2, 2), dtype=torch.float32)  # 2 chunks
    blocks = list(iter_vae_decode_blocks(vae, z, decode_tiling=mode))
    assert blocks
    assert fsm.tile_settings_calls == [expected, expected]
    assert (fsm.tiling, fsm.tile_size) == (True, 256)


def test_decode_tiling_invalid_mode_raises():
    vae = _make_fake_stock_vae((0.3, 0.6, 0.8))
    with pytest.raises(ValueError, match="decode_tiling"):
        list(iter_vae_decode_blocks(vae, torch.zeros((1, 24, 12, 2, 2)), decode_tiling="1024"))


def test_decode_tiling_ignored_for_sol_vae():
    vae, _ = _make_fake_sol_vae((0.85, 0.15, 0.15), block_frames=(17, 5))
    z = torch.zeros((1, 24, 7, 4, 4), dtype=torch.float32)
    blocks = list(iter_vae_decode_blocks(vae, z, decode_tiling="untiled"))
    assert sum(b.shape[0] for b in blocks) == 22
    assert (vae.first_stage_model.tiling, vae.first_stage_model.tile_size) == (True, 256)


def test_decode_tiling_oom_falls_back_ladder():
    vae = _make_fake_stock_vae((0.3, 0.6, 0.8), oom_on=((False, 256), (True, 768), (True, 512)))
    fsm = vae.first_stage_model
    z = torch.zeros((1, 24, 12, 2, 2), dtype=torch.float32)  # 2 chunks
    blocks = list(iter_vae_decode_blocks(vae, z, decode_tiling="untiled"))
    assert sum(b.shape[0] for b in blocks) == 39
    assert fsm.tile_settings_calls == [(False, 256), (True, 768), (True, 512), (True, 256), (True, 256)]


def test_decode_tiling_default_oom_propagates():
    vae = _make_fake_stock_vae((0.3, 0.6, 0.8), oom_on=((True, 256),))
    with pytest.raises(RuntimeError, match="out of memory"):
        list(iter_vae_decode_blocks(vae, torch.zeros((1, 24, 12, 2, 2)), decode_tiling="default"))


def test_decode_tiling_fallback_persists_for_remaining_chunks():
    vae = _make_fake_stock_vae((0.3, 0.6, 0.8), oom_on=((False, 256),))
    fsm = vae.first_stage_model
    list(iter_vae_decode_blocks(vae, torch.zeros((1, 24, 12, 2, 2)), decode_tiling="untiled"))
    assert fsm.tile_settings_calls == [(False, 256), (True, 768), (True, 768)]


def test_decode_tiling_restored_after_oom_fallback():
    vae = _make_fake_stock_vae((0.3, 0.6, 0.8), oom_on=((False, 256), (True, 768), (True, 512)))
    fsm = vae.first_stage_model
    list(iter_vae_decode_blocks(vae, torch.zeros((1, 24, 12, 2, 2)), decode_tiling="untiled"))
    assert (fsm.tiling, fsm.tile_size) == (True, 256)


_FP16_ACCUM_AVAILABLE = hasattr(torch.backends.cuda.matmul, "allow_fp16_accumulation")


@pytest.mark.skipif(not _FP16_ACCUM_AVAILABLE, reason="torch build lacks allow_fp16_accumulation")
def test_decode_fp16_accum_scoped_and_restored():
    matmul = torch.backends.cuda.matmul
    prev = getattr(matmul, "allow_fp16_accumulation", False)
    try:
        matmul.allow_fp16_accumulation = False
        vae = _make_fake_stock_vae((0.3, 0.6, 0.8))
        list(iter_vae_decode_blocks(vae, torch.zeros((1, 24, 12, 2, 2)), decode_fp16_accum=True))
        assert vae.first_stage_model.fp16_seen == [True, True]
        assert matmul.allow_fp16_accumulation is False
    finally:
        matmul.allow_fp16_accumulation = prev


@pytest.mark.skipif(not _FP16_ACCUM_AVAILABLE, reason="torch build lacks allow_fp16_accumulation")
def test_decode_fp16_accum_false_leaves_global_unchanged():
    matmul = torch.backends.cuda.matmul
    prev = getattr(matmul, "allow_fp16_accumulation", False)
    try:
        matmul.allow_fp16_accumulation = True
        vae = _make_fake_stock_vae((0.3, 0.6, 0.8))
        list(iter_vae_decode_blocks(vae, torch.zeros((1, 24, 12, 2, 2)), decode_fp16_accum=False))
        assert vae.first_stage_model.fp16_seen == [True, True]
        assert matmul.allow_fp16_accumulation is True
    finally:
        matmul.allow_fp16_accumulation = prev


@pytest.mark.skipif(not _FP16_ACCUM_AVAILABLE, reason="torch build lacks allow_fp16_accumulation")
def test_decode_options_restored_on_generator_close():
    matmul = torch.backends.cuda.matmul
    prev = getattr(matmul, "allow_fp16_accumulation", False)
    try:
        matmul.allow_fp16_accumulation = False
        vae = _make_fake_stock_vae((0.3, 0.6, 0.8))
        fsm = vae.first_stage_model
        gen = iter_vae_decode_blocks(vae, torch.zeros((1, 24, 12, 2, 2)), decode_tiling="512", decode_fp16_accum=True)
        next(gen)
        assert fsm.tile_settings_calls == [(True, 512)]
        assert matmul.allow_fp16_accumulation is True
        gen.close()
        assert (fsm.tiling, fsm.tile_size) == (True, 256)
        assert matmul.allow_fp16_accumulation is False
    finally:
        matmul.allow_fp16_accumulation = prev


def test_stream_decode_schema_decode_options():
    schema = MiniMaxH3StreamDecodeSave.define_schema()
    inputs = {inp.id: inp for inp in schema.inputs}
    assert inputs["decode_tiling"].options == ["default", "512", "768", "untiled"]
    assert inputs["decode_tiling"].default == "default"
    assert inputs["decode_fp16_accum"].default is True


def test_stream_decode_node_forwards_decode_options(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import stream_decode as sd

    captured: dict = {}

    def _fake_composite(**kwargs):
        captured.update(kwargs)
        return str(tmp_path / "out.mp4"), 0

    monkeypatch.setattr(sd, "stream_decode_composite_save", _fake_composite)
    monkeypatch.setattr(
        MiniMaxH3StreamDecodeSave, "hidden", SimpleNamespace(prompt=None, extra_pnginfo=None)
    )
    fake_vae = SimpleNamespace(upscale_ratio=16)
    MiniMaxH3StreamDecodeSave.execute(
        samples={"samples": torch.zeros((1, 24, 2, 2, 2))},
        vae=fake_vae,
        fps=24.0,
        decode_tiling="512",
        decode_fp16_accum=False,
    )
    assert captured["decode_tiling"] == "512"
    assert captured["decode_fp16_accum"] is False


def test_sol_vae_stream_composite_and_trim_h265_10bit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import comfy.model_management as mm

    out_dir = tmp_path / "output"
    out_dir.mkdir()
    monkeypatch.setattr(folder_paths, "get_output_directory", lambda: str(out_dir))

    load_calls: list[tuple[list[object], int, bool]] = []

    def _spy_load_models_gpu(models, memory_required=0, force_full_load=False, **kwargs):
        load_calls.append((list(models), int(memory_required), bool(force_full_load)))

    monkeypatch.setattr(mm, "load_models_gpu", _spy_load_models_gpu, raising=False)

    decoded_rgb = (0.85, 0.15, 0.15)
    source_rgb = (0.15, 0.25, 0.85)
    vae, expected_mem = _make_fake_sol_vae(decoded_rgb, block_frames=(17, 5))

    z_vid = torch.zeros((1, 24, 7, 4, 4), dtype=torch.float32)  # 64x64, 22 frames
    z_aud = torch.zeros((1, 32, 2, 10), dtype=torch.float32)
    samples = {"samples": _FakeNestedTensor([z_vid, z_aud])}
    assert _unwrap_video_latent(samples) is z_vid

    source_video = torch.tensor(source_rgb, dtype=torch.float32).view(1, 1, 1, 3).expand(22, 64, 64, 3).clone()
    mask = torch.zeros((22, 64, 64), dtype=torch.float32)
    mask[:, :, :32] = 1.0  # Left half = decoded, right half = source_video

    short_audio = {"waveform": torch.zeros((1, 2, int(0.3 * 44100)), dtype=torch.float32), "sample_rate": 44100}

    prompt = {"1": {"class_type": "MiniMaxH3StreamDecodeSave", "inputs": {"crf": 12}}}
    extra_pnginfo = {"workflow": {"nodes": [{"id": 1}]}}
    monkeypatch.setattr(
        MiniMaxH3StreamDecodeSave,
        "hidden",
        SimpleNamespace(prompt=prompt, extra_pnginfo=extra_pnginfo),
    )

    schema = MiniMaxH3StreamDecodeSave.define_schema()
    assert schema.node_id == "MiniMaxH3StreamDecodeSave"
    assert schema.is_output_node is True

    res = MiniMaxH3StreamDecodeSave.execute(
        samples=samples,
        vae=vae,
        fps=24.0,
        filename_prefix="sub/clip_%date:MMdd%",
        codec="h265-10bit",
        crf=12,
        save_metadata=True,
        save_output=True,
        orig_frames=18,
        source_video=source_video,
        mask=mask,
        audio=short_audio,
    )
    out_path = res[0]
    assert os.path.isfile(out_path)
    assert str(out_dir) in out_path
    assert "%date:" not in out_path
    assert not os.path.exists(f"{out_path}.raw.tmp.mp4")

    ui_dict = res.ui.as_dict()
    assert ui_dict["images"][0]["type"] == "output"
    assert ui_dict["images"][0]["subfolder"] == "sub"

    # load_models_gpu called with memory_used_decode
    assert load_calls == [([vae.patcher], expected_mem, False)]

    probed = probe_video(out_path)
    assert (probed["width"], probed["height"]) == (64, 64)
    assert probed["nb_frames"] == 18
    assert probed["duration"] >= 0.70
    assert probed["has_audio"] is True

    ff_info = _ffprobe_json(out_path)
    vstream = next(s for s in ff_info["streams"] if s["codec_type"] == "video")
    assert vstream["pix_fmt"] == "yuv420p10le"
    assert vstream["codec_name"] == "hevc"
    assert "prompt" in ff_info["format"].get("tags", {})

    png_path = os.path.splitext(out_path)[0] + ".png"
    assert os.path.isfile(png_path)
    with Image.open(png_path) as img:
        assert json.loads(img.info["prompt"]) == prompt
        assert json.loads(img.info["workflow"]) == extra_pnginfo["workflow"]

    frames = _decode_mp4_rgb24(out_path, 64, 64)
    assert frames.shape == (18, 64, 64, 3)
    left_mean = frames[:, 8:56, 4:24, :].mean(axis=(0, 1, 2))
    right_mean = frames[:, 8:56, 40:60, :].mean(axis=(0, 1, 2))
    assert np.allclose(left_mean, decoded_rgb, atol=0.06), f"left={left_mean} expected={decoded_rgb}"
    assert np.allclose(right_mean, source_rgb, atol=0.06), f"right={right_mean} expected={source_rgb}"


def test_inpaint_bypass_mask_none_skips_composite(tmp_path: Path):
    decoded_rgb = (0.20, 0.80, 0.30)
    source_rgb = (0.90, 0.10, 0.10)
    vae, _ = _make_fake_sol_vae(decoded_rgb, block_frames=(6,))

    z_vid = torch.zeros((1, 24, 2, 4, 4), dtype=torch.float32)
    source_video = torch.tensor(source_rgb, dtype=torch.float32).view(1, 1, 1, 3).expand(6, 64, 64, 3).clone()
    out_mp4 = tmp_path / "bypass.mp4"

    out_path, written = stream_decode_composite_save(
        vae=vae,
        samples={"samples": z_vid},
        out_path=str(out_mp4),
        fps=24.0,
        codec="h264-8bit",
        crf=12,
        orig_frames=0,
        source_video=source_video,
        mask=None,
        save_metadata=False,
    )
    assert out_path == str(out_mp4)
    assert written == 6
    probed = probe_video(out_path)
    assert probed["nb_frames"] == 6
    assert probed["has_audio"] is False

    ff_info = _ffprobe_json(out_path)
    vstream = next(s for s in ff_info["streams"] if s["codec_type"] == "video")
    assert vstream["pix_fmt"] == "yuv420p"
    assert vstream["codec_name"] == "h264"

    frames = _decode_mp4_rgb24(out_path, 64, 64)
    assert frames.shape == (6, 64, 64, 3)
    mean_rgb = frames[:, 8:56, 8:56, :].mean(axis=(0, 1, 2))
    assert np.allclose(mean_rgb, decoded_rgb, atol=0.06), f"got={mean_rgb} expected={decoded_rgb}"

    # Verify spatial resize compositing with 4D [N, 1, H, W] mask + short source_video + save_output=False
    temp_dir = tmp_path / "temp"
    temp_dir.mkdir()
    old_temp = folder_paths.get_temp_directory
    folder_paths.get_temp_directory = lambda: str(temp_dir)
    try:
        small_src = torch.tensor(source_rgb, dtype=torch.float32).view(1, 1, 1, 3).expand(2, 32, 32, 3).clone()
        mask_4d = torch.zeros((2, 1, 32, 32), dtype=torch.float32)  # all source_video
        res_temp = MiniMaxH3StreamDecodeSave.execute(
            samples={"samples": z_vid},
            vae=vae,
            fps=24.0,
            filename_prefix="temp_resized",
            codec="h264-8bit",
            crf=12,
            save_metadata=False,
            save_output=False,
            source_video=small_src,
            mask=mask_4d,
        )
        temp_mp4 = res_temp[0]
        assert str(temp_dir) in temp_mp4
        assert res_temp.ui.as_dict()["images"][0]["type"] == "temp"
        comp_frames = _decode_mp4_rgb24(temp_mp4, 64, 64)
        assert np.allclose(comp_frames[:, 8:56, 8:56, :].mean(axis=(0, 1, 2)), source_rgb, atol=0.06)
    finally:
        folder_paths.get_temp_directory = old_temp


def test_stock_noncausal_false_vae_and_still_frame(tmp_path: Path):
    decoded_rgb = (0.30, 0.65, 0.85)
    vae = _make_fake_stock_vae(decoded_rgb, still_frame=None)

    # Multi-chunk video latent: T_lat=12 -> 39 frames (chunks=2, blended overlap)
    z_vid = torch.zeros((1, 24, 12, 2, 2), dtype=torch.float32)  # 32x32, 39 frames
    blocks = list(iter_vae_decode_blocks(vae, z_vid))
    assert sum(b.shape[0] for b in blocks) == 39
    assert all(b.shape[1:] == (32, 32, 3) and b.dtype == torch.float32 for b in blocks)
    assert len(vae.first_stage_model.adaptive_calls) == 2

    vid_out = tmp_path / "stock_multi.mp4"
    _, written_vid = stream_decode_composite_save(
        vae=vae,
        samples={"samples": z_vid},
        out_path=str(vid_out),
        fps=24.0,
        codec="h264-8bit",
        crf=12,
        save_metadata=False,
    )
    assert written_vid == 39
    assert probe_video(str(vid_out))["nb_frames"] == 39

    # Still latent: T_lat == 1 (still_frame=None path)
    z_still = torch.zeros((1, 24, 1, 2, 2), dtype=torch.float32)
    still_out = tmp_path / "stock_still.mp4"
    _, written_still = stream_decode_composite_save(
        vae=vae,
        samples={"samples": z_still},
        out_path=str(still_out),
        fps=24.0,
        codec="h264-8bit",
        crf=12,
        save_metadata=False,
    )
    assert written_still == 1
    assert probe_video(str(still_out))["nb_frames"] == 1

    # Still latent with explicit still_frame=0
    vae_sf = _make_fake_stock_vae(decoded_rgb, still_frame=0)
    still_sf_blocks = list(iter_vae_decode_blocks(vae_sf, z_still))
    assert len(still_sf_blocks) == 1
    assert still_sf_blocks[0].shape == (1, 32, 32, 3)
    assert vae_sf.first_stage_model.adaptive_calls[-1] == ((1, 24, 1, 2, 2), slice(0, 1))

    # Padded short stock clip: T_lat == 2 -> pad_tokens=5, trimmed back to 5 frames
    z_short = torch.zeros((1, 24, 2, 2, 2), dtype=torch.float32)
    short_blocks = list(iter_vae_decode_blocks(vae, z_short))
    assert sum(b.shape[0] for b in short_blocks) == 5

    # Sol noncausal=True still frame (T_lat == 1)
    sol_vae, _ = _make_fake_sol_vae(decoded_rgb, block_frames=(17,))
    sol_still = list(iter_vae_decode_blocks(sol_vae, torch.zeros((1, 24, 1, 2, 2))))
    assert len(sol_still) == 1 and sol_still[0].shape == (1, 32, 32, 3)

    # Generic VAE fallback (neither Sol nor Stock) + invalid codec error
    gen_vae = SimpleNamespace(
        device=torch.device("cpu"),
        vae_dtype=torch.float32,
        first_stage_model=object(),
        decode=lambda lat: torch.full((20, 32, 32, 3), 0.5, dtype=torch.float32),
    )
    gen_blocks = list(iter_vae_decode_blocks(gen_vae, torch.zeros((1, 4, 20, 4, 4))))
    assert [b.shape[0] for b in gen_blocks] == [16, 4]

    with pytest.raises(ValueError):
        stream_decode_composite_save(vae, {"samples": z_still}, str(tmp_path / "bad.mp4"), 24.0, codec="vp9")


def test_stream_decode_updates_progress_bar_to_completion(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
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
    vae, _ = _make_fake_sol_vae((0.5, 0.5, 0.5), block_frames=(17, 5))
    z_vid = torch.zeros((1, 24, 7, 4, 4), dtype=torch.float32)
    out_mp4 = tmp_path / "pbar.mp4"
    _, written = stream_decode_composite_save(
        vae=vae,
        samples={"samples": z_vid},
        out_path=str(out_mp4),
        fps=24.0,
        codec="h264-8bit",
        orig_frames=0,
        save_metadata=False,
    )
    assert written == 22
    assert len(bars) == 1
    assert bars[0].updates[0] == (17, 22)
    assert bars[0].updates[-1] == (22, 22)


def test_stream_decode_cancels_mid_blocks_and_cleans_tmp_mp4(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import comfy.model_management as mm

    class _FakeInterrupt(BaseException):
        pass

    calls = 0

    def _interrupt_second_block():
        nonlocal calls
        calls += 1
        if calls >= 3:
            raise _FakeInterrupt()

    monkeypatch.setattr(mm, "throw_exception_if_processing_interrupted", _interrupt_second_block)
    vae, _ = _make_fake_sol_vae((0.5, 0.5, 0.5), block_frames=(17, 5))
    z_vid = torch.zeros((1, 24, 7, 4, 4), dtype=torch.float32)
    out_mp4 = tmp_path / "cancelled_stream.mp4"

    with pytest.raises(_FakeInterrupt):
        stream_decode_composite_save(
            vae=vae,
            samples={"samples": z_vid},
            out_path=str(out_mp4),
            fps=24.0,
            codec="h264-8bit",
            orig_frames=0,
            prompt={"1": {"class_type": "Test"}},
            save_metadata=True,
        )

    assert not out_mp4.exists()
    assert not Path(f"{out_mp4}.raw.tmp.mp4").exists()
    assert not out_mp4.with_suffix(".png").exists()


def test_match_color_unmasked_fixes_drift_without_tinting_masked_garment():
    from stream_decode import match_color_unmasked

    torch.manual_seed(0)
    src = torch.rand((2, 64, 64, 3), dtype=torch.float32) * 0.4 + 0.3
    mask = torch.zeros((2, 64, 64), dtype=torch.float32)
    mask[:, 20:44, 20:44] = 1.0  # center garment region

    # Generated frame has +0.12 global VAE brightness drift AND a bright red new garment
    gen = (src + 0.12).clamp(0.0, 1.0)
    gen[:, 20:44, 20:44, 0] = 0.90
    gen[:, 20:44, 20:44, 1] = 0.15
    gen[:, 20:44, 20:44, 2] = 0.15

    matched = match_color_unmasked(gen, src, mask, strength=1.0)
    unmasked = mask < 0.05
    # Unmasked region matches source closely
    assert float((matched[unmasked] - src[unmasked]).abs().mean()) < 0.01
    # Masked new red garment remains distinctly red (not pulled to neutral grey)
    garment_r = float(matched[:, 20:44, 20:44, 0].mean())
    garment_g = float(matched[:, 20:44, 20:44, 1].mean())
    assert garment_r - garment_g > 0.55

    # Strength 0.0 is a no-op
    noop = match_color_unmasked(gen, src, mask, strength=0.0)
    assert torch.equal(noop, gen)

    # 100% masked frame falls back cleanly without NaN
    full_mask = torch.ones_like(mask)
    safe = match_color_unmasked(gen, src, full_mask, strength=1.0)
    assert torch.equal(safe, gen)


def test_stream_decode_source_video_path_and_skip_when_mask_none(
    sample_mp4: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import stream_decode as sd

    decoded_rgb = (0.85, 0.15, 0.15)
    vae, _ = _make_fake_sol_vae(decoded_rgb, block_frames=(6,))
    z_vid = torch.zeros((1, 24, 2, 4, 4), dtype=torch.float32)  # 64x64, 6 frames

    # With mask=None, FfmpegFrameReader must never be spawned.
    spawned = []
    real_reader = sd.FfmpegFrameReader

    def _spy_reader(*args, **kwargs):
        r = real_reader(*args, **kwargs)
        spawned.append(r)
        return r

    monkeypatch.setattr(sd, "FfmpegFrameReader", _spy_reader)
    out_bypass = tmp_path / "bypass_path.mp4"
    stream_decode_composite_save(
        vae=vae,
        samples={"samples": z_vid},
        out_path=str(out_bypass),
        fps=24.0,
        codec="h264-8bit",
        crf=12,
        mask=None,
        source_video_path=str(sample_mp4),
        save_metadata=False,
    )
    assert spawned == []

    # With mask set, source_video_path streams from disk and composites cleanly.
    mask = torch.zeros((6, 64, 64), dtype=torch.float32)
    mask[:, :, :32] = 1.0  # left = decoded red, right = sample_mp4
    out_comp = tmp_path / "comp_path.mp4"
    _, written = stream_decode_composite_save(
        vae=vae,
        samples={"samples": z_vid},
        out_path=str(out_comp),
        fps=24.0,
        codec="h264-8bit",
        crf=12,
        orig_frames=6,
        mask=mask,
        source_video_path=str(sample_mp4),
        color_match=True,
        color_match_strength=1.0,
        save_metadata=False,
    )
    assert written == 6
    assert len(spawned) == 1
    assert probe_video(str(out_comp))["nb_frames"] == 6
    frames = _decode_mp4_rgb24(str(out_comp), 64, 64)
    left_mean = frames[:, 8:56, 4:24, :].mean(axis=(0, 1, 2))
    assert left_mean[0] > 0.5 and left_mean[0] > left_mean[2]
