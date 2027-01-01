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
    vit16_seam_lift_torch,
    vit_seam_lift_v2_torch,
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
            self.fp16_seen: list[bool] = []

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
            self.fp16_seen.append(getattr(torch.backends.cuda.matmul, "allow_fp16_accumulation", False))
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
        gen = iter_vae_decode_blocks(vae, torch.zeros((1, 24, 12, 2, 2)), decode_fp16_accum=True)
        next(gen)
        assert matmul.allow_fp16_accumulation is True
        gen.close()
        assert (fsm.tiling, fsm.tile_size) == (True, 256)
        assert matmul.allow_fp16_accumulation is False
    finally:
        matmul.allow_fp16_accumulation = prev


def test_stream_decode_schema_decode_options():
    schema = MiniMaxH3StreamDecodeSave.define_schema()
    inputs = {inp.id: inp for inp in schema.inputs}
    assert "decode_tiling" not in inputs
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
        decode_fp16_accum=False,
    )
    assert "decode_tiling" not in captured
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
        color_match=False,
        anti_brick=False,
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


def test_vit16_seam_lift_reduces_16px_step_and_preserves_shape():
    # Smooth gradient + 0.02 step at every 16px boundary
    x = torch.linspace(0.2, 0.8, 64).view(1, 1, 64, 1).expand(2, 64, 64, 3).clone()
    for b in range(16, 64, 16):
        x[:, :, b:, :] += 0.02
        x[:, b:, :, :] += 0.02
    x = x.clamp(0.0, 1.0)

    def _seam_ratio(t: torch.Tensor) -> float:
        dx = (t[:, :, 1:, :] - t[:, :, :-1, :]).abs()
        mask = torch.zeros(dx.shape[2], dtype=torch.bool)
        mask[torch.arange(15, dx.shape[2], 16)] = True
        return float(dx[:, :, mask, :].mean() / dx[:, :, ~mask, :].mean())

    before = _seam_ratio(x)
    out = vit16_seam_lift_torch(x)
    after = _seam_ratio(out)
    assert out.shape == x.shape and out.dtype == x.dtype
    assert torch.isfinite(out).all() and out.min() >= 0.0 and out.max() <= 1.0
    assert after < before * 0.6, f"Expected seam drop: before={before:.3f}, after={after:.3f}"

    # Small tensor is a no-op
    tiny = torch.rand(1, 16, 16, 3)
    assert vit16_seam_lift_torch(tiny) is tiny


def test_stream_decode_v3_defaults_and_visibility():
    schema = MiniMaxH3StreamDecodeSave.define_schema()
    inputs = {inp.id: inp for inp in schema.inputs}

    assert inputs["color_match"].default is True
    assert inputs["anti_brick"].default is True
    assert inputs["decode_fp16_accum"].default is True

    visible = {
        "samples", "vae", "fps", "filename_prefix", "save_output",
        "source_video", "mask", "audio", "source_video_path", "mask_path",
    }
    assert {k for k, v in inputs.items() if not getattr(v, "advanced", False)} == visible
    assert all(getattr(inputs[k], "advanced", False) is True for k in inputs if k not in visible)


def test_stream_decode_missing_mask_path_raises_or_falls_back(tmp_path: Path):
    z_vid = torch.zeros((1, 24, 2, 4, 4), dtype=torch.float32)
    vae, _ = _make_fake_sol_vae((0.7, 0.7, 0.7), block_frames=(4,))
    src = torch.zeros((4, 64, 64, 3), dtype=torch.float32)
    missing = str(tmp_path / "gone.rmk")

    with pytest.raises(FileNotFoundError, match="Re-run MaskPrepFast"):
        stream_decode_composite_save(
            vae=vae,
            samples={"samples": z_vid},
            out_path=str(tmp_path / "fail.mp4"),
            fps=24.0,
            codec="h264-8bit",
            orig_frames=4,
            source_video=src,
            mask=None,
            mask_path=missing,
            save_metadata=False,
        )

    mask = torch.ones((4, 64, 64), dtype=torch.float32)
    out_ok = tmp_path / "fallback.mp4"
    _, written = stream_decode_composite_save(
        vae=vae,
        samples={"samples": z_vid},
        out_path=str(out_ok),
        fps=24.0,
        codec="h264-8bit",
        orig_frames=4,
        source_video=src,
        mask=mask,
        mask_path=missing,
        save_metadata=False,
        color_match=False,
    )
    assert written == 4
    assert out_ok.is_file()


def test_pipe_writer_interrupt_on_full_queue_and_abort(monkeypatch: pytest.MonkeyPatch):
    import threading
    import _ffmpeg
    from stream_decode import _PipeWriter

    class _FakeInterrupt(BaseException):
        pass

    gate = threading.Event()

    class _BlockingStream:
        def write(self, data):
            gate.wait(timeout=5.0)

    pw = _PipeWriter(_BlockingStream(), qsize=1)
    arr = np.zeros((2, 2), dtype=np.uint8)
    assert pw.write(arr) is True  # popped into _run, blocks in write()
    assert pw.write(arr) is True  # fills queue (maxsize=1)

    calls = 0

    def _interrupt_soon():
        nonlocal calls
        calls += 1
        if calls >= 2:
            raise _FakeInterrupt()

    monkeypatch.setattr(_ffmpeg, "check_interrupted", _interrupt_soon)
    try:
        with pytest.raises(_FakeInterrupt):
            pw.write(arr)
    finally:
        gate.set()
        pw.abort(timeout=2.0)
    assert not pw._thread.is_alive()

    # Also verify close() is interruptible while _thread is blocked draining the final frame.
    gate2 = threading.Event()

    class _BlockingStream2:
        def write(self, data):
            gate2.wait(timeout=5.0)

    pw2 = _PipeWriter(_BlockingStream2(), qsize=2)
    assert pw2.write(arr) is True  # popped into _run, blocks in write(); queue has free slot for sentinel
    close_calls = 0

    def _interrupt_on_close():
        nonlocal close_calls
        close_calls += 1
        if close_calls >= 2:
            raise _FakeInterrupt()

    monkeypatch.setattr(_ffmpeg, "check_interrupted", _interrupt_on_close)
    try:
        with pytest.raises(_FakeInterrupt):
            pw2.close()
    finally:
        gate2.set()
        pw2.abort(timeout=2.0)
    assert not pw2._thread.is_alive()


def test_first_chunk_broken_pipe_reports_ffmpeg_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import stream_decode as sd

    class _DeadStream:
        closed = False

        def write(self, data):
            raise BrokenPipeError("pipe broke")

        def close(self):
            self.closed = True

    class _DeadProc:
        def __init__(self, cmd, stdin=None, stderr=None):
            self.stdin = _DeadStream()
            if stderr is not None:
                stderr.write(b"encoder kaboom detail")
                stderr.flush()

        def poll(self):
            return 1

        def wait(self, timeout=None):
            return 1

        def kill(self):
            pass

    monkeypatch.setattr(sd.subprocess, "Popen", _DeadProc)
    vae, _ = _make_fake_sol_vae((0.5, 0.5, 0.5), block_frames=(4,))
    z_vid = torch.zeros((1, 24, 2, 4, 4), dtype=torch.float32)
    with pytest.raises(RuntimeError, match=r"ffmpeg stream encode failed.*encoder kaboom detail"):
        stream_decode_composite_save(
            vae=vae,
            samples={"samples": z_vid},
            out_path=str(tmp_path / "boom.mp4"),
            fps=24.0,
            codec="h264-8bit",
            orig_frames=4,
            save_metadata=False,
        )


def test_composite_does_not_mutate_cached_mask(tmp_path: Path):
    vae, _ = _make_fake_sol_vae((0.5, 0.5, 0.5), block_frames=(4,))
    z_vid = torch.zeros((1, 24, 2, 4, 4), dtype=torch.float32)
    src = torch.zeros((4, 64, 64, 3), dtype=torch.float32)
    mask = torch.full((4, 64, 64), 0.5, dtype=torch.float32)
    mask[0, 0, 0] = -0.2
    mask[0, 0, 1] = 1.5
    snapshot = mask.clone()
    out = tmp_path / "nomut.mp4"
    stream_decode_composite_save(
        vae=vae,
        samples={"samples": z_vid},
        out_path=str(out),
        fps=24.0,
        codec="h264-8bit",
        orig_frames=4,
        source_video=src,
        mask=mask,
        save_metadata=False,
        color_match=False,
        anti_brick=False,
    )
    assert torch.equal(mask, snapshot)


def test_vit16_seam_lift_unaligned_and_sidecar_png_failure_keeps_mp4(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import stream_decode as sd

    for size in (34, 35, 38):
        out = vit16_seam_lift_torch(torch.zeros((1, size, size, 3), dtype=torch.float32))
        assert out.shape == (1, size, size, 3)

    def _fail_png(*args, **kwargs):
        raise OSError("disk full on png")

    monkeypatch.setattr(sd, "write_metadata_png", _fail_png)
    vae, _ = _make_fake_sol_vae((0.5, 0.5, 0.5), block_frames=(4,))
    z_vid = torch.zeros((1, 24, 2, 4, 4), dtype=torch.float32)
    out_mp4 = tmp_path / "kept.mp4"
    stream_decode_composite_save(
        vae=vae,
        samples={"samples": z_vid},
        out_path=str(out_mp4),
        fps=24.0,
        codec="h264-8bit",
        orig_frames=4,
        prompt={"1": {}},
        save_metadata=True,
        anti_brick=False,
    )
    assert out_mp4.is_file()


def test_stream_decode_encodes_audio_at_most_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import _ffmpeg

    calls = {"n": 0}
    real_enc = _ffmpeg._encode_audio_f32le

    def _spy_enc(audio):
        calls["n"] += 1
        return real_enc(audio)

    monkeypatch.setattr(_ffmpeg, "_encode_audio_f32le", _spy_enc)
    vae, _ = _make_fake_sol_vae((0.5, 0.5, 0.5), block_frames=(4,))
    z_vid = torch.zeros((1, 24, 2, 4, 4), dtype=torch.float32)
    audio = {"waveform": torch.zeros((1, 2, 8000), dtype=torch.float32), "sample_rate": 44100}
    out_mp4 = tmp_path / "audio_once.mp4"
    stream_decode_composite_save(
        vae=vae,
        samples={"samples": z_vid},
        out_path=str(out_mp4),
        fps=24.0,
        codec="h264-8bit",
        orig_frames=4,
        audio=audio,
        save_metadata=False,
        anti_brick=False,
    )
    assert out_mp4.is_file()
    assert calls["n"] == 1


def test_local_ring_color_match_and_ema_smoothing():
    from stream_decode import match_color_unmasked

    # Far background is dark blue (0.05); ring right around the mask is bright warm skin (0.8, 0.6, 0.5).
    src = torch.full((2, 64, 64, 3), 0.05, dtype=torch.float32)
    src[:, 16:48, 16:48, 0] = 0.80
    src[:, 16:48, 16:48, 1] = 0.60
    src[:, 16:48, 16:48, 2] = 0.50
    # Add tiny local variation so std > 1e-4
    noise = torch.linspace(-0.02, 0.02, 32).view(1, 1, 32, 1)
    src[:, 16:48, 16:48, :] += noise

    # Generated block is shifted -0.20 in luminance inside & around the mask.
    gen = (src - 0.20).clamp(0.0, 1.0)
    mask = torch.zeros((2, 64, 64), dtype=torch.float32)
    mask[:, 24:40, 24:40] = 1.0

    # Global mixes dark background (0.05) + warm skin; local_ring uses ONLY the warm ring!
    glob = match_color_unmasked(gen, src, mask, strength=1.0, local_ring=False)
    ema: dict[str, torch.Tensor] = {}
    loc = match_color_unmasked(gen, src, mask, strength=1.0, local_ring=True, ring_radius=8, ema_state=ema)
    assert "scale" in ema and "bias" in ema
    err_glob = float((glob[:, 24:40, 24:40] - src[:, 24:40, 24:40]).abs().mean())
    err_loc = float((loc[:, 24:40, 24:40] - src[:, 24:40, 24:40]).abs().mean())
    assert err_loc < 0.02
    assert err_loc < err_glob


def test_blend_2band_laplacian_identity_and_tight_hf():
    from stream_decode import blend_2band_laplacian

    src = torch.zeros((1, 64, 64, 3), dtype=torch.float32)
    src[:, :, 32:, :] = 1.0  # sharp high-freq edge in src
    blk = torch.full((1, 64, 64, 3), 0.3, dtype=torch.float32)

    m_zero = torch.zeros((1, 64, 64), dtype=torch.float32)
    m_one = torch.ones((1, 64, 64), dtype=torch.float32)
    assert torch.allclose(blend_2band_laplacian(src, blk, m_zero, band_radius=8), src, atol=1e-5)
    assert torch.allclose(blend_2band_laplacian(src, blk, m_one, band_radius=8), blk, atol=1e-5)

    # At m=0.7 (past midpoint), hf_sharpness=4.0 forces m_high=1.0 so blk's HF replaces src's HF cleanly.
    m_mid = torch.full((1, 64, 64), 0.7, dtype=torch.float32)
    out_2b = blend_2band_laplacian(src, blk, m_mid, band_radius=8, hf_sharpness=4.0)
    # In the ramp midpoint (0.7), high-freq jump from src should be eliminated inside out_2b.
    jump_src = float((src[0, 32, 32, 0] - src[0, 32, 31, 0]).abs())
    jump_2b = float((out_2b[0, 32, 32, 0] - out_2b[0, 32, 31, 0]).abs())
    assert jump_2b < 0.05 * jump_src


def test_stream_decode_validates_new_modes_and_runs_end_to_end(tmp_path: Path):
    vae, _ = _make_fake_sol_vae((0.7, 0.5, 0.4), block_frames=(4,))
    z_vid = torch.zeros((1, 24, 2, 4, 4), dtype=torch.float32)
    src = torch.full((4, 64, 64, 3), 0.5, dtype=torch.float32)
    mask = torch.zeros((4, 64, 64), dtype=torch.float32)
    mask[:, 16:48, 16:48] = 1.0

    with pytest.raises(ValueError, match="color_match_mode"):
        stream_decode_composite_save(vae, {"samples": z_vid}, str(tmp_path / "b1.mp4"), 24.0, color_match_mode="bad")
    with pytest.raises(ValueError, match="blend_mode"):
        stream_decode_composite_save(vae, {"samples": z_vid}, str(tmp_path / "b2.mp4"), 24.0, blend_mode="bad")

    out_mp4 = tmp_path / "upgraded.mp4"
    _, written = stream_decode_composite_save(
        vae=vae,
        samples={"samples": z_vid},
        out_path=str(out_mp4),
        fps=24.0,
        codec="h264-8bit",
        orig_frames=4,
        source_video=src,
        mask=mask,
        color_match=True,
        color_match_mode="local_ring",
        blend_mode="laplacian_2band",
        blend_band_radius=8,
        blend_hf_sharpness=4.0,
        save_metadata=False,
        anti_brick=False,
    )
    assert written == 4 and out_mp4.is_file()


def test_flow_composite_color_and_box_blur_tiny():
    from _flow_composite import (
        blend_linear_light,
        box_blur_sep,
        fast_guided_mask,
        linear_to_srgb,
        scaled_guided_radius,
        srgb_to_linear,
    )

    x = torch.linspace(0.0, 1.0, 256, dtype=torch.float32).view(1, 1, 16, 16).expand(1, 3, 16, 16)
    rt = linear_to_srgb(srgb_to_linear(x))
    assert torch.allclose(rt, x, atol=1e-5)

    src = torch.full((1, 3, 16, 16), 0.2, dtype=torch.float32)
    gen = torch.full((1, 3, 16, 16), 0.8, dtype=torch.float32)
    assert torch.allclose(blend_linear_light(src, gen, torch.zeros((1, 1, 16, 16))), src, atol=1e-5)
    assert torch.allclose(blend_linear_light(src, gen, torch.ones((1, 1, 16, 16))), gen, atol=1e-5)

    # Tiny tensors never crash reflect padding
    for sz in (1, 2, 3, 5):
        t = torch.rand((1, 3, sz, sz), dtype=torch.float32)
        out = box_blur_sep(t, radius=10)
        assert out.shape == t.shape and torch.isfinite(out).all()
        assert torch.equal(box_blur_sep(t, radius=0), t)

    # Fast guided mask on tiny tensor & normal tensor stays in [0, 1]
    assert scaled_guided_radius(928, 1664) == 16
    assert scaled_guided_radius(64, 64) == 4
    assert scaled_guided_radius(4000, 4000) == 32
    gm_tiny = fast_guided_mask(torch.rand(1, 3, 4, 4), torch.rand(1, 1, 4, 4), radius=8)
    assert gm_tiny.shape == (1, 1, 4, 4) and torch.isfinite(gm_tiny).all()
    gm = fast_guided_mask(torch.rand(2, 3, 64, 64), torch.rand(2, 1, 64, 64), radius=16)
    assert gm.shape == (2, 1, 64, 64) and gm.min() >= 0.0 and gm.max() <= 1.0


def test_pull_push_boundary_offset_dual_zone_and_all_masked():
    from _flow_composite import pull_push_boundary_offset

    # Dual-zone background: top half warm wall (0.8, 0.7, 0.6), bottom half cool floor (0.3, 0.3, 0.35)
    src = torch.zeros((2, 3, 128, 128), dtype=torch.float32)
    src[:, :, :64, :] = torch.tensor([0.8, 0.7, 0.6]).view(1, 3, 1, 1)
    src[:, :, 64:, :] = torch.tensor([0.3, 0.3, 0.35]).view(1, 3, 1, 1)

    # Generated frame has +0.15 drift on top half and -0.15 drift on bottom half
    gen = src.clone()
    gen[:, :, :64, :] = (gen[:, :, :64, :] + 0.15).clamp(0.0, 1.0)
    gen[:, :, 64:, :] = (gen[:, :, 64:, :] - 0.15).clamp(0.0, 1.0)

    m = torch.zeros((2, 1, 128, 128), dtype=torch.float32)
    m[:, :, 16:48, 40:88] = 1.0   # mask in wall zone
    m[:, :, 80:112, 40:88] = 1.0  # mask in floor zone

    out = pull_push_boundary_offset(src, gen, m, levels=6, ring_thresh=0.05, strength=1.0)
    assert torch.isfinite(out).all()
    top_err_before = float((gen[:, :, 24:40, 56:72] - src[:, :, 24:40, 56:72]).abs().mean())
    top_err_after = float((out[:, :, 24:40, 56:72] - src[:, :, 24:40, 56:72]).abs().mean())
    bot_err_before = float((gen[:, :, 88:104, 56:72] - src[:, :, 88:104, 56:72]).abs().mean())
    bot_err_after = float((out[:, :, 88:104, 56:72] - src[:, :, 88:104, 56:72]).abs().mean())
    assert top_err_after < top_err_before * 0.25
    assert bot_err_after < bot_err_before * 0.25

    # Strength 0.0 is a no-op
    assert torch.equal(pull_push_boundary_offset(src, gen, m, strength=0.0), gen)

    # Frame 0 = 100% masked, Frame 1 = unmasked; Frame 0 must return gen with zero NaN
    m_mix = torch.zeros((2, 1, 64, 64), dtype=torch.float32)
    m_mix[0] = 1.0
    s_mix = torch.full((2, 3, 64, 64), 0.7, dtype=torch.float32)
    g_mix = torch.full((2, 3, 64, 64), 0.3, dtype=torch.float32)
    out_mix = pull_push_boundary_offset(s_mix, g_mix, m_mix)
    assert torch.isfinite(out_mix).all()
    assert torch.allclose(out_mix[0], g_mix[0], atol=1e-6)
    assert torch.allclose(out_mix[1], s_mix[1], atol=1e-4)

    # Large close-up mask where interior top-level pyramid cells have top_w == 0 must not dip to 0.0
    s_big = torch.full((1, 3, 256, 256), 0.7, dtype=torch.float32)
    g_big = torch.full((1, 3, 256, 256), 0.4, dtype=torch.float32)  # constant +0.3 offset everywhere
    m_big = torch.ones((1, 1, 256, 256), dtype=torch.float32)
    m_big[:, :, :8, :] = 0.0
    m_big[:, :, -8:, :] = 0.0
    out_big = pull_push_boundary_offset(s_big, g_big, m_big, levels=4)
    assert torch.allclose(out_big[:, :, 96:160, 96:160], s_big[:, :, 96:160, 96:160], atol=1e-4)


def test_gpu_farneback_batch_synthetic_shift_and_flat_safe():
    from _flow_composite import gpu_farneback_batch

    # Textured 2D Gaussian blob shifted +2px in X from img0 -> img1
    ys = torch.arange(64, dtype=torch.float32)
    xs = torch.arange(64, dtype=torch.float32)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    img0 = 200.0 * torch.exp(-((xx - 30.0) ** 2 + (yy - 32.0) ** 2) / (2.0 * 7.0 ** 2))
    img1 = 200.0 * torch.exp(-((xx - 32.0) ** 2 + (yy - 32.0) ** 2) / (2.0 * 7.0 ** 2))
    fl = gpu_farneback_batch(img0.view(1, 1, 64, 64), img1.view(1, 1, 64, 64))
    assert fl.shape == (1, 2, 64, 64) and torch.isfinite(fl).all()
    dx = float(fl[0, 0, 26:38, 26:38].mean())
    dy = float(fl[0, 1, 26:38, 26:38].mean())
    assert 1.0 < dx < 3.0 and abs(dy) < 0.5

    # Flat constant frames produce finite zero flow
    flat = torch.full((2, 1, 32, 32), 128.0, dtype=torch.float32)
    fl_flat = gpu_farneback_batch(flat, flat)
    assert torch.isfinite(fl_flat).all() and float(fl_flat.abs().max()) < 1e-3


@pytest.mark.parametrize("n_frames", [1, 2, 4, 5, 12])
def test_streaming_flow_window_exact_frame_counts(n_frames: int):
    from _flow_composite import StreamingFlowWindow

    win = StreamingFlowWindow(radius=2, ds=4)
    gen = torch.rand((n_frames, 64, 64, 3), dtype=torch.float32)
    src = torch.rand((n_frames, 64, 64, 3), dtype=torch.float32)
    m = torch.rand((n_frames, 64, 64), dtype=torch.float32)

    out_gen, out_src, out_m = [], [], []
    for i in range(0, n_frames, 4):
        res = win.push(gen[i : i + 4], src[i : i + 4], m[i : i + 4])
        if res is not None:
            out_gen.append(res[0])
            out_src.append(res[1])
            out_m.append(res[2])
    tail = win.flush()
    if tail is not None:
        out_gen.append(tail[0])
        out_src.append(tail[1])
        out_m.append(tail[2])

    g_all = torch.cat(out_gen, dim=0)
    s_all = torch.cat(out_src, dim=0)
    m_all = torch.cat(out_m, dim=0)
    assert g_all.shape == (n_frames, 64, 64, 3)
    assert s_all.shape == (n_frames, 64, 64, 3)
    assert m_all.shape == (n_frames, 64, 64)
    assert torch.allclose(s_all, src, atol=1e-6)
    assert torch.isfinite(g_all).all() and torch.isfinite(m_all).all()
    assert win.flush() is None

    # Streaming in 4-frame chunks matches single full-clip push + flush
    win_batch = StreamingFlowWindow(radius=2, ds=4)
    b_res = [x for x in (win_batch.push(gen, src, m), win_batch.flush()) if x is not None]
    assert torch.allclose(g_all, torch.cat([x[0] for x in b_res], dim=0), atol=1e-5)
    assert torch.allclose(m_all, torch.cat([x[2] for x in b_res], dim=0), atol=1e-5)


def test_streaming_flow_window_cut_isolation_and_ylow_black_and_pulse():
    from _flow_composite import StreamingFlowWindow

    # 1. Hard-cut isolation: shot A (0..3) dark src / mask=0; shot B (4..7) bright src / mask=1
    win = StreamingFlowWindow(radius=2, ds=4, cut_thresh=0.10)
    src = torch.zeros((8, 64, 64, 3), dtype=torch.float32)
    src[:4] = 0.05
    src[4:] = 0.90
    m = torch.zeros((8, 64, 64), dtype=torch.float32)
    m[4:] = 1.0
    gen = src.clone()

    parts_m = []
    for i in range(0, 8, 4):
        res = win.push(gen[i : i + 4], src[i : i + 4], m[i : i + 4])
        if res is not None:
            parts_m.append(res[2])
    tail = win.flush()
    if tail is not None:
        parts_m.append(tail[2])
    m_out = torch.cat(parts_m, dim=0)
    assert float(m_out[:4].max()) < 1e-4
    assert float(m_out[4:].min()) > 1.0 - 1e-4

    # 2. Pure black stays 0.0, near-black 0.01 not lifted, exposure pulse on frame 2 is damped
    win2 = StreamingFlowWindow(radius=2, ds=4)
    src2 = torch.full((5, 64, 64, 3), 0.5, dtype=torch.float32)
    m2 = torch.ones((5, 64, 64), dtype=torch.float32)
    gen_blk = torch.zeros((5, 64, 64, 3), dtype=torch.float32)
    gen_blk[2] = 0.01  # below black ramp start
    res_blk = win2.push(gen_blk, src2, m2)
    tail_blk = win2.flush()
    gb = torch.cat([x[0] for x in (res_blk, tail_blk) if x is not None], dim=0)
    assert float(gb[0].abs().max()) == 0.0
    assert torch.allclose(gb[2], gen_blk[2], atol=1e-6)

    win3 = StreamingFlowWindow(radius=2, ds=4)
    gen_pulse = torch.full((5, 64, 64, 3), 0.50, dtype=torch.float32)
    gen_pulse[2] = 0.54  # +0.04 single-frame exposure flicker within occ_sigma_ylow=0.06
    res_p = win3.push(gen_pulse, src2, m2)
    tail_p = win3.flush()
    gp = torch.cat([x[0] for x in (res_p, tail_p) if x is not None], dim=0)
    assert float(gp[2].mean()) < float(gen_pulse[2].mean()) - 0.02
    assert float(gp[2].mean()) >= 0.50


def test_stream_decode_flow_guided_and_pull_push_integration(tmp_path: Path):
    schema = MiniMaxH3StreamDecodeSave.define_schema()
    inputs = {inp.id: inp for inp in schema.inputs}
    assert "pull_push" in inputs["color_match_mode"].options
    assert "flow_guided_linear_light" in inputs["blend_mode"].options

    # Multi-block decode (17 + 5 = 22f), trimmed to orig_frames=19
    vae, _ = _make_fake_sol_vae((0.8, 0.2, 0.2), block_frames=(17, 5))
    z_vid = torch.zeros((1, 24, 7, 4, 4), dtype=torch.float32)
    src = torch.full((22, 64, 64, 3), 0.2, dtype=torch.float32)
    mask = torch.zeros((22, 64, 64), dtype=torch.float32)
    mask[:, :, :32] = 1.0

    out_fg = tmp_path / "flow_guided_pp.mp4"
    _, written_fg = stream_decode_composite_save(
        vae=vae,
        samples={"samples": z_vid},
        out_path=str(out_fg),
        fps=24.0,
        codec="h264-8bit",
        orig_frames=19,
        source_video=src,
        mask=mask,
        color_match=True,
        color_match_mode="pull_push",
        blend_mode="flow_guided_linear_light",
        save_metadata=False,
        anti_brick=False,
    )
    assert written_fg == 19
    assert probe_video(str(out_fg))["nb_frames"] == 19

    # 1-frame edge case with flow_guided_linear_light + pull_push
    vae_1f, _ = _make_fake_sol_vae((0.7, 0.3, 0.3), block_frames=(1,))
    out_1f = tmp_path / "flow_1f.mp4"
    _, written_1f = stream_decode_composite_save(
        vae=vae_1f,
        samples={"samples": torch.zeros((1, 24, 1, 4, 4), dtype=torch.float32)},
        out_path=str(out_1f),
        fps=24.0,
        codec="h264-8bit",
        orig_frames=1,
        source_video=src[:1],
        mask=mask[:1],
        color_match=True,
        color_match_mode="pull_push",
        blend_mode="flow_guided_linear_light",
        save_metadata=False,
        anti_brick=False,
    )
    assert written_1f == 1
    assert probe_video(str(out_1f))["nb_frames"] == 1

    # do_composite=False fallback (mask=None) with flow_guided_linear_light
    out_nc = tmp_path / "flow_nocomp.mp4"
    _, written_nc = stream_decode_composite_save(
        vae=vae,
        samples={"samples": z_vid},
        out_path=str(out_nc),
        fps=24.0,
        codec="h264-8bit",
        orig_frames=6,
        source_video=src,
        mask=None,
        color_match_mode="pull_push",
        blend_mode="flow_guided_linear_light",
        save_metadata=False,
        anti_brick=False,
    )
    assert written_nc == 6
    assert probe_video(str(out_nc))["nb_frames"] == 6

    # blend_mode="linear" + color_match_mode="pull_push"
    out_lin = tmp_path / "linear_pp.mp4"
    _, written_lin = stream_decode_composite_save(
        vae=vae,
        samples={"samples": z_vid},
        out_path=str(out_lin),
        fps=24.0,
        codec="h264-8bit",
        orig_frames=6,
        source_video=src,
        mask=mask,
        color_match=True,
        color_match_mode="pull_push",
        blend_mode="linear",
        save_metadata=False,
        anti_brick=False,
    )
    assert written_lin == 6
    assert probe_video(str(out_lin))["nb_frames"] == 6

    # blend_mode="flow_guided_linear_light" paired with local_ring and global
    for cm in ("local_ring", "global"):
        out_cm = tmp_path / f"flow_{cm}.mp4"
        _, written_cm = stream_decode_composite_save(
            vae=vae,
            samples={"samples": z_vid},
            out_path=str(out_cm),
            fps=24.0,
            codec="h264-8bit",
            orig_frames=6,
            source_video=src,
            mask=mask,
            color_match=True,
            color_match_mode=cm,
            blend_mode="flow_guided_linear_light",
            save_metadata=False,
            anti_brick=False,
        )
        assert written_cm == 6
        assert probe_video(str(out_cm))["nb_frames"] == 6


def test_stream_decode_closes_block_iter_early_and_on_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import stream_decode as sd

    events: list[str] = []

    def _fake_iter(vae, latent, *, decode_fp16_accum=True):
        try:
            events.append("yield_1")
            yield torch.full((4, 32, 32, 3), 0.5, dtype=torch.float32)
            events.append("yield_2")
            yield torch.full((4, 32, 32, 3), 0.5, dtype=torch.float32)
            events.append("exhausted")
        finally:
            events.append("closed")

    monkeypatch.setattr(sd, "iter_vae_decode_blocks", _fake_iter)
    # 1. Early orig_frames exit closes generator before wait/mux (not exhausted)
    vae = SimpleNamespace(upscale_ratio=16)
    z_vid = torch.zeros((1, 24, 2, 2, 2), dtype=torch.float32)
    out_mp4 = tmp_path / "early.mp4"
    _, written = stream_decode_composite_save(
        vae=vae,
        samples={"samples": z_vid},
        out_path=str(out_mp4),
        fps=24.0,
        codec="h264-8bit",
        orig_frames=4,
        save_metadata=False,
        anti_brick=False,
    )
    assert written == 4
    assert events == ["yield_1", "closed"]

    # 2. Exception during decode closes generator immediately
    events.clear()

    def _boom_write(*args, **kwargs):
        raise RuntimeError("pipe boom")

    monkeypatch.setattr(sd, "vit_seam_lift_v2_torch", _boom_write)
    with pytest.raises(RuntimeError, match="pipe boom"):
        stream_decode_composite_save(
            vae=vae,
            samples={"samples": z_vid},
            out_path=str(tmp_path / "err.mp4"),
            fps=24.0,
            codec="h264-8bit",
            orig_frames=8,
            save_metadata=False,
            anti_brick=True,
        )
    assert events == ["yield_1", "closed"]


def test_streaming_flow_window_drops_emitted_refs_and_detaches_slice_storage():
    from _flow_composite import StreamingFlowWindow

    win = StreamingFlowWindow(radius=2, ds=4)
    big_gen = torch.rand((17, 32, 32, 3), dtype=torch.float32)
    big_src = torch.rand((17, 32, 32, 3), dtype=torch.float32)
    m = torch.ones((17, 32, 32), dtype=torch.float32)
    frame_bytes = 32 * 32 * 3 * 4

    res = win.push(big_gen[:4], big_src[:4], m[:4])
    assert res is not None and res[0].shape[0] == 2
    # Already-emitted frames (indices < _emitted) are cleared to None
    assert all(x is None for x in win._gen[: win._emitted])
    assert all(x is None for x in win._src[: win._emitted])
    # Retained un-emitted tail frames do not pin the 17-frame big_gen/big_src storage
    for t in win._gen[win._emitted :]:
        assert t is not None and t.untyped_storage().nbytes() == frame_bytes
    for t in win._src[win._emitted :]:
        assert t is not None and t.untyped_storage().nbytes() == frame_bytes
    win.clear()


def test_poly_kernel_cache_bounded_and_clears_on_global_hook(tmp_path: Path):
    import _flow_composite as fc
    import _mask_cache

    fc._clear_poly_kernel_cache()
    try:
        for i in range(fc._POLY_KERNEL_CACHE_MAX + 4):
            fc._poly_kernels(5, 1.0 + i * 0.1, torch.device("cpu"))
        assert len(fc._POLY_KERNEL_CACHE) == fc._POLY_KERNEL_CACHE_MAX
        _mask_cache.clear_cache(None, base_dir=str(tmp_path))
        assert len(fc._POLY_KERNEL_CACHE) == 0
    finally:
        fc._clear_poly_kernel_cache()


def _luma_seam_ratios(t: torch.Tensor) -> tuple[float, float]:
    """Return (r16_all, r32) averaged over x and y axes on luma."""
    y = 0.299 * t[..., 0] + 0.587 * t[..., 1] + 0.114 * t[..., 2]

    def _axis(a: torch.Tensor) -> tuple[float, float]:
        w = a.shape[2]
        dy = (a[:, :, 1:] - a[:, :, :-1]).abs()
        int_cols = (torch.arange(1, w, device=a.device) % 16) != 0
        denom = float(dy[:, :, int_cols].mean().clamp_min(1e-6))
        r16 = float(dy[:, :, 15::16].mean()) / denom
        r32 = float(dy[:, :, 31::32].mean()) / denom
        return r16, r32

    r16_x, r32_x = _axis(y)
    r16_y, r32_y = _axis(y.transpose(1, 2))
    return 0.5 * (r16_x + r16_y), 0.5 * (r32_x + r32_y)


def _make_clean_frame(h: int = 128, w: int = 128, seed: int = 42) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    yy = torch.linspace(0.2, 0.7, h).view(1, h, 1, 1)
    xx = torch.linspace(0.15, 0.65, w).view(1, 1, w, 1)
    base = 0.5 * (yy + xx).expand(1, h, w, 3).clone()
    # Natural smooth non-grid texture + subtle noise (b16 ≈ 1.00, b32 ≈ 1.00)
    gx = torch.arange(w, dtype=torch.float32).view(1, 1, w, 1)
    gy = torch.arange(h, dtype=torch.float32).view(1, h, 1, 1)
    tex = 0.04 * torch.sin(gx * 0.27 + gy * 0.19) + 0.015 * torch.randn((1, h, w, 3), generator=g)
    return (base + tex).clamp(0.0, 1.0)


def _make_bricked_frame(h: int = 128, w: int = 128) -> torch.Tensor:
    """Synthetic frame with 16px unpatchify steps + 2px-blurred 32px DiT jumps (r32 > r16_odd)."""
    x = _make_clean_frame(h, w, seed=7)
    # 16px crisp unpatchify steps
    for b in range(16, w, 16):
        x[:, :, b:, :] += 0.014
    for b in range(16, h, 16):
        x[:, b:, :, :] += 0.014
    # 32px DiT 2x2-latent jumps blurred over 2px across the seam
    for b in range(32, w, 32):
        s = 0.044
        x[:, :, b - 1, :] += 0.25 * s
        x[:, :, b, :] += 0.75 * s
        x[:, :, b + 1 :, :] += s
    for b in range(32, h, 32):
        s = 0.044
        x[:, b - 1, :, :] += 0.25 * s
        x[:, b, :, :] += 0.75 * s
        x[:, b + 1 :, :, :] += s
    return x.clamp(0.0, 1.0)


def test_vit_seam_lift_v2_clean_frame_exact_identity():
    x = _make_clean_frame(128, 128)
    out = vit_seam_lift_v2_torch(x)
    assert out is x or torch.equal(out, x)


def test_vit_seam_lift_v2_reduces_16px_and_blurred_32px_grid():
    x = _make_bricked_frame(128, 128)
    r16_before, r32_before = _luma_seam_ratios(x)
    out_v1 = vit16_seam_lift_torch(x)
    out_v2 = vit_seam_lift_v2_torch(x)
    r16_v1, r32_v1 = _luma_seam_ratios(out_v1)
    r16_v2, r32_v2 = _luma_seam_ratios(out_v2)

    assert out_v2.shape == x.shape and out_v2.dtype == x.dtype
    assert torch.isfinite(out_v2).all() and out_v2.min() >= 0.0 and out_v2.max() <= 1.0
    assert r32_v2 < r32_v1, f"Expected v2 to beat v1 on 32px seams: before={r32_before:.3f}, v1={r32_v1:.3f}, v2={r32_v2:.3f}"
    assert r16_v2 <= r16_v1 + 0.02, f"Expected v2 to match/beat v1 on 16px seams: before={r16_before:.3f}, v1={r16_v1:.3f}, v2={r16_v2:.3f}"
    assert r16_v2 < r16_before * 0.75


def test_vit_seam_lift_v2_post_pass_a_s32_remeasure_fires():
    """When r16_odd >= r32 > deadzone before Pass A (initial s32 == 0), post-Pass-A re-measure still triggers Pass B."""
    h, w = 128, 128
    x = _make_clean_frame(h, w, seed=11)
    # Strong crisp 16px steps at odd boundaries (16, 48, 80, 112) so initial r16_odd >= r32
    for b in range(16, w, 32):
        x[:, :, b:, :] += 0.036
    for b in range(16, h, 32):
        x[:, b:, :, :] += 0.036
    # Blurred 32px DiT steps at even boundaries (32, 64, 96): 1-px jump is 0.5*s = 0.022 < 0.036
    for b in range(32, w, 32):
        s = 0.044
        x[:, :, b - 1, :] += 0.25 * s
        x[:, :, b, :] += 0.75 * s
        x[:, :, b + 1 :, :] += s
    for b in range(32, h, 32):
        s = 0.044
        x[:, b - 1, :, :] += 0.25 * s
        x[:, b, :, :] += 0.75 * s
        x[:, b + 1 :, :, :] += s
    x = x.clamp(0.0, 1.0)

    # Confirm precondition: r16_odd >= r32 > deadzone (1.08) on both axes -> initial s32 == 0
    y = 0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]
    for arr in (y, y.transpose(1, 2)):
        dy = (arr[:, :, 1:] - arr[:, :, :-1]).abs()
        int_cols = (torch.arange(1, arr.shape[2]) % 16) != 0
        denom = float(dy[:, :, int_cols].mean().clamp_min(1e-6))
        r16_odd = float(dy[:, :, 15::32].mean()) / denom
        r32 = float(dy[:, :, 31::32].mean()) / denom
        assert r16_odd >= r32 > 1.08, f"Precondition failed: r16_odd={r16_odd:.3f}, r32={r32:.3f}"

    out_pass_a_only = vit_seam_lift_v2_torch(x, passes32=0)
    out_full = vit_seam_lift_v2_torch(x)

    _, r32_a_only = _luma_seam_ratios(out_pass_a_only)
    _, r32_full = _luma_seam_ratios(out_full)
    assert r32_full < r32_a_only - 0.05, (
        f"Expected Pass B to fire post-Pass-A and reduce 32px seams: pass_a_only={r32_a_only:.3f}, full={r32_full:.3f}"
    )


def test_vit_seam_lift_v2_per_frame_isolation_in_batch():
    clean = _make_clean_frame(128, 128)
    bricked = _make_bricked_frame(128, 128)
    batch = torch.cat([clean, bricked], dim=0)

    out = vit_seam_lift_v2_torch(batch)
    assert torch.equal(out[0], batch[0]), "Clean frame in mixed batch must be bit-identical"
    r16_b, r32_b = _luma_seam_ratios(batch[1:2])
    r16_a, r32_a = _luma_seam_ratios(out[1:2])
    assert r16_a < r16_b * 0.75 and r32_a < r32_b * 0.75


def test_vit_seam_lift_v2_mask_scoping_and_empty_mask_skip():
    x = _make_bricked_frame(128, 128)
    # Left 96px masked (m=1 -> >= 256 active B16_all px), right 32px unmasked (m=0)
    mask = torch.zeros((1, 128, 128), dtype=torch.float32)
    mask[:, :, :96] = 1.0

    out = vit_seam_lift_v2_torch(x, mask=mask)
    unmasked = mask <= 0.05
    assert torch.equal(out[unmasked], x[unmasked]), "Unmasked pixels (m <= 0.05) must be bit-identical"
    # Masked interior must be de-bricked
    r16_before, r32_before = _luma_seam_ratios(x[:, :, :96, :])
    r16_after, r32_after = _luma_seam_ratios(out[:, :, :96, :])
    assert r16_after < r16_before * 0.75 and r32_after < r32_before * 0.75

    # All-zero mask returns exact input tensor (zero copy)
    zero_mask = torch.zeros_like(mask)
    out_zero = vit_seam_lift_v2_torch(x, mask=zero_mask)
    assert out_zero is x


def test_vit_seam_lift_v2_unaligned_and_tiny_dims():
    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))
    for dev in devices:
        for h, w in [(16, 16), (32, 32), (34, 35), (37, 37), (66, 70), (70, 74)]:
            x = torch.linspace(0.2, 0.8, w, device=dev).view(1, 1, w, 1).expand(2, h, w, 3).clone()
            for b in range(16, w, 16):
                x[:, :, b:, :] += 0.03
            for b in range(32, w, 32):
                x[:, :, b:, :] += 0.03
            x = x.clamp(0.0, 1.0)
            out = vit_seam_lift_v2_torch(x)
            assert out.shape == x.shape and out.dtype == x.dtype and out.device == x.device
            assert torch.isfinite(out).all() and float(out.min()) >= 0.0 and float(out.max()) <= 1.0


def test_vit_seam_lift_v2_linear_ramp_zero_bias_at_32px():
    # Pure linear horizontal ramp g*x with a small 32px step only in the top half so s32 fires,
    # while the bottom half is a pure linear ramp across b=32 and b=64 -> zero excess bias there.
    h, w = 128, 128
    xx = torch.linspace(0.1, 0.7, w, dtype=torch.float32).view(1, 1, w, 1).expand(1, h, w, 3).clone()
    x = xx.clone()
    # Inject strong 32px step ONLY in top half (rows 0..63) so s32_x > 0
    x[:, :64, 32:, :] += 0.06
    x[:, :64, 64:, :] += 0.06
    x = x.clamp(0.0, 1.0)

    out = vit_seam_lift_v2_torch(x, passes16=0, passes32=1, excess_span_32=0.05)
    # Bottom half (rows 72..120) is a pure linear ramp across b=32 and b=64 -> must be unchanged
    diff_bottom = (out[:, 72:120, :, :] - x[:, 72:120, :, :]).abs().max().item()
    assert diff_bottom < 1e-5, f"Linear ramp at 32px seam had non-zero bias: {diff_bottom}"


def test_stream_decode_anti_brick_mode_schema_and_forwarding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import stream_decode as sd

    schema = MiniMaxH3StreamDecodeSave.define_schema()
    inputs = {inp.id: inp for inp in schema.inputs}
    assert "anti_brick_mode" in inputs
    assert inputs["anti_brick_mode"].default == "v2_adaptive"
    assert getattr(inputs["anti_brick_mode"], "advanced", False) is True
    assert getattr(inputs["anti_brick_mode"], "optional", False) is True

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
        anti_brick_mode="v1",
    )
    assert captured["anti_brick_mode"] == "v1"

    vae, _ = _make_fake_sol_vae((0.5, 0.5, 0.5), block_frames=(4,))
    with pytest.raises(ValueError, match="anti_brick_mode"):
        stream_decode_composite_save(
            vae=vae,
            samples={"samples": torch.zeros((1, 24, 2, 2, 2))},
            out_path=str(tmp_path / "bad_mode.mp4"),
            fps=24.0,
            anti_brick_mode="v99",
        )


def test_stream_decode_passes_clamped_mask_to_v2_before_composite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import stream_decode as sd

    seen_masks: list[torch.Tensor | None] = []

    def _spy_v2(images: torch.Tensor, mask: torch.Tensor | None = None, **kwargs):
        seen_masks.append(None if mask is None else mask.detach().clone())
        return images

    monkeypatch.setattr(sd, "vit_seam_lift_v2_torch", _spy_v2)

    vae, _ = _make_fake_sol_vae((0.6, 0.4, 0.5), block_frames=(4,))
    z_vid = torch.zeros((1, 24, 2, 4, 4), dtype=torch.float32)  # 64x64, 4 frames
    src = torch.full((4, 64, 64, 3), 0.3, dtype=torch.float32)
    # Out-of-range mask values to verify clamping to [0, 1] before v2
    raw_mask = torch.full((4, 64, 64), 1.5, dtype=torch.float32)
    raw_mask[:, :, 32:] = -0.25

    stream_decode_composite_save(
        vae=vae,
        samples={"samples": z_vid},
        out_path=str(tmp_path / "comp_v2.mp4"),
        fps=24.0,
        codec="h264-8bit",
        orig_frames=4,
        source_video=src,
        mask=raw_mask,
        color_match=False,
        anti_brick=True,
        anti_brick_mode="v2_adaptive",
        save_metadata=False,
    )
    assert len(seen_masks) == 1
    m_passed = seen_masks[0]
    assert m_passed is not None
    assert tuple(m_passed.shape) == (4, 64, 64)
    assert float(m_passed.min()) >= 0.0 and float(m_passed.max()) <= 1.0
    assert float(m_passed[:, :, :32].mean()) == pytest.approx(1.0)
    assert float(m_passed[:, :, 32:].mean()) == pytest.approx(0.0)

    seen_masks.clear()
    stream_decode_composite_save(
        vae=vae,
        samples={"samples": z_vid},
        out_path=str(tmp_path / "raw_v2.mp4"),
        fps=24.0,
        codec="h264-8bit",
        orig_frames=4,
        source_video=None,
        mask=None,
        anti_brick=True,
        anti_brick_mode="v2_adaptive",
        save_metadata=False,
    )
    assert seen_masks == [None]
