"""Unit tests for MiniMaxH3RefDropSchedule and schedule_ref_drop."""

from __future__ import annotations

import copy
import torch

from ref_drop_nodes import MiniMaxH3RefDropSchedule, schedule_ref_drop


def _make_cond(
    refs: list[dict] | None = None,
    *,
    start_percent: float | None = None,
    end_percent: float | None = None,
    text_source: dict | None = None,
):
    emb = torch.zeros((1, 8, 16), dtype=torch.float32)
    meta: dict = {"pooled_output": None}
    if refs is not None:
        meta["minimax_refs"] = refs
    if start_percent is not None:
        meta["start_percent"] = start_percent
    if end_percent is not None:
        meta["end_percent"] = end_percent
    if text_source is not None:
        meta["minimax_h3_text_source"] = text_source
    return [[emb, meta]]


def _sample_refs():
    return [
        {"kind": "video", "tag": "<Video 1>", "latent": torch.ones((1, 16, 4, 4, 4))},
        {"kind": "image", "tag": "<Picture 1>", "latent": torch.ones((1, 16, 1, 4, 4))},
        {"kind": "audio", "tag": "<Audio 1>", "latent": torch.ones((1, 8, 10))},
    ]


def test_disabled_or_one_passthrough():
    cond = _make_cond(_sample_refs())
    assert schedule_ref_drop(cond, drop_at_percent=0.61, enable=False) is cond
    assert schedule_ref_drop(cond, drop_at_percent=1.0, enable=True) is cond
    assert schedule_ref_drop(cond, drop_at_percent=1.2, enable=True) is cond


def test_zero_percent_drops_all_video_refs_without_duplicate():
    cond_va = _make_cond([
        {"kind": "video_audio", "tag": "<Video 1>", "latent": torch.ones((1, 16, 2, 2, 2))},
        {"kind": "image", "tag": "<Picture 1>", "latent": torch.ones((1, 16, 1, 2, 2))},
    ])
    out_keep = schedule_ref_drop(cond_va, drop_at_percent=0.0, keep_ref_images=True)
    assert len(out_keep) == 1
    assert [b["kind"] for b in out_keep[0][1]["minimax_refs"]] == ["image"]
    assert "start_percent" not in out_keep[0][1]
    assert "end_percent" not in out_keep[0][1]

    out_strip_all = schedule_ref_drop(cond_va, drop_at_percent=-0.1, keep_ref_images=False)
    assert len(out_strip_all) == 1
    assert "minimax_refs" not in out_strip_all[0][1]


def test_split_preserves_image_ref_and_does_not_mutate_input():
    refs = _sample_refs()
    cond = _make_cond(refs)
    refs_snapshot = copy.deepcopy([(b["kind"], b["tag"]) for b in cond[0][1]["minimax_refs"]])
    meta_keys_before = set(cond[0][1].keys())

    out = schedule_ref_drop(cond, drop_at_percent=0.61, keep_ref_images=True)
    assert len(out) == 2

    # High-noise entry keeps full refs
    assert out[0][1]["start_percent"] == 0.0
    assert out[0][1]["end_percent"] == 0.61
    assert [b["kind"] for b in out[0][1]["minimax_refs"]] == ["video", "image", "audio"]

    # Low-noise entry drops video ref, keeps image & audio refs
    assert out[1][1]["start_percent"] == 0.61
    assert out[1][1]["end_percent"] == 1.0
    assert [b["kind"] for b in out[1][1]["minimax_refs"]] == ["image", "audio"]

    # keep_ref_images=False drops video + image, leaves audio
    out_no_img = schedule_ref_drop(cond, drop_at_percent=0.61, keep_ref_images=False)
    assert [b["kind"] for b in out_no_img[1][1]["minimax_refs"]] == ["audio"]

    # Input was not mutated
    assert [(b["kind"], b["tag"]) for b in cond[0][1]["minimax_refs"]] == refs_snapshot
    assert set(cond[0][1].keys()) == meta_keys_before


def test_no_video_refs_passthrough():
    cond_no_refs = _make_cond(None)
    out_no_refs = schedule_ref_drop(cond_no_refs, drop_at_percent=0.61, keep_ref_images=True)
    assert len(out_no_refs) == 1
    assert "minimax_refs" not in out_no_refs[0][1]
    assert "start_percent" not in out_no_refs[0][1]

    cond_img_only = _make_cond([{"kind": "image", "tag": "<Picture 1>"}])
    out_img_only = schedule_ref_drop(cond_img_only, drop_at_percent=0.61, keep_ref_images=True)
    assert len(out_img_only) == 1
    assert [b["kind"] for b in out_img_only[0][1]["minimax_refs"]] == ["image"]
    assert "start_percent" not in out_img_only[0][1]


def test_intersects_existing_timestep_range():
    cond_mid = _make_cond(
        [{"kind": "video", "tag": "<Video 1>"}],
        start_percent=0.2,
        end_percent=0.8,
    )
    out_mid = schedule_ref_drop(cond_mid, drop_at_percent=0.61)
    assert len(out_mid) == 2
    assert (out_mid[0][1]["start_percent"], out_mid[0][1]["end_percent"]) == (0.2, 0.61)
    assert "minimax_refs" in out_mid[0][1]
    assert (out_mid[1][1]["start_percent"], out_mid[1][1]["end_percent"]) == (0.61, 0.8)
    assert "minimax_refs" not in out_mid[1][1]

    # Upstream interval entirely after drop_at_percent -> only low-noise stripped entry
    cond_late = _make_cond(
        [{"kind": "video", "tag": "<Video 1>"}],
        start_percent=0.7,
        end_percent=1.0,
    )
    out_late = schedule_ref_drop(cond_late, drop_at_percent=0.61)
    assert len(out_late) == 1
    assert (out_late[0][1]["start_percent"], out_late[0][1]["end_percent"]) == (0.7, 1.0)
    assert "minimax_refs" not in out_late[0][1]

    # Upstream interval entirely before drop_at_percent -> only high-noise full-ref entry
    cond_early = _make_cond(
        [{"kind": "video", "tag": "<Video 1>"}],
        start_percent=0.0,
        end_percent=0.4,
    )
    out_early = schedule_ref_drop(cond_early, drop_at_percent=0.61)
    assert len(out_early) == 1
    assert (out_early[0][1]["start_percent"], out_early[0][1]["end_percent"]) == (0.0, 0.4)
    assert "minimax_refs" in out_early[0][1]


def test_v2v_text_source_identity_shared():
    text_source = {"prompt": "test prompt", "video_frames": [0, 1, 2]}
    cond = _make_cond([{"kind": "video", "tag": "<Video 1>"}], text_source=text_source)
    out = schedule_ref_drop(cond, drop_at_percent=0.61)
    assert len(out) == 2
    assert out[0][1]["minimax_h3_text_source"] is text_source
    assert out[1][1]["minimax_h3_text_source"] is text_source
    assert out[0][1]["minimax_h3_text_source"] is out[1][1]["minimax_h3_text_source"]


def test_node_schema_and_execute():
    schema = MiniMaxH3RefDropSchedule.define_schema()
    assert schema.node_id == "MiniMaxH3RefDropSchedule"
    assert schema.category == "shini/minimax"
    input_ids = [inp.id for inp in schema.inputs]
    assert input_ids == ["conditioning", "enable", "drop_at_percent", "keep_ref_images"]
    defaults = {inp.id: getattr(inp, "default", None) for inp in schema.inputs}
    assert defaults["enable"] is True
    assert defaults["drop_at_percent"] == 0.61
    assert defaults["keep_ref_images"] is True

    cond = _make_cond(_sample_refs())
    res = MiniMaxH3RefDropSchedule.execute(
        conditioning=cond,
        enable=True,
        drop_at_percent=0.61,
        keep_ref_images=True,
    )
    out = res[0]
    assert len(out) == 2
    assert [b["kind"] for b in out[1][1]["minimax_refs"]] == ["image", "audio"]
