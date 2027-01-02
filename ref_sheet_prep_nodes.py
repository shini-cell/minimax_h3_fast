"""Zero-shot <Picture 1> reference sheet preprocessor for MiniMax H3."""

from __future__ import annotations

import logging
import os

import cv2
import numpy as np
import torch
from comfy_api.latest import io

logger = logging.getLogger(__name__)

_NEUTRAL_GREY = 128
_SOLID_WHITE_MIN = 230.0
_SOLID_BLACK_MAX = 25.0
_BORDER_STD_MAX = 18.0
_FACE_CASCADES_CACHE: list[tuple[cv2.CascadeClassifier, bool]] | None = None
_FACE_CASCADE_WARNED = False


def _load_face_cascades() -> list[tuple[cv2.CascadeClassifier, bool]]:
    """Lazily load bundled OpenCV Haar face cascades (no model downloads required)."""
    global _FACE_CASCADES_CACHE, _FACE_CASCADE_WARNED
    if _FACE_CASCADES_CACHE is not None:
        return _FACE_CASCADES_CACHE

    cascades: list[tuple[cv2.CascadeClassifier, bool]] = []
    base = getattr(getattr(cv2, "data", None), "haarcascades", None)
    if base and os.path.isdir(base):
        for fname, is_profile in (
            ("haarcascade_frontalface_alt2.xml", False),
            ("haarcascade_profileface.xml", True),
        ):
            path = os.path.join(base, fname)
            if os.path.isfile(path):
                clf = cv2.CascadeClassifier(path)
                if not clf.empty():
                    cascades.append((clf, is_profile))

    if not cascades and not _FACE_CASCADE_WARNED:
        _FACE_CASCADE_WARNED = True
        logger.warning("RefSheetPrepFast: OpenCV Haar face cascades unavailable; mask_secondary_faces skipped.")

    _FACE_CASCADES_CACHE = cascades
    return cascades


def _border_pixels(rgb: np.ndarray) -> np.ndarray:
    """Return 1px outer border pixels [N, 3] as float32."""
    h, w = rgb.shape[:2]
    if h <= 2 or w <= 2:
        return rgb.reshape(-1, 3).astype(np.float32)
    parts = [
        rgb[0, :, :],
        rgb[-1, :, :],
        rgb[1:-1, 0, :],
        rgb[1:-1, -1, :],
    ]
    return np.concatenate(parts, axis=0).astype(np.float32)


def neutralize_solid_backdrop(rgb: np.ndarray, tolerance: int = 14) -> np.ndarray:
    """Conservative border-only flood-fill with edge guard converting solid black/white studio backdrops to #808080."""
    h, w = rgb.shape[:2]
    if h < 8 or w < 8:
        return rgb

    border = _border_pixels(rgb)
    median_col = np.median(border, axis=0)
    # Require near-white or near-black solid studio backdrop along border.
    is_white = bool(np.all(median_col >= _SOLID_WHITE_MIN))
    is_black = bool(np.all(median_col <= _SOLID_BLACK_MAX))
    if not (is_white or is_black):
        return rgb

    border_diff = np.max(np.abs(border - median_col[None, :]), axis=1)
    # At least 65% of border pixels must agree with the solid backdrop color (guards natural photos).
    if float(np.mean(border_diff <= max(tolerance, 12))) < 0.65:
        return rgb
    if float(np.std(border[border_diff <= max(tolerance * 2, 24)])) > _BORDER_STD_MAX:
        return rgb

    # Edge guard prevents flood-fill from leaking into white outfits on white studio backdrops.
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 25, 75)
    gx = cv2.Sobel(gray, cv2.CV_16S, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_16S, 0, 1, ksize=3)
    grad_mag = np.abs(gx) + np.abs(gy)
    edge_barrier = (edges > 0) | (grad_mag > max(28, tolerance * 3))
    edge_barrier = cv2.dilate(edge_barrier.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1) > 0

    color_match = np.max(np.abs(rgb.astype(np.int16) - np.round(median_col).astype(np.int16)), axis=2) <= int(tolerance)
    walkable = (color_match & (~edge_barrier)).astype(np.uint8)

    # Border-connected flood fill via connectedComponents on walkable mask.
    n_labels, labels = cv2.connectedComponents(walkable, connectivity=4)
    if n_labels <= 1:
        return rgb

    border_labels = np.unique(
        np.concatenate([labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1]])
    )
    border_labels = border_labels[border_labels > 0]
    if border_labels.size == 0:
        return rgb

    bg_mask = np.isin(labels, border_labels).astype(np.float32)
    # Include the 1px border color-matching pixels if edge_barrier touched the outer frame edge.
    bg_mask[0, :] = np.maximum(bg_mask[0, :], color_match[0, :].astype(np.float32))
    bg_mask[-1, :] = np.maximum(bg_mask[-1, :], color_match[-1, :].astype(np.float32))
    bg_mask[:, 0] = np.maximum(bg_mask[:, 0], color_match[:, 0].astype(np.float32))
    bg_mask[:, -1] = np.maximum(bg_mask[:, -1], color_match[:, -1].astype(np.float32))

    # Soft 1px feather at the backdrop boundary to avoid jagged fringes.
    alpha = cv2.GaussianBlur(bg_mask, (3, 3), 0.75)[..., None]
    out = rgb.astype(np.float32) * (1.0 - alpha) + float(_NEUTRAL_GREY) * alpha
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def auto_crop_solid_margin(rgb: np.ndarray, tolerance: int = 14, padding: int = 8) -> np.ndarray:
    """Trim dead solid border margin around the subject/sheet."""
    h, w = rgb.shape[:2]
    if h < 16 or w < 16:
        return rgb

    border = _border_pixels(rgb)
    median_col = np.round(np.median(border, axis=0)).astype(np.int16)
    border_diff = np.max(np.abs(border - median_col[None, :]), axis=1)
    # Only crop when border is predominantly solid (>=75% uniform).
    if float(np.mean(border_diff <= max(tolerance, 10))) < 0.75:
        return rgb

    diff = np.max(np.abs(rgb.astype(np.int16) - median_col[None, None, :]), axis=2)
    fg = diff > int(tolerance)
    if not np.any(fg):
        return rgb

    rows = np.any(fg, axis=1)
    cols = np.any(fg, axis=0)
    ys = np.flatnonzero(rows)
    xs = np.flatnonzero(cols)
    if ys.size == 0 or xs.size == 0:
        return rgb

    pad = max(0, int(padding))
    y0 = max(0, int(ys[0]) - pad)
    y1 = min(h, int(ys[-1]) + 1 + pad)
    x0 = max(0, int(xs[0]) - pad)
    x1 = min(w, int(xs[-1]) + 1 + pad)

    if (y1 - y0) < 16 or (x1 - x0) < 16:
        return rgb
    if y0 == 0 and y1 == h and x0 == 0 and x1 == w:
        return rgb
    return np.ascontiguousarray(rgb[y0:y1, x0:x1])


def _nms_boxes(boxes: list[tuple[int, int, int, int]], iou_thresh: float = 0.30) -> list[tuple[int, int, int, int]]:
    if len(boxes) <= 1:
        return boxes
    ranked = sorted(boxes, key=lambda b: b[2] * b[3], reverse=True)
    kept: list[tuple[int, int, int, int]] = []
    for cand in ranked:
        cx, cy, cw, ch = cand
        c_area = float(cw * ch)
        overlap = False
        for kx, ky, kw, kh in kept:
            ix0 = max(cx, kx)
            iy0 = max(cy, ky)
            ix1 = min(cx + cw, kx + kw)
            iy1 = min(cy + ch, ky + kh)
            if ix1 > ix0 and iy1 > iy0:
                inter = float((ix1 - ix0) * (iy1 - iy0))
                union = c_area + float(kw * kh) - inter
                if union > 0.0 and (inter / union) >= iou_thresh:
                    overlap = True
                    break
        if not overlap:
            kept.append(cand)
    return kept


def detect_faces_lightweight(rgb: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Detect faces (x, y, w, h) using bundled OpenCV Haar cascades (gracefully returns [] if unavailable)."""
    cascades = _load_face_cascades()
    if not cascades:
        return []
    h, w = rgb.shape[:2]
    if h < 32 or w < 32:
        return []

    max_side = max(h, w)
    scale = 1.0
    if max_side > 1200:
        scale = 1200.0 / float(max_side)
        work = cv2.resize(rgb, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
    else:
        work = rgb

    gray = cv2.cvtColor(work, cv2.COLOR_RGB2GRAY)
    gray = cv2.equalizeHist(gray)
    work_w = int(work.shape[1])
    min_dim = max(24, int(round(min(work.shape[:2]) * 0.04)))
    gray_flipped: np.ndarray | None = None

    raw_boxes: list[tuple[int, int, int, int]] = []
    for entry in cascades:
        if isinstance(entry, tuple):
            clf, is_profile = entry
        else:
            clf, is_profile = entry, False
        found = clf.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(min_dim, min_dim))
        if found is not None and len(found) > 0:
            for x, y, bw, bh in found:
                raw_boxes.append(
                    (
                        int(round(x / scale)),
                        int(round(y / scale)),
                        max(1, int(round(bw / scale))),
                        max(1, int(round(bh / scale))),
                    )
                )
        if is_profile:
            if gray_flipped is None:
                gray_flipped = cv2.flip(gray, 1)
            found_flip = clf.detectMultiScale(gray_flipped, scaleFactor=1.1, minNeighbors=5, minSize=(min_dim, min_dim))
            if found_flip is not None and len(found_flip) > 0:
                for x, y, bw, bh in found_flip:
                    mirrored_x = work_w - int(x) - int(bw)
                    raw_boxes.append(
                        (
                            max(0, int(round(mirrored_x / scale))),
                            int(round(y / scale)),
                            max(1, int(round(bw / scale))),
                            max(1, int(round(bh / scale))),
                        )
                    )

    return _nms_boxes(raw_boxes, iou_thresh=0.30)


def mask_secondary_faces_soft(
    rgb: np.ndarray,
    faces: list[tuple[int, int, int, int]] | None = None,
) -> np.ndarray:
    """Blend a soft #808080 circle over all smaller secondary faces, keeping the largest primary face intact."""
    boxes = detect_faces_lightweight(rgb) if faces is None else list(faces)
    if len(boxes) < 2:
        return rgb

    ranked = sorted(boxes, key=lambda b: b[2] * b[3], reverse=True)
    secondary = ranked[1:]

    h, w = rgb.shape[:2]
    mask = np.zeros((h, w), dtype=np.float32)
    yy, xx = np.ogrid[:h, :w]

    for fx, fy, fw, fh in secondary:
        cx = fx + fw * 0.5
        cy = fy + fh * 0.5
        r_outer = max(fw, fh) * 0.65
        r_inner = r_outer * 0.68
        if r_outer <= 1.0:
            continue
        dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        local = np.clip((r_outer - dist) / max(r_outer - r_inner, 1.0), 0.0, 1.0).astype(np.float32)
        # Smoothstep falloff for soft neutral disc
        local = local * local * (3.0 - 2.0 * local)
        mask = np.maximum(mask, local)

    if float(mask.max()) <= 0.0:
        return rgb

    alpha = mask[..., None]
    out = rgb.astype(np.float32) * (1.0 - alpha) + float(_NEUTRAL_GREY) * alpha
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def resize_long_edge(rgb: np.ndarray, target_long_edge: int) -> np.ndarray:
    """Aspect-preserving resize so max(H, W) == target_long_edge (even dims, INTER_AREA down / LANCZOS4 up)."""
    target = int(target_long_edge)
    if target <= 0:
        return rgb
    h, w = rgb.shape[:2]
    cur_long = max(h, w)
    if cur_long == target or cur_long == 0:
        return rgb
    scale = float(target) / float(cur_long)
    new_w = max(2, int(round(w * scale)) & ~1) if w < cur_long else max(2, target & ~1)
    new_h = max(2, int(round(h * scale)) & ~1) if h < cur_long else max(2, target & ~1)
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LANCZOS4
    return cv2.resize(rgb, (new_w, new_h), interpolation=interp)


def prep_ref_sheet_image(
    rgb: np.ndarray,
    *,
    neutralize_solid_bg: bool = False,
    auto_crop_margin: bool = True,
    mask_secondary_faces: bool = False,
    target_long_edge: int = 1536,
    bg_tolerance: int = 14,
    crop_padding: int = 8,
    _faces_override: list[tuple[int, int, int, int]] | None = None,
) -> np.ndarray:
    """Run selected zero-shot reference-sheet cleanup steps on an HxWx3 uint8 RGB image."""
    out = rgb
    if neutralize_solid_bg:
        out = neutralize_solid_backdrop(out, tolerance=bg_tolerance)
    if auto_crop_margin:
        out = auto_crop_solid_margin(out, tolerance=bg_tolerance, padding=crop_padding)
    if mask_secondary_faces:
        out = mask_secondary_faces_soft(out, faces=_faces_override)
    if target_long_edge and int(target_long_edge) > 0:
        out = resize_long_edge(out, int(target_long_edge))
    return out


class RefSheetPrepFast(io.ComfyNode):
    """Zero-shot <Picture 1> reference image / turnaround sheet preprocessor."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="RefSheetPrepFast",
            display_name="Ref Sheet Prep (Fast)",
            category="shini/minimax",
            description=(
                "Zero-shot <Picture 1> reference preprocessor for MiniMax H3: trims dead solid margins, "
                "optionally neutralizes solid white/black studio backdrops to #808080 mid-grey with an edge guard, "
                "masks smaller secondary faces on multi-angle sheets, and resizes to a crisp target long edge."
            ),
            search_aliases=["minimax", "ref", "reference", "picture 1", "sheet", "crop", "backdrop"],
            inputs=[
                io.Image.Input("image", tooltip="Reference image or multi-angle sheet (<Picture 1>)."),
                io.Boolean.Input(
                    "neutralize_solid_bg",
                    default=False,
                    tooltip=(
                        "Conservative border-only flood-fill with edge guard converting solid black/white studio "
                        "backdrops to #808080 mid-grey so white outfits on white backdrops aren't clipped."
                    ),
                ),
                io.Boolean.Input(
                    "auto_crop_margin",
                    default=True,
                    tooltip="Trim dead solid border margins around the subject or sheet.",
                ),
                io.Boolean.Input(
                    "mask_secondary_faces",
                    default=False,
                    tooltip="Blend a soft #808080 circle over smaller secondary faces on multi-angle turnaround sheets.",
                ),
                io.Int.Input(
                    "target_long_edge",
                    default=1536,
                    min=0,
                    max=4096,
                    step=32,
                    tooltip="Resize longest side to this many pixels using crisp Lanczos/Area resampling (0 = keep size).",
                ),
                io.Int.Input(
                    "bg_tolerance",
                    default=14,
                    min=1,
                    max=60,
                    advanced=True,
                    tooltip="Color tolerance (0-255) for solid border detection and backdrop flood-fill.",
                ),
                io.Int.Input(
                    "crop_padding",
                    default=8,
                    min=0,
                    max=128,
                    advanced=True,
                    tooltip="Pixel padding preserved around detected content when auto_crop_margin is enabled.",
                ),
            ],
            outputs=[
                io.Image.Output("image", tooltip="Prepared reference IMAGE for MiniMaxH3ReferenceToVideoFast."),
            ],
        )

    @classmethod
    def execute(
        cls,
        image: torch.Tensor,
        neutralize_solid_bg: bool = False,
        auto_crop_margin: bool = True,
        mask_secondary_faces: bool = False,
        target_long_edge: int = 1536,
        bg_tolerance: int = 14,
        crop_padding: int = 8,
    ) -> io.NodeOutput:
        img = image
        if img.ndim == 3:
            img = img.unsqueeze(0)
        if img.ndim != 4 or int(img.shape[0]) == 0:
            return io.NodeOutput(image)

        b = int(img.shape[0])
        c = int(img.shape[-1])
        if c == 0:
            return io.NodeOutput(image)
        neutral_f = float(_NEUTRAL_GREY) / 255.0
        results: list[np.ndarray] = []
        for i in range(b):
            frame_full = img[i].detach().cpu().float().clamp(0.0, 1.0).numpy()
            if c == 1:
                frame_rgb = np.repeat(frame_full, 3, axis=-1)
            elif c == 2:
                frame_rgb = np.concatenate(
                    [frame_full, np.zeros(frame_full.shape[:2] + (1,), dtype=np.float32)],
                    axis=-1,
                )
            elif c > 3:
                rgb_f = frame_full[:, :, :3]
                alpha_f = frame_full[:, :, 3:4]
                frame_rgb = rgb_f * alpha_f + neutral_f * (1.0 - alpha_f)
            else:
                frame_rgb = frame_full[:, :, :3]
            rgb_u8 = np.clip(np.round(frame_rgb * 255.0), 0, 255).astype(np.uint8)
            prepped = prep_ref_sheet_image(
                rgb_u8,
                neutralize_solid_bg=neutralize_solid_bg,
                auto_crop_margin=auto_crop_margin,
                mask_secondary_faces=mask_secondary_faces,
                target_long_edge=target_long_edge,
                bg_tolerance=bg_tolerance,
                crop_padding=crop_padding,
            )
            results.append(prepped)

        # If a multi-image batch produced differing dimensions after auto-crop, match the first frame's HxW.
        th, tw = results[0].shape[:2]
        normalized: list[np.ndarray] = []
        for r in results:
            rh, rw = r.shape[:2]
            if (rh, rw) == (th, tw):
                normalized.append(r)
            else:
                interp = cv2.INTER_LANCZOS4 if (th > rh or tw > rw) else cv2.INTER_AREA
                normalized.append(cv2.resize(r, (tw, th), interpolation=interp))
        stacked = np.stack(normalized, axis=0).astype(np.float32) / 255.0
        out_t = torch.from_numpy(stacked).to(device=image.device, dtype=image.dtype)
        if c > 3:
            alpha = torch.ones((b, th, tw, c - 3), device=out_t.device, dtype=out_t.dtype)
            out_t = torch.cat([out_t, alpha], dim=-1)
        return io.NodeOutput(out_t)
