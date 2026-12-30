"""Pure-PyTorch GPU flow-stabilized mask smoothing, multiplicative Y_low deflicker,
pull-push boundary matching, and fast guided linear-light compositing."""

from __future__ import annotations

from collections import OrderedDict
import math
import threading

import torch
import torch.nn.functional as F

_POLY_KERNEL_CACHE_MAX = 16
_POLY_KERNEL_CACHE_LOCK = threading.Lock()
_POLY_KERNEL_CACHE: OrderedDict[tuple[int, float, str], torch.Tensor] = OrderedDict()


def _clear_poly_kernel_cache() -> None:
    with _POLY_KERNEL_CACHE_LOCK:
        _POLY_KERNEL_CACHE.clear()


try:
    if __package__:
        from ._mask_cache import register_global_clear_hook
    else:
        from _mask_cache import register_global_clear_hook
    register_global_clear_hook(_clear_poly_kernel_cache)
except Exception:
    pass


def srgb_to_linear(x: torch.Tensor) -> torch.Tensor:
    """Convert sRGB tensor in [0, 1] to linear light (IEC 61966-2-1)."""
    xc = x.clamp(min=0.0)
    return torch.where(xc <= 0.04045, xc / 12.92, ((xc + 0.055) / 1.055).pow(2.4))


def linear_to_srgb(x: torch.Tensor) -> torch.Tensor:
    """Convert linear-light tensor >= 0 to sRGB (IEC 61966-2-1)."""
    xc = x.clamp(min=0.0)
    return torch.where(xc <= 0.0031308, xc * 12.92, 1.055 * xc.pow(1.0 / 2.4) - 0.055)


def blend_linear_light(
    src_nchw: torch.Tensor,
    gen_nchw: torch.Tensor,
    m_n1hw: torch.Tensor,
) -> torch.Tensor:
    """Alpha-blend src and gen in linear light, returning clamped sRGB [N, C, H, W]."""
    sl = srgb_to_linear(src_nchw.float())
    gl = srgb_to_linear(gen_nchw.float())
    m = m_n1hw.float().clamp(0.0, 1.0)
    return linear_to_srgb(sl + m * (gl - sl)).clamp(0.0, 1.0)


def box_blur_sep(x: torch.Tensor, radius: int) -> torch.Tensor:
    """Reflect-padded separable box blur on [N, C, H, W], safe on tiny tensors."""
    h, w = int(x.shape[-2]), int(x.shape[-1])
    if h <= 1 or w <= 1 or int(radius) <= 0:
        return x
    r = max(1, min(int(radius), min(h, w) - 1))
    k = 2 * r + 1
    out = F.avg_pool2d(F.pad(x, (r, r, 0, 0), mode="reflect"), (1, k), stride=1)
    return F.avg_pool2d(F.pad(out, (0, 0, r, r), mode="reflect"), (k, 1), stride=1)


def _box_rep(x: torch.Tensor, ksize: int) -> torch.Tensor:
    r = ksize // 2
    if r <= 0:
        return x
    return F.avg_pool2d(F.pad(x, (r, r, r, r), mode="replicate"), ksize, stride=1)


def scaled_guided_radius(h: int, w: int, base_r: int = 16) -> int:
    """Scale guided-filter radius proportionally to sqrt(H*W) around 928x1664."""
    return max(4, min(32, int(round(base_r * math.sqrt((h * w) / (928.0 * 1664.0))))))


def fast_guided_mask(
    src_nchw: torch.Tensor,
    m_n1hw: torch.Tensor,
    radius: int = 16,
    eps: float = 1e-3,
    sub: int = 4,
) -> torch.Tensor:
    """Edge-aware fast guided filter refining soft mask m using src luma."""
    src_f = src_nchw.float()
    m_f = m_n1hw.float().clamp(0.0, 1.0)
    luma = 0.299 * src_f[:, 0:1] + 0.587 * src_f[:, 1:2] + 0.114 * src_f[:, 2:3]
    h, w = int(luma.shape[-2]), int(luma.shape[-1])
    eff_sub = int(sub) if (sub > 1 and min(h, w) > 8) else 1
    if eff_sub > 1:
        sh, sw = max(8, h // eff_sub), max(8, w // eff_sub)
        i_s = F.interpolate(luma, size=(sh, sw), mode="area")
        p_s = F.interpolate(m_f, size=(sh, sw), mode="area")
        rs = max(1, int(radius) // eff_sub)
    else:
        i_s, p_s = luma, m_f
        rs = max(1, int(radius))

    m_i = box_blur_sep(i_s, rs)
    m_p = box_blur_sep(p_s, rs)
    cov = box_blur_sep(i_s * p_s, rs) - m_i * m_p
    var = (box_blur_sep(i_s * i_s, rs) - m_i * m_i).clamp(min=0.0)
    a = cov / (var + eps)
    b = m_p - a * m_i
    ma = box_blur_sep(a, rs)
    mb = box_blur_sep(b, rs)
    if eff_sub > 1:
        ma = F.interpolate(ma, size=(h, w), mode="bilinear", align_corners=False)
        mb = F.interpolate(mb, size=(h, w), mode="bilinear", align_corners=False)
    return (ma * luma + mb).clamp(0.0, 1.0)


def pull_push_boundary_offset(
    src_nchw: torch.Tensor,
    gen_nchw: torch.Tensor,
    m_n1hw: torch.Tensor,
    *,
    levels: int = 6,
    ring_thresh: float = 0.05,
    strength: float = 1.0,
) -> torch.Tensor:
    """Spatially varying boundary color/exposure offset interpolated from unmasked pixels via pull-push pyramid."""
    if strength <= 0.0:
        return gen_nchw
    src_f = src_nchw.float()
    gen_f = gen_nchw.float()
    m_f = m_n1hw.float().clamp(0.0, 1.0)
    h, w = int(src_f.shape[-2]), int(src_f.shape[-1])
    sh, sw = max(4, h // 4), max(4, w // 4)
    s4 = F.interpolate(src_f, size=(sh, sw), mode="area")
    g4 = F.interpolate(gen_f, size=(sh, sw), mode="area")
    m4 = F.interpolate(m_f, size=(sh, sw), mode="area")

    w0 = (m4 < ring_thresh).float()
    d0 = (s4 - g4) * w0
    ds_d = [d0]
    ds_w = [w0]
    for _ in range(max(0, int(levels) - 1)):
        if min(int(ds_d[-1].shape[-2]), int(ds_d[-1].shape[-1])) <= 4:
            break
        ds_d.append(F.avg_pool2d(ds_d[-1], kernel_size=2, stride=2, ceil_mode=True))
        ds_w.append(F.avg_pool2d(ds_w[-1], kernel_size=2, stride=2, ceil_mode=True))

    top_d, top_w = ds_d[-1], ds_w[-1]
    w_sum = top_w.sum(dim=(-2, -1), keepdim=True)
    has_bg = w_sum > 1e-5
    glob = top_d.sum(dim=(-2, -1), keepdim=True) / w_sum.clamp(min=1e-5)
    delta = torch.where(
        top_w > 1e-5,
        top_d / top_w.clamp(min=1e-5),
        torch.where(has_bg, glob, torch.zeros_like(top_d)),
    )
    for k in range(len(ds_d) - 2, -1, -1):
        wk = ds_w[k]
        up = F.interpolate(delta, size=ds_d[k].shape[-2:], mode="bilinear", align_corners=False)
        alpha = wk.clamp(0.0, 1.0)
        known = ds_d[k] / wk.clamp(min=1e-5)
        delta = alpha * known + (1.0 - alpha) * up

    delta = _box_rep(delta, 9)
    delta = F.interpolate(delta, size=(h, w), mode="bilinear", align_corners=False)
    delta = torch.where(has_bg, delta, torch.zeros_like(delta))
    return (gen_f + float(strength) * delta).clamp(0.0, 1.0)


def _gauss_kernel1d(ksize: int, sigma: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    r = ksize // 2
    x = torch.arange(-r, r + 1, device=device, dtype=dtype)
    g = torch.exp(-0.5 * (x / sigma) ** 2)
    return g / g.sum()


def _gauss_blur(x: torch.Tensor, ksize: int, sigma: float) -> torch.Tensor:
    r = ksize // 2
    g = _gauss_kernel1d(ksize, sigma, x.device, x.dtype)
    c = x.shape[1]
    kh = g.view(1, 1, 1, ksize).expand(c, 1, 1, ksize)
    kv = g.view(1, 1, ksize, 1).expand(c, 1, ksize, 1)
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="replicate"), kh, groups=c)
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="replicate"), kv, groups=c)


def _poly_kernels(poly_n: int, poly_sigma: float, device: torch.device) -> torch.Tensor:
    """Cached quadratic polynomial expansion kernels [b0, b1, a00, a11, a01] in float32."""
    key = (int(poly_n), float(poly_sigma), str(device))
    with _POLY_KERNEL_CACHE_LOCK:
        cached = _POLY_KERNEL_CACHE.get(key)
        if cached is not None:
            _POLY_KERNEL_CACHE.move_to_end(key)
            return cached
    r = poly_n // 2
    coords = torch.arange(-r, r + 1, device=device, dtype=torch.float64)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    w = torch.exp(-(xx ** 2 + yy ** 2) / (2.0 * poly_sigma ** 2))
    basis = torch.stack([torch.ones_like(xx), xx, yy, xx ** 2, yy ** 2, xx * yy], dim=-1).reshape(-1, 6)
    sw = torch.sqrt(w).reshape(-1, 1)
    pinv = torch.linalg.pinv(basis * sw) * sw.T
    k = torch.stack([pinv[1], pinv[2], pinv[3], pinv[4], 0.5 * pinv[5]], dim=0)
    k = k.reshape(5, 1, poly_n, poly_n).to(dtype=torch.float32)
    with _POLY_KERNEL_CACHE_LOCK:
        _POLY_KERNEL_CACHE[key] = k
        _POLY_KERNEL_CACHE.move_to_end(key)
        while len(_POLY_KERNEL_CACHE) > _POLY_KERNEL_CACHE_MAX:
            _POLY_KERNEL_CACHE.popitem(last=False)
    return k


def _make_base_grid(h: int, w: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    ys = torch.arange(h, device=device, dtype=dtype)
    xs = torch.arange(w, device=device, dtype=dtype)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([gx, gy], dim=-1)


def _warp_px(x: torch.Tensor, flow: torch.Tensor, base_grid: torch.Tensor) -> torch.Tensor:
    h, w = x.shape[-2:]
    coords = base_grid.unsqueeze(0) + flow.permute(0, 2, 3, 1)
    gx = 2.0 * coords[..., 0] / max(w - 1, 1) - 1.0
    gy = 2.0 * coords[..., 1] / max(h - 1, 1) - 1.0
    return F.grid_sample(
        x,
        torch.stack([gx, gy], dim=-1),
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )


def _build_pyr(x: torch.Tensor, levels: int, scale: float = 0.5) -> list[torch.Tensor]:
    pyr = [x]
    for _ in range(levels - 1):
        cur = pyr[-1]
        h, w = cur.shape[-2:]
        nh, nw = max(8, int(round(h * scale))), max(8, int(round(w * scale)))
        blurred = _gauss_blur(cur, 5, 1.0)
        pyr.append(F.interpolate(blurred, size=(nh, nw), mode="bilinear", align_corners=False))
    return pyr


def gpu_farneback_batch(
    img0: torch.Tensor,
    img1: torch.Tensor,
    levels: int = 3,
    winsize: int = 15,
    iters: int = 3,
    poly_n: int = 5,
    poly_sigma: float = 1.2,
) -> torch.Tensor:
    """Batched pure-PyTorch fp32 Farneback flow. img0/img1: [B, 1, H, W] in [0, 255]. Returns [B, 2, H, W]."""
    i0_f = img0.float()
    i1_f = img1.float()
    dev = i0_f.device
    k = _poly_kernels(poly_n, poly_sigma, dev)
    pad = poly_n // 2
    p0 = _build_pyr(i0_f, levels, 0.5)
    p1 = _build_pyr(i1_f, levels, 0.5)

    flow: torch.Tensor | None = None
    for lv in range(levels - 1, -1, -1):
        a0, a1 = p0[lv], p1[lv]
        b, _, h, w = a0.shape
        if flow is None:
            flow = torch.zeros((b, 2, h, w), device=dev, dtype=torch.float32)
        else:
            oh, ow = flow.shape[-2:]
            flow = F.interpolate(flow, size=(h, w), mode="bilinear", align_corners=False)
            flow[:, 0] *= w / ow
            flow[:, 1] *= h / oh

        c0 = F.conv2d(F.pad(a0, (pad, pad, pad, pad), mode="replicate"), k)
        c1 = F.conv2d(F.pad(a1, (pad, pad, pad, pad), mode="replicate"), k)
        b0x, b0y, r0_00, r0_11, r0_01 = c0[:, 0:1], c0[:, 1:2], c0[:, 2:3], c0[:, 3:4], c0[:, 4:5]
        grid = _make_base_grid(h, w, dev, torch.float32)

        for _ in range(iters):
            c1w = _warp_px(c1, flow, grid)
            b1x, b1y, r1_00, r1_11, r1_01 = c1w[:, 0:1], c1w[:, 1:2], c1w[:, 2:3], c1w[:, 3:4], c1w[:, 4:5]
            a00 = 0.5 * (r0_00 + r1_00)
            a11 = 0.5 * (r0_11 + r1_11)
            a01 = 0.5 * (r0_01 + r1_01)
            dbx = -0.5 * (b1x - b0x)
            dby = -0.5 * (b1y - b0y)

            fx, fy = flow[:, 0:1], flow[:, 1:2]
            dx = dbx + a00 * fx + a01 * fy
            dy = dby + a01 * fx + a11 * fy

            g11 = _box_rep(a00 * a00 + a01 * a01, winsize)
            g12 = _box_rep(a01 * (a00 + a11), winsize)
            g22 = _box_rep(a01 * a01 + a11 * a11, winsize)
            h1 = _box_rep(a00 * dx + a01 * dy, winsize)
            h2 = _box_rep(a01 * dx + a11 * dy, winsize)

            det = g11 * g22 - g12 * g12
            valid = det.abs() > 1e-4
            safe_det = torch.where(valid, det, torch.ones_like(det))
            nfx = torch.where(valid, (g22 * h1 - g12 * h2) / safe_det, fx)
            nfy = torch.where(valid, (g11 * h2 - g12 * h1) / safe_det, fy)
            flow = torch.cat([nfx, nfy], dim=1).clamp_(-64.0, 64.0)
    assert flow is not None
    return flow


class StreamingFlowWindow:
    """Bounded 5-frame (radius=2) rolling window for GPU flow mask stabilization and multiplicative Y_low deflicker."""

    def __init__(
        self,
        *,
        radius: int = 2,
        ds: int = 4,
        nb_weight: float = 0.6,
        occ_sigma_mask: float = 0.08,
        occ_sigma_ylow: float = 0.06,
        cut_thresh: float = 0.10,
        ylow_box_r: int = 4,
        ylow_gain_min: float = 0.92,
        ylow_gain_max: float = 1.08,
    ) -> None:
        self.radius = max(1, int(radius))
        self.ds = max(1, int(ds))
        self.nb_weight = float(nb_weight)
        self.occ_sigma_mask = float(occ_sigma_mask)
        self.occ_sigma_ylow = float(occ_sigma_ylow)
        self.cut_thresh = float(cut_thresh)
        self.ylow_box_r = max(1, int(ylow_box_r))
        self.ylow_gain_min = float(ylow_gain_min)
        self.ylow_gain_max = float(ylow_gain_max)

        self._gen: list[torch.Tensor | None] = []
        self._src: list[torch.Tensor | None] = []
        self._gs: list[torch.Tensor] = []
        self._gg: list[torch.Tensor] = []
        self._ms: list[torch.Tensor] = []
        self._gg_low: list[torch.Tensor] = []
        self._shot: list[int] = []
        self._last_gs: torch.Tensor | None = None
        self._cur_shot: int = 0
        self._emitted: int = 0

    def push(
        self,
        gen_hwc: torch.Tensor,
        src_hwc: torch.Tensor,
        m_hw: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        """Buffer [N, H, W, 3] gen/src and [N, H, W] mask; return ready (gen_df, src, m_stab) or None."""
        n = int(gen_hwc.shape[0])
        if n == 0:
            return None
        gen_f = gen_hwc.detach().float()
        src_f = src_hwc.detach().float()
        m_f = m_hw.detach().float().clamp(0.0, 1.0)
        h, w = int(gen_f.shape[1]), int(gen_f.shape[2])
        sh, sw = max(8, h // self.ds), max(8, w // self.ds)

        src_nchw = src_f.movedim(-1, 1)
        gen_nchw = gen_f.movedim(-1, 1)
        src_luma = 0.299 * src_nchw[:, 0:1] + 0.587 * src_nchw[:, 1:2] + 0.114 * src_nchw[:, 2:3]
        gen_luma = 0.299 * gen_nchw[:, 0:1] + 0.587 * gen_nchw[:, 1:2] + 0.114 * gen_nchw[:, 2:3]

        gs_b = F.interpolate(src_luma * 255.0, size=(sh, sw), mode="area")
        gg_01 = F.interpolate(gen_luma, size=(sh, sw), mode="area")
        gg_b = gg_01 * 255.0
        gg_low_b = box_blur_sep(gg_01, self.ylow_box_r)
        ms_b = F.interpolate(m_f.unsqueeze(1), size=(sh, sw), mode="area")

        for t in range(n):
            gs_t = gs_b[t : t + 1]
            if self._last_gs is not None and self._last_gs.shape == gs_t.shape:
                l1 = float((gs_t - self._last_gs).abs().mean().item()) / 255.0
                if l1 > self.cut_thresh:
                    self._cur_shot += 1
            self._last_gs = gs_t.clone() if n > 1 else gs_t
            self._gen.append(gen_f[t])
            self._src.append(src_f[t])
            self._gs.append(gs_t)
            self._gg.append(gg_b[t : t + 1])
            self._ms.append(ms_b[t : t + 1])
            self._gg_low.append(gg_low_b[t : t + 1])
            self._shot.append(self._cur_shot)

        ready_end = len(self._gen) - self.radius
        out: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        if ready_end > self._emitted:
            centers = list(range(self._emitted, ready_end))
            out = self._process_centers(centers)
            for ci in centers:
                self._gen[ci] = None
                self._src[ci] = None
            self._emitted = ready_end
            keep_from = max(0, self._emitted - self.radius)
            if keep_from > 0:
                self._gen = self._gen[keep_from:]
                self._src = self._src[keep_from:]
                self._gs = self._gs[keep_from:]
                self._gg = self._gg[keep_from:]
                self._ms = self._ms[keep_from:]
                self._gg_low = self._gg_low[keep_from:]
                self._shot = self._shot[keep_from:]
                self._emitted -= keep_from

        # Detach any retained un-emitted tail frames from larger batch/block storages.
        for ti in range(self._emitted, len(self._gen)):
            gt = self._gen[ti]
            if gt is not None and gt.untyped_storage().nbytes() > gt.numel() * gt.element_size():
                self._gen[ti] = gt.clone()
            st = self._src[ti]
            if st is not None and st.untyped_storage().nbytes() > st.numel() * st.element_size():
                self._src[ti] = st.clone()
        return out

    def flush(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        """Emit remaining buffered frames and reset internal state."""
        if self._emitted >= len(self._gen):
            self.clear()
            return None
        centers = list(range(self._emitted, len(self._gen)))
        out = self._process_centers(centers)
        self.clear()
        return out

    def clear(self) -> None:
        """Release all buffered tensors and reset window state."""
        self._gen.clear()
        self._src.clear()
        self._gs.clear()
        self._gg.clear()
        self._ms.clear()
        self._gg_low.clear()
        self._shot.clear()
        self._last_gs = None
        self._cur_shot = 0
        self._emitted = 0

    def _process_centers(
        self,
        centers: list[int],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        gen_c = torch.stack([self._gen[i] for i in centers], dim=0)
        src_c = torch.stack([self._src[i] for i in centers], dim=0)
        n_c, h, w, _ = gen_c.shape
        dev = gen_c.device

        gs_all = torch.cat(self._gs, dim=0)
        gg_all = torch.cat(self._gg, dim=0)
        ms_all = torch.cat(self._ms, dim=0)
        gg_low_all = torch.cat(self._gg_low, dim=0)
        sh, sw = int(gs_all.shape[-2]), int(gs_all.shape[-1])

        ms_c = ms_all[centers]
        gg_low_c = gg_low_all[centers]
        acc_m = ms_c.clone()
        wt_m = torch.ones((n_c, 1, sh, sw), device=dev, dtype=torch.float32)
        acc_y = gg_low_c.clone()
        wt_y = torch.ones((n_c, 1, sh, sw), device=dev, dtype=torch.float32)

        buf_len = len(self._gen)
        loc_c: list[int] = []
        buf_c: list[int] = []
        buf_nb: list[int] = []
        pair_w: list[float] = []
        for li, bi in enumerate(centers):
            si = self._shot[bi]
            for d in range(-self.radius, self.radius + 1):
                if d == 0:
                    continue
                nb = bi + d
                if 0 <= nb < buf_len and self._shot[nb] == si:
                    loc_c.append(li)
                    buf_c.append(bi)
                    buf_nb.append(nb)
                    pair_w.append(self.nb_weight ** abs(d))

        if loc_c:
            grid = _make_base_grid(sh, sw, dev, torch.float32)
            for p0 in range(0, len(loc_c), 64):
                p1 = min(len(loc_c), p0 + 64)
                lc_t = torch.tensor(loc_c[p0:p1], device=dev, dtype=torch.long)
                bc_s = buf_c[p0:p1]
                bn_s = buf_nb[p0:p1]
                pw_t = torch.tensor(pair_w[p0:p1], device=dev, dtype=torch.float32).view(-1, 1, 1, 1)

                s0, s1 = gs_all[bc_s], gs_all[bn_s]
                fl_s = gpu_farneback_batch(s0, s1)
                warped_m = _warp_px(ms_all[bn_s], fl_s, grid)
                w_m = pw_t.expand_as(warped_m)
                if self.occ_sigma_mask > 0.0:
                    warped_si = _warp_px(s1, fl_s, grid)
                    phot_s = (warped_si - s0).abs() / 255.0
                    w_m = w_m * torch.exp(-((phot_s / self.occ_sigma_mask) ** 2))
                acc_m.index_add_(0, lc_t, w_m * warped_m)
                wt_m.index_add_(0, lc_t, w_m)

                g0, g1 = gg_all[bc_s], gg_all[bn_s]
                fl_g = gpu_farneback_batch(g0, g1)
                warped_y = _warp_px(gg_low_all[bn_s], fl_g, grid)
                w_y = (pw_t ** 0.5).expand_as(warped_y)
                if self.occ_sigma_ylow > 0.0:
                    warped_gi = _warp_px(g1, fl_g, grid)
                    phot_g = (warped_gi - g0).abs() / 255.0
                    w_y = w_y * torch.exp(-((phot_g / self.occ_sigma_ylow) ** 2))
                acc_y.index_add_(0, lc_t, w_y * warped_y)
                wt_y.index_add_(0, lc_t, w_y)

        m_stab_s = acc_m / wt_m.clamp(min=1e-6)
        y_smooth = acc_y / wt_y.clamp(min=1e-6)
        gain_s = (y_smooth / gg_low_c.clamp(min=0.02)).clamp(self.ylow_gain_min, self.ylow_gain_max)
        black_w = ((gg_low_c - 0.01) / 0.03).clamp(0.0, 1.0)
        gain_s = 1.0 + black_w * (gain_s - 1.0)

        m_stab = F.interpolate(m_stab_s, size=(h, w), mode="bilinear", align_corners=False).squeeze(1).clamp(0.0, 1.0)
        gain = F.interpolate(gain_s, size=(h, w), mode="bilinear", align_corners=False).movedim(1, -1)
        gen_df = (gen_c * gain).clamp(0.0, 1.0)
        return gen_df, src_c, m_stab
