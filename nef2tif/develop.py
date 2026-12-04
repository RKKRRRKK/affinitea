"""Editing engine for the Edit tab: Lightroom-style adjustments, live preview, JPEG export.

Pipeline (scene-linear until the tone curve, then display-encoded sRGB):

    source pixels (NEF: demosaiced camera RGB with as-shot WB and highlight headroom;
                   TIFF/JPEG: linearised RGB)
    -> white balance (raw: channel gains; others: Bradford adaptation)
    -> camera matrix / profile -> exposure -> dehaze
    -> local tone: highlights, shadows (edge-aware base layer), clarity, texture, vignette
    -> tone curve: whites, blacks, contrast, profile curve, sRGB encoding
    -> vibrance, saturation
    -> colour / luminance noise reduction, sharpening

The local adjustments use "fast guided filter" base layers computed once per image at about
900 px.  Their coefficients are upsampled to whatever is rendered: the fit-to-window proxy, a
1:1 crop, or full-resolution export strips.  That keeps all three consistent.

Every kernel is compiled with Numba, releases the GIL and works on a row range, so work is
split across a thread pool (the same approach as demosaic.py).
"""
import io
import math
import os
import struct
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
from numba import njit

from . import color, convert, demosaic, exif, look, tiffio, wb

RAW_EXTS = {".nef", ".nrw"}
TIFF_EXTS = {".tif", ".tiff"}
JPEG_EXTS = {".jpg", ".jpeg"}
EDIT_EXTS = RAW_EXTS | TIFF_EXTS | JPEG_EXTS
SOFTWARE = "Affinitea 1.1"

THREADS = os.cpu_count() or 4
BASE_SIZE = 900            # long edge of the low-res image the base layers are computed on
LUT_N = 4096               # tone LUT entries, indexed by sqrt(x / LUT_XMAX)
LUT_XMAX = 16.0            # 4 stops above white
TEXTURE_SIGMA = 0.0008     # texture scale, fraction of the long edge
CLIP_HI = 0.998            # encoded value counted as clipped white
CLIP_LO = 0.5 / 255.0

f4 = np.float32
_jit = dict(cache=True, nogil=True, fastmath=True, error_model="numpy", boundscheck=False)

_pool = None
_pool_lock = threading.Lock()


def pool():
    global _pool
    with _pool_lock:
        if _pool is None:
            _pool = ThreadPoolExecutor(THREADS, thread_name_prefix="nef2tif-edit")
        return _pool


def _par(fn, n, *args, min_rows=16):
    """Run fn(*args, a, b) over [0, n) in parallel bands.  Never call from a pool worker."""
    parts = max(1, min(THREADS * 2, n // min_rows))
    if parts == 1:
        fn(*args, 0, n)
        return
    edges = np.linspace(0, n, parts + 1).astype(np.int64)
    futs = [pool().submit(fn, *args, int(a), int(b)) for a, b in zip(edges[:-1], edges[1:]) if b > a]
    for f in futs:
        f.result()


# =========================================================================== parameters

@dataclass
class Params:
    profile: str = "camera"      # raw: camera | neutral (ignored for TIFF/JPEG)
    wb: str = "As Shot"          # As Shot | Auto | Custom | a preset name
    temp: float = 0.0            # raw: kelvin; TIFF/JPEG: relative -100..100
    tint: float = 0.0            # raw: DNG tint -150..150; TIFF/JPEG: relative -100..100
    exposure: float = 0.0        # EV
    contrast: float = 0.0
    highlights: float = 0.0
    shadows: float = 0.0
    whites: float = 0.0
    blacks: float = 0.0
    texture: float = 0.0
    clarity: float = 0.0
    dehaze: float = 0.0
    vibrance: float = 0.0
    saturation: float = 0.0
    sharp_amount: float = 0.0
    sharp_radius: float = 1.0
    sharp_detail: float = 25.0
    sharp_masking: float = 0.0
    nr_luma: float = 0.0
    nr_color: float = 0.0
    vignette: float = 0.0
    vig_mid: float = 50.0

    def copy(self, **kw):
        d = asdict(self)
        d.update(kw)
        return Params(**d)

    def key(self):
        return tuple(asdict(self).values())


PARAM_NAMES = [f.name for f in fields(Params)]


# =========================================================================== kernels

@njit(inline="always", **_jit)
def _smooth(a, b, x):
    t = (x - a) / (b - a)
    t = min(max(t, 0.0), 1.0)
    return t * t * (3.0 - 2.0 * t)


@njit(**_jit)
def _k_sample(src, lut, f, yo, xo, out, i0, i1):
    """out[i, j] = mean of lut[src] over the f x f block at (yo + i*f, xo + j*f)."""
    w = out.shape[1]
    inv = f4(1.0 / (f * f))
    for i in range(i0, i1):
        for j in range(w):
            s0 = f4(0.0)
            s1 = f4(0.0)
            s2 = f4(0.0)
            for a in range(f):
                y = yo + i * f + a
                for b in range(f):
                    x = xo + j * f + b
                    s0 += lut[src[y, x, 0]]
                    s1 += lut[src[y, x, 1]]
                    s2 += lut[src[y, x, 2]]
            out[i, j, 0] = s0 * inv
            out[i, j, 1] = s1 * inv
            out[i, j, 2] = s2 * inv


@njit(inline="always", **_jit)
def _bil(coef, ya, yc, wy, xa, xc, wx, k):
    return ((1 - wy) * ((1 - wx) * coef[ya, xa, k] + wx * coef[ya, xc, k])
            + wy * ((1 - wx) * coef[yc, xa, k] + wx * coef[yc, xc, k]))


@njit(inline="always", **_jit)
def _brow(o, i, f, fb, n):
    """Base-layer row (or column) interpolation for target pixel i: (index, next, weight)."""
    b = min(max((o + (i + 0.5) * f) / fb - 0.5, 0.0), n - 1.0)
    a = int(b)
    return a, min(a + 1, n - 1), b - a


@njit(inline="always", **_jit)
def _px1(v0, v1, v2, M, ratio, clip, protect, coef, ya, yc, wy, xa, xc, wx, gain, dh, lw):
    """White balance, highlight reconstruction, matrix + exposure, dehaze.
    Returns (r, g, b linear output space, haze)."""
    r0 = ratio[0]
    r1 = ratio[1]
    r2 = ratio[2]
    if protect:
        # Highlight reconstruction: as any channel nears its sensor clip level, blend
        # towards neutral at the brightest channel.  Keeps the headroom of unclipped
        # channels (recoverable with Highlights / Whites) and never turns pink.
        q = max(v0 / clip[0], max(v1 / clip[1], v2 / clip[2]))
        k = _smooth(0.86, 1.0, q)
        if k > 0.0:
            m = max(v0, max(v1, v2))
            v0 += (m - v0) * k
            v1 += (m - v1) * k
            v2 += (m - v2) * k
        r0 += (1.0 - r0) * k
        r1 += (1.0 - r1) * k
        r2 += (1.0 - r2) * k
    v0 *= r0
    v1 *= r1
    v2 *= r2
    o0 = M[0] * v0 + M[1] * v1 + M[2] * v2
    o1 = M[3] * v0 + M[4] * v1 + M[5] * v2
    o2 = M[6] * v0 + M[7] * v1 + M[8] * v2
    hz = 0.0
    d = dh[0]
    if d != 0.0:
        ad = _bil(coef, ya, yc, wy, xa, xc, wx, 4)
        bd = _bil(coef, ya, yc, wy, xa, xc, wx, 5)
        yl = max(lw[0] * o0 + lw[1] * o1 + lw[2] * o2, 0.0)
        hz = min(max(ad * (yl / gain) + bd, 0.0) / dh[4], 1.0)
        a = dh[1] * gain
        if d > 0.0:
            # haze model J = (I - A) / t + A on luminance; colour gets a gentler boost
            t = max(1.0 - d * 0.85 * hz, 0.2)
            yj = max((yl - a) / t + a, 0.0)
            rs = yj / max(yl, 1e-6)
            cs = math.pow(1.0 / t, 0.35)
            o0 = yj + (o0 * rs - yj) * cs
            o1 = yj + (o1 * rs - yj) * cs
            o2 = yj + (o2 * rs - yj) * cs
        else:
            t = 1.0 + d * 0.6 * (0.3 + 0.7 * hz)
            o0 = o0 * t + a * (1.0 - t)
            o1 = o1 * t + a * (1.0 - t)
            o2 = o2 * t + a * (1.0 - t)
    return o0, o1, o2, hz


@njit(inline="always", **_jit)
def _logl(o0, o1, o2, lw):
    return math.log2(max(lw[0] * o0 + lw[1] * o1 + lw[2] * o2, 1e-7) / 0.18)


@njit(inline="always", **_jit)
def _lut(lut, scale, x):
    p = math.sqrt(max(x, 0.0)) * scale
    n = lut.shape[0] - 1
    if p >= n:
        return lut[n]
    k = int(p)
    fr = p - k
    return lut[k] * (1.0 - fr) + lut[k + 1] * fr


@njit(inline="always", **_jit)
def _px2(o0, o1, o2, l, lt, coef, ya, yc, wy, xa, xc, wx, lg, vy, vx, tp, lut, lw):
    """Local tone (highlights, shadows, clarity, texture, vignette), tone LUT, vibrance,
    saturation.  Returns (e0, e1, e2 encoded, diagnostic value)."""
    hl = tp[0]; sh = tp[1]; cl = tp[2]; tx = tp[3]; vib = tp[4]; sat = tp[5]
    vig = tp[6]; mode = int(tp[9])
    l0 = l - lg
    dl = 0.0
    dg = 0.0
    if hl != 0.0 or sh != 0.0:
        base = _bil(coef, ya, yc, wy, xa, xc, wx, 0) * l0 + _bil(coef, ya, yc, wy, xa, xc, wx, 1) + lg
        dl += hl * 1.1 * _smooth(0.0, 2.6, base) + sh * 2.1 * (1.0 - _smooth(-6.5, -0.7, base))
    if cl != 0.0 or mode == 2:
        dc = l - (_bil(coef, ya, yc, wy, xa, xc, wx, 2) * l0 + _bil(coef, ya, yc, wy, xa, xc, wx, 3) + lg)
        q = (l + 0.5) * 0.4
        dl += cl * 0.7 * dc * math.exp(-q * q)
        if mode == 2:
            dg = dc
    if tx != 0.0 or mode == 1:
        dt = l - lt
        dl += tx * 0.9 * dt
        if mode == 1:
            dg = dt
    if vig != 0.0:
        r = math.sqrt(vx * vx + vy * vy) * 0.70710678
        dl += vig * 2.0 * _smooth(tp[7], 1.2, r)
    dl = min(max(dl, -4.0), 4.0)
    s = math.exp(dl * 0.69314718)
    scale = tp[8]
    e0 = _lut(lut, scale, o0 * s)
    e1 = _lut(lut, scale, o1 * s)
    e2 = _lut(lut, scale, o2 * s)
    if vib != 0.0 or sat != 0.0:
        ye = lw[0] * e0 + lw[1] * e1 + lw[2] * e2
        mx = max(e0, max(e1, e2))
        mn = min(e0, min(e1, e2))
        st = (mx - mn) / (mx + 1e-4)
        fac = 1.0 + sat
        if vib > 0.0:
            skin = 1.0
            if e0 >= e1 and e1 >= e2 and mx > mn:
                hpos = (e1 - e2) / (e0 - e2)          # 0 = red .. 1 = yellow
                skin = 1.0 - 0.6 * (1.0 - _smooth(0.0, 0.3, abs(hpos - 0.45)))
            fac *= 1.0 + vib * (1.0 - st) * (1.0 - st) * skin
        elif vib < 0.0:
            fac *= 1.0 + vib * 0.6 * (1.0 - 0.4 * st)
        e0 = ye + (e0 - ye) * fac
        e1 = ye + (e1 - ye) * fac
        e2 = ye + (e2 - ye) * fac
    return e0, e1, e2, dg


@njit(**_jit)
def _k_stage1(src, rgb, L, aux, M, ratio, clip, protect, coef, geo, dh, lw, i0, i1):
    """Stage 1 alone (when Texture needs the luminance blurred before stage 2)."""
    w = src.shape[1]
    hb = coef.shape[0]
    wbs = coef.shape[1]
    oy = geo[0]; ox = geo[1]; f = geo[2]; fb = geo[3]; gain = geo[5]
    for i in range(i0, i1):
        ya, yc, wy = _brow(oy, i, f, fb, hb)
        for j in range(w):
            xa, xc, wx = _brow(ox, j, f, fb, wbs)
            o0, o1, o2, hz = _px1(src[i, j, 0], src[i, j, 1], src[i, j, 2], M, ratio, clip, protect,
                                  coef, ya, yc, wy, xa, xc, wx, gain, dh, lw)
            rgb[i, j, 0] = o0
            rgb[i, j, 1] = o1
            rgb[i, j, 2] = o2
            L[i, j] = _logl(o0, o1, o2, lw)
            aux[i, j] = hz


@njit(**_jit)
def _k_stage2(rgb, L, Lt, out, diag, coef, geo, tp, lut, lw, i0, i1):
    """Stage 2 alone (after stage 1 and the texture blur)."""
    w = rgb.shape[1]
    hb = coef.shape[0]
    wbs = coef.shape[1]
    oy = geo[0]; ox = geo[1]; f = geo[2]; fb = geo[3]; lg = geo[4]
    hh = geo[6] * 0.5; hw = geo[7] * 0.5
    want_diag = diag.shape[0] > 1
    for i in range(i0, i1):
        ya, yc, wy = _brow(oy, i, f, fb, hb)
        vy = (oy + (i + 0.5) * f - hh) / hh
        for j in range(w):
            xa, xc, wx = _brow(ox, j, f, fb, wbs)
            vx = (ox + (j + 0.5) * f - hw) / hw
            e0, e1, e2, dg = _px2(rgb[i, j, 0], rgb[i, j, 1], rgb[i, j, 2], L[i, j], Lt[i, j], coef,
                                  ya, yc, wy, xa, xc, wx, lg, vy, vx, tp, lut, lw)
            out[i, j, 0] = e0
            out[i, j, 1] = e1
            out[i, j, 2] = e2
            if want_diag:
                diag[i, j] = dg


@njit(**_jit)
def _k_fused(src, out, aux, diag, M, ratio, clip, protect, coef, geo, dh, tp, lut, lw, i0, i1):
    """Stage 1 + stage 2 in one pass (no Texture): nothing intermediate goes to memory."""
    w = src.shape[1]
    hb = coef.shape[0]
    wbs = coef.shape[1]
    oy = geo[0]; ox = geo[1]; f = geo[2]; fb = geo[3]; lg = geo[4]; gain = geo[5]
    hh = geo[6] * 0.5; hw = geo[7] * 0.5
    want_aux = aux.shape[0] > 1
    want_diag = diag.shape[0] > 1
    for i in range(i0, i1):
        ya, yc, wy = _brow(oy, i, f, fb, hb)
        vy = (oy + (i + 0.5) * f - hh) / hh
        for j in range(w):
            xa, xc, wx = _brow(ox, j, f, fb, wbs)
            o0, o1, o2, hz = _px1(src[i, j, 0], src[i, j, 1], src[i, j, 2], M, ratio, clip, protect,
                                  coef, ya, yc, wy, xa, xc, wx, gain, dh, lw)
            l = _logl(o0, o1, o2, lw)
            vx = (ox + (j + 0.5) * f - hw) / hw
            e0, e1, e2, dg = _px2(o0, o1, o2, l, l, coef, ya, yc, wy, xa, xc, wx, lg, vy, vx, tp, lut, lw)
            out[i, j, 0] = e0
            out[i, j, 1] = e1
            out[i, j, 2] = e2
            if want_aux:
                aux[i, j] = hz
            if want_diag:
                diag[i, j] = dg


@njit(**_jit)
def _k_chroma_down(e, C, lw, py, px, i0, i1):
    """C[k] = chroma (e[..., k] - luma) averaged over 2x2 blocks aligned to even image rows/cols."""
    h, w = e.shape[0], e.shape[1]
    w2 = C.shape[2]
    for bi in range(i0, i1):
        ra = max(2 * bi - py, 0)
        rb = min(2 * bi - py + 2, h)
        for bj in range(w2):
            ca = max(2 * bj - px, 0)
            cb = min(2 * bj - px + 2, w)
            s0 = 0.0
            s1 = 0.0
            s2 = 0.0
            for i in range(ra, rb):
                for j in range(ca, cb):
                    y = lw[0] * e[i, j, 0] + lw[1] * e[i, j, 1] + lw[2] * e[i, j, 2]
                    s0 += e[i, j, 0] - y
                    s1 += e[i, j, 1] - y
                    s2 += e[i, j, 2] - y
            n = max((rb - ra) * (cb - ca), 1)
            C[0, bi, bj] = s0 / n
            C[1, bi, bj] = s1 / n
            C[2, bi, bj] = s2 / n


@njit(**_jit)
def _k_chroma_up(e, C, lw, py, px, i0, i1):
    """e = luma(e) + bilinear upsample of the half-resolution chroma C."""
    w = e.shape[1]
    h2 = C.shape[1]
    w2 = C.shape[2]
    for i in range(i0, i1):
        yb = min(max((i + py + 0.5) * 0.5 - 0.5, 0.0), h2 - 1.0)
        ya = int(yb)
        yc = min(ya + 1, h2 - 1)
        wy = yb - ya
        for j in range(w):
            xb = min(max((j + px + 0.5) * 0.5 - 0.5, 0.0), w2 - 1.0)
            xa = int(xb)
            xc = min(xa + 1, w2 - 1)
            wx = xb - xa
            y = lw[0] * e[i, j, 0] + lw[1] * e[i, j, 1] + lw[2] * e[i, j, 2]
            for k in range(3):
                c = ((1 - wy) * ((1 - wx) * C[k, ya, xa] + wx * C[k, ya, xc])
                     + wy * ((1 - wx) * C[k, yc, xa] + wx * C[k, yc, xc]))
                e[i, j, k] = y + c


@njit(**_jit)
def _k_box_h(src, dst, r, i0, i1):
    w = src.shape[1]
    for i in range(i0, i1):
        acc = 0.0
        for k in range(min(r, w - 1) + 1):
            acc += src[i, k]
        for j in range(w):
            lo = j - r
            hi = j + r
            dst[i, j] = acc / (min(hi, w - 1) - max(lo, 0) + 1)
            if hi + 1 < w:
                acc += src[i, hi + 1]
            if lo >= 0:
                acc -= src[i, lo]


@njit(**_jit)
def _k_box_v(src, dst, r, j0, j1):
    h = src.shape[0]
    n = j1 - j0
    acc = np.zeros(n, np.float64)
    for k in range(min(r, h - 1) + 1):
        for j in range(n):
            acc[j] += src[k, j0 + j]
    for i in range(h):
        lo = i - r
        hi = i + r
        inv = 1.0 / (min(hi, h - 1) - max(lo, 0) + 1)
        for j in range(n):
            dst[i, j0 + j] = acc[j] * inv
        if hi + 1 < h:
            for j in range(n):
                acc[j] += src[hi + 1, j0 + j]
        if lo >= 0:
            for j in range(n):
                acc[j] -= src[lo, j0 + j]


@njit(**_jit)
def _k_conv_h(src, dst, k, i0, i1):
    w = src.shape[1]
    R = (k.shape[0] - 1) // 2
    for i in range(i0, i1):
        row = src[i]
        out = dst[i]
        if w <= 2 * R:
            for j in range(w):
                s = f4(0.0)
                for t in range(-R, R + 1):
                    s += k[t + R] * row[min(max(j + t, 0), w - 1)]
                out[j] = s
            continue
        for j in range(R):                          # left edge (clamped)
            s = f4(0.0)
            for t in range(-R, R + 1):
                s += k[t + R] * row[max(j + t, 0)]
            out[j] = s
        for j in range(R, w - R):                   # interior: tap-outer loop vectorises
            out[j] = 0.0
        for t in range(2 * R + 1):
            kt = k[t]
            for j in range(R, w - R):
                out[j] += kt * row[j + t - R]
        for j in range(w - R, w):                   # right edge (clamped)
            s = f4(0.0)
            for t in range(-R, R + 1):
                s += k[t + R] * row[min(j + t, w - 1)]
            out[j] = s


@njit(**_jit)
def _k_conv_v(src, dst, k, i0, i1):
    h, w = src.shape
    R = (k.shape[0] - 1) // 2
    for i in range(i0, i1):
        for j in range(w):
            dst[i, j] = 0.0
        for t in range(-R, R + 1):
            y = min(max(i + t, 0), h - 1)
            kt = k[t + R]
            for j in range(w):
                dst[i, j] += kt * src[y, j]


# =========================================================================== filters

def box(a, r):
    """Mean over a (2r+1)^2 window, edges renormalised.  a: 2-D float32."""
    r = int(r)
    if r < 1:
        return a.copy()
    a = np.ascontiguousarray(a, np.float32)
    h, w = a.shape
    tmp = np.empty_like(a)
    out = np.empty_like(a)
    _par(_k_box_h, h, a, tmp, r)
    _par(_k_box_v, w, tmp, out, r, min_rows=32)
    return out


def _box_sizes(sigma, n=3):
    wi = math.sqrt(12 * sigma * sigma / n + 1)
    wl = int(math.floor(wi))
    if wl % 2 == 0:
        wl -= 1
    wu = wl + 2
    m = round((12 * sigma * sigma - n * wl * wl - 4 * n * wl - 3 * n) / (-4 * wl - 4))
    return [(wl if i < m else wu) // 2 for i in range(n)]


def gauss(a, sigma):
    """Gaussian blur of a 2-D float32 array (direct kernel when small, 3 boxes when large)."""
    a = np.ascontiguousarray(a, np.float32)
    if sigma < 0.25:
        return a.copy()
    if sigma >= 2.5:
        for r in _box_sizes(sigma):
            a = box(a, r)
        return a
    R = max(1, int(math.ceil(3 * sigma)))
    x = np.arange(-R, R + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k = (k / k.sum()).astype(np.float32)
    h = a.shape[0]
    tmp = np.empty_like(a)
    out = np.empty_like(a)
    _par(_k_conv_h, h, a, tmp, k)
    _par(_k_conv_v, h, tmp, out, k)
    return out


def guided(I, p, r, eps):
    """Guided filter coefficients (He et al.): returns (a, b) so that q = a * I + b."""
    mI = box(I, r)
    mp = mI if p is I else box(p, r)
    mIp = box(I * p, r)
    mII = mIp if p is I else box(I * I, r)
    a = (mIp - mI * mp) / (mII - mI * mI + np.float32(eps))
    b = mp - a * mI
    return box(a, r), box(b, r)


_SPACE_CACHE = {}


def space_info(space):
    """(3x3 linear sRGB -> linear `space` matrix, luminance weights of `space`)."""
    if space not in _SPACE_CACHE:
        xyz = color.rgb_to_xyz("srgb")
        w = color.SPACES[space]["white"]
        if not np.allclose(w, color.D65_XYZ):
            xyz = color.bradford(color.D65_XYZ, w) @ xyz
        m = np.linalg.inv(color.rgb_to_xyz(space)) @ xyz
        _SPACE_CACHE[space] = (m, np.ascontiguousarray(color.rgb_to_xyz(space)[1], np.float64))
    return _SPACE_CACHE[space]


def luma(e, lw=None):
    e = np.ascontiguousarray(e, np.float32)
    Y = np.empty(e.shape[:2], np.float32)
    lw = space_info("srgb")[1] if lw is None else lw
    _par(_k_split, e.shape[0], e, Y, np.empty((1, 1, 1), np.float32), lw)
    return Y


# =========================================================================== tone curve

def _smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def tone_lut(whites=0.0, blacks=0.0, contrast=0.0, base_curve=False, space="srgb"):
    """LUT_N-entry curve, linear scene value -> encoded sRGB (0..1), indexed by sqrt(x/LUT_XMAX)."""
    t = np.linspace(0.0, 1.0, LUT_N)
    x = t * t * LUT_XMAX
    e = np.power(x, 1 / 2.2)
    w, b, c = whites / 100.0, blacks / 100.0, contrast / 100.0
    if w:
        e = e * (1.0 + 0.25 * w * _smoothstep(0.45, 1.1, e))
    if b:
        e = np.maximum(e + 0.12 * b * (1.0 - _smoothstep(0.0, 0.35, e)), 0.0)
    if c:
        m = 0.18 ** (1 / 2.2)
        ec = np.clip(e, 0.0, 1.0)
        lo = m * (ec / m) ** 2
        hi = 1.0 - (1.0 - m) * ((1.0 - ec) / (1.0 - m)) ** 2
        s = np.where(ec < m, lo, hi)
        e = np.where(e < 1.0, ec + 0.65 * c * (s - ec), e)
    x = np.power(np.maximum(e, 0.0), 2.2)
    if base_curve:
        x = look.tone(x)
    return color.encode_curve(np.clip(x, 0.0, 1.0), space).astype(np.float32)


# =========================================================================== sources

def _to_srgb_linear(space):
    """3x3: linear RGB of `space` -> linear sRGB."""
    m = color.rgb_to_xyz(space)
    w = color.SPACES[space]["white"]
    if not np.allclose(w, color.D65_XYZ):
        m = color.bradford(w, color.D65_XYZ) @ m
    return np.linalg.inv(color.rgb_to_xyz("srgb")) @ m


def _space_from_icc(icc):
    if not icc:
        return "srgb"
    head = bytes(icc[:2048]) + bytes(icc[-512:])
    low = head.lower()
    if b"prophoto" in low or b"romm" in low:
        return "prophoto"
    if b"adobe rgb" in low or b"adobergb" in low or b"compatible with adobe" in low:
        return "adobe"
    return "srgb"


def _orient(a, o):
    if o == 2:
        return a[:, ::-1]
    if o == 3:
        return a[::-1, ::-1]
    if o == 4:
        return a[::-1]
    if o == 5:
        return a.transpose(1, 0, 2)
    if o == 6:
        return np.rot90(a, -1)
    if o == 7:
        return a[::-1, ::-1].transpose(1, 0, 2)
    if o == 8:
        return np.rot90(a, 1)
    return a


def _tiff_tags(path, tags):
    out = {}
    try:
        with open(path, "rb") as f:
            src = exif._Src(f)
            ifd = src.ifd(src.ifd0)
            for t in tags:
                if t in ifd:
                    out[t] = (src, ifd[t])
    except Exception:
        pass
    return out


def _read_tiff(path):
    """-> (uint16 (H, W, 3) encoded pixels, icc bytes or None, orientation)."""
    data = Path(path).read_bytes()
    arr = None
    try:
        import imagecodecs
        arr = imagecodecs.tiff_decode(data)
    except Exception:
        try:
            import tifffile
            arr = tifffile.imread(io.BytesIO(data))
        except Exception:
            from PIL import Image
            arr = np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))
    arr = np.asarray(arr)
    if arr.ndim == 4:                  # pages / samples
        arr = arr[0]
    if arr.ndim == 3 and arr.shape[0] in (3, 4) and arr.shape[-1] not in (3, 4):
        arr = np.moveaxis(arr, 0, -1)  # planar
    tags = _tiff_tags(path, (34675, 274))
    icc = None
    orient = 1
    if 34675 in tags:
        icc = tags[34675][1][2]
    if 274 in tags:
        src, (typ, _, d) = tags[274]
        try:
            orient = struct.unpack(src.bo + "H", d[:2])[0]
        except Exception:
            orient = 1
    return arr, icc, orient


def _to_u16(arr):
    arr = np.asarray(arr)
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=2)
    if arr.shape[2] == 2:                       # grey + alpha
        arr = np.repeat(arr[..., :1], 3, axis=2)
    arr = arr[..., :3]
    if arr.dtype == np.uint16:
        return np.ascontiguousarray(arr)
    if arr.dtype == np.uint8:
        return np.ascontiguousarray(arr.astype(np.uint16) * 257)
    if arr.dtype.kind == "f":
        return np.ascontiguousarray(np.round(np.clip(arr, 0, 1) * 65535).astype(np.uint16))
    if arr.dtype.kind in "iu":
        mx = np.iinfo(arr.dtype).max
        return np.ascontiguousarray(np.round(arr.astype(np.float64) / mx * 65535).astype(np.uint16))
    raise ValueError(f"unsupported pixel type {arr.dtype}")


def _rational(d, signed=False):
    if len(d) < 8:
        return None
    n, m = struct.unpack("<ii" if signed else "<II", d[:8])
    return n / m if m else None


def describe(meta):
    """Short exposure summary like Lightroom's histogram footer."""
    if not meta:
        return "", ""
    e, i0 = meta.get("exif", {}), meta.get("ifd0", {})
    parts = []
    try:
        if 0x8827 in e:
            parts.append(f"ISO {struct.unpack('<H', e[0x8827][2][:2])[0]}")
        if 0x920A in e:
            fl = _rational(e[0x920A][2])
            if fl:
                parts.append(f"{fl:g} mm")
        if 0x829D in e:
            fn = _rational(e[0x829D][2])
            if fn:
                parts.append(f"f/{fn:.1f}".replace(".0", "") if fn >= 10 else f"f/{fn:.1f}")
        if 0x829A in e:
            t = _rational(e[0x829A][2])
            if t:
                parts.append(f"1/{round(1 / t)} sec" if t < 0.5 else f"{t:g} sec")
    except Exception:
        pass
    model = ""
    if 272 in i0:
        model = i0[272][2].split(b"\0")[0].decode("ascii", "replace").strip()
    return "   ".join(parts), model


class Source:
    """A decoded image ready for editing.  Thread-safe for concurrent renders."""

    def __init__(self, path):
        self.path = Path(path)
        self.name = self.path.name
        self._lock = threading.Lock()
        self._proxies = {}
        self._prep = {}
        self._prep_last = {}
        ext = self.path.suffix.lower()
        if ext in RAW_EXTS:
            self._load_raw()
        elif ext in TIFF_EXTS:
            arr, icc, orient = _read_tiff(self.path)
            self._load_rgb(_orient(_to_u16(arr), orient), icc)
            self.meta = exif.read_metadata(self.path)
        elif ext in JPEG_EXTS:
            from PIL import Image, ImageOps
            with Image.open(self.path) as im:
                icc = im.info.get("icc_profile")
                im = ImageOps.exif_transpose(im).convert("RGB")
                self._load_rgb(_to_u16(np.asarray(im)), icc)
            self.meta = {}
        else:
            raise ValueError(f"unsupported file type: {ext}")
        self.H, self.W = self.full.shape[:2]
        self.fb = max(1, math.ceil(max(self.H, self.W) / BASE_SIZE))
        self.base = self.sample(self.fb)
        self.exposure_info, self.model = describe(self.meta)

    # ------------------------------------------------------------ loading
    def _load_raw(self):
        import rawpy
        with rawpy.imread(str(self.path)) as r:
            blk, mul, cpat, _, flip = convert.raw_params(r, "srgb", "neutral")
            gcfa, g = convert.camera_gains(r)
            gmax = float(gcfa.max())          # scale so no channel clips before the sensor does
            self.cam_xyz = np.asarray(r.rgb_xyz_matrix, np.float64)[:3]
            raw = r.raw_image_visible
            margins = convert.official_margins(r, raw.shape)
            ident = np.arange(65536, dtype=np.uint16)
            rgb = demosaic.develop(raw, blk, mul / np.float32(gmax), cpat, np.eye(3), ident, flip, pool=pool())
        my, mx = margins if flip not in (5, 6) else margins[::-1]
        if my or mx:
            rgb = rgb[my:rgb.shape[0] - my, mx:rgb.shape[1] - mx]
        self.full = np.ascontiguousarray(rgb)
        self.kind = "raw"
        self.lut_in = (np.arange(65536, dtype=np.float64) / 65535.0 * gmax).astype(np.float32)
        self.g_as = g
        self.clip = (g * 0.995).astype(np.float32)        # each channel's sensor clip level
        self.protect = True
        self.cam2srgb = {lk: color.camera_to_output(self.cam_xyz, "srgb", lk) for lk in ("camera", "neutral")}
        xyz = np.linalg.solve(self.cam_xyz, 1.0 / g)
        t, n = wb.xy_to_temp(*wb.xyz_to_xy(xyz))
        self.as_shot = (round(wb.clamp_temp(t)), round(wb.clamp_tint(n)))
        self.as_shot_exact = (t, n)
        self.meta = exif.read_metadata(self.path)

    def _load_rgb(self, u16, icc):
        self.full = u16
        self.kind = "rgb"
        self.space = _space_from_icc(icc)
        self.lut_in = color.decode_curve(np.arange(65536) / 65535.0, self.space).astype(np.float32)
        self.in_mat = _to_srgb_linear(self.space)
        self.clip = np.full(3, 1e9, np.float32)
        self.protect = False
        self.t0, self.tint0 = wb.xy_to_temp(0.3127, 0.3290)
        self.as_shot = (0, 0)

    @property
    def is_raw(self):
        return self.kind == "raw"

    def default_params(self):
        if self.is_raw:
            return Params(profile="camera", wb="As Shot", temp=self.as_shot[0], tint=self.as_shot[1],
                          sharp_amount=40, sharp_radius=1.0, sharp_detail=25, nr_color=25)
        return Params(profile="camera", wb="As Shot", temp=0, tint=0, sharp_amount=0, nr_color=0)

    # ------------------------------------------------------------ pixels
    def sample(self, f, y0=0, x0=0, h=None, w=None):
        """Linear pre-matrix pixels, f x f box-averaged.  (y0, x0) in full-res pixels."""
        h = (self.H - y0) // f if h is None else h
        w = (self.W - x0) // f if w is None else w
        out = np.empty((h, w, 3), np.float32)
        _par(_k_sample, h, self.full, self.lut_in, int(f), int(y0), int(x0), out, min_rows=2)
        return out

    def proxy(self, f):
        with self._lock:
            p = self._proxies.get(f)
        if p is None:
            p = self.sample(f)
            with self._lock:
                if len(self._proxies) >= 2:
                    self._proxies.pop(next(iter(self._proxies)))
                self._proxies[f] = p
        return p

    def pixel(self, y, x, r=2):
        """Mean linear pre-matrix value around a full-res pixel."""
        y0, y1 = max(0, int(y) - r), min(self.H, int(y) + r + 1)
        x0, x1 = max(0, int(x) - r), min(self.W, int(x) + r + 1)
        return self.lut_in[self.full[y0:y1, x0:x1]].reshape(-1, 3).mean(0)

    # ------------------------------------------------------------ white balance
    def rel_to_abs(self, st, sn):
        m0 = 1e6 / self.t0
        m = m0 - st * (1.2 if st > 0 else 1.5)
        return 1e6 / min(max(m, 20.0), 500.0), self.tint0 + sn * 1.2

    def abs_to_rel(self, t, n):
        d = 1e6 / self.t0 - 1e6 / t
        st = d / 1.2 if d > 0 else d / 1.5
        return float(np.clip(st, -100, 100)), float(np.clip((n - self.tint0) / 1.2, -100, 100))

    def wb_for_neutral(self, v):
        """(temp, tint) in slider units that make pre-matrix pixel value v neutral."""
        v = np.maximum(np.asarray(v, np.float64), 1e-6)
        if self.is_raw:
            xyz = np.linalg.solve(self.cam_xyz, v / self.g_as)
            t, n = wb.xy_to_temp(*wb.xyz_to_xy(xyz))
            return round(wb.clamp_temp(t)), round(wb.clamp_tint(n))
        xyz = color.rgb_to_xyz("srgb") @ (self.in_mat @ v)
        t, n = wb.xy_to_temp(*wb.xyz_to_xy(xyz))
        st, sn = self.abs_to_rel(t, n)
        return round(st), round(sn)

    def auto_wb(self):
        b = self.base.reshape(-1, 3).astype(np.float64)
        mx = b.max(1)
        hi = np.quantile(mx, 0.98)
        keep = (mx > np.quantile(mx, 0.05)) & (mx < hi) & (b.min(1) > 0)
        if self.protect:
            keep &= (b < self.clip * 0.9).all(1)
        sel = b[keep] if keep.sum() > 100 else b
        return self.wb_for_neutral(sel.mean(0))

    def preset_wb(self, name):
        if name == "As Shot":
            return self.as_shot
        if name == "Auto":
            return self.auto_wb()
        if self.is_raw and name in wb.PRESETS:
            return wb.PRESETS[name]
        return None

    def wb_presets(self):
        return ["As Shot", "Auto"] + (list(wb.PRESETS) if self.is_raw else []) + ["Custom"]

    # ------------------------------------------------------------ preparation
    def _matrix(self, p):
        """(3x3 pre-matrix -> linear sRGB without exposure, WB channel ratio)."""
        if self.is_raw:
            mat = self.cam2srgb["neutral" if p.profile == "neutral" else "camera"]
            if (round(p.temp), round(p.tint)) == self.as_shot:
                ratio = np.ones(3)
            else:
                xyz = wb.xy_to_xyz(*wb.temp_to_xy(wb.clamp_temp(p.temp), wb.clamp_tint(p.tint)))
                g = 1.0 / np.maximum(self.cam_xyz @ xyz, 1e-6)
                ratio = g / self.g_as
                ratio /= ratio[1]
            return mat, ratio
        ratio = np.ones(3)
        if p.temp == 0 and p.tint == 0:
            return self.in_mat, ratio
        t, n = self.rel_to_abs(p.temp, p.tint)
        src_w = wb.xy_to_xyz(*wb.temp_to_xy(wb.clamp_temp(t), n))
        dst_w = wb.xy_to_xyz(*wb.temp_to_xy(self.t0, self.tint0))
        m = color.rgb_to_xyz("srgb")
        return np.linalg.inv(m) @ color.bradford(src_w, dst_w) @ m @ self.in_mat, ratio

    def prepare(self, p, fast=False):
        """Matrix, WB ratio and local-tone base layers for these settings.

        fast=True (while a slider is being dragged) reuses the base layers computed for
        another white balance: they barely depend on it, and recomputing them per step
        would slow Temp/Tint dragging down.  The exact layers are used once the drag ends."""
        prof = p.profile if self.is_raw else ""
        key = (prof, round(p.temp, 3), round(p.tint, 3))
        with self._lock:
            hit = self._prep.get(key)
            near = self._prep_last.get(prof)
        if hit is None and fast and near is not None:
            mat, ratio = self._matrix(p)
            return dict(near, M1=np.asarray(mat, np.float32).reshape(9), ratio=np.asarray(ratio, np.float32))
        if hit is None:
            hit = self._compute_prep(p)
            with self._lock:
                if len(self._prep) >= 4:
                    self._prep.pop(next(iter(self._prep)))
                self._prep[key] = hit
        with self._lock:
            self._prep_last[prof] = hit
        return hit

    def _compute_prep(self, p):
        mat, ratio = self._matrix(p)
        M1 = np.asarray(mat, np.float32).reshape(9)
        ratio = np.asarray(ratio, np.float32)
        b = self.base
        hb, wbs = b.shape[:2]
        rgb = np.empty_like(b)
        L = np.empty((hb, wbs), np.float32)
        aux = np.empty((hb, wbs), np.float32)
        geo = np.array([0, 0, self.fb, self.fb, 0, 1, self.H, self.W], np.float64)
        dh = np.zeros(5, np.float64)
        dh[4] = 1
        _par(_k_stage1, hb, b, rgb, L, aux, M1, ratio, self.clip, self.protect,
             np.zeros((2, 2, 6), np.float32), geo, dh, space_info("srgb")[1])
        n = max(hb, wbs)
        r_l = max(2, round(0.035 * n))
        r_c = max(1, round(0.012 * n))
        al, bl = guided(L, L, r_l, 0.35)
        ac, bc = guided(L, L, r_c, 0.12)
        Y = np.maximum(luma(rgb), 0)
        dk = np.maximum(rgb.min(axis=2), 0).astype(np.float32)
        ad, bd = guided(Y, dk, max(1, r_l // 2), 1e-3)
        q = ad * Y + bd
        sel = q >= np.quantile(q, 0.998)
        A = float(np.clip(Y[sel].mean() if sel.any() else 1.0, 0.05, 1.0))   # neutral airlight
        coef = np.ascontiguousarray(np.stack([al, bl, ac, bc, ad, bd], axis=-1), np.float32)
        return dict(M1=M1, ratio=ratio, coef=coef, A=(A, A, A), Am=A)


# =========================================================================== rendering

OVERLAY_FOR = {
    "exposure": "hi", "highlights": "hi", "whites": "hi",
    "shadows": "lo", "blacks": "lo", "contrast": "both",
    "temp": "wb", "tint": "wb",
    "texture": "texture", "clarity": "clarity", "dehaze": "dehaze",
    "vibrance": "sat", "saturation": "sat",
    "sharp_amount": "gray", "sharp_radius": "hp", "sharp_detail": "hp", "sharp_masking": "mask",
    "nr_luma": "gray", "nr_color": "chroma",
    "vignette": "vignette", "vig_mid": "vignette",
}


def pad_for(f):
    return int(math.ceil(56 / f)) + 2


def process(src, p, lin, oy, ox, f, mode=None, clip_marks=(False, False), fast=False, space="srgb"):
    """Render linear pre-matrix pixels `lin` (top-left at full-res (oy, ox), scale f).

    `space` is the output colour space (the preview is always sRGB).  As in the converter, the
    tone curve is applied per channel in that space, so wide-gamut output keeps its colours.
    Returns (encoded float32 (h, w, 3) unclipped, overlay uint8 or None)."""
    prep = src.prepare(p, fast)
    s2o, lw = space_info(space)
    h, w = lin.shape[:2]
    gain = 2.0 ** p.exposure
    M1 = prep["M1"].reshape(3, 3).astype(np.float64)
    if space != "srgb":
        M1 = s2o @ M1
    M = (M1 * gain).astype(np.float32).reshape(9)
    geo = np.array([oy, ox, f, src.fb, math.log2(gain), gain, src.H, src.W], np.float64)
    dh = np.array([p.dehaze / 100.0, *prep["A"], prep["Am"]], np.float64)
    diag_mode = {"texture": 1, "clarity": 2}.get(mode, 0)
    base_curve = src.is_raw and p.profile != "neutral"
    lut = tone_lut(p.whites, p.blacks, p.contrast, base_curve, space)
    vs = 0.15 + 0.6 * p.vig_mid / 100.0
    tp = np.array([p.highlights / 100, p.shadows / 100, p.clarity / 100, p.texture / 100,
                   p.vibrance / 100, p.saturation / 100, p.vignette / 100, vs,
                   (LUT_N - 1) / math.sqrt(LUT_XMAX), diag_mode], np.float64)
    out = np.empty_like(lin)
    diag = np.zeros((h, w), np.float32) if diag_mode else np.empty((1, 1), np.float32)
    aux = np.zeros((h, w), np.float32) if mode == "dehaze" else np.empty((1, 1), np.float32)
    if p.texture or diag_mode == 1:
        rgb = np.empty_like(lin)
        L = np.empty((h, w), np.float32)
        aux = np.empty((h, w), np.float32)
        _par(_k_stage1, h, lin, rgb, L, aux, M, prep["ratio"], src.clip, src.protect, prep["coef"], geo, dh, lw)
        Lt = gauss(L, TEXTURE_SIGMA * max(src.H, src.W) / f)
        _par(_k_stage2, h, rgb, L, Lt, out, diag, prep["coef"], geo, tp, lut, lw)
    else:
        _par(_k_fused, h, lin, out, aux, diag, M, prep["ratio"], src.clip, src.protect, prep["coef"],
             geo, dh, tp, lut, lw)

    pre = out.copy() if mode in ("hi", "lo", "both", "sat") else None
    dd = _detail(out, p, f, mode, lw, oy, ox)
    ov = None
    if mode and mode != "vignette":
        ov = _overlay(mode, pre, out, dd, diag, aux)
    elif clip_marks[0] or clip_marks[1]:
        ov = _clip_marks(out, *clip_marks)
    return out, ov


@njit(**_jit)
def _k_split(e, Y, C, lw, i0, i1):
    """Y = luma(e); C[k] = e[..., k] - Y (C may be a dummy when only Y is wanted)."""
    w = e.shape[1]
    want_c = C.shape[0] == 3
    for i in range(i0, i1):
        for j in range(w):
            y = lw[0] * e[i, j, 0] + lw[1] * e[i, j, 1] + lw[2] * e[i, j, 2]
            Y[i, j] = y
            if want_c:
                C[0, i, j] = e[i, j, 0] - y
                C[1, i, j] = e[i, j, 1] - y
                C[2, i, j] = e[i, j, 2] - y


@njit(**_jit)
def _k_merge(e, Y, C, i0, i1):
    w = e.shape[1]
    for i in range(i0, i1):
        for j in range(w):
            e[i, j, 0] = Y[i, j] + C[0, i, j]
            e[i, j, 1] = Y[i, j] + C[1, i, j]
            e[i, j, 2] = Y[i, j] + C[2, i, j]


@njit(**_jit)
def _k_guided_apply(e, Y, a, b, i0, i1):
    w = e.shape[1]
    for i in range(i0, i1):
        for j in range(w):
            y = Y[i, j]
            d = a[i, j] * y + b[i, j] - y
            Y[i, j] = y + d
            e[i, j, 0] += d
            e[i, j, 1] += d
            e[i, j, 2] += d


@njit(**_jit)
def _k_edge_mask(ys, mask, scale, t0, t1, i0, i1):
    h, w = ys.shape
    for i in range(i0, i1):
        ia = max(i - 1, 0)
        ib = min(i + 1, h - 1)
        for j in range(w):
            ja = max(j - 1, 0)
            jb = min(j + 1, w - 1)
            gy = (ys[ib, j] - ys[ia, j]) / max(ib - ia, 1)
            gx = (ys[i, jb] - ys[i, ja]) / max(jb - ja, 1)
            mask[i, j] = _smooth(t0, t1, math.sqrt(gx * gx + gy * gy) * scale)


@njit(**_jit)
def _k_sharpen(e, Y, Yb, mask, use_mask, k, amt, hp_out, i0, i1):
    w = e.shape[1]
    want_hp = hp_out.shape[0] > 1
    for i in range(i0, i1):
        for j in range(w):
            hp = Y[i, j] - Yb[i, j]
            hp = hp * (k / (k + abs(hp)))
            if use_mask:
                hp *= mask[i, j]
            if want_hp:
                hp_out[i, j] = hp
            d = amt * hp
            e[i, j, 0] += d
            e[i, j, 1] += d
            e[i, j, 2] += d


@njit(**_jit)
def _k_u8(e, out, i0, i1):
    w = e.shape[1]
    for i in range(i0, i1):
        for j in range(w):
            for c in range(3):
                out[i, j, c] = np.uint8(min(max(e[i, j, c], 0.0), 1.0) * 255.0 + 0.5)


@njit(**_jit)
def _k_u16(e, out, i0, i1):
    w = e.shape[1]
    for i in range(i0, i1):
        for j in range(w):
            for c in range(3):
                out[i, j, c] = np.uint16(min(max(e[i, j, c], 0.0), 1.0) * 65535.0 + 0.5)


def _detail(e, p, f, mode, lw, oy=0, ox=0):
    """Noise reduction and sharpening on the encoded image (in place)."""
    s = 1.0 / f
    h, w = e.shape[:2]
    dd = {}
    Y = np.empty((h, w), np.float32)
    nochroma = np.empty((1, 1, 1), np.float32)
    if p.nr_color > 0:
        # colour noise is coarse: blur the chroma at half resolution (aligned to even image
        # rows/columns so preview crops, export strips and the whole image agree)
        py, px = int(oy // f) & 1, int(ox // f) & 1
        C = np.empty((3, (h + py + 1) // 2, (w + px + 1) // 2), np.float32)
        _par(_k_chroma_down, C.shape[1], e, C, lw, py, px)
        sig = (0.5 + p.nr_color / 100.0 * 6.0) * s * 0.5
        for k in range(3):
            C[k] = gauss(C[k], sig)
        _par(_k_chroma_up, h, e, C, lw, py, px)
    if p.nr_luma > 0 or p.sharp_amount > 0 or mode in ("hp", "mask"):
        _par(_k_split, h, e, Y, nochroma, lw)
    if p.nr_luma > 0:
        ln = p.nr_luma / 100.0
        r = max(1, round((1 + 3 * ln) * s))
        a, b = guided(Y, Y, r, (0.003 + 0.04 * ln) ** 2)
        _par(_k_guided_apply, h, e, Y, a, b)
    if p.sharp_amount > 0 or mode in ("hp", "mask"):
        Yb = gauss(Y, max(p.sharp_radius * s, 0.35))
        k = 0.01 + 0.3 * (p.sharp_detail / 100.0) ** 2
        use_mask = p.sharp_masking > 0
        mask = np.ones((h, w), np.float32) if use_mask or mode == "mask" else np.empty((1, 1), np.float32)
        if use_mask:
            t = (p.sharp_masking / 100.0) ** 2 * 0.12
            _par(_k_edge_mask, h, gauss(Y, max(s, 0.5)), mask, 1.0 / math.sqrt(f), t * 0.6, t * 1.4 + 1e-6)
        hp = np.empty((h, w), np.float32) if mode in ("hp", "mask") else np.empty((1, 1), np.float32)
        _par(_k_sharpen, h, e, Y, Yb, mask, use_mask, np.float32(k),
             np.float32(p.sharp_amount / 100.0 * 1.6), hp)
        dd["hp"] = hp
        dd["mask"] = mask
    return dd


def _u8(a):
    a = np.ascontiguousarray(a, np.float32)
    if a.ndim != 3:
        return (np.clip(a, 0.0, 1.0) * 255 + 0.5).astype(np.uint8)
    out = np.empty(a.shape, np.uint8)
    _par(_k_u8, a.shape[0], a, out)
    return out


def _gray(a):
    g = _u8(a)
    return np.repeat(g[..., None], 3, axis=2)


def _overlay(mode, pre, out, dd, diag, aux):
    if mode == "hi":
        c = pre >= CLIP_HI
        return c.astype(np.uint8) * 255
    if mode == "lo":
        c = pre <= CLIP_LO
        return (~c).astype(np.uint8) * 255
    if mode == "both":
        hi = pre >= CLIP_HI
        lo = pre <= CLIP_LO
        img = np.full(pre.shape, 110, np.uint8)
        anyhi = hi.any(2)
        img[anyhi] = hi[anyhi].astype(np.uint8) * 255
        anylo = lo.any(2) & ~anyhi
        img[anylo] = (~lo[anylo]).astype(np.uint8) * 60
        return img
    if mode == "wb":
        y = luma(out)[..., None]
        return _u8(y + (out - y) * 4.0)
    if mode in ("texture", "clarity"):
        return _gray(0.5 + diag * (1.2 if mode == "texture" else 0.6))
    if mode == "dehaze":
        return _gray(aux)
    if mode == "sat":
        mx = pre.max(2)
        mn = pre.min(2)
        st = (mx - mn) / (mx + 1e-4)
        img = _gray(st)
        gamut = ((pre > 1.0) | (pre < 0.0)).any(2) & (mx - mn > 0.05)
        img[gamut] = (255, 140, 0)
        return img
    if mode == "gray":
        return _gray(luma(out))
    if mode == "hp":
        return _gray(0.5 + dd.get("hp", 0) * 6.0)
    if mode == "mask":
        return _gray(dd.get("mask", 1))
    if mode == "chroma":
        y = luma(out)[..., None]
        return _u8(0.5 + (out - y) * 4.0)
    return None


def _clip_marks(out, lo, hi):
    img = _u8(out)
    if hi:
        img[(out >= CLIP_HI).any(2)] = (255, 40, 40)
    if lo:
        img[(out <= CLIP_LO).any(2)] = (40, 90, 255)
    return img


def to_u8(e):
    return _u8(e)


def histogram(img8, step=1):
    """256-bin R, G, B counts of a uint8 image."""
    a = img8[::step, ::step].reshape(-1, 3)
    return np.stack([np.bincount(a[:, k], minlength=256) for k in range(3)])


DRAFT_PIXELS = 1.2e6       # preview size while a slider is being dragged


def fit_factor(src, max_w, max_h, draft=False):
    """Box-filter factor for showing the whole image in max_w x max_h: the rendered proxy is
    at least as large as the image as displayed (or smaller, up to DRAFT_PIXELS, when draft)."""
    s = min(max_w / src.W, max_h / src.H, 1.0)
    f = max(1, int(1.0 / max(s, 1e-6) + 1e-6))
    if draft:
        while (src.W // (f + 1)) * (src.H // (f + 1)) >= 64 and (src.W // f) * (src.H // f) > DRAFT_PIXELS:
            f += 1
    return f


def render_fit(src, p, max_w, max_h, mode=None, clip_marks=(False, False), draft=False):
    """Whole image, sized for display in max_w x max_h.  Returns (encoded, overlay, factor)."""
    f = fit_factor(src, max_w, max_h, draft)
    lin = src.proxy(f)
    e, ov = process(src, p, lin, 0, 0, f, mode, clip_marks, fast=draft)
    return e, ov, f


def render_crop(src, p, y0, x0, h, w, mode=None, clip_marks=(False, False), f=1, fast=False):
    """Region [y0, y0+h) x [x0, x0+w) of the full-resolution image, rendered at scale 1/f
    (f=1: true 1:1).  Returns arrays of shape (h // f, w // f, 3)."""
    pad = pad_for(f)
    py, px = min(pad, y0 // f), min(pad, x0 // f)
    ya, xa = y0 - py * f, x0 - px * f
    hh, ww = h // f, w // f
    ny = min(py + hh + pad, (src.H - ya) // f)
    nx = min(px + ww + pad, (src.W - xa) // f)
    lin = src.sample(f, ya, xa, ny, nx)
    e, ov = process(src, p, lin, ya, xa, f, mode, clip_marks, fast)
    sl = (slice(py, py + hh), slice(px, px + ww))
    return e[sl], (ov[sl] if ov is not None else None)


def render_full(src, p, cancel=None, strip=512, space="srgb", bits=8):
    """Full-resolution rendering (uint8 or uint16), processed in strips to bound memory."""
    out = np.empty((src.H, src.W, 3), np.uint16 if bits == 16 else np.uint8)
    pad = pad_for(1)
    for y0 in range(0, src.H, strip):
        if cancel is not None and cancel.is_set():
            return None
        y1 = min(src.H, y0 + strip)
        ya, yb = max(0, y0 - pad), min(src.H, y1 + pad)
        lin = src.sample(1, ya, 0, yb - ya, src.W)
        e, _ = process(src, p, lin, ya, 0, 1, space=space)
        e = e[y0 - ya:y1 - ya]
        _par(_k_u16 if bits == 16 else _k_u8, y1 - y0, e, out[y0:y1])
    return out


def _u16(a):
    a = np.ascontiguousarray(a, np.float32)
    out = np.empty(a.shape, np.uint16)
    _par(_k_u16, a.shape[0], a, out)
    return out


# =========================================================================== export

def exif_blob(meta, size=None):
    """JPEG APP1 payload (b'Exif\\0\\0' + TIFF structure) carrying the source metadata."""
    meta = meta or {}
    ifd0 = tiffio.IFD()
    for tag, (typ, cnt, d) in meta.get("ifd0", {}).items():
        ifd0.raw(tag, typ, cnt, d)
    ifd0.short(274, 1)
    ifd0.ascii(305, SOFTWARE)
    sub = []
    for ptr_tag, key in ((34665, "exif"), (34853, "gps")):
        tags = dict(meta.get(key) or {})
        if key == "exif" and size:
            tags[0xA002] = (4, 1, struct.pack("<I", size[0]))
            tags[0xA003] = (4, 1, struct.pack("<I", size[1]))
        if tags:
            ifd = tiffio.IFD()
            for tag, (typ, cnt, d) in tags.items():
                ifd.raw(tag, typ, cnt, d)
            ifd0.long(ptr_tag, 0)
            sub.append((ptr_tag, ifd))
    off = 8 + ifd0.size()
    placed = []
    for ptr_tag, ifd in sub:
        placed.append((off, ifd))
        ifd0.long(ptr_tag, off)
        off += ifd.size()
    blob = b"II" + struct.pack("<HI", 42, 8) + ifd0.encode(8) + b"".join(ifd.encode(o) for o, ifd in placed)
    blob = b"Exif\0\0" + blob
    return blob if len(blob) < 65000 else None


FORMATS = {"jpeg": (".jpg", "JPG"), "tiff": (".tif", "TIFF")}


@dataclass
class ExportOptions:
    format: str = "jpeg"              # jpeg (8-bit) | tiff (16-bit)
    colorspace: str = "srgb"          # srgb | adobe | prophoto
    quality: int = 90                 # JPEG
    compress: bool = False            # TIFF: ZIP (lossless) instead of uncompressed
    out_dir: str | None = None        # None = "JPG" / "TIFF" folder next to each source
    long_edge: int | None = None      # resize so the long edge is at most this
    metadata: bool = True
    overwrite: bool = False

    @property
    def ext(self):
        return FORMATS[self.format][0]

    @property
    def subfolder(self):
        return FORMATS[self.format][1]


def export_path(src_path, opts, taken=()):
    src_path = Path(src_path)
    d = Path(opts.out_dir) if opts.out_dir else src_path.parent / opts.subfolder
    dst = d / (src_path.stem + opts.ext)
    n = 1
    while os.path.normcase(str(dst)) in taken or (not opts.overwrite and dst.exists()):
        dst = d / f"{src_path.stem}_{n}{opts.ext}"
        n += 1
    return dst


def _resize(img, long_edge):
    """Lanczos resize of a uint8 or uint16 (H, W, 3) image so its long edge is long_edge."""
    from PIL import Image
    h, w = img.shape[:2]
    s = long_edge / max(h, w)
    size = (max(1, round(w * s)), max(1, round(h * s)))
    if img.dtype == np.uint8:
        return np.asarray(Image.fromarray(img).resize(size, Image.LANCZOS))
    chans = [np.asarray(Image.fromarray(img[..., k].astype(np.float32), "F").resize(size, Image.LANCZOS))
             for k in range(3)]
    return np.round(np.clip(np.stack(chans, -1), 0, 65535)).astype(np.uint16)


def export_image(src, p, dst, opts, cancel=None):
    """Render `src` with `p` at full resolution and save it as JPEG or 16-bit TIFF.
    Returns bytes written, or None if cancelled."""
    from PIL import Image
    bits = 16 if opts.format == "tiff" else 8
    img = render_full(src, p, cancel, space=opts.colorspace, bits=bits)
    if img is None:
        return None
    if opts.long_edge and max(img.shape[:2]) > opts.long_edge:
        img = _resize(img, opts.long_edge)
    icc = color.make_icc(opts.colorspace)
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if opts.format == "tiff":
        meta = src.meta if opts.metadata else None
        return tiffio.write_tiff(dst, np.ascontiguousarray(img), compress=opts.compress, icc=icc,
                                 meta=meta, software=SOFTWARE, pool=pool())
    im = Image.fromarray(img)
    kw = dict(quality=int(opts.quality), subsampling=0 if opts.quality >= 90 else 2,
              icc_profile=icc, dpi=(300, 300), optimize=True)
    if opts.metadata:
        blob = exif_blob(src.meta, im.size)
        if blob:
            kw["exif"] = blob
    tmp = dst.with_name(dst.name + ".part")
    try:
        im.save(tmp, "JPEG", **kw)
        os.replace(tmp, dst)
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise
    return dst.stat().st_size


export_jpeg = export_image      # older name


def export_workers(n_files):
    """Photos exported at the same time.  Decoding a NEF runs on one core, so overlapping a
    few files keeps every core busy (as the converter does); capped by free memory at about
    0.8 GB per photo in flight."""
    n = min(n_files, 4)
    try:
        n = min(n, max(1, int(convert.default_workers(THREADS) * 0.5 / 0.8)))
    except Exception:
        pass
    return max(1, n)


def export_batch(jobs, opts, resolve=None, cancel=None, on_start=None, on_result=None, workers=None):
    """Export [(path, Params or None, open Source or None), ...] with several photos in flight.

    resolve(src, params) adapts settings to a source (white balance presets etc.).
    on_start(path) / on_result(path, dst, bytes_or_None, error_or_None) are called from worker
    threads.  Returns the list of (path, dst, error)."""
    from concurrent.futures import ThreadPoolExecutor, as_completed
    taken, plan = set(), []
    for path, p, src in jobs:                      # pick every file name up front: no races
        dst = export_path(path, opts, taken)
        taken.add(os.path.normcase(str(dst)))
        plan.append((Path(path), p, src, dst))

    def one(path, p, src, dst):
        if cancel is not None and cancel.is_set():
            return path, dst, None, None
        if on_start:
            on_start(path)
        try:
            src = src if src is not None else Source(path)
            if p is None:
                p = src.default_params()
            elif resolve is not None:
                p = resolve(src, p)
            n = export_image(src, p, dst, opts, cancel)
            return path, dst, n, None
        except Exception as e:                    # report per file, keep the batch going
            return path, dst, None, f"{type(e).__name__}: {e}"

    results = []
    with ThreadPoolExecutor(workers or export_workers(len(plan)), thread_name_prefix="nef2tif-export") as ex:
        futs = [ex.submit(one, *job) for job in plan]
        for f in as_completed(futs):
            path, dst, n, err = f.result()
            results.append((path, dst, err))
            if on_result:
                on_result(path, dst, n, err)
    return results


# =========================================================================== misc

def find_images(paths):
    """Expand files/folders into a sorted, de-duplicated list of editable images."""
    seen, out = set(), []
    for p in paths:
        p = Path(p)
        if p.is_dir():
            cands = sorted(q for q in p.iterdir() if q.is_file() and q.suffix.lower() in EDIT_EXTS)
        elif p.is_file() and p.suffix.lower() in EDIT_EXTS:
            cands = [p]
        else:
            cands = []
        for q in cands:
            k = os.path.normcase(str(q.resolve()))
            if k not in seen:
                seen.add(k)
                out.append(q)
    return out


def thumbnail(path, size=160):
    """Small PIL thumbnail; uses the embedded preview for raw files."""
    from PIL import Image, ImageOps
    path = Path(path)
    ext = path.suffix.lower()
    if ext in RAW_EXTS:
        import rawpy
        with rawpy.imread(str(path)) as r:
            flip = r.sizes.flip
            try:
                th = r.extract_thumb()
            except Exception:
                th = None
        if th is not None and th.format == rawpy.ThumbFormat.JPEG:
            im = Image.open(io.BytesIO(th.data))
            im.draft("RGB", (size * 2, size * 2))
            im = im.convert("RGB")
        elif th is not None:
            im = Image.fromarray(th.data)
        else:
            raise ValueError("no preview")
        im = {3: im.transpose(Image.ROTATE_180), 5: im.transpose(Image.ROTATE_90),
              6: im.transpose(Image.ROTATE_270)}.get(flip, im)
    elif ext in JPEG_EXTS:
        im = Image.open(path)
        im.draft("RGB", (size * 2, size * 2))
        im = ImageOps.exif_transpose(im).convert("RGB")
    else:
        arr, _, orient = _read_tiff(path)
        arr = _to_u16(arr)
        step = max(1, max(arr.shape[:2]) // (size * 2))
        a = _orient(arr[::step, ::step], orient)
        im = Image.fromarray((a >> 8).astype(np.uint8))
    im.thumbnail((size, size), Image.BILINEAR)
    return im


def warmup():
    """Compile (or load from cache) the kernels on a tiny synthetic image."""
    class _S(Source):
        def __init__(self):            # noqa: D401 - bypass file loading
            self.path = Path("warmup")
            self._lock = threading.Lock()
            self._proxies, self._prep, self._prep_last = {}, {}, {}
            self._load_rgb(np.full((48, 64, 3), 30000, np.uint16), None)
            self.meta = {}
            self.H, self.W = 48, 64
            self.fb = 2
            self.base = self.sample(2)
    s = _S()
    p = s.default_params().copy(texture=10, clarity=10, dehaze=10, vibrance=10, saturation=5,
                                sharp_amount=40, sharp_masking=10, nr_luma=10, nr_color=10,
                                vignette=-10, temp=5, highlights=-10, shadows=10)
    process(s, p, s.sample(1), 0, 0, 1)
    process(s, p, s.sample(1), 0, 0, 1, mode="texture")
    process(s, p.copy(texture=0), s.sample(1), 0, 0, 1)
    process(s, p.copy(texture=0), s.sample(1), 0, 0, 1, mode="dehaze")
    render_full(s, p.copy(texture=0), space="prophoto", bits=16)
    render_full(s, p.copy(texture=0))
    gauss(np.ones((40, 40), np.float32), 3.0)
    gauss(np.ones((40, 40), np.float32), 1.0)
    s.protect = True
    s.clip = np.full(3, 0.4, np.float32)
    process(s, p, s.sample(1), 0, 0, 1)
