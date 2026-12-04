"""Focus stacking: align a focus bracket and merge it into one sharp image.

Method (in the spirit of Zerene Stacker's PMax):

1. Read every frame: NEF straight through the raw pipeline (no TIFF step), or TIFF/JPEG.
2. Align neighbouring frames at low resolution: shift, rotation, scale (focus breathing)
   and brightness, by coarse-to-fine Gauss-Newton (Lucas-Kanade) with robust weights.
   The chain is composed so every frame maps onto the frame with the narrowest field of
   view ("narrowest first"), so no frame leaves an empty border in the result.
3. Merge: each frame is resampled once (bicubic) onto that reference and split into a
   Laplacian pyramid.  At every scale the result keeps, pixel by pixel, the coefficients of
   the frame with the most local contrast (energy over a 3x3 window, all three channels
   taken together so colours stay intact).  The coarsest level is the average of all frames.
   Frames are merged one at a time, so memory does not grow with the number of frames.

Every kernel is compiled with Numba, releases the GIL and works on a row range, so the work
is split across a thread pool like the rest of the app.
"""
import math
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from numba import njit

from . import color, convert, develop, exif, tiffio

RAW_EXTS = develop.RAW_EXTS
STACK_EXTS = develop.EDIT_EXTS
OUT_SUBFOLDER = "Stacked"
SOFTWARE = convert.SOFTWARE

ALIGN_FINEST = 1000                 # alignment: finest level's long edge at least this (px) ...
ALIGN_COARSEST = 150                # ... coarsest level's at least this
TOP_MIN = 32                        # stop the merge pyramid at this size (short edge)
LUMA = (0.2126, 0.7152, 0.0722)

f4 = np.float32
_jit = dict(cache=True, nogil=True, fastmath=True, error_model="numpy", boundscheck=False)


class Cancelled(Exception):
    pass


class StackError(Exception):
    """A problem worth showing the user as is."""


_par = develop._par


# =========================================================================== kernels

@njit(inline="always", **_jit)
def _refl(i, n):
    if i < 0:
        i = -i
    if i >= n:
        i = 2 * (n - 1) - i
    return min(max(i, 0), n - 1)


@njit(**_jit)
def _k_gray(src, dst, f, w0, w1, w2, i0, i1):
    """(H, W*3) uint16 -> (H//f, W//f) float32 luma, f x f box average, [0, 1]."""
    w = dst.shape[1]
    sc = f4(1.0 / (65535.0 * f * f))
    c0 = f4(w0); c1 = f4(w1); c2 = f4(w2)
    acc = np.zeros(w, np.float32)
    for i in range(i0, i1):
        acc[:] = 0
        for y in range(i * f, i * f + f):
            row = src[y]
            for j in range(w):
                s = f4(0.0)
                for x in range(j * f, j * f + f):
                    s += c0 * f4(row[3 * x]) + c1 * f4(row[3 * x + 1]) + c2 * f4(row[3 * x + 2])
                acc[j] += s
        for j in range(w):
            dst[i, j] = acc[j] * sc


@njit(**_jit)
def _k_half(src, dst):
    """2x2 box average (keeps pixel j covering source pixels 2j, 2j+1)."""
    h, w = dst.shape
    for i in range(h):
        a = src[2 * i]
        b = src[2 * i + 1]
        for j in range(w):
            dst[i, j] = f4(0.25) * (a[2 * j] + a[2 * j + 1] + b[2 * j] + b[2 * j + 1])


@njit(**_jit)
def _k_blur_grad(src, out, gx, gy):
    """[1 2 1]/4 blur (both directions), then central-difference gradients."""
    h, w = src.shape
    tmp = np.empty((h, w), np.float32)
    for i in range(h):
        r = src[i]
        tmp[i, 0] = r[0]
        tmp[i, w - 1] = r[w - 1]
        for j in range(1, w - 1):
            tmp[i, j] = f4(0.25) * (r[j - 1] + r[j + 1]) + f4(0.5) * r[j]
    for i in range(h):
        a = tmp[max(i - 1, 0)]
        b = tmp[i]
        c = tmp[min(i + 1, h - 1)]
        for j in range(w):
            out[i, j] = f4(0.25) * (a[j] + c[j]) + f4(0.5) * b[j]
    for i in range(h):
        a = out[max(i - 1, 0)]
        c = out[min(i + 1, h - 1)]
        r = out[i]
        gx[i, 0] = r[1] - r[0]
        gx[i, w - 1] = r[w - 1] - r[w - 2]
        for j in range(1, w - 1):
            gx[i, j] = f4(0.5) * (r[j + 1] - r[j - 1])
        s = f4(0.5) if 0 < i < h - 1 else f4(1.0)
        for j in range(w):
            gy[i, j] = s * (c[j] - a[j])


@njit(inline="always", **_jit)
def _bil(a, y0, x0, fy, fx):
    return ((a[y0, x0] * (1 - fx) + a[y0, x0 + 1] * fx) * (1 - fy)
            + (a[y0 + 1, x0] * (1 - fx) + a[y0 + 1, x0 + 1] * fx) * fy)


@njit(**_jit)
def _k_lk(T, I, Ix, Iy, p, f, cx, cy, huber, acc):
    """Normal equations for  T(X) ~ g * I(M X + t),  M = [[1+a, -b], [b, 1+a]].

    p = [a, b, tx, ty, g]; X, t in full-resolution pixels relative to the image centre
    (cx, cy).  Level pixel j covers full-res [j f, (j+1) f).  acc gets the 5x5 matrix
    (row-major), the 5 right-hand sides, the summed |residual| and the pixel count."""
    h, w = T.shape
    hi, wi = I.shape
    m00 = 1.0 + p[0]
    m01 = -p[1]
    tx = p[2]
    ty = p[3]
    g = p[4]
    invf = 1.0 / f
    for k in range(acc.shape[0]):
        acc[k] = 0.0
    J = np.zeros(5)
    m = 2
    for i in range(m, h - m):
        Y = (i + 0.5) * f - cy
        for j in range(m, w - m):
            X = (j + 0.5) * f - cx
            u = (m00 * X + m01 * Y + tx + cx) * invf - 0.5
            v = (-m01 * X + m00 * Y + ty + cy) * invf - 0.5
            if u < 1.0 or v < 1.0 or u > wi - 2.0 or v > hi - 2.0:
                continue
            x0 = int(u)
            y0 = int(v)
            fx = u - x0
            fy = v - y0
            iv = _bil(I, y0, x0, fy, fx)
            gxv = _bil(Ix, y0, x0, fy, fx) * g * invf
            gyv = _bil(Iy, y0, x0, fy, fx) * g * invf
            r = g * iv - T[i, j]
            ar = abs(r)
            wt = 1.0 if ar <= huber else huber / ar
            J[0] = gxv * X + gyv * Y
            J[1] = gyv * X - gxv * Y
            J[2] = gxv
            J[3] = gyv
            J[4] = iv
            for a in range(5):
                wa = wt * J[a]
                for b in range(a, 5):
                    acc[a * 5 + b] += wa * J[b]
                acc[25 + a] += wa * r
            acc[30] += ar
            acc[31] += 1.0


@njit(**_jit)
def _k_box_rgb(src, dst, f, i0, i1):
    """(H, W*3) uint16 -> (H//f, W//f*3) float32 RGB, f x f box average, [0, 1]."""
    w = dst.shape[1] // 3
    sc = f4(1.0 / (65535.0 * f * f))
    acc = np.zeros(3 * w, np.float32)
    for i in range(i0, i1):
        acc[:] = 0
        for y in range(i * f, i * f + f):
            row = src[y]
            for j in range(w):
                for x in range(j * f, j * f + f):
                    acc[3 * j] += f4(row[3 * x])
                    acc[3 * j + 1] += f4(row[3 * x + 1])
                    acc[3 * j + 2] += f4(row[3 * x + 2])
        for x in range(3 * w):
            dst[i, x] = acc[x] * sc


@njit(**_jit)
def _k_warp_small(src, dst, p, f, cx, cy):
    """Bilinear similarity warp of a small (h, w*3) RGB image in the align_pair convention;
    pixels that fall outside get -1."""
    h = src.shape[0]
    w = src.shape[1] // 3
    m00 = 1.0 + p[0]
    m01 = -p[1]
    for i in range(dst.shape[0]):
        Y = (i + 0.5) * f - cy
        for j in range(dst.shape[1] // 3):
            X = (j + 0.5) * f - cx
            u = (m00 * X + m01 * Y + p[2] + cx) / f - 0.5
            v = (-m01 * X + m00 * Y + p[3] + cy) / f - 0.5
            if u < 0.0 or v < 0.0 or u > w - 1.001 or v > h - 1.001:
                for c in range(3):
                    dst[i, 3 * j + c] = -1.0
                continue
            x0 = int(u)
            y0 = int(v)
            fx = u - x0
            fy = v - y0
            for c in range(3):
                a = src[y0, 3 * x0 + c] * (1 - fx) + src[y0, 3 * x0 + 3 + c] * fx
                b = src[y0 + 1, 3 * x0 + c] * (1 - fx) + src[y0 + 1, 3 * x0 + 3 + c] * fx
                dst[i, 3 * j + c] = a * (1 - fy) + b * fy


@njit(**_jit)
def _k_warp(src, dst, A, lut, cx, cy, i0, i1):
    """dst[i, j] = lut(src(A (j+.5-cx, i+.5-cy) + c - .5)), Catmull-Rom bicubic.

    src: (H, W*3) uint16;  dst: (h, w*3) float32;  A: (6,) [m00 m01 tx m10 m11 ty];
    lut: (n,) float32 tone curve over [0, 1] (linear interpolation), for brightness matching."""
    H = src.shape[0]
    W = src.shape[1] // 3
    w = dst.shape[1] // 3
    sc = f4(1.0 / 65535.0)
    nl = lut.shape[0] - 1
    fl = f4(nl)
    m00 = A[0]; m01 = A[1]; tx = A[2]; m10 = A[3]; m11 = A[4]; ty = A[5]
    wx = np.empty(4, np.float32)
    wy = np.empty(4, np.float32)
    for i in range(i0, i1):
        Y = i + 0.5 - cy
        out = dst[i]
        for j in range(w):
            X = j + 0.5 - cx
            u = m00 * X + m01 * Y + tx + cx - 0.5
            v = m10 * X + m11 * Y + ty + cy - 0.5
            xf = math.floor(u)
            yf = math.floor(v)
            x0 = int(xf)
            y0 = int(yf)
            t = f4(u - xf)
            t2 = t * t
            t3 = t2 * t
            wx[0] = f4(0.5) * (-t3 + 2 * t2 - t)
            wx[1] = f4(0.5) * (3 * t3 - 5 * t2 + 2)
            wx[2] = f4(0.5) * (-3 * t3 + 4 * t2 + t)
            wx[3] = f4(0.5) * (t3 - t2)
            t = f4(v - yf)
            t2 = t * t
            t3 = t2 * t
            wy[0] = f4(0.5) * (-t3 + 2 * t2 - t)
            wy[1] = f4(0.5) * (3 * t3 - 5 * t2 + 2)
            wy[2] = f4(0.5) * (-3 * t3 + 4 * t2 + t)
            wy[3] = f4(0.5) * (t3 - t2)
            s0 = f4(0.0); s1 = f4(0.0); s2 = f4(0.0)
            if x0 >= 1 and y0 >= 1 and x0 + 2 < W and y0 + 2 < H:
                for a in range(4):
                    row = src[y0 - 1 + a]
                    q0 = f4(0.0); q1 = f4(0.0); q2 = f4(0.0)
                    for b in range(4):
                        k = 3 * (x0 - 1 + b)
                        q0 += wx[b] * f4(row[k])
                        q1 += wx[b] * f4(row[k + 1])
                        q2 += wx[b] * f4(row[k + 2])
                    s0 += wy[a] * q0
                    s1 += wy[a] * q1
                    s2 += wy[a] * q2
            else:
                for a in range(4):
                    row = src[min(max(y0 - 1 + a, 0), H - 1)]
                    q0 = f4(0.0); q1 = f4(0.0); q2 = f4(0.0)
                    for b in range(4):
                        k = 3 * min(max(x0 - 1 + b, 0), W - 1)
                        q0 += wx[b] * f4(row[k])
                        q1 += wx[b] * f4(row[k + 1])
                        q2 += wx[b] * f4(row[k + 2])
                    s0 += wy[a] * q0
                    s1 += wy[a] * q1
                    s2 += wy[a] * q2
            out[3 * j] = _lut1(lut, s0 * sc, fl, nl)
            out[3 * j + 1] = _lut1(lut, s1 * sc, fl, nl)
            out[3 * j + 2] = _lut1(lut, s2 * sc, fl, nl)


@njit(inline="always", **_jit)
def _lut1(lut, v, fl, nl):
    x = min(max(v, f4(0.0)), f4(1.0)) * fl
    k = min(int(x), nl - 1)
    t = x - f4(k)
    return lut[k] + t * (lut[k + 1] - lut[k])


@njit(**_jit)
def _k_reduce(src, dst, i0, i1):
    """Burt-Adelson REDUCE with the 5-tap binomial kernel.  (h, w*3) -> ((h+1)//2, (w+1)//2*3)."""
    h = src.shape[0]
    n = src.shape[1]
    w = n // 3
    w2 = dst.shape[1] // 3
    tmp = np.empty(n, np.float32)
    k0 = f4(0.0625); k1 = f4(0.25); k2 = f4(0.375)
    for i in range(i0, i1):
        y = 2 * i
        a = src[_refl(y - 2, h)]
        b = src[_refl(y - 1, h)]
        c = src[y]
        d = src[_refl(y + 1, h)]
        e = src[_refl(y + 2, h)]
        for x in range(n):
            tmp[x] = k0 * (a[x] + e[x]) + k1 * (b[x] + d[x]) + k2 * c[x]
        out = dst[i]
        for j in range(w2):
            x = 2 * j
            if x >= 2 and x + 2 < w:
                for ch in range(3):
                    out[3 * j + ch] = (k0 * (tmp[3 * (x - 2) + ch] + tmp[3 * (x + 2) + ch])
                                       + k1 * (tmp[3 * (x - 1) + ch] + tmp[3 * (x + 1) + ch])
                                       + k2 * tmp[3 * x + ch])
            else:
                xa = _refl(x - 2, w); xb = _refl(x - 1, w); xd = _refl(x + 1, w); xe = _refl(x + 2, w)
                for ch in range(3):
                    out[3 * j + ch] = (k0 * (tmp[3 * xa + ch] + tmp[3 * xe + ch])
                                       + k1 * (tmp[3 * xb + ch] + tmp[3 * xd + ch])
                                       + k2 * tmp[3 * x + ch])


@njit(inline="always", **_jit)
def _expand_row(small, i, tmp, ex):
    """Row i of Burt-Adelson EXPAND(small) -> ex (length w*3).  tmp: scratch, small's width."""
    h2 = small.shape[0]
    n2 = small.shape[1]
    w2 = n2 // 3
    w = ex.shape[0] // 3
    e0 = f4(0.125); e1 = f4(0.75); hf = f4(0.5)
    r = i // 2
    if (i & 1) == 0:
        a = small[_refl(r - 1, h2)]
        b = small[r]
        c = small[_refl(r + 1, h2)]
        for x in range(n2):
            tmp[x] = e0 * (a[x] + c[x]) + e1 * b[x]
    else:
        a = small[r]
        b = small[_refl(r + 1, h2)]
        for x in range(n2):
            tmp[x] = hf * (a[x] + b[x])
    for ch in range(3):                         # left edge (reflected)
        ex[ch] = e0 * (tmp[3 + ch] + tmp[3 + ch]) + e1 * tmp[ch]
    # interior: unsigned indices keep Numba from adding negative-index checks (so it vectorises)
    U3, U6 = np.uint64(3), np.uint64(6)
    for qq in range(1, w2 - 1):                 # even output columns 2q
        q = np.uint64(qq)
        s = q * U3
        d = q * U6
        ex[d] = e0 * (tmp[s - U3] + tmp[s + U3]) + e1 * tmp[s]
        ex[d + 1] = e0 * (tmp[s - 2] + tmp[s + 4]) + e1 * tmp[s + 1]
        ex[d + 2] = e0 * (tmp[s - 1] + tmp[s + 5]) + e1 * tmp[s + 2]
    for qq in range(0, w2 - 1):                 # odd output columns 2q+1
        q = np.uint64(qq)
        s = q * U3
        d = q * U6 + U3
        ex[d] = hf * (tmp[s] + tmp[s + U3])
        ex[d + 1] = hf * (tmp[s + 1] + tmp[s + 4])
        ex[d + 2] = hf * (tmp[s + 2] + tmp[s + 5])
    q = w2 - 1                                  # right edge
    j = 2 * q
    if j < w:
        ql = _refl(q - 1, w2)
        for ch in range(3):
            ex[3 * j + ch] = e0 * (tmp[3 * ql + ch] + tmp[3 * ql + ch]) + e1 * tmp[3 * q + ch]
    if j + 1 < w:
        ql = _refl(q + 1, w2)
        for ch in range(3):
            ex[3 * j + 3 + ch] = hf * (tmp[3 * q + ch] + tmp[3 * ql + ch])


@njit(**_jit)
def _k_expand(small, big, out, sign, i0, i1):
    """out = big + sign * EXPAND(small)   (all (rows, w*3); out may be big)."""
    n = big.shape[1]
    tmp = np.empty(small.shape[1], np.float32)
    ex = np.empty(n, np.float32)
    for i in range(i0, i1):
        _expand_row(small, i, tmp, ex)
        g = big[i]
        o = out[i]
        for x in range(n):
            o[x] = g[x] + sign * ex[x]


@njit(inline="always", **_jit)
def _lap_row(small, big, i, tmp, ex, Lr, Er):
    """Row i of the Laplacian  big - EXPAND(small)  -> Lr, and its energy |L|^2 -> Er."""
    _expand_row(small, i, tmp, ex)
    g = big[i]
    for x in range(Lr.shape[0]):
        Lr[x] = g[x] - ex[x]
    for j in range(Er.shape[0]):
        a = Lr[3 * j]; b = Lr[3 * j + 1]; c = Lr[3 * j + 2]
        Er[j] = a * a + b * b + c * c


@njit(**_jit)
def _k_merge(small, big, S, B, idx, esum, k, i0, i1):
    """One pyramid level of PMax: keep frame k's Laplacian coefficients wherever its contrast
    energy over a 3x3 window (all three channels) beats the best so far (S, B).

    The Laplacian is made row by row in a 3-row ring and never stored: the merge is limited
    by memory bandwidth, so not writing it out is what makes it fast.
    idx / esum ((1, 1) to skip): the winning frame per pixel, and the sum of all frames' energy."""
    h = big.shape[0]
    n = big.shape[1]
    w = n // 3
    tmp = np.empty(small.shape[1], np.float32)
    ex = np.empty(n, np.float32)
    Lr = np.empty((3, n), np.float32)
    Er = np.empty((3, w), np.float32)
    for r in range(max(i0 - 1, 0), min(i0 + 1, h)):
        _lap_row(small, big, r, tmp, ex, Lr[r % 3], Er[r % 3])
    track = idx.shape[0] > 1
    total = esum.shape[0] > 1
    for i in range(i0, i1):
        if i + 1 < h:
            _lap_row(small, big, i + 1, tmp, ex, Lr[(i + 1) % 3], Er[(i + 1) % 3])
        a = Er[max(i - 1, 0) % 3]
        b = Er[i % 3]
        c = Er[min(i + 1, h - 1) % 3]
        L = Lr[i % 3]
        s_row = S[i]
        b_row = B[i]
        for j in range(w):
            jl = max(j - 1, 0)
            jr = min(j + 1, w - 1)
            s = a[jl] + a[j] + a[jr] + b[jl] + b[j] + b[jr] + c[jl] + c[j] + c[jr]
            if total:
                esum[i, j] += s
            if s > s_row[j]:
                s_row[j] = s
                b_row[3 * j] = L[3 * j]
                b_row[3 * j + 1] = L[3 * j + 1]
                b_row[3 * j + 2] = L[3 * j + 2]
                if track:
                    idx[i, j] = k


@njit(**_jit)
def _k_add(acc, src, i0, i1):
    n = acc.shape[1]
    for i in range(i0, i1):
        a = acc[i]
        s = src[i]
        for x in range(n):
            a[x] += s[x]


@njit(**_jit)
def _k_to_u16(src, dst, scale, i0, i1):
    n = src.shape[1]
    for i in range(i0, i1):
        s = src[i]
        d = dst[i]
        for x in range(n):
            v = s[x] * scale
            d[x] = np.uint16(min(max(v, f4(0.0)), f4(1.0)) * f4(65535.0) + f4(0.5))


@njit(**_jit)
def _k_to_u8(src, dst, scale, i0, i1):
    n = src.shape[1]
    for i in range(i0, i1):
        s = src[i]
        d = dst[i]
        for x in range(n):
            v = s[x] * scale
            d[x] = np.uint8(min(max(v, f4(0.0)), f4(1.0)) * f4(255.0) + f4(0.5))


# =========================================================================== reading

def find_images(paths):
    """Files/folders -> sorted, de-duplicated stackable images (a folder's own 'Stacked'
    results are left out)."""
    seen, out = set(), []
    for p in paths:
        p = Path(p)
        if p.is_dir():
            cands = sorted((q for q in p.iterdir() if q.is_file() and q.suffix.lower() in STACK_EXTS),
                           key=_natural)
            if not cands:      # e.g. a shoot folder holding the stack in a subfolder
                cands = sorted((q for q in p.rglob("*") if q.is_file() and q.suffix.lower() in STACK_EXTS
                                and OUT_SUBFOLDER.lower() not in (x.lower() for x in q.relative_to(p).parts[:-1])),
                               key=_natural)
        elif p.is_file() and p.suffix.lower() in STACK_EXTS:
            cands = [p]
        else:
            cands = []
        for q in cands:
            k = os.path.normcase(str(q.resolve()))
            if k not in seen:
                seen.add(k)
                out.append(q)
    return out


def _natural(p):
    p = Path(p)
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", str(p))]


def is_raw(path):
    return Path(path).suffix.lower() in RAW_EXTS


def read_rgb(path, space="srgb", look="camera", conv=None):
    """-> (uint16 (H, W, 3) C-contiguous encoded RGB, ICC profile bytes or None)."""
    path = Path(path)
    ext = path.suffix.lower()
    if ext in RAW_EXTS:
        conv = conv or _converter()
        rgb = conv.develop(path, space, look)
        return np.ascontiguousarray(rgb), color.make_icc(space)
    if ext in develop.TIFF_EXTS:
        arr, icc, orient = develop._read_tiff(path)
        return np.ascontiguousarray(develop._orient(develop._to_u16(arr), orient)), icc
    from PIL import Image, ImageOps
    with Image.open(path) as im:
        icc = im.info.get("icc_profile")
        im = ImageOps.exif_transpose(im).convert("RGB")
        return np.ascontiguousarray(develop._to_u16(np.asarray(im))), icc


_conv = None
_conv_lock = threading.Lock()


def _converter():
    global _conv
    with _conv_lock:
        if _conv is None:
            _conv = convert.Converter()
            _conv.warmup()
        return _conv


def align_factors(shape):
    """Alignment pyramid for an image of this (H, W): full-res pixels per level pixel, coarsest first.
    (32, 16, 8, 4) for 24 MP: the finest level is 1504 px wide."""
    n = max(shape[:2])
    f = 1
    while n / (f * 2) >= ALIGN_FINEST:
        f *= 2
    fs = [f]
    while n / (fs[-1] * 2) >= ALIGN_COARSEST:
        fs.append(fs[-1] * 2)
    return tuple(reversed(fs))


def small_factor(shape):
    """Size reduction for the brightness fit's small copies: 8 for 24 MP (752 px wide)."""
    f = 1
    while max(shape[:2]) / (f * 2) >= 600:
        f *= 2
    return f


def gray_pyramid(rgb, factors=None, parallel=True):
    """Luma at full-res/f for each f in `factors` (successive powers of two)."""
    H, W, _ = rgb.shape
    fs = sorted(factors or align_factors(rgb.shape))
    f0 = fs[0]
    g = np.empty((H // f0, W // f0), np.float32)
    src = rgb.reshape(H, W * 3)
    if parallel:
        _par(_k_gray, g.shape[0], src, g, f0, *LUMA, min_rows=8)
    else:
        _k_gray(src, g, f0, *LUMA, 0, g.shape[0])
    out = {f0: g}
    for f in fs[1:]:
        prev = out[f // 2] if f // 2 in out else None
        if prev is None:
            raise ValueError("alignment factors must be successive powers of two")
        nxt = np.empty((prev.shape[0] // 2, prev.shape[1] // 2), np.float32)
        _k_half(prev, nxt)
        out[f] = nxt
    return out


# =========================================================================== alignment

@dataclass
class PairFit:
    p: np.ndarray                 # [a, b, tx, ty, g]
    residual: float = 0.0         # mean |T - g I(W)| at the finest level, 0..1
    ok: bool = True


def _prep(g):
    s = np.empty_like(g)
    gx = np.empty_like(g)
    gy = np.empty_like(g)
    _k_blur_grad(g, s, gx, gy)
    return s, gx, gy


def align_pair(Tp, Ip, full_shape, factors=None, p0=None):
    """Similarity + gain mapping frame T's coordinates into frame I:  T(X) ~ g I(M X + t).

    Tp, Ip: gray pyramids ({factor: image}).  Single-threaded (pairs run in parallel)."""
    factors = factors or tuple(sorted(Tp, reverse=True))
    H, W = full_shape
    cx, cy = W / 2.0, H / 2.0
    R = math.hypot(cx, cy)
    p = np.array([0.0, 0.0, 0.0, 0.0, 1.0]) if p0 is None else np.array(p0, np.float64)
    acc = np.zeros(32)
    resid = 0.0
    huber = 0.05
    for f in sorted(factors, reverse=True):
        T, _, _ = _prep(Tp[f])
        I, Ix, Iy = _prep(Ip[f])
        iters = 40 if f == max(factors) else 15
        for it in range(iters):
            _k_lk(T, I, Ix, Iy, p, float(f), cx, cy, huber, acc)
            n = acc[31]
            if n < 100:
                return PairFit(np.array([0.0, 0.0, 0.0, 0.0, 1.0]), 1.0, False)
            Hm = acc[:25].reshape(5, 5)
            Hm = np.triu(Hm) + np.triu(Hm, 1).T
            b = acc[25:30]
            d = np.sqrt(np.maximum(np.diag(Hm), 1e-30))
            try:
                step = -np.linalg.solve(Hm / np.outer(d, d) + 1e-9 * np.eye(5), b / d) / d
            except np.linalg.LinAlgError:
                return PairFit(np.array([0.0, 0.0, 0.0, 0.0, 1.0]), 1.0, False)
            p += step
            resid = acc[30] / n
            huber = max(0.004, 1.5 * resid)
            move = (abs(step[0]) + abs(step[1])) * R + abs(step[2]) + abs(step[3])
            if move < 0.01 * f:
                break
    ok = bool(np.all(np.isfinite(p)) and abs(p[0]) < 0.1 and abs(p[1]) < 0.1
              and abs(p[2]) < 0.2 * W and abs(p[3]) < 0.2 * H and 0.5 < p[4] < 2.0)
    if not ok:
        p = np.array([0.0, 0.0, 0.0, 0.0, 1.0])
    return PairFit(p, float(resid), ok)


def _mat(p):
    a, b, tx, ty = p[:4]
    return np.array([[1 + a, -b, tx], [b, 1 + a, ty], [0.0, 0.0, 1.0]])


# Brightness: a change of exposure (aperture flicker, light) is not a plain gain once the
# camera's tone curve has been applied, so each pair gets a measured curve  T ~ g(I).
TONE_GRID = np.linspace(0.0, 2.0, 513)
LUT_N = 1024


def _ext_interp(x, xp, fp):
    """np.interp, continued past both ends at the end points' ratio (an exposure change)."""
    x = np.asarray(x, np.float64)
    y = np.interp(x, xp, fp)
    lo = x < xp[0]
    hi = x > xp[-1]
    if lo.any():
        y[lo] = x[lo] * (fp[0] / xp[0]) if xp[0] > 0 else fp[0]
    if hi.any():
        y[hi] = x[hi] * (fp[-1] / xp[-1]) if xp[-1] > 0 else fp[-1]
    return y


def small_rgb(rgb, f=None, parallel=True):
    H, W, _ = rgb.shape
    f = f or small_factor(rgb.shape)
    out = np.empty((H // f, (W // f) * 3), np.float32)
    if parallel:
        _par(_k_box_rgb, out.shape[0], rgb.reshape(H, W * 3), out, f, min_rows=4)
    else:
        _k_box_rgb(rgb.reshape(H, W * 3), out, f, 0, out.shape[0])
    return out


def _soft(img, r):
    """Box blur of an (h, w*3) RGB image, each channel on its own."""
    h, n = img.shape
    x = img.reshape(h, n // 3, 3)
    return np.stack([develop.box(np.ascontiguousarray(x[..., c]), r) for c in range(3)], -1).reshape(h, n)


def _binned(x, y, bins):
    """Medians of x and of y in `bins` equal-count bins of x (x sorted)."""
    cuts = np.searchsorted(x, np.linspace(0.0, 1.0, bins + 1))
    xs, ys = [], []
    for a, b in zip(cuts[:-1], cuts[1:]):
        if b - a >= 200:
            xs.append(float(np.median(x[a:b])))
            ys.append(float(np.median(y[a:b])))
    return np.array(xs), np.array(ys)


def fit_tone(Ts, Is, p, full_shape, f=None, bins=24):
    """Brightness curve g (sampled on TONE_GRID) with  T ~ g(I)  once I is aligned by p.

    All three channels together, from binned medians.  Neighbouring frames differ in which parts
    are sharp, and a sharp patch against a blurred one pulls a one-way fit toward the mean
    (regression dilution) - a bias that would add up along the chain of frames.  So both are
    blurred first (focus differences are fine detail), and the fit is made both ways (I binned, and
    T binned) and averaged: the two biases are opposite.  None if there is too little to go on."""
    H, W = full_shape
    f = f or small_factor(full_shape)
    r = max(1, round(max(Ts.shape[0], Ts.shape[1] // 3) / 250))
    Ts, Is = _soft(Ts, r), _soft(Is, r)
    Iw = np.empty_like(Ts)
    _k_warp_small(Is, Iw, np.asarray(p, np.float64), float(f), W / 2.0, H / 2.0)
    m = r + 2
    t = Ts[m:-m, 3 * m:-3 * m].ravel()
    i = Iw[m:-m, 3 * m:-3 * m].ravel()
    ok = i >= 0
    t, i = t[ok], i[ok]
    if i.size < 1000:
        return None
    o = np.argsort(i, kind="stable")
    x1, y1 = _binned(i[o], t[o], bins)                      # T given I
    o = np.argsort(t, kind="stable")
    y2, x2 = _binned(t[o], i[o], bins)                      # I given T
    curves = []
    for xs, ys in ((x1, y1), (x2, y2)):
        keep = xs >= 0.02
        xs, ys = xs[keep], ys[keep]
        if len(xs) < 3:
            return None
        o = np.argsort(xs)
        xs, ys = xs[o], ys[o]
        rt = ys / xs
        if rt.min() < 0.5 or rt.max() > 2.0:
            return None
        rt = np.convolve(np.pad(rt, 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid")   # smooth the ratio
        curves.append(_ext_interp(TONE_GRID, xs, np.maximum.accumulate(rt * xs)))
    return 0.5 * (curves[0] + curves[1])


def chain(fits, tones=None):
    """Pair fits (frame i-1 -> i) -> per frame: a 3x3 map from reference coordinates into the
    frame, and a tone LUT matching its brightness to the reference.  The reference is the
    frame with the narrowest field of view (the most magnified one)."""
    n = len(fits) + 1
    tones = tones or [None] * (n - 1)
    A = [np.eye(3)]
    F = [TONE_GRID.copy()]                     # frame k -> frame 0 brightness
    for ft, tn in zip(fits, tones):
        A.append(_mat(ft.p) @ A[-1])
        g = tn if tn is not None else TONE_GRID * float(ft.p[4])
        F.append(_ext_interp(g, TONE_GRID, F[-1]))
    scale = [math.sqrt(abs(np.linalg.det(a[:2, :2]))) for a in A]
    ref = int(np.argmax(scale))
    inv = np.linalg.inv(A[ref])
    maps = [A[k] @ inv for k in range(n)]
    Fr = np.maximum.accumulate(F[ref]) + 1e-9 * np.arange(TONE_GRID.size)
    x = np.linspace(0.0, 1.0, LUT_N + 1)
    luts = []
    for k in range(n):
        y = x if k == ref else _ext_interp(_ext_interp(x, TONE_GRID, F[k]), Fr, TONE_GRID)
        luts.append(np.ascontiguousarray(y, np.float32))
    return maps, luts, ref


IDENTITY_LUT = np.linspace(0.0, 1.0, LUT_N + 1).astype(np.float32)


# =========================================================================== merging

class Pyramid:
    """Laplacian-pyramid PMax merger for (H, W, 3) float images in [0, 1].

    It also keeps a depth map: which frame won each pixel at `depth_size` (long edge) and how
    clearly (best energy against the average of all frames)."""

    def __init__(self, H, W, depth_size=1600):
        self.H, self.W = H, W
        shapes = [(H, W)]
        while min(shapes[-1]) > TOP_MIN:
            h, w = shapes[-1]
            shapes.append(((h + 1) // 2, (w + 1) // 2))
        self.shapes = shapes
        self.nl = len(shapes) - 1                         # Laplacian levels; shapes[-1] is the top
        self.G = [np.empty((h, w * 3), np.float32) for h, w in shapes]      # current frame
        self.B = [np.zeros((h, w * 3), np.float32) for h, w in shapes[:-1]]  # best coefficients
        self.S = [np.full((h, w), -1.0, np.float32) for h, w in shapes[:-1]]  # their energy
        self.top = np.zeros((shapes[-1][0], shapes[-1][1] * 3), np.float32)
        self.dl = 0
        if depth_size:
            while self.dl < self.nl - 1 and max(shapes[self.dl]) > depth_size * 1.5:
                self.dl += 1
        dh, dw = shapes[self.dl]
        self.idx = np.zeros((dh, dw) if depth_size else (1, 1), np.uint8)
        self.esum = np.zeros((dh, dw) if depth_size else (1, 1), np.float32)
        self._no_idx = np.zeros((1, 1), np.uint8)
        self._no_sum = np.zeros((1, 1), np.float32)
        self.count = 0

    @property
    def frame(self):
        """Level-0 buffer for the next frame: (H, W*3) float32."""
        return self.G[0]

    def add(self, k):
        """Merge the frame in self.frame (as frame number k)."""
        for l in range(self.nl):
            _par(_k_reduce, self.shapes[l + 1][0], self.G[l], self.G[l + 1], min_rows=8)
        for l in range(self.nl):
            here = l == self.dl
            _par(_k_merge, self.shapes[l][0], self.G[l + 1], self.G[l], self.S[l], self.B[l],
                 self.idx if here else self._no_idx, self.esum if here else self._no_sum, min(k, 255), min_rows=8)
        _k_add(self.top, self.G[-1], 0, self.top.shape[0])
        self.count += 1

    def depth(self):
        """-> (frame index per pixel (h, w) uint8, confidence (h, w) float32: the winning frame's
        contrast over the average frame's; about 1-2 where no frame is sharper than the others)."""
        if self.idx.shape[0] <= 1 or not self.count:
            return None, None
        mean = self.esum * f4(1.0 / self.count)
        return self.idx, self.S[self.dl] / np.maximum(mean, f4(1e-12))

    def render(self, level=0, out=None):
        """Reconstruct the merge so far down to `level` -> (h, w*3) float32 (a new array)."""
        img = self.top * f4(1.0 / max(self.count, 1))
        for l in range(self.nl - 1, level - 1, -1):
            nxt = np.empty_like(self.B[l]) if (out is None or l != level) else out
            _par(_k_expand, self.shapes[l][0], img, self.B[l], nxt, f4(1.0), min_rows=8)
            img = nxt
        return img

    def finish(self):
        """Final reconstruction, in place in the coefficient buffers -> (H, W*3) float32."""
        img = self.top * f4(1.0 / max(self.count, 1))
        for l in range(self.nl - 1, -1, -1):
            _par(_k_expand, self.shapes[l][0], img, self.B[l], self.B[l], f4(1.0), min_rows=8)
            img = self.B[l]
        return img


# =========================================================================== driver

@dataclass
class Options:
    align: bool = True
    colorspace: str = "srgb"        # NEF only
    look: str = "camera"            # NEF only
    compress: bool = False
    preview_size: int = 1600        # long edge of the progress previews (0 = none)


@dataclass
class Result:
    path: Path | None = None
    image: np.ndarray | None = None          # (H, W, 3) uint16
    preview: np.ndarray | None = None        # small (h, w, 3) uint8
    depth: np.ndarray | None = None          # small (h, w, 3) uint8 depth map picture
    ends: tuple = (0.0, 0.0)                 # share of the sharp detail found in the first / last frame
    reference: int = 0
    seconds: float = 0.0
    timings: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)
    fits: list = field(default_factory=list)
    gains: list = field(default_factory=list)
    maps: list = field(default_factory=list)


def default_output(paths, out_dir=None):
    """'<folder>/Stacked/DSC_0005-0044 stacked.tif' (never an existing file)."""
    paths = [Path(p) for p in paths]
    first, last = paths[0], paths[-1]
    d = Path(out_dir) if out_dir else first.parent / OUT_SUBFOLDER
    a, b = first.stem, last.stem
    if a == b:
        name = a
    else:
        pre = os.path.commonprefix([a, b])
        while pre and pre[-1].isdigit():
            pre = pre[:-1]
        name = f"{a}-{b[len(pre):]}"
    base = d / f"{name} stacked.tif"
    dst, n = base, 2
    while dst.exists():
        dst = base.with_name(f"{name} stacked {n}.tif")
        n += 1
    return dst


def _avail_ram():
    try:
        import ctypes

        class MS(ctypes.Structure):
            _fields_ = [("len", ctypes.c_ulong), ("load", ctypes.c_ulong),
                        ("total", ctypes.c_ulonglong), ("avail", ctypes.c_ulonglong),
                        ("tp", ctypes.c_ulonglong), ("ap", ctypes.c_ulonglong),
                        ("tv", ctypes.c_ulonglong), ("av", ctypes.c_ulonglong),
                        ("ave", ctypes.c_ulonglong)]
        ms = MS()
        ms.len = ctypes.sizeof(MS)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
            return int(ms.avail)
    except Exception:
        pass
    return 4 << 30


def depth_picture(pyr, n, preview):
    """The depth map as a picture like the Photograph tab's stack preview: first frame blue through
    green to last frame red, shaded by the result; grey where no frame was clearly the sharpest.
    -> ((h, w, 3) uint8, (share of detail sharpest in the first frame, ... in the last))."""
    from PIL import Image, ImageFilter
    from .camera import PEAK_RATIO, depth_image, range_ends
    idx, conf = pyr.depth()
    if idx is None:
        return None, (0.0, 0.0)
    d = np.asarray(Image.fromarray(idx).filter(ImageFilter.MedianFilter(5)))
    sure = ((conf >= min(PEAK_RATIO - 1.0, 1 + 0.2 * (n - 1))) * 255).astype(np.uint8)
    sure = np.asarray(Image.fromarray(sure).filter(ImageFilter.MedianFilter(5))) > 0
    h, w = d.shape
    fused = np.asarray(Image.fromarray(preview).resize((w, h), Image.BILINEAR))
    return depth_image(d, n, fused, sure), range_ends(d, n, sure)


def _small_u8(img, H, W, size):
    """(h, w*3) float32 at any pyramid level -> uint8 (h', w', 3) with long edge <= size."""
    h = img.shape[0]
    w = img.shape[1] // 3
    step = max(1, math.ceil(max(h, w) / size))
    a = img.reshape(h, w, 3)[::step, ::step]
    a = np.ascontiguousarray(a).reshape(a.shape[0], a.shape[1] * 3)
    out = np.empty(a.shape, np.uint8)
    _k_to_u8(a, out, f4(1.0), 0, a.shape[0])
    return out.reshape(a.shape[0], -1, 3)


def stack(paths, out_path=None, opts=None, on_progress=None, on_preview=None, cancel=None,
          conv=None, save=True):
    """Focus-stack `paths` (in focus order) into one 16-bit TIFF.

    on_progress(phase, done, total) with phase in read | align | merge | save.
    on_preview(uint8 (h, w, 3), (W, H)) gets the merge so far (small) a few times a second.
    Returns a Result.  Raises StackError (message for the user) or Cancelled."""
    opts = opts or Options()
    paths = [Path(p) for p in paths]
    n = len(paths)
    if n < 2:
        raise StackError("Add at least two photos to stack.")
    if n > 255:
        raise StackError("At most 255 photos can be stacked at once.")
    t_start = time.perf_counter()
    res = Result()
    tm = res.timings
    prog = on_progress or (lambda *a: None)
    stop = cancel or threading.Event()

    def check():
        if stop.is_set():
            raise Cancelled()

    if any(is_raw(p) for p in paths):
        conv = conv or _converter()
    warmup()

    # ------------------------------------------------ pass 1: read, gray pyramids, align
    frames, grays, smalls, iccs = {}, {}, {}, {}
    shape = [None, ""]
    lock = threading.Lock()
    keep = [True]
    fits = [None] * (n - 1)
    tones = [None] * (n - 1)
    align_futs = {}
    apool = develop.pool()

    def fit(i):
        ft = align_pair(grays[i - 1], grays[i], shape[0])
        fits[i - 1] = ft
        if ft.ok:
            tones[i - 1] = fit_tone(smalls[i - 1], smalls[i], ft.p, shape[0])

    def read(k):
        if stop.is_set():
            return
        try:
            rgb, icc = read_rgb(paths[k], opts.colorspace, opts.look, conv)
        except Exception as e:
            raise StackError(f"Could not read {paths[k].name}: {e}") from e
        g = gray_pyramid(rgb, parallel=False) if opts.align else None
        sm = small_rgb(rgb, parallel=False) if opts.align else None
        with lock:
            if shape[0] is None:
                shape[0], shape[1] = rgb.shape[:2], paths[k].name
                keep[0] = n * rgb.nbytes < 0.5 * _avail_ram()
            elif rgb.shape[:2] != shape[0]:
                raise StackError(f"{paths[k].name} is {rgb.shape[1]} x {rgb.shape[0]} pixels but "
                                 f"{shape[1]} is {shape[0][1]} x {shape[0][0]}: "
                                 "all photos must be the same size.")
            if keep[0]:
                frames[k] = rgb
            iccs[k] = icc
            grays[k] = g
            smalls[k] = sm
            if opts.align:
                for i in (k, k + 1):
                    if 1 <= i < n and i - 1 in grays and i in grays and i not in align_futs:
                        align_futs[i] = apool.submit(fit, i)

    t0 = time.perf_counter()
    cpus = os.cpu_count() or 4
    readers = convert.default_workers(cpus) if conv is not None else max(2, min(8, cpus // 3))
    readers = max(1, min(readers, n))
    done = 0
    prog("read", 0, n)
    ex = ThreadPoolExecutor(readers, thread_name_prefix="stack-read")
    try:
        futs = [ex.submit(read, k) for k in range(n)]
        for f in futs:
            f.result()
            done += 1
            prog("read", done, n)
            check()
    except BaseException:
        stop.set()                  # the other readers give up quickly
        raise
    finally:
        ex.shutdown(wait=True, cancel_futures=True)
    tm["read"] = time.perf_counter() - t0
    check()

    t0 = time.perf_counter()
    if opts.align:
        prog("align", 0, n - 1)
        for i in range(1, n):
            align_futs[i].result()
            prog("align", i, n - 1)
            check()
        bad = [i for i, ft in enumerate(fits, 1) if not ft.ok]
        if bad:
            res.warnings.append("Could not align " + ", ".join(paths[i].name for i in bad[:5])
                                + (" ..." if len(bad) > 5 else "") + " with the photo before it, "
                                "so it was used as it is.")
        maps, luts, ref = chain(fits, tones)
    else:
        maps, luts, ref = [np.eye(3)] * n, [IDENTITY_LUT] * n, 0
    res.fits, res.maps, res.reference = fits, maps, ref
    res.gains = [float(lt[LUT_N // 2]) / 0.5 for lt in luts]
    grays.clear()
    smalls.clear()
    tm["align"] = time.perf_counter() - t0

    # ------------------------------------------------ pass 2: warp + merge
    t0 = time.perf_counter()
    H, W = shape[0]
    pyr = Pyramid(H, W)
    prev_level = 0
    if opts.preview_size:
        while prev_level < pyr.nl and max(pyr.shapes[prev_level]) > opts.preview_size * 1.5:
            prev_level += 1
    cx, cy = W / 2.0, H / 2.0
    prefetch = ThreadPoolExecutor(3, thread_name_prefix="stack-reread") if not keep[0] else None
    pending = {}

    def get(k):
        if k in frames:
            return frames.pop(k)
        for j in range(k, min(k + 3, n)):
            if j not in pending and j not in frames:
                pending[j] = prefetch.submit(read_rgb, paths[j], opts.colorspace, opts.look, conv)
        return pending.pop(k).result()[0]

    last_prev = 0.0
    prog("merge", 0, n)
    try:
        for k in range(n):
            check()
            rgb = get(k)
            A = maps[k]
            Av = np.array([A[0, 0], A[0, 1], A[0, 2], A[1, 0], A[1, 1], A[1, 2]], np.float64)
            _par(_k_warp, H, rgb.reshape(H, W * 3), pyr.frame, Av, luts[k], cx, cy, min_rows=8)
            del rgb
            pyr.add(k)
            prog("merge", k + 1, n)
            now = time.perf_counter()
            if on_preview and opts.preview_size and (now - last_prev > 0.35 or k + 1 == n):
                on_preview(_small_u8(pyr.render(prev_level), H, W, opts.preview_size), (W, H))
                last_prev = time.perf_counter()
    finally:
        if prefetch is not None:
            prefetch.shutdown(wait=False, cancel_futures=True)
        frames.clear()
    tm["merge"] = time.perf_counter() - t0

    # ------------------------------------------------ result
    t0 = time.perf_counter()
    check()
    img = pyr.finish()
    out = np.empty((H, W * 3), np.uint16)
    _par(_k_to_u16, H, img, out, f4(1.0), min_rows=8)
    res.image = out.reshape(H, W, 3)
    if opts.preview_size:
        res.preview = _small_u8(img, H, W, opts.preview_size)
        try:
            res.depth, res.ends = depth_picture(pyr, n, res.preview)
        except Exception:            # a nicety: never lose the stack over it
            res.depth, res.ends = None, (0.0, 0.0)
    del pyr, img
    tm["finish"] = time.perf_counter() - t0
    if save:
        check()
        t0 = time.perf_counter()
        prog("save", 0, 1)
        dst = Path(out_path) if out_path else default_output(paths)
        dst.parent.mkdir(parents=True, exist_ok=True)
        meta = exif.read_metadata(paths[ref])
        icc = iccs.get(ref) or next((v for v in iccs.values() if v), None)
        tiffio.write_tiff(dst, res.image, compress=opts.compress, icc=icc,
                          meta=meta, software=SOFTWARE, pool=develop.pool())
        res.path = dst
        prog("save", 1, 1)
        tm["save"] = time.perf_counter() - t0
    res.seconds = time.perf_counter() - t_start
    return res


_warm = False
_warm_lock = threading.Lock()


def warmup():
    """Compile (or load from the cache) every kernel on tiny images."""
    with _warm_lock:
        _warmup()


def _warmup():
    global _warm
    if _warm:
        return
    rgb = np.random.default_rng(0).integers(0, 65535, (80, 96, 3)).astype(np.uint16)
    g = gray_pyramid(rgb, (2, 4), parallel=False)
    align_pair(g, g, (80, 96), factors=(2, 4))
    sm = small_rgb(rgb, 4, parallel=False)
    fit_tone(sm, sm, np.array([0.0, 0, 0, 0, 1.0]), (80, 96), f=4, bins=4)
    pyr = Pyramid(80, 96)
    _k_warp(rgb.reshape(80, 288), pyr.frame, np.array([1.0, 0, 0, 0, 1.0, 0]), IDENTITY_LUT, 48.0, 40.0, 0, 80)
    pyr.add(0)
    pyr.render(1)
    img = pyr.finish()
    _k_to_u16(img, np.empty((80, 288), np.uint16), f4(1.0), 0, 80)
    _small_u8(img, 80, 96, 50)
    _warm = True
