"""Bayer demosaic + colour pipeline, compiled to native SIMD code with Numba.

One fused pass per tile does:
    black subtraction -> white balance -> highlight clip -> RCD demosaic
    -> camera-to-output colour matrix -> transfer curve (LUT) -> 16-bit output (+rotation)

RCD = "Ratio Corrected Demosaicing" by Luis Sanz Rodriguez (v2.3), the default
demosaicer in RawTherapee and darktable.  Tiles carry a 12 px apron, so every
output pixel sees exactly the neighbourhood it would see in an untiled run (the
RCD dependency chain reaches 10 px).  Image borders are mirror-reflected, which
preserves the 2x2 CFA phase, so border pixels use the very same algorithm.

Performance notes (why the code looks the way it does):
* Tile buffers are flat 1-D float32 arrays with a compile-time row stride S, and
  all indices are unsigned.  That removes Numba's negative-index wrap checks and
  lets LLVM prove there is no aliasing, so the loops compile to 8-wide AVX code.
* RCD only needs some values at some CFA sites.  Instead of stride-2 loops (which
  do not vectorise) every pixel is computed and the right one is blended in by
  CFA parity - twice the arithmetic, ~4x faster.
* Every kernel releases the GIL, so bands of one image, and several images,
  run truly in parallel on plain Python threads.
"""
import numpy as np
from numba import njit

APRON = 12                     # even (keeps CFA phase) and >= 10 (RCD reach)
TILE_W = 512                   # tile width; even
_S = TILE_W + 2 * APRON + 8    # row stride of the tile buffers (544)

f4 = np.float32
u8 = np.uint64
EPS = f4(1e-5)
EPSSQ = f4(1e-10)
F0, F1, F05, F025 = f4(0.0), f4(1.0), f4(0.5), f4(0.25)
F0125, F00625, F3, F6 = f4(0.125), f4(0.0625), f4(3.0), f4(6.0)
F65535 = f4(65535.0)
S = u8(_S)
S2, S3, S4 = u8(2 * _S), u8(3 * _S), u8(4 * _S)
U0, U1, U2, U3, U4 = u8(0), u8(1), u8(2), u8(3), u8(4)

_jit = dict(cache=True, nogil=True, fastmath=True, boundscheck=False, error_model="numpy")


@njit(inline="always", **_jit)
def _reflect(i, n):
    if i < 0:
        i = -i
    if i >= n:
        i = 2 * (n - 1) - i
    return i


@njit(inline="always", **_jit)
def _clip01(v):
    return min(max(v, F0), F1)


@njit(inline="always", **_jit)
def _pick(vn, vc):
    """RCD's refined discrimination: neighbourhood value if it is more decisive."""
    return vn if abs(F05 - vc) < abs(F05 - vn) else vc


@njit(**_jit)
def _load(raw, cfa, R, Bl, y0, x0, TH, TW, blk, mul, even_row_is_r, odd_row_is_r):
    """Copy the tile (+apron) out of the mosaic, normalised to [0, 1].
    Also seeds each row's own non-green colour plane with the CFA samples."""
    H, W = raw.shape
    B = APRON
    inside = y0 - B >= 0 and x0 - B >= 0 and y0 - B + TH <= H and x0 - B + TW <= W
    for i in range(TH):
        gy = _reflect(y0 - B + i, H)
        p = (i & 1) * 2
        b0 = blk[p]; b1 = blk[p + 1]
        m0 = mul[p]; m1 = mul[p + 1]
        rrow = raw[gy]
        base = u8(i) * S
        if inside:
            xb = u8(x0 - B)
            for jj in range(TW):
                j = u8(jj)
                odd = (j & U1) == U1
                v = (f4(rrow[xb + j]) - (b1 if odd else b0)) * (m1 if odd else m0)
                cfa[base + j] = _clip01(v)
        else:
            for jj in range(TW):
                j = u8(jj)
                gx = _reflect(x0 - B + jj, W)
                if jj & 1:
                    cfa[base + j] = _clip01((f4(rrow[gx]) - b1) * m1)
                else:
                    cfa[base + j] = _clip01((f4(rrow[gx]) - b0) * m0)
        is_r = even_row_is_r if (i & 1) == 0 else odd_row_is_r
        own = R if is_r else Bl
        for jj in range(TW):
            j = u8(jj)
            own[base + j] = cfa[base + j]


@njit(**_jit)
def _vh_dir(cfa, bufA, bufB, VH, TH, TW):
    # step 1.1: squared vertical / horizontal high-pass on colour differences
    for i in range(3, TH - 3):
        base = u8(i) * S
        for jj in range(3, TW - 3):
            x = base + u8(jj)
            c6 = F6 * cfa[x]
            a = (cfa[x - S3] - cfa[x - S] - cfa[x + S] + cfa[x + S3]) - F3 * (cfa[x - S2] + cfa[x + S2]) + c6
            b = (cfa[x - U3] - cfa[x - U1] - cfa[x + U1] + cfa[x + U3]) - F3 * (cfa[x - U2] + cfa[x + U2]) + c6
            bufA[x] = a * a
            bufB[x] = b * b
    # step 1.2: V/H directional discrimination
    for i in range(4, TH - 4):
        base = u8(i) * S
        for jj in range(4, TW - 4):
            x = base + u8(jj)
            vs = max(EPSSQ, bufA[x - S] + bufA[x] + bufA[x + S])
            hs = max(EPSSQ, bufB[x - U1] + bufB[x] + bufB[x + U1])
            VH[x] = vs / (vs + hs)


@njit(**_jit)
def _green(cfa, LP, VH, G, TH, TW, ng0, ng1):
    # step 2.1: low-pass filter (only used at R/B sites; computed everywhere)
    for i in range(2, TH - 2):
        base = u8(i) * S
        for jj in range(2, TW - 2):
            x = base + u8(jj)
            LP[x] = F025 * cfa[x] \
                + F0125 * (cfa[x - S] + cfa[x + S] + cfa[x - U1] + cfa[x + U1]) \
                + F00625 * (cfa[x - S - U1] + cfa[x - S + U1] + cfa[x + S - U1] + cfa[x + S + U1])
    # step 3: green at R/B sites; green sites keep their sample
    for i in range(4, TH - 4):
        js = ng0 if (i & 1) == 0 else ng1
        base = u8(i) * S
        for jj in range(4, TW - 4):
            j = u8(jj)
            x = base + j
            disc = _pick(F025 * (VH[x - S - U1] + VH[x - S + U1] + VH[x + S - U1] + VH[x + S + U1]), VH[x])
            c0 = cfa[x]
            cn1 = cfa[x - S]; cs1 = cfa[x + S]; cw1 = cfa[x - U1]; ce1 = cfa[x + U1]
            cn2 = cfa[x - S2]; cs2 = cfa[x + S2]; cw2 = cfa[x - U2]; ce2 = cfa[x + U2]
            ns = abs(cn1 - cs1)
            we = abs(cw1 - ce1)
            n_grad = EPS + ns + abs(c0 - cn2) + abs(cn1 - cfa[x - S3]) + abs(cn2 - cfa[x - S4])
            s_grad = EPS + ns + abs(c0 - cs2) + abs(cs1 - cfa[x + S3]) + abs(cs2 - cfa[x + S4])
            w_grad = EPS + we + abs(c0 - cw2) + abs(cw1 - cfa[x - U3]) + abs(cw2 - cfa[x - U4])
            e_grad = EPS + we + abs(c0 - ce2) + abs(ce1 - cfa[x + U3]) + abs(ce2 - cfa[x + U4])
            lc = LP[x]
            ln = LP[x - S2]; ls = LP[x + S2]; lw = LP[x - U2]; le = LP[x + U2]
            n_est = cn1 * (F1 + (lc - ln) / (EPS + lc + ln))
            s_est = cs1 * (F1 + (lc - ls) / (EPS + lc + ls))
            w_est = cw1 * (F1 + (lc - lw) / (EPS + lc + lw))
            e_est = ce1 * (F1 + (lc - le) / (EPS + lc + le))
            v_est = (s_grad * n_est + n_grad * s_est) / (n_grad + s_grad)
            h_est = (w_grad * e_est + e_grad * w_est) / (e_grad + w_grad)
            g = _clip01(disc * h_est + (F1 - disc) * v_est)
            G[x] = g if (j & U1) == js else c0


@njit(**_jit)
def _rb_at_rb(cfa, bufA, bufB, PQ, R, G, Bl, TH, TW, even_row_is_r, odd_row_is_r):
    # step 4.1: squared P/Q diagonal high-pass (only used at R/B sites)
    for i in range(3, TH - 3):
        base = u8(i) * S
        for jj in range(3, TW - 3):
            x = base + u8(jj)
            c6 = F6 * cfa[x]
            a = (cfa[x - S3 - U3] - cfa[x - S - U1] - cfa[x + S + U1] + cfa[x + S3 + U3]) \
                - F3 * (cfa[x - S2 - U2] + cfa[x + S2 + U2]) + c6
            b = (cfa[x - S3 + U3] - cfa[x - S + U1] - cfa[x + S - U1] + cfa[x + S3 - U3]) \
                - F3 * (cfa[x - S2 + U2] + cfa[x + S2 - U2]) + c6
            bufA[x] = a * a
            bufB[x] = b * b
    # step 4.2: P/Q diagonal discrimination
    for i in range(4, TH - 4):
        base = u8(i) * S
        for jj in range(4, TW - 4):
            x = base + u8(jj)
            ps = max(EPSSQ, bufA[x - S - U1] + bufA[x] + bufA[x + S + U1])
            qs = max(EPSSQ, bufB[x - S + U1] + bufB[x] + bufB[x + S - U1])
            PQ[x] = ps / (ps + qs)
    # step 4.3: the missing one of R/B at R/B sites (garbage at G sites, never read)
    for i in range(4, TH - 4):
        is_r = even_row_is_r if (i & 1) == 0 else odd_row_is_r
        C = Bl if is_r else R
        base = u8(i) * S
        for jj in range(4, TW - 4):
            x = base + u8(jj)
            disc = _pick(F025 * (PQ[x - S - U1] + PQ[x - S + U1] + PQ[x + S - U1] + PQ[x + S + U1]), PQ[x])
            gc = G[x]
            cnw = C[x - S - U1]; cne = C[x - S + U1]; csw = C[x + S - U1]; cse = C[x + S + U1]
            d1 = abs(cnw - cse)
            d2 = abs(cne - csw)
            nw_grad = EPS + d1 + abs(cnw - C[x - S3 - U3]) + abs(gc - G[x - S2 - U2])
            ne_grad = EPS + d2 + abs(cne - C[x - S3 + U3]) + abs(gc - G[x - S2 + U2])
            sw_grad = EPS + d2 + abs(csw - C[x + S3 - U3]) + abs(gc - G[x + S2 - U2])
            se_grad = EPS + d1 + abs(cse - C[x + S3 + U3]) + abs(gc - G[x + S2 + U2])
            nw_est = cnw - G[x - S - U1]
            ne_est = cne - G[x - S + U1]
            sw_est = csw - G[x + S - U1]
            se_est = cse - G[x + S + U1]
            p_est = (nw_grad * se_est + se_grad * nw_est) / (nw_grad + se_grad)
            q_est = (ne_grad * sw_est + sw_grad * ne_est) / (ne_grad + sw_grad)
            C[x] = _clip01(gc + (F1 - disc) * p_est + disc * q_est)


@njit(inline="always", **_jit)
def _rb_at_g_one(C, x, gc, g_n, g_s, g_w, g_e, dn, ds, dw, de, disc):
    """Step 4.4 for one colour plane at a green site."""
    cn = C[x - S]; cs = C[x + S]; cw = C[x - U1]; ce = C[x + U1]
    sn = abs(cn - cs)
    ew = abs(cw - ce)
    n_grad = EPS + dn + abs(cn - C[x - S3]) + sn
    s_grad = EPS + ds + abs(cs - C[x + S3]) + sn
    w_grad = EPS + dw + abs(cw - C[x - U3]) + ew
    e_grad = EPS + de + abs(ce - C[x + U3]) + ew
    v_est = (n_grad * (cs - g_s) + s_grad * (cn - g_n)) / (n_grad + s_grad)
    h_est = (e_grad * (cw - g_w) + w_grad * (ce - g_e)) / (e_grad + w_grad)
    return _clip01(gc + (F1 - disc) * v_est + disc * h_est)


@njit(**_jit)
def _finish(R, G, Bl, VH, idx, out, y0, x0, th, tw, H, W, mat, lut, flip, ng0, ng1):
    """Step 4.4 (R/B at green sites) fused with colour matrix, curve and store."""
    B = APRON
    m00 = mat[0]; m01 = mat[1]; m02 = mat[2]
    m10 = mat[3]; m11 = mat[4]; m12 = mat[5]
    m20 = mat[6]; m21 = mat[7]; m22 = mat[8]
    w3 = u8(3)
    for i in range(B, B + th):
        js = ng0 if (i & 1) == 0 else ng1            # parity of R/B columns on this row
        base = u8(i) * S
        for jj in range(B, B + tw):
            j = u8(jj)
            x = base + j
            gc = G[x]
            g_n = G[x - S]; g_s = G[x + S]; g_w = G[x - U1]; g_e = G[x + U1]
            dn = abs(gc - G[x - S2]); ds = abs(gc - G[x + S2])
            dw = abs(gc - G[x - U2]); de = abs(gc - G[x + U2])
            disc = _pick(F025 * (VH[x - S - U1] + VH[x - S + U1] + VH[x + S - U1] + VH[x + S + U1]), VH[x])
            ri = _rb_at_g_one(R, x, gc, g_n, g_s, g_w, g_e, dn, ds, dw, de, disc)
            bi = _rb_at_g_one(Bl, x, gc, g_n, g_s, g_w, g_e, dn, ds, dw, de, disc)
            green_site = (j & U1) != js
            r = ri if green_site else R[x]
            b = bi if green_site else Bl[x]
            o0 = _clip01(m00 * r + m01 * gc + m02 * b)
            o1 = _clip01(m10 * r + m11 * gc + m12 * b)
            o2 = _clip01(m20 * r + m21 * gc + m22 * b)
            k = (j - u8(B)) * w3
            idx[k] = np.int32(o0 * F65535 + F05)
            idx[k + U1] = np.int32(o1 * F65535 + F05)
            idx[k + U2] = np.int32(o2 * F65535 + F05)
        y = y0 + i - B
        if flip == 0:
            orow = out[y]
            for jj in range(tw):
                k = u8(jj) * w3
                xo = u8(x0 + jj)
                orow[xo, 0] = lut[idx[k]]
                orow[xo, 1] = lut[idx[k + U1]]
                orow[xo, 2] = lut[idx[k + U2]]
        else:
            for jj in range(tw):
                k = u8(jj) * w3
                xx = x0 + jj
                if flip == 3:
                    oy = H - 1 - y; ox = W - 1 - xx
                elif flip == 6:
                    oy = xx; ox = H - 1 - y
                else:
                    oy = W - 1 - xx; ox = y
                out[oy, ox, 0] = lut[idx[k]]
                out[oy, ox, 1] = lut[idx[k + U1]]
                out[oy, ox, 2] = lut[idx[k + U2]]


@njit(**_jit)
def process_band(raw, out, y0, y1, blk, mul, cpat, mat, lut, flip):
    """Demosaic rows [y0, y1) of `raw` and write finished pixels into `out`.

    raw  : (H, W) uint16 Bayer mosaic
    out  : (H, W, 3) uint16, or (W, H, 3) when flip is 5/6
    blk  : (4,) float32 black level per 2x2 CFA position (index = 2*(y&1) + (x&1))
    mul  : (4,) float32 white-balance gain / (white - black) per CFA position
    cpat : (4,) int64 colour per CFA position (0=R, 1=G, 2=B)
    mat  : (9,) float32 row-major 3x3 camera-RGB -> output-RGB matrix
    lut  : (65536,) uint16 transfer curve, linear 16-bit -> encoded 16-bit
    flip : 0 none, 3 = 180 deg, 5 = 90 deg CCW, 6 = 90 deg CW (LibRaw convention)
    y0 must be even.
    """
    H, W = raw.shape
    B = APRON
    th = y1 - y0
    TH = th + 2 * B
    n = TH * _S
    cfa = np.zeros(n, np.float32)
    bufA = np.zeros(n, np.float32)
    bufB = np.zeros(n, np.float32)
    VH = np.zeros(n, np.float32)
    LP = np.zeros(n, np.float32)       # low-pass, later P/Q direction
    R = np.zeros(n, np.float32)
    G = np.zeros(n, np.float32)
    Bl = np.zeros(n, np.float32)
    idx = np.zeros(3 * _S, np.int32)
    ng0 = U0 if cpat[0] != 1 else U1   # column parity of R/B sites on even rows
    ng1 = U0 if cpat[2] != 1 else U1   # ... and on odd rows
    even_row_is_r = cpat[int(ng0)] == 0
    odd_row_is_r = cpat[2 + int(ng1)] == 0
    for x0 in range(0, W, TILE_W):
        tw = min(TILE_W, W - x0)
        TW = tw + 2 * B
        _load(raw, cfa, R, Bl, y0, x0, TH, TW, blk, mul, even_row_is_r, odd_row_is_r)
        _vh_dir(cfa, bufA, bufB, VH, TH, TW)
        _green(cfa, LP, VH, G, TH, TW, ng0, ng1)
        _rb_at_rb(cfa, bufA, bufB, LP, R, G, Bl, TH, TW, even_row_is_r, odd_row_is_r)
        _finish(R, G, Bl, VH, idx, out, y0, x0, th, tw, H, W, mat, lut, flip, ng0, ng1)


def output_shape(h, w, flip):
    return (w, h, 3) if flip in (5, 6) else (h, w, 3)


def develop(raw, blk, mul, cpat, mat, lut, flip=0, pool=None, band=64):
    """Run the full pipeline on a (H, W) uint16 Bayer mosaic. Returns (H', W', 3) uint16.

    If `pool` (a concurrent.futures executor) is given, bands run in parallel;
    the Numba kernel releases the GIL so threads scale across cores.
    """
    raw = np.ascontiguousarray(raw)
    h, w = raw.shape
    if h < 32 or w < 32:
        raise ValueError("image too small")
    band = max(2, band - (band & 1))
    out = np.empty(output_shape(h, w, flip), np.uint16)
    args = (np.asarray(blk, np.float32), np.asarray(mul, np.float32),
            np.asarray(cpat, np.int64), np.asarray(mat, np.float32).reshape(9),
            np.asarray(lut, np.uint16), int(flip))
    starts = range(0, h, band)
    if pool is None:
        for y0 in starts:
            process_band(raw, out, y0, min(y0 + band, h), *args)
    else:
        futs = [pool.submit(process_band, raw, out, y0, min(y0 + band, h), *args) for y0 in starts]
        for f in futs:
            f.result()
    return out


def warmup():
    """Compile (or load from cache) the kernel on a tiny image."""
    raw = np.full((64, 64), 1000, np.uint16)
    develop(raw, [0] * 4, [1 / 4095.0] * 4, [0, 1, 1, 2], np.eye(3),
            np.arange(65536, dtype=np.uint16))
