"""Demosaic kernel: correctness on synthetic images with known ground truth."""
import numpy as np
import pytest

from nef2tif import demosaic

PATTERNS = {            # colour per 2x2 position: (0,0) (0,1) (1,0) (1,1); 0=R 1=G 2=B
    "RGGB": [0, 1, 1, 2],
    "BGGR": [2, 1, 1, 0],
    "GRBG": [1, 0, 2, 1],
    "GBRG": [1, 2, 0, 1],
}
LINEAR = np.arange(65536, dtype=np.uint16)
WHITE = 4095.0


def scene(h, w, seed=0):
    """Natural-ish linear RGB in [0,1]: smooth colour gradients, soft blobs, a few edges."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w].astype(np.float64)
    img = np.zeros((h, w, 3))
    for c in range(3):
        img[..., c] = 0.35 + 0.25 * np.sin(x / (37 + 9 * c) + c) * np.cos(y / (53 - 7 * c))
    for _ in range(12):
        cy, cx, r = rng.uniform(0, h), rng.uniform(0, w), rng.uniform(10, 60)
        col = rng.uniform(0.05, 0.9, 3)
        m = np.clip(1.2 - np.hypot(y - cy, x - cx) / r, 0, 1)[..., None]
        img = img * (1 - m) + col * m
    img[h // 3: h // 3 + 40, :, :] *= 0.4                      # horizontal edge band
    img[:, w // 2:w // 2 + 3, :] = [0.9, 0.85, 0.8]             # thin vertical line
    return np.clip(img, 0, 1)


def mosaic(img, pat):
    h, w, _ = img.shape
    raw = np.zeros((h, w), np.float64)
    for p, c in enumerate(pat):
        raw[p // 2::2, p % 2::2] = img[p // 2::2, p % 2::2, c]
    return np.round(raw * WHITE).astype(np.uint16)


def run(raw, pat, **kw):
    return demosaic.develop(raw, [0] * 4, [1 / WHITE] * 4, pat, np.eye(3), LINEAR, **kw)


def bilinear(raw, pat):
    """Reference: plain bilinear demosaic (numpy), for a quality baseline."""
    from numpy.lib.stride_tricks import sliding_window_view as swv
    h, w = raw.shape
    v = raw.astype(np.float64) / WHITE
    out = np.zeros((h, w, 3))
    for c in range(3):
        mask = np.zeros((h, w))
        for p, cc in enumerate(pat):
            if cc == c:
                mask[p // 2::2, p % 2::2] = 1
        k = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], float)
        pv, pm = np.pad(v * mask, 1, mode="reflect"), np.pad(mask, 1, mode="reflect")
        num = (swv(pv, (3, 3)) * k).sum((-1, -2))
        den = (swv(pm, (3, 3)) * k).sum((-1, -2))
        out[..., c] = np.where(mask > 0, v, num / den)
    return out


def psnr(a, b):
    return 10 * np.log10(1.0 / np.mean((a - b) ** 2))


@pytest.mark.parametrize("name", list(PATTERNS))
def test_rcd_reconstructs_scene_for_every_cfa_layout(name):
    pat = PATTERNS[name]
    gt = scene(300, 420)
    raw = mosaic(gt, pat)
    out = run(raw, pat).astype(np.float64) / 65535
    inner = (slice(4, -4), slice(4, -4))
    p_rcd = psnr(out[inner], gt[inner])
    p_bil = psnr(bilinear(raw, pat)[inner], gt[inner])
    assert p_rcd > 38, p_rcd
    assert p_rcd > p_bil + 2, (p_rcd, p_bil)     # clearly better than bilinear


def test_cfa_samples_are_preserved_exactly():
    pat = PATTERNS["RGGB"]
    raw = mosaic(scene(128, 160), pat)
    out = run(raw, pat)
    for p, c in enumerate(pat):
        expect = np.round(raw[p // 2::2, p % 2::2] / WHITE * 65535)
        got = out[p // 2::2, p % 2::2, c].astype(np.float64)
        assert np.abs(got - expect).max() <= 1


def test_flat_field_stays_flat_with_white_balance():
    # a grey card shot under a reddish light: WB gains must neutralise it exactly
    gains = np.array([2.0, 1.0, 1.0, 1.5])            # RGGB positions
    black = 150.0
    raw = np.empty((96, 128), np.uint16)
    level = 800.0
    for p in range(4):
        raw[p // 2::2, p % 2::2] = np.round(black + level / gains[p])
    mul = gains / (WHITE - black)
    out = demosaic.develop(raw, [black] * 4, mul, PATTERNS["RGGB"], np.eye(3), LINEAR)
    vals = out.reshape(-1, 3)
    assert np.ptp(vals, axis=0).max() <= 2              # flat
    assert np.ptp(vals.mean(0)) <= 40                    # neutral (rounding of the raw levels)


def test_highlights_clip_to_white_not_magenta():
    raw = np.full((64, 64), 4095, np.uint16)             # fully saturated sensor
    mul = np.array([2.1, 1.0, 1.0, 1.5]) / WHITE
    out = demosaic.develop(raw, [0] * 4, mul, PATTERNS["RGGB"], np.eye(3), LINEAR)
    assert (out == 65535).all()


@pytest.mark.parametrize("shape", [(64, 64), (301, 517), (130, 1100), (600, 1030)])
def test_odd_sizes_and_tile_boundaries(shape):
    pat = PATTERNS["GRBG"]
    gt = scene(*shape, seed=3)
    out = run(mosaic(gt, pat), pat).astype(np.float64) / 65535
    assert out.shape == shape + (3,)
    assert psnr(out[4:-4, 4:-4], gt[4:-4, 4:-4]) > 36


def test_result_independent_of_band_size_and_threads():
    from concurrent.futures import ThreadPoolExecutor
    pat = PATTERNS["RGGB"]
    raw = mosaic(scene(400, 1200, seed=5), pat)
    ref = run(raw, pat, band=400)
    with ThreadPoolExecutor(8) as pool:
        for band in (2, 16, 38, 64, 250):
            np.testing.assert_array_equal(run(raw, pat, band=band, pool=pool), ref)


@pytest.mark.parametrize("flip,k", [(3, 2), (5, 1), (6, -1)])
def test_rotation_matches_numpy(flip, k):
    pat = PATTERNS["RGGB"]
    raw = mosaic(scene(200, 330, seed=7), pat)
    base = run(raw, pat)
    np.testing.assert_array_equal(run(raw, pat, flip=flip), np.rot90(base, k))


def test_matrix_and_curve_applied():
    pat = PATTERNS["RGGB"]
    raw = mosaic(np.full((64, 64, 3), 0.5), pat)
    swap = np.array([[0, 0, 1], [0, 1, 0], [1, 0, 0]], float) * np.array([[1.0], [0.5], [1.0]])
    v = raw[0, 0] / WHITE
    i = int(v * 65535 + 0.5)
    lut = np.full(65536, 7, np.uint16)
    lut[i - 1:i + 2] = 1234                              # tolerate +-1 float rounding
    out = demosaic.develop(raw, [0] * 4, [1 / WHITE] * 4, pat, swap, lut)
    assert set(np.unique(out[..., 0])) | set(np.unique(out[..., 2])) == {1234}
    assert set(np.unique(out[..., 1])) == {7}            # scaled by 0.5 -> a different bucket
