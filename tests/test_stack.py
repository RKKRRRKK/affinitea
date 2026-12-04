"""Focus stacking engine: alignment, brightness matching, the pyramid merge, and the whole run on a
synthetic focus bracket with known geometry, brightness and sharp bands."""
import math
import threading

import numpy as np
import pytest
import tifffile

from nef2tif import color, develop, stack, tiffio

H, W = 480, 640


@pytest.fixture(scope="module", autouse=True)
def _warm():
    stack.warmup()


def _scene(seed=0, h=H, w=W):
    """Detailed test scene in [0.05, 0.95]: fine noise texture over smooth shapes and edges."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    base = 0.5 + 0.2 * np.sin(x / 37.0) * np.cos(y / 23.0)
    tex = rng.random((h, w)).astype(np.float32)
    tex = develop.gauss(tex, 0.7) - 0.5
    img = np.stack([base + 0.6 * tex, base * 0.9 + 0.5 * tex, base * 0.7 + 0.55 * tex], -1)
    img[(x - w * 0.6) ** 2 + (y - h * 0.4) ** 2 < (h * 0.15) ** 2] *= 0.6        # a disc with a hard edge
    return np.clip(img, 0.05, 0.95).astype(np.float32)


def _blur(img, sigma):
    if sigma < 0.3:
        return img.copy()
    return np.stack([develop.gauss(np.ascontiguousarray(img[..., c]), sigma) for c in range(3)], -1)


def _warp(img, a, b, tx, ty):
    """Bilinear similarity warp (independent of the engine's kernels):
    out(X) = img(M X + t), X relative to the image centre, M = [[1+a, -b], [b, 1+a]]."""
    h, w, _ = img.shape
    cx, cy = w / 2.0, h / 2.0
    Y, X = np.mgrid[0:h, 0:w].astype(np.float64)
    X, Y = X + 0.5 - cx, Y + 0.5 - cy
    u = (1 + a) * X - b * Y + tx + cx - 0.5
    v = b * X + (1 + a) * Y + ty + cy - 0.5
    u, v = np.clip(u, 0, w - 1.001), np.clip(v, 0, h - 1.001)
    x0, y0 = u.astype(int), v.astype(int)
    fx, fy = (u - x0)[..., None], (v - y0)[..., None]
    return ((img[y0, x0] * (1 - fx) + img[y0, x0 + 1] * fx) * (1 - fy)
            + (img[y0 + 1, x0] * (1 - fx) + img[y0 + 1, x0 + 1] * fx) * fy).astype(np.float32)


def _u16(img):
    return np.round(np.clip(img, 0, 1) * 65535).astype(np.uint16)


def _bracket(n=6, breathe=0.002, drift=(0.6, -0.35), dim=0.012, seed=0):
    """A focus bracket of `_scene`: frame k is sharp in horizontal band k and blurrier the further away,
    then shrunk by (1 + breathe)^k (the field of view widens, as with focus breathing), shifted by
    k * drift and darkened by (1 - dim)^k through a curve (like an exposure change after a tone curve).
    -> (sharp scene, frames as uint16, per-frame (a, b, tx, ty) of the warp applied)."""
    scene = _scene(seed)
    y = np.clip((np.arange(H, dtype=np.float32) + 0.5) / H * n - 0.5, 0, n - 1)   # band weights sum to 1
    blurred = [_blur(scene, 1.6 * d) for d in range(n)]
    frames, geo = [], []
    for k in range(n):
        wgt = np.clip(1 - np.abs(y[:, None, None] - np.arange(n)[None, None, :]), 0, 1)   # (H, 1, n)
        img = sum(wgt[:, :, b, None] * blurred[abs(b - k)] for b in range(n))
        s = (1 + breathe) ** k              # frame k shows more of the scene: sample a larger area
        g = (s - 1, 0.0, drift[0] * k, drift[1] * k)
        img = _warp(img, *g)
        g_dim = (1 - dim) ** k
        img = img * g_dim * (1 + 0.3 * (1 - g_dim) * (1 - img))          # brighter shadows lose less
        frames.append(_u16(img))
        geo.append(g)
    return scene, frames, geo


def _write(tmp_path, frames, prefix="DSC_", start=1):
    paths = []
    icc = color.make_icc("srgb")
    for k, f in enumerate(frames):
        p = tmp_path / f"{prefix}{start + k:04d}.tif"
        tiffio.write_tiff(p, f, icc=icc)
        paths.append(p)
    return paths


def _psnr(a, b, crop=24):
    a = a[crop:-crop, crop:-crop].astype(np.float64)
    b = b[crop:-crop, crop:-crop].astype(np.float64)
    return 10 * math.log10(1.0 / np.mean((a - b) ** 2))


# ------------------------------------------------------------------ alignment

@pytest.mark.parametrize("a,b,tx,ty", [(0.004, 0.0, 3.2, -1.7), (-0.006, 0.0009, -5.5, 2.25), (0.0, 0.0, 0.4, 0.3)])
def test_align_pair_recovers_similarity(a, b, tx, ty):
    scene = _scene(1)
    T = _u16(scene)
    I = _u16(_warp(scene, *_inverse(a, b, tx, ty)))
    fit = stack.align_pair(stack.gray_pyramid(T), stack.gray_pyramid(I), (H, W))
    assert fit.ok
    # displacement error at the corners, in pixels
    err = _corner_error(fit.p, (a, b, tx, ty))
    assert err < 0.08, (fit.p, err)
    assert abs(fit.p[4] - 1) < 0.01


def _inverse(a, b, tx, ty):
    """The warp g with  warp(warp(x, g), (a, b, tx, ty)) == x  in the _warp convention
    (warp(img, p) samples img at M_p X + t_p, so applying p after g samples at M_g (M_p X + t_p) + t_g)."""
    M = np.array([[1 + a, -b], [b, 1 + a]])
    Mi = np.linalg.inv(M)
    t = -Mi @ np.array([tx, ty])
    return Mi[0, 0] - 1, Mi[1, 0], t[0], t[1]


def _corner_error(p, q):
    """Largest distance between the two similarity maps at the image corners (pixels)."""
    pts = np.array([[-W / 2, -H / 2], [W / 2, -H / 2], [-W / 2, H / 2], [W / 2, H / 2]], np.float64)
    def apply(g, X):
        a, b, tx, ty = g[:4]
        return np.stack([(1 + a) * X[:, 0] - b * X[:, 1] + tx, b * X[:, 0] + (1 + a) * X[:, 1] + ty], 1)
    return float(np.abs(apply(p, pts) - apply(q, pts)).max())


def test_align_factors():
    assert stack.align_factors((4016, 6016)) == (32, 16, 8, 4)
    assert stack.align_factors((480, 640)) == (4, 2, 1)
    assert stack.small_factor((4016, 6016)) == 8


def test_tone_fit_recovers_curve():
    scene = _scene(2)
    curve = lambda v: np.clip(v ** 1.15 * 1.08, 0, 1)        # a darker, steeper frame
    T = _u16(scene)
    I = _u16(curve(scene))
    sT, sI = stack.small_rgb(T), stack.small_rgb(I)
    g = stack.fit_tone(sT, sI, np.array([0.0, 0, 0, 0, 1.0]), (H, W))
    assert g is not None
    v = np.linspace(0.2, 0.8, 7)
    got = np.interp(curve(v), stack.TONE_GRID, g)            # g maps I's values back to T's
    assert np.abs(got - v).max() < 0.012, got - v


def test_chain_picks_narrowest_view_and_composes():
    fits = [stack.PairFit(np.array([-0.002, 0.0, 1.0, 0.0, 1.0])),
            stack.PairFit(np.array([-0.002, 0.0, 1.0, 0.0, 1.0]))]
    maps, luts, ref = stack.chain(fits)
    assert ref == 0                                           # frame 0 is the most magnified
    assert np.allclose(maps[0], np.eye(3))
    s2 = math.sqrt(np.linalg.det(maps[2][:2, :2]))
    assert abs(s2 - 0.998 ** 2) < 1e-9                        # frame 2 is sampled over a smaller area
    assert np.allclose(luts[1], stack.IDENTITY_LUT, atol=1e-6)
    fits[1].p[0] = 0.004                                      # now frame 2 is the most magnified
    maps, luts, ref = stack.chain(fits)
    assert ref == 2


# ------------------------------------------------------------------ the merge

def test_pyramid_reconstructs_one_frame_exactly():
    img = _scene(3)
    pyr = stack.Pyramid(H, W)
    pyr.frame[:] = img.reshape(H, W * 3)
    pyr.add(0)
    out = pyr.finish().reshape(H, W, 3)
    assert np.abs(out - img).max() < 1e-5


def test_merge_takes_the_sharp_parts():
    """Two frames, each sharp in one half: the merge is close to the sharp original everywhere."""
    scene = _scene(4)
    soft = _blur(scene, 3.0)
    top = scene.copy(); top[H // 2:] = soft[H // 2:]
    bot = scene.copy(); bot[:H // 2] = soft[:H // 2]
    pyr = stack.Pyramid(H, W)
    for k, f in enumerate((top, bot)):
        pyr.frame[:] = f.reshape(H, W * 3)
        pyr.add(k)
    out = pyr.finish().reshape(H, W, 3)
    p_out = _psnr(out, scene)
    assert p_out > _psnr(top, scene) + 8, (p_out, _psnr(top, scene))
    assert p_out > 33


# ------------------------------------------------------------------ the whole run

def test_stack_synthetic_bracket(tmp_path):
    scene, frames, geo = _bracket()
    paths = _write(tmp_path, frames)
    seen = []
    res = stack.stack(paths, tmp_path / "out.tif", on_progress=lambda *a: seen.append(a[0]),
                      on_preview=lambda im, size: seen.append("preview"))
    assert res.path.exists()
    assert {"read", "align", "merge", "save", "preview"} <= set(seen)
    assert res.reference == 0 and not res.warnings
    # each pair's breathing and drift: frame k-1 point X is frame k point X / 1.002 - drift / s_k
    for k, ft in enumerate(res.fits, 1):
        assert ft.ok
        sk = 1.002 ** k
        assert _corner_error(ft.p, (1 / 1.002 - 1, 0, -0.6 / sk, 0.35 / sk)) < 0.1, (k, ft.p)
    out = tifffile.imread(res.path)
    assert out.shape == (H, W, 3) and out.dtype == np.uint16
    with tifffile.TiffFile(res.path) as t:
        assert 34675 in t.pages[0].tags                      # ICC profile carried over
    ref = frames[0].astype(np.float32) / 65535               # in frame 0's geometry and brightness ...
    truth = _warp(scene, *geo[0])                            # ... the all-sharp scene looks like this
    p_res = _psnr(out.astype(np.float32) / 65535, truth)
    p_best = max(_psnr(f.astype(np.float32) / 65535, truth) for f in frames[:1])
    assert p_res > p_best + 5, (p_res, p_best)
    assert p_res > 31, p_res
    # brightness matched to the reference frame: no step between the bands
    rows = out.astype(np.float32).mean(axis=(1, 2)) / 65535
    truth_rows = truth.mean(axis=(1, 2))
    assert np.abs(rows[24:-24] - truth_rows[24:-24]).max() < 0.02
    assert res.depth is not None and res.depth.shape[2] == 3


def test_stack_without_alignment_and_rereading(tmp_path, monkeypatch):
    """Frames that need no aligning; and the low-memory path that reads every frame twice gives the
    same result as keeping them in memory."""
    _, frames, _ = _bracket(n=4, breathe=0.0, drift=(0.0, 0.0), dim=0.0, seed=5)
    paths = _write(tmp_path, frames)
    a = stack.stack(paths, save=False, opts=stack.Options(align=False, preview_size=0))
    monkeypatch.setattr(stack, "_avail_ram", lambda: 1)
    b = stack.stack(paths, save=False, opts=stack.Options(align=False, preview_size=0))
    assert np.array_equal(a.image, b.image)
    c = stack.stack(paths, save=False, opts=stack.Options(align=True, preview_size=0))
    for ft in c.fits:                                        # aligning frames that already line up: ~identity
        assert ft.ok and _corner_error(ft.p, (0, 0, 0, 0)) < 0.05, ft.p
    assert np.abs(np.array(c.gains) - 1).max() < 0.004, c.gains
    assert _psnr(c.image / 65535.0, a.image / 65535.0) > 38


def test_stack_errors(tmp_path):
    _, frames, _ = _bracket(n=3)
    paths = _write(tmp_path, frames)
    with pytest.raises(stack.StackError):
        stack.stack(paths[:1])
    odd = tmp_path / "odd.tif"
    tiffio.write_tiff(odd, frames[0][:, :-2].copy())
    with pytest.raises(stack.StackError, match="same size"):
        stack.stack(paths + [odd], save=False)
    stop = threading.Event()
    stop.set()
    with pytest.raises(stack.Cancelled):
        stack.stack(paths, save=False, cancel=stop)


def test_find_images_and_output_name(tmp_path):
    _, frames, _ = _bracket(n=3)
    paths = _write(tmp_path, frames, start=5)
    (tmp_path / "Stacked").mkdir()
    tiffio.write_tiff(tmp_path / "Stacked" / "old.tif", frames[0])
    assert stack.find_images([tmp_path]) == paths            # the folder's own results are left out
    dst = stack.default_output(paths)
    assert dst == tmp_path / "Stacked" / "DSC_0005-0007 stacked.tif"
    dst.write_bytes(b"x")
    assert stack.default_output(paths).name == "DSC_0005-0007 stacked 2.tif"
    assert stack.default_output(paths, tmp_path / "elsewhere").parent == tmp_path / "elsewhere"
    # natural order: frame 10 after frame 9
    names = [f"S_{i}.tif" for i in (1, 2, 9, 10, 11)]
    (tmp_path / "nat").mkdir()
    for nm in reversed(names):
        tiffio.write_tiff(tmp_path / "nat" / nm, frames[0])
    assert [p.name for p in stack.find_images([tmp_path / "nat"])] == names
