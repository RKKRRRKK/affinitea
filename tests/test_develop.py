"""Edit tab engine: white balance math, tone sliders, consistency between preview and export,
TIFF/JPEG round trips, JPEG export, and raw rendering against the converter."""
import numpy as np
import pytest
from PIL import Image

from nef2tif import color, develop as D, tiffio, wb


@pytest.fixture(scope="module", autouse=True)
def _warm():
    D.warmup()


def _ramp_tiff(path, space="srgb", h=240, w=360):
    """16-bit TIFF: horizontal grey ramp on top, colour patches below."""
    img = np.zeros((h, w, 3), np.uint16)
    x = np.linspace(0, 65535, w).round().astype(np.uint16)
    img[: h // 2] = x[None, :, None]
    cols = [(52000, 9000, 9000), (9000, 40000, 12000), (8000, 14000, 50000), (40000, 30000, 20000)]
    for k, c in enumerate(cols):
        img[h // 2:, k * w // 4:(k + 1) * w // 4] = c
    tiffio.write_tiff(path, img, icc=color.make_icc(space))
    return img


# ------------------------------------------------------------------ white balance

@pytest.mark.parametrize("t,n", [(2850, 0), (5500, 10), (6500, -20), (12000, 40), (3000, -100), (30000, 120)])
def test_temperature_round_trip(t, n):
    x, y = wb.temp_to_xy(t, n)
    t2, n2 = wb.xy_to_temp(x, y)
    assert abs(t2 - t) / t < 1e-4 and abs(n2 - n) < 1e-3


def test_d65_reads_as_6504k():
    t, n = wb.xy_to_temp(0.3127, 0.3290)
    assert abs(t - 6504) < 5 and abs(n) < 15


# ------------------------------------------------------------------ tone curve

def test_tone_lut_identity_at_zero():
    t = np.linspace(0, 1, D.LUT_N)
    x = t * t * D.LUT_XMAX
    want = color.encode_curve(np.clip(x, 0, 1), "srgb")
    assert np.abs(D.tone_lut() - want).max() < 1e-5


@pytest.mark.parametrize("kw", [dict(whites=100), dict(whites=-100), dict(blacks=100), dict(blacks=-100),
                                dict(contrast=100), dict(contrast=-100)])
def test_tone_lut_monotonic(kw):
    assert (np.diff(D.tone_lut(**kw)) >= -1e-6).all()


# ------------------------------------------------------------------ TIFF / JPEG sources

def test_tiff_zero_edits_round_trip(tmp_path):
    src_img = _ramp_tiff(tmp_path / "r.tif")
    s = D.Source(tmp_path / "r.tif")
    assert not s.is_raw and s.space == "srgb" and (s.H, s.W) == src_img.shape[:2]
    out = D.render_full(s, s.default_params())
    want = src_img / 65535.0 * 255
    assert np.abs(out - want).max() <= 1.01


def test_adobe_tiff_is_detected_and_converted(tmp_path):
    _ramp_tiff(tmp_path / "a.tif", "adobe")
    s = D.Source(tmp_path / "a.tif")
    assert s.space == "adobe"
    out = D.render_full(s, s.default_params())
    # greys stay grey after Adobe RGB -> sRGB
    grey = out[:60].astype(int)
    assert np.abs(grey[..., 0] - grey[..., 1]).max() <= 1 and np.abs(grey[..., 2] - grey[..., 1]).max() <= 1


def test_jpeg_source(tmp_path):
    a = (np.random.default_rng(1).random((90, 120, 3)) * 255).astype(np.uint8)
    Image.fromarray(a).save(tmp_path / "x.jpg", quality=100)
    s = D.Source(tmp_path / "x.jpg")
    out = D.render_full(s, s.default_params())
    ref = np.asarray(Image.open(tmp_path / "x.jpg").convert("RGB")).astype(int)
    assert np.abs(out.astype(int) - ref).max() <= 1


def _mean_row(s, p, rows=slice(0, 100)):
    out = D.render_full(s, p).astype(np.float64)
    return out[rows].mean(axis=(0, 2))


def test_sliders_move_the_right_tones(tmp_path):
    _ramp_tiff(tmp_path / "r.tif")
    s = D.Source(tmp_path / "r.tif")
    p0 = s.default_params()
    base = _mean_row(s, p0)
    dark, mid, bright = slice(20, 70), slice(160, 200), slice(300, 345)

    def delta(**kw):
        d = _mean_row(s, p0.copy(**kw)) - base
        return d[dark].mean(), d[mid].mean(), d[bright].mean()

    d, m, b = delta(exposure=1)
    assert d > 5 and m > 10 and b > 5
    d, m, b = delta(highlights=-100)
    assert b < -10 and abs(d) < 2
    d, m, b = delta(shadows=100)
    assert d > 5 and abs(b) < 3
    d, m, b = delta(blacks=-100)
    assert d < -3 and abs(b) < 1
    d, m, b = delta(whites=-100)
    assert b < -5 and abs(d) < 1
    d, m, b = delta(contrast=100)
    assert d < 0 and b > 0
    out = D.render_full(s, p0.copy(saturation=-100)).astype(int)
    assert np.abs(out[..., 0] - out[..., 1]).max() <= 2       # greyscale


def test_relative_white_balance_on_tiff(tmp_path):
    _ramp_tiff(tmp_path / "r.tif")
    s = D.Source(tmp_path / "r.tif")
    warm = D.render_full(s, s.default_params().copy(temp=40)).astype(int)[50, 180]
    assert warm[0] > warm[2] + 5                               # warmer: red above blue on grey
    # eyedropper on a grey makes it neutral again
    t, n = s.wb_for_neutral(s.pixel(50, 180) * np.array([1.1, 1.0, 0.9]))
    assert t < 0                                               # yellowish sample -> cooler correction


def test_preview_crop_and_export_agree(tmp_path):
    _ramp_tiff(tmp_path / "r.tif", h=400, w=600)
    s = D.Source(tmp_path / "r.tif")
    p = s.default_params().copy(highlights=-60, shadows=50, clarity=40, texture=30, dehaze=25, vibrance=30,
                                sharp_amount=60, nr_luma=20, nr_color=30, vignette=-40)
    full = D.render_full(s, p, strip=64).astype(int)
    e, _ = D.render_crop(s, p, 120, 200, 150, 220)
    crop = D.to_u8(e).astype(int)
    assert np.abs(crop - full[120:270, 200:420]).max() <= 1
    one = D.to_u8(D.process(s, p, s.sample(1), 0, 0, 1)[0]).astype(int)
    assert np.abs(one - full).max() <= 1                       # strips are seamless


@pytest.mark.parametrize("mode", ["hi", "lo", "both", "wb", "texture", "clarity", "dehaze", "sat", "gray",
                                  "hp", "mask", "chroma"])
def test_overlays(tmp_path, mode):
    _ramp_tiff(tmp_path / "r.tif")
    s = D.Source(tmp_path / "r.tif")
    e, ov, f = D.render_fit(s, s.default_params().copy(exposure=1), 200, 150, mode)
    assert ov is not None and ov.dtype == np.uint8 and ov.shape == e.shape


def test_highlight_clipping_overlay(tmp_path):
    _ramp_tiff(tmp_path / "r.tif")
    s = D.Source(tmp_path / "r.tif")
    _, ov, _ = D.render_fit(s, s.default_params().copy(exposure=2), 400, 300, "hi")
    top = ov[:100]
    assert (top[:, -20:] == 255).all()                         # bright end clipped in all channels
    assert (top[:, :20] == 0).all()                            # dark end not clipped


# ------------------------------------------------------------------ export

def test_export_jpeg(tmp_path):
    _ramp_tiff(tmp_path / "r.tif")
    s = D.Source(tmp_path / "r.tif")
    s.meta = {"ifd0": {272: (2, 6, b"MODEL\0")}, "exif": {0x8827: (3, 1, (400).to_bytes(2, "little"))}, "gps": {}}
    opts = D.ExportOptions(quality=85, out_dir=str(tmp_path / "out"), long_edge=180)
    dst = D.export_path(s.path, opts)
    assert dst.name == "r.jpg"
    D.export_jpeg(s, s.default_params(), dst, opts)
    im = Image.open(dst)
    assert im.size == (180, 120) and im.format == "JPEG"
    assert len(im.info["icc_profile"]) > 100
    ex = im.getexif()
    assert ex.get(272) == "MODEL" and ex.get_ifd(0x8769).get(0x8827) == 400
    assert D.export_path(s.path, opts).name == "r_1.jpg"       # never overwrites by default
    assert not list((tmp_path / "out").glob("*.part"))


def test_find_images(tmp_path):
    for n in ("a.NEF", "b.tif", "c.jpeg", "d.txt", "e.TIFF"):
        (tmp_path / n).write_bytes(b"")
    found = D.find_images([tmp_path, tmp_path / "a.NEF"])
    assert [p.name for p in found] == ["a.NEF", "b.tif", "c.jpeg", "e.TIFF"]


# ------------------------------------------------------------------ raw files

@pytest.fixture(scope="module")
def raw_src(sample_nefs):
    return D.Source(sample_nefs[len(sample_nefs) // 2])


def test_raw_default_matches_converter(raw_src, converter):
    p = raw_src.default_params().copy(sharp_amount=0, nr_color=0)
    ours = D.render_full(raw_src, p).astype(np.float64)
    ref = converter.develop(raw_src.path, "srgb", "camera").astype(np.float64) / 257.0
    assert ours.shape == ref.shape
    d = np.abs(ours - ref)
    assert d.mean() < 0.6 and np.percentile(d, 99) < 2.0


def test_raw_white_balance(raw_src):
    t, n = raw_src.as_shot
    assert 2000 < t < 12000 and -150 < n < 150
    assert np.allclose(raw_src._matrix(raw_src.default_params())[1], 1)
    cooler = raw_src._matrix(raw_src.default_params().copy(temp=t - 1000))[1]
    assert cooler[2] > 1 > cooler[0]                           # lower kelvin -> more blue gain
    # picking a pixel that's neutral under the as-shot balance returns the as-shot values
    g = raw_src.default_params()
    t2, n2 = raw_src.wb_for_neutral(np.array([0.3, 0.3, 0.3]))
    assert abs(t2 - g.temp) < 30 and abs(n2 - g.tint) < 3


def test_raw_fit_render_speed(raw_src):
    import time
    p = raw_src.default_params()
    D.render_fit(raw_src, p, 1400, 900)
    t = time.perf_counter()
    for _ in range(3):
        D.render_fit(raw_src, p, 1400, 900)
    assert (time.perf_counter() - t) / 3 < 0.5


def test_preview_size_follows_displayed_image(tmp_path):
    class S:                                    # 24 MP landscape on a 3440x1440 ultrawide
        W, H = 6016, 4016
    assert D.fit_factor(S, 3080, 1190) == 3     # was 1 (full resolution) when sized by canvas width
    assert D.fit_factor(S, 1400, 900) == 4
    assert D.fit_factor(S, 8000, 8000) == 1
    f = D.fit_factor(S, 3080, 1190, draft=True)
    assert (S.W // f) * (S.H // f) <= D.DRAFT_PIXELS


def test_half_scale_crop_matches_fit(tmp_path):
    _ramp_tiff(tmp_path / "r.tif", h=400, w=600)
    s = D.Source(tmp_path / "r.tif")
    p = s.default_params().copy(clarity=40, shadows=30)
    whole = D.to_u8(D.process(s, p, s.proxy(2), 0, 0, 2)[0]).astype(int)
    e, _ = D.render_crop(s, p, 100, 200, 160, 240, f=2)
    assert e.shape[:2] == (80, 120)
    assert np.abs(D.to_u8(e).astype(int) - whole[50:130, 100:220]).max() <= 1


def test_fast_prepare_reuses_layers(tmp_path):
    _ramp_tiff(tmp_path / "r.tif")
    s = D.Source(tmp_path / "r.tif")
    p = s.default_params()
    exact = s.prepare(p)
    fast = s.prepare(p.copy(temp=30), fast=True)
    assert fast["coef"] is exact["coef"]
    assert not np.allclose(fast["M1"], exact["M1"])


@pytest.mark.parametrize("space", ["adobe", "prophoto"])
def test_tiff_export_in_wide_gamut(tmp_path, space):
    import tifffile
    _ramp_tiff(tmp_path / "r.tif")
    s = D.Source(tmp_path / "r.tif")
    opts = D.ExportOptions(format="tiff", colorspace=space, compress=True, out_dir=str(tmp_path / "out"),
                           long_edge=300)
    dst = D.export_path(s.path, opts)
    assert dst.suffix == ".tif"
    D.export_image(s, s.default_params(), dst, opts)
    with tifffile.TiffFile(dst) as tf:
        pg = tf.pages[0]
        img = pg.asarray()
        icc = bytes(pg.tags["InterColorProfile"].value)
    assert img.dtype == np.uint16 and img.shape == (200, 300, 3)
    want = color.make_icc(space)
    assert icc[36:] == want[36:] and icc[:24] == want[:24]      # same profile (header date aside)
    grey = img[20:80].astype(np.int64)                           # greys stay grey
    assert np.abs(grey[..., 0] - grey[..., 2]).max() < 300


@pytest.mark.parametrize("space,look", [("srgb", "camera"), ("adobe", "camera"), ("prophoto", "neutral")])
def test_raw_export_matches_converter_in_every_space(raw_src, converter, space, look):
    p = raw_src.default_params().copy(profile=look, sharp_amount=0, nr_color=0)
    ours = D.render_full(raw_src, p, space=space, bits=16).astype(np.float64)
    ref = converter.develop(raw_src.path, space, look).astype(np.float64)
    d = np.abs(ours - ref) / 257
    assert d.mean() < 0.6 and np.percentile(d, 99) < 2.0
