"""Colour maths, ICC profiles and the TIFF writer."""
import io
import os

import numpy as np
import pytest
import tifffile
from PIL import Image, ImageCms

from nef2tif import color, tiffio

D750_CAM_XYZ = [[0.902, -0.289, -0.0715], [-0.4535, 1.2436, 0.2348], [-0.0934, 0.1919, 0.7086]]


@pytest.mark.parametrize("space", list(color.SPACES))
def test_camera_white_maps_to_output_white(space):
    m = color.camera_to_output(D750_CAM_XYZ, space)
    np.testing.assert_allclose(m @ np.ones(3), np.ones(3), atol=1e-9)


def test_spaces_agree_in_xyz():
    """A camera colour sent to Adobe/ProPhoto and back to XYZ(D50) equals the sRGB route."""
    cam = np.array([0.3, 0.5, 0.2])
    ref = color.rgb_to_xyz_d50("srgb") @ (color.camera_to_output(D750_CAM_XYZ, "srgb") @ cam)
    for sp in ("adobe", "prophoto"):
        got = color.rgb_to_xyz_d50(sp) @ (color.camera_to_output(D750_CAM_XYZ, sp) @ cam)
        np.testing.assert_allclose(got, ref, atol=2e-3)


@pytest.mark.parametrize("space", list(color.SPACES))
def test_camera_look_lut_brightens_but_keeps_ends(space):
    cam, neu = color.make_lut(space, look="camera"), color.make_lut(space)
    assert cam[0] == 0 and cam[-1] == 65535
    assert (np.diff(cam.astype(np.int64)) >= 0).all()
    assert cam[round(0.18 * 65535)] > neu[round(0.18 * 65535)] * 1.25   # midtones lifted


@pytest.mark.parametrize("space", list(color.SPACES))
def test_lut_is_monotonic_and_matches_curve(space):
    lut = color.make_lut(space)
    assert lut[0] == 0 and lut[-1] == 65535
    assert (np.diff(lut.astype(np.int64)) >= 0).all()
    x = 0.18
    assert abs(lut[round(x * 65535)] / 65535 - float(color.encode_curve(x, space))) < 1e-4


@pytest.mark.parametrize("space", list(color.SPACES))
def test_icc_profiles_load_and_transform_correctly(space):
    icc = color.make_icc(space)
    prof = ImageCms.ImageCmsProfile(io.BytesIO(icc))
    assert ImageCms.getProfileDescription(prof).strip() == color.SPACES[space]["desc"]
    srgb = ImageCms.createProfile("sRGB")
    xf = ImageCms.buildTransform(prof, srgb, "RGB", "RGB", renderingIntent=1)   # relative colorimetric
    # mid-grey, and a colour well inside sRGB, encoded in our space
    lin_srgb = np.array([[0.2, 0.2, 0.2], [0.30, 0.15, 0.05], [0.05, 0.25, 0.10]])
    to_space = np.linalg.inv(color.rgb_to_xyz_d50(space)) @ color.rgb_to_xyz_d50("srgb")
    enc = color.encode_curve(np.clip(lin_srgb @ to_space.T, 0, 1), space)
    img = Image.fromarray(np.round(enc * 255).astype(np.uint8).reshape(1, 3, 3), "RGB")
    out = np.asarray(ImageCms.applyTransform(img, xf)).reshape(3, 3).astype(float)
    expect = color.encode_curve(lin_srgb, "srgb") * 255
    assert np.abs(out - expect).max() <= 3, (out, expect)


def _rand_img(h, w, seed=0):
    return np.random.default_rng(seed).integers(0, 65536, (h, w, 3), dtype=np.uint16)


@pytest.mark.parametrize("compress", [False, True])
@pytest.mark.parametrize("shape", [(1, 1), (17, 33), (130, 257)])
def test_tiff_roundtrip(tmp_path, compress, shape):
    img = _rand_img(*shape)
    img[: shape[0] // 2] //= 64                           # some compressible content
    p = tmp_path / "x.tif"
    n = tiffio.write_tiff(p, img, compress=compress, icc=color.make_icc("srgb"))
    assert p.stat().st_size == n
    with tifffile.TiffFile(p) as tf:
        page = tf.pages[0]
        np.testing.assert_array_equal(page.asarray(), img)
        assert page.compression == (8 if compress else 1)
        assert page.photometric == 2 and page.bitspersample == 16
        icc, want = bytes(page.tags["InterColorProfile"].value), color.make_icc("srgb")
        assert icc[:24] == want[:24] and icc[36:] == want[36:]     # bytes 24-36: creation time
    assert not os.path.exists(str(p) + ".part")


def test_tiff_metadata_subifds(tmp_path):
    meta = {
        "ifd0": {271: (2, 18, b"NIKON CORPORATION\0"), 272: (2, 11, b"NIKON D750\0")},
        "exif": {0x829A: (5, 1, (10).to_bytes(4, "little") + (1000).to_bytes(4, "little")),
                 0x8827: (3, 1, (400).to_bytes(2, "little")),
                 0x9003: (2, 20, b"2014:05:07 11:49:31\0")},
        "gps": {0x0000: (1, 4, bytes([2, 3, 0, 0]))},
    }
    p = tmp_path / "m.tif"
    tiffio.write_tiff(p, _rand_img(8, 8), meta=meta)
    with tifffile.TiffFile(p) as tf:
        t = tf.pages[0].tags
        assert t["Make"].value == "NIKON CORPORATION" and t["Model"].value == "NIKON D750"
        ex = t["ExifTag"].value
        assert ex["ExposureTime"] == (10, 1000) and ex["ISOSpeedRatings"] == 400
        assert ex["DateTimeOriginal"] == "2014:05:07 11:49:31"
        assert bytes(t["GPSTag"].value["GPSVersionID"]) == bytes([2, 3, 0, 0])


def test_failed_write_leaves_nothing(tmp_path, monkeypatch):
    p = tmp_path / "f.tif"

    def boom(*a, **k):
        raise OSError("disk full")
    monkeypatch.setattr(tiffio.os, "replace", boom)
    with pytest.raises(OSError):
        tiffio.write_tiff(p, _rand_img(4, 4))
    assert list(tmp_path.iterdir()) == []
