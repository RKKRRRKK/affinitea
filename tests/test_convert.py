"""End-to-end: real NEF files -> TIFF, checked against LibRaw and NX Studio."""
from pathlib import Path

import numpy as np
import pytest
import rawpy
import tifffile

from nef2tif import convert


def test_find_raws_recurses_and_dedupes(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "x.NEF").write_bytes(b"")
    (tmp_path / "a" / "y.nef").write_bytes(b"")
    (tmp_path / "a" / "z.jpg").write_bytes(b"")
    (tmp_path / "w.nrw").write_bytes(b"")
    found = convert.find_raws([tmp_path, tmp_path / "a" / "x.NEF", tmp_path / "missing.nef"])
    assert sorted(p.name for p in found) == ["w.nrw", "x.NEF", "y.nef"]


def test_plan_outputs_never_collides(tmp_path):
    srcs = [tmp_path / "card1" / "DSC_0001.NEF", tmp_path / "card2" / "DSC_0001.nef",
            tmp_path / "card1" / "DSC_0002.nef"]
    plan = convert.plan_outputs(srcs, convert.Options(out_dir=str(tmp_path / "out")))
    names = [d.name for _, d in plan]
    assert names == ["DSC_0001.tif", "DSC_0001_1.tif", "DSC_0002.tif"]
    plan = convert.plan_outputs(srcs, convert.Options())
    assert plan[0][1] == tmp_path / "card1" / "TIFF" / "DSC_0001.tif"
    assert plan[1][1] == tmp_path / "card2" / "TIFF" / "DSC_0001.tif"


def test_broken_file_is_reported_not_fatal(tmp_path, converter):
    bad = tmp_path / "broken.nef"
    bad.write_bytes(b"MM\0*" + b"\0" * 5000)
    res = converter.run([(bad, tmp_path / "broken.tif")], convert.Options())
    assert len(res) == 1 and not res[0].ok and res[0].error
    assert not (tmp_path / "broken.tif").exists()


def test_nef_matches_libraw_and_keeps_metadata(tmp_path, sample_nefs, converter):
    src = sample_nefs[len(sample_nefs) // 2]
    dst = tmp_path / "out.tif"
    r = converter.convert(src, dst, convert.Options(look="neutral", crop=False))
    assert r.ok, r.error
    with tifffile.TiffFile(dst) as tf:
        page = tf.pages[0]
        ours = page.asarray()
        tags = page.tags
        assert tags["Model"].value.startswith("NIKON")
        assert "DateTimeOriginal" in tags["ExifTag"].value
        assert "ExposureTime" in tags["ExifTag"].value
        assert len(tags["InterColorProfile"].value) > 100
    with rawpy.imread(str(src)) as raw:
        ref = raw.postprocess(demosaic_algorithm=rawpy.DemosaicAlgorithm.AHD, use_camera_wb=True,
                              output_bps=16, no_auto_bright=True, gamma=(2.4, 12.92))
    assert ours.shape == ref.shape and ours.dtype == np.uint16
    a, b = ours.astype(np.float64), ref.astype(np.float64)
    psnr = 10 * np.log10(65535.0 ** 2 / np.mean((a - b) ** 2))
    assert psnr > 45, psnr                                   # only demosaic differences remain
    ratio = a.reshape(-1, 3).mean(0) / b.reshape(-1, 3).mean(0)
    np.testing.assert_allclose(ratio, 1.0, atol=0.005)       # same brightness & colour balance


def test_zip_output_is_lossless(tmp_path, sample_nefs, converter):
    src = sample_nefs[0]
    plain, zipped = tmp_path / "p.tif", tmp_path / "z.tif"
    assert converter.convert(src, plain, convert.Options(colorspace="prophoto")).ok
    assert converter.convert(src, zipped, convert.Options(colorspace="prophoto", compress=True)).ok
    assert zipped.stat().st_size < plain.stat().st_size * 0.9
    np.testing.assert_array_equal(tifffile.imread(zipped), tifffile.imread(plain))


def test_batch_runs_in_parallel(tmp_path, sample_nefs, converter):
    files = sample_nefs[:6]
    opts = convert.Options(out_dir=str(tmp_path))
    seen = []
    res = converter.run(convert.plan_outputs(files, opts), opts, on_result=seen.append)
    assert len(res) == len(files) == len(seen) and all(r.ok for r in res)
    assert sorted(p.name for p in tmp_path.glob("*.tif")) == sorted(f.stem + ".tif" for f in files)


NX_DIR = Path(r"D:\New folder\001")      # NX Studio 1.11 TIFFs of the sample NEFs


def test_default_crop_is_nikon_frame(sample_nefs, converter):
    img = converter.develop(sample_nefs[0])
    assert img.shape == (4016, 6016, 3)                      # official D750 size, like NX Studio


@pytest.mark.parametrize("idx", [3, 77, 150, 199])
def test_camera_look_matches_nx_studio(sample_nefs, converter, idx):
    """Default output vs NX Studio's own TIFF of the same NEF (photos not used for fitting)."""
    src = next((f for f in sample_nefs if f.stem.upper() == f"DSC_{idx:04d}"), None)
    ref_path = NX_DIR / f"DSC_{idx:04d}.TIF"
    if src is None or not ref_path.exists():
        pytest.skip("NX Studio reference TIFFs not available")
    ours = converter.develop(src).astype(np.float64) / 257
    ref = tifffile.imread(ref_path).astype(np.float64) / 257
    assert ours.shape == ref.shape
    assert np.abs(ours - ref).mean() < 5.0                   # 0-255 scale
    lum = np.array([0.2126, 0.7152, 0.0722])
    assert abs((ours @ lum).mean() - (ref @ lum).mean()) < 4
