"""Benchmark NEF2TIF stage by stage, and against LibRaw's own pipeline (rawpy).

    python bench.py "D:\\New folder\\raws" "D:\\scratch-output" [--n 201] [--skip-libraw]
"""
import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import rawpy

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nef2tif import convert, tiffio  # noqa: E402


def rate(n, t):
    return f"{n / t:6.2f} files/s  ({t:6.2f} s for {n})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raws")
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--skip-libraw", action="store_true")
    a = ap.parse_args()

    files = convert.find_raws([a.raws])
    if a.n:
        files = files[:a.n]
    n = len(files)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    threads = os.cpu_count()
    conv = convert.Converter()
    conv.warmup()
    for f in files:                       # warm the OS file cache so input I/O is not measured
        with open(f, "rb") as fh:
            while fh.read(1 << 24):
                pass
    print(f"{n} files, {threads} hardware threads, {sum(f.stat().st_size for f in files) / 1e9:.2f} GB input\n")

    # 1. single-file latency
    t = time.perf_counter()
    with rawpy.imread(str(files[0])) as r:
        _ = r.raw_image_visible.copy()
    t_dec = time.perf_counter() - t
    t = time.perf_counter()
    rgb = conv.develop(files[0])
    t_dev = time.perf_counter() - t
    t = time.perf_counter()
    tiffio.write_tiff(out / "latency.tif", rgb, icc=b"", pool=conv.pool)
    t_wr = time.perf_counter() - t
    t = time.perf_counter()
    tiffio.write_tiff(out / "latency_zip.tif", rgb, compress=True, pool=conv.pool)
    t_zip = time.perf_counter() - t
    print("Single file (one NEF, all cores):")
    print(f"  decode only             {t_dec:.3f} s")
    print(f"  decode + develop        {t_dev:.3f} s")
    print(f"  write uncompressed      {t_wr:.3f} s   ({rgb.nbytes / t_wr / 1e9:.2f} GB/s)")
    print(f"  write ZIP               {t_zip:.3f} s")
    print()

    workers = convert.default_workers(threads)
    print(f"Batch ({workers} files in flight):")
    # 2. decode only
    def dec(f):
        with rawpy.imread(str(f)) as r:
            return r.raw_image_visible.shape
    t = time.perf_counter()
    with ThreadPoolExecutor(threads) as ex:
        list(ex.map(dec, files))
    print("  decode only (LibRaw)        " + rate(n, time.perf_counter() - t))

    # 3. decode + develop, no output
    t = time.perf_counter()
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(lambda f: conv.develop(f).shape, files))
    print("  decode + develop (no write) " + rate(n, time.perf_counter() - t))

    # 4. full pipeline
    for compress in (False, True):
        opts = convert.Options(compress=compress, out_dir=str(out / ("zip" if compress else "plain")))
        plan = convert.plan_outputs(files, opts)
        t = time.perf_counter()
        res = conv.run(plan, opts)
        el = time.perf_counter() - t
        assert all(r.ok for r in res), [r.error for r in res if not r.ok][:3]
        size = sum(r.bytes_out for r in res)
        print(f"  full, {'ZIP' if compress else 'uncompressed':12s}       " + rate(n, el)
              + f"  {size / n / 1e6:.0f} MB/file, {size / el / 1e9:.2f} GB/s")

    if not a.skip_libraw:
        print("\nBaseline: LibRaw full pipeline (rawpy postprocess AHD, 16-bit, same settings) + tifffile write")
        import tifffile

        def libraw_one(f):
            with rawpy.imread(str(f)) as r:
                img = r.postprocess(demosaic_algorithm=rawpy.DemosaicAlgorithm.AHD, use_camera_wb=True,
                                    output_bps=16, no_auto_bright=True, gamma=(2.4, 12.92))
            tifffile.imwrite(out / "libraw" / (f.stem + ".tif"), img)
        (out / "libraw").mkdir(exist_ok=True)
        m = min(n, 48)
        t = time.perf_counter()
        libraw_one(files[0])
        print(f"  single file                 {time.perf_counter() - t:.3f} s")
        t = time.perf_counter()
        with ThreadPoolExecutor(threads) as ex:
            list(ex.map(libraw_one, files[:m]))
        print(f"  batch ({threads} threads)        " + rate(m, time.perf_counter() - t))
    conv.close()


if __name__ == "__main__":
    main()
