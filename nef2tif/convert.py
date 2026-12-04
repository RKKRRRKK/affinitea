"""Conversion engine: NEF -> 16-bit TIFF, single file or parallel batch."""
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import rawpy

from . import color, demosaic, exif, tiffio

RAW_EXTS = {".nef", ".nrw"}
SOFTWARE = "Affinitea 1.1"


@dataclass
class Options:
    colorspace: str = "srgb"          # srgb | adobe | prophoto
    look: str = "camera"              # camera (like NX Studio) | neutral (flat, unrendered)
    crop: bool = True                 # crop to Nikon's official frame (6016x4016 on the D750)
    compress: bool = False            # False = uncompressed (fastest), True = ZIP
    out_dir: str | None = None        # None = subfolder next to each source file
    subfolder: str = "TIFF"
    zip_level: int = 1


@dataclass
class Result:
    src: Path
    dst: Path | None = None
    ok: bool = False
    error: str = ""
    seconds: float = 0.0
    bytes_out: int = 0


@dataclass
class _Cache:
    luts: dict = field(default_factory=dict)
    iccs: dict = field(default_factory=dict)

    def lut(self, space, look="neutral"):
        if (space, look) not in self.luts:
            self.luts[space, look] = color.make_lut(space, look=look)
        return self.luts[space, look]

    def icc(self, space):
        if space not in self.iccs:
            self.iccs[space] = color.make_icc(space)
        return self.iccs[space]


def find_raws(paths):
    """Expand files/folders into a sorted, de-duplicated list of raw files."""
    seen, out = set(), []
    for p in paths:
        p = Path(p)
        cands = []
        if p.is_dir():
            cands = [q for q in p.rglob("*") if q.suffix.lower() in RAW_EXTS and q.is_file()]
            cands.sort()
        elif p.is_file() and p.suffix.lower() in RAW_EXTS:
            cands = [p]
        for q in cands:
            k = os.path.normcase(str(q.resolve()))
            if k not in seen:
                seen.add(k)
                out.append(q)
    return out


def plan_outputs(srcs, opts):
    """Map sources to .tif destinations; never let two sources share one output name."""
    used, plan = set(), []
    for s in srcs:
        d = Path(opts.out_dir) if opts.out_dir else s.parent / opts.subfolder
        dst = d / (s.stem + ".tif")
        n = 1
        while os.path.normcase(str(dst)) in used:
            dst = d / f"{s.stem}_{n}.tif"
            n += 1
        used.add(os.path.normcase(str(dst)))
        plan.append((s, dst))
    return plan


def camera_gains(r):
    """As-shot white balance gains: (per 2x2 CFA position, per colour R/G/B), both scaled
    so the smallest CFA gain is 1."""
    pat = np.asarray(r.raw_pattern)
    if pat.shape != (2, 2) or r.num_colors != 3:
        raise ValueError("unsupported sensor layout (needs a 2x2 Bayer CFA)")
    desc = r.color_desc.decode()
    idx = [int(pat[0, 0]), int(pat[0, 1]), int(pat[1, 0]), int(pat[1, 1])]
    wb = [float(x) for x in r.camera_whitebalance]
    if wb[3] == 0:
        wb[3] = wb[1]
    if min(wb[:3]) <= 0:                         # no as-shot WB: fall back to daylight
        wb = [float(x) for x in r.daylight_whitebalance]
        wb[3] = wb[3] or wb[1]
    gains = np.array([wb[i] for i in idx], np.float64)
    m = gains.min()
    rgb = np.array([wb[desc.index(c)] for c in "RGB"], np.float64) / m
    return gains / m, rgb


def raw_params(r, space, look="neutral"):
    """Extract pipeline parameters from an open rawpy object."""
    pat = np.asarray(r.raw_pattern)
    desc = r.color_desc.decode()
    idx = [int(pat[0, 0]), int(pat[0, 1]), int(pat[1, 0]), int(pat[1, 1])]
    gains, _ = camera_gains(r)                   # >= 1 so every channel clips at 1.0 together
    cpat = ["RGB".index(desc[i]) for i in idx]
    blk = np.array([r.black_level_per_channel[i] for i in idx], np.float32)
    white = float(r.white_level)
    mul = (gains / (white - blk)).astype(np.float32)
    cam_xyz = np.asarray(r.rgb_xyz_matrix, np.float64)[:3]
    mat = color.camera_to_output(cam_xyz, space, look)
    return blk, mul, np.array(cpat, np.int64), mat.astype(np.float32), int(r.sizes.flip)


def official_margins(r, shape):
    """Margins that crop LibRaw's full sensor area to the camera's official frame.

    Nikon stores a full-size JPEG preview at exactly the official size (6016x4016 on a
    D750, vs 6032x4032 sensor pixels); NX Studio and Lightroom crop to it, centred."""
    try:
        thumb = r.extract_thumb()
        if thumb.format != rawpy.ThumbFormat.JPEG:
            return 0, 0
        from PIL import Image
        import io
        tw, tht = Image.open(io.BytesIO(thumb.data)).size
    except Exception:
        return 0, 0
    h, w = shape
    dy, dx = h - tht, w - tw
    if 0 <= dy <= 64 and 0 <= dx <= 64 and dy % 4 == 0 and dx % 4 == 0:
        return dy // 2, dx // 2
    return 0, 0


class Converter:
    """Holds the shared compute pool.  Thread-safe; reuse one instance."""

    def __init__(self, threads=None):
        self.threads = threads or os.cpu_count() or 4
        self.pool = ThreadPoolExecutor(self.threads, thread_name_prefix="nef2tif-cpu")
        self._cache = _Cache()
        self._lock = threading.Lock()
        self._warm = False

    def warmup(self):
        with self._lock:
            if not self._warm:
                demosaic.warmup()
                for s in color.SPACES:
                    for lk in color.LOOKS:
                        self._cache.lut(s, lk)
                    self._cache.icc(s)
                self._warm = True

    def develop(self, path, space="srgb", look="camera", crop=True):
        """Decode + process one raw file; returns an (H, W, 3) uint16 array
        (a view, possibly non-contiguous, when cropped)."""
        self.warmup()
        with rawpy.imread(str(path)) as r:
            blk, mul, cpat, mat, flip = raw_params(r, space, look)
            raw = r.raw_image_visible
            margins = official_margins(r, raw.shape) if crop else (0, 0)
            rgb = demosaic.develop(raw, blk, mul, cpat, mat, self._cache.lut(space, look), flip, pool=self.pool)
        my, mx = margins if flip not in (5, 6) else margins[::-1]
        if my or mx:
            rgb = rgb[my:rgb.shape[0] - my, mx:rgb.shape[1] - mx]
        return rgb

    def convert(self, src, dst, opts):
        t0 = time.perf_counter()
        res = Result(Path(src), Path(dst))
        try:
            rgb = self.develop(src, opts.colorspace, opts.look, opts.crop)
            meta = exif.read_metadata(src)
            Path(dst).parent.mkdir(parents=True, exist_ok=True)
            res.bytes_out = tiffio.write_tiff(
                dst, rgb, compress=opts.compress, level=opts.zip_level,
                icc=self._cache.icc(opts.colorspace), meta=meta,
                software=SOFTWARE, pool=self.pool)
            res.ok = True
        except Exception as e:      # report per file, keep the batch going
            res.error = f"{type(e).__name__}: {e}"
        res.seconds = time.perf_counter() - t0
        return res

    def run(self, plan, opts, on_result=None, cancel=None, workers=None):
        """Convert [(src, dst), ...] in parallel.  on_result(Result) is called per file."""
        self.warmup()
        workers = workers or default_workers(self.threads)
        results = []
        with ThreadPoolExecutor(workers, thread_name_prefix="nef2tif-file") as ex:
            def job(s, d):
                if cancel is not None and cancel.is_set():
                    return None
                return self.convert(s, d, opts)
            futs = [ex.submit(job, s, d) for s, d in plan]
            for f in as_completed(futs):
                r = f.result()
                if r is None:
                    continue
                results.append(r)
                if on_result:
                    on_result(r)
        return results

    def close(self):
        self.pool.shutdown(wait=False, cancel_futures=True)


def default_workers(threads):
    """Files in flight.  Decoding is serial per file, so overlap several files,
    but cap by RAM (~0.35 GB per in-flight 24 MP file)."""
    n = max(2, threads)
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
            n = max(1, min(n, int(ms.avail / (0.5 * 2 ** 30))))
    except Exception:
        pass
    return n
