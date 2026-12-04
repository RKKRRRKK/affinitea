"""Fast baseline TIFF writer for 16-bit RGB images.

* Uncompressed: the pixel buffer is written straight from memory (no copies).
* ZIP: Adobe Deflate (zlib) + horizontal predictor, strips compressed in parallel.
* Embeds ICC profile, EXIF and GPS sub-IFDs.
Files are written to "<name>.part" and atomically renamed, so a cancelled or
crashed conversion never leaves a truncated .tif behind.
"""
import os
import struct
import sys

import numpy as np

try:
    import imagecodecs
    _HAVE_LIBDEFLATE = hasattr(imagecodecs, "deflate_encode")
except ImportError:          # pragma: no cover
    imagecodecs = None
    _HAVE_LIBDEFLATE = False
import zlib

SHORT, LONG, RATIONAL, ASCII, UNDEFINED = 3, 4, 5, 2, 7


class IFD:
    def __init__(self):
        self.tags = {}

    def raw(self, tag, typ, count, data):
        self.tags[tag] = (typ, count, bytes(data))

    def short(self, tag, *v):
        self.raw(tag, SHORT, len(v), struct.pack("<%dH" % len(v), *v))

    def long(self, tag, *v):
        self.raw(tag, LONG, len(v), struct.pack("<%dI" % len(v), *v))

    def rational(self, tag, num, den):
        self.raw(tag, RATIONAL, 1, struct.pack("<II", num, den))

    def ascii(self, tag, s):
        b = s.encode("ascii", "replace") + b"\0"
        self.raw(tag, ASCII, len(b), b)

    def __bool__(self):
        return bool(self.tags)

    def size(self):
        s = 2 + 12 * len(self.tags) + 4
        for _, _, d in self.tags.values():
            if len(d) > 4:
                s += len(d) + (len(d) & 1)
        return s

    def encode(self, offset, next_ifd=0):
        items = sorted(self.tags.items())
        data_off = offset + 2 + 12 * len(items) + 4
        head = [struct.pack("<H", len(items))]
        extra = []
        for tag, (typ, cnt, d) in items:
            if len(d) <= 4:
                head.append(struct.pack("<HHI", tag, typ, cnt) + d.ljust(4, b"\0"))
            else:
                head.append(struct.pack("<HHII", tag, typ, cnt, data_off))
                d = d + b"\0" * (len(d) & 1)
                extra.append(d)
                data_off += len(d)
        head.append(struct.pack("<I", next_ifd))
        out = b"".join(head) + b"".join(extra)
        assert len(out) == self.size()
        return out


def _deflate(buf, level):
    if _HAVE_LIBDEFLATE:
        return imagecodecs.deflate_encode(buf, level=level)   # zlib-wrapped, libdeflate
    return zlib.compress(buf, level)


def _encode_strip(img, y0, y1, level):
    s = img[y0:y1]
    d = np.empty_like(s)
    d[:, 0] = s[:, 0]
    np.subtract(s[:, 1:], s[:, :-1], out=d[:, 1:])           # TIFF predictor 2 (wraps mod 2^16)
    return _deflate(d, level)


def write_tiff(path, img, *, compress=False, level=1, icc=None, meta=None,
               software="NEF2TIF", pool=None, rows_per_strip=None):
    """Write an (H, W, 3) uint16 image as TIFF.  Returns the number of bytes written."""
    if img.ndim != 3 or img.shape[2] != 3 or img.dtype != np.uint16:
        raise ValueError("expected (H, W, 3) uint16")
    if sys.byteorder != "little" or img.dtype.byteorder == ">":
        img = img.astype("<u2")
    h, w, _ = img.shape
    row_bytes = w * 6
    rps = rows_per_strip or (16 if compress else 64)
    starts = list(range(0, h, rps))

    if compress:
        jobs = [(y0, min(y0 + rps, h)) for y0 in starts]
        if pool is not None:
            futs = [pool.submit(_encode_strip, img, a, b, level) for a, b in jobs]
            strips = [f.result() for f in futs]
        else:
            strips = [_encode_strip(img, a, b, level) for a, b in jobs]
        counts = [len(s) for s in strips]
    else:
        strips = None
        counts = [(min(y0 + rps, h) - y0) * row_bytes for y0 in starts]

    meta = meta or {}
    ifd0 = IFD()
    ifd0.long(254, 0)
    ifd0.long(256, w)
    ifd0.long(257, h)
    ifd0.short(258, 16, 16, 16)
    ifd0.short(259, 8 if compress else 1)
    ifd0.short(262, 2)
    ifd0.long(273, *([0] * len(starts)))
    ifd0.short(274, 1)
    ifd0.short(277, 3)
    ifd0.long(278, rps)
    ifd0.long(279, *counts)
    ifd0.rational(282, 300, 1)
    ifd0.rational(283, 300, 1)
    ifd0.short(284, 1)
    ifd0.short(296, 2)
    ifd0.ascii(305, software)
    if compress:
        ifd0.short(317, 2)
    ifd0.short(339, 1, 1, 1)
    for tag, (typ, cnt, d) in meta.get("ifd0", {}).items():
        ifd0.raw(tag, typ, cnt, d)
    if icc:
        ifd0.raw(34675, UNDEFINED, len(icc), icc)

    sub = []
    for ptr_tag, key in ((34665, "exif"), (34853, "gps")):
        tags = meta.get(key) or {}
        if tags:
            ifd = IFD()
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
    data_start = (off + 15) & ~15
    offsets, pos = [], data_start
    for c in counts:
        offsets.append(pos)
        pos += c
    if pos >= 2 ** 32:
        raise ValueError("image too large for classic TIFF")
    ifd0.long(273, *offsets)

    parts = [b"II" + struct.pack("<HI", 42, 8), ifd0.encode(8)]
    parts += [ifd.encode(o) for o, ifd in placed]
    head = b"".join(parts)
    head += b"\0" * (data_start - len(head))

    tmp = str(path) + ".part"
    try:
        with open(tmp, "wb") as f:
            f.write(head)
            if strips is None and img.flags.c_contiguous:
                f.write(memoryview(img).cast("B"))
            elif strips is None:
                for y0 in range(0, h, 256):
                    f.write(memoryview(np.ascontiguousarray(img[y0:y0 + 256])).cast("B"))
            else:
                f.write(b"".join(strips))
        os.replace(tmp, path)
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise
    return pos
