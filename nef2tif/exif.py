"""Minimal TIFF/EXIF reader for NEF files: pulls the metadata worth carrying into the TIFF.

Values are returned already converted to little-endian bytes so the TIFF writer can
store them verbatim.  Tags containing file offsets (MakerNote, sub-IFD pointers, ...)
are dropped because they would be invalid in the new file.
"""
import os
import struct

import numpy as np

TYPE_SIZE = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 1, 7: 1, 8: 2, 9: 4, 10: 8, 11: 4, 12: 8}
# element width used for byte swapping (rationals swap as two 4-byte ints)
_SWAP_DTYPE = {3: "u2", 8: "u2", 4: "u4", 9: "u4", 11: "u4", 5: "u4", 10: "u4", 12: "u8"}

IFD0_KEEP = {270, 271, 272, 306, 315, 33432}          # description, make, model, datetime, artist, copyright
EXIF_PTR, GPS_PTR = 34665, 34853
EXIF_DROP = {
    0x927C,   # MakerNote (contains absolute offsets)
    0xA005,   # Interoperability IFD pointer
    0xA302,   # CFAPattern (meaningless after demosaicing, byte-order dependent)
    0xA002, 0xA003,  # PixelX/YDimension (would describe the raw, not our image)
}
MAX_VALUE_BYTES = 64 * 1024


class _Src:
    def __init__(self, f):
        self.f = f
        head = f.read(8)
        if head[:2] == b"II":
            self.bo = "<"
        elif head[:2] == b"MM":
            self.bo = ">"
        else:
            raise ValueError("not a TIFF-based file")
        magic, self.ifd0 = struct.unpack(self.bo + "HI", head[2:8])
        if magic != 42:
            raise ValueError("not a TIFF-based file")

    def read_at(self, off, n):
        self.f.seek(off)
        b = self.f.read(n)
        if len(b) != n:
            raise ValueError("truncated")
        return b

    def ifd(self, off):
        n = struct.unpack(self.bo + "H", self.read_at(off, 2))[0]
        raw = self.read_at(off + 2, 12 * n)
        entries = {}
        for k in range(n):
            tag, typ, cnt = struct.unpack(self.bo + "HHI", raw[12 * k:12 * k + 8])
            if typ not in TYPE_SIZE:
                continue
            size = TYPE_SIZE[typ] * cnt
            if size > MAX_VALUE_BYTES:
                continue
            val = raw[12 * k + 8:12 * k + 12]
            if size <= 4:
                data = val[:size]
            else:
                data = self.read_at(struct.unpack(self.bo + "I", val)[0], size)
            entries[tag] = (typ, cnt, data)
        return entries

    def to_le(self, typ, data):
        if self.bo == "<" or typ not in _SWAP_DTYPE:
            return data
        dt = _SWAP_DTYPE[typ]
        return np.frombuffer(data, ">" + dt).astype("<" + dt).tobytes()


def _u32(src, typ, data):
    fmt = {3: "H", 4: "I", 13: "I"}.get(typ)
    return struct.unpack(src.bo + fmt, data[:struct.calcsize(fmt)])[0] if fmt else None


def _ascii_blank(data):
    return not data.replace(b"\0", b"").strip()


def read_metadata(path):
    """Return {'ifd0': {tag: (type, count, le_bytes)}, 'exif': {...}, 'gps': {...}}.
    path: a file path, or an open binary file object (e.g. io.BytesIO of the file's bytes)."""
    meta = {"ifd0": {}, "exif": {}, "gps": {}}
    try:
        with (open(path, "rb") if isinstance(path, (str, bytes, os.PathLike)) else path) as f:
            src = _Src(f)
            ifd0 = src.ifd(src.ifd0)
            for tag, (typ, cnt, data) in ifd0.items():
                if tag in IFD0_KEEP and not (typ == 2 and _ascii_blank(data)):
                    meta["ifd0"][tag] = (typ, cnt, src.to_le(typ, data))
            for ptr, key, drop in ((EXIF_PTR, "exif", EXIF_DROP), (GPS_PTR, "gps", set())):
                if ptr not in ifd0:
                    continue
                ptyp, _, pdata = ifd0[ptr]
                off = _u32(src, ptyp, pdata)
                if not off:
                    continue
                for tag, (typ, cnt, data) in src.ifd(off).items():
                    if tag in drop or typ == 13:
                        continue
                    meta[key][tag] = (typ, cnt, src.to_le(typ, data))
    except (OSError, ValueError, struct.error):
        pass        # metadata is best-effort; never fail a conversion over it
    return meta
