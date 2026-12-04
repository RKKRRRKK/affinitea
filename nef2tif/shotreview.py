"""Review of the photo just taken, for the Photograph tab's "Last shot" view.

load_shot() reads a NEF (from disk, or bytes fetched from the camera without saving) and returns what the
tab shows: the camera's own full-size JPEG preview (fast: no raw processing), its histogram, the exposure
settings from the file, and how close the raw data came to clipping - the "expose to the right" check.
Clipping is judged on the raw sensor values, not the JPEG: the JPEG blows out earlier than the raw does.
"""
import io
import math
import struct
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from . import exif

RAW_EXTS = {".nef", ".nrw"}
BRIGHT_PCT = 99.99          # "brightest" = this percentile of each channel, so a few hot pixels don't count
CLIP_NOTE = 1e-4            # a channel clipped on more than this fraction of its photosites is reported


# ------------------------------------------------------------------ raw exposure analysis

def clip_level(hist, white):
    """The value a channel's photosites pile up at when they clip, from its histogram (bincount of raw
    values), or None if it didn't clip.  Saturated photosites all read one value - not always the
    nominal white level (Nikon scales some channels below it) - so it shows as a lone spike at the top.
    A hot pixel or two above it isn't a spike: those are skipped."""
    nz = np.flatnonzero(hist)
    if nz.size < 2:
        return None
    for k in range(nz.size - 1, max(nz.size - 64, 0), -1):
        v = nz[k]
        if v < white * 0.7:
            break
        below = hist[nz[max(0, k - 16):k]]
        if hist[v] >= max(8, 4 * float(np.median(below))):
            return int(v)
    return None


def raw_exposure(raw, colors, black, white, desc="RGBG"):
    """How close a raw image came to clipping.  raw: 2-D sensor values; colors: the CFA index of each
    photosite (rawpy's raw_colors_visible); black: black level per CFA index; desc: the CFA colour of
    each index ("RGBG").  -> dict
        clipped: {R, G, B: fraction of that colour's photosites at its clip level}
        bright:  {R, G, B: brightest value (BRIGHT_PCT percentile) as a fraction of black..white}
        headroom: stops left before the brightest channel would clip (<= 0 when clipped)
        mask: bool array at half size (one per 2x2 block): True where any photosite is clipped."""
    raw = np.asarray(raw)
    colors = np.asarray(colors)
    H, W = (raw.shape[0] // 2) * 2, (raw.shape[1] // 2) * 2
    planes = {}                                   # 2x2 CFA position -> (CFA index, its photosites)
    for y in (0, 1):
        for x in (0, 1):
            planes[y, x] = (int(colors[y, x]), raw[y:H:2, x:W:2])
    hists = {}
    for pos, (i, p) in planes.items():
        h = np.bincount(p.ravel(), minlength=int(white) + 1)
        hists[pos] = h
    levels = {pos: clip_level(h, white) for pos, h in hists.items()}
    clipped, bright = {}, {}
    for c in "RGB":
        ps = [pos for pos, (i, _) in planes.items() if desc[i] == c]
        if not ps:
            continue
        h = sum(hists[pos] for pos in ps)
        n = max(int(h.sum()), 1)
        lv = [levels[pos] for pos in ps if levels[pos] is not None]
        clipped[c] = float(sum(hists[pos][levels[pos]:].sum() for pos in ps if levels[pos] is not None)) / n
        v = int(np.searchsorted(np.cumsum(h), n * BRIGHT_PCT / 100.0))
        b = float(np.mean([black[planes[pos][0]] for pos in ps]))
        top = min(lv) if lv else white
        bright[c] = min(1.0, max(0.0, (v - b) / max(top - b, 1)))
    worst = max(bright.values()) if bright else 0.0
    headroom = -math.log2(worst) if worst > 0 else float("inf")
    if any(v > CLIP_NOTE for v in clipped.values()):
        headroom = 0.0
    mask = None
    for pos, (_, p) in planes.items():
        if levels[pos] is not None:
            m = p >= levels[pos]
            mask = m if mask is None else mask | m
    return dict(clipped=clipped, bright=bright, headroom=headroom, mask=mask)


def exposure_hint(rx):
    """One line on the raw highlights for the panel, and whether it is a warning."""
    if rx is None:
        return "No raw data in this file.", False
    cl = {c: v for c, v in rx["clipped"].items() if v > CLIP_NOTE}
    if cl:
        parts = " · ".join(f"{c} {_pct(v)}" for c, v in sorted(cl.items(), key=lambda kv: -kv[1]))
        return f"Clipped in the raw: {parts} of pixels.", True
    b = max(rx["bright"].values())
    ev = rx["headroom"]
    if ev < 1 / 6:
        return f"Brightest raw value {round(100 * b)}% of white: right at the limit, nothing clipped.", False
    return (f"Brightest raw value {round(100 * b)}% of white: about +{_ev(ev)} EV to spare before clipping."
            if ev < 4 else "Very dark: the brightest raw value is under 6% of white."), False


def _pct(v):
    p = 100 * v
    return f"{p:.0f}%" if p >= 10 else f"{p:.1f}%" if p >= 0.1 else "<0.1%"


def _ev(ev):
    """Stops in the camera's 1/3 EV steps: 0.3, 0.7, 1, 1.3..."""
    thirds = round(ev * 3)
    return f"{thirds // 3}" if thirds % 3 == 0 else f"{ev:.1f}"


# ------------------------------------------------------------------ metadata

WB_NAMES = {"AUTO": "Auto", "AUTO0": "Auto (keep white)", "AUTO1": "Auto", "AUTO2": "Auto (warm)",
            "SUNNY": "Direct sunlight", "CLOUDY": "Cloudy", "SHADE": "Shade", "INCANDESCENT": "Incandescent",
            "FLUORESCENT": "Fluorescent", "FLASH": "Flash", "KELVIN": "Kelvin", "COLOR TEMP": "Kelvin",
            "PRESET": "Preset", "NATURAL AUTO": "Natural light auto"}


def nikon_white_balance(f):
    """The white balance mode name from a Nikon makernote (tag 0x0005, e.g. "AUTO1", "SUNNY", "PRESET0"),
    or "".  f: a binary file object of the NEF."""
    try:
        src = exif._Src(f)
        ifd0 = src.ifd(src.ifd0)
        if exif.EXIF_PTR not in ifd0:
            return ""
        typ, _, data = ifd0[exif.EXIF_PTR]
        off = exif._u32(src, typ, data)
        n = struct.unpack(src.bo + "H", src.read_at(off, 2))[0]
        ents = src.read_at(off + 2, 12 * n)
        mn = None
        for k in range(n):
            tag, _, cnt, val = struct.unpack(src.bo + "HHII", ents[12 * k:12 * k + 12])
            if tag == 0x927C:
                mn = val
        if mn is None or src.read_at(mn, 6) != b"Nikon\0":
            return ""
        base = mn + 10                                   # the makernote is its own little TIFF
        bo = "<" if src.read_at(base, 2) == b"II" else ">"
        ifd = struct.unpack(bo + "I", src.read_at(base + 4, 4))[0]
        n = struct.unpack(bo + "H", src.read_at(base + ifd, 2))[0]
        ents = src.read_at(base + ifd + 2, 12 * n)
        for k in range(n):
            tag, typ, cnt = struct.unpack(bo + "HHI", ents[12 * k:12 * k + 8])
            if tag == 0x0005 and typ == 2:
                raw = ents[12 * k + 8:12 * k + 12] if cnt <= 4 else \
                    src.read_at(base + struct.unpack(bo + "I", ents[12 * k + 8:12 * k + 12])[0], cnt)
                return raw.split(b"\0")[0].decode("ascii", "replace").strip()
    except (OSError, ValueError, struct.error):
        pass
    return ""


def _wb_label(name):
    if not name:
        return ""
    up = name.upper()
    if up in WB_NAMES:
        return WB_NAMES[up]
    if up.startswith("PRESET"):
        return "Preset " + up[6:].strip()
    return name.title()


def _rational(meta, tag):
    e = meta.get("exif", {})
    if tag not in e:
        return None
    d = e[tag][2]
    if len(d) < 8:
        return None
    n, m = struct.unpack("<II", d[:8])
    return n / m if m else None


def shutter_text(t):
    if t is None:
        return ""
    if t >= 0.3:
        return f"{t:g} s" if t == round(t, 1) else f"{t:.1f} s"
    return f"1/{round(1 / t)} s"


def describe_settings(meta):
    """-> dict(shutter, aperture, iso, time) as display strings ("" when missing)."""
    e = meta.get("exif", {})
    iso = ""
    if 0x8827 in e:
        iso = f"ISO {struct.unpack('<H', e[0x8827][2][:2])[0]}"
    fn = _rational(meta, 0x829D)
    when = ""
    if 0x9003 in e:
        try:
            when = datetime.strptime(e[0x9003][2].split(b"\0")[0].decode("ascii"), "%Y:%m:%d %H:%M:%S")
        except ValueError:
            when = ""
    return dict(shutter=shutter_text(_rational(meta, 0x829A)),
                aperture=(f"f/{fn:.1f}".replace(".0", "") if fn else ""), iso=iso, when=when)


# ------------------------------------------------------------------ loading

def _orient(im, flip):
    """Turn the raw's embedded preview (sensor orientation) upright, as develop.thumbnail does."""
    from PIL import Image
    op = {3: Image.ROTATE_180, 5: Image.ROTATE_90, 6: Image.ROTATE_270}.get(flip)
    return im if op is None else im.transpose(op)


def _orient_mask(m, flip):
    k = {3: 2, 5: 1, 6: -1}.get(flip)
    return m if k is None else np.ascontiguousarray(np.rot90(m, k))


def load_shot(src, name=None):
    """Read a shot for review.  src: a file path, or the file's bytes (a photo left on the card, fetched
    without saving).  -> dict: name, path, image (PIL RGB, full size), hist (4, 256 as live_histogram),
    black/blown (JPEG fractions), raw (raw_exposure() result or None), mask (raw clipping at the
    image's size / 2, or None), taken (datetime), settings (describe_settings), wb (mode name), kelvin (as-shot estimate
    or None), seconds."""
    from PIL import Image
    from . import camera as C
    t0 = time.perf_counter()
    if isinstance(src, (bytes, bytearray, memoryview)):
        data, path, taken = bytes(src), None, datetime.now()
    else:
        path = Path(src)
        data = path.read_bytes()
        name = name or path.name
        taken = datetime.fromtimestamp(path.stat().st_mtime)
    name = name or "photo"
    # "taken" is the PC's clock (when the file arrived): the camera's own clock is often not set
    out = dict(name=name, path=str(path) if path else None, taken=taken, raw=None, mask=None, wb="", kelvin=None)
    if Path(name).suffix.lower() in RAW_EXTS:
        import rawpy
        with rawpy.imread(io.BytesIO(data)) as r:
            flip = r.sizes.flip
            im = None
            try:
                th = r.extract_thumb()
                if th.format == rawpy.ThumbFormat.JPEG:
                    im = Image.open(io.BytesIO(th.data))
                    im.draft("RGB", im.size)
                    im = im.convert("RGB")
            except Exception:
                im = None
            raw = r.raw_image_visible
            cols = r.raw_colors_visible
            my = mx = 0
            if im is not None:                               # crop to the official frame, as the JPEG is
                dy, dx = raw.shape[0] - im.height, raw.shape[1] - im.width
                if 0 <= dy <= 64 and 0 <= dx <= 64 and dy % 4 == 0 and dx % 4 == 0:
                    my, mx = dy // 2, dx // 2
            raw = raw[my:raw.shape[0] - my, mx:raw.shape[1] - mx]
            cols = cols[my:cols.shape[0] - my, mx:cols.shape[1] - mx]
            desc = r.color_desc.decode()
            rx = raw_exposure(raw, cols, list(r.black_level_per_channel), int(r.white_level), desc)
            try:
                from . import convert, wb
                _, g = convert.camera_gains(r)
                xyz = np.linalg.solve(np.asarray(r.rgb_xyz_matrix, np.float64)[:3], 1.0 / g)
                out["kelvin"] = int(round(wb.xy_to_temp(*wb.xyz_to_xy(xyz))[0], -1))
            except Exception:
                pass
            if im is None:                                  # no preview: a quick half-size development
                im = Image.fromarray(r.postprocess(half_size=True, use_camera_wb=True, output_bps=8))
            else:
                im = _orient(im, flip)
        out["raw"] = rx
        if rx["mask"] is not None:
            out["mask"] = _orient_mask(rx.pop("mask"), flip)
        else:
            rx.pop("mask")
        f = io.BytesIO(data)
        out["wb"] = _wb_label(nikon_white_balance(f))
    else:
        from PIL import ImageOps
        im = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    out["image"] = im
    small = im.reduce(4) if im.width > 2000 else im
    hist = C.live_histogram(np.asarray(small), step=1)
    black, blown = C.clipped_fraction(hist)
    out.update(hist=hist, black=float(black[:3].max()), blown=float(blown[:3].max()),
               settings=describe_settings(exif.read_metadata(io.BytesIO(data))),
               seconds=time.perf_counter() - t0)
    return out


def block_any(m, k):
    """Shrink a bool mask by an integer factor k, keeping a pixel True if any in its k×k block is."""
    if k <= 1:
        return m
    H, W = (m.shape[0] // k) * k, (m.shape[1] // k) * k
    return m[:H, :W].reshape(H // k, k, W // k, k).any(axis=(1, 3))
