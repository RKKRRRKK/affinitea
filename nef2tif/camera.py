"""Tethered shooting for Nikon cameras over USB (built and tested with a D750): live view, lens
focus drive, capture and download, and the focus-stacking sequence.

Everything that talks to the camera runs on one thread (CameraWorker), so commands never
overlap.  The camera answers "Device Busy" while it focuses, writes a file or starts live view;
every operation then waits and retries instead of failing.  Whatever still goes wrong is written
to camera.log together with the operations leading up to it.
"""
import ctypes
import io
import logging
import logging.handlers
import os
import queue
import re
import struct
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

LOG_FILE = Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "NEF2TIF" / "camera.log"

# ------------------------------------------------------------------ PTP / Nikon codes

OK = 0x2001
RC_BUSY = 0x2019
RC_NOT_LIVEVIEW = 0xA00B
RC_MF_END = 0xA00C
RC_MF_SHORT = 0xA00E          # "MfDriveStepInsufficiency": fewer steps left before the end than asked

OP_NAMES = {
    0x1001: "GetDeviceInfo", 0x1008: "GetObjectInfo", 0x1009: "GetObject", 0x1014: "GetDevicePropDesc",
    0x1015: "GetDevicePropValue", 0x1016: "SetDevicePropValue", 0x90C1: "AfDrive",
    0x90C7: "CheckEvent", 0x90C8: "DeviceReady", 0x9201: "StartLiveView", 0x9202: "EndLiveView",
    0x9203: "GetLiveViewImage", 0x9204: "MfDrive", 0x9205: "ChangeAfArea",
    0x9207: "InitiateCaptureRecInMedia",
}
OP_DEVICE_INFO, OP_OBJECT_INFO, OP_GET_OBJECT = 0x1001, 0x1008, 0x1009
OP_PROP_DESC, OP_GET_PROP, OP_SET_PROP = 0x1014, 0x1015, 0x1016
OP_AF_DRIVE, OP_CHECK_EVENT, OP_DEVICE_READY = 0x90C1, 0x90C7, 0x90C8
OP_LV_START, OP_LV_END, OP_LV_IMAGE = 0x9201, 0x9202, 0x9203
OP_MF_DRIVE, OP_AF_AREA, OP_CAPTURE = 0x9204, 0x9205, 0x9207
_QUIET = {OP_DEVICE_READY, OP_CHECK_EVENT, OP_LV_IMAGE, OP_GET_PROP, OP_PROP_DESC}   # too frequent to log

RC_TEXT = {
    0x2002: "general error", 0x2003: "session not open", 0x2005: "operation not supported",
    0x2006: "parameter not supported", 0x2007: "incomplete transfer", 0x2009: "invalid object",
    0x200A: "setting not supported", 0x200C: "the memory card is full",
    0x200F: "access denied", 0x2013: "no usable memory card", 0x2019: "the camera is busy",
    0x201C: "the camera doesn't accept that value", 0x201D: "invalid parameter",
    0xA001: "camera hardware error", 0xA002: "the camera couldn't focus",
    0xA004: "the camera isn't ready for that (is a menu, playback or a warning showing on it?)",
    0xA005: "this setting can't be changed in the current mode",
    0xA008: "the shutter speed is set to Bulb or Time: choose a normal shutter speed",
    0xA009: "mirror-up release mode is on: choose single frame (S) on the release mode dial",
    0xA00A: "the aperture can't be changed in this exposure mode",
    0xA00B: "live view is off", 0xA00C: "the lens reached the end of its focus range",
}

EV_OBJECT_ADDED, EV_CAPTURE_COMPLETE, EV_PROP_CHANGED = 0x4002, 0x400D, 0x4006
EV_SDRAM_OBJECT, EV_SDRAM_COMPLETE = 0xC101, 0xC102
SDRAM_HANDLE = 0xFFFF0001
BACKLASH_STEPS = 100           # the stack approaches Start from this far back, in its own direction

P_BATTERY, P_QUALITY, P_APERTURE, P_FOCUS_MODE = 0x5001, 0x5004, 0x5007, 0x500A
P_SHUTTER, P_PROGRAM, P_ISO = 0x500D, 0x500E, 0x500F
P_LV_STATUS, P_LV_ZOOM, P_LV_PROHIBIT = 0xD1A2, 0xD1A3, 0xD1A4
P_SHUTTER_EXACT = 0xD100      # Nikon: (numerator << 16) | denominator, exact where 0x500D is rounded
P_WB, P_WB_KELVIN = 0x5005, 0xD01E     # white balance mode; Nikon colour temperature in kelvin
WB_KELVIN_MODE = 0x8012                # the "choose colour temperature (K)" white balance
# Nikon exposure delay mode (D750 menu d5): the shutter opens this long after the mirror goes up /
# the release, so vibration dies down.  Not listed in the D750's DeviceInfo, but readable and writable,
# and it applies to PTP captures in live view too (timed: +1/+2/+3 s).  Camera value -> seconds.
P_EXPOSURE_DELAY = 0xD06A
EXPOSURE_DELAYS = {3: 0, 2: 1, 1: 2, 0: 3}

# Why live view can't start (the camera's prohibit bits), most likely first.  From libgphoto2.
LV_PROHIBIT = [
    (8, "the battery is too low"), (17, "the camera is too hot"), (9, "TTL error"),
    (22, "mirror-up is in progress"), (24, "the lens is retracting"),
    (5, "the aperture ring isn't at its minimum (set the lens to its highest f-number)"),
    (15, "the camera is still processing a photo"), (2, "sequence error"),
    (31, "the mode dial isn't on P, S, A or M"), (21, "the shutter speed is Bulb or Time"),
    (20, "the memory card isn't formatted"), (19, "memory card error"),
    (18, "the memory card is write-protected"), (14, "no memory card, or it's write-protected"),
    (12, "a photo is waiting in camera memory"), (4, "a button on the camera is pressed"),
]

# live view zoom (property 0xD1A3): the D750 accepts 0 and 2-7
ZOOMS = [("Fit", 0), ("3×", 3), ("6×", 5), ("1:1", 6), ("2:1", 7)]

_TYPES = {1: "b", 2: "B", 3: "h", 4: "H", 5: "i", 6: "I", 7: "q", 8: "Q"}


class CameraError(Exception):
    """Something the user should be told.  `hint` is extra advice for the message bar."""

    def __init__(self, msg, hint=None, rc=None):
        super().__init__(msg)
        self.hint = hint
        self.rc = rc


class CameraGone(CameraError):
    """The camera disappeared (switched off, unplugged, USB reset): reconnect."""


class LiveViewOff(CameraError):
    pass


# ------------------------------------------------------------------ data sets

class _Reader:
    def __init__(self, b, o=0):
        self.b, self.o = b, o

    def u(self, f):
        v = struct.unpack_from("<" + f, self.b, self.o)[0]
        self.o += struct.calcsize(f)
        return v

    def string(self):
        n = self.u("B")
        s = self.b[self.o:self.o + 2 * n].decode("utf-16-le", "replace").rstrip("\0")
        self.o += 2 * n
        return s

    def array(self, f):
        return [self.u(f) for _ in range(self.u("I"))]

    def value(self, t):
        if t == 0xFFFF:
            return self.string()
        if t & 0x4000:
            return self.array(_TYPES[t & 0xFF])
        return self.u(_TYPES[t])


@dataclass
class DeviceInfo:
    manufacturer: str
    model: str
    version: str
    serial: str
    operations: set
    properties: set


def parse_device_info(b):
    r = _Reader(b)
    r.u("H"), r.u("I"), r.u("H")
    r.string()
    r.u("H")
    ops, _events, props = set(r.array("H")), r.array("H"), set(r.array("H"))
    r.array("H"), r.array("H")
    return DeviceInfo(r.string(), r.string(), r.string(), r.string().lstrip("0"), ops, props)


@dataclass
class PropDesc:
    code: int
    dtype: int
    writable: bool
    current: object
    values: list = field(default_factory=list)     # allowed values when the camera lists them
    range: tuple = None                            # (min, max, step) otherwise


def parse_prop_desc(b):
    r = _Reader(b)
    code, dtype, getset = r.u("H"), r.u("H"), r.u("B")
    r.value(dtype)
    cur = r.value(dtype)
    form = r.u("B")
    d = PropDesc(code, dtype, bool(getset), cur)
    if form == 1:
        d.range = (r.value(dtype), r.value(dtype), r.value(dtype))
    elif form == 2:
        d.values = [r.value(dtype) for _ in range(r.u("H"))]
    return d


def pack_value(dtype, v):
    if dtype == 0xFFFF:
        s = (str(v) + "\0").encode("utf-16-le")
        return struct.pack("<B", len(s) // 2) + s
    return struct.pack("<" + _TYPES[dtype], v)


def parse_events(b):
    """Nikon CheckEvent data: [(event code, parameter), ...]."""
    if not b or len(b) < 2:
        return []
    n = struct.unpack_from("<H", b)[0]
    return [struct.unpack_from("<HI", b, 2 + 6 * i) for i in range(min(n, (len(b) - 2) // 6))]


@dataclass
class ObjectInfo:
    storage: int
    format: int
    size: int
    filename: str


def parse_object_info(b):
    r = _Reader(b)
    storage, fmt = r.u("I"), r.u("H")
    r.u("H")
    size = r.u("I")
    r.o = 52
    return ObjectInfo(storage, fmt, size, r.string())


@dataclass
class LiveViewHeader:
    """Nikon live view header (big-endian, D750 layout).  Areas are in sensor pixels."""
    jpeg_size: tuple
    sensor: tuple
    display: tuple            # (width, height, centre x, centre y) of the area shown
    af: tuple                 # (width, height, centre x, centre y) of the AF area


def parse_live_view(b):
    """-> (LiveViewHeader or None, JPEG bytes or None)."""
    if not b:
        return None, None
    j = b.find(b"\xff\xd8\xff")
    if j < 0:
        return None, None
    hdr = None
    if j >= 32:
        v = struct.unpack_from(">12H", b, 8)
        if v[0] and v[2] and v[4]:
            hdr = LiveViewHeader((v[0], v[1]), (v[2], v[3]), v[4:8], v[8:12])
    return hdr, b[j:]


# ------------------------------------------------------------------ readable values

_SHUTTER_DENOMS = [4000, 3200, 2500, 2000, 1600, 1250, 1000, 800, 640, 500, 400, 320, 250, 200, 160, 125, 100,
                   80, 60, 50, 40, 30, 25, 20, 15, 13, 10, 8, 6, 5, 4, 3, 2.5, 2, 1.6, 1.3]


def _shutter_special(v):
    return {0xFFFFFFFF: "Bulb", 0xFFFFFFFD: "Time"}.get(v, "–" if not v or v >= 0xFFFFFFF0 else None)


def fmt_shutter(v):
    """Standard ExposureTime (0x500D): 1/10000 s units, cut to whole numbers (1/60 is 166)."""
    special = _shutter_special(v)
    if special:
        return special
    if v >= 10000:
        s = v / 10000
        return f'{s:.1f}"'.replace(".0\"", '"')
    d = 10000 / v
    d = min(_SHUTTER_DENOMS, key=lambda n: abs(1 - n / d))
    return f"1/{d:g}"


def fmt_shutter_exact(v):
    """Nikon's exact exposure time (0xD100): numerator and denominator."""
    special = _shutter_special(v)
    if special:
        return special
    num, den = v >> 16, v & 0xFFFF
    if not num or not den:
        return "–"
    if num >= den:
        return f'{num / den:g}"'
    return f"1/{den / num:g}"


def fmt_value(code, v):
    return {P_SHUTTER: fmt_shutter, P_SHUTTER_EXACT: fmt_shutter_exact, P_APERTURE: fmt_aperture,
            P_ISO: fmt_iso, P_WB: fmt_wb, P_WB_KELVIN: fmt_kelvin, P_EXPOSURE_DELAY: fmt_delay}[code](v)


WB_MODES = {1: "Manual", 2: "Auto", 3: "One-push auto", 4: "Daylight", 5: "Fluorescent", 6: "Incandescent",
            7: "Flash", 0x8010: "Cloudy", 0x8011: "Shade", WB_KELVIN_MODE: "Kelvin", 0x8013: "Preset",
            0x8016: "Natural light auto"}


def fmt_wb(v):
    return WB_MODES.get(v, f"WB {v:#06x}")


def fmt_kelvin(v):
    return f"{v} K"


def fmt_delay(v):
    s = EXPOSURE_DELAYS.get(v)
    return "Off" if s == 0 else f"{s} s" if s else f"delay {v}"


def shutter_seconds(v):
    return v / 10000 if v and v < 0xFFFFFFF0 else 0.0


def fmt_aperture(v):
    return f"f/{v / 100:.1f}".replace(".0", "") if v else "f/–"


def fmt_iso(v):
    return f"ISO {v}"


PROGRAMS = {1: "M", 2: "P", 3: "A", 4: "S", 0x8010: "Auto", 0x8011: "Portrait", 0x8012: "Landscape",
            0x8013: "Close-up", 0x8014: "Sports", 0x8016: "Auto (no flash)", 0x8018: "Scene",
            0x8019: "Effects", 0x8050: "U1", 0x8051: "U2"}
FOCUS_MODES = {1: "MF", 2: "AF", 3: "Macro", 0x8010: "AF-S", 0x8011: "AF-C", 0x8012: "AF-A"}
QUALITY = {0: "JPEG Basic", 1: "JPEG Normal", 2: "JPEG Fine", 3: "TIFF", 4: "RAW", 5: "RAW+JPEG",
           6: "RAW+JPEG", 7: "RAW+JPEG", 8: "RAW+JPEG"}


def lv_prohibit_reason(bits):
    for bit, text in LV_PROHIBIT:
        if bits & (1 << bit):
            return text
    return f"the camera reports condition 0x{bits:08X}"


# ------------------------------------------------------------------ other camera apps

_OTHER_APPS = [("cameracontrol", "digiCamControl"), ("nx studio", "NX Studio"), ("nxstudio", "NX Studio"),
               ("nikon transfer", "Nikon Transfer"), ("nktransfer", "Nikon Transfer"),
               ("ncontrolpro", "Camera Control Pro"), ("camera control pro", "Camera Control Pro"),
               ("nikon message", "Nikon Message Center"), ("nkmc", "Nikon Message Center"),
               ("webcam utility", "Nikon Webcam Utility"), ("lightroom", "Lightroom"),
               ("captureone", "Capture One"), ("capture one", "Capture One"),
               ("heliconremote", "Helicon Remote"), ("smartshooter", "Smart Shooter"),
               ("qdslrdashboard", "qDslrDashboard"), ("wiaacmgr", "Windows photo import"),
               ("microsoft.photos", "Windows Photos"), ("photosapp", "Windows Photos")]


def other_camera_apps():
    """Names of running programs that may also talk to the camera and keep it busy."""
    if sys.platform != "win32":
        return []

    class PROCESSENTRY32W(ctypes.Structure):
        _fields_ = [("dwSize", ctypes.c_uint32), ("cntUsage", ctypes.c_uint32),
                    ("th32ProcessID", ctypes.c_uint32), ("th32DefaultHeapID", ctypes.c_size_t),
                    ("th32ModuleID", ctypes.c_uint32), ("cntThreads", ctypes.c_uint32),
                    ("th32ParentProcessID", ctypes.c_uint32), ("pcPriClassBase", ctypes.c_long),
                    ("dwFlags", ctypes.c_uint32), ("szExeFile", ctypes.c_wchar * 260)]

    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.CreateToolhelp32Snapshot.restype = ctypes.c_void_p
    k.Process32FirstW.argtypes = k.Process32NextW.argtypes = [ctypes.c_void_p, ctypes.POINTER(PROCESSENTRY32W)]
    k.CloseHandle.argtypes = [ctypes.c_void_p]
    snap = k.CreateToolhelp32Snapshot(2, 0)
    if not snap or snap == ctypes.c_void_p(-1).value:
        return []
    found = []
    try:
        e = PROCESSENTRY32W(dwSize=ctypes.sizeof(PROCESSENTRY32W))
        ok = k.Process32FirstW(snap, ctypes.byref(e))
        while ok:
            exe = e.szExeFile.lower()
            for key, name in _OTHER_APPS:
                if key in exe and name not in found:
                    found.append(name)
            if exe == "photos.exe" and "Windows Photos" not in found:
                found.append("Windows Photos")
            ok = k.Process32NextW(snap, ctypes.byref(e))
    finally:
        k.CloseHandle(snap)
    return found


def busy_hint():
    apps = other_camera_apps()
    if apps:
        return (f"{', '.join(apps)} {'is' if len(apps) == 1 else 'are'} running and can keep the camera busy: "
                "close {} and click Reconnect.".format("it" if len(apps) == 1 else "them"))
    return ("Close any Explorer window or app showing the camera's files (Photos, NX Studio, "
            "digiCamControl), then click Reconnect.")


# ------------------------------------------------------------------ logging

def get_logger():
    log = logging.getLogger("affinitea.camera")
    if not log.handlers:
        log.setLevel(logging.DEBUG)
        try:
            LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
            h = logging.handlers.RotatingFileHandler(LOG_FILE, maxBytes=2_000_000, backupCount=3,
                                                     encoding="utf-8")
            h.setFormatter(logging.Formatter("%(asctime)s.%(msecs)03d %(levelname)-7s %(message)s",
                                             "%Y-%m-%d %H:%M:%S"))
            log.addHandler(h)
        except OSError:
            log.addHandler(logging.NullHandler())
        log.propagate = False
    return log


# ------------------------------------------------------------------ the camera

_BUSY_HRESULTS = {0x800700AA, 0x80070020, 0x80070079, 0x800705B4}    # busy, sharing, timeouts
_GONE_HRESULTS = {0x8007048F, 0x800701B1, 0x80070651, 0x8007001F, 0x8007045D, 0x80070015,
                  0x80070016, 0x802A0002, 0x802A0006, 0x800700E9, 0x80070006}


class Camera:
    """A connected Nikon camera.  Use from one thread only.  `dev` executes PTP operations
    (wpd.Device, or a stand-in in the tests)."""

    def __init__(self, dev, log=None):
        self.dev = dev
        self.log = log or get_logger()
        self.pos = 0                  # focus position in drive steps, counted from connecting
        self.pos_uncertain = False    # the lens hit an end stop, so `pos` may be off
        self.last_dir = 0             # direction of the last focus move (+1 far, -1 near): for backlash
        self.lv_on = False
        self.descs = {}
        info = parse_device_info(self.call(OP_DEVICE_INFO, read=True, busy=8))
        self.info = info
        missing = {OP_LV_START, OP_MF_DRIVE, OP_CAPTURE} - info.operations
        if "nikon" not in info.manufacturer.lower() or missing:
            raise CameraError(f"{info.manufacturer} {info.model} isn't a Nikon camera this app can drive.")
        try:
            self.lv_on = bool(self.get(P_LV_STATUS))
        except CameraError:
            pass
        self.shutter_code = P_SHUTTER_EXACT if self.has_prop(P_SHUTTER_EXACT) else P_SHUTTER

    @classmethod
    def connect(cls, log=None):
        from . import wpd
        log = log or get_logger()
        try:
            wpd.co_initialize()                    # harmless if this thread already did
            devices = wpd.list_devices()
        except wpd.WpdError as e:
            raise CameraError(f"Windows couldn't list devices: {e}") from None
        nikon = [d for d in devices if "vid_04b0" in d[0].lower() or "nikon" in (d[2] or "").lower()]
        if not nikon:
            raise CameraError("No camera found.", hint="Connect the camera with its USB cable and switch it on.")
        pnp, name, _ = nikon[0]
        try:
            dev = wpd.Device(pnp)
        except wpd.WpdError as e:
            log.error("open %s (%s) failed: %s", name, pnp, e)
            raise CameraError(f"Windows sees the {name} but couldn't open it ({wpd.describe_hresult(e.hresult)}).",
                              hint=busy_hint()) from None
        try:
            cam = cls(dev, log)
        except BaseException:
            dev.close()
            raise
        i = cam.info
        log.info("connected: %s %s firmware %s serial %s", i.manufacturer, i.model, i.version, i.serial)
        apps = other_camera_apps()
        if apps:
            log.warning("other camera apps running: %s", ", ".join(apps))
        return cam

    def close(self):
        if self.dev is None:
            return
        try:
            if self.lv_on:
                self.lv_stop()
        except CameraError:
            pass
        try:
            self.dev.close()
        finally:
            self.dev = None
            self.log.info("disconnected")

    # -------------------------------------------------------------- operations
    def run(self, code, *params, data=None, read=False, busy=5.0):
        """One PTP operation, retried while the camera is busy (up to `busy` seconds).
        -> (response code, response params, data)."""
        from . import wpd
        if self.dev is None:
            raise CameraGone("The camera is not connected.")
        name = OP_NAMES.get(code, f"0x{code:04X}")
        t0 = time.perf_counter()
        delay, busy_since, tries = 0.02, None, 0
        while True:
            tries += 1
            try:
                rc, rp, out = self.dev.execute(code, params, data=data, read=read, what=name)
            except wpd.WpdError as e:
                hr = e.hresult
                if hr in _BUSY_HRESULTS and busy <= 0:
                    return RC_BUSY, [], None                  # the caller polls by itself
                if hr in _BUSY_HRESULTS and time.perf_counter() - t0 < busy:
                    if busy_since is None:
                        busy_since = time.perf_counter()
                        self.log.warning("%s: Windows reports the device busy (%s), retrying",
                                         name, wpd.describe_hresult(hr))
                    time.sleep(delay)
                    delay = min(delay * 2, 0.5)
                    continue
                self.log.error("%s%s failed: %s", name, list(params), e)
                if hr in _GONE_HRESULTS:
                    raise CameraGone("The camera stopped responding or was disconnected.",
                                     hint="Check the cable and that the camera is on; it reconnects by itself.") from None
                if hr in _BUSY_HRESULTS:
                    raise CameraError("The camera stayed busy.", hint=busy_hint()) from None
                raise CameraError(f"The camera didn't respond ({wpd.describe_hresult(hr)}).",
                                  hint=busy_hint()) from None
            if rc == RC_BUSY and time.perf_counter() - t0 < busy:
                if busy_since is None:
                    busy_since = time.perf_counter()
                    if code not in _QUIET:
                        self.log.debug("%s: camera busy, waiting", name)
                time.sleep(delay)
                delay = min(delay * 1.5, 0.25)
                continue
            dt = time.perf_counter() - t0
            if code not in _QUIET or (rc != OK and rc != RC_BUSY and code != OP_LV_IMAGE):
                shown = [f"0x{p:04X}" if p > 0xFFFF or (i == 0 and code in (OP_PROP_DESC, OP_GET_PROP, OP_SET_PROP))
                         else p for i, p in enumerate(params)]
                self.log.debug("%s%s -> %s %.0f ms%s%s", name, shown,
                               rc_name(rc), dt * 1000, f" {len(out)} bytes" if out else "",
                               f" ({tries} tries)" if tries > 1 else "")
            if rc == RC_BUSY and busy > 0:
                self.log.warning("%s: camera still busy after %.1f s", name, dt)
            elif busy_since is not None and dt > 1.0:
                self.log.info("%s: camera was busy for %.1f s", name, dt)
            return rc, rp, out

    def call(self, code, *params, data=None, read=False, busy=5.0, accept=()):
        """Like run(), but a response other than OK (or one in `accept`) raises CameraError.
        Returns the data read (or the response code when nothing is read)."""
        rc, rp, out = self.run(code, *params, data=data, read=read, busy=busy)
        if rc != OK and rc not in accept:
            raise self.error(code, rc)
        return out if read else rc

    def error(self, code, rc):
        name = OP_NAMES.get(code, f"0x{code:04X}")
        text = RC_TEXT.get(rc, f"error 0x{rc:04X}")
        self.log.error("%s failed: %s (0x%04X)", name, text, rc)
        hint = busy_hint() if rc == RC_BUSY else None
        cls = LiveViewOff if rc == RC_NOT_LIVEVIEW else CameraError
        return cls(text[0].upper() + text[1:] + ".", hint=hint, rc=rc)

    def wait_ready(self, timeout=10.0, what="the camera"):
        """Poll DeviceReady until the camera is no longer busy.  -> its final response code."""
        t0 = time.perf_counter()
        while True:
            rc, _, _ = self.run(OP_DEVICE_READY, busy=0)
            if rc != RC_BUSY:
                return rc
            if time.perf_counter() - t0 > timeout:
                self.log.error("%s: still busy after %.0f s", what, timeout)
                raise CameraError(f"The camera stayed busy for {timeout:.0f} s ({what}).", hint=busy_hint(), rc=RC_BUSY)
            time.sleep(0.02)

    # -------------------------------------------------------------- properties
    def has_prop(self, code):
        rc, _, data = self.run(OP_PROP_DESC, code, read=True)
        if rc == OK and data:
            self.descs[code] = parse_prop_desc(data)
            return True
        return False

    def desc(self, code, refresh=False):
        if refresh or code not in self.descs:
            self.descs[code] = parse_prop_desc(self.call(OP_PROP_DESC, code, read=True))
        return self.descs[code]

    def get(self, code):
        d = self.desc(code)
        return _Reader(self.call(OP_GET_PROP, code, read=True)).value(d.dtype)

    def set(self, code, value):
        d = self.desc(code)
        self.call(OP_SET_PROP, code, data=pack_value(d.dtype, value))
        self.wait_ready(5, "changing a setting")
        self.log.info("set 0x%04X = %r", code, value)

    def events(self):
        return parse_events(self.call(OP_CHECK_EVENT, read=True, busy=2))

    def status(self):
        """Current settings for display: {code: value}, and under "edit" the exposure settings
        the user can change: [(kind, code, current, allowed values), ...]."""
        st = {}
        for code in (P_BATTERY, P_PROGRAM, P_FOCUS_MODE, P_QUALITY, P_LV_ZOOM):
            try:
                st[code] = self.get(code)
            except CameraError:
                pass
        st["edit"] = []
        for kind, code in (("shutter", self.shutter_code), ("aperture", P_APERTURE), ("iso", P_ISO),
                           ("wb", P_WB), ("kelvin", P_WB_KELVIN), ("delay", P_EXPOSURE_DELAY)):
            if code in (P_WB, P_WB_KELVIN, P_EXPOSURE_DELAY) and not self.has_prop(code):
                continue
            try:
                d = self.desc(code, refresh=True)
                values = list(d.values)
                if not values and d.range and d.range[2] > 0:
                    lo, hi, step = d.range
                    values = list(range(lo, hi + 1, step))
                if kind == "delay":                     # known values only, Off first
                    values = sorted((v for v in values if v in EXPOSURE_DELAYS), key=EXPOSURE_DELAYS.get)
                st["edit"].append((kind, code, d.current, values))
            except CameraError:
                pass
        return st

    # -------------------------------------------------------------- live view
    def lv_start(self):
        try:
            bits = self.get(P_LV_PROHIBIT)
        except CameraError:
            bits = 0
        if bits:
            raise CameraError(f"Live view can't start: {lv_prohibit_reason(bits)}.")
        rc = self.call(OP_LV_START, busy=8, accept=(0xA004,))
        if rc == OK:
            rc = self.wait_ready(8, "starting live view")
        if rc != OK:
            try:
                bits = self.get(P_LV_PROHIBIT)
            except CameraError:
                bits = 0
            if bits:
                raise CameraError(f"Live view can't start: {lv_prohibit_reason(bits)}.")
            raise self.error(OP_LV_START, rc)
        self.lv_on = True
        self.log.info("live view on")

    def lv_stop(self):
        self.lv_on = False
        self.call(OP_LV_END, accept=(RC_NOT_LIVEVIEW, 0xA004))
        self.wait_ready(5, "ending live view")
        self.log.info("live view off")

    def lv_frame(self):
        """-> (LiveViewHeader, JPEG bytes), or None when the camera skipped a frame (busy)."""
        rc, _, data = self.run(OP_LV_IMAGE, read=True, busy=0)
        if rc == RC_NOT_LIVEVIEW:
            self.lv_on = False
            raise LiveViewOff("Live view was turned off on the camera.", rc=rc)
        if rc != OK:
            return None
        hdr, jpeg = parse_live_view(data)
        return (hdr, jpeg) if jpeg else None

    def zoom(self, level):
        self.set(P_LV_ZOOM, level)

    def af_point(self, x, y):
        self.call(OP_AF_AREA, int(x), int(y))
        self.wait_ready(5, "moving the focus point")

    def autofocus(self):
        if not self.lv_on:
            self.lv_start()
        self.call(OP_AF_DRIVE, busy=5)
        rc = self.wait_ready(15, "autofocus")
        self.pos, self.pos_uncertain = 0, False          # the lens moved by an unknown amount
        if rc != OK:
            raise self.error(OP_AF_DRIVE, rc)

    # -------------------------------------------------------------- focus drive
    def manual_focus(self):
        try:
            return self.get(P_FOCUS_MODE) == 1
        except CameraError:
            return False

    def focus_by(self, steps):
        """Drive the lens `steps` toward infinity (+) or the closest distance (-).
        -> True if it hit the end of its range (then `pos` is uncertain)."""
        steps = int(steps)
        if steps:
            self.last_dir = 1 if steps > 0 else -1
        while steps:
            n = max(-32767, min(32767, steps))
            steps -= n
            if self._drive(n):
                self.pos_uncertain = True
                self.pos += n
                self.log.info("focus: end of range reached (position now uncertain)")
                return True
            self.pos += n
        return False

    def _drive(self, n):
        for attempt in (0, 1):
            rc, _, _ = self.run(OP_MF_DRIVE, 2 if n > 0 else 1, abs(n), busy=8)
            if rc == RC_NOT_LIVEVIEW and attempt == 0:
                self.log.info("focus: live view was off, starting it")
                self.lv_start()
                continue
            break
        if rc in (RC_MF_END, RC_MF_SHORT):
            return True
        if rc != OK:
            if rc in (0xA004, 0x2005, 0x2006) and self.manual_focus():
                raise CameraError("The camera can't drive the focus: it is set to manual focus.",
                                  hint="Set the focus switches on the lens and the camera to AF (A or M/A), "
                                       "not M: the app moves the focus with the AF motor.", rc=rc)
            raise self.error(OP_MF_DRIVE, rc)
        rc = self.wait_ready(15, "focusing")
        if rc in (RC_MF_END, RC_MF_SHORT):
            return True
        if rc != OK:
            raise self.error(OP_MF_DRIVE, rc)
        return False

    # -------------------------------------------------------------- capture
    def capture(self, to_card, exposure=0.0):
        """Take one photo without autofocus.  to_card=False keeps it in camera memory only
        (it must then be downloaded).  -> handles of the new files."""
        self.events()                                       # forget older events
        self.call(OP_CAPTURE, 0xFFFFFFFF, 0 if to_card else 1, busy=10)
        rc = self.wait_ready(30 + exposure, "taking the photo")
        if rc != OK:
            raise self.error(OP_CAPTURE, rc)
        handles, done, last = [], False, None
        deadline = time.perf_counter() + 20 + exposure
        while time.perf_counter() < deadline:
            for c, p in self.events():
                if c in (EV_OBJECT_ADDED, EV_SDRAM_OBJECT):
                    handles.append(p or SDRAM_HANDLE)
                    last = time.perf_counter()
                elif c in (EV_CAPTURE_COMPLETE, EV_SDRAM_COMPLETE):
                    done = True
            if handles and (done or (not to_card and time.perf_counter() - last > 0.4)):
                return handles
            time.sleep(0.04)
        raise CameraError("The camera took the photo but never reported the file.",
                          hint="Check the camera's screen for a card warning.")

    def download(self, handle):
        """-> (camera's file name, file bytes)."""
        info = parse_object_info(self.call(OP_OBJECT_INFO, handle, read=True, busy=10))
        t0 = time.perf_counter()
        data = self.call(OP_GET_OBJECT, handle, read=True, busy=10)
        dt = time.perf_counter() - t0
        if info.size not in (0, 0xFFFFFFFF) and len(data) != info.size:
            self.log.error("download %s: got %d of %d bytes", info.filename, len(data), info.size)
            raise CameraError(f"The download of {info.filename} was incomplete.")
        self.log.info("downloaded %s (%.1f MB, %.2f s)", info.filename, len(data) / 1e6, dt)
        return info.filename, data


def rc_name(rc):
    return {OK: "OK", RC_BUSY: "Busy"}.get(rc) or f"0x{rc:04X}"


# ------------------------------------------------------------------ stack planning

@dataclass
class StackPlan:
    start: int          # focus position of the first shot
    direction: int      # +1 toward infinity, -1 toward close
    step: int           # drive steps between shots
    shots: int


def plan_stack(current, start, end, step, shots, lock="step"):
    """Work out a stack.  `start`/`end` are focus positions or None.  With both set, `lock`
    says which of step/shots the user chose; the other is derived so the stack covers the range.
    Without an end the stack runs from start (or the current position) toward infinity."""
    s = current if start is None else start
    step, shots = max(1, int(step)), max(1, int(shots))
    if end is None or end == s:
        return StackPlan(s, 1, step, shots)
    dist = abs(end - s)
    direction = 1 if end > s else -1
    if lock == "shots" and shots > 1:
        step = max(1, round(dist / (shots - 1)))
    else:
        shots = -(-dist // step) + 1                    # enough shots to reach the end
    return StackPlan(s, direction, step, shots)


def next_name(folder, prefix):
    """The next free 'Stack001' / 'Shot001' style name in `folder`."""
    pat = re.compile(re.escape(prefix) + r"(\d+)", re.I)
    n = 0
    try:
        for p in Path(folder).iterdir():
            m = pat.match(p.name)
            if m:
                n = max(n, int(m.group(1)))
    except OSError:
        pass
    return f"{prefix}{n + 1:03d}"


def day_folder(root, today=None):
    return Path(root) / (today or date.today()).isoformat()


# ------------------------------------------------------------------ live view aids
# Worked out on the camera thread, on the live-view JPEG at its own size (640×424 on a D750, which
# is smaller than the screen), then the masks are scaled up with the picture.

PEAK_LEVELS = ("Low", "Med", "High")
# per level: (lowest edge strength that counts, fraction of the frame's strongest edges)
_PEAK_THRESH = ((40, 0.50), (28, 0.36), (19, 0.25))
PEAK_COLOR = (255, 32, 32)
CLIP_LEVEL = 251                  # a channel at or above this is shown as blown out


def peaking_mask(y, level=1):
    """Focus peaking: y is a 2-D uint8 luminance array; -> bool array, True on crisp edges.
    Edge strength is the Sobel gradient (|gx| + |gy|, scaled to 0..510), which smooths across the
    edge and so ignores most JPEG noise.  An edge counts when it is above a floor (so a blurred
    frame shows nothing) and among the strongest edges in the frame (so the sharpest plane stands
    out whatever the subject's contrast)."""
    import numpy as np
    y = np.asarray(y, dtype=np.int16)
    m = np.zeros(y.shape, bool)
    if y.shape[0] < 3 or y.shape[1] < 3:
        return m
    v = y[:-2] + 2 * y[1:-1] + y[2:]                 # vertical [1 2 1]
    gx = np.abs(v[:, 2:] - v[:, :-2])
    h = y[:, :-2] + 2 * y[:, 1:-1] + y[:, 2:]        # horizontal [1 2 1]
    gx += np.abs(h[2:] - h[:-2])
    g = gx >> 2
    floor, frac = _PEAK_THRESH[min(max(int(level), 0), 2)]
    sub = g[::3, ::3].ravel()
    k = int(sub.size * 0.998)
    top = int(np.partition(sub, k)[k])
    m[1:-1, 1:-1] = g >= max(floor, frac * top)
    return m


def clipping_mask(rgb):
    """Blown highlights: rgb is an (h, w, 3) uint8 array; -> bool array."""
    import numpy as np
    return np.asarray(rgb).max(axis=2) >= CLIP_LEVEL


# ------------------------------------------------------------------ live view graphs (histogram, sharpness)

SHADOW_LEVEL = 4                  # a channel at or below this counts as crushed to black


def live_histogram(rgb, step=2):
    """Lightroom-style histogram of a live view frame: rgb is an (h, w, 3) uint8 array, sampled every
    `step`-th pixel each way (cheap).  -> (4, 256) int array: R, G, B and luminance counts."""
    import numpy as np
    a = np.asarray(rgb)[::step, ::step].reshape(-1, 3)
    y = (a[:, 0].astype(np.uint16) * 77 + a[:, 1].astype(np.uint16) * 150 + a[:, 2].astype(np.uint16) * 29) >> 8
    return np.stack([np.bincount(a[:, k], minlength=256) for k in range(3)] + [np.bincount(y, minlength=256)])


def clipped_fraction(hist):
    """-> (shadows, highlights): for each row of a live_histogram, the fraction of pixels crushed to
    black (<= SHADOW_LEVEL) and blown out (>= CLIP_LEVEL)."""
    import numpy as np
    h = np.asarray(hist, dtype=np.float64)
    n = np.maximum(h.sum(axis=1), 1)
    return h[:, :SHADOW_LEVEL + 1].sum(axis=1) / n, h[:, CLIP_LEVEL:].sum(axis=1) / n


def focus_score(y):
    """Sharpness of a 2-D uint8 luminance array: the RMS of the Laplacian (fine detail only, so it rises
    steeply as the subject comes into focus; on live view frames it was 3-4x more selective than a Sobel
    gradient energy) divided by the mean brightness, so changing the exposure barely moves it.  Higher
    is sharper; a blurred patch keeps a small floor from noise.  Only meaningful compared with other
    frames of the same scene and region."""
    import math
    import numpy as np
    y = np.asarray(y, dtype=np.float32)
    if y.ndim != 2 or y.shape[0] < 3 or y.shape[1] < 3:
        return 0.0
    lap = 4 * y[1:-1, 1:-1] - y[:-2, 1:-1] - y[2:, 1:-1] - y[1:-1, :-2] - y[1:-1, 2:]
    return math.sqrt(float(np.mean(lap * lap))) / max(float(y.mean()), 8.0)


def af_region(hdr, shape):
    """The AF box of a live view header in the frame's pixels: -> (y0, y1, x0, x1), or None when it is
    unknown or (nearly) outside the picture."""
    import math
    if hdr is None:
        return None
    H, W = shape[:2]
    dw, dh, dcx, dcy = hdr.display
    aw, ah, acx, acy = hdr.af
    if not (dw and dh and aw and ah):
        return None
    sx, sy = W / dw, H / dh
    left, top = dcx - dw / 2, dcy - dh / 2
    x0, x1 = max(0, int((acx - aw / 2 - left) * sx)), min(W, int(math.ceil((acx + aw / 2 - left) * sx)))
    y0, y1 = max(0, int((acy - ah / 2 - top) * sy)), min(H, int(math.ceil((acy + ah / 2 - top) * sy)))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    return y0, y1, x0, x1


def frame_stats(rgb, hdr):
    """Everything the graphs need from one decoded live view frame (before any aids are drawn):
    histogram, sharpness in the AF box and over the whole frame, and a key for what is being looked at
    (zoomed area and AF box: scores are only comparable while it stays the same)."""
    import numpy as np
    a = np.asarray(rgb)
    y = ((a[..., 0].astype(np.uint16) * 77 + a[..., 1].astype(np.uint16) * 150
          + a[..., 2].astype(np.uint16) * 29) >> 8).astype(np.uint8)
    r = af_region(hdr, a.shape)
    return dict(hist=live_histogram(a),
                af=focus_score(y[r[0]:r[1], r[2]:r[3]]) if r else None,
                whole=focus_score(y),
                view=(tuple(hdr.display), tuple(hdr.af)) if hdr is not None else None)


_stripes = {}


def _stripe_mask(shape):
    """Diagonal zebra stripes as a bool array, cached per size."""
    m = _stripes.get(shape)
    if m is None:
        import numpy as np
        yy, xx = np.ogrid[0:shape[0], 0:shape[1]]
        m = ((xx + yy) // 6) % 2 == 0
        _stripes.clear()
        _stripes[shape] = m
    return m


def _paint(im, m, color, stripes=False):
    """Paint the pixels of `im` covered by the bool mask m (at the JPEG's size, scaled up as blocks
    to im's size) in `color`; with stripes, only every other diagonal band (zebra).  -> the image.
    Few pixels (the usual case for peaking) are drawn as points; many go through a full array."""
    import math
    import numpy as np
    from PIL import Image, ImageDraw
    w, h = im.size
    sx, sy = w / m.shape[1], h / m.shape[0]
    n = max(1, math.ceil(max(sx, sy)))
    count = int(np.count_nonzero(m))
    if count * n * n > 150_000:
        if m.shape != (h, w):
            m = np.asarray(Image.fromarray(m.view(np.uint8)).resize((w, h), Image.NEAREST)).view(bool)
        if stripes:
            m = m & _stripe_mask(m.shape)
        a = np.array(im)
        a[m] = color
        return Image.fromarray(a)
    ys, xs = np.nonzero(m)
    off = np.arange(n, dtype=np.int32)
    X = ((xs * sx).astype(np.int32)[:, None, None] + off[None, None, :]).repeat(n, 1).ravel()
    Y = ((ys * sy).astype(np.int32)[:, None, None] + off[None, :, None]).repeat(n, 2).ravel()
    keep = (X < w) & (Y < h)
    if stripes:
        keep &= ((X + Y) // 6) % 2 == 0
    ImageDraw.Draw(im).point(np.stack([X[keep], Y[keep]], 1).ravel().tolist(), fill=color)
    return im


def apply_aids(im, size, peaking=False, level=1, clipping=False, grid=False):
    """Scale the live-view picture `im` (RGB) to `size` and draw the chosen aids on it:
    focus peaking (red edges), clipping (zebra stripes on blown highlights), a thirds grid.
    The masks are found at the JPEG's own size (cheap) and scaled up with the picture."""
    import numpy as np
    from PIL import Image, ImageDraw
    scale = size[0] / im.width
    if (peaking or clipping) and scale < 1:            # bigger than the screen: work on the scaled one
        im, scale = im.resize(size, Image.BILINEAR), 1.0
    clip = clipping_mask(np.asarray(im)) if clipping else None
    peak = peaking_mask(np.asarray(im.convert("L")), level) if peaking else None
    im = im.resize(size, Image.BICUBIC if scale > 1 else Image.BILINEAR) if size != im.size else im.copy()
    if clip is not None and clip.any():
        im = _paint(im, clip, (0, 0, 0), stripes=True)
    if peak is not None and peak.any():
        im = _paint(im, peak, PEAK_COLOR)
    if grid:
        d = ImageDraw.Draw(im)
        w, h = size
        col = (200, 200, 200)
        for i in (1, 2):
            d.line([(w * i // 3, 0), (w * i // 3, h)], fill=col)
            d.line([(0, h * i // 3), (w, h * i // 3)], fill=col)
        cx, cy, r = w // 2, h // 2, max(6, min(w, h) // 40)
        d.line([(cx - r, cy), (cx + r, cy)], fill=col)
        d.line([(cx, cy - r), (cx, cy + r)], fill=col)
    return im


# ------------------------------------------------------------------ quick stack preview from live view
# Sweep the focus over Start → End, take a live view frame at each place and fuse them: every pixel comes
# from the frame with the most local detail there (smoothed squared Laplacian).  A preview only: the frames
# are 640×424 JPEGs and aren't aligned, so a lens that changes magnification as it focuses softens the edges.

PREVIEW_MAX_FRAMES = 24


def preview_positions(start, end, step, most=PREVIEW_MAX_FRAMES):
    """Focus positions for a preview sweep, Start and End included: the stack's own step, or a coarser
    one so there are at most `most` frames."""
    dist = abs(end - start)
    if not dist:
        return [start]
    n = max(2, min(most, -(-dist // max(1, int(step))) + 1))
    return [round(start + (end - start) * i / (n - 1)) for i in range(n)]


def _box_mean(a, r):
    """Mean over a (2r+1)² window in the last two axes, edges renormalised.  a: float32 array."""
    import numpy as np
    for ax in (a.ndim - 2, a.ndim - 1):
        n = a.shape[ax]
        c = np.cumsum(a, axis=ax, dtype=np.float32)
        c = np.concatenate([np.zeros_like(np.take(c, [0], axis=ax)), c], axis=ax)
        i = np.arange(n)
        lo, hi = np.clip(i - r, 0, n), np.clip(i + r + 1, 0, n)
        shape = [1] * a.ndim
        shape[ax] = n
        a = (np.take(c, hi, axis=ax) - np.take(c, lo, axis=ax)) / (hi - lo).astype(np.float32).reshape(shape)
    return a


# A pixel counts as "in focus somewhere" when its best frame has this many times its average detail over the
# sweep.  Measured on D750 live view of out-of-focus scenes: JPEG noise alone gets above 3 on 2-8% of
# pixels, above 4 on under 2% (removed by the median filter); a textured subject passing through focus
# reaches 7-8.
PEAK_RATIO = 4.0


def fuse_focus_stack(frames, radius=4, smooth=7):
    """frames: (h, w, 3) uint8 arrays of one scene focused at different depths, in sweep order.
    -> (fused (h, w, 3) uint8, depth (h, w) uint8: the frame each pixel came from,
        detailed (h, w) bool: where one frame is clearly the sharpest; elsewhere (flat, or never in focus)
        the choice is a guess).
    Detail is the squared Laplacian averaged over a (2·radius+1)² window and smoothed across neighbouring
    frames (JPEG noise differs from frame to frame, real focus doesn't); the depth map is median-filtered
    (`smooth` px) so what noise is left doesn't speckle the picture."""
    import numpy as np
    from PIL import Image, ImageFilter
    st = np.stack([np.asarray(f, dtype=np.uint8) for f in frames])
    k = len(st)
    g = st.astype(np.float32) @ np.float32([0.299 / 255, 0.587 / 255, 0.114 / 255])
    lap = np.zeros_like(g)
    lap[:, 1:-1, 1:-1] = (4 * g[:, 1:-1, 1:-1] - g[:, :-2, 1:-1] - g[:, 2:, 1:-1]
                          - g[:, 1:-1, :-2] - g[:, 1:-1, 2:])
    e = _box_mean(lap * lap, radius)
    if k >= 3:
        p = np.concatenate([e[:1], e, e[-1:]])
        e = (p[:-2] + 2 * p[1:-1] + p[2:]) * 0.25
    depth = e.argmax(axis=0).astype(np.uint8)
    ratio = e.max(axis=0) / (e.mean(axis=0) + 1e-12)
    sure = ((ratio >= min(PEAK_RATIO, 1 + 0.2 * (k - 1))) * 255).astype(np.uint8)   # a short sweep can't reach 3
    if smooth > 1 and k > 1:
        depth = np.asarray(Image.fromarray(depth).filter(ImageFilter.MedianFilter(smooth | 1)))
        sure = np.asarray(Image.fromarray(sure).filter(ImageFilter.MedianFilter(smooth | 1)))
    fused = np.take_along_axis(st, depth.astype(np.intp)[None, :, :, None], axis=0)[0]
    sure = sure > 0
    if k >= 3:          # where no frame is clearly sharpest, the average is smoother than a patchwork of frames
        avg = (st.sum(axis=0, dtype=np.uint32) + k // 2) // k
        fused = np.where(sure[..., None], fused, avg.astype(np.uint8))
    return fused, depth, sure


# Start (near) blue → cyan → green → yellow → End (far) red
_DEPTH_STOPS = ((0.0, (60, 110, 255)), (0.3, (0, 210, 230)), (0.5, (70, 215, 70)), (0.72, (250, 215, 0)),
                (1.0, (255, 60, 40)))


def depth_image(depth, n, fused, detailed):
    """Colour a preview's depth map: the frame each pixel came from, Start blue through green to End red,
    shaded by the fused picture's brightness.  Where no frame is clearly sharpest (flat areas, or parts never
    in focus) it stays grey.  -> (h, w, 3) uint8."""
    import numpy as np
    t = depth.astype(np.float32) / max(1, n - 1)
    xs = [s[0] for s in _DEPTH_STOPS]
    rgb = np.stack([np.interp(t, xs, [s[1][c] for s in _DEPTH_STOPS]) for c in range(3)], -1)
    lum = np.asarray(fused, np.float32) @ np.float32([0.299 / 255, 0.587 / 255, 0.114 / 255])
    rgb *= (0.4 + 0.6 * lum)[..., None]
    grey = (lum * 150)[..., None]
    out = np.where(np.asarray(detailed)[..., None], rgb, grey)
    return np.clip(out, 0, 255).astype(np.uint8)


def range_ends(depth, n, detailed):
    """How much of the in-focus area is sharpest in the first and in the last frame: -> (first, last)
    fractions.  A lot at one end suggests the subject goes on beyond Start or End."""
    import numpy as np
    m = np.asarray(detailed, bool)
    total = int(np.count_nonzero(m))
    if not total or n < 2:
        return 0.0, 0.0
    return (int(np.count_nonzero(m & (depth == 0))) / total,
            int(np.count_nonzero(m & (depth == n - 1))) / total)


# ------------------------------------------------------------------ software autofocus (click to focus)

# Contrast-detect autofocus done here rather than by the camera, so the lens moves only with focus_by and the
# position counter stays exact (the camera's own AF moves it an unknown amount, which loses Start and End).
# Measured on a D750 with a macro lens at fit view: the sharpness peak in the AF box is narrow (about 80-100
# drive steps wide, in a range of ~7300) and away from it the score is flat and noisy, so a plain hill climb
# gets lost: the search scans in coarse steps that can't jump over the peak, then refines around the best one
# in fine steps taken in one direction (reversing shifts the peak by 20-70 steps: gear slack).  Each sample
# costs ~0.2 s (the move's round trips, then waiting out the live view's lag), so 4 s covers about ±600 steps.
AF_COARSE = 70              # scan step (drive steps): under the peak's width, so a sample always lands on it
AF_FINE = 15                # refining step
AF_TIME = 4.0               # give up scanning after this long (s)
AF_BLOCK = 8                # coarse samples on one side before trying the other side
AF_PEAK = 1.5               # a peak counts when it is this many times the typical (median) score...
AF_PASSED = 0.7             # ...and the scan has gone past it (score down to this fraction of the best)
AF_SETTLE = 0.07            # live view frames lag the lens: ignore frames for this long after a move (s)


class FocusCancelled(Exception):
    pass


def af_box_score(hdr, jpeg):
    """focus_score of the AF box in a live view JPEG; None if the box is unknown."""
    import numpy as np
    from PIL import Image
    im = Image.open(io.BytesIO(jpeg))
    im.draft("L", im.size)
    y = np.asarray(im.convert("L"))
    r = af_region(hdr, y.shape)
    return focus_score(y[r[0]:r[1], r[2]:r[3]]) if r else None


def lv_af_score(cam, frames=2, settle=AF_SETTLE, timeout=1.5):
    """Sharpness of the AF box once the live view shows the lens where it is now: frames taken in the
    first `settle` s are skipped, then the scores of `frames` different frames are averaged.
    -> (score or None, the last (header, jpeg) or None)."""
    t0 = time.monotonic()
    ok_at, prev, got, last = t0 + settle, None, [], None
    while len(got) < frames and time.monotonic() - t0 < timeout:
        r = cam.lv_frame()
        if r is None or r[1] == prev:
            time.sleep(0.006)
            continue
        prev = r[1]
        if time.monotonic() < ok_at:
            continue
        s = af_box_score(*r)
        if s is None:
            return None, r
        got.append(s)
        last = r
    return (sum(got) / len(got) if got else None), last


def _peak_of(ps, ss):
    """Vertex of a Gaussian (a parabola in log score) through three equally spaced samples around the best
    one; -> a position between the outer two."""
    import math
    a, b, c = (math.log(max(s, 1e-9)) for s in ss)
    den = a - 2 * b + c
    if den >= 0:
        return ps[1]
    off = 0.5 * (a - c) / den                          # in units of the spacing
    return ps[1] + max(-0.5, min(0.5, off)) * (ps[2] - ps[1])


def contrast_af(goto, score, start, coarse=AF_COARSE, fine=AF_FINE, limit=AF_TIME,
                cancelled=lambda: False, clock=time.monotonic, backlash=BACKLASH_STEPS):
    """Software contrast-detect autofocus by moving the lens in whole drive steps.
    goto(pos) moves the lens to the absolute position `pos` (-> True if it hit the end of its range);
    score(fine) -> sharpness of the AF box in a live view frame taken after the move (fine: average more
    frames).  Scans outward from `start` in `coarse` steps (first the way the score rises) until it has
    passed a clear peak or runs out of time, then sweeps across the best sample in `fine` steps, moving the
    same way the scan crossed the peak (the gears' slack and drive errors shift the peak by a few tens of
    steps between directions), and ends at the sharpest position approached from that same side.
    -> dict(pos, score, found, cancelled, timed_out, end, evals).  When nothing in the scan stands out the
    lens goes back to `start` (found False, gave_up True)."""
    t_end = clock() + limit
    seen, came = {}, {}                  # coarse samples, and the direction each was approached from
    info = dict(found=False, cancelled=False, timed_out=False, end=False, evals=0)
    state = dict(at=start, dir=0)

    def move(p):
        if cancelled():
            raise FocusCancelled
        if p == state["at"]:
            return True
        state["dir"] = 1 if p > state["at"] else -1
        state["at"] = p
        if goto(p):
            info["end"] = True
            return False
        return True

    def at(p, fine_=False):
        if not move(p):
            return None
        info["evals"] += 1
        return score(fine_)

    def coarse_at(p):
        if p not in seen:
            s = at(p)
            if s is None:
                return None
            seen[p], came[p] = s, state["dir"]
        return seen[p]

    def typical():
        v = sorted(seen.values())
        return v[len(v) // 2]

    def finish(p):
        if state["at"] != p:
            if state["dir"] and (p - state["at"]) * state["dir"] < 0:
                move(p - state["dir"] * backlash)
            move(p)

    try:
        s0 = coarse_at(start)
        # ---- coarse scan: the rising side first, in blocks, alternating sides until a peak is passed
        up = coarse_at(start + coarse)
        frontier = {1: start + coarse if up is not None else None, -1: start}
        side = 1 if up is not None and up >= s0 else -1
        n_side = 0
        while True:
            best = max(seen, key=seen.get)
            sb = seen[best]
            if sb >= AF_PEAK * typical() and best - coarse in seen and best + coarse in seen \
                    and min(seen[best - coarse], seen[best + coarse]) <= AF_PASSED * sb:
                info["found"] = True
                break
            if clock() >= t_end:
                info["timed_out"] = True
                break
            if frontier[side] is None or n_side >= AF_BLOCK:
                if frontier[-side] is not None:
                    side, n_side = -side, 0
                elif frontier[side] is None:
                    break                                   # both ends of the lens reached
                else:
                    n_side = 0
            p = frontier[side] + side * coarse
            if coarse_at(p) is None:
                frontier[side] = None
                continue
            frontier[side] = p
            n_side += 1
            if sb >= AF_PEAK * typical() and abs(p - best) <= coarse:
                n_side = min(n_side, AF_BLOCK - 2)          # something stands out here: finish looking at it
        best = max(seen, key=seen.get)
        if seen[best] < 1.15 * typical() and not info["found"]:
            finish(start)                                   # nothing to focus on here
            info.update(pos=start, score=s0, gave_up=True)
            return info
        # ---- refine: fine samples across the best one, taken the way the scan crossed it
        nb = [seen.get(best - coarse), seen[best], seen.get(best + coarse)]
        bracketed = None not in nb and nb[1] > max(nb[0], nb[2])
        centre = round(_peak_of((best - coarse, best, best + coarse), nb)) if bracketed else best
        d = came.get(best) or state["dir"] or 1
        fs = {}
        for _ in range(2):
            pts = [centre + d * k * fine for k in range(-3, 4)]
            if (pts[0] - state["at"]) * d <= 0 or state["dir"] != d:
                move(pts[0] - d * backlash)                 # back off, then come forward
            got = {}
            for p in pts:
                s = at(p, True)
                if s is None:
                    break
                got[p] = s
                if len(got) >= 3 and s < AF_PASSED * max(got.values()):
                    break                                   # clearly past the peak
            fs.update(got)
            if not got:
                break
            fb = max(got, key=got.get)
            if fb != pts[0] or len(got) < 2:
                break
            centre = fb - d * 3 * fine                      # the peak is before this sweep: look there
        if not fs:
            info.update(pos=state["at"], score=None)
            return info
        fb = max(fs, key=fs.get)
        target = fb
        if fb - fine in fs and fb + fine in fs:
            target = round(_peak_of((fb - fine, fb, fb + fine), [fs[fb - fine], fs[fb], fs[fb + fine]]))
        finish(target)
        info.update(pos=target, score=fs[fb], found=info["found"] or bracketed)
        return info
    except FocusCancelled:
        info.update(pos=state["at"], score=None, cancelled=True)
        return info


# ------------------------------------------------------------------ the camera thread

@dataclass
class Job:
    name: str
    args: tuple = ()


class _KeepAwake:
    """Keep Windows from sleeping during a long stack."""

    def __enter__(self):
        if sys.platform == "win32":
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)    # CONTINUOUS | SYSTEM_REQUIRED
        return self

    def __exit__(self, *a):
        if sys.platform == "win32":
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


class CameraWorker(threading.Thread):
    """Owns the camera.  The UI sets `active` (tab visible) and `want_lv`, submits Jobs, and
    receives (kind, payload) messages through `post`.  The newest live view frame is left in
    `frame` (taken by the UI) rather than queued."""

    FRAME_INTERVAL = 0.045
    STATUS_INTERVAL = 1.0

    def __init__(self, post, log=None, connect=Camera.connect):
        super().__init__(daemon=True, name="affinitea-camera")
        self.post = post
        self.log = log or get_logger()
        self._connect_fn = connect
        self.jobs = queue.Queue()
        self.cam = None
        self.active = False
        self.want_lv = True
        self.view_size = (960, 640)
        self.cancel = threading.Event()
        self.stopping = threading.Event()
        self.frame = None
        self.frame_lock = threading.Lock()
        self.busy = False               # a stack or photo is running
        self.peaking = self.clipping = self.grid = False     # live view aids, set by the UI
        self.peak_level = 1                                  # index into PEAK_LEVELS
        self.graphs = True              # compute frame_stats (histogram, sharpness) for the UI's graphs
        self.stats = None               # the newest frame's stats, taken by the UI like `frame`
        self.focus_gen = 0              # click-to-focus job generation: bumping it cancels the running one
        self._lv_retry_at = 0.0
        self._last_msg = None

    def submit(self, name, *args):
        self.jobs.put(Job(name, args))

    def stop(self):
        self.cancel.set()
        self.stopping.set()
        self.jobs.put(Job("noop"))

    # -------------------------------------------------------------- loop
    def run(self):
        from . import wpd
        wpd.co_initialize()
        try:
            self._loop()
        except Exception:
            self.log.exception("camera thread crashed")
            self.post("error", ("The camera connection crashed; details are in the log.", None))
        finally:
            self._disconnect(quiet=True)
            wpd.co_uninitialize()

    def _loop(self):
        next_try = next_status = next_frame = 0.0
        while not self.stopping.is_set():
            now = time.monotonic()
            if self.cam is None:
                if self.active and now >= next_try:
                    self._connect()
                    next_try = time.monotonic() + 2.0
                    continue
                job = self._job(0.25)
                if job is not None:
                    if job.name in ("connect", "reconnect"):
                        next_try = 0.0
                    elif job.name != "noop":
                        self.post("error", ("No camera connected.", "Connect the camera with USB and switch it on."))
                continue
            job = self._job(0)
            if job is not None:
                self._safe(self._do, job)
                continue
            cam = self.cam
            want = self.active and self.want_lv
            if want and not cam.lv_on and now >= self._lv_retry_at:
                if not self._safe(cam.lv_start):
                    self._lv_retry_at = time.monotonic() + 5.0
                self.post("lv", self.cam.lv_on if self.cam else False)
                continue
            if not want and cam.lv_on:
                self._safe(cam.lv_stop)
                self.post("lv", False)
                continue
            if self.active and now >= next_status:
                self._safe(self._status)
                next_status = time.monotonic() + self.STATUS_INTERVAL
                continue
            if want and cam.lv_on and now >= next_frame:
                self._safe(self._frame)
                next_frame = time.monotonic() + self.FRAME_INTERVAL
                continue
            wake = min(next_frame if want and cam.lv_on else now + 0.25, next_status if self.active else now + 0.25)
            job = self._job(max(0.0, min(0.25, wake - time.monotonic())))
            if job is not None:
                self._safe(self._do, job)

    def _job(self, timeout):
        try:
            return self.jobs.get(timeout=timeout) if timeout > 0 else self.jobs.get_nowait()
        except queue.Empty:
            return None

    def _safe(self, fn, *args):
        """Run fn, turning failures into messages.  -> True on success."""
        try:
            fn(*args)
            return True
        except CameraGone as e:
            self._disconnect()
            self.post("disconnected", (str(e), e.hint))
        except LiveViewOff as e:
            if self.cam is not None:
                self.cam.lv_on = False
            self.want_lv = False
            self.post("lv", False)
            self.post("info", (str(e), "Click Live view to turn it back on."))
        except CameraError as e:
            self.post("error", (str(e), e.hint))
        except OSError as e:
            self.log.exception("file error")
            self.post("error", (f"Couldn't save the file: {e.strerror or e}.", "Check the folder and free disk space."))
        except Exception as e:
            self.log.exception("unexpected error")
            self.post("error", (f"Unexpected problem: {type(e).__name__}: {e}", "Details are in the log."))
        return False

    def _connect(self):
        try:
            cam = self._connect_fn(self.log)
        except CameraError as e:
            msg = (str(e), e.hint)
            if msg != self._last_msg:            # don't repeat "no camera" every two seconds
                self._last_msg = msg
                if "No camera" not in msg[0]:
                    self.log.warning("connect failed: %s", msg[0])
            self.post("absent", msg)
            return
        except Exception as e:
            self.log.exception("connect failed")
            self.post("absent", (f"Couldn't connect: {type(e).__name__}: {e}", "Details are in the log."))
            return
        self._last_msg = None
        self.cam = cam
        self._lv_retry_at = 0.0
        apps = other_camera_apps()
        self.post("connected", dict(model=cam.info.model, serial=cam.info.serial, firmware=cam.info.version,
                                    other_apps=apps))
        self.post("pos", (cam.pos, cam.pos_uncertain))

    def _disconnect(self, quiet=False):
        cam, self.cam = self.cam, None
        if cam is not None:
            try:
                cam.close()
            except Exception:
                self.log.exception("closing the camera")
        with self.frame_lock:
            self.frame = None
            self.stats = None

    def _status(self):
        st = self.cam.status()
        st["lv"] = self.cam.lv_on
        self.post("status", st)

    def _frame(self, r=None):
        """Fetch a live view frame (or show `r`, one already fetched) and leave it for the UI."""
        if r is None:
            r = self.cam.lv_frame()
        if r is None:
            return
        hdr, jpeg = r
        from PIL import Image
        im = Image.open(io.BytesIO(jpeg))
        im.draft("RGB", im.size)
        im = im.convert("RGB")
        stats = None
        if self.graphs:                 # histogram and sharpness, from the clean frame (before any aids)
            import numpy as np
            stats = frame_stats(np.asarray(im), hdr)
            stats["pos"] = self.cam.pos
        w, h = self.view_size
        scale = min(w / im.width, h / im.height)
        size = (max(1, int(im.width * scale)), max(1, int(im.height * scale)))
        if self.peaking or self.clipping or self.grid:
            im = apply_aids(im, size, self.peaking, self.peak_level, self.clipping, self.grid)
        elif size != im.size:
            im = im.resize(size, Image.BICUBIC if scale > 1 else Image.BILINEAR)
        with self.frame_lock:
            self.frame = (im, hdr)
            if stats is not None:
                self.stats = stats

    # -------------------------------------------------------------- jobs
    def _do(self, job):
        cam = self.cam
        n, a = job.name, job.args
        if n in ("noop", "connect"):
            return
        if n == "reconnect":
            self._disconnect()
            self.post("absent", ("Reconnecting…", None))
            self._connect()
            return
        if n == "focus":
            self._focus(a[0])
        elif n == "goto":
            self._focus(a[0] - cam.pos)
        elif n == "autofocus":
            try:
                cam.autofocus()
            finally:
                self.post("pos", (cam.pos, cam.pos_uncertain))
                self.post("af_done", None)
        elif n == "af_point":
            cam.af_point(*a)
        elif n == "focus_here":
            self._focus_here(*a)
        elif n == "zoom":
            cam.zoom(a[0])
            self.post("status", {P_LV_ZOOM: a[0]})
        elif n == "set":
            cam.set(*a)
            self._status()
        elif n == "photo":
            self._photo(*a)
        elif n == "stack":
            self._stack(*a)
        elif n == "preview":
            self._preview(*a)

    def _focus(self, steps):
        try:
            end = self.cam.focus_by(steps)
        finally:
            self.post("pos", (self.cam.pos, self.cam.pos_uncertain))
        if end:
            self.post("info", ("The lens reached the end of its focus range.",
                               "The position counter may be off now: set Start and End again if you use them."))

    def cancel_focus(self):
        """Stop a running focus_here job (any thread): it stops before its next lens move."""
        self.focus_gen += 1

    def _focus_here(self, x, y, gen):
        """Click to focus: move the AF box to sensor point (x, y) (None: leave it) and focus there with
        contrast_af, so the position counter stays exact.  Posts "pos" as it goes and "focus_done" at the end."""
        cam = self.cam
        t0 = time.monotonic()
        res = dict(found=False, cancelled=False, timed_out=False, end=False, pos=cam.pos)
        try:
            if not cam.lv_on:
                cam.lv_start()
            if x is not None:
                cam.af_point(x, y)
                time.sleep(0.15)                   # let the live view header show the new box

            def goto(p):
                end = cam.focus_by(p - cam.pos)
                self.post("pos", (cam.pos, cam.pos_uncertain))
                return end

            def score(fine=False):
                s, r = lv_af_score(cam, 2 if fine else 1)
                if r is not None:
                    self._frame(r)                 # keep the picture moving while it searches
                return s or 0.0

            res = contrast_af(goto, score, cam.pos,
                              cancelled=lambda: gen != self.focus_gen or self.stopping.is_set())
            self.log.info("focus here: %s at %d, %d samples, %.1f s%s", "found" if res["found"] else "not found",
                          cam.pos, res["evals"], time.monotonic() - t0,
                          " (stopped)" if res["cancelled"] else " (time up)" if res["timed_out"] else "")
        finally:
            self.post("pos", (cam.pos, cam.pos_uncertain))
            self.post("focus_done", dict(res, seconds=time.monotonic() - t0))

    def _exposure(self):
        try:
            return shutter_seconds(self.cam.get(P_SHUTTER))
        except CameraError:
            return 0.0

    def _save(self, target, folder, base, shot_no, fetch=None):
        """Take one photo and store it.  -> [saved paths].  With target "card" and a `fetch` list, the
        photo is also read into memory (not saved) for review: (file name, bytes) goes into the list."""
        cam = self.cam
        handles = cam.capture(to_card=target != "pc", exposure=self._exposure())
        if target == "card":
            if fetch is not None:
                self._fetch(handles, fetch)
            return []
        folder.mkdir(parents=True, exist_ok=True)
        saved = []
        for h in handles:
            name, data = cam.download(h)
            ext = os.path.splitext(name)[1] or ".NEF"
            path = folder / f"{base}{ext.upper()}"
            k = 2
            while path.exists():
                path = folder / f"{base}-{k}{ext.upper()}"
                k += 1
            tmp = path.with_name(path.name + ".part")
            tmp.write_bytes(data)
            os.replace(tmp, path)
            saved.append(str(path))
        if shot_no is not None:
            self.log.info("shot %s saved: %s", shot_no, ", ".join(Path(p).name for p in saved))
        return saved

    def _fetch(self, handles, out):
        """Read a photo left on the card into memory for review (the NEF if it was shot RAW + JPEG).
        A failure here only loses the review, not the photo."""
        try:
            for h in handles:
                name, data = self.cam.download(h)
                if not out or os.path.splitext(name)[1].lower() == ".nef":
                    out[:] = [(name, data)]
                if os.path.splitext(name)[1].lower() == ".nef":
                    break
        except CameraGone:
            raise
        except CameraError as e:
            self.log.warning("couldn't read the photo back for review: %s", e)

    def _photo(self, target, root):
        self.busy = True
        folder = day_folder(root)
        saved, ok, fetched = [], False, []
        try:
            saved = self._save(target, folder, next_name(folder, "Shot"), None, fetch=fetched)
            ok = True
        finally:
            self.busy = False
            self.post("photo_done", dict(saved=saved, folder=str(folder), target=target, ok=ok,
                                         data=fetched[0] if fetched else None))

    def _lv_fresh(self, prev, count=2, timeout=1.5):
        """Wait for `count` live view frames other than the JPEG `prev` (the first new one may have been
        exposed while the lens was still moving).  -> (header, JPEG) or None."""
        got, t0 = None, time.monotonic()
        while count and time.monotonic() - t0 < timeout:
            r = self.cam.lv_frame()
            if r is None or r[1] == prev:
                time.sleep(0.004)
                continue
            got, prev = r, r[1]
            count -= 1
        return got

    def _preview(self, positions):
        """Quick stack preview: sweep the focus over `positions`, take a live view frame at each, fuse them
        into one all-in-focus picture (and a depth map), and put the lens back where it was."""
        import numpy as np
        from PIL import Image
        cam = self.cam
        self.cancel.clear()
        self.busy = True
        home, home_dir = cam.pos, cam.last_dir
        frames, problem, result = [], None, {}
        total = len(positions)
        t0 = time.monotonic()
        self.log.info("preview: %d frames from %d to %d", total, positions[0], positions[-1])
        self.post("preview", dict(state="start", total=total))
        try:
            if not cam.lv_on:
                cam.lv_start()
            d = 1 if positions[-1] >= positions[0] else -1
            if cam.pos != positions[0] or cam.last_dir != d:      # take up the backlash, as the stack does
                cam.focus_by(positions[0] - d * BACKLASH_STEPS - cam.pos)
            r = cam.lv_frame()
            prev = r[1] if r else None
            for i, p in enumerate(positions):
                if self.cancel.is_set():
                    break
                if cam.focus_by(p - cam.pos):
                    problem = ("The lens reached the end of its focus range during the preview.", None)
                    break
                r = self._lv_fresh(prev)
                if r is None:
                    raise CameraError("Live view stopped sending pictures during the preview.")
                hdr, prev = r
                im = Image.open(io.BytesIO(prev)).convert("RGB")
                frames.append(np.asarray(im))
                w, h = self.view_size
                s = min(w / im.width, h / im.height)
                with self.frame_lock:                           # let the sweep be seen as it happens
                    self.frame = (im.resize((max(1, int(im.width * s)), max(1, int(im.height * s))),
                                            Image.BILINEAR), hdr)
                self.post("preview", dict(state="frame", done=i + 1, total=total))
            sweep = time.monotonic() - t0
            if len(frames) >= 2 and not self.cancel.is_set():
                t1 = time.monotonic()
                fused, depth, sure = fuse_focus_stack(frames)
                n = len(frames)
                result = dict(fused=Image.fromarray(fused), depth=Image.fromarray(depth_image(depth, n, fused, sure)),
                              ends=range_ends(depth, n, sure), in_focus=float(sure.mean()), frames=n, sweep=sweep,
                              fuse=time.monotonic() - t1, positions=positions[:n])
        except CameraGone:
            problem = ("The camera disconnected during the preview.", None)
            raise
        except CameraError as e:
            problem = (f"The preview stopped: {e}", e.hint)
        finally:
            try:
                if cam.dev is not None and cam.pos != home:
                    back = 1 if home > cam.pos else -1
                    if home_dir and back != home_dir:            # arrive the way the user last focused
                        cam.focus_by(home - home_dir * BACKLASH_STEPS - cam.pos)
                    cam.focus_by(home - cam.pos)
            except CameraError as e:
                problem = problem or ("Couldn't put the focus back after the preview.", str(e))
            finally:
                self.busy = False
                if cam.dev is not None:
                    self.post("pos", (cam.pos, cam.pos_uncertain))
                self.log.info("preview ended: %d of %d frames, %.1f s%s", len(frames), total,
                              time.monotonic() - t0, f" - {problem[0]}" if problem else "")
                self.post("preview", dict(state="end", total=total, problem=problem,
                                          cancelled=self.cancel.is_set(), seconds=time.monotonic() - t0, **result))

    def _stack(self, plan, settle, target, root):
        cam = self.cam
        self.cancel.clear()
        self.busy = True
        day = day_folder(root)
        name = next_name(day, "Stack")
        folder = day / name
        saved, done, problem = [], 0, None
        t0 = time.monotonic()
        self.log.info("stack %s: %d shots from %d, %d steps %s, settle %.2f s, save to %s",
                      name, plan.shots, plan.start, plan.step, "far" if plan.direction > 0 else "near",
                      settle, target)
        self.post("stack", dict(state="start", total=plan.shots, folder=str(folder), name=name))
        try:
            with _KeepAwake():
                if not cam.lv_on:
                    cam.lv_start()
                if cam.pos != plan.start or cam.last_dir != plan.direction:
                    self.post("stack", dict(state="moving", total=plan.shots))
                    # Arrive at Start moving the same way the stack will step, so the focus gears' slack
                    # (backlash) is taken up before the first shot and the first frames aren't the same.
                    pre = plan.start - plan.direction * BACKLASH_STEPS
                    if pre != cam.pos and cam.focus_by(pre - cam.pos):
                        self.log.info("stack: end of range during the backlash approach")
                    if cam.focus_by(plan.start - cam.pos):
                        problem = ("The lens reached the end of its focus range on the way to Start.",
                                   "Move the focus back a little and set Start again.")
                    self.post("pos", (cam.pos, cam.pos_uncertain))
                for i in range(plan.shots if problem is None else 0):
                    if self.cancel.is_set():
                        break
                    if i:
                        end = cam.focus_by(plan.direction * plan.step)
                        self.post("pos", (cam.pos, cam.pos_uncertain))
                        if end:
                            problem = (f"The lens reached the end of its focus range after {i} shots, "
                                       "so the stack stopped there.", None)
                            break
                    self._safe(self._frame)
                    if settle > 0 and self.cancel.wait(settle):
                        break
                    saved += self._save(target, folder, f"{name}_{i + 1:03d}", i + 1)
                    done = i + 1
                    left = (time.monotonic() - t0) / done * (plan.shots - done)
                    self.post("stack", dict(state="shot", done=done, total=plan.shots, left=left))
        except CameraGone:
            problem = ("The camera disconnected during the stack.", None)
            raise
        except CameraError as e:
            problem = (f"The stack stopped after {done} shots: {e}", e.hint)
        finally:
            self.busy = False
            cancelled = self.cancel.is_set()
            self.log.info("stack %s ended: %d of %d shots%s%s", name, done, plan.shots,
                          " (stopped)" if cancelled else "", f" - {problem[0]}" if problem else "")
            self.post("stack", dict(state="end", done=done, total=plan.shots, saved=saved,
                                    folder=str(folder) if saved else None, cancelled=cancelled,
                                    problem=problem, name=name, target=target,
                                    seconds=time.monotonic() - t0))
