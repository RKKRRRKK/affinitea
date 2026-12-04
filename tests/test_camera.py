"""Camera control without a camera: a simulated Nikon that answers PTP operations the way the
D750 did when the code was written (busy replies, live view, focus drive, capture events)."""
import io
import logging
import queue
import struct
import time
from pathlib import Path

import pytest
from PIL import Image

from nef2tif import camera as C
from nef2tif import wpd

C.get_logger = lambda: logging.getLogger("affinitea.camera.test")     # keep the real camera.log clean


def ptp_str(s):
    if not s:
        return b"\0"
    b = (s + "\0").encode("utf-16-le")
    return bytes([len(b) // 2]) + b


def arr16(xs):
    return struct.pack("<I", len(xs)) + struct.pack(f"<{len(xs)}H", *xs)


def _jpeg():
    buf = io.BytesIO()
    Image.new("RGB", (640, 424), (90, 120, 150)).save(buf, "JPEG")
    return buf.getvalue()


JPEG = _jpeg()
OPS = [0x1001, 0x1008, 0x1009, 0x1014, 0x1015, 0x1016, 0x90C1, 0x90C7, 0x90C8, 0x9201, 0x9202, 0x9203, 0x9204,
       0x9205, 0x9207]


class FakeNikon:
    """A camera on the other end of wpd.Device.execute()."""

    def __init__(self, near=-3000, far=3000, end_on_ready=False, busy_first=None, raise_first=None):
        self.lens = 0
        self.near, self.far = near, far
        self.end_on_ready = end_on_ready
        self.lv = False
        self.queue = []
        self.objects = {}
        self.handle = 0x0A000000
        self.ready_busy = 0
        self.pending_end = False
        self.busy_first = dict(busy_first or {})
        self.raise_first = dict(raise_first or {})
        self.shots = []            # lens position of each capture
        self.calls = []
        self.closed = False
        self.props = {0x5001: [2, 80], 0xD1A2: [2, 0], 0xD1A4: [6, 0], 0x500D: [6, 100], 0x5007: [4, 800],
                      0x500F: [4, 200], 0x500E: [4, 1], 0x500A: [4, 0x8010], 0x5004: [2, 4], 0xD1A3: [2, 0]}
        self.enums = {0x500D: [80, 100, 125], 0x5007: [560, 800, 1100], 0x500F: [100, 200, 400]}
        self.ranges = {}           # code -> (min, max, step) for range-form descriptions

    def close(self):
        self.closed = True

    def execute(self, code, params, data=None, read=False, what=None):
        params = list(params)
        self.calls.append((code, params))
        if self.raise_first.get(code):
            self.raise_first[code] -= 1
            raise wpd.WpdError(0x800700AA, "test")
        if self.busy_first.get(code):
            self.busy_first[code] -= 1
            return C.RC_BUSY, [], None
        rc, out = getattr(self, f"op_{code:04X}")(params, data)
        return rc, [], out if read else None

    # ---- operations
    def op_1001(self, p, d):
        b = (struct.pack("<HIH", 100, 6, 100) + ptp_str("x") + struct.pack("<H", 0) + arr16(OPS) + arr16([])
             + arr16(list(self.props)) + arr16([]) + arr16([]) + ptp_str("Nikon Corporation") + ptp_str("D750")
             + ptp_str("V1.02") + ptp_str("0000006065317"))
        return C.OK, b

    def op_1014(self, p, d):
        code = p[0]
        if code not in self.props:
            return 0x200A, None
        t, v = self.props[code]
        f = C._TYPES[t]
        b = struct.pack("<HHB", code, t, 1) + struct.pack("<" + f, v) * 2
        if code in self.enums:
            b += struct.pack("<BH", 2, len(self.enums[code])) + b"".join(struct.pack("<" + f, x) for x in self.enums[code])
        elif code in self.ranges:
            b += struct.pack("<B", 1) + b"".join(struct.pack("<" + f, x) for x in self.ranges[code])
        else:
            b += b"\0"
        return C.OK, b

    def op_1015(self, p, d):
        if p[0] not in self.props:
            return 0x200A, None
        t, v = self.props[p[0]]
        return C.OK, struct.pack("<" + C._TYPES[t], v)

    def op_1016(self, p, d):
        t = self.props[p[0]][0]
        self.props[p[0]][1] = struct.unpack("<" + C._TYPES[t], d)[0]
        return C.OK, None

    def op_90C8(self, p, d):
        if self.ready_busy:
            self.ready_busy -= 1
            return C.RC_BUSY, None
        if self.pending_end:
            self.pending_end = False
            return C.RC_MF_END, None
        return C.OK, None

    def op_90C7(self, p, d):
        ev, self.queue = self.queue, []
        return C.OK, struct.pack("<H", len(ev)) + b"".join(struct.pack("<HI", c, x) for c, x in ev)

    def op_9201(self, p, d):
        self.lv = True
        self.props[0xD1A2][1] = 1
        self.ready_busy = 3
        return C.OK, None

    def op_9202(self, p, d):
        self.lv = False
        self.props[0xD1A2][1] = 0
        return C.OK, None

    def op_9203(self, p, d):
        if not self.lv:
            return C.RC_NOT_LIVEVIEW, None
        hdr = struct.pack(">II", 376, len(JPEG)) + struct.pack(">12H", 640, 424, 6016, 4016, 6016, 4016, 3008,
                                                                2008, 648, 540, 3645, 270)
        return C.OK, hdr.ljust(384, b"\0") + JPEG

    def op_9204(self, p, d):
        if not self.lv:
            return C.RC_NOT_LIVEVIEW, None
        direction, n = p
        new = self.lens + (n if direction == 2 else -n)
        if not self.near <= new <= self.far:
            self.lens = min(self.far, max(self.near, new))
            if self.end_on_ready:
                self.pending_end = True
                return C.OK, None
            return C.RC_MF_END, None
        self.lens = new
        self.ready_busy = 2
        return C.OK, None

    def op_9205(self, p, d):
        return C.OK, None

    def op_90C1(self, p, d):
        self.lens = 1234
        self.ready_busy = 3
        return C.OK, None

    def op_9207(self, p, d):
        card = p[1] == 0
        self.handle += 1
        h = self.handle
        name = f"DSC_{len(self.shots) + 100:04d}.NEF" if card else "DSC_0000.NEF"
        self.objects[h] = (name, b"NEF" + struct.pack("<i", self.lens) * 1000)
        self.shots.append(self.lens)
        self.queue += [(C.EV_PROP_CHANGED, 0xD1A2)] + ([(C.EV_OBJECT_ADDED, h), (C.EV_CAPTURE_COMPLETE, 0)] if card
                                                       else [(C.EV_SDRAM_OBJECT, h)])
        self.ready_busy = 2
        return C.OK, None

    def op_1008(self, p, d):
        name, data = self.objects[p[0]]
        b = struct.pack("<IHHIHIIIIIIIHII", 0x00020001, 0x3800, 0, len(data), 0, 0, 0, 0, 6016, 4016, 0, 0, 0, 0, 0)
        assert len(b) == 52
        return C.OK, b + ptp_str(name) + ptp_str("") * 3

    def op_1009(self, p, d):
        name, data = self.objects[p[0]]
        if name == "DSC_0000.NEF":
            self.queue.append((C.EV_SDRAM_COMPLETE, 0))
        return C.OK, data


def lens_of(path):
    return struct.unpack_from("<i", Path(path).read_bytes(), 3)[0]


# ------------------------------------------------------------------ parsing and formatting

def test_parsers_and_formatting():
    cam = C.Camera(FakeNikon())
    assert cam.info.model == "D750" and cam.info.serial == "6065317"
    d = cam.desc(C.P_SHUTTER)
    assert d.current == 100 and d.values == [80, 100, 125] and d.writable
    f = FakeNikon()
    f.op_9201([], None)
    hdr, jpeg = C.parse_live_view(f.op_9203([], None)[1])
    assert jpeg == JPEG and hdr.sensor == (6016, 4016) and hdr.af == (648, 540, 3645, 270)
    assert C.parse_events(struct.pack("<HHIHI", 2, 0x4002, 7, 0x400D, 0)) == [(0x4002, 7), (0x400D, 0)]
    assert C.parse_events(b"") == []
    assert [C.fmt_shutter(v) for v in (100, 2, 3, 166, 769, 4000, 7692, 10000, 13000, 300000, 0xFFFFFFFF)] == \
        ["1/100", "1/4000", "1/3200", "1/60", "1/13", "1/2.5", "1/1.3", '1"', '1.3"', '30"', "Bulb"]
    assert [C.fmt_shutter_exact(v) for v in (0x10064, 0x10FA0, 0xA0019, 0xD000A, 0x1E0001, 0xFFFFFFFF)] == \
        ["1/100", "1/4000", "1/2.5", '1.3"', '30"', "Bulb"]
    assert [C.fmt_aperture(v) for v in (800, 350, 710, 1100)] == ["f/8", "f/3.5", "f/7.1", "f/11"]
    assert cam.shutter_code == C.P_SHUTTER                       # the fake has no 0xD100
    edit = cam.status()["edit"]
    assert [k for k, *_ in edit] == ["shutter", "aperture", "iso"] and edit[1][2:] == (800, [560, 800, 1100])
    assert C.lv_prohibit_reason(1 << 8 | 1 << 14).startswith("the battery")


def test_exposure_delay():
    """The D750 describes 0xD06A as a range 0-3 (not listed in DeviceInfo): 0 = 3 s ... 3 = Off."""
    f = FakeNikon()
    cam = C.Camera(f)
    f.props[C.P_EXPOSURE_DELAY], f.ranges[C.P_EXPOSURE_DELAY] = [2, 3], (0, 3, 1)
    edit = {k: (code, cur, vals) for k, code, cur, vals in cam.status()["edit"]}
    code, cur, vals = edit["delay"]
    assert code == C.P_EXPOSURE_DELAY and cur == 3 and vals == [3, 2, 1, 0]
    assert [C.fmt_value(code, v) for v in vals] == ["Off", "1 s", "2 s", "3 s"]
    cam.set(code, 0)
    assert f.props[code][1] == 0 and C.EXPOSURE_DELAYS[cam.get(code)] == 3
    del f.props[C.P_EXPOSURE_DELAY]                              # cameras without it: no menu
    assert "delay" not in [k for k, *_ in cam.status()["edit"]]


def test_plan_stack():
    p = C.plan_stack(0, None, None, 20, 10)
    assert (p.start, p.direction, p.step, p.shots) == (0, 1, 20, 10)
    p = C.plan_stack(50, -300, 300, 20, 99, lock="step")          # covers the range exactly
    assert (p.start, p.direction, p.step, p.shots) == (-300, 1, 20, 31)
    p = C.plan_stack(0, -300, 310, 20, 99, lock="step")           # one more shot to reach the end
    assert p.shots == 32 and p.step * (p.shots - 1) >= 610
    p = C.plan_stack(0, 500, 0, 20, 11, lock="shots")             # going near; step from the shot count
    assert (p.direction, p.step, p.shots) == (-1, 50, 11)
    p = C.plan_stack(7, None, 7, 5, 4)
    assert (p.start, p.step, p.shots) == (7, 5, 4)


def test_next_name(tmp_path):
    assert C.next_name(tmp_path / "missing", "Stack") == "Stack001"
    (tmp_path / "Stack001").mkdir()
    (tmp_path / "Stack007").mkdir()
    (tmp_path / "Shot002.NEF").write_bytes(b"")
    assert C.next_name(tmp_path, "Stack") == "Stack008"
    assert C.next_name(tmp_path, "Shot") == "Shot003"


# ------------------------------------------------------------------ camera operations

def test_busy_is_retried():
    fake = FakeNikon(busy_first={0x1016: 3}, raise_first={0x1015: 2})
    cam = C.Camera(fake)
    cam.set(C.P_ISO, 400)
    assert fake.props[C.P_ISO][1] == 400
    assert sum(1 for c, _ in fake.calls if c == 0x1016) == 4
    assert cam.get(C.P_BATTERY) == 80                             # after two Windows "busy" errors


def test_busy_gives_up_with_hint(monkeypatch):
    monkeypatch.setattr(C, "other_camera_apps", lambda: ["digiCamControl"])
    cam = C.Camera(FakeNikon())
    cam.dev.busy_first = {0x9205: 10 ** 6}
    t = time.perf_counter()
    with pytest.raises(C.CameraError) as e:
        cam.call(0x9205, 1, 1, busy=0.3)
    assert 0.3 <= time.perf_counter() - t < 2
    assert e.value.rc == C.RC_BUSY and "digiCamControl" in e.value.hint


def test_focus_and_end_of_range():
    for end_on_ready in (False, True):
        fake = FakeNikon(near=-150, far=150, end_on_ready=end_on_ready)
        cam = C.Camera(fake)
        assert cam.focus_by(100) is False                         # starts live view by itself
        assert fake.lv and fake.lens == 100 and cam.pos == 100
        assert cam.focus_by(-40) is False and fake.lens == 60 and cam.pos == 60
        assert cam.focus_by(500) is True and cam.pos_uncertain
        assert fake.lens == 150


def test_capture_card_and_memory():
    fake = FakeNikon()
    cam = C.Camera(fake)
    hs = cam.capture(to_card=True)
    assert len(hs) == 1
    name, data = cam.download(hs[0])
    assert name == "DSC_0100.NEF" and data.startswith(b"NEF")
    hs = cam.capture(to_card=False)
    name, data = cam.download(hs[0])
    assert name == "DSC_0000.NEF"
    assert fake.calls[-1] == (0x1009, [hs[0]])
    assert [p[1] for c, p in fake.calls if c == 0x9207] == [0, 1]


# ------------------------------------------------------------------ the worker

def _worker(fake):
    msgs = queue.Queue()
    w = C.CameraWorker(lambda k, p: msgs.put((k, p)), connect=lambda log: C.Camera(fake, log))
    w.active = True
    w.start()
    return w, msgs


def _wait(msgs, pred, timeout=15):
    got = []
    t = time.time()
    while time.time() - t < timeout:
        try:
            k, p = msgs.get(timeout=0.1)
        except queue.Empty:
            continue
        got.append((k, p))
        if pred(k, p):
            return p, got
    raise AssertionError(f"timed out; messages: {[k for k, _ in got]}")


def test_worker_stack_to_pc(tmp_path):
    fake = FakeNikon()
    w, msgs = _worker(fake)
    try:
        _wait(msgs, lambda k, p: k == "connected")
        _wait(msgs, lambda k, p: k == "lv" and p)                    # live view comes on by itself
        w.submit("focus", -200)
        _wait(msgs, lambda k, p: k == "pos" and p[0] == -200)
        plan = C.plan_stack(-200, -100, 100, 50, 0)
        w.submit("stack", plan, 0.0, "pc", str(tmp_path))
        end, got = _wait(msgs, lambda k, p: k == "stack" and p["state"] == "end")
    finally:
        w.stop()
        w.join(5)
    assert end["done"] == 5 and not end["problem"] and not end["cancelled"]
    files = sorted(Path(f).name for f in end["saved"])
    assert files == [f"Stack001_{i:03d}.NEF" for i in range(1, 6)]
    assert Path(end["folder"]).parent.name == C.day_folder(tmp_path).name
    assert [lens_of(f) for f in sorted(end["saved"])] == [-100, -50, 0, 50, 100]
    assert fake.shots == [-100, -50, 0, 50, 100]
    assert any(k == "stack" and p["state"] == "shot" for k, p in got)
    assert fake.closed and not fake.lv                                # live view ended on the way out


def test_worker_stack_stops_at_lens_end(tmp_path):
    fake = FakeNikon(near=-1000, far=120)
    w, msgs = _worker(fake)
    try:
        _wait(msgs, lambda k, p: k == "connected")
        w.submit("stack", C.StackPlan(0, 1, 50, 10), 0.0, "card", str(tmp_path))
        end, _ = _wait(msgs, lambda k, p: k == "stack" and p["state"] == "end")
    finally:
        w.stop()
        w.join(5)
    assert end["done"] == 3 and "end of its focus range" in end["problem"][0]
    assert fake.shots == [0, 50, 100] and end["saved"] == []        # card only: nothing on the PC
    assert not any(tmp_path.iterdir())


def test_worker_cancel_and_single_photo(tmp_path):
    fake = FakeNikon()
    w, msgs = _worker(fake)
    try:
        _wait(msgs, lambda k, p: k == "connected")
        w.submit("photo", "both", str(tmp_path))
        done, _ = _wait(msgs, lambda k, p: k == "photo_done")
        assert done["ok"] and Path(done["saved"][0]).name == "Shot001.NEF"
        w.submit("stack", C.StackPlan(0, 1, 10, 50), 0.3, "pc", str(tmp_path))
        _wait(msgs, lambda k, p: k == "stack" and p["state"] == "shot")
        w.cancel.set()
        end, _ = _wait(msgs, lambda k, p: k == "stack" and p["state"] == "end")
    finally:
        w.stop()
        w.join(5)
    assert end["cancelled"] and 1 <= end["done"] < 50


def test_worker_reports_missing_camera():
    def none(log):
        raise C.CameraError("No camera found.", hint="Connect it.")
    msgs = queue.Queue()
    w = C.CameraWorker(lambda k, p: msgs.put((k, p)), connect=none)
    w.active = True
    w.start()
    try:
        p, _ = _wait(msgs, lambda k, p: k == "absent")
        assert p == ("No camera found.", "Connect it.")
    finally:
        w.stop()
        w.join(5)


def test_focus_peaking_and_aids():
    import numpy as np
    from PIL import ImageFilter
    # a sharp checkerboard: its edges light up, the flat squares don't
    y = np.kron((np.indices((8, 12)).sum(0) % 2) * 160 + 40, np.ones((40, 40))).astype(np.uint8)
    m = C.peaking_mask(y)
    assert m[:, 38:42].any() and not m[5:35, 5:35].any()
    # the same picture well out of focus, and a flat one: nothing
    blurred = np.asarray(Image.fromarray(y).filter(ImageFilter.GaussianBlur(8)))
    for level in range(3):
        assert not C.peaking_mask(blurred, level).any()
        assert not C.peaking_mask(np.full((100, 100), 128, np.uint8), level).any()
    # drawn in red on the scaled-up live view; the grid and clipping leave the size alone
    im = Image.fromarray(y).convert("RGB")
    out = np.asarray(C.apply_aids(im, (960, 640), peaking=True, clipping=True, grid=True))
    assert out.shape == (640, 960, 3)
    assert (out == C.PEAK_COLOR).all(axis=2).sum() > 1000
    white = Image.new("RGB", (64, 48), (255, 255, 255))
    zebra = np.asarray(C.apply_aids(white, (128, 96), clipping=True))
    assert 0.3 < (zebra.max(axis=2) == 0).mean() < 0.7


def test_live_histogram_and_clipping():
    import numpy as np
    a = np.zeros((40, 60, 3), np.uint8)
    a[:, :30] = (255, 255, 255)                     # left half blown
    a[:10, 30:] = (200, 100, 50)
    h = C.live_histogram(a, step=1)
    assert h.shape == (4, 256) and (h.sum(axis=1) == 40 * 60).all()
    assert h[0, 255] == h[3, 255] == 40 * 30
    assert h[0, 200] == h[1, 100] == h[2, 50] == 10 * 30
    assert h[3, (200 * 77 + 100 * 150 + 50 * 29) >> 8] == 10 * 30    # luminance
    black, blown = C.clipped_fraction(h)
    assert blown[0] == pytest.approx(0.5) and black[0] == pytest.approx(0.375)
    assert C.live_histogram(a).sum(axis=1)[0] == 20 * 30            # step 2 samples a quarter


def test_focus_score_and_frame_stats():
    import numpy as np
    from PIL import ImageFilter
    rng = np.random.default_rng(1)
    sharp = (rng.random((120, 160)) > 0.5).astype(np.uint8) * 200 + 20
    im = Image.fromarray(sharp)
    scores = [C.focus_score(np.asarray(im.filter(ImageFilter.GaussianBlur(r)) if r else im)) for r in (0, 1, 3)]
    assert scores[0] > scores[1] > scores[2] > 0                    # blurrier scores lower
    assert C.focus_score(np.full((50, 50), 128, np.uint8)) == 0.0   # flat
    assert C.focus_score((sharp // 2).astype(np.uint8)) == pytest.approx(scores[0], rel=0.15)  # exposure-proof
    assert C.focus_score(np.zeros((2, 2), np.uint8)) == 0.0
    # AF box: sensor area 6000x4000 shown whole on a 600x400 frame; box 1200x800 at the centre
    hdr = C.LiveViewHeader((600, 400), (6000, 4000), (6000, 4000, 3000, 2000), (1200, 800, 3000, 2000))
    assert C.af_region(hdr, (400, 600, 3)) == (160, 240, 240, 360)
    off = C.LiveViewHeader((600, 400), (6000, 4000), (6000, 4000, 3000, 2000), (1200, 800, 9000, 2000))
    assert C.af_region(off, (400, 600, 3)) is None and C.af_region(None, (400, 600)) is None
    rgb = np.zeros((400, 600, 3), np.uint8) + 60
    rgb[160:240, 240:360] = np.stack([np.resize(sharp, (80, 120))] * 3, axis=2)     # detail only in the box
    st = C.frame_stats(rgb, hdr)
    assert st["hist"].shape == (4, 256) and st["af"] > 2 * st["whole"] > 0
    assert st["view"] == ((6000, 4000, 3000, 2000), (1200, 800, 3000, 2000))


def test_preview_positions():
    assert C.preview_positions(0, 100, 20) == [0, 20, 40, 60, 80, 100]
    assert C.preview_positions(500, 0, 250) == [500, 250, 0]
    p = C.preview_positions(-1000, 2000, 10)                     # 301 stack shots -> a coarser sweep
    assert len(p) == C.PREVIEW_MAX_FRAMES and p[0] == -1000 and p[-1] == 2000
    assert C.preview_positions(7, 7, 20) == [7]


def test_fuse_focus_stack_takes_each_half_from_its_sharp_frame():
    import numpy as np
    from PIL import ImageFilter
    rng = np.random.default_rng(1)
    sharp = Image.fromarray(rng.integers(0, 256, (120, 160, 3), dtype=np.uint8)).filter(ImageFilter.SMOOTH)
    soft = np.asarray(sharp.filter(ImageFilter.GaussianBlur(3)))
    sharp = np.asarray(sharp)
    a, b = soft.copy(), soft.copy()
    a[:, :80], b[:, 80:] = sharp[:, :80], sharp[:, 80:]         # a sharp on the left, b on the right
    left, right = (slice(6, -6), slice(6, 68)), (slice(6, -6), slice(92, -6))
    for frames, lo, hi in (([a, b], 0, 1), ([soft, a, soft, soft, b, soft], 1, 4)):
        fused, depth, sure = C.fuse_focus_stack(frames)
        assert (depth[left] == lo).mean() > 0.98 and (depth[right] == hi).mean() > 0.98
        assert sure[left].mean() > 0.98 and sure[right].mean() > 0.98
        for part in (left, right):
            err = np.abs(fused[part].astype(int) - sharp[part]).mean()
            assert err < 1.0, err                               # sharp in both halves
            assert np.abs(soft[part].astype(int) - sharp[part]).mean() > 10 * max(err, 0.5)
    shown = C.depth_image(depth, 6, fused, sure)
    assert shown.shape == (120, 160, 3) and shown.dtype == np.uint8
    assert C.range_ends(depth, 6, sure) == (0.0, 0.0)           # nothing sharpest at either end
    first, last = C.range_ends(*C.fuse_focus_stack([a, soft, b])[1:2], 3, C.fuse_focus_stack([a, soft, b])[2])
    assert 0.4 < first < 0.6 and 0.4 < last < 0.6
    # nothing ever in focus: no frame stands out, so the depth map stays grey
    _, depth, sure = C.fuse_focus_stack([soft] * 8)
    assert sure.mean() < 0.05


def _varying_lv(fake):
    """Live view whose JPEG changes every call (the real camera sends ~44 new frames a second)."""
    jpegs = []
    for v in (60, 90, 120):
        buf = io.BytesIO()
        Image.new("RGB", (64, 48), (v, v, v)).save(buf, "JPEG")
        jpegs.append(buf.getvalue())
    n = [0]
    seen = []

    def op(p, d):
        if not fake.lv:
            return C.RC_NOT_LIVEVIEW, None
        n[0] += 1
        seen.append(fake.lens)
        hdr = struct.pack(">II", 376, 0) + struct.pack(">12H", 64, 48, 6016, 4016, 6016, 4016, 3008, 2008,
                                                       648, 540, 3008, 2008)
        return C.OK, hdr.ljust(384, b"\0") + jpegs[n[0] % 3]
    fake.op_9203 = op
    return seen


def test_worker_preview_sweeps_and_puts_the_lens_back():
    fake = FakeNikon()
    seen = _varying_lv(fake)
    w, msgs = _worker(fake)
    try:
        _wait(msgs, lambda k, p: k == "connected")
        w.submit("focus", 37)
        _wait(msgs, lambda k, p: k == "pos" and p[0] == 37)
        w.submit("preview", C.preview_positions(-200, 200, 100))
        end, got = _wait(msgs, lambda k, p: k == "preview" and p["state"] == "end")
    finally:
        w.stop()
        w.join(5)
    assert not end["problem"] and not end["cancelled"]
    assert end["frames"] == 5 and end["fused"].size == (64, 48) and end["depth"].size == (64, 48)
    assert end["positions"] == [-200, -100, 0, 100, 200]
    assert all(x in seen for x in (-200, -100, 0, 100, 200))
    assert sum(1 for k, p in got if k == "preview" and p["state"] == "frame") == 5
    assert fake.lens == 37 and not w.busy                       # focus back where it was


# ------------------------------------------------------------------ click to focus (software contrast AF)

def _lens_model(peak, start=0, lash=0, near=-4000, far=4000, noise=0.04, seed=1):
    """A lens with gear slack (`lash` steps lost on every reversal) and a narrow sharpness peak with noisy,
    flat tails like the D750 shows; time advances 0.2 s per sample."""
    import random
    rnd = random.Random(seed)
    st = dict(lens=start, pos=start, d=0, t=0.0, moves=0)

    def goto(p):
        n = p - st["pos"]
        st["pos"], st["moves"] = p, st["moves"] + 1
        d = (n > 0) - (n < 0)
        real = n - d * min(lash, abs(n)) if d and st["d"] and d != st["d"] else n
        st["d"] = d or st["d"]
        st["lens"] += real
        if not near <= st["lens"] <= far:
            st["lens"] = max(near, min(far, st["lens"]))
            return True
        return False

    def score(fine=False):
        st["t"] += 0.2
        x = (st["lens"] - peak) / 45
        return 0.09 * (1 + noise * rnd.gauss(0, 1)) + 0.65 / (1 + x * x)
    return st, goto, score


def test_contrast_af_finds_the_peak_whatever_the_start_and_slack():
    for peak, start, lash in ((0, 0, 0), (37, -120, 30), (140, 250, 70), (-380, 0, 30), (420, 100, 0),
                              (-90, 260, 70)):
        st, goto, score = _lens_model(peak, start, lash, seed=peak + start)
        r = C.contrast_af(goto, score, start, clock=lambda: st["t"])
        assert r["found"] and not r["cancelled"], (peak, start, lash, r)
        assert abs(st["lens"] - peak) <= 10, (peak, start, lash, st["lens"])
        assert r["evals"] <= 25


def test_contrast_af_gives_up_on_a_featureless_box_and_can_be_cancelled():
    import random
    rnd = random.Random(3)
    st = dict(pos=50, t=0.0)

    def goto(p):
        st["pos"] = p
        return False

    def flat(fine=False):
        st["t"] += 0.2
        return 0.05 * (1 + 0.04 * rnd.gauss(0, 1))
    r = C.contrast_af(goto, flat, 50, clock=lambda: st["t"])
    assert not r["found"] and r["gave_up"] and r["timed_out"] and st["pos"] == 50 == r["pos"]

    calls = []
    st2, goto2, score2 = _lens_model(300)
    r = C.contrast_af(goto2, score2, 0, cancelled=lambda: len(calls.append(1) or calls) > 4,
                      clock=lambda: st2["t"])
    assert r["cancelled"] and not r["found"] and st2["moves"] <= 4


def _blur_lv(fake, peak):
    """Live view of a checkerboard that is sharp when the fake lens is at `peak` and blurs away from it;
    every frame differs a little, as the camera's do."""
    from PIL import ImageFilter
    board = Image.new("L", (640, 424))
    board.putdata([255 if (x // 8 + y // 8) % 2 else 0 for y in range(424) for x in range(640)])
    cache, n = {}, [0]

    def op(p, d):
        if not fake.lv:
            return C.RC_NOT_LIVEVIEW, None
        k = abs(fake.lens - peak) // 5
        if k not in cache:
            buf = io.BytesIO()
            board.filter(ImageFilter.GaussianBlur(k * 5 / 40)).convert("RGB").save(buf, "JPEG")
            cache[k] = buf.getvalue()
        n[0] += 1
        jpeg = cache[k] + struct.pack("<I", n[0])            # trailing bytes: a new frame every call
        hdr = struct.pack(">II", 376, len(jpeg)) + struct.pack(">12H", 640, 424, 6016, 4016, 6016, 4016, 3008,
                                                                2008, 648, 540, 3008, 2008)
        return C.OK, hdr.ljust(384, b"\0") + jpeg
    fake.op_9203 = op


def test_worker_click_to_focus_keeps_the_position_counter():
    fake = FakeNikon()
    _blur_lv(fake, peak=230)
    w, msgs = _worker(fake)
    try:
        _wait(msgs, lambda k, p: k == "connected")
        w.submit("focus_here", 3008, 2008, w.focus_gen)
        done, got = _wait(msgs, lambda k, p: k == "focus_done", timeout=30)
    finally:
        w.stop()
        w.join(5)
    assert done["found"] and not done["cancelled"], done
    assert abs(fake.lens - 230) <= 15
    last_pos = [p for k, p in got if k == "pos"][-1]
    assert last_pos == (fake.lens, False) == (done["pos"], False)    # counted exactly: Start and End stay valid
    assert (0x9205, [3008, 2008]) in fake.calls and 0x90C1 not in [c for c, _ in fake.calls]


# ------------------------------------------------------------------ last shot review

def test_worker_single_photo_to_card_is_read_back_for_review(tmp_path):
    fake = FakeNikon()
    w, msgs = _worker(fake)
    try:
        _wait(msgs, lambda k, p: k == "connected")
        w.submit("photo", "card", str(tmp_path))
        done, _ = _wait(msgs, lambda k, p: k == "photo_done")
    finally:
        w.stop()
        w.join(5)
    assert done["ok"] and done["saved"] == []
    name, data = done["data"]                           # in memory for review, nothing written to the PC
    assert name.endswith(".NEF") and data.startswith(b"NEF")
    assert not any(tmp_path.iterdir())
    assert [p[1] for c, p in fake.calls if c == 0x9207] == [0]      # the photo itself went to the card


def _bayer(h=200, w=300, black=150, white=4095):
    """A synthetic RGGB raw: mid-grey everywhere, then the brightest patch's level set per test."""
    import numpy as np
    rng = np.random.default_rng(1)                      # a spread of values, like a real scene
    raw = rng.integers(black, black + 1500, (h, w)).astype(np.uint16)
    colors = np.zeros((h, w), np.uint8)
    colors[0::2, 1::2] = 1
    colors[1::2, 0::2] = 3
    colors[1::2, 1::2] = 2
    return raw, colors, [black] * 4, white


def test_raw_headroom_without_clipping():
    from nef2tif import shotreview as R
    raw, colors, black, white = _bayer()
    import numpy as np
    top = 150 + int(0.5 * (4095 - 150))                 # 4% of the frame up to half of white: 1 stop to spare
    raw[:40, :60] = np.random.default_rng(2).integers(top - 60, top + 1, (40, 60))
    raw[100, 101] = 4095                                # a hot pixel is not clipping
    rx = R.raw_exposure(raw, colors, black, white)
    assert rx["clipped"] == {"R": 0.0, "G": 0.0, "B": 0.0} and rx["mask"] is None
    assert abs(max(rx["bright"].values()) - 0.5) < 0.01
    assert abs(rx["headroom"] - 1.0) < 0.03
    text, warn = R.exposure_hint(rx)
    assert not warn and "50% of white" in text and "+1 EV" in text


def test_raw_clipping_found_at_each_channels_own_level():
    import numpy as np
    from nef2tif import shotreview as R
    raw, colors, black, white = _bayer()
    # green clips at the white level, red lower (Nikon scales some channels below white): both are spikes
    g = (colors == 1) | (colors == 3)
    raw[:20, :30][g[:20, :30]] = 4095
    r = colors == 0
    raw[150:170, 200:260][r[150:170, 200:260]] = 3884
    raw[199, 299] = 4095                                # a hot blue pixel above everything: not clipping
    rx = R.raw_exposure(raw, colors, black, white)
    assert rx["clipped"]["G"] == pytest.approx(300 / g.sum(), rel=0.01)
    assert rx["clipped"]["R"] == pytest.approx(300 / r.sum(), rel=0.02)
    assert rx["clipped"]["B"] == 0.0 and rx["headroom"] == 0.0
    m = rx["mask"]
    assert m.shape == (100, 150) and m[:10, :15].all() and m[75:85, 100:130].all() and m.sum() == 450
    text, warn = R.exposure_hint(rx)
    assert warn and text == "Clipped in the raw: R 2.0% · G 1.0% of pixels."
    assert R.clip_level(np.bincount(raw[colors == 2].ravel(), minlength=4096), white) is None


def test_block_any_and_settings_text():
    import numpy as np
    from nef2tif import shotreview as R
    m = np.zeros((6, 9), bool)
    m[4, 7] = True
    assert R.block_any(m, 3).tolist() == [[False, False, False], [False, False, True]]
    assert R.shutter_text(1 / 60) == "1/60 s" and R.shutter_text(2.0) == "2 s" and R.shutter_text(None) == ""
    assert R._wb_label("AUTO1") == "Auto" and R._wb_label("PRESET0") == "Preset 0"
