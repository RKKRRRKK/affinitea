"""Live view graphs for the Photograph tab.

LiveHistogram: the Edit tab's Lightroom-style RGB histogram, plus a luminance line and the share of
blown / black pixels, fed from each live view frame.
SharpnessGraph: sharpness (camera.focus_score, in the AF box or over the whole frame) against the focus
position, collected while the user focuses.  Where the curve lifts off its floor is where the subject
starts and stops being sharp: a good Start and End for a focus stack.
The numbers come from camera.frame_stats, computed on the camera thread; this file only draws.
"""
import math
import tkinter as tk

import numpy as np

from .editor import ACCENT, BRIGHT, DIM, PANEL, Histogram

GOOD = "#5cc46a"
START_COL = "#5cc46a"
END_COL = "#e09a50"
ZONE = "#2e4a6b"


def _signed(v):
    return f"{v:+d}" if v else "0"


class _HistHost:
    """What editor.Histogram expects of its editor: S, the clip flags and toggle_clip.  The highlight
    triangle switches the live view Clipping aid; there is no shadow aid."""
    clip_lo = False

    def __init__(self, tab):
        self.tab = tab
        self.S = tab.S

    @property
    def clip_hi(self):
        return bool(self.tab.aids.get("clipping"))

    def toggle_clip(self, which):
        if which == "hi":
            self.tab.toggle_aid("clipping")


class LiveHistogram(Histogram):
    def __init__(self, parent, tab, height):
        self.lum = None
        super().__init__(parent, _HistHost(tab))
        self.configure(height=height)

    def set(self, hist):
        """hist: (4, 256) from camera.live_histogram (R, G, B, luminance), or None."""
        if hist is None:
            self.lum = None
            super().set(None)
        else:
            self.lum = np.asarray(hist[3])
            super().set(np.asarray(hist[:3]))

    def redraw(self):
        super().redraw()
        if self.lum is None:
            return
        w, h = max(10, self.winfo_width()), max(10, self.winfo_height())
        H = self.lum.astype(np.float64)
        top = max(np.percentile(H[2:254], 99.7), 1)
        ys = h - np.clip(H / top, 0, 1) * (h - self.S(4))
        xs = (np.arange(256) + 0.5) * w / 256
        pts = np.stack([xs[::2], ys[::2]], 1).ravel().tolist()
        self.create_line(*pts, fill="#d0d0d0", width=1)


class SharpnessGraph(tk.Frame):
    """Sharpness against focus position.  Points accumulate as the focus moves; they are cleared with
    Reset, on reconnect / autofocus (the tab calls reset), when the zoomed area or the AF box moves
    (scores of different regions don't compare), and when the scene changes (the score at an already
    measured position stays far off for several frames)."""

    SCENE_RATIO = 1.6                 # this far off at a known position ...
    SCENE_FRAMES = 6                  # ... for this many frames in a row: the scene changed

    def __init__(self, parent, tab, height):
        super().__init__(parent, bg=PANEL)
        self.tab = tab
        S = self.S = tab.S
        self.mode = tab.s.get("photo_sharp_mode", "af")
        self.points = {}              # focus position -> [AF box score, whole frame score]
        self.now = None               # newest (af, whole)
        self.view = None
        self.marks = (None, None, None)          # current position, Start, End
        self._last_pos = None
        self._odd = 0
        head = tk.Frame(self, bg=PANEL)
        head.pack(fill="x")
        tk.Label(head, text="Sharpness", bg=PANEL, fg=DIM, font=("Segoe UI", 9)).pack(side="left")
        self.btn_reset = tab._btn(head, "Reset", self.reset, size=8, padx=8, pady=1)
        self.btn_reset.pack(side="right")
        self.mode_btns = {}
        for key, label in (("whole", "Whole frame"), ("af", "AF box")):
            b = tab._btn(head, label, lambda k=key: self.set_mode(k), size=8, padx=8, pady=1)
            b.pack(side="right", padx=(0, S(4) if key == "af" else 1))
            self.mode_btns[key] = b
        self.canvas = tk.Canvas(self, height=height, bg="#202020", highlightthickness=0, bd=0)
        self.canvas.pack(fill="x", pady=(S(4), 0))
        self.canvas.bind("<Configure>", lambda e: self.redraw())
        self.caption = tk.Label(self, text="", bg=PANEL, fg=DIM, font=("Segoe UI", 9), anchor="w", justify="left",
                                wraplength=tab.S(350))
        self.caption.pack(fill="x")
        self.set_mode(self.mode if self.mode in self.mode_btns else "af")

    def set_mode(self, mode):
        self.mode = mode
        self.tab.s["photo_sharp_mode"] = mode
        for k, b in self.mode_btns.items():
            b.set_active(k == mode)
        self.redraw()

    def reset(self):
        self.points.clear()
        self._last_pos, self._odd = None, 0
        self.redraw()

    def add(self, st):
        """One frame's stats (camera.frame_stats plus "pos")."""
        if st.get("view") != self.view:
            self.view = st.get("view")
            self.points.clear()
            self._last_pos = None
        vals = [st.get("af"), st.get("whole")]
        self.now = vals
        pos = st["pos"]
        if pos != self._last_pos:            # the first frame after a move may still show the old focus
            self._last_pos, self._odd = pos, 0
            return
        old = self.points.get(pos)
        if old is None or len(self.points) > 5000:
            if len(self.points) > 5000:
                self.points.clear()
            self.points[pos] = vals
            return
        ref, v = old[1], vals[1]
        if ref and v and abs(math.log(v / ref)) > math.log(self.SCENE_RATIO):
            self._odd += 1
            if self._odd >= self.SCENE_FRAMES:
                self.points.clear()
                self.points[pos] = vals
                self._odd = 0
            return
        self._odd = 0
        self.points[pos] = [n if o is None or n is None else 0.7 * o + 0.3 * n for o, n in zip(old, vals)]

    def _series(self):
        """-> index into the score pairs: the AF box when known, else the whole frame."""
        if self.mode == "af" and (not self.points or any(v[0] is not None for v in self.points.values())):
            return 0
        return 1

    def summary(self, pts):
        """-> (peak position, sharp zone (lo, hi)) for sorted [(pos, score)]; each None until the curve
        has a clear peak (25% above its floor: less is noise, e.g. a subject far out of focus)."""
        if len(pts) < 3:
            return None, None
        vals = [v for _, v in pts]
        peak_pos = max(pts, key=lambda p: p[1])[0]
        lo, hi = min(vals), max(vals)
        if hi < lo * 1.25:
            return None, None
        if len(pts) < 5:
            return peak_pos, None
        thr = lo + 0.25 * (hi - lo)
        above = [p for p, v in pts if v >= thr]
        return peak_pos, (min(above), max(above))

    def redraw(self):
        c = self.canvas
        c.delete("all")
        S = self.S
        w, h = c.winfo_width(), c.winfo_height()
        if w < 60:
            return
        k = self._series()
        pts = sorted((p, v[k]) for p, v in self.points.items() if v[k] is not None)
        now = self.now[k] if self.now is not None and self.now[k] is not None else None
        pos, start, end = self.marks
        x0, x1, y0, y1 = S(6), w - S(22), S(6), h - S(13)
        cap = ("Segoe UI", 7)
        c.create_text(S(3), h - S(1), text="◀ nearer", fill="#6e6e6e", anchor="sw", font=cap)
        c.create_text(x1, h - S(1), text="farther ▶", fill="#6e6e6e", anchor="se", font=cap)
        vals = [v for _, v in pts] + ([now] if now is not None else [])
        vhi = max(vals) * 1.1 if vals else 1.0          # from 0, so noise on a flat curve stays flat
        vhi = max(vhi, 1e-6)
        Y = lambda v: y1 - v / vhi * (y1 - y0)
        # the "now" bar on the right: this frame's sharpness on the same scale
        bx = w - S(14)
        c.create_rectangle(bx, y0, bx + S(8), y1, outline="#3a3a3a", fill="#262626")
        if now is not None:
            best = max([v for _, v in pts] or [now])
            c.create_rectangle(bx + 1, Y(now), bx + S(8), y1, outline="",
                               fill=GOOD if now >= 0.92 * best else ACCENT)
        peak_pos, zone = self.summary(pts)
        if len(pts) < 2:
            c.create_text((x0 + x1) // 2, (y0 + y1) // 2, fill=DIM, font=("Segoe UI", 8), justify="center",
                          text="Move the focus through the subject:\nthe curve rises where it is sharp.")
            self.caption.configure(text="")
            return
        ps = [p for p, _ in pts] + [v for v in (pos, start, end) if v is not None]
        plo, phi = min(ps), max(ps)
        pp = max((phi - plo) * 0.05, 5)
        plo, phi = plo - pp, phi + pp
        X = lambda p: x0 + (p - plo) / (phi - plo) * (x1 - x0)
        if zone is not None:
            c.create_rectangle(X(zone[0]), y0, X(zone[1]), y1, fill=ZONE, outline="")
        for v, col in ((start, START_COL), (end, END_COL)):
            if v is not None:
                c.create_line(X(v), y0, X(v), y1, fill=col, width=2, dash=(3, 2))
        if pos is not None:
            c.create_line(X(pos), y0, X(pos), y1, fill=BRIGHT, width=1)
        line = [coord for p, v in pts for coord in (X(p), Y(v))]
        c.create_line(*line, fill=ACCENT, width=2)
        if len(pts) <= 80:
            r = S(2)
            for p, v in pts:
                c.create_oval(X(p) - r, Y(v) - r, X(p) + r, Y(v) + r, fill=ACCENT, outline="")
        if peak_pos is None:
            self.caption.configure(text="No clear peak yet: keep moving the focus through the subject.")
            return
        pv = dict(pts)[peak_pos]
        r = S(3)
        c.create_oval(X(peak_pos) - r, Y(pv) - r, X(peak_pos) + r, Y(pv) + r, fill=BRIGHT, outline="")
        text = f"Sharpest at {_signed(peak_pos)}"
        if zone is not None and zone[0] != zone[1]:
            text += f"  ·  sharp from {_signed(zone[0])} to {_signed(zone[1])} (shaded) ≈ Start / End"
        self.caption.configure(text=text)
