"""Photograph tab: tethered shooting and focus stacking with a Nikon camera over USB.

Live view fills the middle.  Move the focus with the buttons, the arrow keys or the mouse wheel,
mark Start and End, choose the step, press Start stack.  Each stack goes to its own folder
(<folder>\\<date>\\Stack001), ready for Zerene Stacker.  All camera work happens on a
background thread (camera.CameraWorker); this file is only the UI.
"""
import math
import os
import queue
import shutil
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog

import numpy as np
from PIL import Image, ImageTk

from . import camera as C
from . import shotreview as R
from .livegraphs import LiveHistogram, SharpnessGraph
from .editor import (ACCENT, BG, BRIGHT, BTN, BTN_HOT, DIM, PANEL, SEP, TEXT, TRACK, VIEW_BG, FlatButton,
                     _dark_menu, _set_menu)

GOOD = "#5cc46a"
WARN = "#e0b050"
BAD = "#e06c6c"
AF_BOX = "#6fdc6f"
AF_BUSY = "#ffd24a"               # the AF box while click-to-focus is searching
AF_MISS = "#e06c6c"               # ...and for a moment when it found nothing sharp
START_COL = "#5cc46a"
END_COL = "#e09a50"

TARGETS = [("This PC", "pc"), ("This PC and the card", "both"), ("The card only", "card")]
STEPS = (10, 100, 500)            # fine, medium and coarse focus moves (drive steps)
AID_KEYS = {"p": "peaking", "z": "clipping", "g": "grid"}      # live view aid shortcuts
LV_HINT = "Click the picture: focus there (Shift: just move the box)    Wheel or ← →: focus    P Z G: show aids    V: last shot"
SHOT_HINT = "Click: 100% there / whole picture    Drag: move around    P Z G: show aids    V or Esc: live view"


def pictures_folder():
    """The Windows Pictures folder (wherever it was moved to), for the folder chooser."""
    try:
        import ctypes
        from .wpd import GUID
        p = ctypes.c_wchar_p()
        ctypes.windll.shell32.SHGetKnownFolderPath(ctypes.byref(GUID.of("{33E28130-4E1E-4676-835A-98395C3BC3BB}")),
                                                   0, None, ctypes.byref(p))
        try:
            return p.value or str(Path.home())
        finally:
            ctypes.windll.ole32.CoTaskMemFree(p)
    except Exception:
        return str(Path.home())


def in_onedrive(path):
    p = os.path.normcase(os.path.abspath(path))
    for var in ("OneDrive", "OneDriveConsumer", "OneDriveCommercial"):
        root = os.environ.get(var)
        if root and (p + os.sep).startswith(os.path.normcase(os.path.abspath(root)) + os.sep):
            return True
    return False


def _fmt_secs(s):
    s = int(round(s))
    if s < 60:
        return f"{s} s"
    return f"{s // 60} min {s % 60:02d} s" if s < 3600 else f"{s // 3600} h {s % 3600 // 60:02d} min"


def _signed(v):
    return f"+{v}" if v > 0 else str(v)


# =========================================================================== widgets

class RepeatButton(tk.Label):
    """A flat button that acts on press and repeats while held (for focus moves)."""

    def __init__(self, parent, text, command, **kw):
        super().__init__(parent, text=text, bg=BTN, fg=TEXT, font=("Segoe UI", 9), padx=4, pady=4, justify="center",
                         cursor="hand2", **kw)
        self.command = command
        self.enabled = True
        self._job = None
        self.bind("<Enter>", lambda e: self.enabled and self.configure(bg=BTN_HOT))
        self.bind("<Leave>", lambda e: (self.configure(bg=BTN), self._stop()))
        self.bind("<ButtonPress-1>", self._press)
        self.bind("<ButtonRelease-1>", lambda e: self._stop())

    def _press(self, e):
        if self.enabled:
            self.command()
            self._job = self.after(450, self._repeat)

    def _repeat(self):
        if self.enabled:
            self.command()
            self._job = self.after(180, self._repeat)

    def _stop(self):
        if self._job is not None:
            self.after_cancel(self._job)
            self._job = None

    def set_enabled(self, on):
        self.enabled = on
        self.configure(fg=TEXT if on else "#666666", cursor="hand2" if on else "")
        if not on:
            self._stop()


class NumberField(tk.Frame):
    """[−] value [+]; type a value, or use the mouse wheel over it."""

    def __init__(self, parent, value, lo, hi, step, decimals=0, on_change=None, width=6):
        super().__init__(parent, bg=PANEL)
        self.lo, self.hi, self.step, self.dec, self.on_change = lo, hi, step, decimals, on_change
        self.value = None
        self.var = tk.StringVar()
        self.minus = FlatButton(self, "−", lambda: self.bump(-1), small=True)
        self.minus.pack(side="left")
        self.entry = tk.Entry(self, textvariable=self.var, width=width, justify="center", bg=TRACK, fg=BRIGHT,
                              insertbackground=BRIGHT, relief="flat", font=("Segoe UI", 10), highlightthickness=1,
                              highlightbackground="#4a4a4a", highlightcolor=ACCENT,
                              disabledbackground=PANEL, disabledforeground="#777777")
        self.entry.pack(side="left", padx=3, ipady=2)
        self.plus = FlatButton(self, "+", lambda: self.bump(1), small=True)
        self.plus.pack(side="left")
        self.entry.bind("<Return>", self._commit)
        self.entry.bind("<FocusOut>", self._commit)
        self.entry.bind("<MouseWheel>", self._wheel)
        self.set(value)

    def _fmt(self, v):
        return f"{v:.{self.dec}f}" if self.dec else str(int(v))

    def set(self, v, notify=False):
        v = round(float(v), self.dec) if self.dec else int(round(float(v)))
        v = min(self.hi, max(self.lo, v))
        changed = v != self.value
        self.value = v
        self.var.set(self._fmt(v))
        if notify and changed and self.on_change:
            self.on_change(v)

    def bump(self, k):
        if str(self.entry.cget("state")) == "disabled":
            return
        self._commit()
        self.set(self.value + k * self.step, notify=True)

    def _wheel(self, e):
        self.bump(1 if e.delta > 0 else -1)
        return "break"

    def _commit(self, e=None):
        try:
            v = float(self.var.get().replace(",", ".").strip())
        except ValueError:
            self.var.set(self._fmt(self.value))
            return
        self.set(v, notify=True)

    def set_enabled(self, on):
        self.entry.configure(state="normal" if on else "disabled")
        self.minus.set_enabled(on)
        self.plus.set_enabled(on)

    def set_derived(self, derived):
        """Grey the value when it is worked out from the other field."""
        self.entry.configure(fg=DIM if derived else BRIGHT)


# =========================================================================== the tab

class PhotographTab(tk.Frame):
    def __init__(self, parent, root, settings, save_settings, open_in_editor=None, open_in_stacker=None):
        super().__init__(parent, bg=BG)
        self.root = root
        self.s = settings
        self.save_settings = save_settings
        self.open_in_editor = open_in_editor
        self.open_in_stacker = open_in_stacker
        scale = root.winfo_fpixels("1i") / 96.0
        self.S = lambda v: int(round(v * scale))

        self.q = queue.Queue()
        self.worker = None
        self.shown = False
        self.connected = False
        self.model = "camera"
        self.lv_on = False
        self.status = {}
        self.pos = 0
        self.start_pos = self.end_pos = None
        self.lock = self.s.get("photo_lock", "step")
        self.aids = {k: bool(self.s.get("photo_" + k, False)) for k in ("peaking", "clipping", "grid")}
        self.peak_level = min(max(int(self.s.get("photo_peak_level", 1)), 0), len(C.PEAK_LEVELS) - 1)
        self.graphs_on = bool(self.s.get("photo_graphs", True))     # live histogram + sharpness graph
        self._graphs_drawn = 0.0
        self.pending_focus = 0
        self.focus_in_flight = False
        self.stacking = self.shooting = self.af_running = False
        self.focus_jobs = 0           # click-to-focus jobs sent and not finished (a new click replaces the old)
        self.af_flash = False         # show the AF box red for a moment: nothing sharp found
        self.previewing = False       # a preview sweep is running
        self.preview = None           # the finished preview shown instead of live view (dict from the worker)
        self.preview_depth = False    # show its depth map instead of the fused picture
        self.stack_info = {}
        self.last_saved, self.last_folder = [], None
        # the last shot, shown instead of live view with "Last shot" (V): see the "last shot" section
        self.shot = None              # shotreview.load_shot() result
        self.shot_view = False        # it is shown instead of live view
        self.shot_zoom = None         # None: whole picture; (x, y): 100% centred on that image point
        self.shot_frames, self.shot_index = [], 0   # a stack's frames, flipped through with ← →
        self._shot_gen = 0            # load generation: older loads are dropped
        self._shot_loading = None     # (src, name) being loaded, and the next one waiting
        self._shot_next = None
        self._shot_fit = None         # (size, picture scaled to fit the view)
        self._shot_peak = None        # (level, focus peaking mask of the full-size picture)
        self._shot_drag = None
        self._t_photo = None
        self.photo = None
        self.hdr = None
        self.img_box = None
        self.center_text = "Looking for the camera…"
        self._exp_labels = {}         # kind -> menu labels shown
        self._exp_values = {}         # kind -> (property code, {label: camera value})

        self._build()
        self._recompute()
        self._update_controls()
        self.after(30, self._poll)

    # ------------------------------------------------------------------ layout
    # Top: a slim status line.  Middle: live view, with its own toolbar (live view, zoom) and the message
    # line underneath.  Right: the workflow, top to bottom: camera settings, 1 Focus, 2 Focus range,
    # 3 Shots, Save, and the big Start button pinned to the bottom.
    def _btn(self, parent, text, command, accent=False, size=10, padx=12, pady=4, bold=False):
        b = FlatButton(parent, text, command, accent=accent)
        b.configure(font=("Segoe UI Semibold" if bold else "Segoe UI", size), padx=self.S(padx), pady=self.S(pady))
        return b

    def _build(self):
        S = self.S
        self.exp_vars, self.exp_menus = {}, {}     # camera setting menus by kind (left panel and Delay in Shots)
        top = tk.Frame(self, bg=BG, height=S(34))
        top.pack(fill="x", side="top")
        top.pack_propagate(False)
        self.dot = tk.Canvas(top, width=S(12), height=S(12), bg=BG, highlightthickness=0)
        self.dot.pack(side="left", padx=(S(14), S(6)))
        self.lbl_cam = tk.Label(top, text="Looking for the camera…", bg=BG, fg=BRIGHT, font=("Segoe UI Semibold", 10))
        self.lbl_cam.pack(side="left")
        self.lbl_extra = tk.Label(top, text="", bg=BG, fg=DIM, font=("Segoe UI", 10))
        self.lbl_extra.pack(side="left", padx=S(14))
        self.btn_log = self._btn(top, "Log", self.open_log, size=9, padx=10, pady=2)
        self.btn_log.pack(side="right", padx=(S(4), S(12)))
        self.btn_reconnect = self._btn(top, "Reconnect", self.reconnect, size=9, padx=10, pady=2)
        self.btn_reconnect.pack(side="right", padx=S(4))

        right = tk.Frame(self, bg=PANEL, width=S(390))
        right.pack(side="right", fill="y")
        right.pack_propagate(False)
        self._build_actions(right)
        # the sections scroll (mouse wheel over the panel) when the window is too short to show them all
        self.panel_canvas = pc = tk.Canvas(right, bg=PANEL, highlightthickness=0, bd=0)
        pc.pack(fill="both", expand=True)
        inner = tk.Frame(pc, bg=PANEL)
        self.panel_inner = inner
        win = pc.create_window(0, 0, window=inner, anchor="nw")
        pc.bind("<Configure>", lambda e: pc.itemconfigure(win, width=e.width))
        inner.bind("<Configure>", lambda e: pc.configure(scrollregion=(0, 0, e.width, e.height)))
        self._build_focus(inner, divider=False)
        self._build_stack(inner)
        self._build_save(inner)

        # left panel: what the picture will look like - exposure, white balance, histogram (and the last shot)
        self.left = left = tk.Frame(self, bg=PANEL, width=S(330))
        left.pack(side="left", fill="y")
        left.pack_propagate(False)
        self._build_exposure(left)
        self._build_histogram(left)
        self._build_shot_info(left)

        mid = tk.Frame(self, bg=VIEW_BG)
        mid.pack(side="left", fill="both", expand=True)
        bar = tk.Frame(mid, bg="#202020")
        bar.pack(side="bottom", fill="x")
        tools = tk.Frame(bar, bg="#202020")
        tools.pack(fill="x", padx=S(12), pady=(S(8), S(2)))
        self.btn_lv = self._btn(tools, "Live view", self.toggle_lv)
        self.btn_lv.pack(side="left")
        self.btn_shot = self._btn(tools, "Last shot", self.toggle_shot_view)
        self.btn_shot.pack(side="left", padx=(1, 0))
        tk.Label(tools, text="Zoom", bg="#202020", fg=DIM, font=("Segoe UI", 10)).pack(side="left", padx=(S(20), S(6)))
        self.zoom_btns = {}
        for label, level in C.ZOOMS:
            b = self._btn(tools, label, lambda lv=level: self.set_zoom(lv), padx=10)
            b.pack(side="left", padx=1)
            self.zoom_btns[level] = b
        # live view aids, drawn by the camera thread: focus peaking (+ its sensitivity), clipping, grid
        tk.Label(tools, text="Show", bg="#202020", fg=DIM, font=("Segoe UI", 10)).pack(side="left", padx=(S(20), S(6)))
        self.btn_peak = self._btn(tools, "Peaking", lambda: self.toggle_aid("peaking"), padx=10)
        self.btn_peak.pack(side="left", padx=1)
        self.btn_peak_lvl = self._btn(tools, C.PEAK_LEVELS[self.peak_level], self.cycle_peak_level, padx=6)
        self.btn_peak_lvl.pack(side="left", padx=(1, S(6)))
        self.btn_clip = self._btn(tools, "Clipping", lambda: self.toggle_aid("clipping"), padx=10)
        self.btn_clip.pack(side="left", padx=1)
        self.btn_grid = self._btn(tools, "Grid", lambda: self.toggle_aid("grid"), padx=10)
        self.btn_grid.pack(side="left", padx=1)
        self.btn_graphs = self._btn(tools, "Graphs", self.toggle_graphs, padx=10)
        self.btn_graphs.pack(side="left", padx=(S(6), 1))
        self.lbl_hint = tk.Label(tools, text=LV_HINT, bg="#202020", fg="#777777", font=("Segoe UI", 9))
        self.lbl_hint.pack(side="right")
        self.msg = tk.Label(bar, text="", bg="#202020", fg=DIM, font=("Segoe UI", 10), anchor="w", justify="left")
        self.msg.pack(fill="x", padx=S(12), pady=(S(4), S(8)))
        bar.bind("<Configure>", lambda e: self.msg.configure(wraplength=max(200, e.width - S(30))))
        self.view = tk.Canvas(mid, bg=VIEW_BG, highlightthickness=0, bd=0, cursor="crosshair")
        self.view.pack(fill="both", expand=True)
        self.img_item = self.view.create_image(0, 0, anchor="nw", state="hidden")
        self.af_item = self.view.create_rectangle(0, 0, 0, 0, outline=AF_BOX, width=2, state="hidden")
        self.af_text = self.view.create_text(0, 0, text="Focusing…", fill=AF_BUSY, anchor="s",
                                             font=("Segoe UI Semibold", 10), state="hidden")
        self.center_item = self.view.create_text(0, 0, text="", fill=DIM, font=("Segoe UI", 13), justify="center")
        self.badge_bg = self.view.create_rectangle(0, 0, 0, 0, fill="#111111", outline="", state="hidden")
        self.badge = self.view.create_text(0, 0, text="", fill=BRIGHT, anchor="nw", font=("Segoe UI Semibold", 13),
                                           state="hidden")
        # shown over a stack preview: switch between the fused picture and its depth map, or go back
        self.preview_bar = tk.Frame(self.view, bg="#111111")
        self.btn_depth = self._btn(self.preview_bar, "Depth map", self.toggle_preview_depth, size=9, padx=10, pady=3)
        self.btn_depth.pack(side="left", padx=(S(6), S(3)), pady=S(6))
        self._btn(self.preview_bar, "Back to live view", self.close_preview, size=9, padx=10,
                  pady=3).pack(side="left", padx=(S(3), S(6)), pady=S(6))
        self.preview_win = self.view.create_window(0, 0, window=self.preview_bar, anchor="ne", state="hidden")
        self.view.bind("<Configure>", self._view_resized)
        self.view.bind("<ButtonPress-1>", self._view_click)
        self.view.bind("<B1-Motion>", self._shot_drag_to)
        self.view.bind("<ButtonRelease-1>", self._shot_release)
        self._draw_dot(DIM)

    def _label(self, parent, text, width=None, fg=TEXT, font=("Segoe UI", 10), **kw):
        return tk.Label(parent, text=text, bg=PANEL, fg=fg, font=font, width=width, anchor="w", **kw)

    def _section(self, parent, num, title, divider=True):
        """A section heading: a numbered circle (workflow steps) and a title.  Returns the heading row."""
        S = self.S
        if divider:
            tk.Frame(parent, bg=SEP, height=1).pack(fill="x", pady=(S(12), 0))
        f = tk.Frame(parent, bg=PANEL)
        f.pack(fill="x", padx=S(16), pady=(S(12), S(8)))
        if num:
            c = tk.Canvas(f, width=S(22), height=S(22), bg=PANEL, highlightthickness=0)
            c.create_oval(S(1), S(1), S(21), S(21), fill=ACCENT, outline="")
            c.create_text(S(11), S(11), text=str(num), fill=BRIGHT, font=("Segoe UI Semibold", 9))
            c.pack(side="left", padx=(0, S(8)))
        tk.Label(f, text=title, bg=PANEL, fg=BRIGHT, font=("Segoe UI Semibold", 12)).pack(side="left")
        return f

    def _body(self, parent):
        b = tk.Frame(parent, bg=PANEL)
        b.pack(fill="x", padx=self.S(16))
        return b

    def _build_exposure(self, parent):
        S = self.S
        self._section(parent, None, "Camera", divider=False)
        g = self._body(parent)
        for col, (kind, title) in enumerate((("mode", "Mode"), ("shutter", "Shutter"), ("aperture", "Aperture"),
                                             ("iso", "ISO"))):
            g.columnconfigure(col, weight=0 if kind == "mode" else 1, uniform=None if kind == "mode" else "e")
            self._label(g, title, fg=DIM, font=("Segoe UI", 9)).grid(row=0, column=col, sticky="w",
                                                                    padx=(0, S(6)))
            if kind == "mode":
                self.lbl_mode = tk.Label(g, text="–", bg=PANEL, fg=BRIGHT, font=("Segoe UI Semibold", 13),
                                         width=3, anchor="w")
                self.lbl_mode.grid(row=1, column=col, sticky="w", padx=(0, S(6)))
                continue
            v = tk.StringVar(value="")
            om = _dark_menu(g, v, [""], lambda label, kind=kind: self._exp_chosen(kind, label))
            om.configure(font=("Segoe UI", 10), width=6, pady=S(3))
            om["menu"].configure(font=("Segoe UI", 10))
            om.grid(row=1, column=col, sticky="ew", padx=(0, S(6)), pady=(S(2), 0))
            self.exp_vars[kind], self.exp_menus[kind] = v, om
        # white balance: a mode menu, and the colour temperature in kelvin (choosing a K value switches
        # the camera to its "Kelvin" white balance), so it can match a light of known colour temperature
        self._label(g, "White balance", fg=DIM, font=("Segoe UI", 9)).grid(row=2, column=0, columnspan=3,
                                                                            sticky="w", pady=(S(8), 0))
        self._label(g, "Kelvin", fg=DIM, font=("Segoe UI", 9)).grid(row=2, column=3, sticky="w", pady=(S(8), 0))
        v = tk.StringVar(value="")
        om = _dark_menu(g, v, [""], lambda label: self._exp_chosen("wb", label))
        om.configure(font=("Segoe UI", 10), pady=S(3))
        om["menu"].configure(font=("Segoe UI", 10))
        om.grid(row=3, column=0, columnspan=3, sticky="ew", padx=(0, S(6)), pady=(S(2), 0))
        self.exp_vars["wb"], self.exp_menus["wb"] = v, om
        self._kelvin_values = []
        self.num_kelvin = NumberField(g, 5000, 2500, 10000, 50, on_change=self._kelvin_changed, width=5)
        self.num_kelvin.grid(row=3, column=3, sticky="w", pady=(S(2), 0))

    def _build_histogram(self, parent):
        """Live histogram (RGB like Lightroom, plus a luminance line) of the live view picture, under the
        exposure controls.  Hidden with the "Graphs" switch.  The top-right triangle switches Clipping."""
        S = self.S
        self.hist_wrap = tk.Frame(parent, bg=PANEL)
        self.hist_wrap.pack(fill="x")
        self.hist_box = tk.Frame(self.hist_wrap, bg=PANEL)
        self.histo = LiveHistogram(self.hist_box, self, S(110))
        self.histo.pack(fill="x", padx=S(16), pady=(S(8), 0))
        self.lbl_hist = self._label(self.hist_box, "", fg=DIM, font=("Segoe UI", 8), wraplength=S(296),
                                    justify="left")
        self.lbl_hist.pack(fill="x", padx=S(16))
        if self.graphs_on:
            self.hist_box.pack(fill="x")

    def _build_shot_info(self, parent):
        """The last shot's settings and raw exposure, under the histogram while the shot is shown."""
        S = self.S
        self.shot_box = box = tk.Frame(parent, bg=PANEL)
        h = self._section(box, None, "Last shot")
        self.lbl_shot_name = tk.Label(h, text="", bg=PANEL, fg=DIM, font=("Segoe UI", 9))
        self.lbl_shot_name.pack(side="right")
        b = self._body(box)
        self.lbl_shot_exp = self._label(b, "", fg=BRIGHT, font=("Segoe UI Semibold", 12))
        self.lbl_shot_exp.pack(fill="x")
        self.lbl_shot_wb = self._label(b, "", fg=TEXT, font=("Segoe UI", 10))
        self.lbl_shot_wb.pack(fill="x", pady=(S(2), 0))
        self.lbl_shot_raw = self._label(b, "", font=("Segoe UI", 10), wraplength=S(296), justify="left")
        self.lbl_shot_raw.pack(fill="x", pady=(S(6), 0))
        self.lbl_shot_more = self._label(b, "", fg=DIM, font=("Segoe UI", 9), wraplength=S(296), justify="left")
        self.lbl_shot_more.pack(fill="x", pady=(S(4), 0))

    def _show_graphs(self, st):
        """New frame stats from the camera thread: feed the sharpness graph, redraw at most ~10 times a second."""
        self.sharp.add(st)
        now = time.monotonic()
        if now - self._graphs_drawn < 0.1:
            return
        self._graphs_drawn = now
        if not self.shot_view:                     # the histogram shows the shot while it is shown
            self.histo.set(st["hist"])
            black, blown = C.clipped_fraction(st["hist"])
            self.lbl_hist.configure(text=f"Live view picture  ·  blown {100 * blown[:3].max():.1f}%  ·  "
                                         f"black {100 * black[:3].max():.1f}%",
                                    fg=WARN if blown[:3].max() > 0.005 else DIM)
        self.sharp.marks = (self.pos if self.connected else None, self.start_pos, self.end_pos)
        self.sharp.redraw()

    def toggle_graphs(self):
        self.graphs_on = not self.graphs_on
        self.s["photo_graphs"] = self.graphs_on
        for box, pady in ((self.hist_box, 0), (self.sharp, (self.S(8), 0))):
            if self.graphs_on:
                box.pack(fill="x", pady=pady)
            else:
                box.pack_forget()
        self._push_aids()
        self._update_controls()

    def _build_focus(self, parent, divider=True):
        S = self.S
        h = self._section(parent, 1, "Focus", divider=divider)
        self.btn_af = self._btn(h, "Autofocus", self.autofocus, size=9, padx=10, pady=2)
        self.btn_af.pack(side="right")
        b = self._body(parent)
        r = tk.Frame(b, bg=PANEL)
        r.pack(fill="x")
        self._label(r, "◀ Nearer", fg=DIM, font=("Segoe UI", 9)).pack(side="left")
        self._label(r, "Farther ▶", fg=DIM, font=("Segoe UI", 9)).pack(side="right")
        mid = tk.Frame(r, bg=PANEL)
        mid.pack(expand=True)
        self._label(mid, "Position", fg=DIM, font=("Segoe UI", 9)).pack(side="left")
        self.lbl_pos = tk.Label(mid, text="0", bg=PANEL, fg=BRIGHT, font=("Segoe UI Semibold", 12))
        self.lbl_pos.pack(side="left", padx=S(6))
        r = tk.Frame(b, bg=PANEL)
        r.pack(fill="x", pady=(S(4), 0))
        self.focus_btns = []
        arrows = {STEPS[0]: 1, STEPS[1]: 2, STEPS[2]: 3}
        for k in (-STEPS[2], -STEPS[1], -STEPS[0], STEPS[0], STEPS[1], STEPS[2]):
            n = arrows[abs(k)]
            text = ("◀" * n if k < 0 else "▶" * n) + f"\n{abs(k)}"
            btn = RepeatButton(r, text, lambda k=k: self.focus(k))
            btn.pack(side="left", expand=True, fill="x", padx=(S(1), S(8) if k == -STEPS[0] else S(1)))
            self.focus_btns.append(btn)
        self._label(b, "Hold a button to keep moving. Numbers are motor steps.", fg="#777777",
                    font=("Segoe UI", 9)).pack(fill="x", pady=(S(4), 0))

    def _build_stack(self, parent):
        S = self.S
        h = self._section(parent, 2, "Focus range")
        self.btn_clear = self._btn(h, "Clear", self.clear_points, size=9, padx=10, pady=2)
        self.btn_clear.pack(side="right")
        b = self._body(parent)
        # What to do next (changes as Start and End are set), then one row per end of the range, then a
        # read-only picture of the range.  The picture is deliberately not a slider: positions are set with
        # the Focus controls above and "Set here", so nothing in it looks like a handle.
        self.lbl_range_hint = self._label(b, "", fg=DIM, font=("Segoe UI", 9), wraplength=S(350), justify="left")
        self.lbl_range_hint.pack(fill="x", pady=(0, S(4)))
        g = tk.Frame(b, bg=PANEL)
        g.pack(fill="x")
        g.columnconfigure(2, weight=1)
        for row, (name, col, setter, goer) in enumerate((("Start", START_COL, self.set_start, lambda: self.go_to("start")),
                                                         ("End", END_COL, self.set_end, lambda: self.go_to("end")))):
            tk.Frame(g, bg=col, width=S(4), height=S(22)).grid(row=row, column=0, sticky="w", padx=(0, S(8)))
            self._label(g, name, font=("Segoe UI Semibold", 10), width=5).grid(row=row, column=1, sticky="w")
            vf = tk.Frame(g, bg=PANEL)
            vf.grid(row=row, column=2, sticky="w")
            val = tk.Label(vf, text="not set", bg=PANEL, fg=DIM, font=("Segoe UI", 10), anchor="w")
            val.pack(side="left")
            rel = tk.Label(vf, text="", bg=PANEL, fg=DIM, font=("Segoe UI", 9), anchor="w")
            rel.pack(side="left", padx=(S(6), 0))
            bs = self._btn(g, "Set here", setter, size=9, padx=10, pady=3)
            bs.grid(row=row, column=3, sticky="e", pady=S(2))
            bg_ = self._btn(g, "Go to", goer, size=9, padx=10, pady=3)
            bg_.grid(row=row, column=4, sticky="e", padx=(S(4), 0))
            if row == 0:
                self.btn_set_start, self.btn_go_start, self.lbl_start, self.lbl_start_rel = bs, bg_, val, rel
            else:
                self.btn_set_end, self.btn_go_end, self.lbl_end, self.lbl_end_rel = bs, bg_, val, rel
        self.track = tk.Canvas(b, height=S(62), bg=PANEL, highlightthickness=0)
        self.track.pack(fill="x", pady=(S(8), 0))
        self.track.bind("<Configure>", lambda e: self._draw_track())
        # sharpness against focus position, collected while focusing: where it lifts off ≈ Start and End
        sharp_wrap = tk.Frame(b, bg=PANEL)
        sharp_wrap.pack(fill="x")
        self.sharp = SharpnessGraph(sharp_wrap, self, S(120))
        if self.graphs_on:
            self.sharp.pack(fill="x", pady=(S(8), 0))

        self._section(parent, 3, "Shots")
        f = self._body(parent)
        f.columnconfigure(2, weight=1)
        rows = (("Step size", "num_step", NumberField(f, self.s.get("photo_step", 20), 1, 5000, 1,
                                                       on_change=lambda v: self._field_changed("step")),
                 "steps between shots"),
                ("Shots", "num_shots", NumberField(f, self.s.get("photo_shots", 20), 1, 999, 1,
                                                   on_change=lambda v: self._field_changed("shots")), ""),
                ("Pause", "num_settle", NumberField(f, self.s.get("photo_settle", 0.5), 0, 30, 0.1, decimals=1,
                                                    on_change=lambda v: self._field_changed(None)),
                 "seconds after each focus move"))
        for i, (title, attr, field, unit) in enumerate(rows):
            self._label(f, title, width=9).grid(row=i, column=0, sticky="w", pady=S(3))
            field.grid(row=i, column=1, sticky="w")
            self._label(f, unit, fg=DIM, font=("Segoe UI", 9)).grid(row=i, column=2, sticky="w", padx=S(8))
            setattr(self, attr, field)
        # the camera's own exposure delay (menu d5): the shutter waits after it starts moving, so the
        # vibration it causes dies down before the exposure
        i = len(rows)
        self._label(f, "Delay", width=9).grid(row=i, column=0, sticky="w", pady=S(3))
        v = tk.StringVar(value="")
        om = _dark_menu(f, v, [""], lambda label: self._exp_chosen("delay", label))
        om.configure(font=("Segoe UI", 10), width=5, pady=S(2))
        om["menu"].configure(font=("Segoe UI", 10))
        om.grid(row=i, column=1, sticky="w")
        self.exp_vars["delay"], self.exp_menus["delay"] = v, om
        self._label(f, "lets shutter vibration die down", fg=DIM, font=("Segoe UI", 9)).grid(
            row=i, column=2, sticky="w", padx=S(8))
        box = tk.Frame(parent, bg="#383838")
        box.pack(fill="x", padx=S(16), pady=(S(8), 0))
        self.lbl_summary = tk.Label(box, text="", bg="#383838", fg=TEXT, font=("Segoe UI", 10), anchor="w",
                                    justify="left", wraplength=S(330))
        self.lbl_summary.pack(fill="x", padx=S(10), pady=S(8))

    def _build_save(self, parent):
        S = self.S
        self._section(parent, None, "Save")
        b = self._body(parent)
        r = tk.Frame(b, bg=PANEL)
        r.pack(fill="x")
        self._label(r, "Save to", width=8).pack(side="left")
        tgt = self.s.get("photo_target", "pc")
        self.var_target = tk.StringVar(value=next((l for l, k in TARGETS if k == tgt), TARGETS[0][0]))
        self.om_target = _dark_menu(r, self.var_target, [l for l, _ in TARGETS], self._target_changed)
        self.om_target.configure(font=("Segoe UI", 10), pady=S(3))
        self.om_target["menu"].configure(font=("Segoe UI", 10))
        self.om_target.pack(side="left", fill="x", expand=True)
        r = tk.Frame(b, bg=PANEL)
        r.pack(fill="x", pady=(S(6), 0))
        self._label(r, "Folder", width=8).pack(side="left")
        self.btn_folder = self._btn(r, "Change…", self.choose_folder, size=9, padx=10, pady=2)
        self.btn_folder.pack(side="right")
        self.lbl_folder = self._label(r, "")
        self.lbl_folder.pack(side="left", fill="x", expand=True)
        self.lbl_next = self._label(b, "", fg=DIM, font=("Segoe UI", 9), justify="left")
        self.lbl_next.pack(fill="x", pady=(S(4), 0))
        self._show_folder()

    def _build_actions(self, parent):
        S = self.S
        act = tk.Frame(parent, bg=PANEL)
        act.pack(side="bottom", fill="x")
        tk.Frame(act, bg=SEP, height=1).pack(fill="x")
        self.prog = tk.Canvas(act, height=S(6), bg=TRACK, highlightthickness=0)
        self.prog.pack(fill="x", padx=S(16), pady=(S(14), S(4)))
        self.prog_bar = self.prog.create_rectangle(0, 0, 0, S(6), fill=ACCENT, outline="")
        self.lbl_prog = tk.Label(act, text="", bg=PANEL, fg=DIM, font=("Segoe UI", 10), anchor="w")
        self.lbl_prog.pack(fill="x", padx=S(16))
        self.btn_preview = self._btn(act, "Preview stack from live view", self.preview_stack, size=10, pady=4)
        self.btn_preview.pack(fill="x", padx=S(16), pady=(S(8), 0))
        self.btn_stack = self._btn(act, "Start focus stack", self.start_or_stop, accent=True, size=12, pady=9,
                                   bold=True)
        self.btn_stack.pack(fill="x", padx=S(16), pady=(S(8), S(8)))
        r = tk.Frame(act, bg=PANEL)
        r.pack(fill="x", padx=S(16), pady=(0, S(14)))
        for c in range(4):
            r.columnconfigure(c, weight=1)
        self.btn_photo = self._btn(r, "Take one photo", self.take_photo, size=9, padx=4)
        self.btn_photo.grid(row=0, column=0, sticky="ew", padx=(0, S(2)))
        self.btn_open = self._btn(r, "Open folder", self.open_folder, size=9, padx=4)
        self.btn_open.grid(row=0, column=1, sticky="ew", padx=S(2))
        self.btn_edit = self._btn(r, "Open in Edit", self.edit_last, size=9, padx=4)
        self.btn_edit.grid(row=0, column=2, sticky="ew", padx=S(2))
        self.btn_stackit = self._btn(r, "Stack", self.stack_last, size=9, padx=4)
        self.btn_stackit.grid(row=0, column=3, sticky="ew", padx=(S(2), 0))

    # ------------------------------------------------------------------ tab life
    def on_show(self):
        self.shown = True
        if self.worker is None or not self.worker.is_alive():
            self.worker = C.CameraWorker(lambda kind, payload: self.q.put((kind, payload)))
            self.worker.view_size = self._view_size()
            self._push_aids()
            self.worker.start()
        self.worker.active = True
        self._show_folder()
        self.focus_set()

    def on_hide(self):
        self.shown = False
        if self.worker is not None:
            self.worker.active = False

    def busy(self):
        return self.stacking or self.shooting or self.previewing

    def shutdown(self):
        if self.worker is not None:
            self.worker.stop()
            self.worker.join(timeout=4)
        self._save_fields()

    # ------------------------------------------------------------------ messages from the camera
    def _poll(self):
        try:
            for _ in range(100):
                kind, payload = self.q.get_nowait()
                self._handle(kind, payload)
        except queue.Empty:
            pass
        w = self.worker
        if w is not None:
            with w.frame_lock:
                fr, w.frame = w.frame, None
                st, w.stats = getattr(w, "stats", None), None
            if st is not None and self.connected and self.graphs_on:
                self._show_graphs(st)
            if fr is not None and self.connected and self.preview is None and not self.shot_view:
                self._show_frame(*fr)
        self.after(30 if self.shown else 250, self._poll)

    def _handle(self, kind, p):
        if kind == "connected":
            self.connected = True
            self.model = p["model"]
            self.lbl_cam.configure(text=f"{self.model} connected")
            self._draw_dot(GOOD)
            self.center_text = "Starting live view…"
            if p.get("other_apps"):
                apps = ", ".join(p["other_apps"])
                self._message(f"{apps} {'is' if len(p['other_apps']) == 1 else 'are'} also running and may keep "
                              "the camera busy.", "If you get “busy” errors, close it and click Reconnect.", WARN)
            else:
                self._message(f"Connected to the {self.model}.", None, TEXT)
            # The position counter restarts at 0 on every connection, so old Start/End would point elsewhere.
            self.pos = 0
            self.sharp.reset()               # positions are counted afresh
            if self.start_pos is not None or self.end_pos is not None:
                self.start_pos = self.end_pos = None
                self._message(f"Reconnected to the {self.model}. Start and End were cleared because the lens "
                              "position is counted afresh after a reconnect.", "Set them again.", WARN)
            self._recompute()
            self._show_frame_off()
        elif kind in ("absent", "disconnected"):
            was = self.connected
            self.previewing = False
            self.close_preview()
            self.connected = self.lv_on = False
            self.status = {}
            self._show_status()
            text, hint = p
            self.lbl_cam.configure(text="No camera" if "No camera" in text else "Not connected")
            self._draw_dot(BAD if was or "No camera" not in text else DIM)
            self.center_text = text + ("\n\n" + hint if hint else "")
            self._show_frame_off()
            if kind == "disconnected" or was:
                self._message(text, hint, TEXT if text.startswith("Reconnecting") else BAD)
            self.focus_in_flight, self.pending_focus = False, 0
            self.af_running, self.focus_jobs = False, 0
        elif kind == "status":
            self.status.update(p)
            if "lv" in p:
                self.lv_on = p["lv"]
            self._show_status()
        elif kind == "pos":
            self.pos = p[0]
            self.focus_in_flight = False
            was, self.pos_uncertain = getattr(self, "pos_uncertain", False), len(p) > 1 and bool(p[1])
            if self.pos_uncertain and not was and not self.stacking \
                    and (self.start_pos is not None or self.end_pos is not None):
                self._message("The lens reached the end of its focus range, so Start and End may be off.",
                              "Check them and set them again if needed.", WARN)
            self._show_pos()
            self._flush_focus()
        elif kind == "lv":
            self.lv_on = p
            if not p:
                self.center_text = ("Live view is off.\nClick “Live view” to turn it on."
                                    if self.worker is not None and not self.worker.want_lv else "Starting live view…")
                self._show_frame_off()
        elif kind == "error":
            text, hint = p
            if self.connected and not self.lv_on:
                self.center_text = text + ("\n\n" + hint if hint else "")
                self._show_frame_off()
            self._message(text, hint, BAD)
        elif kind == "info":
            self._message(p[0], p[1], TEXT)
        elif kind == "af_done":
            self.af_running = False
            self.sharp.reset()               # autofocus restarts the position counter at 0
            had = self.start_pos is not None or self.end_pos is not None
            self.start_pos = self.end_pos = None
            self._recompute()
            self._message("Autofocus done. The position counter starts from 0 here"
                          + (", so Start and End were cleared." if had else "."), None, TEXT)
        elif kind == "focus_done":
            self.focus_jobs = max(0, self.focus_jobs - 1)
            if self.focus_jobs == 0:                # else a newer click's search is still to come
                was, self.af_running = self.af_running, False
                if not (self.stacking or self.shooting or self.previewing):
                    if p["cancelled"]:
                        if was:
                            self._message("Focusing stopped.", None, TEXT)
                    elif p["found"]:
                        self._message(f"Focused in {p['seconds']:.1f} s.", None, TEXT)
                    elif p.get("gave_up"):
                        self._message("Nothing in the box came sharp near this focus, so the focus went back "
                                      "where it was.", "Click something with clear detail, or bring it closer to "
                                      "focus with the wheel first.", WARN)
                        self.af_flash = True
                        self.after(1500, self._end_af_flash)
                    else:
                        self._message("This is the sharpest point found so far: time ran out while it was still "
                                      "getting sharper.", "Click again to keep looking.", WARN)
                self._draw_af()
        elif kind == "photo_done":
            self.shooting = False
            if p["ok"]:
                if p["saved"]:
                    self.last_saved, self.last_folder = p["saved"], p["folder"]
                    names = ", ".join(Path(x).name for x in p["saved"])
                    self._message(f"Saved {names} in {p['folder']}.", "V or Esc: back to live view.", TEXT)
                else:
                    self._message("Photo saved on the camera's memory card.",
                                  "V or Esc: back to live view." if p.get("data") else None, TEXT)
                self._show_folder()
                # show it for review: the saved NEF, or the copy read from the card into memory
                raw = [x for x in p["saved"] if Path(x).suffix.lower() in R.RAW_EXTS] or p["saved"]
                self.shot_frames, self.shot_index = [], 0
                if raw:
                    self._load_shot(raw[0], show=True)
                elif p.get("data"):
                    self._load_shot(p["data"][1], p["data"][0], show=True)
        elif kind == "stack":
            self._stack_message(p)
        elif kind == "preview":
            self._preview_message(p)
        elif kind == "shot":
            self._shot_loaded(*p)
        elif kind == "shot_peak":
            gen, level, mask = p
            self._shot_peak_job = None
            if gen == self._shot_gen:
                self._shot_peak = (level, mask)
                if self.shot_view and self.aids["peaking"]:
                    self._show_shot()
        self._update_controls()

    def _stack_message(self, p):
        st = p["state"]
        if st == "start":
            self.stacking = True
            self.stack_info = dict(name=p["name"], total=p["total"], done=0)
            self._progress(0, p["total"], "Starting…")
        elif st == "moving":
            self._progress(0, p["total"], "Moving to Start…")
        elif st == "shot":
            self.stack_info.update(done=p["done"])
            self._progress(p["done"], p["total"],
                           f"Shot {p['done']} of {p['total']}"
                           + (f"  ·  about {_fmt_secs(p['left'])} left" if p["done"] < p["total"] else ""))
        elif st == "end":
            self.stacking = False
            self.stack_info = {}
            done, total = p["done"], p["total"]
            where = (f"in {p['folder']}" if p["folder"] else
                     "on the memory card" if p["target"] == "card" else "")
            if p["saved"]:
                self.last_saved, self.last_folder = p["saved"], p["folder"]
                # "Last shot" gets the stack's last frame; ← → flip through the others
                frames = sorted(x for x in p["saved"] if Path(x).suffix.lower() in R.RAW_EXTS) or sorted(p["saved"])
                self.shot_frames, self.shot_index = frames, len(frames) - 1
                self._load_shot(frames[-1])
            took = _fmt_secs(p["seconds"])
            self._alert(ok=not p["problem"] and not p["cancelled"])
            if p["problem"]:
                self._message(p["problem"][0], p["problem"][1], BAD)
                self._progress(done, total, f"Stopped: {done} of {total} shots {where}".strip())
            elif p["cancelled"]:
                self._message(f"Stack stopped after {done} of {total} shots.", None, WARN)
                self._progress(done, total, f"Stopped: {done} of {total} shots {where}".strip())
            else:
                self._message(f"{p['name']} done: {done} shots in {took}" + (f", {where}." if where else "."),
                              None, GOOD)
                self._progress(done, total, f"Done: {done} shots in {took}")
            self._show_folder()
        self._show_badge()

    # ------------------------------------------------------------------ stack preview from live view
    def preview_stack(self):
        """Sweep the focus from Start to End taking a live view frame at each step, and show them fused into
        one picture: a quick look at what the stack will cover before shooting it.  Again: stop."""
        if self.previewing:
            self.worker.cancel.set()
            self._update_controls()
            return
        if not self._ready() or self.start_pos is None or self.end_pos is None or self.start_pos == self.end_pos:
            return
        self.num_step._commit()
        self.num_shots._commit()
        positions = C.preview_positions(self.start_pos, self.end_pos, self._plan().step)
        self.show_live()
        self.close_preview()
        self.previewing = True
        self._message("Previewing the stack: sweeping the focus from Start to End…", None, TEXT)
        self._progress(0, len(positions), "Preview: sweeping the focus…")
        self.worker.submit("preview", positions)
        self._update_controls()

    def _preview_message(self, p):
        st = p["state"]
        if st == "start":
            self.previewing = True
        elif st == "frame":
            self._progress(p["done"], p["total"], f"Preview: frame {p['done']} of {p['total']}")
        elif st == "end":
            self.previewing = False
            if p["problem"]:
                self._message(p["problem"][0], p["problem"][1], BAD)
                self._progress(0, 1, "Preview stopped")
            elif p.get("fused") is None:
                self._message("Preview stopped.", None, WARN)
                self._progress(0, 1, "Preview stopped")
            else:
                self.preview, self.preview_depth = p, False
                self.btn_depth.set_active(False)
                self._show_preview()
                n = p["frames"]
                first, last = p["ends"]
                near_first = self.start_pos is not None and self.end_pos is not None and self.start_pos < self.end_pos
                hint = []
                if p.get("in_focus", 1) < 0.03:
                    hint.append("almost nothing came into focus between Start and End")
                elif first > 0.12:
                    hint.append(f"much is sharpest at Start: the subject may go on {'nearer' if near_first else 'farther'}")
                if last > 0.12 and p.get("in_focus", 1) >= 0.03:
                    hint.append(f"much is sharpest at End: the subject may go on {'farther' if near_first else 'nearer'}")
                self._message(f"Stack preview: {n} live view frames fused ({p['sweep']:.1f} s sweep). "
                              "D: depth map.  Click the picture or Esc: back to live view.",
                              ("Check the range: " + "; ".join(hint) + ".") if hint else None,
                              WARN if hint else TEXT)
                self._progress(n, n, f"Preview ready: {n} frames in {p['seconds']:.1f} s")

    def _show_preview(self):
        p = self.preview
        im = p["depth"] if self.preview_depth else p["fused"]
        cw, ch = self.view.winfo_width(), self.view.winfo_height()
        s = min(cw / im.width, ch / im.height)
        if s <= 0:
            return
        self._show_frame(im.resize((max(1, int(im.width * s)), max(1, int(im.height * s))), Image.BICUBIC), None)
        S = self.S
        text = ("Depth map   blue: Start   →   red: End   ·   grey: no detail" if self.preview_depth else
                f"Stack preview   {p['frames']} frames, not aligned")
        self.view.itemconfigure(self.badge, text=text, state="normal")
        self.view.coords(self.badge, S(16), S(12))
        x0, y0, x1, y1 = self.view.bbox(self.badge)
        self.view.coords(self.badge_bg, x0 - S(8), y0 - S(4), x1 + S(8), y1 + S(4))
        self.view.itemconfigure(self.badge_bg, state="normal")
        self.view.coords(self.preview_win, cw - S(10), S(8))
        self.view.itemconfigure(self.preview_win, state="normal")
        for item in (self.badge_bg, self.badge):
            self.view.tag_raise(item)

    def close_preview(self):
        if self.preview is None:
            return
        self.preview = None
        self.view.itemconfigure(self.preview_win, state="hidden")
        self.view.itemconfigure(self.badge, state="hidden")
        self.view.itemconfigure(self.badge_bg, state="hidden")
        if not self.lv_on:
            self._show_frame_off()
        self._update_controls()

    def toggle_preview_depth(self):
        if self.preview is not None:
            self.preview_depth = not self.preview_depth
            self.btn_depth.set_active(self.preview_depth)
            self._show_preview()

    # ------------------------------------------------------------------ last shot
    # "Last shot" (V) shows the photo just taken instead of live view, to check a test shot: the camera's
    # own full-size JPEG preview fitted to the view (click: 100% there; drag: move around), with the
    # Peaking / Clipping / Grid aids drawn on it (Clipping from the raw sensor values), and on the left its
    # histogram, settings and how much raw headroom was left.  Loading runs off the Tk thread.
    def _load_shot(self, src, name=None, show=False, keep_zoom=False):
        """Read a shot (a path, or the file's bytes and its name) in the background; then _shot_loaded."""
        self._shot_gen += 1
        job = (self._shot_gen, src, name, show, keep_zoom)
        if self._shot_loading:
            self._shot_next = job                  # one load at a time; only the newest waiting one runs
        else:
            self._start_shot_load(job)

    def _start_shot_load(self, job):
        self._shot_loading = True

        def run():
            gen, src, name, show, keep = job
            try:
                sh, err = R.load_shot(src, name), None
            except Exception as e:
                C.get_logger().exception("reading the last shot")
                sh, err = None, f"{type(e).__name__}: {e}"
            self.q.put(("shot", (gen, sh, err, show, keep)))
        threading.Thread(target=run, daemon=True, name="affinitea-shot").start()

    def _shot_loaded(self, gen, sh, err, show, keep):
        self._shot_loading = False
        nxt, self._shot_next = self._shot_next, None
        if nxt is not None:
            self._start_shot_load(nxt)
        if gen != self._shot_gen:                  # a newer shot is on its way
            return
        if sh is None:
            self._message("Couldn't show the last shot.", err, BAD)
            return
        self.shot, self._shot_fit, self._shot_peak = sh, None, None
        if not keep:
            self.shot_zoom = None
        if show and self._t_photo is not None:
            C.get_logger().info("last shot %s shown %.1f s after the click (read in %.2f s)", sh["name"],
                                time.monotonic() - self._t_photo, sh["seconds"])
            self._t_photo = None
        if (show or self.shot_view) and not (self.stacking or self.previewing):
            self.show_shot_view()

    def toggle_shot_view(self):
        if self.shot_view:
            self.show_live()
        elif self.shot is not None and not (self.stacking or self.previewing):
            self.show_shot_view()

    def show_shot_view(self):
        if self.shot is None:
            return
        self.close_preview()
        self.shot_view = True
        self.view.configure(cursor="")
        self.lbl_hint.configure(text=SHOT_HINT)
        self.shot_box.pack(fill="x")
        self._show_shot_info()
        self._show_shot()
        self._show_status()                        # (greys the live view zoom)

    def show_live(self):
        """Back from the last shot to live view."""
        if not self.shot_view:
            return
        self.shot_view = False
        self._shot_drag = None
        self.view.configure(cursor="crosshair")
        self.lbl_hint.configure(text=LV_HINT)
        self.shot_box.pack_forget()
        self._show_badge()                         # hides the shot's caption
        self.histo.set(None)                       # until the next live view frame
        self.lbl_hist.configure(text="Live view picture", fg=DIM)
        tip = "  V or Esc: back to live view."
        if self.msg.cget("text").endswith(tip):        # that tip is done with
            self.msg.configure(text=self.msg.cget("text")[:-len(tip)])
        if not (self.connected and self.lv_on):
            self._show_frame_off()
        self._show_status()

    def shot_step(self, d):
        """← →: the previous / next frame of the last stack, at the same place and zoom."""
        n = len(self.shot_frames)
        i = min(max(self.shot_index + d, 0), n - 1) if n else 0
        if n > 1 and i != self.shot_index:
            self.shot_index = i
            self.lbl_shot_more.configure(text=f"Loading frame {i + 1} of {n}…")
            self._load_shot(self.shot_frames[i], keep_zoom=True)

    def _show_shot_info(self):
        """The left panel while the shot is shown: its histogram, settings and raw exposure."""
        sh = self.shot
        st, rx = sh["settings"], sh["raw"]
        self.histo.set(sh["hist"])
        pct = lambda v: "0%" if v <= 0 else R._pct(v)
        if rx is not None:
            cl = rx["clipped"]
            blown = "raw blown " + "  ".join(f"{c} {pct(cl.get(c, 0))}" for c in "RGB")
            warn = max(cl.values()) > R.CLIP_NOTE
        else:
            blown, warn = f"blown {pct(sh['blown'])}", sh["blown"] > 0.005
        self.lbl_hist.configure(text=f"Last shot  ·  {blown}  ·  black {pct(sh['black'])}", fg=WARN if warn else DIM)
        self.lbl_shot_name.configure(text=f"{sh['name']}   {sh['taken']:%H:%M:%S}")
        self.lbl_shot_exp.configure(text="     ".join(x for x in (st["shutter"], st["aperture"], st["iso"]) if x)
                                    or "–")
        wb = sh["wb"] or "–"
        if sh["kelvin"]:
            wb += f"   ·   about {sh['kelvin']} K"
        self.lbl_shot_wb.configure(text="White balance:  " + wb)
        hint, bad = R.exposure_hint(rx)
        self.lbl_shot_raw.configure(text=hint, fg=WARN if bad else TEXT)
        more = []
        if len(self.shot_frames) > 1:
            more.append(f"Frame {self.shot_index + 1} of {len(self.shot_frames)} of the stack:  ← →  other frames.")
        if sh["path"] is None:
            more.append("Read from the memory card; not saved on this PC.")
        self.lbl_shot_more.configure(text="\n".join(more))

    def _show_shot(self):
        """Draw the shot in the view: fitted, or a 100% crop around shot_zoom, with the chosen aids."""
        sh = self.shot
        cw, ch = self.view.winfo_width(), self.view.winfo_height()
        if sh is None or cw < 20 or ch < 20:
            return
        self._shot_redraw_due = False
        im = sh["image"]
        W, H = im.size
        if self.shot_zoom is None:
            s = min(cw / W, ch / H, 1.0)
            size = (max(1, int(W * s)), max(1, int(H * s)))
            if self._shot_fit is None or self._shot_fit[0] != size:
                k = max(1, int(W / size[0] / 2))          # box-filter most of the way down, then smooth
                base = im.reduce(k) if k > 1 else im
                self._shot_fit = (size, base.resize(size, Image.BILINEAR) if base.size != size else base.copy())
            out = self._shot_fit[1].copy()
            box = (0, 0, W, H)
        else:
            w, h = min(cw, W), min(ch, H)
            cx, cy = self.shot_zoom
            x0 = int(round(min(max(cx - w / 2, 0), W - w)))
            y0 = int(round(min(max(cy - h / 2, 0), H - h)))
            self.shot_zoom = (x0 + w / 2, y0 + h / 2)
            box = (x0, y0, x0 + w, y0 + h)
            out = im.crop(box)
        if self.aids["clipping"]:
            if sh["mask"] is not None:
                out = self._paint_part(out, sh["mask"], box, W, H, (0, 0, 0), True)
            elif sh["raw"] is None:                 # a JPEG only: its own blown pixels
                cm = C.clipping_mask(np.asarray(out))
                if cm.any():
                    out = C._paint(out, cm, (0, 0, 0), stripes=True)
        if self.aids["peaking"]:
            pk = self._shot_peak
            if pk is not None and pk[0] == self.peak_level:
                out = self._paint_part(out, pk[1], box, W, H, C.PEAK_COLOR, False)
            else:
                self._start_shot_peak()
        if self.aids["grid"] and self.shot_zoom is None:
            from PIL import ImageDraw
            d = ImageDraw.Draw(out)
            w, h = out.size
            for i in (1, 2):
                d.line([(w * i // 3, 0), (w * i // 3, h)], fill=(200, 200, 200))
                d.line([(0, h * i // 3), (w, h * i // 3)], fill=(200, 200, 200))
        self._show_frame(out, None)
        text = "Last shot   " + sh["name"]
        if len(self.shot_frames) > 1:
            text += f"   ·   frame {self.shot_index + 1} / {len(self.shot_frames)}"
        text += "   ·   100%" if self.shot_zoom is not None else ""
        S = self.S
        self.view.itemconfigure(self.badge, text=text, state="normal")
        self.view.coords(self.badge, S(16), S(12))
        x0, y0, x1, y1 = self.view.bbox(self.badge)
        self.view.coords(self.badge_bg, x0 - S(8), y0 - S(4), x1 + S(8), y1 + S(4))
        self.view.itemconfigure(self.badge_bg, state="normal")
        self.view.tag_raise(self.badge_bg)
        self.view.tag_raise(self.badge)

    @staticmethod
    def _paint_part(out, m, box, W, H, color, stripes):
        """Paint the part of mask m (covering the whole W×H picture, at any size) that falls in `box`
        onto `out`, the picture's box scaled to out's size."""
        mh, mw = m.shape
        sy, sx = mh / H, mw / W
        y0, x0 = int(box[1] * sy), int(box[0] * sx)
        sub = m[y0:max(y0 + 1, math.ceil(box[3] * sy)), x0:max(x0 + 1, math.ceil(box[2] * sx))]
        k = int(sub.shape[1] / out.width)
        if k > 1:
            sub = R.block_any(sub, k)
        if sub.any():
            out = C._paint(out, np.ascontiguousarray(sub), color, stripes)
        return out

    def _start_shot_peak(self):
        """Focus peaking on the full-size shot takes a moment: worked out in the background."""
        sh, level, gen = self.shot, self.peak_level, self._shot_gen
        if getattr(self, "_shot_peak_job", None) == (gen, level):
            return
        self._shot_peak_job = (gen, level)

        def run():
            try:
                m = C.peaking_mask(np.asarray(sh["image"].convert("L")), level)
            except Exception:
                C.get_logger().exception("focus peaking on the last shot")
                return
            self.q.put(("shot_peak", (gen, level, m)))
        threading.Thread(target=run, daemon=True, name="affinitea-peak").start()

    def _shot_drag_to(self, e):
        d = self._shot_drag
        if not self.shot_view or d is None:
            return
        x0, y0, z, moved = d
        if not moved and abs(e.x - x0) + abs(e.y - y0) < self.S(4):
            return
        self._shot_drag = (x0, y0, z, True)
        if z is None:                               # nothing to move in the whole-picture view
            return
        self.shot_zoom = (z[0] - (e.x - x0), z[1] - (e.y - y0))
        if not getattr(self, "_shot_redraw_due", False):
            self._shot_redraw_due = True
            self.after(15, self._show_shot)

    def _shot_release(self, e):
        d, self._shot_drag = self._shot_drag, None
        if not self.shot_view or d is None or d[3]:
            return
        if self.shot_zoom is None:                  # click: 100% with the clicked point under the mouse
            if self.img_box is None:
                return
            bx, by, bw, bh = self.img_box
            W, H = self.shot["image"].size
            ix, iy = (e.x - bx) / bw * W, (e.y - by) / bh * H
            if not (0 <= ix < W and 0 <= iy < H):
                return
            self.shot_zoom = (ix - (e.x - self.view.winfo_width() / 2), iy - (e.y - self.view.winfo_height() / 2))
            self.view.configure(cursor="fleur")
        else:
            self.shot_zoom = None
            self.view.configure(cursor="")
        self._show_shot()

    # ------------------------------------------------------------------ display
    def _draw_dot(self, col):
        S = self.S
        self.dot.delete("all")
        self.dot.create_oval(S(2), S(2), S(10), S(10), fill=col, outline="")

    def _message(self, text, hint=None, col=TEXT):
        self.msg.configure(text=text + ("  " + hint if hint else ""), fg=col)

    def _progress(self, done, total, text):
        w = self.prog.winfo_width()
        self.prog.coords(self.prog_bar, 0, 0, w * done / total if total else 0, self.S(6))
        self.lbl_prog.configure(text=text)

    def _show_badge(self):
        if self.stacking and self.stack_info:
            i = self.stack_info
            self.view.itemconfigure(self.badge, text=f"{i['name']}   {i['done']} / {i['total']}", state="normal")
            self.view.coords(self.badge, self.S(16), self.S(12))
            x0, y0, x1, y1 = self.view.bbox(self.badge)
            self.view.coords(self.badge_bg, x0 - self.S(8), y0 - self.S(4), x1 + self.S(8), y1 + self.S(4))
            self.view.itemconfigure(self.badge_bg, state="normal")
            self.view.tag_raise(self.badge_bg)
            self.view.tag_raise(self.badge)
        else:
            self.view.itemconfigure(self.badge, state="hidden")
            self.view.itemconfigure(self.badge_bg, state="hidden")

    def _show_status(self):
        st = self.status
        prog = C.PROGRAMS.get(st.get(C.P_PROGRAM), "")
        self.lbl_mode.configure(text=prog or "–")
        edit = {kind: (code, cur, values) for kind, code, cur, values in st.get("edit", [])}
        for kind, om in self.exp_menus.items():
            var = self.exp_vars[kind]
            if kind not in edit:
                var.set("")
                self._exp_labels[kind] = []
                continue
            code, cur, values = edit[kind]
            values = values or [cur]
            labels, seen = [], set()
            for v in values:
                lb = C.fmt_value(code, v)
                if lb not in seen:
                    seen.add(lb)
                    labels.append(lb)
            if self._exp_labels.get(kind) != labels:
                self._exp_labels[kind] = labels
                _set_menu(om, var, labels, lambda label, kind=kind: self._exp_chosen(kind, label))
            self._exp_values[kind] = (code, {C.fmt_value(code, v): v for v in values})
            var.set(C.fmt_value(code, cur))
        if "kelvin" in edit:
            code, cur, values = edit["kelvin"]
            self._kelvin_values = values or [cur]
            self.num_kelvin.lo, self.num_kelvin.hi = min(self._kelvin_values), max(self._kelvin_values)
            if self.focus_get() is not self.num_kelvin.entry:
                self.num_kelvin.set(cur)
        else:
            self._kelvin_values = []
        extra = []
        if C.P_QUALITY in st:
            extra.append(C.QUALITY.get(st[C.P_QUALITY], ""))
        if C.P_FOCUS_MODE in st:
            fm = C.FOCUS_MODES.get(st[C.P_FOCUS_MODE], "AF")
            extra.append(fm)
        if C.P_BATTERY in st:
            extra.append(f"Battery {st[C.P_BATTERY]}%")
        self.lbl_extra.configure(text="  ·  ".join(x for x in extra if x),
                                 fg=WARN if st.get(C.P_BATTERY, 100) <= 15 or st.get(C.P_FOCUS_MODE) == 1 else DIM)
        for level, b in self.zoom_btns.items():
            b.set_active(self.lv_on and st.get(C.P_LV_ZOOM, 0) == level and not self.shot_view)
        shot = self._exposure_secs() + self._delay_secs()
        if shot != getattr(self, "_shot_secs", None):          # the time estimate depends on these
            self._shot_secs = shot
            self._recompute()
        self._update_controls()

    def _show_pos(self):
        self.lbl_pos.configure(text=_signed(self.pos))
        self._recompute()

    def _view_size(self):
        w, h = self.view.winfo_width(), self.view.winfo_height()
        return (w, h) if w > 50 and h > 50 else (960, 640)

    def _view_resized(self, e):
        if self.worker is not None:
            self.worker.view_size = (e.width, e.height)
        self.view.coords(self.center_item, e.width // 2, e.height // 2)
        self.view.itemconfigure(self.center_item, width=max(200, e.width - self.S(80)))
        if self.preview is not None:
            self._show_preview()
        elif self.shot_view:
            self._show_shot()

    def _show_frame(self, im, hdr):
        self.photo = ImageTk.PhotoImage(im)
        cw, ch = self.view.winfo_width(), self.view.winfo_height()
        x0, y0 = (cw - im.width) // 2, (ch - im.height) // 2
        self.view.coords(self.img_item, x0, y0)
        self.view.itemconfigure(self.img_item, image=self.photo, state="normal")
        self.view.itemconfigure(self.center_item, state="hidden")
        self.img_box = (x0, y0, im.width, im.height)
        self.hdr = hdr
        self._draw_af()

    def _show_frame_off(self):
        if self.shot_view:                         # the shot stays up whatever the camera does
            return
        self.view.itemconfigure(self.img_item, state="hidden")
        self.view.itemconfigure(self.af_item, state="hidden")
        self.view.itemconfigure(self.center_item, text=self.center_text, state="normal")
        self.img_box = self.hdr = None
        self.photo = None

    def _draw_af(self):
        h, box = self.hdr, self.img_box
        self.view.itemconfigure(self.af_text, state="hidden")
        if h is None or box is None:
            self.view.itemconfigure(self.af_item, state="hidden")
            return
        x0, y0, w, hgt = box
        dw, dh, dcx, dcy = h.display
        aw, ah, acx, acy = h.af
        sx, sy = w / dw, hgt / dh
        left, top = dcx - dw / 2, dcy - dh / 2
        rx0, ry0 = x0 + (acx - aw / 2 - left) * sx, y0 + (acy - ah / 2 - top) * sy
        rx1, ry1 = x0 + (acx + aw / 2 - left) * sx, y0 + (acy + ah / 2 - top) * sy
        rx0, ry0, rx1, ry1 = max(rx0, x0), max(ry0, y0), min(rx1, x0 + w), min(ry1, y0 + hgt)
        if rx1 - rx0 < 4 or ry1 - ry0 < 4:
            self.view.itemconfigure(self.af_item, state="hidden")
            return
        self.view.coords(self.af_item, rx0, ry0, rx1, ry1)
        # amber and dashed while click-to-focus searches, red for a moment when it found nothing
        col = AF_BUSY if self.af_running else AF_MISS if self.af_flash else AF_BOX
        self.view.itemconfigure(self.af_item, state="normal", outline=col, dash=(4, 3) if self.af_running else "")
        if self.af_running:
            self.view.coords(self.af_text, (rx0 + rx1) / 2, ry0 - self.S(3))
            self.view.itemconfigure(self.af_text, state="normal")
            self.view.tag_raise(self.af_text)

    def _draw_track(self):
        c = self.track
        c.delete("all")
        S = self.S
        w, h = c.winfo_width(), c.winfo_height()
        if w < 50:
            return
        # A read-only map of the range: a thin rail (nearer to the left, as in Focus above), the planned shots
        # in blue, Start and End as labelled colour marks, and the current focus as a thin "now" line.  The
        # scale fits whatever is shown, so it carries no handles: nothing here can be dragged.
        y = S(26)
        cap = ("Segoe UI", 7)
        c.create_text(S(2), h, text="◀ nearer", fill="#6e6e6e", anchor="sw", font=cap)
        c.create_text(w - S(2), h, text="farther ▶", fill="#6e6e6e", anchor="se", font=cap)
        plan = self._plan()
        if plan is None:
            c.create_line(S(8), y, w - S(8), y, fill="#444444", width=2)
            c.create_text(w // 2, y - S(14), text="Connect the camera to set a range", fill=DIM,
                          font=("Segoe UI", 8))
            return
        last = plan.start + plan.direction * plan.step * (plan.shots - 1)
        pts = [self.pos, plan.start, last] + [p for p in (self.start_pos, self.end_pos) if p is not None]
        lo, hi = min(pts), max(pts)
        pad = max(40, (hi - lo) * 0.12)
        lo, hi = lo - pad, hi + pad
        x = lambda v: S(10) + (v - lo) / (hi - lo) * (w - S(20))
        c.create_line(S(8), y, w - S(8), y, fill="#555555", width=2)
        if plan.shots > 1:
            c.create_rectangle(x(min(plan.start, last)), y - S(4), x(max(plan.start, last)), y + S(4),
                               fill="#2e4a6b", outline="")
            if plan.shots <= 150:
                for k in range(plan.shots):
                    v = x(plan.start + plan.direction * plan.step * k)
                    c.create_line(v, y - S(6), v, y + S(6), fill="#7fa7d6")
        if self.connected:
            px = x(self.pos)
            c.create_line(px, S(15), px, y + S(10), fill=BRIGHT, width=2)
            c.create_text(min(max(px, S(14)), w - S(14)), S(1), text="now", fill=BRIGHT, anchor="n",
                          font=("Segoe UI", 8))
        marks = [(x(v), col, lab) for v, col, lab in ((self.start_pos, START_COL, "Start"),
                                                      (self.end_pos, END_COL, "End")) if v is not None]
        close = len(marks) == 2 and abs(marks[0][0] - marks[1][0]) < S(44)
        for mx, col, lab in marks:
            c.create_line(mx, y - S(9), mx, y + S(9), fill=col, width=3)
            if close:                               # side by side, each label on its own side of its mark
                left = mx <= min(m[0] for m in marks)
                c.create_text(mx + (-S(2) if left else S(2)), y + S(10), text=lab, fill=col,
                              anchor="ne" if left else "nw", font=("Segoe UI Semibold", 8))
            else:
                c.create_text(min(max(mx, S(18)), w - S(18)), y + S(10), text=lab, fill=col, anchor="n",
                              font=("Segoe UI Semibold", 8))

    def _show_range(self):
        """The Start/End rows (value, and where it is from the current focus) and the what-next hint."""
        s, e = self.start_pos, self.end_pos
        for lbl, rel, v in ((self.lbl_start, self.lbl_start_rel, s), (self.lbl_end, self.lbl_end_rel, e)):
            lbl.configure(text="not set" if v is None else f"at {_signed(v)}", fg=DIM if v is None else BRIGHT)
            if v is None or not self.connected:
                rel.configure(text="")
            elif v == self.pos:
                rel.configure(text="focus is here", fg=GOOD)
            else:
                rel.configure(text=f"({abs(v - self.pos)} {'farther' if v > self.pos else 'nearer'})", fg=DIM)
        col = DIM
        if s is None and e is None:
            text = ("1. Focus on the nearest part you want sharp, then Start: Set here.\n"
                    "2. Focus on the farthest part, then End: Set here.")
        elif e is None:
            text = "Now focus on the farthest part you want sharp, then End: Set here."
        elif s is None:
            text = "Now focus on the nearest part you want sharp, then Start: Set here."
        elif s == e:
            text, col = "Start and End are at the same place. Move the focus and set End again.", WARN
        else:
            text = f"Range set: {abs(e - s)} steps deep. Set either end again to change it."
        self.lbl_range_hint.configure(text=text, fg=col)

    def _show_folder(self):
        root = self.s.get("photo_dir")
        txt = "Not chosen yet" if not root else root if len(root) <= 30 else "…" + root[-29:]
        self.lbl_folder.configure(text=txt, fg=TEXT if root else DIM)
        if self._target() == "card":
            self.lbl_next.configure(text="Photos stay on the camera's memory card.", fg=DIM)
        elif not root:
            self.lbl_next.configure(text="You'll be asked where to save the first time.", fg=DIM)
        else:
            day = C.day_folder(root)
            text = f"Next stack: {day.name}\\{C.next_name(day, 'Stack')}"
            if in_onedrive(root):
                self.lbl_next.configure(text=text + "\nThis folder is in OneDrive: every photo will be uploaded.",
                                        fg=WARN)
            else:
                self.lbl_next.configure(text=text, fg=DIM)

    # ------------------------------------------------------------------ stack settings
    def _target(self):
        return dict(TARGETS).get(self.var_target.get(), "pc")

    def _plan(self):
        if self.start_pos is None and self.end_pos is None and not self.connected:
            return None
        return C.plan_stack(self.pos, self.start_pos, self.end_pos, self.num_step.value, self.num_shots.value,
                            self.lock)

    def _field_changed(self, which):
        if which is not None and self.start_pos is not None and self.end_pos is not None:
            self.lock = which
        self._recompute()
        self._save_fields()

    def _recompute(self):
        both = self.start_pos is not None and self.end_pos is not None
        plan = C.plan_stack(self.pos, self.start_pos, self.end_pos, self.num_step.value, self.num_shots.value,
                            self.lock)
        if both:
            if self.lock == "shots":
                self.num_step.set(plan.step)
            else:
                self.num_shots.set(plan.shots)
        self.num_step.set_derived(both and self.lock == "shots")
        self.num_shots.set_derived(both and self.lock != "shots")
        self._show_range()
        span = plan.step * (plan.shots - 1)
        if both:
            text = f"{plan.shots} shots from Start to End, {plan.step} steps apart."
        else:
            frm = "Start" if self.start_pos is not None else "the current focus"
            way = "toward farther" if self.end_pos is None else "toward End"
            text = f"{plan.shots} shots from {frm} {way}, {plan.step} steps apart ({span} steps in all)."
        per = (self.num_settle.value + self._exposure_secs() + self._delay_secs() + 0.35
               + (0.8 if self._target() == "card" else 1.5))
        text += f"\nTakes about {_fmt_secs(per * plan.shots)}."
        self.lbl_summary.configure(text=text)
        self._draw_track()

    def _save_fields(self):
        self.s.update(photo_step=self.num_step.value, photo_shots=self.num_shots.value,
                      photo_settle=self.num_settle.value, photo_lock=self.lock,
                      photo_target=self._target())

    def _target_changed(self, value):
        self._save_fields()
        self.save_settings(self.s)
        self._show_folder()
        self._recompute()

    def choose_folder(self):
        d = filedialog.askdirectory(title="Where should photos and stacks be saved?",
                                    initialdir=self.s.get("photo_dir") or pictures_folder(), parent=self.root)
        if d:
            self.s["photo_dir"] = os.path.normpath(d)
            self.save_settings(self.s)
            self._show_folder()
        return bool(d)

    def _save_root(self):
        """The folder to save in; asks the first time.  None if the user cancelled."""
        if self._target() == "card":
            return self.s.get("photo_dir") or ""
        if not self.s.get("photo_dir") and not self.choose_folder():
            self._message("Choose a folder to save the photos in first.", None, TEXT)
            return None
        return self.s["photo_dir"]

    # ------------------------------------------------------------------ actions
    def _ready(self):
        return self.connected and self.worker is not None and not (self.stacking or self.shooting or self.af_running
                                                                   or self.previewing)

    def focus(self, steps):
        if not self._ready():
            return
        if self.focus_in_flight and abs(self.pending_focus) >= abs(steps):
            return                                  # one move queued is enough (held buttons, fast wheels)
        self.pending_focus += steps
        self._flush_focus()

    def _flush_focus(self):
        if self.pending_focus and not self.focus_in_flight and self._ready():
            self.worker.submit("focus", self.pending_focus)
            self.focus_in_flight = True
            self.pending_focus = 0

    def autofocus(self):
        """The Autofocus button: focus in the AF box, the same way as clicking the picture (the app's own
        autofocus, not the camera's, which would reset the position counter and lose Start and End)."""
        self._focus_at()

    def set_start(self):
        if self.connected and not self.stacking:
            self.start_pos = self.pos
            self._recompute()

    def set_end(self):
        if self.connected and not self.stacking:
            self.end_pos = self.pos
            self._recompute()

    def clear_points(self):
        if not self.stacking:
            self.start_pos = self.end_pos = None
            self._recompute()

    def go_to(self, which):
        v = self.start_pos if which == "start" else self.end_pos
        if v is not None and self._ready():
            self.focus_in_flight = True
            self.worker.submit("goto", v)

    def set_zoom(self, level):
        if self._ready() and self.lv_on:
            self.worker.submit("zoom", level)

    def toggle_lv(self):
        if self.shot_view:                         # showing the last shot: this just goes back to live view
            self.show_live()
            return
        if not self.connected or self.stacking:
            return
        self.worker.want_lv = not self.worker.want_lv
        self.worker._lv_retry_at = 0.0
        if not self.worker.want_lv:
            self.center_text = "Live view is off.\nClick “Live view” to turn it on."
        else:
            self.center_text = "Starting live view…"
        self._show_frame_off()
        self._update_controls()

    def _kelvin_changed(self, k):
        """A colour temperature was typed or stepped: snap it to what the camera allows, switch the
        white balance to Kelvin if needed, and send it."""
        if not self._kelvin_values or not self._ready():
            return
        k = min(self._kelvin_values, key=lambda v: abs(v - k))
        self.num_kelvin.set(k)
        wb = next((cur for kind, _, cur, _ in self.status.get("edit", []) if kind == "wb"), None)
        if wb != C.WB_KELVIN_MODE:
            self.worker.submit("set", C.P_WB, C.WB_KELVIN_MODE)
        self.worker.submit("set", C.P_WB_KELVIN, k)

    def _exp_chosen(self, kind, label):
        code, values = self._exp_values.get(kind, (None, {}))
        if label in values and self._ready():
            self.worker.submit("set", code, values[label])

    def _view_click(self, e):
        if self.shot_view:
            self._shot_drag = (e.x, e.y, self.shot_zoom, False)
            return
        if self.preview is not None:               # a click on a stack preview goes back to live view
            self.close_preview()
            return
        h, box = self.hdr, self.img_box
        if h is None or box is None or not (self._ready() or self.af_running):
            return
        x0, y0, w, hgt = box
        if not (x0 <= e.x < x0 + w and y0 <= e.y < y0 + hgt):
            return
        dw, dh, dcx, dcy = h.display
        sx = dcx - dw / 2 + (e.x - x0) / w * dw
        sy = dcy - dh / 2 + (e.y - y0) / hgt * dh
        sw, sh = h.sensor
        sx, sy = min(max(sx, 0), sw - 1), min(max(sy, 0), sh - 1)
        if e.state & 0x1:                          # Shift+click: only move the AF box
            if self._ready():
                self.worker.submit("af_point", sx, sy)
        else:
            self._focus_at(sx, sy)

    def _focus_at(self, sx=None, sy=None):
        """Click to focus: move the AF box to sensor point (sx, sy) (None: where it is) and focus there with
        the app's own contrast autofocus, which keeps the position counter, and so Start and End.  A click
        while it searches starts again at the new point."""
        w = self.worker
        if not (self._ready() or self.af_running):
            return
        w.cancel_focus()                           # stops a search still running
        self.focus_jobs += 1
        self.af_running, self.af_flash = True, False
        w.submit("focus_here", sx, sy, w.focus_gen)
        self._message("Focusing…", "Esc stops.", TEXT)
        self._draw_af()
        self._update_controls()

    def _end_af_flash(self):
        self.af_flash = False
        self._draw_af()

    def stop_focusing(self):
        if self.af_running and self.worker is not None:
            self.worker.cancel_focus()
            self.af_running = False
            self._draw_af()
            self._update_controls()

    def take_photo(self):
        if not self._ready():
            return
        root = self._save_root()
        if root is None or not self._ready():
            return
        self.shooting = True
        self._t_photo = time.monotonic()
        self._save_fields()
        self._message("Taking a photo…", None, TEXT)
        self.worker.submit("photo", self._target(), root)
        self._update_controls()

    def start_or_stop(self):
        if self.stacking:
            self.worker.cancel.set()
            self._message("Stopping after the current shot…", None, WARN)
            self.btn_stack.set_enabled(False)
            return
        self.stop_focusing()                        # starting a stack stops a click-to-focus search
        if not self._ready():
            return
        root = self._save_root()
        if root is None or not self._ready():
            return
        self.num_step._commit()
        self.num_shots._commit()
        self.num_settle._commit()
        plan = self._plan()
        if self._target() != "card" and not self._room_for(root, plan.shots):
            return
        self._save_fields()
        self.save_settings(self.s)
        self.show_live()
        self.close_preview()
        self.stacking = True
        self.stack_info = dict(name="", total=plan.shots, done=0)
        self._progress(0, plan.shots, "Starting…")
        self.worker.submit("stack", plan, float(self.num_settle.value), self._target(), root)
        self._update_controls()

    def _exposure_secs(self):
        edit = {kind: (code, cur) for kind, code, cur, _ in self.status.get("edit", [])}
        if "shutter" not in edit:
            return 0.0
        code, cur = edit["shutter"]
        if code == C.P_SHUTTER_EXACT:
            num, den = cur >> 16, cur & 0xFFFF
            return num / den if den and cur < 0xFFFFFFF0 else 0.0
        return C.shutter_seconds(cur)

    def _delay_secs(self):
        """The camera's exposure delay (0 when off or unknown)."""
        cur = next((cur for kind, _, cur, _ in self.status.get("edit", []) if kind == "delay"), None)
        return C.EXPOSURE_DELAYS.get(cur, 0)

    def _room_for(self, root, shots):
        """Check the save drive has space for the stack (about 30 MB per D750 NEF); ask if it doesn't."""
        need = shots * 32 * 1024 * 1024
        try:
            free = shutil.disk_usage(root if os.path.isdir(root) else os.path.splitdrive(root)[0] + os.sep).free
        except OSError:
            return True
        if free >= need * 1.2:
            return True
        from tkinter import messagebox
        return messagebox.askyesno(
            "Not much disk space",
            f"The stack needs about {need / 2**30:.1f} GB, but only {free / 2**30:.1f} GB is free on that drive.\n\n"
            "Start anyway?", icon="warning", parent=self.root)

    def _alert(self, ok=True):
        """A sound and a flashing taskbar button when a stack ends, for when you've stepped away."""
        try:
            import ctypes
            import winsound
            winsound.MessageBeep(winsound.MB_OK if ok else winsound.MB_ICONHAND)

            class FLASHWINFO(ctypes.Structure):
                _fields_ = [("cbSize", ctypes.c_uint), ("hwnd", ctypes.c_void_p), ("dwFlags", ctypes.c_uint),
                            ("uCount", ctypes.c_uint), ("dwTimeout", ctypes.c_uint)]
            hwnd = ctypes.windll.user32.GetParent(self.root.winfo_id()) or self.root.winfo_id()
            # FLASHW_ALL | FLASHW_TIMERNOFG: flash until the window comes to the front
            fi = FLASHWINFO(ctypes.sizeof(FLASHWINFO), hwnd, 3 | 12, 0, 0)
            ctypes.windll.user32.FlashWindowEx(ctypes.byref(fi))
        except Exception:
            pass

    def reconnect(self):
        if self.worker is None or self.stacking:
            return
        self.worker.want_lv = True
        self.worker.submit("reconnect")

    def open_log(self):
        try:
            C.LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
            if not C.LOG_FILE.exists():
                C.LOG_FILE.write_text("", "utf-8")
            os.startfile(str(C.LOG_FILE))
        except OSError as e:
            self._message(f"Couldn't open the log: {e}", str(C.LOG_FILE), BAD)

    def open_folder(self):
        if self.last_folder and Path(self.last_folder).exists():
            os.startfile(self.last_folder)

    def edit_last(self):
        if self.last_saved and self.open_in_editor is not None:
            self.open_in_editor([p for p in self.last_saved if Path(p).exists()])

    def _stack_files(self):
        """The last focus stack's raw files (for the Stack tab), or []."""
        fs = [p for p in self.last_saved if Path(p).suffix.lower() in R.RAW_EXTS]
        return sorted(fs) if len(fs) >= 2 else []

    def stack_last(self):
        fs = [p for p in self._stack_files() if Path(p).exists()]
        if len(fs) >= 2 and self.open_in_stacker is not None:
            self.open_in_stacker(fs)
        elif fs or self._stack_files():
            self._message("The stack's photos are no longer there.", None, WARN)

    def _update_controls(self):
        ready = self._ready()
        idle = not (self.stacking or self.shooting)
        for b in self.focus_btns:
            b.set_enabled(ready)
        for b in (self.btn_af, self.btn_set_start, self.btn_set_end):
            b.set_enabled(ready)
        self.btn_go_start.set_enabled(ready and self.start_pos is not None)
        self.btn_go_end.set_enabled(ready and self.end_pos is not None)
        self.btn_clear.set_enabled(idle and (self.start_pos is not None or self.end_pos is not None))
        for f in (self.num_step, self.num_shots, self.num_settle):
            f.set_enabled(not self.stacking)
        self.om_target.configure(state="normal" if idle else "disabled")
        self.btn_folder.set_enabled(idle)
        self.btn_photo.set_enabled(ready)
        self.btn_stack.configure(text="Stop" if self.stacking else "Start focus stack")
        if self.stacking:
            self.btn_stack.set_enabled(self.worker is not None and not self.worker.cancel.is_set())
        else:
            self.btn_stack.set_enabled(ready or (self.af_running and not (self.shooting or self.previewing)))
        self.btn_preview.configure(text="Stop preview" if self.previewing else "Preview stack from live view")
        if self.previewing:
            self.btn_preview.set_enabled(self.worker is not None and not self.worker.cancel.is_set())
        else:
            self.btn_preview.set_enabled(ready and self.lv_on and self.start_pos is not None
                                         and self.end_pos is not None and self.start_pos != self.end_pos)
        self.btn_lv.set_enabled((self.connected and not self.stacking) or self.shot_view)
        self.btn_lv.set_active(self.connected and self.worker is not None and self.worker.want_lv
                               and not self.shot_view)
        self.btn_shot.set_enabled(self.shot is not None and not (self.stacking or self.previewing))
        self.btn_shot.set_active(self.shot_view)
        for b in self.zoom_btns.values():
            b.set_enabled(ready and self.lv_on and not self.shot_view)
        for key, b in (("peaking", self.btn_peak), ("clipping", self.btn_clip), ("grid", self.btn_grid)):
            b.set_active(self.aids[key])
        self.btn_peak_lvl.set_enabled(self.aids["peaking"])
        self.btn_graphs.set_active(self.graphs_on)
        self.btn_reconnect.set_enabled(self.worker is not None and idle)
        prog = self.status.get(C.P_PROGRAM)
        can = {"shutter": prog in (1, 4), "aperture": prog in (1, 3), "iso": prog in (1, 2, 3, 4),
               "wb": prog in (1, 2, 3, 4), "delay": True}
        for kind, om in self.exp_menus.items():
            on = ready and can[kind] and len(self._exp_labels.get(kind, [])) > 1
            om.configure(state="normal" if on else "disabled")
        self.num_kelvin.set_enabled(ready and can["wb"] and len(self._kelvin_values) > 1)
        have = bool(self.last_saved) and self.last_folder is not None
        self.btn_open.set_enabled(have and idle)
        self.btn_edit.set_enabled(have and idle and self.open_in_editor is not None)
        self.btn_stackit.set_enabled(idle and self.open_in_stacker is not None and bool(self._stack_files()))

    # ------------------------------------------------------------------ keys and wheel
    def handle_key(self, e):
        if isinstance(e.widget, tk.Entry):
            return
        k = e.keysym
        if k in ("Left", "Right") and self.shot_view:      # flip through a stack's frames
            self.shot_step(-1 if k == "Left" else 1)
        elif k.lower() == "v" and not e.state & 0x4:
            self.toggle_shot_view()
        elif k in ("Left", "Right"):
            n = STEPS[2] if e.state & 0x4 else STEPS[1] if e.state & 0x1 else STEPS[0]
            self.focus(-n if k == "Left" else n)
        elif k == "Escape" and self.stacking:
            self.start_or_stop()
        elif k == "Escape" and self.af_running:
            self.stop_focusing()
            self._message("Focusing stopped.", None, TEXT)
        elif k == "Escape" and self.shot_view:
            self.show_live()
        elif k == "Escape" and self.previewing:
            self.worker.cancel.set()
        elif k == "Escape" and self.preview is not None:
            self.close_preview()
        elif k.lower() == "d" and self.preview is not None and not e.state & 0x4:
            self.toggle_preview_depth()
        elif k.lower() in AID_KEYS and not e.state & 0x4:
            self.toggle_aid(AID_KEYS[k.lower()])

    # ------------------------------------------------------------------ live view aids
    def _push_aids(self):
        """Hand the aid switches to the camera thread, which draws them into each frame."""
        w = self.worker
        if w is not None:
            w.peak_level = self.peak_level
            w.peaking, w.clipping, w.grid = self.aids["peaking"], self.aids["clipping"], self.aids["grid"]
            w.graphs = self.graphs_on

    def toggle_aid(self, key):
        self.aids[key] = not self.aids[key]
        self.s["photo_" + key] = self.aids[key]
        self._push_aids()
        self._update_controls()
        if self.shot_view:
            self._show_shot()

    def cycle_peak_level(self):
        self.peak_level = (self.peak_level + 1) % len(C.PEAK_LEVELS)
        self.s["photo_peak_level"] = self.peak_level
        self.btn_peak_lvl.configure(text=C.PEAK_LEVELS[self.peak_level])
        self._push_aids()
        if self.shot_view:
            self._show_shot()

    def wheel(self, e):
        w = str(e.widget)
        if w == str(self.panel_canvas) or w.startswith(str(self.panel_inner) + "."):
            pc = self.panel_canvas
            if self.panel_inner.winfo_height() > pc.winfo_height():
                pc.yview_scroll(-1 if e.delta > 0 else 1, "units")
            return
        if e.widget is not self.view or self.shot_view:
            return
        n = STEPS[2] if e.state & 0x4 else STEPS[1] if e.state & 0x1 else STEPS[0]
        self.focus(n if e.delta > 0 else -n)
