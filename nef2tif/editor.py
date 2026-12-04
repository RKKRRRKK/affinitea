"""Edit tab: a Lightroom-style develop module for NEF, TIFF and JPEG files.

Open one or more files (no catalogue), adjust, compare before/after, export TIFF or JPEG.
Hold Alt while dragging a slider to see its diagnostic view (clipping masks etc.).
"""
import math
import os
import queue
import sys
import threading
import time
import tkinter as tk
import tkinter.font as tkfont
from pathlib import Path
from tkinter import filedialog, messagebox

import numpy as np
from PIL import Image, ImageTk

from . import develop as D
from . import wb

# Lightroom Classic-like dark palette
BG = "#1b1b1b"
VIEW_BG = "#262626"
PANEL = "#303030"
PANEL_HEAD = "#3a3a3a"
SEP = "#202020"
TEXT = "#c4c4c4"
DIM = "#8c8c8c"
BRIGHT = "#f2f2f2"
TRACK = "#161616"
TRACK_EDGE = "#4a4a4a"
THUMB = "#cfcfcf"
THUMB_HOT = "#ffffff"
BTN = "#3f3f3f"
BTN_HOT = "#4f4f4f"
ACCENT = "#4b8bd3"
FILM = "#151515"

ALT_MASK = 0x20000          # Alt in Tk event.state on Windows

try:
    import ctypes
    _GetAsyncKeyState = ctypes.windll.user32.GetAsyncKeyState if sys.platform == "win32" else None
except Exception:
    _GetAsyncKeyState = None


def _alt_down():
    """Physical Alt key state, or None if it can't be read."""
    if _GetAsyncKeyState is None:
        return None
    try:
        return bool(_GetAsyncKeyState(0x12) & 0x8000)
    except Exception:
        return None
EDIT_FILETYPES = [("Photos", "*.nef *.NEF *.nrw *.NRW *.tif *.TIF *.tiff *.TIFF *.jpg *.JPG *.jpeg *.JPEG"),
                  ("Nikon raw", "*.nef *.NEF *.nrw *.NRW"), ("TIFF", "*.tif *.tiff *.TIF *.TIFF"),
                  ("JPEG", "*.jpg *.jpeg *.JPG *.JPEG"), ("All files", "*.*")]


def _fmt_int(v):
    v = int(round(v))
    return f"+{v}" if v > 0 else str(v)


def _fmt_ev(v):
    return f"+{v:.2f}" if v > 0.004 else (f"{v:.2f}" if v < -0.004 else "0.00")


def _fmt_plain(v):
    return str(int(round(v)))


def _fmt_1(v):
    return f"{v:.1f}"


def _fmt_temp(v):
    return f"{int(round(v))}"


_MIRED_LO, _MIRED_HI = 1e6 / wb.TEMP_MIN, 1e6 / wb.TEMP_MAX


def _temp_to_pos(t):
    return (_MIRED_LO - 1e6 / max(t, 1.0)) / (_MIRED_LO - _MIRED_HI)


def _pos_to_temp(p):
    return 1e6 / (_MIRED_LO - p * (_MIRED_LO - _MIRED_HI))


# name, label, lo, hi, step, format
BASIC_WB = [("temp", "Temp", wb.TEMP_MIN, wb.TEMP_MAX, 50, _fmt_temp),
            ("tint", "Tint", -150, 150, 1, _fmt_int)]
BASIC_TONE = [("exposure", "Exposure", -5, 5, 0.05, _fmt_ev),
              ("contrast", "Contrast", -100, 100, 1, _fmt_int),
              ("highlights", "Highlights", -100, 100, 1, _fmt_int),
              ("shadows", "Shadows", -100, 100, 1, _fmt_int),
              ("whites", "Whites", -100, 100, 1, _fmt_int),
              ("blacks", "Blacks", -100, 100, 1, _fmt_int)]
BASIC_PRESENCE = [("texture", "Texture", -100, 100, 1, _fmt_int),
                  ("clarity", "Clarity", -100, 100, 1, _fmt_int),
                  ("dehaze", "Dehaze", -100, 100, 1, _fmt_int),
                  ("vibrance", "Vibrance", -100, 100, 1, _fmt_int),
                  ("saturation", "Saturation", -100, 100, 1, _fmt_int)]
DETAIL_SHARP = [("sharp_amount", "Amount", 0, 150, 1, _fmt_plain),
                ("sharp_radius", "Radius", 0.5, 3.0, 0.1, _fmt_1),
                ("sharp_detail", "Detail", 0, 100, 1, _fmt_plain),
                ("sharp_masking", "Masking", 0, 100, 1, _fmt_plain)]
DETAIL_NR = [("nr_luma", "Luminance", 0, 100, 1, _fmt_plain),
             ("nr_color", "Color", 0, 100, 1, _fmt_plain)]
EFFECTS_VIG = [("vignette", "Amount", -100, 100, 1, _fmt_int),
               ("vig_mid", "Midpoint", 0, 100, 1, _fmt_plain)]


# =========================================================================== widgets

class FlatButton(tk.Label):
    def __init__(self, parent, text, command, accent=False, small=False, **kw):
        self._bg = ACCENT if accent else BTN
        self._hot = "#5b9be0" if accent else BTN_HOT
        super().__init__(parent, text=text, bg=self._bg, fg=BRIGHT if accent else TEXT,
                         font=("Segoe UI", 8 if small else 9), padx=10 if not small else 7, pady=3 if not small else 1,
                         cursor="hand2", **kw)
        self.command = command
        self.enabled = True
        self.bind("<Enter>", lambda e: self.enabled and self.configure(bg=self._hot))
        self.bind("<Leave>", lambda e: self.configure(bg=self._bg))
        self.bind("<ButtonRelease-1>", self._click)

    def _click(self, e):
        if self.enabled and 0 <= e.x < self.winfo_width() and 0 <= e.y < self.winfo_height():
            self.command()

    def set_enabled(self, on):
        self.enabled = on
        self.configure(fg=(BRIGHT if self._bg == ACCENT else TEXT) if on else "#666666",
                       cursor="hand2" if on else "")

    def set_active(self, on):
        self._bg = ACCENT if on else BTN
        self._hot = "#5b9be0" if on else BTN_HOT
        self.configure(bg=self._bg, fg=BRIGHT if on else TEXT)


def _dark_menu(parent, var, values, command):
    om = tk.OptionMenu(parent, var, *values, command=command)
    om.configure(bg=BTN, fg=TEXT, activebackground=BTN_HOT, activeforeground=BRIGHT,
                 highlightthickness=0, bd=0, relief="flat", font=("Segoe UI", 9), indicatoron=True,
                 anchor="w", padx=8)
    om["menu"].configure(bg=PANEL_HEAD, fg=TEXT, activebackground=ACCENT, activeforeground=BRIGHT,
                         bd=0, font=("Segoe UI", 9))
    return om


def _set_menu(om, var, values, command):
    m = om["menu"]
    m.delete(0, "end")
    for v in values:
        m.add_command(label=v, command=lambda v=v: (var.set(v), command(v)))


class Slider(tk.Canvas):
    """Lightroom-style slider: label | track | value.  Double-click the label to reset."""

    def __init__(self, parent, ed, name, label, lo, hi, step, fmt, gradient=None):
        self.S = ed.S
        super().__init__(parent, height=self.S(23), bg=PANEL, highlightthickness=0, bd=0)
        self.ed, self.name, self.label, self.lo, self.hi = ed, name, label, lo, hi
        self.step, self.fmt, self.gradient = step, fmt, gradient
        self.value = 0.0
        self.mapping = None          # (to_pos, from_pos) for non-linear sliders
        self.hot = False
        self.dragging = False
        self.enabled = True
        self._entry = None
        self.bind("<Configure>", lambda e: self.redraw())
        self.bind("<ButtonPress-1>", self._press)
        self.bind("<B1-Motion>", self._motion)
        self.bind("<ButtonRelease-1>", self._release)
        self.bind("<Double-Button-1>", self._double)
        self.bind("<Enter>", lambda e: self._hover(True))
        self.bind("<Leave>", lambda e: self._hover(False))

    # geometry
    def _track(self):
        w = self.winfo_width()
        return self.S(92), max(self.S(92) + 20, w - self.S(58))

    def _pos(self, v):
        if self.mapping:
            return min(max(self.mapping[0](v), 0.0), 1.0)
        return (v - self.lo) / (self.hi - self.lo)

    def _val(self, p):
        p = min(max(p, 0.0), 1.0)
        v = self.mapping[1](p) if self.mapping else self.lo + p * (self.hi - self.lo)
        return min(max(v, self.lo), self.hi)

    def configure_range(self, lo, hi, step, fmt, mapping=None, gradient=None):
        self.lo, self.hi, self.step, self.fmt, self.mapping = lo, hi, step, fmt, mapping
        if gradient is not None:
            self.gradient = gradient
        self.redraw()

    def set(self, v):
        self.value = float(v)
        self.redraw()

    def set_enabled(self, on):
        self.enabled = on
        self.redraw()

    def redraw(self):
        # Only our own drawing is cleared: a value being typed lives in a canvas window
        # item that must survive redraws (hover changes redraw while the box is open).
        self.delete("gfx")
        g = ("gfx",)
        S = self.S
        h = int(self.cget("height"))
        cy = h // 2 + 1
        x0, x1 = self._track()
        lab_col = (BRIGHT if self.hot or self.dragging else TEXT) if self.enabled else "#666666"
        self.create_text(S(12), cy, text=self.label, anchor="w", fill=lab_col, font=self.ed.font, tags=g)
        if self._entry is None:
            self.create_text(self.winfo_width() - S(12), cy, text=self.fmt(self.value), anchor="e",
                             fill=lab_col, font=self.ed.font, tags=g)
        if self.gradient and self.enabled:
            (r0, g0, b0), (r1, g1, b1) = self.gradient
            n = 24
            for k in range(n):
                t = (k + 0.5) / n
                c = f"#{int(r0 + (r1 - r0) * t):02x}{int(g0 + (g1 - g0) * t):02x}{int(b0 + (b1 - b0) * t):02x}"
                self.create_line(x0 + (x1 - x0) * k / n, cy, x0 + (x1 - x0) * (k + 1) / n + 1, cy,
                                 fill=c, width=S(3), tags=g)
        else:
            self.create_line(x0, cy, x1, cy, fill=TRACK_EDGE, width=S(3), tags=g)
            self.create_line(x0 + 1, cy, x1 - 1, cy, fill=TRACK, width=max(1, S(3) - 2), tags=g)
        if self.enabled:
            x = x0 + (x1 - x0) * self._pos(self.value)
            c = THUMB_HOT if self.dragging else THUMB
            self.create_polygon(x, cy - S(1), x - S(5), cy + S(7), x + S(5), cy + S(7), fill=c, outline="#000000", tags=g)

    # interaction
    def _hover(self, on):
        self.hot = on
        if on:
            self.ed.hover_slider = self
        elif self.ed.hover_slider is self:
            self.ed.hover_slider = None
        self.redraw()

    def _in_value(self, x):
        return x > self.winfo_width() - self.S(52)

    def _press(self, e):
        if self._entry is not None:
            self.ed.commit_entry()
        if not self.enabled:
            return
        self.focus_set()
        if self._in_value(e.x):
            self._edit_text()
            return
        x0, x1 = self._track()
        if e.x < x0 - self.S(8):
            return
        self.dragging = True
        self.ed.slider_drag_start(self, bool(e.state & ALT_MASK))
        self._from_x(e.x, e.state)

    def _motion(self, e):
        if self.dragging:
            self._from_x(e.x, e.state)

    def _from_x(self, x, state):
        x0, x1 = self._track()
        v = self._val((x - x0) / max(1, x1 - x0))
        v = round(v / self.step) * self.step
        if v != self.value:
            self.value = v
            self.redraw()
            self.ed.slider_changed(self.name, v, bool(state & ALT_MASK))
        else:
            self.ed.alt_state(bool(state & ALT_MASK))

    def _release(self, e):
        if self.dragging:
            self.dragging = False
            self.redraw()
            self.ed.slider_drag_end(self)

    def _double(self, e):
        if not self.enabled:
            return
        x0, x1 = self._track()
        xt = x0 + (x1 - x0) * self._pos(self.value)
        if e.x < x0 - self.S(4) or abs(e.x - xt) < self.S(7):
            self.dragging = False
            self.ed.slider_reset(self.name)

    def nudge(self, k):
        if not self.enabled:
            return
        if self.name == "temp" and self.mapping:
            v = self.value + 50 * k
        else:
            v = self.value + self.step * k
        v = min(max(round(v / self.step) * self.step, self.lo), self.hi)
        self.ed.slider_commit_value(self.name, v)

    def _edit_text(self):
        S = self.S
        var = tk.StringVar(value=self.fmt(self.value).lstrip("+"))
        ent = tk.Entry(self, textvariable=var, width=6, bg=TRACK, fg=BRIGHT, insertbackground=BRIGHT,
                       relief="flat", justify="right", font=self.ed.font)
        self._entry = ent
        wid = self.create_window(self.winfo_width() - S(8), int(self.cget("height")) // 2 + 1, window=ent, anchor="e")

        def done(commit):
            if self._entry is None:
                return
            self._entry = None
            if self.ed.open_entry is not None and self.ed.open_entry[0] is ent:
                self.ed.open_entry = None
            txt = var.get().strip().replace(",", ".")
            self.delete(wid)
            ent.destroy()
            self.redraw()
            if commit:
                try:
                    v = min(max(float(txt), self.lo), self.hi)
                except ValueError:
                    return
                self.ed.slider_commit_value(self.name, v)
        ent.bind("<Return>", lambda e: done(True))
        ent.bind("<KP_Enter>", lambda e: done(True))
        ent.bind("<Escape>", lambda e: done(False))
        ent.bind("<FocusOut>", lambda e: done(True))
        ent.bind("<Tab>", lambda e: (done(True), "break")[1])
        self.ed.commit_entry()
        self.ed.open_entry = (ent, done, self)
        self.redraw()
        ent.focus_set()
        ent.select_range(0, "end")


class Panel(tk.Frame):
    """Collapsible right-hand panel with a Lightroom-style header."""

    def __init__(self, parent, ed, title, open_=True):
        super().__init__(parent, bg=PANEL)
        self.ed = ed
        self.head = tk.Frame(self, bg=PANEL_HEAD, height=ed.S(26), cursor="hand2")
        self.head.pack(fill="x")
        self.head.pack_propagate(False)
        self.arrow = tk.Label(self.head, text="▼", bg=PANEL_HEAD, fg=DIM, font=("Segoe UI", 7))
        self.arrow.pack(side="right", padx=(4, 10))
        self.title = tk.Label(self.head, text=title, bg=PANEL_HEAD, fg=TEXT, font=("Segoe UI Semibold", 10))
        self.title.pack(side="right")
        self.body = tk.Frame(self, bg=PANEL)
        self.open = open_
        if open_:
            self.body.pack(fill="x", pady=(4, 8))
        tk.Frame(self, bg=SEP, height=1).pack(fill="x", side="bottom")
        for w in (self.head, self.arrow, self.title):
            w.bind("<Button-1>", lambda e: self.toggle())
        self.arrow.configure(text="▼" if open_ else "◀")

    def toggle(self):
        self.open = not self.open
        if self.open:
            self.body.pack(fill="x", pady=(4, 8))
        else:
            self.body.pack_forget()
        self.arrow.configure(text="▼" if self.open else "◀")

    def section(self, text):
        tk.Label(self.body, text=text, bg=PANEL, fg=DIM, font=("Segoe UI", 8), anchor="w").pack(
            fill="x", padx=self.ed.S(12), pady=(self.ed.S(6), 0))


class Histogram(tk.Canvas):
    COLORS = np.array([[205, 70, 70], [70, 175, 80], [70, 110, 215]], np.float32)

    def __init__(self, parent, ed):
        self.S = ed.S
        super().__init__(parent, height=self.S(118), bg="#202020", highlightthickness=0, bd=0)
        self.ed = ed
        self.hist = None
        self.photo = None
        self.bind("<Configure>", lambda e: self.redraw())
        self.bind("<Button-1>", self._click)

    def set(self, hist):
        self.hist = hist
        self.redraw()

    def redraw(self):
        self.delete("all")
        w, h = max(10, self.winfo_width()), max(10, self.winfo_height())
        S = self.S
        for k in (1, 2, 3):                     # quarter grid like Lightroom
            self.create_line(w * k / 4, 0, w * k / 4, h, fill="#2c2c2c")
        if self.hist is not None:
            H = self.hist.astype(np.float64)
            inner = H[:, 2:254]
            top = max(np.percentile(inner, 99.7) if inner.size else 1, 1)
            hh = np.clip(H / top, 0, 1) * (h - S(4))
            hb = h
            ys = np.arange(hb)[:, None]
            img = np.zeros((hb, 256, 3), np.float32)
            for c in range(3):
                on = ys >= (hb - hh[c][None, :])
                img += on[..., None] * (self.COLORS[c] * 0.72)
            img = np.clip(img + 32, 0, 255).astype(np.uint8)
            mask = (img.max(2) <= 32)
            img[mask] = (32, 32, 32)
            im = Image.fromarray(img).resize((w, h), Image.BILINEAR)
            self.photo = ImageTk.PhotoImage(im)
            self.create_image(0, 0, image=self.photo, anchor="nw")
            lo_clip = H[:, 0] > H.sum(1) * 0.0005
            hi_clip = H[:, 255] > H.sum(1) * 0.0005
        else:
            lo_clip = hi_clip = np.zeros(3, bool)
        self._tri(S(6), S(6), lo_clip, self.ed.clip_lo, left=True)
        self._tri(w - S(6), S(6), hi_clip, self.ed.clip_hi, left=False)

    def _tri(self, x, y, clip, active, left):
        S = self.S
        if clip.all():
            col = "#ffffff"
        elif clip.any():
            c = (self.COLORS[0] * clip[0] + self.COLORS[1] * clip[1] + self.COLORS[2] * clip[2])
            c = np.clip(c * 1.3, 0, 255).astype(int)
            col = f"#{c[0]:02x}{c[1]:02x}{c[2]:02x}"
        else:
            col = "#4a4a4a"
        s = S(8)
        pts = (x, y, x + s, y, x, y + s) if left else (x, y, x - s, y, x, y + s)
        self.create_polygon(*pts, fill=col, outline="#ffffff" if active else "#5a5a5a",
                            width=2 if active else 1)

    def _click(self, e):
        w = self.winfo_width()
        if e.x < self.S(24) and e.y < self.S(24):
            self.ed.toggle_clip("lo")
        elif e.x > w - self.S(24) and e.y < self.S(24):
            self.ed.toggle_clip("hi")


class Filmstrip(tk.Canvas):
    def __init__(self, parent, ed):
        self.S = ed.S
        super().__init__(parent, height=self.S(92), bg=FILM, highlightthickness=0, bd=0)
        self.ed = ed
        self.photos = {}
        self.pil = {}
        self.bind("<Configure>", lambda e: self.redraw())
        self.bind("<Button-1>", self._click)
        self.bind("<Button-3>", self._menu)

    def cell(self):
        return self.S(118)

    def redraw(self):
        self.delete("all")
        S = self.S
        cw = self.cell()
        h = int(self.cget("height"))
        files = self.ed.files
        if not files:
            self.create_text(S(16), h // 2, anchor="w", fill=DIM, font=self.ed.font,
                             text="Open photos (NEF, TIFF or JPEG) with  Open…  or drop them here.")
            self.configure(scrollregion=(0, 0, 1, 1))
            return
        for i, f in enumerate(files):
            x = S(6) + i * cw
            sel = i == self.ed.cur
            self.create_rectangle(x, S(5), x + cw - S(6), h - S(5), fill="#3a3a3a" if sel else "#222222",
                                  outline=BRIGHT if sel else "#2a2a2a")
            ph = self.photos.get(f)
            if ph is not None:
                self.create_image(x + (cw - S(6)) // 2, h // 2 - S(6), image=ph)
            else:
                self.create_text(x + (cw - S(6)) // 2, h // 2 - S(6), text="…", fill=DIM)
            name = f.name if len(f.name) <= 18 else f.name[:16] + "…"
            mark = " •" if self.ed.is_edited(f) else ""
            self.create_text(x + (cw - S(6)) // 2, h - S(13), text=name + mark, fill=TEXT if sel else DIM,
                             font=("Segoe UI", 7))
        self.configure(scrollregion=(0, 0, S(12) + len(files) * cw, h))

    def set_thumb(self, path, im):
        h = int(self.cget("height")) - self.S(30)
        self.pil[path] = im
        im = im.copy()
        im.thumbnail((self.cell() - self.S(14), h), Image.BILINEAR)
        self.photos[path] = ImageTk.PhotoImage(im)
        self.redraw()

    def _index_at(self, e):
        x = self.canvasx(e.x)
        i = int((x - self.S(6)) // self.cell())
        return i if 0 <= i < len(self.ed.files) else None

    def _click(self, e):
        i = self._index_at(e)
        if i is not None:
            self.ed.select(i)

    def _menu(self, e):
        i = self._index_at(e)
        if i is None:
            return
        m = tk.Menu(self, tearoff=0, bg=PANEL_HEAD, fg=TEXT, activebackground=ACCENT, activeforeground=BRIGHT)
        m.add_command(label="Remove from filmstrip", command=lambda: self.ed.remove(i))
        m.add_command(label="Show in Explorer", command=lambda: self.ed.show_in_explorer(i))
        m.tk_popup(e.x_root, e.y_root)

    def ensure_visible(self, i):
        cw = self.cell()
        total = self.S(12) + len(self.ed.files) * cw
        if total <= 0:
            return
        x0 = self.canvasx(0)
        w = self.winfo_width()
        xi = self.S(6) + i * cw
        if xi < x0:
            self.xview_moveto(max(0, xi - self.S(6)) / total)
        elif xi + cw > x0 + w:
            self.xview_moveto(max(0, xi + cw - w + self.S(6)) / total)


# =========================================================================== render worker

class _Worker(threading.Thread):
    """Runs the most recent job only (newer submissions replace pending ones)."""

    def __init__(self, post):
        super().__init__(daemon=True, name="nef2tif-render")
        self.post = post
        self.cv = threading.Condition()
        self.job = None

    def submit(self, job):
        with self.cv:
            self.job = job
            self.cv.notify()

    def run(self):
        while True:
            with self.cv:
                while self.job is None:
                    self.cv.wait()
                job, self.job = self.job, None
            try:
                res = job()
            except Exception as e:           # report, keep the worker alive
                import traceback
                traceback.print_exc()
                res = {"error": f"{type(e).__name__}: {e}"}
            self.post(("render", res))


# =========================================================================== the tab

class EditorTab(tk.Frame):
    def __init__(self, parent, root, settings, save_settings):
        super().__init__(parent, bg=BG)
        self.root = root
        self.s = settings
        self.save_settings = save_settings
        scale = root.winfo_fpixels("1i") / 96.0
        self.S = lambda v: int(round(v * scale))
        self.font = tkfont.Font(family="Segoe UI", size=9)

        self.files = []
        self.cur = -1
        self.src = None
        self.params = {}             # path -> Params
        self.history = {}            # path -> (undo list, redo list)
        self.loading = None
        self.engine_ready = threading.Event()
        self.q = queue.Queue()
        self.worker = _Worker(self.q.put)
        self.worker.start()
        self.job_id = 0
        self.view_mode = "fit"       # fit | 1:1
        self.center = (0.5, 0.5)     # zoom centre, fraction of the image
        self.before = False
        self.alt = False
        self.drag_slider = None
        self.drag_prev = None
        self.hover_slider = None
        self.clip_lo = self.clip_hi = False
        self.picking = False
        self.clipboard = None
        self.last = None             # last render result
        self.photo = None
        self.thumb_dirty = False
        self.exporting = None        # cancel Event while an export runs
        self.last_export_dir = None
        self._pan = None
        self._resize_after = None
        self._hist_cache = None
        self.open_entry = None       # (Entry, done) of a slider value being typed
        self.defaults = {}           # path -> key of the default settings (to mark edited photos)

        self._build()
        self._update_controls()
        threading.Thread(target=self._warm, daemon=True).start()
        self.after(40, self._poll)

    # ------------------------------------------------------------------ layout
    def _build(self):
        S = self.S
        top = tk.Frame(self, bg=BG, height=S(40))
        top.pack(fill="x", side="top")
        top.pack_propagate(False)
        FlatButton(top, "Open…", self.open_files).pack(side="left", padx=(S(10), S(4)), pady=S(7))
        FlatButton(top, "Add folder…", self.open_folder).pack(side="left", padx=S(4), pady=S(7))
        self.lbl_name = tk.Label(top, text="", bg=BG, fg=TEXT, font=("Segoe UI", 9))
        self.lbl_name.pack(side="left", padx=S(14))
        self.btn_export = FlatButton(top, "Export…", self.export_dialog, accent=True)
        self.btn_export.pack(side="right", padx=(S(4), S(10)), pady=S(7))
        self.btn_before = FlatButton(top, "Before / After  \\", self.toggle_before)
        self.btn_before.pack(side="right", padx=S(4), pady=S(7))
        self.btn_zoom = FlatButton(top, "Fit", self.toggle_zoom)
        self.btn_zoom.pack(side="right", padx=S(4), pady=S(7))
        self.status = tk.Label(top, text="", bg=BG, fg=DIM, font=("Segoe UI", 9))
        self.status.pack(side="right", padx=S(10))
        self.btn_cancel_export = FlatButton(top, "Cancel export", self._cancel_export, small=True)

        self.film = Filmstrip(self, self)
        self.film.pack(fill="x", side="bottom")
        tk.Frame(self, bg=SEP, height=1).pack(fill="x", side="bottom")

        # right panel (scrollable)
        right = tk.Frame(self, bg=PANEL, width=S(360))
        right.pack(side="right", fill="y")
        right.pack_propagate(False)
        self.right = right
        self.hist = Histogram(right, self)
        self.hist.pack(fill="x", padx=S(8), pady=(S(8), 0))
        self.lbl_info = tk.Label(right, text="", bg=PANEL, fg=DIM, font=("Segoe UI", 8))
        self.lbl_info.pack(fill="x", pady=(S(3), S(6)))
        tk.Frame(right, bg=SEP, height=1).pack(fill="x")

        bottom = tk.Frame(right, bg=PANEL)
        bottom.pack(side="bottom", fill="x")
        tk.Frame(bottom, bg=SEP, height=1).pack(fill="x")
        brow = tk.Frame(bottom, bg=PANEL)
        brow.pack(fill="x", pady=S(8), padx=S(8))
        self.btn_copy = FlatButton(brow, "Copy", self.copy_settings, small=True)
        self.btn_copy.pack(side="left")
        self.btn_paste = FlatButton(brow, "Paste", self.paste_settings, small=True)
        self.btn_paste.pack(side="left", padx=S(4))
        self.btn_sync = FlatButton(brow, "Sync to all…", self.sync_all, small=True)
        self.btn_sync.pack(side="left")
        self.btn_reset = FlatButton(brow, "Reset", self.reset_all)
        self.btn_reset.pack(side="right")

        sc = tk.Canvas(right, bg=PANEL, highlightthickness=0, bd=0)
        sc.pack(fill="both", expand=True)
        inner = tk.Frame(sc, bg=PANEL)
        win = sc.create_window(0, 0, window=inner, anchor="nw")
        inner.bind("<Configure>", lambda e: sc.configure(scrollregion=(0, 0, inner.winfo_width(), inner.winfo_height())))
        sc.bind("<Configure>", lambda e: sc.itemconfigure(win, width=e.width))
        self.scroll_canvas = sc

        self.sliders = {}
        basic = Panel(inner, self, "Basic")
        basic.pack(fill="x")
        row = tk.Frame(basic.body, bg=PANEL)
        row.pack(fill="x", padx=S(12), pady=(S(2), S(2)))
        tk.Label(row, text="Profile", bg=PANEL, fg=TEXT, font=self.font, width=8, anchor="w").pack(side="left")
        self.var_profile = tk.StringVar(value="Camera")
        self.om_profile = _dark_menu(row, self.var_profile, ["Camera", "Neutral"], self._profile_changed)
        self.om_profile.pack(side="left", fill="x", expand=True)

        row = tk.Frame(basic.body, bg=PANEL)
        row.pack(fill="x", padx=S(12), pady=(S(4), S(2)))
        self.picker = tk.Canvas(row, width=S(24), height=S(22), bg=PANEL, highlightthickness=0, cursor="hand2")
        self.picker.pack(side="left")
        self._draw_picker()
        self.picker.bind("<Button-1>", lambda e: self.toggle_picker())
        tk.Label(row, text="WB:", bg=PANEL, fg=TEXT, font=self.font, width=4, anchor="w").pack(side="left")
        self.var_wb = tk.StringVar(value="As Shot")
        self.om_wb = _dark_menu(row, self.var_wb, ["As Shot", "Auto", "Custom"], self._wb_changed)
        self.om_wb.pack(side="left", fill="x", expand=True)
        for spec in BASIC_WB:
            self._slider(basic.body, *spec)
        self.sliders["temp"].gradient = ((70, 110, 200), (225, 200, 70))
        self.sliders["tint"].gradient = ((80, 175, 80), (200, 80, 200))
        basic.section("Tone")
        for spec in BASIC_TONE:
            self._slider(basic.body, *spec)
        basic.section("Presence")
        for spec in BASIC_PRESENCE:
            self._slider(basic.body, *spec)

        detail = Panel(inner, self, "Detail")
        detail.pack(fill="x")
        detail.section("Sharpening")
        for spec in DETAIL_SHARP:
            self._slider(detail.body, *spec)
        detail.section("Noise Reduction")
        for spec in DETAIL_NR:
            self._slider(detail.body, *spec)

        effects = Panel(inner, self, "Effects")
        effects.pack(fill="x")
        effects.section("Post-Crop Vignetting")
        for spec in EFFECTS_VIG:
            self._slider(effects.body, *spec)
        tk.Label(inner, text="Hold Alt while dragging a slider for its diagnostic view.\n"
                             "Double-click a slider's name to reset it.",
                 bg=PANEL, fg="#6e6e6e", font=("Segoe UI", 8), justify="left").pack(anchor="w", padx=S(12), pady=S(10))

        # image view
        self.view = tk.Canvas(self, bg=VIEW_BG, highlightthickness=0, bd=0)
        self.view.pack(side="left", fill="both", expand=True)
        self.img_item = self.view.create_image(0, 0, anchor="nw")
        self.msg_item = self.view.create_text(0, 0, text="", fill=DIM, font=("Segoe UI", 12))
        self.badge_bg = self.view.create_rectangle(0, 0, 0, 0, fill="#111111", outline="", state="hidden")
        self.badge = self.view.create_text(0, 0, text="", fill=BRIGHT, anchor="nw", font=("Segoe UI Semibold", 10))
        self.view.bind("<Configure>", self._view_resized)
        self.view.bind("<ButtonPress-1>", self._view_press)
        self.view.bind("<B1-Motion>", self._view_drag)
        self.view.bind("<ButtonRelease-1>", self._view_release)
        self.view.bind("<Motion>", self._view_motion)
        self.view.bind("<Leave>", lambda e: self._show_info())

    def _slider(self, parent, name, label, lo, hi, step, fmt):
        s = Slider(parent, self, name, label, lo, hi, step, fmt)
        s.pack(fill="x")
        self.sliders[name] = s
        return s

    def _draw_picker(self):
        c = self.picker
        c.delete("all")
        S = self.S
        col = ACCENT if self.picking else TEXT
        c.create_line(S(5), S(18), S(15), S(8), fill=col, width=S(2))
        c.create_oval(S(13), S(3), S(21), S(11), fill=col, outline=col)
        c.create_line(S(4), S(19), S(6), S(17), fill=col, width=S(3))

    # ------------------------------------------------------------------ engine
    def _warm(self):
        try:
            D.warmup()
        except Exception as e:
            self.q.put(("status", f"Editor engine failed: {e}"))
        finally:
            self.engine_ready.set()
            self.q.put(("ready", None))

    def _poll(self):
        try:
            for _ in range(50):
                kind, payload = self.q.get_nowait()
                if kind == "render":
                    self._on_render(payload)
                elif kind == "loaded":
                    self._on_loaded(*payload)
                elif kind == "thumb":
                    path, im = payload
                    if path in self.files:
                        self.film.set_thumb(path, im)
                elif kind == "status":
                    self.status.configure(text=payload)
                elif kind == "export":
                    self._on_export_progress(payload)
                elif kind == "ready" and self.src is not None:
                    self.request_render()
        except queue.Empty:
            pass
        if self.drag_slider is not None:       # Alt pressed/released without moving the mouse
            a = _alt_down()
            if a is not None:
                self.alt_state(a)
        self.after(30, self._poll)

    # ------------------------------------------------------------------ files
    def add_paths(self, paths):
        found = D.find_images(paths)
        known = {os.path.normcase(str(f.resolve())) for f in self.files}
        new = []
        for f in found:
            k = os.path.normcase(str(f.resolve()))
            if k not in known:
                known.add(k)
                self.files.append(f)
                new.append(f)
        if not found:
            self.status.configure(text="No NEF, TIFF or JPEG files there.")
            return
        if new:
            threading.Thread(target=self._thumbs, args=(new,), daemon=True).start()
        self.film.redraw()
        if self.cur < 0 or self.src is None and self.loading is None:
            self.select(self.files.index(new[0]) if new else 0)
        self._update_controls()

    def open_files(self):
        fs = filedialog.askopenfilenames(title="Open photos to edit", initialdir=self.s.get("edit_last_in") or None,
                                         filetypes=EDIT_FILETYPES, parent=self.root)
        if fs:
            self.s["edit_last_in"] = str(Path(fs[0]).parent)
            self.add_paths(fs)

    def open_folder(self):
        d = filedialog.askdirectory(title="Open all photos in a folder", initialdir=self.s.get("edit_last_in") or None,
                                    parent=self.root)
        if d:
            self.s["edit_last_in"] = d
            self.add_paths([d])

    def _thumbs(self, paths):
        for p in paths:
            try:
                self.q.put(("thumb", (p, D.thumbnail(p, 240))))
            except Exception:
                pass

    def select(self, i):
        if not (0 <= i < len(self.files)):
            return
        self.commit_entry()
        if i == self.cur and (self.src is not None or self.loading is not None):
            return
        self._flush_thumb()
        self.cur = i
        self.src = None
        self.last = None
        path = self.files[i]
        self.loading = path
        self.view_mode = "fit"
        self.before = False
        self.picking = False
        self._draw_picker()
        self.btn_before.set_active(False)
        self.btn_zoom.configure(text="Fit")
        self.film.redraw()
        self.film.ensure_visible(i)
        self.lbl_name.configure(text=f"{path.name}    ({i + 1} of {len(self.files)})")
        self._show_placeholder(path)
        self._update_controls()

        def job():
            self.engine_ready.wait()
            try:
                src = D.Source(path)
                self.q.put(("loaded", (path, src, None)))
            except Exception as e:
                self.q.put(("loaded", (path, None, f"{type(e).__name__}: {e}")))
        threading.Thread(target=job, daemon=True, name="nef2tif-load").start()

    def _show_placeholder(self, path):
        self.view.itemconfigure(self.img_item, image="")
        self.photo = None
        im = self.film.pil.get(path)
        w, h = self.view.winfo_width(), self.view.winfo_height()
        if im is not None:
            try:
                s = min(w / im.width, h / im.height) * 0.98
                im = im.resize((max(1, int(im.width * s)), max(1, int(im.height * s))), Image.BILINEAR)
                self.photo = ImageTk.PhotoImage(im)
                self.view.itemconfigure(self.img_item, image=self.photo)
                self.view.coords(self.img_item, (w - im.width) // 2, (h - im.height) // 2)
            except Exception:
                pass
        self._message("Loading…")

    def _message(self, text):
        self.view.itemconfigure(self.msg_item, text=text)
        self.view.coords(self.msg_item, self.view.winfo_width() // 2, self.view.winfo_height() // 2)
        self.view.tag_raise(self.msg_item)

    def _on_loaded(self, path, src, err):
        if self.cur < 0 or self.files[self.cur] != path:
            return
        self.loading = None
        if src is None:
            self._message(f"Could not open {path.name}\n{err}")
            return
        self.src = src
        p = self.params.get(path)
        if p is None:
            p = src.default_params()
        else:
            p = self._resolve(src, p)
        self.params[path] = p
        self.defaults[path] = src.default_params().key()
        self._message("")
        info = f"{src.W} × {src.H}"
        if src.model:
            info += f"    {src.model}"
        self.lbl_name.configure(text=f"{path.name}    {info}    ({self.cur + 1} of {len(self.files)})")
        self._configure_for_source()
        self._sync_controls()
        self._update_controls()
        self._show_info()
        self.request_render()

    def _resolve(self, src, p):
        """Fit settings made elsewhere (paste / sync) to this source."""
        q = p.copy()
        if src.is_raw and q.temp < wb.TEMP_MIN:          # relative units from a TIFF/JPEG
            q.wb = "As Shot"
        elif not src.is_raw and (abs(q.temp) > 100 or abs(q.tint) > 100 or q.wb in wb.PRESETS):
            q.wb = "As Shot"
        if q.wb in ("As Shot", "Auto") or (src.is_raw and q.wb in wb.PRESETS):
            q.temp, q.tint = src.preset_wb(q.wb)
        return q

    def remove(self, i):
        self.commit_entry()
        path = self.files.pop(i)
        self.params.pop(path, None)
        self.film.photos.pop(path, None)
        self.film.pil.pop(path, None)
        if i == self.cur:
            self.cur = -1
            self.src = None
            self.view.itemconfigure(self.img_item, image="")
            self._message("")
            if self.files:
                self.select(min(i, len(self.files) - 1))
            else:
                self.lbl_name.configure(text="")
                self.hist.set(None)
        elif i < self.cur:
            self.cur -= 1
        self.film.redraw()
        self._update_controls()

    def show_in_explorer(self, i):
        import subprocess
        subprocess.Popen(["explorer", "/select,", str(self.files[i])])

    def is_edited(self, path):
        p = self.params.get(path)
        if p is None:
            return False
        d = self.defaults.get(path)
        return d is None or p.key() != d

    # ------------------------------------------------------------------ controls
    @property
    def p(self):
        return self.params.get(self.files[self.cur]) if self.src is not None else None

    def _configure_for_source(self):
        src = self.src
        t, n = self.sliders["temp"], self.sliders["tint"]
        if src.is_raw:
            t.label, n.label = "Temp", "Tint"
            t.configure_range(wb.TEMP_MIN, wb.TEMP_MAX, 1, _fmt_temp, (_temp_to_pos, _pos_to_temp))
            n.configure_range(wb.TINT_MIN, wb.TINT_MAX, 1, _fmt_int)
            self.om_profile.configure(state="normal")
        else:
            t.configure_range(-100, 100, 1, _fmt_int)
            n.configure_range(-100, 100, 1, _fmt_int)
            self.om_profile.configure(state="disabled")
        _set_menu(self.om_wb, self.var_wb, src.wb_presets(), self._wb_changed)

    def _sync_controls(self):
        p = self.p
        if p is None:
            return
        for name, s in self.sliders.items():
            s.set(getattr(p, name))
        self.var_wb.set(p.wb)
        self.var_profile.set("Neutral" if p.profile == "neutral" else "Camera")
        if self.src is not None and not self.src.is_raw:
            self.var_profile.set("Embedded")
        self.film.redraw()

    def _update_controls(self):
        has = self.src is not None
        for s in self.sliders.values():
            s.set_enabled(has)
        for b in (self.btn_copy, self.btn_reset, self.btn_before, self.btn_zoom):
            b.set_enabled(has)
        self.btn_paste.set_enabled(has and self.clipboard is not None)
        self.btn_sync.set_enabled(has and len(self.files) > 1)
        self.btn_export.set_enabled(bool(self.files) and self.exporting is None)

    def _show_info(self):
        src = self.src
        if src is None:
            self.lbl_info.configure(text="")
            return
        if src.exposure_info:
            txt = src.exposure_info
        elif src.is_raw:
            txt = "Raw"
        else:
            txt = f"{src.path.suffix.upper()[1:]}   ·   {dict(srgb='sRGB', adobe='Adobe RGB', prophoto='ProPhoto RGB')[src.space]}"
        self.lbl_info.configure(text=txt)

    # history ------------------------------------------------------------------
    def _hist(self):
        return self.history.setdefault(self.files[self.cur], ([], []))

    def _commit(self, prev):
        if prev is None or self.p is None or prev.key() == self.p.key():
            return
        undo, redo = self._hist()
        undo.append(prev)
        del undo[:-100]
        redo.clear()
        self.thumb_dirty = True
        self.film.redraw()

    def undo(self, redo=False):
        if self.p is None:
            return
        undo, red = self._hist()
        a, b = (red, undo) if redo else (undo, red)
        if not a:
            return
        b.append(self.p)
        self.params[self.files[self.cur]] = a.pop()
        self.before = False
        self.btn_before.set_active(False)
        self._sync_controls()
        self.thumb_dirty = True
        self.request_render()

    def _set_param(self, **kw):
        path = self.files[self.cur]
        self.params[path] = self.params[path].copy(**kw)

    # slider callbacks ---------------------------------------------------------
    def slider_drag_start(self, s, alt):
        if self.p is None:
            return
        self.drag_slider = s
        self.drag_prev = self.p
        a = _alt_down()
        alt = alt or bool(a)
        self.alt = alt
        if self.before:
            self.before = False
            self.btn_before.set_active(False)
        if alt:
            self.request_render()

    def slider_changed(self, name, v, alt):
        if self.p is None:
            return
        self.alt = alt
        kw = {name: v}
        if name in ("temp", "tint"):
            kw["wb"] = "Custom"
            self.var_wb.set("Custom")
        self._set_param(**kw)
        self.request_render()

    def alt_state(self, alt):
        if alt != self.alt:
            self.alt = alt
            if self.drag_slider is not None:
                self.request_render()

    def slider_drag_end(self, s):
        prev, self.drag_prev = self.drag_prev, None
        self.drag_slider = None
        self._commit(prev)
        self.request_render()

    def slider_commit_value(self, name, v):
        if self.p is None:
            return
        prev = self.p
        kw = {name: v}
        if name in ("temp", "tint"):
            kw["wb"] = "Custom"
        self._set_param(**kw)
        self._commit(prev)
        self._sync_controls()
        self.request_render()

    def slider_reset(self, name):
        if self.p is None:
            return
        prev = self.p
        d = self.src.default_params()
        if name in ("temp", "tint"):
            self._set_param(temp=d.temp, tint=d.tint, wb="As Shot")
        else:
            self._set_param(**{name: getattr(d, name)})
        self._commit(prev)
        self._sync_controls()
        self.request_render()

    def _wb_changed(self, value):
        if self.p is None:
            return
        prev = self.p
        if value == "Custom":
            self._set_param(wb="Custom")
        else:
            t = self.src.preset_wb(value)
            if t is None:
                return
            self._set_param(wb=value, temp=t[0], tint=t[1])
        self._commit(prev)
        self._sync_controls()
        self.request_render()

    def _profile_changed(self, value):
        if self.p is None or not self.src.is_raw:
            return
        prev = self.p
        self._set_param(profile="neutral" if value == "Neutral" else "camera")
        self._commit(prev)
        self.request_render()

    def reset_all(self):
        if self.p is None:
            return
        prev = self.p
        self.params[self.files[self.cur]] = self.src.default_params()
        self._commit(prev)
        self.before = False
        self.btn_before.set_active(False)
        self._sync_controls()
        self.request_render()

    def copy_settings(self):
        if self.p is None:
            return
        self.clipboard = (self.src.is_raw, self.p.copy())
        self.status.configure(text="Settings copied.")
        self._update_controls()

    def _apply_settings(self, path, raw_src, p):
        """Settings `p` (from a raw source if raw_src) applied to `path`."""
        tgt_raw = path.suffix.lower() in D.RAW_EXTS
        cur = self.params.get(path)
        q = p.copy()
        if raw_src != tgt_raw:      # temperature units differ: keep the target's white balance
            base = cur or Params_default(tgt_raw)
            q = q.copy(wb=base.wb, temp=base.temp, tint=base.tint, profile=base.profile)
        return q

    def paste_settings(self):
        if self.p is None or self.clipboard is None:
            return
        prev = self.p
        raw_src, p = self.clipboard
        path = self.files[self.cur]
        self.params[path] = self._resolve(self.src, self._apply_settings(path, raw_src, p))
        self._commit(prev)
        self._sync_controls()
        self.request_render()

    def sync_all(self):
        if self.p is None or len(self.files) < 2:
            return
        n = len(self.files) - 1
        if not messagebox.askyesno("Sync settings", f"Apply this photo's settings to the other {n} photo"
                                   f"{'s' if n != 1 else ''} in the filmstrip?", parent=self.root):
            return
        cur = self.files[self.cur]
        p = self.p
        for f in self.files:
            if f != cur:
                self.params[f] = self._apply_settings(f, self.src.is_raw, p)
                self.history.pop(f, None)
        self.film.redraw()
        self.status.configure(text=f"Settings synced to {n} photo{'s' if n != 1 else ''}.")

    # picker / view toggles ------------------------------------------------------
    def toggle_picker(self):
        if self.src is None:
            return
        self.picking = not self.picking
        self._draw_picker()
        self.view.configure(cursor="crosshair" if self.picking else "")
        self.status.configure(text="Click a neutral grey or white area to set white balance." if self.picking else "")

    def toggle_before(self):
        if self.src is None:
            return
        self.before = not self.before
        self.btn_before.set_active(self.before)
        self.request_render()

    def toggle_zoom(self, at=None):
        if self.src is None:
            return
        if self.view_mode == "fit":
            self.view_mode = "1:1"
            if at is not None:
                self.center = at
        else:
            self.view_mode = "fit"
        self.btn_zoom.configure(text="100%" if self.view_mode == "1:1" else "Fit")
        self.request_render()

    def toggle_clip(self, which=None):
        if which in (None, "lo"):
            self.clip_lo = not self.clip_lo if which else not (self.clip_lo and self.clip_hi)
        if which in (None, "hi"):
            self.clip_hi = not self.clip_hi if which else self.clip_lo
        self.hist.redraw()
        self.request_render()

    # ------------------------------------------------------------------ rendering
    def request_render(self):
        if self.src is None or not self.engine_ready.is_set():
            return
        src = self.src
        p = src.default_params() if self.before else self.p.copy()
        mode = None
        if self.drag_slider is not None and self.alt and not self.before:
            mode = D.OVERLAY_FOR.get(self.drag_slider.name)
        clips = (self.clip_lo, self.clip_hi) if mode is None else (False, False)
        cw, ch = max(64, self.view.winfo_width()), max(64, self.view.winfo_height())
        view_mode, center, before = self.view_mode, self.center, self.before
        # while something is being dragged, render a lighter preview; full quality on release
        draft = self.drag_slider is not None or (self._pan is not None and self._pan[3])
        self.job_id += 1
        jid = self.job_id
        hist_cache = self._hist_cache

        def job():
            t0 = time.perf_counter()
            res = {"id": jid, "src": src, "before": before, "mode": mode, "params": p, "draft": draft}
            if view_mode == "fit":
                e, ov, f = D.render_fit(src, p, cw, ch, mode, clips, draft=draft)
                img8 = D.to_u8(e)
                res["hist"] = D.histogram(img8, 2)
                disp = ov if ov is not None else img8
                s = min(cw / src.W, ch / src.H, 1.0)
                dw, dh = max(1, round(src.W * s)), max(1, round(src.H * s))
                im = Image.fromarray(disp)
                if im.size != (dw, dh):
                    im = im.resize((dw, dh), Image.BILINEAR)
                res.update(view="fit", image=im, img8=img8, f=f, scale=s, size=(dw, dh), thumb_src=img8)
            else:
                w, h = min(cw, src.W), min(ch, src.H)
                y0 = int(round(center[1] * src.H - h / 2))
                x0 = int(round(center[0] * src.W - w / 2))
                y0, x0 = min(max(y0, 0), src.H - h), min(max(x0, 0), src.W - w)
                f = 2 if draft and w * h > 1.5e6 else 1
                e, ov = D.render_crop(src, p, y0, x0, h, w, mode, clips, f=f, fast=draft)
                img8 = D.to_u8(e)
                disp = ov if ov is not None else img8
                key = (id(src), p.key())
                if hist_cache is not None and hist_cache[0] == key:
                    res["hist"] = hist_cache[1]
                else:
                    he, _, _ = D.render_fit(src, p, 700, 700, draft=draft)
                    res["hist"] = D.histogram(D.to_u8(he), 1)
                res["hist_key"] = key
                im = Image.fromarray(disp)
                if f > 1:
                    im = im.resize((w, h), Image.BILINEAR)
                res.update(view="1:1", image=im, img8=img8, f=f, origin=(x0, y0), size=(w, h))
            res["ms"] = (time.perf_counter() - t0) * 1000
            return res
        self.worker.submit(job)

    def _on_render(self, res):
        if "error" in res:
            self.status.configure(text="Render failed: " + res["error"])
            return
        if res["src"] is not self.src:
            return
        cw, ch = self.view.winfo_width(), self.view.winfo_height()
        self.photo = ImageTk.PhotoImage(res["image"])
        self.view.itemconfigure(self.img_item, image=self.photo)
        w, h = res["size"]
        ox, oy = max(0, (cw - w) // 2), max(0, (ch - h) // 2)
        self.view.coords(self.img_item, ox, oy)
        res["offset"] = (ox, oy)
        self.last = res
        self._message("")
        if res.get("hist_key") is not None:
            self._hist_cache = (res["hist_key"], res["hist"])
        self.hist.set(res["hist"])
        badge = "Before" if res["before"] else ""
        if res["mode"]:
            badge = {"hi": "Highlight clipping", "lo": "Shadow clipping", "both": "Clipping",
                     "wb": "White balance (colour exaggerated)", "texture": "Texture detail",
                     "clarity": "Clarity detail", "dehaze": "Haze map", "sat": "Saturation (orange = out of gamut)",
                     "gray": "Luminance", "hp": "Sharpening edges", "mask": "Sharpening mask",
                     "chroma": "Colour noise"}.get(res["mode"], "")
        self._set_badge(badge)
        if self.thumb_dirty and res["view"] == "fit" and not res["before"] and not res["mode"] and not res["draft"]:
            self.thumb_dirty = False
            self._thumb_from(res)

    def _set_badge(self, text):
        S = self.S
        self.view.itemconfigure(self.badge, text=text)
        self.view.coords(self.badge, S(18), S(14))
        if text:
            x0, y0, x1, y1 = self.view.bbox(self.badge)
            self.view.coords(self.badge_bg, x0 - S(7), y0 - S(4), x1 + S(7), y1 + S(4))
            self.view.itemconfigure(self.badge_bg, state="normal")
        else:
            self.view.itemconfigure(self.badge_bg, state="hidden")
        self.view.tag_raise(self.badge_bg)
        self.view.tag_raise(self.badge)

    def _thumb_from(self, res):
        try:
            im = Image.fromarray(res["thumb_src"])
            im.thumbnail((240, 240), Image.BILINEAR)
            self.film.set_thumb(self.files[self.cur], im)
        except Exception:
            pass

    def _flush_thumb(self):
        if self.thumb_dirty and self.last is not None and self.last.get("view") == "fit" \
                and not self.last.get("before") and not self.last.get("mode"):
            self._thumb_from(self.last)
        self.thumb_dirty = False

    # ------------------------------------------------------------------ view events
    def _view_resized(self, e):
        if self._resize_after:
            self.after_cancel(self._resize_after)
        self._resize_after = self.after(120, self.request_render)
        self.view.coords(self.msg_item, e.width // 2, e.height // 2)

    def _to_image(self, x, y):
        """Canvas point -> full-res image coordinates (or None)."""
        r = self.last
        if r is None or self.src is None:
            return None
        ox, oy = r["offset"]
        w, h = r["size"]
        if not (0 <= x - ox < w and 0 <= y - oy < h):
            return None
        if r["view"] == "fit":
            return (x - ox) / r["scale"], (y - oy) / r["scale"]
        return r["origin"][0] + (x - ox), r["origin"][1] + (y - oy)

    def _view_press(self, e):
        self._pan = (e.x, e.y, self.center, False)

    def _view_drag(self, e):
        if self._pan is None or self.view_mode != "1:1" or self.src is None or self.picking:
            return
        x0, y0, c, _ = self._pan
        dx, dy = e.x - x0, e.y - y0
        if abs(dx) + abs(dy) < 3 and not self._pan[3]:
            return
        self._pan = (x0, y0, c, True)
        cx = min(max(c[0] - dx / self.src.W, 0.0), 1.0)
        cy = min(max(c[1] - dy / self.src.H, 0.0), 1.0)
        self.center = (cx, cy)
        r = self.last
        if r is not None and r["view"] == "1:1":
            w, h = r["size"]
            nx = min(max(int(round(cx * self.src.W - w / 2)), 0), self.src.W - w)
            ny = min(max(int(round(cy * self.src.H - h / 2)), 0), self.src.H - h)
            ox, oy = r["offset"]
            self.view.coords(self.img_item, ox + r["origin"][0] - nx, oy + r["origin"][1] - ny)
        self.request_render()

    def _view_release(self, e):
        pan, self._pan = self._pan, None
        if self.src is None:
            return
        if self.picking:
            pt = self._to_image(e.x, e.y)
            if pt is not None:
                self._pick_wb(*pt)
            return
        if pan is not None and pan[3]:
            self.request_render()
            return
        pt = self._to_image(e.x, e.y)
        if self.view_mode == "fit":
            if pt is not None:
                self.toggle_zoom((pt[0] / self.src.W, pt[1] / self.src.H))
        else:
            self.toggle_zoom()

    def _pick_wb(self, x, y):
        v = self.src.pixel(y, x, r=max(2, round(3 * self.src.W / 6000)))
        if self.src.is_raw and (v >= self.src.clip * 0.97).any():
            self.status.configure(text="That spot is clipped - pick a grey area that isn't pure white.")
            return
        prev = self.p
        t, n = self.src.wb_for_neutral(v)
        self._set_param(wb="Custom", temp=t, tint=n)
        self._commit(prev)
        self.picking = False
        self._draw_picker()
        self.view.configure(cursor="")
        self.status.configure(text="")
        self._sync_controls()
        self.request_render()

    def _view_motion(self, e):
        r = self.last
        pt = self._to_image(e.x, e.y)
        if pt is None or r is None:
            self._show_info()
            return
        img8 = r["img8"]
        if r["view"] == "fit":
            j = min(int(pt[0] / r["f"]), img8.shape[1] - 1)
            i = min(int(pt[1] / r["f"]), img8.shape[0] - 1)
        else:
            i = min(int((pt[1] - r["origin"][1]) / r["f"]), img8.shape[0] - 1)
            j = min(int((pt[0] - r["origin"][0]) / r["f"]), img8.shape[1] - 1)
        v = img8[i, j] / 2.55
        self.lbl_info.configure(text=f"R {v[0]:.1f}   G {v[1]:.1f}   B {v[2]:.1f} %")

    # ------------------------------------------------------------------ keys
    def handle_key(self, e):
        """Called by the app for key presses while this tab is visible.  Returns True if used."""
        if isinstance(e.widget, tk.Entry) or (hasattr(e.widget, "winfo_class") and e.widget.winfo_class() in ("TEntry", "Entry", "TCombobox")):
            return False
        ks = e.keysym
        ctrl = bool(e.state & 0x4)
        shift = bool(e.state & 0x1)
        if ks in ("Alt_L", "Alt_R"):
            self.alt_state(True)
            return True
        if ctrl and ks.lower() == "z":
            self.undo(redo=shift)
            return True
        if ctrl and ks.lower() == "y":
            self.undo(redo=True)
            return True
        if ctrl and shift and ks.lower() == "c":
            self.copy_settings()
            return True
        if ctrl and shift and ks.lower() == "v":
            self.paste_settings()
            return True
        if ctrl and shift and ks.lower() == "e":
            self.export_dialog()
            return True
        if ctrl and shift and ks.lower() == "r":
            self.reset_all()
            return True
        if ctrl and ks.lower() == "o":
            self.open_files()
            return True
        if ctrl:
            return False
        if ks == "backslash":
            self.toggle_before()
        elif ks.lower() == "j":
            self.toggle_clip()
        elif ks.lower() == "z":
            self.toggle_zoom()
        elif ks.lower() == "w":
            self.toggle_picker()
        elif ks == "Escape" and self.picking:
            self.toggle_picker()
        elif ks in ("Left", "Right") and self.files:
            self.select(min(max(self.cur + (1 if ks == "Right" else -1), 0), len(self.files) - 1))
        elif ks in ("Up", "Down") and self.hover_slider is not None:
            self.hover_slider.nudge((1 if ks == "Up" else -1) * (5 if shift else 1))
        else:
            return False
        return True

    def commit_entry(self):
        """Commit a slider value that is being typed (clicking elsewhere counts as Enter)."""
        if self.open_entry is not None:
            done = self.open_entry[1]
            self.open_entry = None
            done(True)

    def global_click(self, e):
        # the owning slider handles its own clicks (it commits before starting a drag)
        if self.open_entry is not None and e.widget not in self.open_entry[::2]:
            self.commit_entry()

    def handle_key_release(self, e):
        if e.keysym in ("Alt_L", "Alt_R"):
            self.alt_state(False)
            return True
        return False

    def wheel(self, e):
        w = self.root.winfo_containing(e.x_root, e.y_root)
        while w is not None:
            if w is self.right:
                self.scroll_canvas.yview_scroll(-1 if e.delta > 0 else 1, "units")
                return True
            if w is self.film:
                self.film.xview_scroll(-3 if e.delta > 0 else 3, "units")
                return True
            w = w.master
        return False

    # ------------------------------------------------------------------ export
    def export_dialog(self):
        if not self.files or self.exporting is not None:
            return
        ExportDialog(self)

    def start_export(self, items, opts):
        """items: [(path, Params or None)]."""
        cancel = threading.Event()
        self.exporting = cancel
        self._update_controls()
        self.btn_cancel_export.pack(side="right", padx=self.S(4), pady=self.S(9))
        cur_src = self.src
        total = len(items)

        def run():
            t0 = time.perf_counter()
            state = {"done": 0, "started": 0, "errors": [], "last_dir": None}
            lock = threading.Lock()

            def on_start(path):
                with lock:
                    state["started"] += 1
                    k = state["started"]
                self.q.put(("export", ("progress", k - 1, total, path.name)))

            def on_result(path, dst, n, err):
                with lock:
                    if err:
                        state["errors"].append(f"{path.name}: {err}")
                    elif n is not None:
                        state["done"] += 1
                        state["last_dir"] = dst.parent

            jobs = [(path, p, cur_src if cur_src is not None and cur_src.path == path else None)
                    for path, p in items]
            try:
                D.export_batch(jobs, opts, resolve=self._resolve, cancel=cancel,
                               on_start=on_start, on_result=on_result)
            except Exception as e:
                state["errors"].append(f"{type(e).__name__}: {e}")
            self.q.put(("export", ("done", state["done"], total, state["errors"], state["last_dir"],
                                   time.perf_counter() - t0, cancel.is_set())))
        threading.Thread(target=run, daemon=True, name="nef2tif-export").start()

    def _on_export_progress(self, msg):
        if msg[0] == "progress":
            _, done, total, name = msg
            self.status.configure(text=f"Exporting {done + 1} of {total}:  {name}")
            return
        _, done, total, errors, last_dir, secs, cancelled = msg
        self.exporting = None
        self.btn_cancel_export.pack_forget()
        self._update_controls()
        self.last_export_dir = last_dir
        txt = (f"Export cancelled - {done} of {total} saved." if cancelled else
               f"Exported {done} photo{'s' if done != 1 else ''} in {secs:.1f} s.")
        self.status.configure(text=txt)
        if errors:
            messagebox.showwarning("Export", "Some photos could not be exported:\n\n" + "\n".join(errors[:20]),
                                   parent=self.root)
        elif done and last_dir is not None and not cancelled:
            if messagebox.askyesno("Export finished", f"{txt}\n\nOpen the folder?", parent=self.root):
                os.startfile(last_dir)

    def _cancel_export(self):
        if self.exporting is not None:
            self.exporting.set()
            self.status.configure(text="Cancelling export…")

    def busy(self):
        return self.exporting is not None


def Params_default(raw):
    if raw:
        return D.Params(sharp_amount=40, nr_color=25)
    return D.Params()


EXPORT_FORMATS = [("TIFF  (16-bit, lossless - like the Convert tab)", "tiff"),
                  ("JPEG  (8-bit, for sharing and the web)", "jpeg")]
EXPORT_SPACES = [("sRGB  (screens, web - most compatible)", "srgb"),
                 ("Adobe RGB  (wide gamut, print)", "adobe"),
                 ("ProPhoto RGB  (widest, for heavy editing)", "prophoto")]
EXPORT_COMPRESSION = [("None  (fastest)", False), ("ZIP  (about 25% smaller, slower)", True)]


class ExportDialog(tk.Toplevel):
    def __init__(self, ed):
        super().__init__(ed.root, bg=PANEL)
        self.ed = ed
        S = ed.S
        s = ed.s
        self.title("Export")
        self.transient(ed.root)
        self.resizable(False, False)
        lab = dict(bg=PANEL, fg=TEXT, font=("Segoe UI", 9), anchor="w")
        rb = dict(bg=PANEL, fg=TEXT, selectcolor=TRACK, activebackground=PANEL, activeforeground=BRIGHT,
                  font=("Segoe UI", 9), anchor="w", highlightthickness=0)
        cb = dict(bg=PANEL, fg=TEXT, selectcolor=TRACK, activebackground=PANEL, activeforeground=BRIGHT,
                  font=("Segoe UI", 9), highlightthickness=0)
        pad = dict(padx=S(16))

        n = len(ed.files)
        tk.Label(self, text="Export", bg=PANEL, fg=BRIGHT, font=("Segoe UI Semibold", 12)).pack(
            anchor="w", pady=(S(14), S(8)), **pad)
        self.var_scope = tk.StringVar(value="all" if n > 1 and s.get("exp_scope") == "all" else "one")
        if ed.src is not None:
            tk.Radiobutton(self, text=f"This photo  ({ed.files[ed.cur].name})", variable=self.var_scope,
                           value="one", **rb).pack(fill="x", **pad)
        else:
            self.var_scope.set("all")
        if n > 1 or ed.src is None:
            tk.Radiobutton(self, text=f"All {n} photos in the filmstrip", variable=self.var_scope,
                           value="all", **rb).pack(fill="x", **pad)

        # format / colour space / compression or quality
        grid = tk.Frame(self, bg=PANEL)
        grid.pack(fill="x", pady=(S(12), 0), **pad)
        grid.columnconfigure(1, weight=1)
        fmt = s.get("exp_format", "tiff")
        self.var_fmt = tk.StringVar(value=next((l for l, k in EXPORT_FORMATS if k == fmt), EXPORT_FORMATS[0][0]))
        sp = s.get("exp_space", s.get("colorspace", "srgb"))
        self.var_space = tk.StringVar(value=next((l for l, k in EXPORT_SPACES if k == sp), EXPORT_SPACES[0][0]))
        zp = bool(s.get("exp_compress", s.get("compress", False)))
        self.var_comp = tk.StringVar(value=next((l for l, k in EXPORT_COMPRESSION if k == zp),
                                                EXPORT_COMPRESSION[0][0]))
        rows = [("Format", self.var_fmt, [l for l, _ in EXPORT_FORMATS]),
                ("Color space", self.var_space, [l for l, _ in EXPORT_SPACES])]
        for r, (text, var, values) in enumerate(rows):
            tk.Label(grid, text=text, width=11, **lab).grid(row=r, column=0, sticky="w", pady=S(3))
            om = _dark_menu(grid, var, values, lambda v: self._refresh())
            om.grid(row=r, column=1, sticky="ew", pady=S(3))
        # TIFF: compression
        self.lbl_comp = tk.Label(grid, text="Compression", width=11, **lab)
        self.om_comp = _dark_menu(grid, self.var_comp, [l for l, _ in EXPORT_COMPRESSION], lambda v: None)
        # JPEG: quality
        self.lbl_q = tk.Label(grid, text="Quality", width=11, **lab)
        self.var_q = tk.IntVar(value=int(s.get("exp_quality", 90)))
        self.scale_q = tk.Frame(grid, bg=PANEL)
        tk.Scale(self.scale_q, from_=10, to=100, orient="horizontal", variable=self.var_q, showvalue=False,
                 bg=THUMB, troughcolor=TRACK, highlightthickness=0, bd=0, sliderrelief="flat",
                 activebackground=THUMB_HOT, length=S(300), width=S(12), sliderlength=S(14)).pack(side="left")
        tk.Label(self.scale_q, textvariable=self.var_q, bg=PANEL, fg=BRIGHT, width=4,
                 font=("Segoe UI", 9)).pack(side="left", padx=(S(8), 0))
        self.grid_row = 2
        self.grid = grid

        tk.Label(self, text="Save to", **lab).pack(fill="x", pady=(S(12), S(2)), **pad)
        self.var_mode = tk.StringVar(value=s.get("exp_mode", "next"))
        self.rb_next = tk.Radiobutton(self, text="", variable=self.var_mode, value="next",
                                      command=self._refresh, **rb)
        self.rb_next.pack(fill="x", **pad)
        tk.Radiobutton(self, text="This folder:", variable=self.var_mode, value="dir", command=self._refresh,
                       **rb).pack(fill="x", **pad)
        drow = tk.Frame(self, bg=PANEL)
        drow.pack(fill="x", pady=(S(2), 0), **pad)
        self.var_dir = tk.StringVar(value=s.get("exp_dir", ""))
        self.ent_dir = tk.Entry(drow, textvariable=self.var_dir, width=46, bg=TRACK, fg=BRIGHT,
                                insertbackground=BRIGHT, relief="flat", disabledbackground="#262626",
                                font=("Segoe UI", 9))
        self.ent_dir.pack(side="left", fill="x", expand=True, ipady=S(3))
        self.btn_browse = FlatButton(drow, "Browse…", self._browse, small=True)
        self.btn_browse.pack(side="left", padx=(S(6), 0))

        srow = tk.Frame(self, bg=PANEL)
        srow.pack(fill="x", pady=(S(12), 0), **pad)
        self.var_resize = tk.BooleanVar(value=bool(s.get("exp_resize", False)))
        tk.Checkbutton(srow, text="Resize: long edge", variable=self.var_resize, command=self._refresh,
                       **cb).pack(side="left")
        self.var_long = tk.StringVar(value=str(s.get("exp_long", 2048)))
        self.ent_long = tk.Entry(srow, textvariable=self.var_long, width=7, bg=TRACK, fg=BRIGHT,
                                 insertbackground=BRIGHT, relief="flat", disabledbackground="#262626",
                                 font=("Segoe UI", 9), justify="right")
        self.ent_long.pack(side="left", padx=S(6), ipady=S(2))
        tk.Label(srow, text="pixels", bg=PANEL, fg=DIM, font=("Segoe UI", 9)).pack(side="left")
        self.var_meta = tk.BooleanVar(value=bool(s.get("exp_meta", True)))
        tk.Checkbutton(self, text="Include camera metadata (EXIF, GPS)", variable=self.var_meta, anchor="w",
                       **cb).pack(fill="x", pady=(S(6), 0), **pad)
        self.var_over = tk.BooleanVar(value=bool(s.get("exp_overwrite", False)))
        self.cb_over = tk.Checkbutton(self, text="", variable=self.var_over, anchor="w", **cb)
        self.cb_over.pack(fill="x", **pad)
        self.lbl_note = tk.Label(self, text="", bg=PANEL, fg="#777777", font=("Segoe UI", 8), anchor="w",
                                 justify="left")
        self.lbl_note.pack(fill="x", pady=(S(8), 0), **pad)

        brow = tk.Frame(self, bg=PANEL)
        brow.pack(fill="x", pady=S(14), **pad)
        FlatButton(brow, "Export", self._ok, accent=True).pack(side="right")
        FlatButton(brow, "Cancel", self.destroy).pack(side="right", padx=S(8))
        self.bind("<Return>", lambda e: self._ok())
        self.bind("<Escape>", lambda e: self.destroy())
        self._refresh()
        self.update_idletasks()
        w, h = self.winfo_reqwidth() + S(8), self.winfo_reqheight()
        x = ed.root.winfo_rootx() + (ed.root.winfo_width() - w) // 2
        y = ed.root.winfo_rooty() + (ed.root.winfo_height() - h) // 3
        self.geometry(f"{w}x{h}+{max(0, x)}+{max(0, y)}")
        self.grab_set()
        self.focus_set()

    def _fmt(self):
        return dict(EXPORT_FORMATS)[self.var_fmt.get()]

    def _refresh(self):
        fmt = self._fmt()
        S = self.ed.S
        r = self.grid_row
        for w in (self.lbl_comp, self.om_comp, self.lbl_q, self.scale_q):
            w.grid_forget()
        if fmt == "tiff":
            self.lbl_comp.grid(row=r, column=0, sticky="w", pady=S(3))
            self.om_comp.grid(row=r, column=1, sticky="ew", pady=S(3))
        else:
            self.lbl_q.grid(row=r, column=0, sticky="w", pady=S(3))
            self.scale_q.grid(row=r, column=1, sticky="w", pady=S(3))
        name = D.FORMATS[fmt][1]
        self.rb_next.configure(text=f'A "{name}" folder next to the originals')
        self.cb_over.configure(text=f"Overwrite existing {name} files (otherwise add a number)")
        sp = dict(EXPORT_SPACES)[self.var_space.get()]
        note = ("16 bits per channel" if fmt == "tiff" else "8 bits per channel") + \
            ", full resolution unless resized, with your edits, sharpening and noise reduction."
        if fmt == "jpeg" and sp == "prophoto":
            note += "\nProPhoto in an 8-bit JPEG can show banding; TIFF is better for ProPhoto."
        self.lbl_note.configure(text=note)
        custom = self.var_mode.get() == "dir"
        self.ent_dir.configure(state="normal" if custom else "disabled")
        self.btn_browse.set_enabled(custom)
        self.ent_long.configure(state="normal" if self.var_resize.get() else "disabled")
        try:
            self.update_idletasks()
            self.geometry(f"{self.winfo_reqwidth() + S(8)}x{self.winfo_reqheight()}")
        except tk.TclError:
            pass

    def _browse(self):
        d = filedialog.askdirectory(title="Save exported photos to", initialdir=self.var_dir.get() or None,
                                    parent=self)
        if d:
            self.var_dir.set(os.path.normpath(d))

    def _ok(self):
        ed = self.ed
        out_dir = None
        if self.var_mode.get() == "dir":
            out_dir = self.var_dir.get().strip()
            if not out_dir:
                messagebox.showinfo("Export", "Choose a folder first.", parent=self)
                return
        long_edge = None
        if self.var_resize.get():
            try:
                long_edge = int(self.var_long.get())
                if long_edge < 16:
                    raise ValueError
            except ValueError:
                messagebox.showinfo("Export", "Enter the long edge in pixels (e.g. 2048).", parent=self)
                return
        opts = D.ExportOptions(format=self._fmt(), colorspace=dict(EXPORT_SPACES)[self.var_space.get()],
                               quality=int(self.var_q.get()), compress=dict(EXPORT_COMPRESSION)[self.var_comp.get()],
                               out_dir=out_dir, long_edge=long_edge,
                               metadata=bool(self.var_meta.get()), overwrite=bool(self.var_over.get()))
        if self.var_scope.get() == "one" and ed.src is not None:
            items = [(ed.files[ed.cur], ed.params.get(ed.files[ed.cur]))]
        else:
            items = [(f, ed.params.get(f)) for f in ed.files]
        ed.s.update(exp_scope=self.var_scope.get(), exp_mode=self.var_mode.get(), exp_dir=self.var_dir.get(),
                    exp_format=opts.format, exp_space=opts.colorspace, exp_compress=opts.compress,
                    exp_quality=opts.quality, exp_resize=bool(self.var_resize.get()),
                    exp_long=self.var_long.get(), exp_meta=opts.metadata, exp_overwrite=opts.overwrite)
        ed.save_settings(ed.s)
        self.destroy()
        ed.start_export(items, opts)
