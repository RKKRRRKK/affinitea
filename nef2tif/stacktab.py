"""Stack tab: merge a focus stack (NEF, TIFF or JPEG) into one sharp picture.

Drop the photos (or a folder), press Stack.  The engine (stack.py) reads and aligns them, then merges
them with a PMax-style pyramid method; the picture builds up in the view while it works.  Afterwards
the result can be looked at 100% (click, drag), shown as a depth map (D), and opened in the Edit tab.
All the work happens on a background thread; this file is only the UI.
"""
import os
import queue
import threading
import time
import tkinter as tk
import traceback
from pathlib import Path
from tkinter import filedialog

import numpy as np
from PIL import Image, ImageTk

from . import stack
from .editor import (ACCENT, BG, BRIGHT, DIM, PANEL, SEP, TEXT, TRACK, VIEW_BG, FlatButton, _dark_menu, _set_menu)
from .photograph import BAD, GOOD, WARN, in_onedrive

LOOKS = [("Camera  (like NX Studio)", "camera"), ("Neutral  (flat)", "neutral")]
SPACES = [("sRGB", "srgb"), ("Adobe RGB", "adobe"), ("ProPhoto RGB", "prophoto")]
SAVE_MODES = [('A "Stacked" folder next to the photos', "next"), ("Another folder…", "dir")]
TYPE_ORDER = [("NEF", stack.RAW_EXTS), ("TIFF", {".tif", ".tiff"}), ("JPEG", {".jpg", ".jpeg"})]
PHASES = {"read": "Reading", "align": "Aligning", "merge": "Merging", "save": "Saving"}
WEIGHTS = {"read": (0.0, 0.32), "align": (0.32, 0.35), "merge": (0.35, 0.97), "save": (0.97, 1.0)}
EMPTY_TEXT = ("Drop a focus stack here\n\nNEF, TIFF or JPEG photos of one subject focused at different depths, "
              "or the folder they are in.\nNEF files are used directly: no need to convert them first.")
VIEW_HINT = "Click: 100% there / whole picture    Drag: move around    D: depth map"


def _fmt_secs(s):
    s = int(round(s))
    return f"{s} s" if s < 60 else f"{s // 60} min {s % 60:02d} s"


def _kind(path):
    ext = Path(path).suffix.lower()
    return next((name for name, exts in TYPE_ORDER if ext in exts), "")


class StackTab(tk.Frame):
    def __init__(self, parent, root, settings, save_settings, open_in_editor=None):
        super().__init__(parent, bg=BG)
        self.root = root
        self.s = settings
        self.save_settings = save_settings
        self.open_in_editor = open_in_editor
        scale = root.winfo_fpixels("1i") / 96.0
        self.S = lambda v: int(round(v * scale))

        self.q = queue.Queue()
        self.files = []               # the stack, in focus (file name) order
        self.skipped = ""             # what find left out, said in the summary
        self.first = self.last = 0    # the range used
        self.running = False
        self.cancel = threading.Event()
        self.t0 = 0.0
        self.phase = None
        self.phase_t0 = 0.0
        self.live = None              # PIL picture of the merge so far (small)
        self.live_size = (0, 0)       # ...and the full size it stands for
        self.result = None            # dict: path, full (PIL, 8-bit), depth (PIL), ends, seconds, n
        self.show_depth = False
        self.zoom = None              # None: whole picture; (x, y): 100% centred on that image point
        self._fit = None              # (key, picture scaled to fit)
        self._drag = None
        self._redraw_due = False
        self.photo = None
        self.img_box = None

        self.var_align = tk.BooleanVar(value=bool(self.s.get("stack_align", True)))
        lk = self.s.get("stack_look", self.s.get("look", "camera"))
        self.var_look = tk.StringVar(value=next((l for l, k in LOOKS if k == lk), LOOKS[0][0]))
        sp = self.s.get("stack_space", self.s.get("colorspace", "srgb"))
        self.var_space = tk.StringVar(value=next((l for l, k in SPACES if k == sp), SPACES[0][0]))
        md = self.s.get("stack_mode", "next")
        self.var_mode = tk.StringVar(value=next((l for l, k in SAVE_MODES if k == md), SAVE_MODES[0][0]))
        self.out_dir = self.s.get("stack_dir", "")

        self._build()
        self._refresh()
        self.after(40, self._poll)
        # load the stacking kernels in the background (a few seconds only the very first time)
        self.after(3000, lambda: threading.Thread(target=_warm, daemon=True, name="affinitea-stack-warm").start())

    # ------------------------------------------------------------------ layout
    def _btn(self, parent, text, command, accent=False, size=10, padx=12, pady=4, bold=False):
        b = FlatButton(parent, text, command, accent=accent)
        b.configure(font=("Segoe UI Semibold" if bold else "Segoe UI", size), padx=self.S(padx), pady=self.S(pady))
        return b

    def _label(self, parent, text, width=None, fg=TEXT, font=("Segoe UI", 10), **kw):
        return tk.Label(parent, text=text, bg=PANEL, fg=fg, font=font, width=width, anchor="w", **kw)

    def _section(self, parent, num, title, divider=True):
        S = self.S
        if divider:
            tk.Frame(parent, bg=SEP, height=1).pack(fill="x", pady=(S(12), 0))
        f = tk.Frame(parent, bg=PANEL)
        f.pack(fill="x", padx=S(16), pady=(S(12), S(8)))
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

    def _menu(self, parent, var, values, command):
        om = _dark_menu(parent, var, values, command)
        om.configure(font=("Segoe UI", 10), pady=self.S(3))
        om["menu"].configure(font=("Segoe UI", 10))
        return om

    def _build(self):
        S = self.S
        right = tk.Frame(self, bg=PANEL, width=S(390))
        right.pack(side="right", fill="y")
        right.pack_propagate(False)
        self._build_actions(right)
        inner = tk.Frame(right, bg=PANEL)
        inner.pack(fill="both", expand=True)

        # 1 Photos
        self._section(inner, 1, "Photos", divider=False)
        b = self._body(inner)
        r = tk.Frame(b, bg=PANEL)
        r.pack(fill="x")
        for c in range(3):
            r.columnconfigure(c, weight=1, uniform="a")
        self.btn_files = self._btn(r, "Add files…", self.pick_files, size=9, padx=6)
        self.btn_files.grid(row=0, column=0, sticky="ew", padx=(0, S(3)))
        self.btn_folder = self._btn(r, "Add folder…", self.pick_folder, size=9, padx=6)
        self.btn_folder.grid(row=0, column=1, sticky="ew", padx=S(3))
        self.btn_clear = self._btn(r, "Clear", self.clear, size=9, padx=6)
        self.btn_clear.grid(row=0, column=2, sticky="ew", padx=(S(3), 0))
        self.lbl_files = self._label(b, "", justify="left")
        self.lbl_files.pack(fill="x", pady=(S(10), 0))
        self.lbl_where = self._label(b, "", fg=DIM, font=("Segoe UI", 9), justify="left")
        self.lbl_where.pack(fill="x")
        right.bind("<Configure>", lambda e: [w.configure(wraplength=max(100, e.width - S(40)))
                                             for w in (self.lbl_files, self.lbl_where, self.lbl_next)])
        self.range_rows = []
        self.var_first, self.var_last = tk.StringVar(), tk.StringVar()
        for text, var, which in (("From", self.var_first, "first"), ("To", self.var_last, "last")):
            r = tk.Frame(b, bg=PANEL)
            self._label(r, text, width=6).pack(side="left")
            om = self._menu(r, var, [""], lambda v, w=which: self._range_chosen(w, v))
            om.pack(side="left", fill="x", expand=True)
            self.range_rows.append((r, om, var, which))
        self.lbl_range = self._label(b, "", fg=DIM, font=("Segoe UI", 9))

        # 2 Options
        self._section(inner, 2, "Options")
        b = self._body(inner)
        cb = dict(bg=PANEL, fg=TEXT, selectcolor=TRACK, activebackground=PANEL, activeforeground=BRIGHT,
                  font=("Segoe UI", 10), highlightthickness=0, anchor="w")
        self.cb_align = tk.Checkbutton(b, text="Align the photos", variable=self.var_align,
                                       command=self._options_changed, **cb)
        self.cb_align.pack(fill="x")
        self._label(b, "Shift, rotation, scale (focus breathing) and brightness. Turn it off only for "
                       "photos that are already aligned.", fg=DIM, font=("Segoe UI", 9), justify="left",
                    wraplength=S(340)).pack(fill="x", padx=(S(24), 0))
        self.raw_box = tk.Frame(b, bg=PANEL)
        self.raw_box.pack(fill="x", pady=(S(10), 0))
        self._label(self.raw_box, "NEF files are developed like the Convert tab:", fg=DIM,
                    font=("Segoe UI", 9)).pack(fill="x")
        r = tk.Frame(self.raw_box, bg=PANEL)
        r.pack(fill="x", pady=(S(4), 0))
        self._label(r, "Look", width=8).pack(side="left")
        self.om_look = self._menu(r, self.var_look, [l for l, _ in LOOKS], lambda v: self._options_changed())
        self.om_look.pack(side="left", fill="x", expand=True)
        r = tk.Frame(self.raw_box, bg=PANEL)
        r.pack(fill="x", pady=(S(4), 0))
        self._label(r, "Colour", width=8).pack(side="left")
        self.om_space = self._menu(r, self.var_space, [l for l, _ in SPACES], lambda v: self._options_changed())
        self.om_space.pack(side="left", fill="x", expand=True)

        # 3 Save
        self._section(inner, 3, "Save")
        b = self._body(inner)
        r = tk.Frame(b, bg=PANEL)
        r.pack(fill="x")
        self._label(r, "Save to", width=8).pack(side="left")
        self.om_mode = self._menu(r, self.var_mode, [l for l, _ in SAVE_MODES], self._mode_chosen)
        self.om_mode.pack(side="left", fill="x", expand=True)
        self.dir_row = r = tk.Frame(b, bg=PANEL)
        r.pack(fill="x", pady=(S(6), 0))
        self._label(r, "Folder", width=8).pack(side="left")
        self.btn_dir = self._btn(r, "Change…", self.choose_dir, size=9, padx=10, pady=2)
        self.btn_dir.pack(side="right")
        self.lbl_dir = self._label(r, "")
        self.lbl_dir.pack(side="left", fill="x", expand=True)
        self.lbl_next = self._label(b, "", fg=DIM, font=("Segoe UI", 9), justify="left")
        self.lbl_next.pack(fill="x", pady=(S(6), 0))

        # the picture
        mid = tk.Frame(self, bg=VIEW_BG)
        mid.pack(side="left", fill="both", expand=True)
        bar = tk.Frame(mid, bg="#202020")
        bar.pack(side="bottom", fill="x")
        tools = tk.Frame(bar, bg="#202020")
        tools.pack(fill="x", padx=S(12), pady=(S(8), S(2)))
        self.btn_result = self._btn(tools, "Result", lambda: self.set_depth(False))
        self.btn_result.pack(side="left")
        self.btn_depth = self._btn(tools, "Depth map", lambda: self.set_depth(True))
        self.btn_depth.pack(side="left", padx=(1, 0))
        self.lbl_hint = tk.Label(tools, text="", bg="#202020", fg="#777777", font=("Segoe UI", 9))
        self.lbl_hint.pack(side="right")
        self.msg = tk.Label(bar, text="", bg="#202020", fg=DIM, font=("Segoe UI", 10), anchor="w", justify="left")
        self.msg.pack(fill="x", padx=S(12), pady=(S(4), S(8)))
        bar.bind("<Configure>", lambda e: self.msg.configure(wraplength=max(200, e.width - S(30))))
        self.view = tk.Canvas(mid, bg=VIEW_BG, highlightthickness=0, bd=0)
        self.view.pack(fill="both", expand=True)
        self.img_item = self.view.create_image(0, 0, anchor="nw", state="hidden")
        self.center_item = self.view.create_text(0, 0, text=EMPTY_TEXT, fill=DIM, font=("Segoe UI", 13),
                                                 justify="center")
        self.badge_bg = self.view.create_rectangle(0, 0, 0, 0, fill="#111111", outline="", state="hidden")
        self.badge = self.view.create_text(0, 0, text="", fill=BRIGHT, anchor="nw", font=("Segoe UI Semibold", 13),
                                           state="hidden")
        self.view.bind("<Configure>", self._view_resized)
        self.view.bind("<ButtonPress-1>", self._press)
        self.view.bind("<B1-Motion>", self._drag_to)
        self.view.bind("<ButtonRelease-1>", self._release)

    def _build_actions(self, parent):
        S = self.S
        act = tk.Frame(parent, bg=PANEL)
        act.pack(side="bottom", fill="x")
        tk.Frame(act, bg=SEP, height=1).pack(fill="x")
        self.prog = tk.Canvas(act, height=S(6), bg=TRACK, highlightthickness=0)
        self.prog.pack(fill="x", padx=S(16), pady=(S(14), S(4)))
        self.prog_bar = self.prog.create_rectangle(0, 0, 0, S(6), fill=ACCENT, outline="")
        self._frac = 0.0
        self.prog.bind("<Configure>", lambda e: self._progress(self._frac, self.lbl_prog.cget("text")))
        self.lbl_prog = tk.Label(act, text="", bg=PANEL, fg=DIM, font=("Segoe UI", 10), anchor="w")
        self.lbl_prog.pack(fill="x", padx=S(16))
        self.btn_go = self._btn(act, "Stack", self.start_or_stop, accent=True, size=12, pady=9, bold=True)
        self.btn_go.pack(fill="x", padx=S(16), pady=(S(8), S(8)))
        r = tk.Frame(act, bg=PANEL)
        r.pack(fill="x", padx=S(16), pady=(0, S(14)))
        for c in range(2):
            r.columnconfigure(c, weight=1, uniform="a")
        self.btn_open = self._btn(r, "Open folder", self.open_folder, size=9, padx=6)
        self.btn_open.grid(row=0, column=0, sticky="ew", padx=(0, S(3)))
        self.btn_edit = self._btn(r, "Open in Edit", self.edit_result, size=9, padx=6)
        self.btn_edit.grid(row=0, column=1, sticky="ew", padx=(S(3), 0))

    # ------------------------------------------------------------------ tab life
    def on_show(self):
        self.focus_set()

    def busy(self):
        return self.running

    def shutdown(self):
        self.cancel.set()
        self._save_options()

    # ------------------------------------------------------------------ the photos
    def add_paths(self, paths):
        """A new stack: files and/or folders.  Replaces the photos there were."""
        if self.running:
            self._message("Wait for the stack to finish (or stop it) before adding photos.", WARN)
            return
        self.root.configure(cursor="watch")
        self.root.update_idletasks()
        try:
            found = stack.find_images(paths)
        finally:
            self.root.configure(cursor="")
        if not found:
            self._message("No NEF, TIFF or JPEG photos there.", WARN)
            return
        # one kind only: raw+JPEG shooting or a converter's output next to the NEFs would double the stack
        kinds = {}
        for f in found:
            kinds.setdefault(_kind(f), []).append(f)
        use = next(k for k, _ in TYPE_ORDER if k in kinds)
        others = [f"{len(v)} {k}" for k, v in kinds.items() if k != use]
        self.files = kinds[use]
        self.skipped = f" (left out: {', '.join(others)})" if others else ""
        self.first, self.last = 0, len(self.files) - 1
        self.result = None
        self.live = None
        self.zoom = None
        self.show_depth = False
        self.s["stack_last_in"] = str(self.files[0].parent)
        self._fill_range_menus()
        self._message("")
        self._progress(0, "")
        self._refresh()
        self._show()

    def pick_files(self):
        fs = filedialog.askopenfilenames(
            title="Choose the photos of one focus stack", initialdir=self.s.get("stack_last_in") or None,
            filetypes=[("Photos", "*.nef *.NEF *.nrw *.NRW *.tif *.TIF *.tiff *.TIFF *.jpg *.JPG *.jpeg *.JPEG"),
                       ("All files", "*.*")])
        if fs:
            self.add_paths(fs)

    def pick_folder(self):
        d = filedialog.askdirectory(title="Choose the folder of one focus stack",
                                    initialdir=self.s.get("stack_last_in") or None)
        if d:
            self.add_paths([d])

    def clear(self):
        if self.running:
            return
        self.files, self.result, self.live, self.zoom = [], None, None, None
        self._fill_range_menus()
        self._message("")
        self._progress(0, "")
        self._refresh()
        self._show()

    def _fill_range_menus(self):
        names = [f.name for f in self.files] or [""]
        for r, om, var, which in self.range_rows:
            _set_menu(om, var, names, lambda v, w=which: self._range_chosen(w, v))
        self.var_first.set(names[self.first] if self.files else "")
        self.var_last.set(names[self.last] if self.files else "")
        show = len(self.files) > 2
        for r, *_ in self.range_rows:
            if show:
                r.pack(fill="x", pady=(self.S(6), 0))
            else:
                r.pack_forget()
        if show:
            self.lbl_range.pack(fill="x", pady=(self.S(4), 0))
        else:
            self.lbl_range.pack_forget()

    def _range_chosen(self, which, name):
        names = [f.name for f in self.files]
        if name not in names:
            return
        i = names.index(name)
        if which == "first":
            self.first = i
            self.last = max(self.last, i)
        else:
            self.last = i
            self.first = min(self.first, i)
        self.var_first.set(names[self.first])
        self.var_last.set(names[self.last])
        self._refresh()

    def chosen(self):
        return self.files[self.first:self.last + 1]

    # ------------------------------------------------------------------ options
    def _stack_options(self):
        return stack.Options(align=bool(self.var_align.get()),
                             look=dict(LOOKS)[self.var_look.get()],
                             colorspace=dict(SPACES)[self.var_space.get()])

    def _save_options(self):
        o = self._stack_options()
        self.s.update(stack_align=o.align, stack_look=o.look, stack_space=o.colorspace,
                      stack_mode=dict(SAVE_MODES)[self.var_mode.get()], stack_dir=self.out_dir)
        self.save_settings(self.s)

    def _options_changed(self):
        self._save_options()
        self._refresh()

    def _mode_chosen(self, label):
        if dict(SAVE_MODES)[label] == "dir" and not self.out_dir:
            self.choose_dir()
            if not self.out_dir:
                self.var_mode.set(SAVE_MODES[0][0])
        self._save_options()
        self._refresh()

    def choose_dir(self):
        d = filedialog.askdirectory(title="Save stacked pictures to",
                                    initialdir=self.out_dir or self.s.get("stack_last_in") or None)
        if d:
            self.out_dir = os.path.normpath(d)
            self.var_mode.set(SAVE_MODES[1][0])
            self._save_options()
            self._refresh()

    def _target_dir(self):
        return self.out_dir if dict(SAVE_MODES)[self.var_mode.get()] == "dir" and self.out_dir else None

    # ------------------------------------------------------------------ stacking
    def start_or_stop(self):
        if self.running:
            self.cancel.set()
            self._progress(None, "Stopping…")
            self._refresh()
            return
        paths = self.chosen()
        if len(paths) < 2:
            return
        self._save_options()
        try:
            out = stack.default_output(paths, self._target_dir())
        except OSError as e:
            self._message(f"Can't save there: {e}", BAD)
            return
        opts = self._stack_options()
        self.cancel.clear()
        self.running = True
        self.result = None
        self.live = None
        self.zoom = None
        self.show_depth = False
        self.t0 = time.perf_counter()
        self.phase = None
        self._message(f"Stacking {len(paths)} photos into {out.name}…")
        self._progress(0, "Starting…")
        self._refresh()
        self._show()
        threading.Thread(target=self._work, args=(paths, out, opts), daemon=True,
                         name="affinitea-stack").start()

    def _work(self, paths, out, opts):
        q = self.q
        try:
            res = stack.stack(paths, out, opts,
                              on_progress=lambda ph, d, t: q.put(("progress", (ph, d, t))),
                              on_preview=lambda a, size: q.put(("preview", (a, size))), cancel=self.cancel)
            full = Image.fromarray(np.right_shift(res.image, 8).astype(np.uint8))
            res.image = None                  # the 16-bit picture is on disk; keep the 8-bit one to look at
            q.put(("done", (res, full, len(paths))))
        except stack.Cancelled:
            q.put(("stopped", None))
        except stack.StackError as e:
            q.put(("failed", str(e)))
        except MemoryError:
            q.put(("failed", "Not enough memory for this stack. Close other programs, or stack fewer photos."))
        except Exception as e:
            _log_crash()
            q.put(("failed", f"Stacking failed: {type(e).__name__}: {e}"))

    def _poll(self):
        try:
            for _ in range(50):
                kind, p = self.q.get_nowait()
                self._handle(kind, p)
        except queue.Empty:
            pass
        self.after(40 if self.running else 200, self._poll)

    def _handle(self, kind, p):
        if kind == "progress":
            ph, done, total = p
            now = time.perf_counter()
            if ph != self.phase:
                self.phase, self.phase_t0 = ph, now
            a, b = WEIGHTS.get(ph, (0, 1))
            frac = a + (b - a) * (done / total if total else 0)
            text = PHASES.get(ph, ph)
            if ph in ("read", "merge") and total:
                text += f" {done} of {total}"
                el = now - self.phase_t0
                if ph == "merge" and 2 <= done < total and el > 0.5:
                    text += f"  ·  about {_fmt_secs(el / done * (total - done))} left"
            text += "…" if done < total or ph == "align" else ""
            if not self.cancel.is_set():
                self._progress(frac, text)
        elif kind == "preview":
            self.live = Image.fromarray(p[0])
            self.live_size = p[1]
            self._fit = None
            self._show()
        elif kind == "done":
            res, full, n = p
            self.running = False
            depth = Image.fromarray(res.depth) if res.depth is not None else None
            self.result = dict(path=res.path, full=full, depth=depth, ends=res.ends, seconds=res.seconds, n=n,
                               warnings=res.warnings)
            self.live = None
            self._fit = None
            took = res.seconds
            took = _fmt_secs(took) if took >= 10 else f"{took:.1f} s"
            self._progress(1.0, f"Done: {n} photos in {took}")
            text = f"Saved {res.path.name}  ({n} photos stacked in {took})."
            col = GOOD
            notes = list(res.warnings)
            first, last = res.ends
            if first > 0.12:
                notes.append(f"{first:.0%} of the sharp detail is in the first photo: the subject may go on "
                             "beyond that end of the stack (see the depth map, D).")
            if last > 0.12:
                notes.append(f"{last:.0%} of the sharp detail is in the last photo: the subject may go on "
                             "beyond that end of the stack (see the depth map, D).")
            if notes:
                text += "  " + "  ".join(notes)
                col = WARN
            self._message(text, col)
            self._alert()
            self._refresh()
            self._show()
        elif kind in ("stopped", "failed"):
            self.running = False
            self.live = None
            self._fit = None
            if kind == "stopped":
                self._progress(0, "Stopped")
                self._message("Stacking stopped.", WARN)
            else:
                self._progress(0, "Failed")
                self._message(p, BAD)
            self._refresh()
            self._show()

    def _alert(self):
        """Flash the taskbar button when the window isn't in front (a long stack ended)."""
        try:
            if self.root.focus_get() is None:
                import ctypes
                ctypes.windll.user32.FlashWindow(int(self.root.wm_frame(), 16), True)
        except Exception:
            pass

    # ------------------------------------------------------------------ results
    def open_folder(self):
        p = self._out_folder()
        if p and Path(p).exists():
            os.startfile(p)

    def _out_folder(self):
        if self.result and self.result["path"]:
            return str(Path(self.result["path"]).parent)
        if self.files:
            d = self._target_dir() or str(self.files[0].parent / stack.OUT_SUBFOLDER)
            return d if Path(d).exists() else None
        return None

    def edit_result(self):
        if self.result and self.open_in_editor is not None and Path(self.result["path"]).exists():
            self.open_in_editor([str(self.result["path"])])

    def set_depth(self, on):
        if on and not (self.result and self.result["depth"] is not None):
            return
        self.show_depth = on
        self._fit = None
        self._refresh()
        self._show()

    # ------------------------------------------------------------------ status
    def _message(self, text, col=TEXT):
        self.msg.configure(text=text, fg=col)

    def _progress(self, frac, text):
        if frac is not None:
            w = self.prog.winfo_width()
            self.prog.coords(self.prog_bar, 0, 0, int(w * max(0.0, min(1.0, frac))), self.S(6))
            self._frac = frac
        self.lbl_prog.configure(text=text)

    def _refresh(self):
        n_all, paths = len(self.files), self.chosen()
        n = len(paths)
        idle = not self.running
        if n_all:
            kind = _kind(self.files[0])
            self.lbl_files.configure(text=f"{n_all} {kind} photo{'s' if n_all != 1 else ''}{self.skipped}")
            self.lbl_where.configure(text=str(self.files[0].parent))
        else:
            self.lbl_files.configure(text="No photos yet: drop them on the picture area, or use the buttons.")
            self.lbl_where.configure(text="")
        self.lbl_range.configure(text=f"Using {n} of {n_all} photos." if n != n_all else
                                 "Leave out test shots at either end by choosing From and To.")
        for b in (self.btn_files, self.btn_folder):
            b.set_enabled(idle)
        self.btn_clear.set_enabled(idle and n_all > 0)
        for _, om, _, _ in self.range_rows:
            om.configure(state="normal" if idle else "disabled")
        self.cb_align.configure(state="normal" if idle else "disabled")
        has_raw = any(stack.is_raw(f) for f in paths) if paths else True
        for om in (self.om_look, self.om_space):
            om.configure(state="normal" if idle and has_raw else "disabled")
        self.om_mode.configure(state="normal" if idle else "disabled")
        custom = dict(SAVE_MODES)[self.var_mode.get()] == "dir"
        if custom:
            self.dir_row.pack(fill="x", pady=(self.S(6), 0), before=self.lbl_next)
            self.lbl_dir.configure(text=self.out_dir or "(none chosen)")
        else:
            self.dir_row.pack_forget()
        self.btn_dir.set_enabled(idle)
        if n >= 2:
            try:
                out = stack.default_output(paths, self._target_dir())
                where = out.parent
                note = f"Saves {out.name}\nin {where}"
                if in_onedrive(where):
                    note += "\n(inside OneDrive: it will be uploaded)"
            except OSError:
                note = ""
        else:
            note = "Add at least two photos." if n_all < 2 else ""
        self.lbl_next.configure(text=note)
        if self.running:
            self.btn_go.configure(text="Stop")
            self.btn_go.set_enabled(not self.cancel.is_set())
        else:
            self.btn_go.configure(text=f"Stack {n} photos" if n >= 2 else "Stack")
            self.btn_go.set_enabled(n >= 2)
        have = bool(self.result and self.result["path"])
        self.btn_open.set_enabled(idle and self._out_folder() is not None)
        self.btn_edit.set_enabled(idle and have and self.open_in_editor is not None)
        self.btn_result.set_enabled(bool(self.result))
        self.btn_depth.set_enabled(bool(self.result and self.result["depth"] is not None))
        self.btn_result.set_active(bool(self.result) and not self.show_depth)
        self.btn_depth.set_active(bool(self.result) and self.show_depth)
        self.lbl_hint.configure(text=VIEW_HINT if self.result else "")

    # ------------------------------------------------------------------ the picture
    def _view_resized(self, e):
        self.view.coords(self.center_item, e.width // 2, e.height // 2)
        self.view.itemconfigure(self.center_item, width=max(200, e.width - self.S(80)))
        self._fit = None
        self._show()

    def _picture(self):
        """-> (PIL picture to show, its full-size width and height for the zoom) or (None, ...)."""
        if self.result:
            full = self.result["full"]
            if self.show_depth and self.result["depth"] is not None:
                return self.result["depth"], full.size
            return full, full.size
        if self.live is not None:
            return self.live, self.live_size
        return None, (0, 0)

    def _show(self):
        self._redraw_due = False
        cw, ch = self.view.winfo_width(), self.view.winfo_height()
        im, (W, H) = self._picture()
        if im is None or cw < 20 or ch < 20:
            self.view.itemconfigure(self.img_item, state="hidden")
            self.view.itemconfigure(self.badge, state="hidden")
            self.view.itemconfigure(self.badge_bg, state="hidden")
            self.view.itemconfigure(self.center_item, state="normal",
                                    text=EMPTY_TEXT if not self.files else
                                    f"{len(self.chosen())} photos ready.  Press Stack.")
            self.img_box = None
            return
        self.view.itemconfigure(self.center_item, state="hidden")
        if self.zoom is None or not self.result:
            s = min(cw / W, ch / H, 1.0)                # the full picture's fit, whatever im's own size
            size = (max(1, int(W * s)), max(1, int(H * s)))
            key = (id(im), size)
            if self._fit is None or self._fit[0] != key:
                k = max(1, int(im.width / size[0] / 2))
                base = im.reduce(k) if k > 1 else im
                up = base.width < size[0]               # the small live preview or depth map: blow up smoothly
                self._fit = (key, base.resize(size, Image.BICUBIC if up else Image.BILINEAR)
                             if base.size != size else base.copy())
            out = self._fit[1]
        else:
            w, h = min(cw, W), min(ch, H)
            cx, cy = self.zoom
            x0 = int(round(min(max(cx - w / 2, 0), W - w)))
            y0 = int(round(min(max(cy - h / 2, 0), H - h)))
            self.zoom = (x0 + w / 2, y0 + h / 2)
            if im.size == (W, H):
                out = im.crop((x0, y0, x0 + w, y0 + h))
            else:                                       # the small depth map, blown up to 100%
                sx, sy = im.width / W, im.height / H
                out = im.crop((int(x0 * sx), int(y0 * sy), int((x0 + w) * sx) + 1, int((y0 + h) * sy) + 1))
                out = out.resize((w, h), Image.NEAREST)
        self.photo = ImageTk.PhotoImage(out)
        x0, y0 = (cw - out.width) // 2, (ch - out.height) // 2
        self.view.coords(self.img_item, x0, y0)
        self.view.itemconfigure(self.img_item, image=self.photo, state="normal")
        self.img_box = (x0, y0, out.width, out.height)
        self.view.configure(cursor="fleur" if self.zoom is not None and self.result else
                            "hand2" if self.result else "")
        if self.result:
            if self.show_depth:
                text = f"Depth map   blue: first photo   →   red: last photo   ·   grey: no clear focus"
            else:
                text = f"Result   {Path(self.result['path']).name}"
            if self.zoom is not None:
                text += "   ·   100%"
        else:
            text = "Merging…   the picture sharpens as photos are added"
        S = self.S
        self.view.itemconfigure(self.badge, text=text, state="normal")
        self.view.coords(self.badge, S(16), S(12))
        bx0, by0, bx1, by1 = self.view.bbox(self.badge)
        self.view.coords(self.badge_bg, bx0 - S(8), by0 - S(4), bx1 + S(8), by1 + S(4))
        self.view.itemconfigure(self.badge_bg, state="normal")
        self.view.tag_raise(self.badge_bg)
        self.view.tag_raise(self.badge)

    def _press(self, e):
        self._drag = (e.x, e.y, self.zoom, False)

    def _drag_to(self, e):
        d = self._drag
        if d is None or not self.result:
            return
        x0, y0, z, moved = d
        if not moved and abs(e.x - x0) + abs(e.y - y0) < self.S(4):
            return
        self._drag = (x0, y0, z, True)
        if z is None:
            return
        self.zoom = (z[0] - (e.x - x0), z[1] - (e.y - y0))
        if not self._redraw_due:
            self._redraw_due = True
            self.after(15, self._show)

    def _release(self, e):
        d, self._drag = self._drag, None
        if d is None or d[3] or not self.result:
            return
        if self.zoom is None:                       # click: 100% with the clicked point under the mouse
            if self.img_box is None:
                return
            bx, by, bw, bh = self.img_box
            W, H = self.result["full"].size
            ix, iy = (e.x - bx) / bw * W, (e.y - by) / bh * H
            if not (0 <= ix < W and 0 <= iy < H):
                return
            self.zoom = (ix - (e.x - self.view.winfo_width() / 2), iy - (e.y - self.view.winfo_height() / 2))
        else:
            self.zoom = None
        self._show()

    # ------------------------------------------------------------------ keys
    def handle_key(self, e):
        if isinstance(e.widget, tk.Entry):
            return
        k = e.keysym
        if k.lower() == "d" and not e.state & 0x4:
            self.set_depth(not self.show_depth)
        elif k == "Escape" and self.running:
            self.start_or_stop()
        elif k == "Escape" and self.zoom is not None:
            self.zoom = None
            self._show()


def _warm():
    try:
        stack.warmup()
    except Exception:
        _log_crash()


def _log_crash():
    try:
        log = Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "NEF2TIF" / "stack.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        with open(log, "a", encoding="utf-8") as f:
            f.write(time.strftime("\n%Y-%m-%d %H:%M:%S\n"))
            traceback.print_exc(file=f)
    except Exception:
        pass
