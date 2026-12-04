"""Desktop UI: drop NEFs, press Convert."""
import json
import os
import queue
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from . import __version__, convert, winexe
from .editor import EditorTab
from .photograph import PhotographTab
from .stacktab import StackTab

try:
    from tkinterdnd2 import DND_FILES, TkinterDnD
except Exception:          # drag & drop is a nicety; buttons still work without it
    TkinterDnD = None

try:
    import sv_ttk
except Exception:
    sv_ttk = None

APP_DIR = Path(os.environ.get("APPDATA") or Path.home()) / "NEF2TIF"
SETTINGS_FILE = APP_DIR / "settings.json"

SPACES = [("sRGB  (screens, web - most compatible)", "srgb"),
          ("Adobe RGB  (wide gamut, print)", "adobe"),
          ("ProPhoto RGB  (widest, for heavy editing)", "prophoto")]
LOOKS = [("Camera  (like NX Studio / the camera screen)", "camera"),
         ("Neutral  (flat and dark, for heavy editing)", "neutral")]
COMPRESSION = [("None  (fastest)", False),
               ("ZIP  (about 25% smaller, slower)", True)]


def _load_settings():
    try:
        return json.loads(SETTINGS_FILE.read_text("utf-8"))
    except Exception:
        return {}


def _save_settings(s):
    try:
        APP_DIR.mkdir(parents=True, exist_ok=True)
        SETTINGS_FILE.write_text(json.dumps(s, indent=2), "utf-8")
    except Exception:
        pass


def _windows_light_theme():
    try:
        import winreg
        k = winreg.OpenKey(winreg.HKEY_CURRENT_USER,
                           r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize")
        return bool(winreg.QueryValueEx(k, "AppsUseLightTheme")[0])
    except Exception:
        return True


def _fmt_size(n):
    for unit in ("bytes", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n:.0f} {unit}" if unit in ("bytes", "KB") else f"{n:.1f} {unit}"
        n /= 1024


def _fmt_secs(s):
    s = int(round(s))
    return f"{s} s" if s < 60 else f"{s // 60} min {s % 60:02d} s"


class App:
    def __init__(self, root, initial_paths=()):
        self.root = root
        self.files = []
        self.total_size = 0
        self.conv = None
        self.engine_error = None
        self.ready = threading.Event()
        self.cancel = threading.Event()
        self.q = queue.Queue()
        self.running = False
        self.last_out_dir = None
        self.errors = []
        self.s = _load_settings()

        self.var_mode = tk.StringVar(value=self.s.get("mode", "next"))
        self.var_dir = tk.StringVar(value=self.s.get("out_dir", ""))
        sp = self.s.get("colorspace", "srgb")
        self.var_space = tk.StringVar(value=next((l for l, k in SPACES if k == sp), SPACES[0][0]))
        lk = self.s.get("look", "camera")
        self.var_look = tk.StringVar(value=next((l for l, k in LOOKS if k == lk), LOOKS[0][0]))
        zp = bool(self.s.get("compress", False))
        self.var_comp = tk.StringVar(value=next((l for l, k in COMPRESSION if k == zp), COMPRESSION[0][0]))
        self.var_queue = tk.StringVar()
        self.var_status = tk.StringVar(value="Starting engine...")

        self._build()
        self._refresh()
        threading.Thread(target=self._init_engine, daemon=True).start()
        raws = [p for p in initial_paths if Path(p).is_dir() or Path(p).suffix.lower() in convert.RAW_EXTS]
        others = [p for p in initial_paths if p not in raws]
        if raws:
            self.add_paths(raws)
        if others:
            self.nb.select(self.editor)
            self.editor.add_paths(others)
        elif self.s.get("tab") == "edit":
            self.nb.select(self.editor)
        elif self.s.get("tab") == "photo":
            self.nb.select(self.photo)
        elif self.s.get("tab") == "stack":
            self.nb.select(self.stacker)
        root.after(50, self._poll)
        root.protocol("WM_DELETE_WINDOW", self._on_close)

    # ------------------------------------------------------------------ UI
    def _build(self):
        root = self.root
        root.title("Affinitea")
        root.minsize(600, 570)
        self.nb = ttk.Notebook(root)
        self.nb.pack(fill="both", expand=True)
        r = ttk.Frame(self.nb)
        self.nb.add(r, text="  Convert  ")
        self.editor = EditorTab(self.nb, root, self.s, _save_settings)
        self.nb.add(self.editor, text="  Edit  ")
        self.photo = PhotographTab(self.nb, root, self.s, _save_settings, open_in_editor=self._open_in_editor,
                                   open_in_stacker=self._open_in_stacker)
        self.nb.add(self.photo, text="  Photograph  ")
        self.stacker = StackTab(self.nb, root, self.s, _save_settings, open_in_editor=self._open_in_editor)
        self.nb.add(self.stacker, text="  Stack  ")
        self.nb.bind("<<NotebookTabChanged>>", self._tab_changed)
        root.bind_all("<KeyPress>", self._key, add="+")
        root.bind_all("<KeyRelease>", self._key_release, add="+")
        root.bind_all("<MouseWheel>", self._wheel, add="+")
        root.bind_all("<ButtonPress>", self._click, add="+")
        pad = dict(padx=20)

        head = ttk.Frame(r)
        head.pack(fill="x", pady=(18, 10), **pad)
        ttk.Label(head, text="NEF  →  TIFF", font=("Segoe UI Semibold", 18)).pack(anchor="w")
        ttk.Label(head, text="Nikon raw files to full-quality 16-bit TIFF",
                  foreground="gray").pack(anchor="w")

        # drop zone
        card_style = "Card.TFrame" if sv_ttk is not None else "TFrame"
        self.card = ttk.Frame(r, style=card_style, padding=18)
        self.card.pack(fill="x", **pad)
        self.lbl_drop = ttk.Label(self.card, text="Drop NEF files or folders here",
                                  font=("Segoe UI Semibold", 12), anchor="center")
        self.lbl_drop.pack(fill="x", pady=(6, 10))
        btns = ttk.Frame(self.card, style=card_style)
        btns.pack()
        self.btn_files = ttk.Button(btns, text="Add files...", command=self._pick_files)
        self.btn_files.pack(side="left", padx=4)
        self.btn_folder = ttk.Button(btns, text="Add folder...", command=self._pick_folder)
        self.btn_folder.pack(side="left", padx=4)
        qrow = ttk.Frame(self.card, style=card_style)
        qrow.pack(fill="x", pady=(12, 0))
        ttk.Label(qrow, textvariable=self.var_queue).pack(side="left")
        self.btn_clear = ttk.Button(qrow, text="Clear", command=self._clear)
        self.btn_clear.pack(side="right")

        # options
        opt = ttk.Frame(r)
        opt.pack(fill="x", pady=(16, 0), **pad)
        opt.columnconfigure(1, weight=1)
        ttk.Label(opt, text="Save to").grid(row=0, column=0, sticky="nw", pady=4, padx=(0, 14))
        self.rb_next = ttk.Radiobutton(opt, text='A "TIFF" folder next to the NEF files',
                                       variable=self.var_mode, value="next", command=self._refresh)
        self.rb_next.grid(row=0, column=1, columnspan=2, sticky="w", pady=4)
        self.rb_dir = ttk.Radiobutton(opt, text="This folder:", variable=self.var_mode,
                                      value="dir", command=self._refresh)
        self.rb_dir.grid(row=1, column=1, sticky="w")
        drow = ttk.Frame(opt)
        drow.grid(row=2, column=1, columnspan=2, sticky="ew", pady=(4, 8))
        drow.columnconfigure(0, weight=1)
        self.ent_dir = ttk.Entry(drow, textvariable=self.var_dir)
        self.ent_dir.grid(row=0, column=0, sticky="ew")
        self.btn_browse = ttk.Button(drow, text="Browse...", command=self._pick_out)
        self.btn_browse.grid(row=0, column=1, padx=(6, 0))

        ttk.Label(opt, text="Look").grid(row=3, column=0, sticky="w", pady=6, padx=(0, 14))
        self.cb_look = ttk.Combobox(opt, textvariable=self.var_look, state="readonly",
                                    values=[l for l, _ in LOOKS])
        self.cb_look.grid(row=3, column=1, columnspan=2, sticky="ew", pady=6)
        ttk.Label(opt, text="Color space").grid(row=4, column=0, sticky="w", pady=6, padx=(0, 14))
        self.cb_space = ttk.Combobox(opt, textvariable=self.var_space, state="readonly",
                                     values=[l for l, _ in SPACES])
        self.cb_space.grid(row=4, column=1, columnspan=2, sticky="ew", pady=6)
        ttk.Label(opt, text="Compression").grid(row=5, column=0, sticky="w", pady=6, padx=(0, 14))
        self.cb_comp = ttk.Combobox(opt, textvariable=self.var_comp, state="readonly",
                                    values=[l for l, _ in COMPRESSION])
        self.cb_comp.grid(row=5, column=1, columnspan=2, sticky="ew", pady=6)

        # progress + actions
        bottom = ttk.Frame(r)
        bottom.pack(fill="x", side="bottom", pady=(8, 18), **pad)
        self.pb = ttk.Progressbar(bottom, mode="determinate")
        self.pb.pack(fill="x")
        srow = ttk.Frame(bottom)
        srow.pack(fill="x", pady=(8, 12))
        ttk.Label(srow, textvariable=self.var_status).pack(side="left")
        self.btn_errors = ttk.Button(srow, text="Show problems", command=self._show_errors)
        arow = ttk.Frame(bottom)
        arow.pack(fill="x")
        self.btn_go = ttk.Button(arow, text="Convert", style="Accent.TButton" if sv_ttk is not None else "TButton", width=14,
                                 command=self._go_or_cancel)
        self.btn_go.pack(side="right")
        self.btn_open = ttk.Button(arow, text="Open folder", command=self._open_out)
        self.btn_open.pack(side="right", padx=(0, 8))

        if TkinterDnD is not None:
            for w in (root, self.card, self.lbl_drop, self.editor.view, self.editor.film, self.stacker.view):
                try:
                    w.drop_target_register(DND_FILES)
                    w.dnd_bind("<<Drop>>", self._on_drop)
                    w.dnd_bind("<<DropEnter>>", lambda e: self._drop_hover(True))
                    w.dnd_bind("<<DropLeave>>", lambda e: self._drop_hover(False))
                except Exception:
                    pass
        else:
            self.lbl_drop.configure(text="Add NEF files or a folder")

    # ------------------------------------------------------------ tabs
    def _editing(self):
        return self.nb.select() == str(self.editor)

    def _photographing(self):
        return self.nb.select() == str(self.photo)

    def _stacking(self):
        return self.nb.select() == str(self.stacker)

    def _tab_changed(self, e=None):
        editing, shooting, stacking = self._editing(), self._photographing(), self._stacking()
        self.s["tab"] = "edit" if editing else "photo" if shooting else "stack" if stacking else "convert"
        if editing or shooting or stacking:
            self.root.title("Affinitea - Edit" if editing else "Affinitea - Photograph" if shooting
                            else "Affinitea - Stack")
            if self.root.state() == "normal" and self.root.winfo_width() < 1200:
                w, h = self.root.winfo_width(), self.root.winfo_height()
                if w > 100 and h > 100:  # before the window is mapped Tk reports 1x1
                    self._compact_size = f"{w}x{h}"
                try:
                    self.root.state("zoomed")
                except tk.TclError:
                    self.root.geometry("1400x900")
            (self.editor if editing else self.photo if shooting else self.stacker).focus_set()
        else:
            self.root.title("Affinitea")
            # The Convert tab is a small window: undo the enlargement the other tabs make.
            try:
                if self.root.state() == "zoomed":
                    self.root.state("normal")
            except tk.TclError:
                pass
            if self.root.winfo_width() >= 1200:
                self.root.geometry(getattr(self, "_compact_size", "640x640"))
        if shooting:
            self.photo.on_show()
        else:
            self.photo.on_hide()

    def _open_in_editor(self, paths):
        if paths:
            self.nb.select(self.editor)
            self.editor.add_paths(paths)

    def _open_in_stacker(self, paths):
        if paths:
            self.nb.select(self.stacker)
            self.stacker.add_paths(paths)

    def _key(self, e):
        if self._editing():
            self.editor.handle_key(e)
        elif self._photographing():
            self.photo.handle_key(e)
        elif self._stacking():
            self.stacker.handle_key(e)

    def _key_release(self, e):
        if self._editing():
            self.editor.handle_key_release(e)

    def _click(self, e):
        if self._editing():
            self.editor.global_click(e)

    def _wheel(self, e):
        if self._editing():
            self.editor.wheel(e)
        elif self._photographing():
            self.photo.wheel(e)

    def _drop_hover(self, on):
        if self._editing() or self._photographing() or self._stacking():
            return "copy"
        if not self.running:
            self.lbl_drop.configure(text="Release to add" if on else "Drop NEF files or folders here")
        return "copy"

    def _refresh(self):
        n = len(self.files)
        if n:
            self.var_queue.set(f"{n} file{'s' if n != 1 else ''}  ·  {_fmt_size(self.total_size)}")
        else:
            self.var_queue.set("No files yet")
        idle = not self.running
        custom = self.var_mode.get() == "dir"
        for w in (self.btn_files, self.btn_folder, self.rb_next, self.rb_dir):
            w.state(["!disabled"] if idle else ["disabled"])
        self.btn_clear.state(["!disabled"] if idle and n else ["disabled"])
        for w in (self.ent_dir, self.btn_browse):
            w.state(["!disabled"] if idle and custom else ["disabled"])
        for w in (self.cb_look, self.cb_space, self.cb_comp):
            w.state(["!disabled", "readonly"] if idle else ["disabled"])
        if self.running:
            self.btn_go.configure(text="Cancel")
            self.btn_go.state(["!disabled"])
        else:
            self.btn_go.configure(text="Convert")
            self.btn_go.state(["!disabled"] if n else ["disabled"])
        self.btn_open.state(["!disabled"] if self.last_out_dir and Path(self.last_out_dir).exists()
                            else ["disabled"])

    # ------------------------------------------------------------- inputs
    def add_paths(self, paths):
        if self.running:
            return
        self.root.configure(cursor="watch")
        self.root.update_idletasks()
        try:
            found = convert.find_raws(paths)
        finally:
            self.root.configure(cursor="")
        known = {os.path.normcase(str(f.resolve())) for f in self.files}
        added = 0
        for f in found:
            k = os.path.normcase(str(f.resolve()))
            if k not in known:
                known.add(k)
                self.files.append(f)
                try:
                    self.total_size += f.stat().st_size
                except OSError:
                    pass
                added += 1
        if not found:
            self.var_status.set("No .NEF files found there.")
        elif not self.running:
            self.var_status.set(f"Added {added} file{'s' if added != 1 else ''}. Ready."
                                if self.ready.is_set() else "Starting engine...")
            self.pb.configure(value=0)
            self.btn_errors.pack_forget()
        self._refresh()

    def _on_drop(self, e):
        paths = self.root.tk.splitlist(e.data)
        if self._editing():
            self.editor.add_paths(paths)
            return e.action
        if self._stacking():
            self.stacker.add_paths(paths)
            return e.action
        if self._photographing():
            return e.action
        self._drop_hover(False)
        self.add_paths(paths)
        return e.action

    def _pick_files(self):
        fs = filedialog.askopenfilenames(title="Choose NEF files",
                                         initialdir=self.s.get("last_in") or None,
                                         filetypes=[("Nikon raw", "*.nef *.NEF *.nrw *.NRW"), ("All files", "*.*")])
        if fs:
            self.s["last_in"] = str(Path(fs[0]).parent)
            self.add_paths(fs)

    def _pick_folder(self):
        d = filedialog.askdirectory(title="Choose a folder with NEF files",
                                    initialdir=self.s.get("last_in") or None)
        if d:
            self.s["last_in"] = d
            self.add_paths([d])

    def _pick_out(self):
        d = filedialog.askdirectory(title="Save TIFF files to", initialdir=self.var_dir.get() or None)
        if d:
            self.var_dir.set(os.path.normpath(d))

    def _clear(self):
        self.files = []
        self.total_size = 0
        self.pb.configure(value=0)
        self.var_status.set("Ready." if self.ready.is_set() else "Starting engine...")
        self.btn_errors.pack_forget()
        self._refresh()

    # ---------------------------------------------------------- converting
    def _options(self):
        space = dict(SPACES)[self.var_space.get()]
        comp = dict(COMPRESSION)[self.var_comp.get()]
        out_dir = None
        if self.var_mode.get() == "dir":
            out_dir = self.var_dir.get().strip()
            if not out_dir:
                messagebox.showinfo("Affinitea", "Choose an output folder first.", parent=self.root)
                return None
        return convert.Options(colorspace=space, look=dict(LOOKS)[self.var_look.get()],
                               compress=comp, out_dir=out_dir)

    def _go_or_cancel(self):
        if self.running:
            self.cancel.set()
            self.var_status.set("Cancelling - finishing files already in progress...")
            self.btn_go.state(["disabled"])
            return
        if self.engine_error:
            messagebox.showerror("Affinitea", "The conversion engine failed to start:\n\n"
                                 + self.engine_error, parent=self.root)
            return
        opts = self._options()
        if opts is None or not self.files:
            return
        plan = convert.plan_outputs(self.files, opts)
        existing = [p for p in plan if p[1].exists()]
        if existing:
            ans = messagebox.askyesnocancel(
                "Affinitea",
                f"{len(existing)} of these TIFF files already exist.\n\n"
                "Yes = overwrite them\nNo = skip them\nCancel = do nothing", parent=self.root)
            if ans is None:
                return
            if ans is False:
                plan = [p for p in plan if not p[1].exists()]
                if not plan:
                    self.var_status.set("Nothing to do - every file is already converted.")
                    return
        self.s.update(mode=self.var_mode.get(), out_dir=self.var_dir.get(),
                      colorspace=opts.colorspace, look=opts.look, compress=opts.compress)
        _save_settings(self.s)
        self.last_out_dir = str(plan[0][1].parent)
        self.errors = []
        self.done = 0
        self.total = len(plan)
        self.bytes_out = 0
        self.t0 = time.perf_counter()
        self.cancel.clear()
        self.running = True
        self.btn_errors.pack_forget()
        self.pb.configure(maximum=self.total, value=0)
        self.var_status.set("Starting engine..." if not self.ready.is_set() else f"0 / {self.total}")
        self._refresh()
        threading.Thread(target=self._worker, args=(plan, opts), daemon=True).start()

    def _worker(self, plan, opts):
        self.ready.wait()
        if self.conv is None:
            self.q.put(("finished", None))
            return
        self.t0 = time.perf_counter()
        try:
            self.conv.run(plan, opts, on_result=lambda res: self.q.put(("result", res)), cancel=self.cancel)
        except Exception as e:
            self.q.put(("crash", f"{type(e).__name__}: {e}"))
        self.q.put(("finished", None))

    def _init_engine(self):
        try:
            conv = convert.Converter()
            conv.warmup()
            self.conv = conv
            self.q.put(("ready", None))
        except Exception as e:
            self.engine_error = f"{type(e).__name__}: {e}"
            self.q.put(("engine_error", self.engine_error))
        finally:
            self.ready.set()

    def _poll(self):
        try:
            while True:
                kind, payload = self.q.get_nowait()
                if kind == "ready" and not self.running:
                    self.var_status.set("Ready." if self.files else "Ready - add some NEF files.")
                elif kind == "engine_error":
                    self.var_status.set("Engine failed to start.")
                elif kind == "result":
                    self._on_result(payload)
                elif kind == "crash":
                    self.errors.append(("(batch)", payload))
                elif kind == "finished":
                    self._on_finished()
        except queue.Empty:
            pass
        self.root.after(50, self._poll)

    def _on_result(self, res):
        self.done += 1
        if res.ok:
            self.bytes_out += res.bytes_out
        else:
            self.errors.append((str(res.src), res.error))
        self.pb.configure(value=self.done)
        el = time.perf_counter() - self.t0
        rate = self.done / el if el > 0 else 0
        left = (self.total - self.done) / rate if rate > 0 else 0
        msg = f"{self.done} / {self.total}  ·  {rate:.1f} files/s"
        if self.done < self.total and not self.cancel.is_set():
            msg += f"  ·  about {_fmt_secs(left)} left"
        self.var_status.set(msg)

    def _on_finished(self):
        self.running = False
        el = time.perf_counter() - self.t0
        ok = self.done - len(self.errors)
        if self.conv is None:
            self.var_status.set("Engine failed to start.")
        elif self.cancel.is_set():
            self.var_status.set(f"Cancelled - {ok} of {self.total} converted.")
        else:
            self.var_status.set(f"Done - {ok} file{'s' if ok != 1 else ''} in {_fmt_secs(el) if el >= 10 else f'{el:.1f} s'}"
                                f"  ({ok / el if el else 0:.1f} files/s, {_fmt_size(self.bytes_out)})")
        if self.errors:
            self.btn_errors.configure(text=f"{len(self.errors)} problem{'s' if len(self.errors) != 1 else ''}")
            self.btn_errors.pack(side="right")
        self._refresh()

    def _show_errors(self):
        lines = [f"{Path(s).name}: {e}" for s, e in self.errors[:30]]
        if len(self.errors) > 30:
            lines.append(f"... and {len(self.errors) - 30} more")
        messagebox.showwarning("Affinitea", "These files could not be converted:\n\n" + "\n".join(lines),
                               parent=self.root)

    def _open_out(self):
        if self.last_out_dir and Path(self.last_out_dir).exists():
            os.startfile(self.last_out_dir)

    def _on_close(self):
        if self.running and not messagebox.askyesno(
                "Affinitea", "A conversion is running. Stop it and quit?", parent=self.root):
            return
        if self.editor.busy() and not messagebox.askyesno(
                "Affinitea", "An export is running. Stop it and quit?", parent=self.root):
            return
        if self.photo.busy() and not messagebox.askyesno(
                "Affinitea", "The camera is taking photos. Stop and quit?", parent=self.root):
            return
        if self.stacker.busy() and not messagebox.askyesno(
                "Affinitea", "A focus stack is being merged. Stop it and quit?", parent=self.root):
            return
        self.cancel.set()
        self.stacker.shutdown()
        self.editor._cancel_export()
        self.root.configure(cursor="watch")
        self.root.update_idletasks()
        self.photo.shutdown()             # ends live view so the camera isn't left in it
        _save_settings(self.s)
        self.root.destroy()


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(winexe.APP_ID)
        except Exception:
            pass
    root = TkinterDnD.Tk() if TkinterDnD is not None else tk.Tk()
    if sv_ttk is not None:
        sv_ttk.set_theme("light" if _windows_light_theme() else "dark")
    ico = Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "NEF2TIF" / winexe.ICON_FILE
    if ico.exists():
        try:
            root.iconbitmap(default=str(ico))
        except Exception:
            pass
    root.geometry("640x640")
    App(root, argv)
    # Pinning the taskbar button must relaunch the app, not bare Python.  Only when running as
    # Affinitea.exe.  Windows accepts no .ico file for the taskbar icon, and caches it by path:
    # use the per-design icon library, else Affinitea.exe itself.
    if sys.platform == "win32" and Path(sys.executable).name.lower() == winexe.EXE_NAME.lower():
        try:
            root.update_idletasks()
            lib = ico.with_name(winexe.ICON_LIBRARY)
            icons = [f"{lib},0"] if lib.exists() else []
            winexe.set_window_identity(int(root.wm_frame(), 16), f'"{sys.executable}" -m nef2tif',
                                       icons + [f"{sys.executable},0"])
        except Exception:
            pass
    root.mainloop()


if __name__ == "__main__":
    main()
