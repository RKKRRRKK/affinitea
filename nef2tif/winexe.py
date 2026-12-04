"""Windows identity for the app: its own "Affinitea.exe" and taskbar properties.

A venv's pythonw.exe is only a launcher that starts the base interpreter as a second process,
so Windows shows "Python" with Python's icon.  make_launcher() instead copies the real base
interpreter into the venv's Scripts folder (which a Python interpreter accepts as a venv because
pyvenv.cfg sits in the folder above), renamed, with the app's icon and name in its resources.
The app then runs as one process, "Affinitea", in Task Manager and on the taskbar.
"""
import ctypes
import os
import shutil
import struct
import sys
from ctypes import wintypes
from pathlib import Path

APP_NAME = "Affinitea"
EXE_NAME = APP_NAME + ".exe"
ICON_DESIGN = "afframe"             # change with each new icon design (see below)
# Windows caches icons by file path, and the taskbar caches one per app ID and never refreshes
# it, so both the icon file name and the app ID carry the design name: a new design gets a
# clean slate instead of a stale (possibly blank) cached icon.
ICON_FILE = f"affinitea-{ICON_DESIGN}.ico"
ICON_LIBRARY = f"affinitea-{ICON_DESIGN}-icon.dll"   # what the taskbar reads (see make_icon_library)
APP_ID = f"Affinitea.Photo.{ICON_DESIGN}"
VERSION = (1, 1, 0, 0)

RT_ICON, RT_GROUP_ICON, RT_VERSION = 3, 14, 16
LANG_EN_US = 0x0409


# ------------------------------------------------------------------ PE / resource editing

def _strip_signature(path):
    """Drop the Authenticode signature (it would be invalid after editing resources)."""
    with open(path, "r+b") as f:
        data = bytearray(f.read())
        pe = struct.unpack_from("<I", data, 0x3C)[0]
        opt = pe + 24
        magic = struct.unpack_from("<H", data, opt)[0]
        dirs = opt + (112 if magic == 0x20B else 96)
        sec = dirs + 4 * 8                                   # IMAGE_DIRECTORY_ENTRY_SECURITY
        off, size = struct.unpack_from("<II", data, sec)
        if not off:
            return
        struct.pack_into("<II", data, sec, 0, 0)
        if off + size >= len(data) - 8:                      # the certificate is always last
            del data[off:]
        f.seek(0)
        f.write(data)
        f.truncate()


def _k32():
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.BeginUpdateResourceW.argtypes = [wintypes.LPCWSTR, wintypes.BOOL]
    k.BeginUpdateResourceW.restype = wintypes.HANDLE
    k.UpdateResourceW.argtypes = [wintypes.HANDLE, ctypes.c_void_p, ctypes.c_void_p, wintypes.WORD,
                                  ctypes.c_void_p, wintypes.DWORD]
    k.UpdateResourceW.restype = wintypes.BOOL
    k.EndUpdateResourceW.argtypes = [wintypes.HANDLE, wintypes.BOOL]
    k.EndUpdateResourceW.restype = wintypes.BOOL
    k.LoadLibraryExW.argtypes = [wintypes.LPCWSTR, wintypes.HANDLE, wintypes.DWORD]
    k.LoadLibraryExW.restype = wintypes.HMODULE
    k.FreeLibrary.argtypes = [wintypes.HMODULE]
    return k


_ENUM_NAME = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HMODULE, ctypes.c_void_p, ctypes.c_void_p,
                                ctypes.c_void_p)
_ENUM_LANG = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HMODULE, ctypes.c_void_p, ctypes.c_void_p,
                                wintypes.WORD, ctypes.c_void_p)


def _resources(path, types):
    """{type: [(name, lang), ...]} for the given integer resource types (names may be str)."""
    k = _k32()
    k.EnumResourceNamesW.argtypes = [wintypes.HMODULE, ctypes.c_void_p, _ENUM_NAME, ctypes.c_void_p]
    k.EnumResourceLanguagesW.argtypes = [wintypes.HMODULE, ctypes.c_void_p, ctypes.c_void_p,
                                         _ENUM_LANG, ctypes.c_void_p]
    mod = k.LoadLibraryExW(str(path), None, 0x2 | 0x20)     # as datafile + image resource
    if not mod:
        raise ctypes.WinError(ctypes.get_last_error())
    found = {t: [] for t in types}
    try:
        for t in types:
            names = []

            def on_name(h, typ, name, lp):
                names.append(name if name >> 16 else int(name))   # keep raw pointer for strings
                return True

            k.EnumResourceNamesW(mod, t, _ENUM_NAME(on_name), None)
            for name in names:
                langs = []

                def on_lang(h, typ, nm, lang, lp):
                    langs.append(lang)
                    return True

                k.EnumResourceLanguagesW(mod, t, name, _ENUM_LANG(on_lang), None)
                key = name if name < 0x10000 else ctypes.wstring_at(name)
                found[t] += [(key, lang) for lang in langs]
    finally:
        k.FreeLibrary(mod)
    return found


def _version_resource(name, version, exe_name):
    def node(key, value=b"", text=False, children=()):
        body = struct.pack("<HHH", 0, 0, 0) + (key + "\0").encode("utf-16-le")
        body += b"\0" * (-len(body) % 4) + value
        for c in children:
            body += b"\0" * (-len(body) % 4) + c
        vlen = len(value) // 2 if text else len(value)
        return struct.pack("<HHH", len(body), vlen, 1 if text else 0) + body[6:]

    def string(key, s):
        return node(key, (s + "\0").encode("utf-16-le"), text=True)

    a, b, c, d = version
    ms, ls = (a << 16) | b, (c << 16) | d
    fixed = struct.pack("<13I", 0xFEEF04BD, 0x00010000, ms, ls, ms, ls, 0x3F, 0, 0x40004, 1, 0, 0, 0)
    vtext = f"{a}.{b}.{c}.{d}"
    table = node("040904B0", text=True, children=[
        string("FileDescription", name), string("ProductName", name),
        string("FileVersion", vtext), string("ProductVersion", vtext),
        string("InternalName", name), string("OriginalFilename", exe_name),
        string("LegalCopyright", "Python interpreter: Python Software Foundation"),
    ])
    return node("VS_VERSION_INFO", fixed, children=[
        node("StringFileInfo", text=True, children=[table]),
        node("VarFileInfo", text=True, children=[node("Translation", struct.pack("<HH", LANG_EN_US, 1200))]),
    ])


def _icon_resources(ico):
    """(group icon bytes, [(id, image bytes), ...]) from a .ico file."""
    data = Path(ico).read_bytes()
    _, typ, n = struct.unpack_from("<HHH", data, 0)
    if typ != 1:
        raise ValueError(f"{ico} is not an icon file")
    group, images = struct.pack("<HHH", 0, 1, n), []
    for i in range(n):
        w, h, colors, res, planes, bits, size, off = struct.unpack_from("<BBBBHHII", data, 6 + 16 * i)
        group += struct.pack("<BBBBHHIH", w, h, colors, res, planes, bits, size, i + 1)
        images.append((i + 1, data[off:off + size]))
    return group, images


def set_resources(exe, ico, name=APP_NAME, version=VERSION, exe_name=EXE_NAME):
    """Replace the icon and version information of `exe` (an unsigned copy)."""
    exe = str(exe)
    old = _resources(exe, (RT_ICON, RT_GROUP_ICON, RT_VERSION))
    group, images = _icon_resources(ico)
    ver = _version_resource(name, version, exe_name)
    k = _k32()
    h = k.BeginUpdateResourceW(exe, False)
    if not h:
        raise ctypes.WinError(ctypes.get_last_error())
    keep = []                                            # buffers must live until EndUpdateResource

    def put(typ, nm, lang, blob):
        if isinstance(nm, str):
            buf = ctypes.create_unicode_buffer(nm)
            keep.append(buf)
            nm_p = ctypes.cast(buf, ctypes.c_void_p)
        else:
            nm_p = ctypes.c_void_p(nm)
        if blob is None:
            ok = k.UpdateResourceW(h, ctypes.c_void_p(typ), nm_p, lang, None, 0)
        else:
            b = ctypes.create_string_buffer(blob, len(blob))
            keep.append(b)
            ok = k.UpdateResourceW(h, ctypes.c_void_p(typ), nm_p, lang, b, len(blob))
        if not ok:
            raise ctypes.WinError(ctypes.get_last_error())

    try:
        for typ in (RT_GROUP_ICON, RT_ICON, RT_VERSION):     # remove Python's icon and name
            for nm, lang in old[typ]:
                put(typ, nm, lang, None)
        put(RT_GROUP_ICON, 1, LANG_EN_US, group)
        for i, img in images:
            put(RT_ICON, i, LANG_EN_US, img)
        put(RT_VERSION, 1, LANG_EN_US, ver)
    except BaseException:
        k.EndUpdateResourceW(h, True)
        raise
    if not k.EndUpdateResourceW(h, False):
        raise ctypes.WinError(ctypes.get_last_error())


def make_launcher(scripts_dir, ico, base_dir=None):
    """Create <venv>\\Scripts\\Affinitea.exe from the base pythonw.exe.  Returns its path."""
    scripts_dir = Path(scripts_dir)
    base_dir = Path(base_dir or sys.base_prefix)
    if not (scripts_dir.parent / "pyvenv.cfg").exists():
        raise FileNotFoundError(f"{scripts_dir.parent} is not a virtual environment")
    # the interpreter's DLLs must sit next to it (Windows looks for them in the exe's folder)
    for dll in [base_dir / "python3.dll", *base_dir.glob("python3??.dll"), *base_dir.glob("python3???.dll"),
                *base_dir.glob("vcruntime140*.dll")]:
        if dll.is_file():
            _copy(dll, scripts_dir / dll.name)
    for stale in scripts_dir.glob("*.in-use-*"):          # copies set aside by an earlier run
        try:
            stale.unlink()
        except OSError:
            pass                                          # that copy is still running
    exe = scripts_dir / EXE_NAME
    tmp = exe.with_name(exe.name + ".new")
    shutil.copyfile(base_dir / "pythonw.exe", tmp)
    try:
        _strip_signature(tmp)
        set_resources(tmp, ico, exe_name=exe.name)
        _replace(tmp, exe)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return exe


def make_icon_library(ico, dst, base_dir=None):
    """A resource-only file holding the icon, at a path named after the design, for the taskbar.

    The taskbar caches icons by file path and ignores later changes to the file, so pointing it
    at Affinitea.exe (whose path never changes) would keep showing an earlier design.  This is
    Python's tiny python3.dll (never loaded, only read for its resources) with the icon added."""
    dst = Path(dst)
    base_dir = Path(base_dir or sys.base_prefix)
    tmp = dst.with_name(dst.name + ".new")
    shutil.copyfile(base_dir / "python3.dll", tmp)
    try:
        _strip_signature(tmp)
        set_resources(tmp, ico, exe_name=dst.name)
        _replace(tmp, dst)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return dst


def _replace(src, dst):
    """os.replace that also works while `dst` is running: Windows refuses to overwrite a program
    in use but lets it be renamed, so the running copy is moved aside and removed next time."""
    try:
        os.replace(src, dst)
    except PermissionError:
        aside = dst.with_name(f"{dst.name}.in-use-{os.getpid()}")
        os.replace(dst, aside)
        os.replace(src, dst)


def _copy(src, dst):
    if dst.exists() and dst.stat().st_size == src.stat().st_size and dst.stat().st_mtime >= src.stat().st_mtime:
        return
    tmp = dst.with_name(dst.name + ".new")
    shutil.copy2(src, tmp)
    _replace(tmp, dst)


# ------------------------------------------------------------------ taskbar identity

class _GUID(ctypes.Structure):
    _fields_ = [("d1", wintypes.DWORD), ("d2", wintypes.WORD), ("d3", wintypes.WORD), ("d4", ctypes.c_ubyte * 8)]

    @classmethod
    def parse(cls, s):
        import uuid
        u = uuid.UUID(s)
        g = cls()
        g.d1, g.d2, g.d3 = u.fields[0], u.fields[1], u.fields[2]
        g.d4[:] = list(u.bytes[8:])
        return g


class _PROPERTYKEY(ctypes.Structure):
    _fields_ = [("fmtid", _GUID), ("pid", wintypes.DWORD)]


class _PROPVARIANT(ctypes.Structure):
    _fields_ = [("vt", wintypes.WORD), ("r1", wintypes.WORD), ("r2", wintypes.WORD), ("r3", wintypes.WORD),
                ("p", ctypes.c_void_p), ("pad", ctypes.c_void_p)]


_APPUSERMODEL = "{9F4C2855-9F79-4B39-A8D0-E1D42DE1D5F3}"
_IID_IPROPERTYSTORE = "{886D8EEB-8CF2-4446-8D02-CDBA1DBDCF99}"


def set_window_identity(hwnd, relaunch_cmd, icon, app_id=APP_ID, name=APP_NAME):
    """Tag a top-level window so the taskbar groups it as the app and, when pinned, relaunches
    it with `relaunch_cmd` (not the bare interpreter).

    `icon` must be an icon inside an .exe or .dll ("path,index"): Windows rejects a plain .ico
    file here.  It may be a list of such icons, tried in order.  The relaunch properties are all-or-nothing: a relaunch command without an icon
    makes the taskbar show a blank-file icon, so if any is refused they are all cleared."""
    shell32 = ctypes.WinDLL("shell32")
    ps = ctypes.c_void_p()
    iid = _GUID.parse(_IID_IPROPERTYSTORE)
    if shell32.SHGetPropertyStoreForWindow(wintypes.HWND(hwnd), ctypes.byref(iid), ctypes.byref(ps)) != 0:
        return False
    vtbl = ctypes.cast(ctypes.cast(ps, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p))
    release = ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)(vtbl[2])
    set_value = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(_PROPERTYKEY),
                                   ctypes.POINTER(_PROPVARIANT))(vtbl[6])
    commit = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p)(vtbl[7])
    fmt = _GUID.parse(_APPUSERMODEL)
    keep = []

    def put(pid, value):                       # True on success; None clears the property
        if value is None:
            pv = _PROPVARIANT(vt=0)                                                 # VT_EMPTY
        else:
            buf = ctypes.create_unicode_buffer(value)
            keep.append(buf)
            pv = _PROPVARIANT(vt=31, p=ctypes.cast(buf, ctypes.c_void_p).value)     # VT_LPWSTR
        return set_value(ps, ctypes.byref(_PROPERTYKEY(fmt, pid)), ctypes.byref(pv)) >= 0

    import time
    icons = [icon] if isinstance(icon, str) else list(icon)
    try:
        # pid 5 = ID, 3 = RelaunchIconResource, 2 = RelaunchCommand, 4 = RelaunchDisplayNameResource
        ok = put(5, app_id)
        if ok:                    # first choice twice (a just-written file can be refused briefly)
            ok = any(put(3, ic) or (time.sleep(0.2) or put(3, ic)) if k == 0 else put(3, ic)
                     for k, ic in enumerate(icons))
        ok = ok and put(2, relaunch_cmd) and put(4, name)
        if not ok:
            for pid in (4, 2, 3):
                put(pid, None)
        commit(ps)
    finally:
        release(ps)
    return ok
