"""Post-install step run by setup.bat: icon, app executable (Affinitea.exe), shortcut, and
pre-compiling the kernel.  Internal folders keep the old NEF2TIF name so settings carry over."""
import os
import site
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP = Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "NEF2TIF"


ICON_SIZES = (16, 20, 24, 32, 40, 48, 64, 96, 128, 256)


PALETTES = {
    # leaf zones: core -> rim (4 colours); tile: top -> bottom
    "amber": dict(zones=((255, 246, 222), (250, 200, 104), (214, 112, 46), (112, 40, 26)),
                  tile=((26, 60, 56), (7, 18, 20))),
    "dusk": dict(zones=((255, 240, 220), (246, 160, 170), (164, 70, 160), (70, 28, 104)),
                 tile=((30, 26, 52), (10, 9, 20))),
}


def render_icon(size, design=None):
    """The app icon at `size` px.  `design` defaults to winexe.ICON_DESIGN:
    "afframe" (AF framed by square focus brackets in the corners) or a leaf palette name ("dusk", "amber")."""
    if design is None:
        from nef2tif.winexe import ICON_DESIGN
        design = ICON_DESIGN
    if design in ("affocus", "afsquare", "afcorner", "afframe"):
        return _af_focus_icon(size)
    return _leaf_icon(size, design)


def _af_focus_icon(size):
    """'AF' (the initials, and a camera's autofocus readout) inside square focus brackets set
    in the icon's own corners.  Full bleed: a square tile filling the whole canvas, the largest an
    icon can be drawn (Windows uses at most 256 x 256)."""
    import numpy as np
    from PIL import Image, ImageDraw, ImageFilter, ImageFont
    cream, blush, rose, orchid = (255, 240, 220), (255, 214, 200), (246, 160, 170), (164, 70, 160)
    S = max(1024, size * 8)
    yy, xx = (np.mgrid[0:S, 0:S].astype(np.float32) + 0.5) / S
    aa = 1.0 / S

    def mix(c0, c1, t):
        t = np.clip(t, 0, 1)[..., None]
        return np.asarray(c0, np.float32) * (1 - t) + np.asarray(c1, np.float32) * t

    def box(x0, y0, x1, y1):                     # anti-aliased rectangle coverage
        return (np.clip((xx - x0) / aa + 0.5, 0, 1) * np.clip((x1 - xx) / aa + 0.5, 0, 1)
                * np.clip((yy - y0) / aa + 0.5, 0, 1) * np.clip((y1 - yy) / aa + 0.5, 0, 1))

    tile = np.ones((S, S), np.float32)           # square, edge to edge
    # a deep tile, its soft glow kept in the middle (behind the letters, not the brackets)
    rgb = mix((24, 20, 42), (7, 6, 14), yy)
    rgb += 16 * np.clip(1 - np.hypot(xx - 0.5, yy - 0.38) / 0.5, 0, 1)[..., None]

    # square focus brackets in the icon's corners
    inset, arm = 0.0, 0.28             # flush with the icon edges
    w = max(0.088, 1.6 / size)                   # never thinner than ~1.6 px
    brackets = np.zeros((S, S), np.float32)
    for x0, x1 in ((inset, inset + arm), (1 - inset - arm, 1 - inset)):
        for y0, y1 in ((inset, inset + arm), (1 - inset - arm, 1 - inset)):
            vx = (x0, x0 + w) if x0 == inset else (x1 - w, x1)     # the vertical stroke's x
            hy = (y0, y0 + w) if y0 == inset else (y1 - w, y1)     # the horizontal stroke's y
            brackets = np.maximum(brackets, np.maximum(box(vx[0], y0, vx[1], y1), box(x0, hy[0], x1, hy[1])))

    # "AF" in Bahnschrift Bold, as wide as fits between the brackets
    font_path = r"C:\Windows\Fonts\bahnschrift.ttf"
    if not os.path.exists(font_path):
        font_path = r"C:\Windows\Fonts\segoeuib.ttf"

    def font_at(px):
        f = ImageFont.truetype(font_path, px)
        try:
            f.set_variation_by_name("Bold")
        except (OSError, ValueError):
            pass
        return f

    l, t, r, b = font_at(1000).getbbox("AF", anchor="lt")
    font = font_at(int(1000 * 0.64 * S / (r - l)))
    l, t, r, b = font.getbbox("AF", anchor="lt")
    m = Image.new("L", (S, S), 0)
    ImageDraw.Draw(m).text(((S - (r - l)) / 2 - l, (S - (b - t)) / 2 - t + S * 0.005), "AF",
                           font=font, fill=255, anchor="lt")
    text = np.asarray(m, np.float32) / 255
    ty0, ty1 = (S - (b - t)) / 2 / S, (S + (b - t)) / 2 / S

    # colours as in the concept, the brackets a step brighter for contrast: rose (top) to
    # orchid (bottom); letters cream to blush to rose, top to bottom
    rose_b, orchid_b = (255, 182, 192), (212, 104, 204)
    shape = np.maximum(text, brackets)
    sh = Image.fromarray((shape * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(S * 0.022))
    sh = np.roll(np.asarray(sh, np.float32) / 255, int(S * 0.02), axis=0)[..., None]
    rgb = rgb * (1 - 0.45 * sh)
    bt = 0.05 + 0.9 * (yy - inset) / (1 - 2 * inset)
    rgb = rgb * (1 - brackets[..., None]) + mix(rose_b, orchid_b, bt) * brackets[..., None]
    tt = np.clip(0.13 + 0.68 * (yy - ty0) / (ty1 - ty0), 0, 1)
    tcol = np.where((tt < 0.6)[..., None], mix(cream, blush, tt / 0.6), mix(blush, rose, (tt - 0.6) / 0.4))
    rgb = rgb * (1 - text[..., None]) + tcol * text[..., None]
    img = np.dstack([np.clip(rgb, 0, 255), tile * 255]).astype(np.uint8)
    return Image.fromarray(img, "RGBA").resize((size, size), Image.LANCZOS)


def _leaf_icon(size, palette):
    """A tea leaf drawn as terraced tone zones, like Ansel Adams' Zone System: a dark rim
    stepping up to a bright core.  `palette` is a PALETTES name or a dict."""
    pal = PALETTES[palette] if isinstance(palette, str) else palette
    z0, z1, z2, z3 = pal["zones"]
    import numpy as np
    from PIL import Image, ImageFilter
    S = max(512, size * 4)
    yy, xx = (np.mgrid[0:S, 0:S].astype(np.float32) + 0.5) / S

    def mix(c0, c1, t):
        t = np.clip(t, 0, 1)[..., None]
        return np.asarray(c0, np.float32) * (1 - t) + np.asarray(c1, np.float32) * t

    def ramp(stops, t):
        out = np.zeros(t.shape + (3,), np.float32)
        t = np.clip(t, 0, 1)
        for (p0, c0), (p1, c1) in zip(stops, stops[1:]):
            sel = (t >= p0) & (t <= p1)
            out[sel] = mix(c0, c1, (t[sel] - p0) / (p1 - p0))
        return out

    def blur(a, r):
        im = Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(S * r))
        return np.asarray(im, np.float32) / 255

    # tile: rounded square of deep tea-green glass, lit from the top left
    m, rad = 0.035, 0.225
    qx = np.maximum(np.abs(xx - 0.5) - (0.5 - m - rad), 0)
    qy = np.maximum(np.abs(yy - 0.5) - (0.5 - m - rad), 0)
    tile = np.clip((rad - np.hypot(qx, qy)) * S + 0.5, 0, 1)
    rgb = mix(pal["tile"][0], pal["tile"][1], (yy - m) / (1 - 2 * m))
    rgb += 22 * np.clip(1 - np.hypot(xx - 0.25, yy - 0.2) / 0.55, 0, 1)[..., None]

    # leaf coordinates: u runs base (-1, bottom left) -> tip (+1, top right), v across
    X, Y = xx - 0.52, yy - 0.48
    L = 0.375
    u = (X - Y) / np.sqrt(2) / L
    v = (X + Y) / np.sqrt(2) / L
    v = v + 0.07 * np.clip(u, 0, 1) ** 3 - 0.05 * (1 - u * u)   # a gentle curl at the tip, a slight bow
    ua = u - 0.08 * (1 - u * u)                         # widest a little below the middle
    w = 0.43
    f = (np.abs(v) + np.sqrt(v * v + 4 * w * w * ua * ua)) / (2 * w)   # 1 on the edge, 0 at the core
    leaf = np.clip((1 - f) * S * L * w * 0.9 + 0.5, 0, 1)

    # stem: a short tapered curve beyond the base
    t = np.clip((-u - 0.95) / 0.25, 0, 1)
    stem_v = v - 0.12 * t * t
    stem = np.clip(1 - np.abs(stem_v) / (0.06 * (1 - 0.5 * t) + 2.0 / (S * L)), 0, 1)
    stem *= np.clip((-u - 0.85) * 20, 0, 1) * np.clip((1.22 + u) * 25, 0, 1)

    N = 6 if size >= 32 else 4                          # fewer zones where pixels are scarce
    zone = np.floor(np.clip(f, 0, 0.9999) * N) / N + 0.5 / N
    col = ramp([(0.0, z0), (0.3, z1), (0.62, z2), (1.0, z3)], zone)
    if size >= 48:                                      # hairline gaps between zones
        fr = f * N - np.floor(f * N)
        gap = np.clip(1 - np.minimum(fr, 1 - fr) * N * S * L * w / 3.0, 0, 1) * (f > 1.0 / N)
        col *= 1 - 0.22 * gap[..., None]

    shape = np.maximum(leaf, stem)
    sh = np.roll(blur(shape, 0.028), int(S * 0.022), axis=0)[..., None]
    rgb = rgb * (1 - 0.55 * sh)
    rgb = rgb * (1 - stem[..., None]) + np.asarray(z3, np.float32) * stem[..., None]
    rgb = rgb * (1 - leaf[..., None]) + col * leaf[..., None]

    img = np.dstack([np.clip(rgb, 0, 255), tile * 255]).astype(np.uint8)
    return Image.fromarray(img, "RGBA").resize((size, size), Image.LANCZOS)


def make_icon(path):
    imgs = [render_icon(s) for s in ICON_SIZES]
    imgs[-1].save(path, sizes=[(s, s) for s in ICON_SIZES], append_images=imgs[:-1])


def make_shortcut(lnk, target, args, workdir, icon):
    ps = ("$s=(New-Object -ComObject WScript.Shell).CreateShortcut($env:NEF_LNK);"
          "$s.TargetPath=$env:NEF_TARGET;$s.Arguments=$env:NEF_ARGS;"
          "$s.WorkingDirectory=$env:NEF_WD;$s.IconLocation=$env:NEF_ICON;"
          "$s.Description='Convert and edit Nikon NEF raw files';$s.Save()")
    env = dict(os.environ, NEF_LNK=str(lnk), NEF_TARGET=str(target), NEF_ARGS=args,
               NEF_WD=str(workdir), NEF_ICON=str(icon))
    subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", ps], env=env, check=True)


def link_package():
    """Make `-m nef2tif` work from any folder (a pinned taskbar button starts it from anywhere)."""
    sp = Path(next(p for p in site.getsitepackages() if p.endswith("site-packages")))
    (sp / "nef2tif-app.pth").write_text(str(ROOT) + "\n", "utf-8")


def make_app_exe(ico):
    """'Affinitea.exe' with the app's icon and name; falls back to pythonw.exe."""
    from nef2tif import winexe
    pythonw = Path(sys.executable).with_name("pythonw.exe")
    if sys.platform != "win32":
        return pythonw
    try:
        return winexe.make_launcher(Path(sys.executable).parent, ico)
    except Exception as e:                 # e.g. the app is running and the exe is in use
        print(f"Could not create the app executable ({type(e).__name__}: {e}); using pythonw.exe.")
        old = Path(sys.executable).with_name(winexe.EXE_NAME)
        return old if old.exists() else pythonw


def remove_old_names():
    """Files left by versions called "NEF to TIFF", and icons of earlier designs."""
    from nef2tif import winexe
    old_icons = [p for p in [*APP.glob("affinitea*.ico"), *APP.glob("affinitea*-icon.dll")]
                 if p.name not in (winexe.ICON_FILE, winexe.ICON_LIBRARY)]
    for old in (ROOT / "NEF to TIFF.lnk", Path(sys.executable).with_name("NEF to TIFF.exe"),
                APP / "nef2tif.ico", *old_icons):
        try:
            old.unlink(missing_ok=True)
        except OSError:
            pass


def main():
    from nef2tif import winexe
    APP.mkdir(parents=True, exist_ok=True)
    ico = APP / winexe.ICON_FILE
    make_icon(ico)
    link_package()
    exe = make_app_exe(ico)
    if sys.platform == "win32":
        try:
            winexe.make_icon_library(ico, APP / winexe.ICON_LIBRARY)
        except Exception as e:
            print(f"Could not create the taskbar icon file ({type(e).__name__}: {e}).")
    lnk = ROOT / (winexe.APP_NAME + ".lnk")
    make_shortcut(lnk, exe, "-m nef2tif", ROOT, ico)
    print("Shortcut created:", lnk)
    remove_old_names()
    try:                                   # make Explorer pick up the new icon now
        subprocess.run(["ie4uinit.exe", "-show"], timeout=30)
    except Exception:
        pass
    print("Compiling the image kernel (one time) ...", flush=True)
    from nef2tif import convert
    convert.Converter(2).warmup()
    from nef2tif import develop
    develop.warmup()
    from nef2tif import stack
    stack.warmup()
    print("Kernels ready.")


if __name__ == "__main__":
    main()
