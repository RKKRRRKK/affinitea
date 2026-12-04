"""python -m nef2tif [files...]      -> desktop app
   python -m nef2tif --cli ...       -> command line (see --cli --help)"""
import os
import sys
import traceback


def _run():
    if len(sys.argv) > 1 and sys.argv[1] == "--cli":
        from .cli import main
        return main(sys.argv[2:])
    try:
        from .gui import main
        main(sys.argv[1:])
    except Exception:
        # pythonw has no console: leave a log and tell the user where it is
        log = os.path.join(os.environ.get("LOCALAPPDATA") or os.path.expanduser("~"), "NEF2TIF", "crash.log")
        os.makedirs(os.path.dirname(log), exist_ok=True)
        with open(log, "w", encoding="utf-8") as f:
            traceback.print_exc(file=f)
        try:
            import ctypes
            ctypes.windll.user32.MessageBoxW(None, f"Affinitea crashed. Details were saved to:\n{log}",
                                             "Affinitea", 0x10)
        except Exception:
            pass
        raise
    return 0


sys.exit(_run())
