"""NEF2TIF - fast, lossless-quality Nikon NEF to 16-bit TIFF converter."""
import os

# Keep Numba's compiled-kernel cache out of the (OneDrive-synced) source folder.
if "NUMBA_CACHE_DIR" not in os.environ:
    os.environ["NUMBA_CACHE_DIR"] = os.path.join(
        os.environ.get("LOCALAPPDATA") or os.path.expanduser("~"), "NEF2TIF", "numba-cache")

__version__ = "1.0"
