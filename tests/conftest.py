import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SAMPLES = Path(os.environ.get("NEF2TIF_SAMPLES", r"D:\New folder\raws"))


@pytest.fixture(scope="session")
def sample_nefs():
    files = sorted(SAMPLES.glob("*.nef")) + sorted(SAMPLES.glob("*.NEF")) if SAMPLES.is_dir() else []
    if not files:
        pytest.skip(f"no sample NEFs in {SAMPLES} (set NEF2TIF_SAMPLES)")
    return files


@pytest.fixture(scope="session")
def converter():
    from nef2tif import convert
    c = convert.Converter()
    c.warmup()
    yield c
    c.close()
