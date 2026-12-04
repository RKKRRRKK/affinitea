"""White balance: colour temperature / tint <-> chromaticity, as in Adobe's DNG SDK.

Temperature is in kelvin, tint in DNG units (positive = magenta, negative = green), so the
numbers line up with what Lightroom / Camera Raw show for raw files.
"""
import math

import numpy as np

# Robertson's isotemperature lines: (mired, u, v, slope)
_TABLE = (
    (0, 0.18006, 0.26352, -0.24341), (10, 0.18066, 0.26589, -0.25479),
    (20, 0.18133, 0.26846, -0.26876), (30, 0.18208, 0.27119, -0.28539),
    (40, 0.18293, 0.27407, -0.30470), (50, 0.18388, 0.27709, -0.32675),
    (60, 0.18494, 0.28021, -0.35156), (70, 0.18611, 0.28342, -0.37915),
    (80, 0.18740, 0.28668, -0.40955), (90, 0.18880, 0.28997, -0.44278),
    (100, 0.19032, 0.29326, -0.47888), (125, 0.19462, 0.30141, -0.58204),
    (150, 0.19962, 0.30921, -0.70471), (175, 0.20525, 0.31647, -0.84901),
    (200, 0.21142, 0.32312, -1.0182), (225, 0.21807, 0.32909, -1.2168),
    (250, 0.22511, 0.33439, -1.4512), (275, 0.23247, 0.33904, -1.7298),
    (300, 0.24010, 0.34308, -2.0637), (325, 0.24792, 0.34655, -2.4681),
    (350, 0.25591, 0.34951, -2.9641), (375, 0.26400, 0.35200, -3.5814),
    (400, 0.27218, 0.35407, -4.3633), (425, 0.28039, 0.35577, -5.3762),
    (450, 0.28863, 0.35714, -6.7262), (475, 0.29685, 0.35823, -8.5955),
    (500, 0.30505, 0.35907, -11.324), (525, 0.31320, 0.35968, -15.628),
    (550, 0.32129, 0.36011, -23.325), (575, 0.32931, 0.36038, -40.770),
    (600, 0.33724, 0.36051, -116.45),
)
_TINT_SCALE = -3000.0

TEMP_MIN, TEMP_MAX = 2000.0, 50000.0
TINT_MIN, TINT_MAX = -150.0, 150.0

# Lightroom's white balance presets for raw files: (temperature K, tint)
PRESETS = {
    "Daylight": (5500, 10), "Cloudy": (6500, 10), "Shade": (7500, 10),
    "Tungsten": (2850, 0), "Fluorescent": (3800, 21), "Flash": (5500, 0),
}


def xy_to_temp(x, y):
    """Chromaticity -> (temperature K, tint)."""
    den = 1.5 - x + 6.0 * y
    u, v = 2.0 * x / den, 3.0 * y / den
    last_dt = last_du = last_dv = 0.0
    for i in range(1, len(_TABLE)):
        r, tu, tv, t = _TABLE[i]
        ln = math.sqrt(1.0 + t * t)
        du, dv = 1.0 / ln, t / ln
        uu, vv = u - tu, v - tv
        dt = -uu * dv + vv * du
        if dt <= 0.0 or i == len(_TABLE) - 1:
            dt = -min(dt, 0.0)
            f = 0.0 if i == 1 else dt / (last_dt + dt)
            r0, u0, v0, _ = _TABLE[i - 1]
            temp = 1.0e6 / (r0 * f + r * (1.0 - f)) if (r0 * f + r * (1.0 - f)) > 0 else TEMP_MAX
            uu = u - (u0 * f + tu * (1.0 - f))
            vv = v - (v0 * f + tv * (1.0 - f))
            du = du * (1.0 - f) + last_du * f
            dv = dv * (1.0 - f) + last_dv * f
            ln = math.sqrt(du * du + dv * dv)
            return temp, (uu * du / ln + vv * dv / ln) * _TINT_SCALE
        last_dt, last_du, last_dv = dt, du, dv
    raise AssertionError("unreachable")


def temp_to_xy(temp, tint):
    """(temperature K, tint) -> chromaticity (x, y)."""
    r = 1.0e6 / temp
    offset = tint / _TINT_SCALE
    n = len(_TABLE)
    for i in range(n - 1):
        if r < _TABLE[i + 1][0] or i == n - 2:
            r0, u0, v0, t0 = _TABLE[i]
            r1, u1, v1, t1 = _TABLE[i + 1]
            f = (r1 - r) / (r1 - r0)
            u = u0 * f + u1 * (1.0 - f)
            v = v0 * f + v1 * (1.0 - f)
            l0, l1 = math.sqrt(1.0 + t0 * t0), math.sqrt(1.0 + t1 * t1)
            uu = f / l0 + (1.0 - f) / l1
            vv = t0 / l0 * f + t1 / l1 * (1.0 - f)
            ln = math.sqrt(uu * uu + vv * vv)
            u += uu / ln * offset
            v += vv / ln * offset
            den = u - 4.0 * v + 2.0
            return 1.5 * u / den, v / den
    raise AssertionError("unreachable")


def xy_to_xyz(x, y):
    return np.array([x / y, 1.0, (1.0 - x - y) / y])


def xyz_to_xy(xyz):
    xyz = np.asarray(xyz, np.float64)
    s = xyz.sum()
    return xyz[0] / s, xyz[1] / s


def clamp_temp(t):
    return float(min(max(t, TEMP_MIN), TEMP_MAX))


def clamp_tint(t):
    return float(min(max(t, TINT_MIN), TINT_MAX))
