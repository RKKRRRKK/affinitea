"""Colour science: output colour spaces, camera matrices, transfer-curve LUTs, ICC profiles."""
import datetime
import struct

import numpy as np

from . import look as _look

LOOKS = ("camera", "neutral")

D65_XYZ = np.array([0.95047, 1.0, 1.08883])
D50_XYZ = np.array([0.9642, 1.0, 0.8249])      # ICC PCS illuminant

SPACES = {
    "srgb": {
        "label": "sRGB",
        "desc": "sRGB IEC61966-2.1",
        "primaries": ((0.6400, 0.3300), (0.3000, 0.6000), (0.1500, 0.0600)),
        "white": D65_XYZ,
        "gamma": None,                      # None = sRGB piecewise curve
    },
    "adobe": {
        "label": "Adobe RGB (1998)",
        "desc": "Adobe RGB (1998) compatible",
        "primaries": ((0.6400, 0.3300), (0.2100, 0.7100), (0.1500, 0.0600)),
        "white": D65_XYZ,
        "gamma": 563 / 256,                 # 2.19921875, exactly as stored in ICC u8Fixed8
    },
    "prophoto": {
        "label": "ProPhoto RGB",
        "desc": "ProPhoto RGB compatible",
        "primaries": ((0.7347, 0.2653), (0.1596, 0.8404), (0.0366, 0.0001)),
        "white": D50_XYZ,
        "gamma": 461 / 256,                 # 1.80078125, exactly as stored in ICC u8Fixed8
    },
}

_BRADFORD = np.array([[0.8951, 0.2664, -0.1614],
                      [-0.7502, 1.7135, 0.0367],
                      [0.0389, -0.0685, 1.0296]])


def rgb_to_xyz(space):
    """3x3 matrix: linear RGB of `space` -> XYZ relative to the space's own white."""
    sp = SPACES[space]
    P = np.array([[x / y, 1.0, (1 - x - y) / y] for x, y in sp["primaries"]]).T
    S = np.linalg.solve(P, sp["white"])
    return P * S


def bradford(src_white, dst_white):
    a = _BRADFORD @ src_white
    b = _BRADFORD @ dst_white
    return np.linalg.inv(_BRADFORD) @ np.diag(b / a) @ _BRADFORD


def rgb_to_xyz_d50(space):
    """Colorants as stored in an ICC profile (chromatically adapted to D50)."""
    m = rgb_to_xyz(space)
    w = SPACES[space]["white"]
    if not np.allclose(w, D50_XYZ):
        m = bradford(w, D50_XYZ) @ m
    return m


def camera_to_output(cam_xyz, space, look="neutral"):
    """Matrix taking white-balanced camera RGB to linear output RGB.

    cam_xyz is the 3x3 XYZ(D65)->camera matrix (Adobe DNG ColorMatrix / LibRaw rgb_xyz_matrix).
    Follows dcraw/LibRaw: rows of cam->sRGB are normalised so camera white maps to output white.
    """
    cam_xyz = np.asarray(cam_xyz, np.float64)[:3, :3]
    srgb_xyz = rgb_to_xyz("srgb")
    cam_rgb = cam_xyz @ srgb_xyz
    cam_rgb = cam_rgb / cam_rgb.sum(axis=1, keepdims=True)
    rgb_cam = np.linalg.inv(cam_rgb)                 # camera -> linear sRGB
    if look == "camera":
        rgb_cam = _look.MATRIX @ rgb_cam             # Nikon colour rendering
    if space == "srgb":
        return rgb_cam
    xyz_out = np.linalg.inv(rgb_to_xyz(space))
    conv = xyz_out @ bradford(D65_XYZ, SPACES[space]["white"]) @ srgb_xyz \
        if not np.allclose(SPACES[space]["white"], D65_XYZ) else xyz_out @ srgb_xyz
    return conv @ rgb_cam


def encode_curve(x, space):
    """Linear [0,1] -> encoded [0,1] for the space's transfer function."""
    g = SPACES[space]["gamma"]
    x = np.clip(np.asarray(x, np.float64), 0.0, 1.0)
    if g is None:
        return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)
    return np.power(x, 1.0 / g)


def decode_curve(v, space):
    g = SPACES[space]["gamma"]
    v = np.clip(np.asarray(v, np.float64), 0.0, 1.0)
    if g is None:
        return np.where(v <= 0.04045, v / 12.92, np.power((v + 0.055) / 1.055, 2.4))
    return np.power(v, g)


def make_lut(space, linear=False, look="neutral"):
    """65536-entry uint16 LUT from linear 16-bit to encoded 16-bit (tone curve included)."""
    x = np.arange(65536, dtype=np.float64) / 65535.0
    if look == "camera":
        x = _look.tone(x)
    y = x if linear else encode_curve(x, space)
    return np.round(y * 65535.0).astype(np.uint16)


# --------------------------------------------------------------------------- ICC

def _s15f16(v):
    return struct.pack(">i", int(round(v * 65536.0)))


def _xyz_tag(xyz):
    return b"XYZ " + b"\0" * 4 + b"".join(_s15f16(v) for v in xyz)


def _desc_tag(text):
    a = text.encode("ascii") + b"\0"
    return (b"desc" + b"\0" * 4 + struct.pack(">I", len(a)) + a
            + struct.pack(">II", 0, 0) + struct.pack(">HB", 0, 0) + b"\0" * 67)


def _text_tag(text):
    return b"text" + b"\0" * 4 + text.encode("ascii") + b"\0"


def _curv_tag(space):
    g = SPACES[space]["gamma"]
    if g is None:
        n = 1024
        lin = decode_curve(np.linspace(0.0, 1.0, n), space)
        vals = np.round(lin * 65535.0).astype(">u2").tobytes()
        return b"curv" + b"\0" * 4 + struct.pack(">I", n) + vals
    return b"curv" + b"\0" * 4 + struct.pack(">IH", 1, int(round(g * 256)))


def make_icc(space):
    """Build a compact ICC v2.1 matrix/TRC display profile for an output space."""
    m = rgb_to_xyz_d50(space)
    curv = _curv_tag(space)
    tags = [
        (b"desc", _desc_tag(SPACES[space]["desc"])),
        (b"cprt", _text_tag("No copyright, use freely")),
        (b"wtpt", _xyz_tag(D50_XYZ)),
        (b"rXYZ", _xyz_tag(m[:, 0])),
        (b"gXYZ", _xyz_tag(m[:, 1])),
        (b"bXYZ", _xyz_tag(m[:, 2])),
        (b"rTRC", curv),
        (b"gTRC", curv),            # identical data: shared by offset
        (b"bTRC", curv),
    ]
    table_len = 4 + 12 * len(tags)
    off = 128 + table_len
    table = struct.pack(">I", len(tags))
    data = b""
    placed = {}
    for sig, payload in tags:
        if payload in placed:
            o = placed[payload]
        else:
            o = off + len(data)
            placed[payload] = o
            data += payload + b"\0" * (-len(payload) % 4)
        table += sig + struct.pack(">II", o, len(payload))
    size = 128 + table_len + len(data)
    now = datetime.datetime.now()
    header = (struct.pack(">I", size) + b"\0" * 4 + bytes([2, 0x10, 0, 0])
              + b"mntr" + b"RGB " + b"XYZ "
              + struct.pack(">6H", now.year, now.month, now.day, now.hour, now.minute, now.second)
              + b"acsp" + b"MSFT" + struct.pack(">I", 0) + b"\0" * 8 + b"\0" * 8
              + struct.pack(">I", 0)
              + b"".join(_s15f16(v) for v in D50_XYZ)
              + b"\0" * 4 + b"\0" * 16 + b"\0" * 28)
    assert len(header) == 128
    return header + table + data
