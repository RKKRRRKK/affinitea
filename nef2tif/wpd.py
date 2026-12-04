"""Raw PTP operations over Windows Portable Devices (WPD), the route digiCamControl takes.

The camera stays on Windows' own MTP driver (no Zadig/libusb driver swap, Explorer keeps
working).  The driver's "MTP vendor extension" commands carry any PTP operation (a code, up to
five parameters and an optional data phase) to the camera and return its response code.

COM is called through ctypes vtables, as in winexe.py, so no extra package is needed.  Every
object here belongs to the thread that created it: the camera thread calls co_initialize() first
and then does all its work itself.
"""
import ctypes
import uuid
from ctypes import POINTER, byref, c_uint16, c_uint32, c_uint64, c_void_p, c_wchar_p

_ole32 = ctypes.OleDLL("ole32")
_ole32.CoTaskMemFree.argtypes = [c_void_p]
_ole32.CoTaskMemFree.restype = None


class GUID(ctypes.Structure):
    _fields_ = [("d1", c_uint32), ("d2", c_uint16), ("d3", c_uint16), ("d4", ctypes.c_ubyte * 8)]

    @classmethod
    def of(cls, s):
        u = uuid.UUID(s)
        g = cls()
        g.d1, g.d2, g.d3 = u.fields[0], u.fields[1], u.fields[2]
        g.d4[:] = list(u.bytes[8:])
        return g


class PROPERTYKEY(ctypes.Structure):
    _fields_ = [("fmtid", GUID), ("pid", c_uint32)]


def _key(fmtid, pid):
    return PROPERTYKEY(GUID.of(fmtid), pid)


class PROPVARIANT(ctypes.Structure):      # 24 bytes on x64; only VT_UI4 is used here
    _fields_ = [("vt", c_uint16), ("r1", c_uint16), ("r2", c_uint16), ("r3", c_uint16),
                ("val", c_uint64), ("val2", c_void_p)]


VT_UI4 = 19

CLSID_PortableDeviceManager = "{0AF10CEC-2ECD-4B92-9581-34F6AE0637F3}"
CLSID_PortableDeviceFTM = "{F7C0039A-4762-488A-B4B3-760EF9A1BA9B}"
CLSID_PortableDeviceValues = "{0C15D503-D017-47CE-9016-7B3F978721CC}"
CLSID_PortableDevicePropVariantCollection = "{08A99E2F-6D6D-4B80-AF5A-BAF2BCBE4CB9}"
IID_IPortableDeviceManager = "{A1567595-4C2F-4574-A6FA-ECEF917B9A40}"
IID_IPortableDevice = "{625E2DF8-6392-4CF0-9AD1-3CFA5F17775C}"
IID_IPortableDeviceValues = "{6848F6F2-3155-4F86-B6F5-263EEEAB3143}"
IID_IPortableDevicePropVariantCollection = "{89B2E422-4F1B-4316-BCEF-A44AFEA83EB3}"

_CLIENT = "{204D9F0C-2292-4080-9F42-40664E70F859}"
WPD_CLIENT_NAME = _key(_CLIENT, 2)
WPD_CLIENT_MAJOR_VERSION = _key(_CLIENT, 3)
WPD_CLIENT_MINOR_VERSION = _key(_CLIENT, 4)
WPD_CLIENT_REVISION = _key(_CLIENT, 5)
WPD_CLIENT_SECURITY_QUALITY_OF_SERVICE = _key(_CLIENT, 8)
SECURITY_IMPERSONATION = 2 << 16

_COMMON = "{F0422A9C-5DC8-4440-B5BD-5DF28835658A}"
WPD_PROPERTY_COMMON_COMMAND_CATEGORY = _key(_COMMON, 1001)
WPD_PROPERTY_COMMON_COMMAND_ID = _key(_COMMON, 1002)
WPD_PROPERTY_COMMON_HRESULT = _key(_COMMON, 1003)

_MTP = "{4D545058-1A2E-4106-A357-771E0819FC56}"
WPD_CATEGORY_MTP_EXT_VENDOR_OPERATIONS = GUID.of(_MTP)
CMD_WITHOUT_DATA = 12
CMD_WITH_DATA_TO_READ = 13
CMD_WITH_DATA_TO_WRITE = 14
CMD_READ_DATA = 15
CMD_WRITE_DATA = 16
CMD_END_DATA_TRANSFER = 17
P_OPERATION_CODE = _key(_MTP, 1001)
P_OPERATION_PARAMS = _key(_MTP, 1002)
P_RESPONSE_CODE = _key(_MTP, 1003)
P_RESPONSE_PARAMS = _key(_MTP, 1004)
P_TRANSFER_CONTEXT = _key(_MTP, 1006)
P_TRANSFER_TOTAL_DATA_SIZE = _key(_MTP, 1007)
P_TRANSFER_NUM_BYTES_TO_READ = _key(_MTP, 1008)
P_TRANSFER_NUM_BYTES_READ = _key(_MTP, 1009)
P_TRANSFER_NUM_BYTES_TO_WRITE = _key(_MTP, 1010)
P_TRANSFER_DATA = _key(_MTP, 1012)
P_OPTIMAL_TRANSFER_BUFFER_SIZE = _key(_MTP, 1013)

READ_CHUNK = 1 << 20                     # bytes per read; large NEFs come in ~25-30 pieces


class WpdError(OSError):
    """A failed COM/driver call.  .hresult is the unsigned HRESULT."""

    def __init__(self, hresult, where):
        self.hresult = hresult & 0xFFFFFFFF
        super().__init__(f"{where} failed: {describe_hresult(self.hresult)}")


def describe_hresult(hr):
    hr &= 0xFFFFFFFF
    text = ""
    if (hr >> 16) == 0x8007:                         # a Win32 error code: Windows has the text
        try:
            text = ctypes.FormatError(hr & 0xFFFF).strip()
        except Exception:
            text = ""
    return f"0x{hr:08X}" + (f" ({text})" if text else "")


def co_initialize():
    """Join this thread to COM's multithreaded apartment (call once, on the camera thread)."""
    try:
        _ole32.CoInitializeEx(None, 0)               # COINIT_MULTITHREADED
    except OSError as e:
        if (e.winerror or 0) & 0xFFFFFFFF != 0x80010106:     # RPC_E_CHANGED_MODE: already set up
            raise


def co_uninitialize():
    try:
        ctypes.windll.ole32.CoUninitialize()
    except Exception:
        pass


# ------------------------------------------------------------------ COM plumbing

_protos = {}


class _Com:
    """An owned COM interface pointer; methods are called by vtable index."""
    __slots__ = ("p",)

    def __init__(self, p):
        self.p = p if isinstance(p, c_void_p) else c_void_p(p)

    def call(self, index, argtypes, *args, where="COM call"):
        proto = _protos.get(argtypes)
        if proto is None:
            proto = _protos[argtypes] = ctypes.WINFUNCTYPE(ctypes.HRESULT, c_void_p, *argtypes)
        fn = proto(ctypes.cast(self.p, POINTER(POINTER(c_void_p)))[0][index])
        try:
            return fn(self.p, *args)
        except OSError as e:
            raise WpdError(e.winerror if e.winerror is not None else -1, where) from None

    def release(self):
        if self.p and self.p.value:
            fn = ctypes.WINFUNCTYPE(ctypes.c_ulong, c_void_p)(
                ctypes.cast(self.p, POINTER(POINTER(c_void_p)))[0][2])
            fn(self.p)
        self.p = None

    def __del__(self):
        try:
            self.release()
        except Exception:
            pass


def _create(clsid, iid):
    p = c_void_p()
    try:
        _ole32.CoCreateInstance(byref(GUID.of(clsid)), None, 1, byref(GUID.of(iid)), byref(p))
    except OSError as e:
        raise WpdError(e.winerror or -1, "Creating a WPD object") from None
    return _Com(p)


_PK = POINTER(PROPERTYKEY)


class Values(_Com):
    """IPortableDeviceValues (only the methods used here; indices follow its vtable)."""
    __slots__ = ()

    @classmethod
    def new(cls):
        c = _create(CLSID_PortableDeviceValues, IID_IPortableDeviceValues)
        v, c.p = cls(c.p), None
        return v

    def set_str(self, k, s):
        self.call(7, (_PK, c_wchar_p), byref(k), s)

    def get_str(self, k):
        out = c_void_p()
        self.call(8, (_PK, POINTER(c_void_p)), byref(k), byref(out), where="Reading a WPD value")
        try:
            return ctypes.wstring_at(out.value) if out.value else ""
        finally:
            _ole32.CoTaskMemFree(out)

    def set_u32(self, k, v):
        self.call(9, (_PK, c_uint32), byref(k), v)

    def get_u32(self, k):
        out = c_uint32()
        self.call(10, (_PK, POINTER(c_uint32)), byref(k), byref(out), where="Reading a WPD value")
        return out.value

    def set_u64(self, k, v):
        self.call(13, (_PK, c_uint64), byref(k), v)

    def get_u64(self, k):
        out = c_uint64()
        self.call(14, (_PK, POINTER(c_uint64)), byref(k), byref(out), where="Reading a WPD value")
        return out.value

    def get_error(self, k):
        out = ctypes.c_int32()
        self.call(20, (_PK, POINTER(ctypes.c_int32)), byref(k), byref(out), where="Reading a WPD value")
        return out.value & 0xFFFFFFFF

    def set_guid(self, k, g):
        self.call(27, (_PK, POINTER(GUID)), byref(k), byref(g))

    def set_buffer(self, k, data):
        buf = (ctypes.c_ubyte * max(len(data), 1)).from_buffer_copy(bytes(data) or b"\0")
        self.call(29, (_PK, c_void_p, c_uint32), byref(k), ctypes.cast(buf, c_void_p), len(data))

    def set_empty_buffer(self, k, n):
        buf = (ctypes.c_ubyte * n)()
        self.call(29, (_PK, c_void_p, c_uint32), byref(k), ctypes.cast(buf, c_void_p), n)

    def get_buffer(self, k):
        out, n = c_void_p(), c_uint32()
        self.call(30, (_PK, POINTER(c_void_p), POINTER(c_uint32)), byref(k), byref(out), byref(n),
                  where="Reading a WPD buffer")
        try:
            return ctypes.string_at(out.value, n.value) if out.value and n.value else b""
        finally:
            _ole32.CoTaskMemFree(out)

    def set_collection(self, k, coll):
        self.call(33, (_PK, c_void_p), byref(k), coll.p)

    def get_collection(self, k):
        out = c_void_p()
        self.call(34, (_PK, POINTER(c_void_p)), byref(k), byref(out), where="Reading a WPD value")
        return PropVariantCollection(out)


class PropVariantCollection(_Com):
    __slots__ = ()

    @classmethod
    def new(cls):
        c = _create(CLSID_PortableDevicePropVariantCollection, IID_IPortableDevicePropVariantCollection)
        v, c.p = cls(c.p), None
        return v

    def add_u32(self, v):
        pv = PROPVARIANT(vt=VT_UI4, val=v & 0xFFFFFFFF)
        self.call(5, (POINTER(PROPVARIANT),), byref(pv))

    def u32_list(self):
        n = c_uint32()
        self.call(3, (POINTER(c_uint32),), byref(n))
        out = []
        for i in range(n.value):
            pv = PROPVARIANT()
            self.call(4, (c_uint32, POINTER(PROPVARIANT)), i, byref(pv))
            out.append(pv.val & 0xFFFFFFFF)
            ctypes.windll.ole32.PropVariantClear(byref(pv))
        return out


# ------------------------------------------------------------------ devices

def list_devices():
    """[(pnp_id, friendly name, manufacturer), ...] of the portable devices Windows sees now."""
    mgr = _create(CLSID_PortableDeviceManager, IID_IPortableDeviceManager)
    mgr.call(4, (), where="Refreshing the device list")
    n = c_uint32()
    mgr.call(3, (c_void_p, POINTER(c_uint32)), None, byref(n), where="Listing devices")
    if not n.value:
        return []
    ids = (c_void_p * n.value)()
    mgr.call(3, (c_void_p, POINTER(c_uint32)), ids, byref(n), where="Listing devices")
    out = []
    for i in range(n.value):
        if not ids[i]:
            continue
        pnp = ctypes.wstring_at(ids[i])
        _ole32.CoTaskMemFree(ids[i])
        out.append((pnp, _device_string(mgr, 5, pnp), _device_string(mgr, 7, pnp)))
    return out


def _device_string(mgr, index, pnp):
    n = c_uint32()
    try:
        mgr.call(index, (c_wchar_p, c_wchar_p, POINTER(c_uint32)), pnp, None, byref(n))
        buf = ctypes.create_unicode_buffer(n.value + 1)
        mgr.call(index, (c_wchar_p, c_wchar_p, POINTER(c_uint32)), pnp, buf, byref(n))
        return buf.value
    except WpdError:
        return ""


class Device:
    """An open portable device that executes raw PTP operations."""

    def __init__(self, pnp_id, client_name="Affinitea"):
        self.pnp_id = pnp_id
        dev = _create(CLSID_PortableDeviceFTM, IID_IPortableDevice)
        info = Values.new()
        info.set_str(WPD_CLIENT_NAME, client_name)
        info.set_u32(WPD_CLIENT_MAJOR_VERSION, 1)
        info.set_u32(WPD_CLIENT_MINOR_VERSION, 0)
        info.set_u32(WPD_CLIENT_REVISION, 0)
        info.set_u32(WPD_CLIENT_SECURITY_QUALITY_OF_SERVICE, SECURITY_IMPERSONATION)
        dev.call(3, (c_wchar_p, c_void_p), pnp_id, info.p, where="Opening the camera")
        self.dev = dev

    def close(self):
        if self.dev is not None:
            try:
                self.dev.call(8, ())                 # Close
            except WpdError:
                pass
            self.dev.release()
            self.dev = None

    # -- one WPD command
    def _send(self, values, what):
        out = c_void_p()
        self.dev.call(4, (c_uint32, c_void_p, POINTER(c_void_p)), 0, values.p, byref(out), where=what)
        res = Values(out)
        hr = res.get_error(WPD_PROPERTY_COMMON_HRESULT)
        if hr & 0x80000000:
            raise WpdError(hr, what)
        return res

    @staticmethod
    def _command(cmd_id):
        v = Values.new()
        v.set_guid(WPD_PROPERTY_COMMON_COMMAND_CATEGORY, WPD_CATEGORY_MTP_EXT_VENDOR_OPERATIONS)
        v.set_u32(WPD_PROPERTY_COMMON_COMMAND_ID, cmd_id)
        return v

    def execute(self, code, params=(), data=None, read=False, what=None):
        """Run one PTP operation.  -> (response code, [response params], data read or None).

        `data` (bytes) is sent to the camera; `read=True` collects the camera's data phase."""
        what = what or f"PTP operation 0x{code:04X}"
        v = self._command(CMD_WITH_DATA_TO_WRITE if data is not None else
                          CMD_WITH_DATA_TO_READ if read else CMD_WITHOUT_DATA)
        v.set_u32(P_OPERATION_CODE, code)
        coll = PropVariantCollection.new()
        for p in params:
            coll.add_u32(p)
        v.set_collection(P_OPERATION_PARAMS, coll)
        if data is not None:
            v.set_u64(P_TRANSFER_TOTAL_DATA_SIZE, len(data))
        res = self._send(v, what)
        if data is None and not read:
            return self._response(res) + (None,)
        ctx = res.get_str(P_TRANSFER_CONTEXT)
        got = None
        try:
            if read:
                try:
                    total = res.get_u64(P_TRANSFER_TOTAL_DATA_SIZE)
                except WpdError:
                    total = 0
                got = self._read_all(ctx, total, what)
            else:
                self._write_all(ctx, data, what)
        finally:
            # always end the transfer: a transfer left open keeps the driver (and the camera) busy
            end = self._command(CMD_END_DATA_TRANSFER)
            end.set_str(P_TRANSFER_CONTEXT, ctx)
            res = self._send(end, what)
        return self._response(res) + (got,)

    def _read_all(self, ctx, total, what):
        parts, got = [], 0
        while total == 0 or got < total:
            n = READ_CHUNK if total == 0 else min(READ_CHUNK, total - got)
            r = self._command(CMD_READ_DATA)
            r.set_str(P_TRANSFER_CONTEXT, ctx)
            r.set_u32(P_TRANSFER_NUM_BYTES_TO_READ, n)
            r.set_empty_buffer(P_TRANSFER_DATA, n)
            res = self._send(r, what)
            k = res.get_u32(P_TRANSFER_NUM_BYTES_READ)
            if k:
                parts.append(res.get_buffer(P_TRANSFER_DATA)[:k])
                got += k
            if k < n:
                break
        return b"".join(parts)

    def _write_all(self, ctx, data, what):
        w = self._command(CMD_WRITE_DATA)
        w.set_str(P_TRANSFER_CONTEXT, ctx)
        w.set_u32(P_TRANSFER_NUM_BYTES_TO_WRITE, len(data))
        w.set_buffer(P_TRANSFER_DATA, data)
        self._send(w, what)

    @staticmethod
    def _response(res):
        code = res.get_u32(P_RESPONSE_CODE)
        try:
            params = res.get_collection(P_RESPONSE_PARAMS).u32_list()
        except WpdError:
            params = []
        return code, params
