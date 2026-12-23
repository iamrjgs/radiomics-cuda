"""Minimal NIfTI-1 reader, so the harness needs only numpy and scipy."""
import gzip
import struct

import numpy as np

_DTYPES = {2: "u1", 4: "i2", 8: "i4", 16: "f4", 64: "f8", 256: "i1", 512: "u2", 768: "u4"}


def read(path):
    """Return (array as (z, y, x), spacing as (z, y, x))."""
    raw = open(path, "rb").read()
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    end = "<" if struct.unpack("<i", raw[:4])[0] == 348 else ">"
    dim = struct.unpack(end + "8h", raw[40:56])
    if dim[0] < 3 or any(d > 1 for d in dim[4 : dim[0] + 1]):
        raise ValueError(f"{path}: expected a 3D image, got dim={dim}")
    code = struct.unpack(end + "h", raw[70:72])[0]
    pixdim = struct.unpack(end + "8f", raw[76:108])
    offset, slope, inter = struct.unpack(end + "3f", raw[108:120])
    shape = dim[3], dim[2], dim[1]
    arr = np.frombuffer(raw, end + _DTYPES[code], count=int(np.prod(shape)), offset=int(offset))
    arr = arr.reshape(shape).astype(np.float64)
    if slope not in (0.0, 1.0) or inter != 0.0:
        arr = arr * (slope or 1.0) + inter
    # Header spacing is float32: recover the intended decimal (0.977, not 0.97699999)
    return arr, tuple(round(float(s), 5) for s in (pixdim[3], pixdim[2], pixdim[1]))
