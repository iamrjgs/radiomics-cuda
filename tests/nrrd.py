"""Just enough NRRD to read PyRadiomics' sample cases."""
import gzip
import re

import numpy as np

T = {"short": "<i2", "unsigned char": "u1", "uchar": "u1", "float": "<f4", "int": "<i4",
     "unsigned short": "<u2", "signed char": "i1", "double": "<f8", "unsigned int": "<u4"}


def read(path):
    raw = open(path, "rb").read()
    i = raw.index(b"\n\n")
    h = dict(ln.split(": ", 1) for ln in raw[:i].decode().splitlines() if ": " in ln)
    data = raw[i + 2:]
    if h["encoding"] in ("gzip", "gz"):
        data = gzip.decompress(data)
    a = np.frombuffer(data, T[h["type"]]).reshape([int(x) for x in h["sizes"].split()][::-1])
    d = re.findall(r"\(([^)]*)\)", h["space directions"])
    sp = [float(np.linalg.norm([float(q) for q in g.split(",")])) for g in d]
    return a, tuple(sp[::-1])
