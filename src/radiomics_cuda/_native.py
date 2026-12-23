"""Builds and loads the compiled backends."""
from __future__ import annotations

import ctypes as C
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

NATIVE = Path(__file__).resolve().parent / "native"
BUILD = Path(os.environ.get("RADIOMICS_CUDA_BUILD", NATIVE / "build"))
CXXFLAGS = ["-O3", "-std=c++17", "-shared", "-fPIC", "-fopenmp", "-ffp-contract=off",
            "-Wall", "-Wno-unknown-pragmas"]
# cpu       OpenMP
# cuda      the real GPU build
# emulated  the GPU source compiled for the CPU through cuda_emulator.h: for testing only
TARGETS = ("cpu", "cuda", "emulated")


def library(target):
    return BUILD / f"libradiomics_{target}.so"


def _compile(cmd, log):
    # Compilers get a temporary folder next to the output. On clusters $TMPDIR often names a job
    # folder that does not exist (for example inside a container), and nvcc then gives up.
    with tempfile.TemporaryDirectory(dir=BUILD, prefix="tmp_") as tmp:
        r = subprocess.run(cmd, capture_output=True, text=True, env={**os.environ, "TMPDIR": tmp})
    log.append(f"$ {' '.join(cmd)}\nexit code {r.returncode}\n{r.stdout}{r.stderr}")
    return r


def build(target, extra=()):
    """Compile one backend and return the path of the library.

    The GPU build targets the GPUs of this machine; $RADIOMICS_CUDA_ARCH overrides that
    (for example sm_70, or all-major for a library that runs elsewhere)."""
    BUILD.mkdir(parents=True, exist_ok=True)
    out = library(target)
    cxx = os.environ.get("CXX", "g++")
    alternatives = [[]]
    if target == "cpu":
        cmd = [cxx, *CXXFLAGS, "-march=native", *extra, str(NATIVE / "cpu.cpp"), "-o", str(out)]
    elif target == "emulated":
        cmd = [cxx, *CXXFLAGS, *extra, "-DRC_EMULATE_CUDA", "-pthread", "-x", "c++", str(NATIVE / "cuda.cu"),
               "-o", str(out)]
    elif target == "cuda":
        nvcc = os.environ.get("NVCC") or shutil.which("nvcc")
        if not nvcc:
            raise RuntimeError("nvcc not found: install the CUDA toolkit or set NVCC")
        # --fmad=false: fused multiply-add would make equal products compare unequal, and
        # PyRadiomics' special cases (x == 0) depend on exact equality
        cmd = [nvcc, "-O3", "-std=c++17", "--shared", "--fmad=false", "-Xcompiler",
               "-fPIC,-fopenmp,-ffp-contract=off", "-lgomp", *extra, str(NATIVE / "cuda.cu"),
               "-o", str(out)]
        # Without -arch, nvcc generates code for a much older GPU generation
        arch = os.environ.get("RADIOMICS_CUDA_ARCH")
        alternatives = [[f"-arch={arch}"]] if arch else [["-arch=native"], ["-arch=all-major"], []]
    else:
        raise ValueError(f"unknown target {target!r}, expected one of {TARGETS}")
    log = []
    for more in alternatives:
        r = _compile([*cmd, *more], log)
        if r.returncode and "unsupported GNU version" in r.stderr + r.stdout:
            r = _compile([*cmd, *more, "-allow-unsupported-compiler"], log)
        if r.returncode == 0 or "arch" not in (r.stderr + r.stdout).lower():
            break  # only an architecture problem is worth another try
    out.with_suffix(".log").write_text("\n".join(log))
    if r.returncode:
        raise RuntimeError("\n".join(log))
    if r.stderr.strip():
        print(r.stderr, file=sys.stderr)
    return out


class Vec3(C.Structure):
    _fields_ = [(k, C.c_int) for k in "zyx"]


_pd, _pi, _pb, _pv = C.POINTER(C.c_double), C.POINTER(C.c_int), C.POINTER(C.c_ubyte), C.POINTER(Vec3)


class MapParams(C.Structure):  # rc_voxel.h
    _fields_ = [("image", _pd), ("levels", _pi), ("use", _pb), ("nz", C.c_int), ("ny", C.c_int),
                ("nx", C.c_int), ("radius", C.c_int), ("flat_axis", C.c_int), ("classes", C.c_int),
                ("symmetric", C.c_int), ("gldm_a", C.c_int), ("n_levels", C.c_int),
                ("Ng", C.c_double), ("shift", C.c_double), ("voxel_volume", C.c_double),
                ("pairs", _pv), ("n_pairs", C.c_int), ("lines", _pv), ("n_lines", C.c_int),
                ("around", _pv), ("n_around", C.c_int), ("touch", _pv), ("n_touch", C.c_int),
                ("log2n", _pd), ("inv", _pd), ("skip_mcc", C.c_int)]  # set by the library


class SegmentParams(C.Structure):  # rc_segment.h
    _fields_ = [("lv", _pi), ("nz", C.c_int), ("ny", C.c_int), ("nx", C.c_int), ("L", C.c_int),
                ("gl", _pd), ("Ng", C.c_double), ("classes", C.c_int), ("symmetric", C.c_int),
                ("gldm_a", C.c_int), ("pairs", _pv), ("n_pairs", C.c_int), ("lines", _pv),
                ("n_lines", C.c_int), ("around", _pv), ("n_around", C.c_int), ("touch", _pv),
                ("n_touch", C.c_int), ("w_glcm", _pd), ("w_glrlm", _pd)]


def ptr(a, t):
    return None if a is None else a.ctypes.data_as(t)


class Library:
    def __init__(self, target):
        path = library(target)
        newest = max(f.stat().st_mtime for f in NATIVE.iterdir() if f.is_file())
        if not path.exists() or path.stat().st_mtime < newest:
            build(target)
        self.target = target
        self.lib = lib = C.CDLL(str(path))
        lib.rc_error.restype = C.c_char_p
        lib.rc_maps.argtypes = [C.POINTER(MapParams), _pi, C.c_long, _pi, _pd]
        lib.rc_segment.argtypes = [C.POINTER(SegmentParams), _pd]
        lib.rc_firstorder.argtypes = [_pd, C.c_long, _pd, C.c_int, C.c_double, C.c_double, _pd]
        lib.rc_shape3d.argtypes = [_pb, C.c_int, C.c_int, C.c_int, _pd, _pd]
        lib.rc_shape2d.argtypes = [_pb, C.c_int, C.c_int, _pd, _pd]

    def device_count(self):
        return self.lib.rc_device_count()

    def map_stats(self):
        """How the last map call went; see rc_map_stats in rc_api.h."""
        v = (C.c_double * 8)()
        self.lib.rc_map_stats(v)
        return dict(zip(("setup_s", "kernel_s", "copy_back_s", "reorder_s", "batch", "launches",
                         "block_size", "free_bytes"), v))

    def call(self, name, *args):
        if getattr(self.lib, name)(*args):
            raise RuntimeError(f"{self.target} backend: {self.lib.rc_error().decode()}")


_loaded = {}


def load(device=None):
    """device: "cpu", "cuda", "emulated", or None = $RADIOMICS_CUDA_DEVICE, else the GPU when a
    CUDA build and a device are present, else the CPU."""
    device = device or os.environ.get("RADIOMICS_CUDA_DEVICE") or "auto"
    if device == "auto":
        if library("cuda").exists() or shutil.which("nvcc"):
            try:
                if load("cuda").device_count() > 0:
                    return load("cuda")
            except (RuntimeError, OSError) as e:
                print(f"radiomics-cuda: GPU unavailable, using the CPU ({e})", file=sys.stderr)
        device = "cpu"
    if device not in TARGETS:
        raise ValueError(f"unknown device {device!r}, expected one of {TARGETS}")
    if device not in _loaded:
        _loaded[device] = Library(device)
    if _loaded[device].device_count() < 1:
        raise RuntimeError("no CUDA device found")
    return _loaded[device]


def as_vec3(offsets):
    """(N, 3) int array -> C array. The caller keeps the returned array alive."""
    return np.ascontiguousarray(offsets, dtype=np.int32)


if __name__ == "__main__":
    for t in sys.argv[1:] or ["cpu"]:
        print("built", build(t))
