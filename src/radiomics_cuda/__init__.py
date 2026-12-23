"""radiomics-cuda: PyRadiomics' original features on the CPU or an NVIDIA GPU.

Backends: "cpu" (OpenMP), "cuda" and "emulated" (the GPU source run
on the CPU, for testing). Choose with ``device=`` or $RADIOMICS_CUDA_DEVICE.
"""
from __future__ import annotations

import ctypes as C

import numpy as np

from . import _native as N
from .feature_names import MAP_FEATURES, SHAPE2D_FEATURES, SHAPE_FEATURES

IS_PLACEHOLDER = False
__version__ = "0.1.0.dev0"

TEXTURE = ("glcm", "gldm", "glrlm", "glszm", "ngtdm")
_BIT = {"firstorder": 1, "glcm": 2, "gldm": 4, "glrlm": 8, "glszm": 16, "ngtdm": 32}
_KNOWN = {"classes", "binWidth", "binCount", "force2D", "force2Ddimension", "distances",
          "symmetricalGLCM", "weightingNorm", "gldm_a", "voxelArrayShift", "kernelRadius",
          "maskedKernel"}


# ------------------------------------------------------------------ settings
def _check(settings):
    unknown = set(settings) - _KNOWN
    if unknown:
        raise ValueError(f"unsupported settings: {sorted(unknown)}")


def _discretise(image, where, s):
    """Gray levels as PyRadiomics' binImage computes them; 0 outside ``where``."""
    v = image[where]
    if s.get("binCount") is not None:
        edges = np.histogram(v, s["binCount"])[1]
        edges[-1] += 1
    else:
        w = s.get("binWidth", 25)
        lo, hi = v.min(), v.max()
        edges = np.arange(lo - (lo % w), hi + 2 * w, w)
        if len(edges) == 1:
            edges = [edges[0] - 0.5, edges[0] + 0.5]
    out = np.zeros(image.shape, np.int32)
    out[where] = np.digitize(v, edges)
    return out


def _offsets(distances, flat_axis, both_ways):
    """Neighbour offsets at the given Chebyshev distances; the one-way half comes first."""
    d = max(distances)
    g = np.stack(np.meshgrid(*[np.arange(d, -d - 1, -1)] * 3, indexing="ij"), -1).reshape(-1, 3)
    g = g[np.isin(np.abs(g).max(1), distances)]
    if flat_axis >= 0:
        g = g[g[:, flat_axis] == 0]
    return N.as_vec3(g if both_ways else g[: len(g) // 2])


def _weights(offsets, spacing, norm, kind):
    if norm is None:
        return None
    a = np.abs(offsets) * np.asarray(spacing, float)
    d = {"infinity": a.max(1), "manhattan": a.sum(1), "euclidean": np.sqrt((a**2).sum(1))}.get(norm)
    if d is None:  # "no_weighting", and unknown names as in PyRadiomics
        return np.ones(len(a))
    return np.exp(-(d**2)) if kind == "glcm" else d


def _geometry(s):
    flat = int(s.get("force2Ddimension", 0)) if s.get("force2D") else -1
    dist = [int(d) for d in s.get("distances", [1])]
    if min(dist) < 1:
        raise ValueError("distances must be >= 1")
    return flat, dict(pairs=_offsets(dist, flat, False), lines=_offsets([1], flat, False),
                      around=_offsets(dist, flat, True), touch=_offsets([1], flat, True))


def _set_offsets(P, geo):
    for k, a in geo.items():
        setattr(P, k, N.ptr(a, N._pv))
        setattr(P, f"n_{k}", len(a))


def _pick(out, classes):
    return {n: out[i] for i, n in enumerate(MAP_FEATURES) if n.split("_")[0] in classes}


# ------------------------------------------------------------------ public API
def extract_features(image, mask, spacing, settings, *, shape_mask=None, levels=None, device=None):
    """One value per feature for the whole ROI.

    image       float64 array, (z, y, x), already cropped and preprocessed
    mask        bool array, same shape: voxels used for intensity and texture
    spacing     (z, y, x) voxel size in mm
    settings    dict with PyRadiomics setting names (binWidth, binCount, force2D,
                distances, weightingNorm, ...) plus ``classes``: feature classes to compute
    shape_mask  bool array for shape features (IBSI "morphological mask"); default: mask
    levels      optional int array of gray levels (>= 1 inside mask). When given, use it
                as the discretised image and do no binning
    device      "cpu", "cuda", "emulated" or None (automatic)
    returns     {"glcm_Contrast": float, ...}; undefined features are NaN
    """
    _check(settings)
    lib = N.load(device)
    classes = tuple(settings.get("classes") or (*_BIT, "shape"))
    image = np.ascontiguousarray(image, np.float64)
    mask = np.ascontiguousarray(mask, bool)
    if not mask.any():
        raise ValueError("the mask is empty")
    shape_mask = mask if shape_mask is None else np.ascontiguousarray(shape_mask, bool)
    out = np.full(len(MAP_FEATURES), np.nan)
    result = {}
    if any(c in _BIT for c in classes):
        lv = _discretise(image, mask, settings) if levels is None else np.asarray(levels)
        gl, idx, counts = np.unique(lv[mask], return_inverse=True, return_counts=True)
        if gl[0] < 1:
            raise ValueError("levels must be >= 1 inside the mask")
        if "firstorder" in classes:
            v, cnt = image[mask], counts.astype(np.float64)
            lib.call("rc_firstorder", N.ptr(v, N._pd), len(v), N.ptr(cnt, N._pd), len(gl),
                     settings.get("voxelArrayShift", 0), float(np.prod(spacing)), N.ptr(out, N._pd))
        if any(c in TEXTURE for c in classes):
            li = np.full(image.shape, -1, np.int32)
            li[mask] = idx.reshape(-1)
            gv = gl.astype(np.float64)
            _, geo = _geometry(settings)
            norm = settings.get("weightingNorm")
            wc = _weights(geo["pairs"], spacing, norm, "glcm")
            wr = _weights(geo["lines"], spacing, norm, "glrlm")
            P = N.SegmentParams(
                lv=N.ptr(li, N._pi), nz=li.shape[0], ny=li.shape[1], nx=li.shape[2], L=len(gl),
                gl=N.ptr(gv, N._pd), Ng=float(gl[-1]), classes=sum(_BIT[c] for c in classes if c in TEXTURE),
                symmetric=int(settings.get("symmetricalGLCM", True)), gldm_a=int(settings.get("gldm_a", 0)),
                w_glcm=N.ptr(wc, N._pd), w_glrlm=N.ptr(wr, N._pd))
            _set_offsets(P, geo)
            lib.call("rc_segment", C.byref(P), N.ptr(out, N._pd))
        result.update({k: float(v) for k, v in _pick(out, classes).items()})
    if "shape" in classes:
        result.update(_shape3d(lib, shape_mask, spacing))
    if "shape2D" in classes:
        result.update(_shape2d(lib, shape_mask, spacing, settings))
    return result


def extract_feature_maps(image, mask, spacing, settings, *, voxels=None, device=None):
    """One map per feature: the value at voxel v describes the kernel centred on v.

    Same arguments as extract_features; ``settings`` also holds ``kernelRadius`` and
    ``maskedKernel``. With maskedKernel=True, gray levels are binned over the ROI and only
    ROI voxels count inside each kernel; with False, over the whole (cropped) image.
    voxels      optional (N, 3) int array of ROI voxels to compute; default: all of them
    returns     {"glcm_Contrast": float array shaped like image, ...}; 0 where not computed.
                The maps are views of one array: copy() the ones you keep if memory is tight
    """
    _check(settings)
    if settings.get("weightingNorm") is not None:
        raise NotImplementedError("weightingNorm is not supported for feature maps yet")
    lib = N.load(device)
    classes = tuple(settings.get("classes") or _BIT)
    if not set(classes) <= set(_BIT):
        raise ValueError(f"maps exist only for {sorted(_BIT)}")
    image = np.ascontiguousarray(image, np.float64)
    mask = np.ascontiguousarray(mask, bool)
    if not mask.any():
        raise ValueError("the mask is empty")
    use = mask if settings.get("maskedKernel", True) else np.ones(image.shape, bool)
    levels = _discretise(image, use, settings)
    gl = np.flatnonzero(np.bincount(levels[use]))
    xyz = np.argwhere(mask) if voxels is None else np.asarray(voxels)
    if not mask[tuple(xyz.T)].all():
        raise ValueError("voxels must lie inside the mask")
    xyz = np.ascontiguousarray(xyz, np.int32)
    radius = int(settings.get("kernelRadius", 1))
    if radius < 1:
        raise ValueError("kernelRadius must be >= 1")
    flat, geo = _geometry(settings)
    use8 = use.astype(np.uint8)
    P = N.MapParams(
        image=N.ptr(image, N._pd), levels=N.ptr(levels, N._pi), use=N.ptr(use8, N._pb),
        nz=image.shape[0], ny=image.shape[1], nx=image.shape[2], radius=radius, flat_axis=flat,
        classes=sum(_BIT[c] for c in classes), symmetric=int(settings.get("symmetricalGLCM", True)),
        gldm_a=int(settings.get("gldm_a", 0)), n_levels=len(gl), Ng=float(gl[-1]),
        shift=settings.get("voxelArrayShift", 0), voxel_volume=float(np.prod(spacing)))
    _set_offsets(P, geo)
    names = [n for n in MAP_FEATURES if n.split("_")[0] in classes]
    slot = np.array([names.index(n) if n in names else -1 for n in MAP_FEATURES], np.int32)
    # Zeroed memory is handed out lazily, and the library fills it from several threads
    out = np.zeros((len(names), *image.shape))
    lib.call("rc_maps", C.byref(P), N.ptr(xyz, N._pi), len(xyz), N.ptr(slot, N._pi), N.ptr(out, N._pd))
    return dict(zip(names, out))


# ------------------------------------------------------------------ shape
def _axes(mask, spacing):
    """Eigenvalues of the physical coordinate covariance (divided by N, as in PyRadiomics)."""
    c = np.argwhere(mask) * np.asarray(spacing, float)
    c -= c.mean(0)
    c /= np.sqrt(len(c))
    e = np.linalg.eigvalsh(c.T @ c)
    e[(e < 0) & (e > -1e-10)] = 0
    with np.errstate(invalid="ignore", divide="ignore"):
        return e, np.sqrt(e)


def _shape3d(lib, mask, spacing):
    m = np.pad(mask, 1).astype(np.uint8)
    sp, o = np.asarray(spacing, np.float64), np.empty(6)
    lib.call("rc_shape3d", N.ptr(m, N._pb), *m.shape, N.ptr(sp, N._pd), N.ptr(o, N._pd))
    volume, area = o[:2]
    e, r = _axes(mask, spacing)
    with np.errstate(invalid="ignore", divide="ignore"):
        d = dict(
            Elongation=np.sqrt(e[1] / e[2]), Flatness=np.sqrt(e[0] / e[2]), LeastAxisLength=4 * r[0],
            MajorAxisLength=4 * r[2], Maximum2DDiameterColumn=o[3], Maximum2DDiameterRow=o[4],
            Maximum2DDiameterSlice=o[2], Maximum3DDiameter=o[5], MeshVolume=volume,
            MinorAxisLength=4 * r[1], Sphericity=(36 * np.pi * volume**2) ** (1 / 3) / area,
            SurfaceArea=area, SurfaceVolumeRatio=area / volume,
            VoxelVolume=np.count_nonzero(mask) * np.prod(sp))
    return {n: float(d[n.split("_")[1]]) for n in SHAPE_FEATURES}


def _shape2d(lib, mask, spacing, settings):
    if not settings.get("force2D"):
        raise ValueError("shape2D needs force2D=True")
    ax = int(settings.get("force2Ddimension", 0))
    if mask.shape[ax] > 1:
        raise ValueError("shape2D needs an ROI that is one voxel thick")
    flat = np.squeeze(mask, ax)
    sp, o = np.delete(np.asarray(spacing, np.float64), ax), np.empty(3)
    m = np.pad(flat, 1).astype(np.uint8)
    lib.call("rc_shape2d", N.ptr(m, N._pb), *m.shape, N.ptr(sp, N._pd), N.ptr(o, N._pd))
    per, sur, dia = o
    e, r = _axes(flat, sp)
    with np.errstate(invalid="ignore", divide="ignore"):
        d = dict(Elongation=np.sqrt(e[0] / e[1]), MajorAxisLength=4 * r[1], MaximumDiameter=dia,
                 MeshSurface=sur, MinorAxisLength=4 * r[0], Perimeter=per,
                 PerimeterSurfaceRatio=per / sur, PixelSurface=np.count_nonzero(flat) * np.prod(sp),
                 Sphericity=2 * np.sqrt(np.pi * sur) / per)
    return {n: float(d[n.split("_")[1]]) for n in SHAPE2D_FEATURES}
