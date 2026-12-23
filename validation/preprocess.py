"""Image preprocessing following the IBSI scheme.

Done once, here, and handed identically to both libraries. A disagreement between them is
therefore always a feature-computation disagreement, never a resampling one.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage


@dataclass
class Prepared:
    image: np.ndarray
    mask: np.ndarray
    shape_mask: np.ndarray
    spacing: tuple
    levels: np.ndarray | None = None


def _resample(arr, spacing, new, order):
    n = np.array(arr.shape)
    s, t = np.array(spacing), np.array(new)
    m = np.ceil(n * s / t - 1e-9).astype(int)
    # IBSI "align grid centres"
    start = 0.5 * ((n - 1) - (m - 1) * t / s)
    axes = [start[i] + np.arange(m[i]) * t[i] / s[i] for i in range(3)]
    # Separable: one axis at a time keeps memory low on large volumes
    out = arr.astype(np.float64)
    for ax in range(3):
        if n[ax] == m[ax] and np.allclose(axes[ax], np.arange(n[ax])):
            continue
        x = np.clip(axes[ax], 0, n[ax] - 1)
        out = _interp_axis(out, x, ax, order)
    return out


def _interp_axis(a, x, ax, order):
    if order == 3:
        a = ndimage.spline_filter1d(a, 3, axis=ax, mode="mirror")
    a = np.moveaxis(a, ax, 0)
    n = a.shape[0]
    i0 = np.floor(x).astype(int)
    f = (x - i0).reshape((-1,) + (1,) * (a.ndim - 1))
    if order == 1:
        i1 = np.minimum(i0 + 1, n - 1)
        r = a[i0] * (1 - f) + a[i1] * f
    else:
        w = [(1 - f) ** 3 / 6, (3 * f**3 - 6 * f**2 + 4) / 6,
             (-3 * f**3 + 3 * f**2 + 3 * f + 1) / 6, f**3 / 6]
        period = max(2 * n - 2, 1)
        r = 0
        for k in range(4):
            j = np.abs(i0 - 1 + k) % period
            r = r + w[k] * a[np.where(j >= n, period - j, j)]
    return np.moveaxis(r, 0, ax)


def discretise_ibsi(image, mask, *, bin_width=None, bin_count=None, lower=None):
    """IBSI gray levels. Fixed bin size starts at the re-segmentation lower bound."""
    v = image[mask]
    lv = np.zeros(image.shape, dtype=np.int64)
    if bin_count is not None:
        lo, hi = v.min(), v.max()
        q = np.ones(v.shape) if hi == lo else np.minimum(
            np.floor(bin_count * (v - lo) / (hi - lo)) + 1, bin_count)
    else:
        q = np.floor((v - (v.min() if lower is None else lower)) / bin_width) + 1
    lv[mask] = q.astype(np.int64)
    return lv


def prepare(image, mask, spacing, pre, margin=0):
    """Apply preprocessing options ``pre`` and crop to the ROI plus ``margin`` voxels."""
    pre = dict(pre or {})
    mask = mask > 0.5
    if pre.get("scale"):
        image = image * pre["scale"]
    if pre.get("largest_slice"):
        k = int(np.argmax(mask.sum((1, 2))))
        image, mask = image[k : k + 1], mask[k : k + 1]
    if pre.get("spacing") is not None:
        new = [s if t is None else t for s, t in zip(spacing, pre["spacing"])]
        # Work on the ROI neighbourhood while keeping the grid of the full image
        image = _resample(image, spacing, new, pre.get("order", 1))
        mask = _resample(mask, spacing, new, 1) >= 0.5 - 1e-9
        spacing = tuple(float(x) for x in new)
    if pre.get("round"):
        image = np.floor(image + 0.5)
    shape_mask = mask
    lo, hi = pre.get("range") or (None, None)
    if lo is not None:
        mask = mask & (image >= lo)
    if hi is not None:
        mask = mask & (image <= hi)
    if pre.get("sigma"):
        v = image[mask]
        mask = mask & (np.abs(image - v.mean()) <= pre["sigma"] * v.std())
    if not mask.any():
        raise ValueError("ROI is empty after re-segmentation")
    idx = np.argwhere(shape_mask)
    a = np.maximum(idx.min(0) - margin, 0)
    b = np.minimum(idx.max(0) + 1 + margin, mask.shape)
    sl = tuple(slice(i, j) for i, j in zip(a, b))
    image, mask, shape_mask = image[sl].copy(), mask[sl].copy(), shape_mask[sl].copy()
    levels = None
    if pre.get("levels"):
        opt = dict(pre["levels"])
        levels = (np.where(mask, image, 0).astype(np.int64) if opt.get("identity")
                  else discretise_ibsi(image, mask, lower=lo, **opt))
    return Prepared(image, mask, shape_mask, tuple(spacing), levels)
