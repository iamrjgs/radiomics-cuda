"""Comparison rules. All tolerances live here."""
from __future__ import annotations

from math import floor, log10

import numpy as np
from scipy import stats

FEATURE_TOL = 1e-4  # single values
MAP_TOL = 1e-2      # every voxel


def error(value, ref):
    """Relative error for |ref| > 1, absolute otherwise. NaN matches only NaN."""
    value, ref = np.asarray(value, float), np.asarray(ref, float)
    with np.errstate(invalid="ignore"):
        e = np.abs(value - ref) / np.maximum(1.0, np.abs(ref))
    e = np.where(value == ref, 0.0, e)  # covers equal infinities
    both = np.isnan(value) & np.isnan(ref)
    return np.where(both, 0.0, np.where(np.isnan(e), np.inf, e))


def pure_relative(value, ref):
    """Diagnostic only: exposes small-valued features where 1e-4 absolute is lenient."""
    value, ref = np.asarray(value, float), np.asarray(ref, float)
    with np.errstate(all="ignore"):
        e = np.abs(value - ref) / np.abs(ref)
    e = np.where((value == ref) | (np.isnan(value) & np.isnan(ref)), 0.0, e)
    return np.where(np.isnan(e), np.inf, e)


def compare(result, reference, tol):
    """Rows for every reference feature; a missing or extra feature is a failure."""
    rows = []
    for k in sorted(set(result) | set(reference)):
        if k not in result or k not in reference:
            rows.append(dict(feature=k, ok=False, error=np.inf, rel=np.inf, n=0, n_bad=0,
                             note="missing" if k not in result else "unexpected"))
            continue
        a, b = np.atleast_1d(result[k]), np.atleast_1d(reference[k])
        if a.shape != b.shape:
            rows.append(dict(feature=k, ok=False, error=np.inf, rel=np.inf, n=b.size,
                             n_bad=b.size, note="shape mismatch"))
            continue
        e = error(a, b)
        w = int(np.argmax(e))
        rows.append(dict(feature=k, ok=bool((e <= tol).all()), error=float(e[w]),
                         rel=float(pure_relative(a, b).max()), n=int(e.size),
                         n_bad=int((e > tol).sum()), worst=w,
                         value=float(a[w]), reference=float(b[w]), note=""))
    return rows


def round_sig(x, digits=3):
    return x if x == 0 or not np.isfinite(x) else round(x, digits - 1 - int(floor(log10(abs(x)))))


def ibsi_ok(value, ref, tol):
    """IBSI rule: compare at the 3 significant digits of the published value."""
    return bool(np.isfinite(value)
                and abs(round_sig(float(value)) - ref) <= tol + 1e-9 * max(1, abs(ref)))


def icc_2_1(ratings, alpha=0.05):
    """ICC(2,1): two-way random, absolute agreement, single rater, with its CI.

    ``ratings`` is (subjects, raters). The statistic IBSI phase 3 used.
    Returns (icc, lower, upper).
    """
    x = np.asarray(ratings, float)
    if not np.isfinite(x).all():
        return np.nan, np.nan, np.nan
    n, k = x.shape
    m = x.mean()
    msr = k * ((x.mean(1) - m) ** 2).sum() / (n - 1)
    msc = n * ((x.mean(0) - m) ** 2).sum() / (k - 1)
    sse = ((x - x.mean(1, keepdims=True) - x.mean(0, keepdims=True) + m) ** 2).sum()
    mse = sse / ((n - 1) * (k - 1))
    if (x == x[:, :1]).all():
        return 1.0, 1.0, 1.0
    den = msr + (k - 1) * mse + k * (msc - mse) / n
    if den == 0 or mse == 0:
        return (np.nan,) * 3 if den == 0 else ((msr - mse) / den,) * 3
    r = (msr - mse) / den
    if r >= 1:
        return r, r, r
    fa = k * r / (n * (1 - r))
    fb = 1 + k * r * (n - 1) / (n * (1 - r))
    v = (fa * msc + fb * mse) ** 2 / ((fa * msc) ** 2 / (k - 1) + (fb * mse) ** 2 / ((n - 1) * (k - 1)))
    f1 = stats.f.ppf(1 - alpha / 2, n - 1, v)
    f2 = stats.f.ppf(1 - alpha / 2, v, n - 1)
    lo = n * (msr - f1 * mse) / (f1 * (k * msc + (k * n - k - n) * mse) + n * msr)
    hi = n * (f2 * msr - mse) / (k * msc + (k * n - k - n) * mse + n * f2 * msr)
    return r, lo, hi


def icc_category(lower):
    """Koo & Li categories on the lower confidence bound, as IBSI phase 3 used."""
    if np.isnan(lower):
        return "undefined"
    return ("excellent" if lower > 0.9 else "good" if lower >= 0.75
            else "moderate" if lower >= 0.5 else "poor")
