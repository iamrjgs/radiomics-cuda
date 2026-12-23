"""The two libraries behind one interface."""
from __future__ import annotations

import importlib.util
import logging
import os
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PYRAD_COMMIT = "8ed579383b44806651c463d5e691f3b2b57522ab"
TEXTURE = ("glcm", "gldm", "glrlm", "glszm", "ngtdm")
MAP_CLASSES = ("firstorder",) + TEXTURE


class _NullProgress:
    def __init__(self, *a, **k):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        pass

    def update(self, n=1):
        pass


class _Failures(logging.Handler):
    """PyRadiomics logs a failing feature and carries on (maps silently stay 0)."""

    def __init__(self):
        super().__init__(logging.ERROR)
        self.seen = []

    def emit(self, record):
        if record.getMessage().startswith("FAILED"):
            self.seen.append(record.getMessage().strip().splitlines()[-1])


def _batch_independent(base):
    """Work around two PyRadiomics voxel-mode bugs that make GLCM maps depend on voxelBatch.

    Both concern voxels where some direction has no valid pair, i.e. a NaN matrix:
      MCC           the eigenvalue solver raises, so MCC stays 0 for the whole batch. With the
                    default voxelBatch=-1 that is the entire map.
      JointAverage  uses mean, not nanmean, so the voxel becomes NaN.
    The other 91 maps average over the valid directions. Here these two do as well, still
    using PyRadiomics' own formulas. The result equals PyRadiomics with voxelBatch=1
    (tests/test_harness.py).
    """

    class BatchIndependent(base):
        def getJointAverageFeatureValue(self):
            return np.nanmean(self.coefficients["ux"], (1, 2, 3))

        def getMCCFeatureValue(self):
            P, c = self.P_glcm, self.coefficients  # P: (voxel, i, j, direction)
            valid = np.isfinite(P).all((1, 2))
            v, d = np.nonzero(valid)
            out = np.full(valid.shape, np.nan)
            if len(v):
                keep = P, c["px"], c["py"]
                m, px, py = (np.moveaxis(a, 3, 1)[v, d] for a in keep)
                # Gray levels absent from a kernel only add zero eigenvalues. Keep the ones
                # present plus one absent (so a lone level still sees that zero): same
                # result, far smaller matrices.
                there = (px[:, :, 0] > 0) | (py[:, 0, :] > 0)
                k = min(there.shape[1], int(there.sum(1).max()) + 1)
                ix = np.argsort(~there, axis=1, kind="stable")[:, :k]
                m = np.take_along_axis(np.take_along_axis(m, ix[:, :, None], 1), ix[:, None, :], 2)
                px = np.take_along_axis(px, ix[:, :, None], 1)
                py = np.take_along_axis(py, ix[:, None, :], 2)
                pick = [a[..., None] for a in (m, px, py)]
                try:
                    self.P_glcm, c["px"], c["py"] = pick
                    out[v, d] = np.real(np.broadcast_to(super().getMCCFeatureValue(), len(v)))
                finally:
                    self.P_glcm, c["px"], c["py"] = keep
            return np.nanmean(out, 1)

    return BatchIndependent


class PyRadiomics:
    """Reference values, from PyRadiomics' own feature classes and C extensions."""

    name = "pyradiomics"
    placeholder = False

    def __init__(self):
        built = Path(os.environ.get("PYRADIOMICS_BUILD", ROOT / ".deps" / "pyradiomics_build"))
        if (built / "radiomics").is_dir():
            sys.path.insert(0, str(built))
        elif importlib.util.find_spec("radiomics") is None:
            raise RuntimeError("PyRadiomics not found: run `python scripts/setup_deps.py`")
        missing = [m for m in ("SimpleITK", "pywt", "pykwalify") if m not in sys.modules
                   and importlib.util.find_spec(m) is None]
        self.shimmed = "SimpleITK" in missing
        if missing:
            from . import sitk_shim
            sitk_shim.install(missing + (["pykwalify.core"] if "pykwalify" in missing else []))
        import radiomics
        import radiomics.base as base
        from radiomics import (firstorder, glcm, gldm, glrlm, glszm, ngtdm, shape, shape2D)
        import SimpleITK as sitk

        log = logging.getLogger("radiomics")
        self.failures = _Failures()
        log.handlers, log.propagate = [self.failures], False
        warnings.filterwarnings("ignore", category=RuntimeWarning, module="radiomics")
        log.setLevel(logging.ERROR)
        # The pinned commit's no-op progress reporter rejects `total=`, which breaks voxel mode
        base.getProgressReporter = _NullProgress
        self.sitk = sitk
        self.version = getattr(radiomics, "__version__", "?")
        self.classes = {
            "firstorder": firstorder.RadiomicsFirstOrder, "glcm": glcm.RadiomicsGLCM,
            "gldm": gldm.RadiomicsGLDM, "glrlm": glrlm.RadiomicsGLRLM,
            "glszm": glszm.RadiomicsGLSZM, "ngtdm": ngtdm.RadiomicsNGTDM,
            "shape": shape.RadiomicsShape, "shape2D": shape2D.RadiomicsShape2D,
        }

    def _image(self, arr, spacing):
        im = self.sitk.GetImageFromArray(arr)
        im.SetSpacing(tuple(float(s) for s in spacing[::-1]))
        return im

    def _build(self, cls, p, settings, use_shape_mask=False, **extra):
        base = self.classes[cls]
        if cls == "glcm" and extra.get("voxelBased"):
            base = _batch_independent(base)
        if p.levels is not None and cls in MAP_CLASSES:
            levels = p.levels

            class WithLevels(base):
                def _applyBinning(self, matrix):
                    self.coefficients["grayLevels"] = np.unique(levels[self.maskArray])
                    self.coefficients["Ng"] = int(self.coefficients["grayLevels"].max())
                    return levels.copy()

            base = WithLevels
        m = p.shape_mask if use_shape_mask else p.mask
        kw = {k: v for k, v in settings.items() if k != "classes"}
        return base(self._image(p.image, p.spacing), self._image(m.astype(np.uint8), p.spacing),
                    label=1, **kw, **extra)

    def _execute(self, f, cls):
        self.failures.seen.clear()
        r = f.execute()
        if self.failures.seen:
            raise RuntimeError(f"PyRadiomics failed on {cls}: {self.failures.seen}")
        return r

    def features(self, p, settings):
        out = {}
        for cls in settings.get("classes") or MAP_CLASSES + ("shape",):
            with warnings.catch_warnings(), np.errstate(all="ignore"):
                warnings.simplefilter("ignore")
                f = self._build(cls, p, settings, use_shape_mask=cls.startswith("shape"))
                for k, v in self._execute(f, cls).items():
                    v = np.squeeze(np.asarray(v))
                    out[f"{cls}_{k}"] = float(np.real(v))
        return out

    def maps(self, p, settings, coords):
        """Map values at ``coords`` (N, 3). Binning always uses the full ROI or image."""
        if p.levels is not None:
            raise NotImplementedError("maps use each library's own binning")
        out = {}
        for cls in settings.get("classes") or MAP_CLASSES:
            with warnings.catch_warnings(), np.errstate(all="ignore"):
                warnings.simplefilter("ignore")
                f = self._build(cls, p, settings, voxelBased=True)
                f.labelledVoxelCoordinates = coords.T
                ng = f.coefficients["Ng"]
                per_voxel = {"glcm": ng * ng * 13 * 6, "glrlm": ng * max(p.image.shape) * 13 * 3}
                f.settings["voxelBatch"] = int(np.clip(2e7 // per_voxel.get(cls, ng * 100), 1, 2000))
                for k, im in self._execute(f, cls).items():
                    out[f"{cls}_{k}"] = np.real(self.sitk.GetArrayFromImage(im))[tuple(coords.T)]
        return out


class RadiomicsCuda:
    """Adapter for src/radiomics_cuda. $RADIOMICS_CUDA_DEVICE selects cpu, cuda or emulated."""

    name = "radiomics-cuda"

    def __init__(self):
        src = str(ROOT / "src")
        if src not in sys.path:
            sys.path.insert(0, src)
        import radiomics_cuda

        self.lib = radiomics_cuda
        self.placeholder = bool(radiomics_cuda.IS_PLACEHOLDER)
        self.version = radiomics_cuda.__version__
        self.device = radiomics_cuda._native.load().target

    def features(self, p, settings):
        r = self.lib.extract_features(p.image, p.mask, p.spacing, dict(settings),
                                      shape_mask=p.shape_mask, levels=p.levels)
        return {k: float(v) for k, v in r.items()}

    def maps(self, p, settings, coords):
        # The full map when every ROI voxel is checked; only the sampled voxels otherwise
        part = {} if len(coords) == p.mask.sum() else dict(voxels=coords)
        r = self.lib.extract_feature_maps(p.image, p.mask, p.spacing, dict(settings), **part)
        out = {}
        for k, m in r.items():
            m = np.asarray(m)
            if m.shape != p.image.shape:
                raise ValueError(f"{k}: map shape {m.shape} != image shape {p.image.shape}")
            if np.any(m[~p.mask] != 0):
                raise ValueError(f"{k}: map is not 0 outside the ROI")
            out[k] = m[tuple(coords.T)].astype(np.float64)
        return out
