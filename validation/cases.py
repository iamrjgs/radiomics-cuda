"""What gets compared: images, preprocessing and settings. Add cases here."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import nifti
from .backends import MAP_CLASSES, ROOT

DATA = Path(os.environ.get("IBSI_DATA", ROOT / ".deps" / "ibsi_data"))
PATIENTS = [f"STS_{i:03d}" for i in range(1, 52)]
MODALITIES = ("CT", "PET", "MR_T1")


# ---------------------------------------------------------------- images
@dataclass(frozen=True)
class Subject:
    id: str
    group: str      # digital | lung | sarcoma | synthetic
    modality: str   # PHANTOM | CT | PET | MR_T1 | SYN

    def load(self):
        if self.group == "synthetic":
            return synthetic(self.id)
        if self.group == "sarcoma":
            d = DATA / "ibsi_validation/nifti" / self.id.split("/")[0]
            im, ma = d / f"{self.modality}_image.nii.gz", d / f"{self.modality}_mask.nii.gz"
        else:
            d = DATA / dict(digital="ibsi_1_digital_phantom", lung="ibsi_1_ct_radiomics_phantom")[
                self.group] / "nifti"
            im, ma = d / "image/phantom.nii.gz", d / "mask/mask.nii.gz"
        if not im.exists():
            raise FileNotFoundError(f"{im} missing: run `python scripts/setup_deps.py`")
        (a, s), (m, _) = nifti.read(im), nifti.read(ma)
        return a, m > 0.5, s


DIGITAL = Subject("digital", "digital", "PHANTOM")
LUNG = Subject("lung", "lung", "CT")
SARCOMA = [Subject(f"{p}/{m}", "sarcoma", m) for p in PATIENTS for m in MODALITIES]
SYNTHETIC = [Subject(n, "synthetic", "SYN") for n in (
    "flat", "single_slice", "touches_border", "disconnected", "two_voxels", "negative", "noise")]


def synthetic(name):
    """Small deterministic edge cases that real scans rarely hit."""
    rng = np.random.default_rng(7)
    im = np.round(rng.normal(120, 60, (12, 14, 13)))
    z, y, x = np.indices(im.shape)
    ma = ((z - 6) / 4) ** 2 + ((y - 7) / 5) ** 2 + ((x - 6) / 5) ** 2 < 1
    if name == "flat":
        im[:] = 75.0
    elif name == "single_slice":
        ma &= z == 6
    elif name == "touches_border":
        ma = (z < 5) & (y < 6) & (x > 6)
    elif name == "disconnected":
        ma = ((z < 3) & (y < 4) & (x < 4)) | ((z > 8) & (y > 9) & (x > 8))
    elif name == "two_voxels":
        ma = np.zeros_like(ma)
        ma[6, 7, 5:7] = True
    elif name == "negative":
        im -= 900
    return im, ma, (2.5, 0.8, 1.1)


# ---------------------------------------------------------------- IBSI settings
@dataclass(frozen=True)
class Config:
    id: str
    pre: dict = field(default_factory=dict, hash=False)       # see preprocess.prepare
    settings: dict = field(default_factory=dict, hash=False)  # PyRadiomics names


# IBSI aggregation methods expressed as PyRadiomics settings. The 2D per-slice averages
# do not exist in PyRadiomics.
AGG = {
    "3d_avg": {},
    "3d_mrg": {"weightingNorm": "no_weighting"},
    "2.5d_avg": {"force2D": True},
    "2.5d_mrg": {"force2D": True, "weightingNorm": "no_weighting"},
}
ALL = MAP_CLASSES + ("shape",)

# Reference manual, section 5.2. Gray levels follow IBSI discretisation (`levels`).
CT_CONFIGS = {
    "A": dict(range=(-500, 400), levels=dict(bin_width=25.0)),
    "B": dict(spacing=(None, 2.0, 2.0), order=1, round=True, range=(-500, 400),
              levels=dict(bin_count=32)),
    "C": dict(spacing=(2.0,) * 3, order=1, round=True, range=(-1000, 400),
              levels=dict(bin_width=25.0)),
    "D": dict(spacing=(2.0,) * 3, order=1, round=True, sigma=3.0, levels=dict(bin_count=32)),
    "E": dict(spacing=(2.0,) * 3, order=3, round=True, range=(-1000, 400), sigma=3.0,
              levels=dict(bin_count=32)),
}
# Sarcoma cohort: table E3 of the IBSI 1 supplement (Zwanenburg et al., Radiology 2020).
# MR: the table's bin size (0.05) is for intensities normalised to subcutaneous fat. The published
# NIfTI files hold integers in which fat is ~1000 (99th percentile 1025-1072 in the first 12
# patients), so they are divided by 1000. That factor is inferred, not documented.
SARCOMA_PRE = {
    "CT": dict(spacing=(1.0,) * 3, order=3, round=True, range=(-200, 200),
               levels=dict(bin_width=10.0)),
    "PET": dict(spacing=(3.0,) * 3, order=3, range=(0, None), levels=dict(bin_width=0.25)),
    "MR_T1": dict(scale=0.001, spacing=(1.0,) * 3, order=3, range=(0, None),
                  levels=dict(bin_width=0.05)),
}


def ibsi_configs(s: Subject):
    if s.group == "digital":
        return [Config(f"digital/{a}", dict(levels=dict(identity=True)), dict(classes=ALL, **k))
                for a, k in AGG.items()]
    if s.group == "lung":
        return [Config(f"{c}/{a}", p, dict(classes=ALL, **AGG[a]))
                for c, p in CT_CONFIGS.items()
                for a in (("2.5d_avg", "2.5d_mrg") if c in "AB" else ("3d_avg", "3d_mrg"))]
    if s.group == "sarcoma":
        return [Config("phase3/3d_avg", SARCOMA_PRE[s.modality],
                       dict(classes=ALL, **AGG["3d_avg"]))]
    return []


# ---------------------------------------------------------------- non-IBSI settings
BIN_WIDTH = {"PHANTOM": 1.0, "CT": 25.0, "PET": 0.5, "MR_T1": 25.0, "SYN": 25.0}


def nonibsi_configs(s: Subject):
    """Native grid, each library's own binning."""
    bw = dict(classes=MAP_CLASSES, binWidth=BIN_WIDTH[s.modality])
    fbn = dict(classes=MAP_CLASSES)
    out = [
        Config("pyradiomics_default", {}, dict(classes=ALL, binWidth=25)),
        Config("bin_width", {}, bw),
        Config("bin_width_fine", {}, {**bw, "binWidth": bw["binWidth"] / 2.5}),
        Config("bin_count_16", {}, dict(fbn, binCount=16)),
        Config("bin_count_64", {}, dict(fbn, binCount=64)),
        Config("force2d_axial", {}, dict(bw, force2D=True, force2Ddimension=0)),
        Config("force2d_coronal", {}, dict(bw, force2D=True, force2Ddimension=1)),
        Config("distances_1_2", {}, {**bw, "distances": [1, 2]}),
        Config("asymmetric_glcm", {}, {**bw, "classes": ("glcm",), "symmetricalGLCM": False}),
        Config("weight_euclidean", {}, {**bw, "classes": ("glcm", "glrlm"),
                                        "weightingNorm": "euclidean"}),
        Config("weight_manhattan", {}, {**bw, "classes": ("glcm", "glrlm"),
                                        "weightingNorm": "manhattan"}),
        Config("weight_infinity", {}, {**bw, "classes": ("glcm", "glrlm"),
                                       "weightingNorm": "infinity"}),
        Config("gldm_a1", {}, {**bw, "classes": ("gldm",), "gldm_a": 1}),
        Config("voxel_shift", {}, {**bw, "classes": ("firstorder",), "voxelArrayShift": 1000}),
        Config("largest_slice_2d", dict(largest_slice=True),
               dict(bw, classes=MAP_CLASSES + ("shape2D",), force2D=True, force2Ddimension=0)),
    ]
    return out


# ---------------------------------------------------------------- feature maps
def map_configs(s: Subject):
    base = dict(classes=MAP_CLASSES, binWidth=BIN_WIDTH[s.modality])
    out = [Config(f"r{r}_{'masked' if m else 'unmasked'}", {},
                  dict(base, kernelRadius=r, maskedKernel=m))
           for r in (1, 2, 3) for m in (True, False)]
    out.append(Config("r1_masked_force2d", {}, dict(base, kernelRadius=1, maskedKernel=True,
                                                    force2D=True, force2Ddimension=0)))
    out.append(Config("r1_masked_bins16", {}, dict(classes=MAP_CLASSES, binCount=16,
                                                   kernelRadius=1, maskedKernel=True)))
    return out


SUITES = {"ibsi": ibsi_configs, "nonibsi": nonibsi_configs, "maps": map_configs}

# ---------------------------------------------------------------- tiers
_P = {"smoke": ["STS_002"], "standard": ["STS_002", "STS_003", "STS_017", "STS_030", "STS_044"],
      "full": PATIENTS}
MAP_VOXELS = {"smoke": 32, "standard": 500, "full": None}  # None = every ROI voxel


def subjects(tier, suite):
    out = [DIGITAL, LUNG] + [s for s in SARCOMA if s.id.split("/")[0] in _P[tier]]
    return out if suite == "ibsi" else out + SYNTHETIC


def sample_coords(mask, n, seed=0):
    """ROI voxels to check: all of them, or n random ones plus the ROI's extreme voxels."""
    c = np.argwhere(mask)
    if n is None or len(c) <= n:
        return c
    keep = {int(f(c[:, d])) for d in range(3) for f in (np.argmin, np.argmax)}
    rest = np.random.default_rng(seed).permutation(len(c))
    keep = list(keep) + [i for i in rest[: n + 6].tolist() if i not in keep]
    return c[np.sort(np.array(keep[:n]))]
