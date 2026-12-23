"""Is the reference itself right? PyRadiomics vs its own baselines and vs IBSI."""
import csv

import numpy as np
import pytest

from tests import nrrd
from validation import cases, compare
from validation.backends import ROOT, PyRadiomics
from validation.preprocess import Prepared, prepare
from validation.run import check_ibsi, reference

SAMPLES = ROOT / ".deps/pyradiomics/data"
CLASSES = ("firstorder", "glcm", "gldm", "glrlm", "glszm", "ngtdm", "shape")
# The published brain1 mesh values predate the pinned commit and differ by up to 1.3e-4
# (volume) and 8e-4 (surface). The other four cases match.
OLD_MESH = {"shape_Sphericity", "shape_SurfaceVolumeRatio", "shape_MeshVolume", "shape_SurfaceArea"}


@pytest.fixture(scope="module")
def pyrad():
    return PyRadiomics()


@pytest.mark.parametrize("case", ["brain1", "brain2", "breast1", "lung1", "lung2"])
def test_pyradiomics_build_reproduces_its_published_baselines(pyrad, case):
    im, sp = nrrd.read(SAMPLES / f"{case}_image.nrrd")
    ma = nrrd.read(SAMPLES / f"{case}_label.nrrd")[0] == 1
    ix = np.argwhere(ma)
    s = tuple(slice(a, b + 1) for a, b in zip(ix.min(0), ix.max(0)))
    p = Prepared(im[s].astype(float), ma[s], ma[s], sp)
    got = pyrad.features(p, dict(binWidth=25, voxelArrayShift=2000))
    n = 0
    for c in CLASSES:
        with open(SAMPLES / f"baseline/baseline_{c}.csv") as f:
            rows = list(csv.reader(f))
        j = rows[0].index(case)
        for r in rows[1:]:
            k = r[0].removeprefix("original_")
            if r[0].startswith("original_") and k in got:
                n += 1
                tol = 1e-3 if case == "brain1" and k in OLD_MESH else 1e-6
                assert compare.error(got[k], float(r[j])) <= tol, (k, got[k], r[j])
    assert n == 107


IBSI = [(s, c) for s in (cases.DIGITAL, cases.LUNG) for c in cases.ibsi_configs(s)]


@pytest.mark.parametrize("subject,config", IBSI, ids=[c.id for _, c in IBSI])
def test_pyradiomics_matches_published_ibsi_values(subject, config):
    im, ma, sp = subject.load()
    rows = check_ibsi(reference(prepare(im, ma, sp, config.pre), config.settings), config.id)
    assert len(rows) == 102
    bad = [(r["feature"], r["value"], r["reference"], r["tol"]) for r in rows
           if not r["ok"] and not r["known"]]
    assert not bad
    stale = [r["feature"] for r in rows if r["ok"] and r["known"]]
    assert not stale, "listed as a known deviation but matches"


def test_feature_lists_cover_every_original_pyradiomics_feature(pyrad):
    from radiomics_cuda.feature_names import MAP_FEATURES, SHAPE2D_FEATURES, SHAPE_FEATURES

    want = {f"{c}_{n}" for c, k in pyrad.classes.items()
            for n, deprecated in k.getFeatureNames().items() if not deprecated}
    have = MAP_FEATURES + SHAPE_FEATURES + SHAPE2D_FEATURES
    assert set(have) == want and len(have) == len(want) == 116
