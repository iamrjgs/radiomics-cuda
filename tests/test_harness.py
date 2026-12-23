"""Does the harness catch errors? A check that cannot fail is worthless."""
import numpy as np
import pytest
from scipy import ndimage

import radiomics_cuda
from validation import cases, compare, preprocess, run
from validation.backends import RadiomicsCuda

SUBJ = cases.SYNTHETIC[-1]  # "noise"
FEATURE_CFG = next(c for c in cases.nonibsi_configs(SUBJ) if c.id == "pyradiomics_default")
MAP_CFG = next(c for c in cases.map_configs(SUBJ) if c.id == "r1_masked")


class Oracle:
    """Stands in for a finished library: PyRadiomics' own answers, plus optional damage."""

    IS_PLACEHOLDER = False
    __version__ = "oracle"

    def __init__(self, damage=None):
        self.damage = damage or (lambda d: None)

    def _p(self, image, mask, spacing, shape_mask=None, levels=None):
        return preprocess.Prepared(image, mask, mask if shape_mask is None else shape_mask,
                                   spacing, levels)

    def extract_features(self, image, mask, spacing, settings, **k):
        d = dict(run.reference(self._p(image, mask, spacing, **k), settings))
        self.damage(d)
        return d

    def extract_feature_maps(self, image, mask, spacing, settings, **k):
        c = np.argwhere(mask)
        vals = run.reference(self._p(image, mask, spacing, **k), settings, c)
        out = {}
        for f, v in vals.items():
            out[f] = np.zeros(image.shape)
            out[f][tuple(c.T)] = v
        self.damage(out)
        return out


def go(monkeypatch, tmp_path, suite, cfg, damage=None, tier="full"):
    lib = RadiomicsCuda()
    lib.lib, lib.placeholder = Oracle(damage), False
    monkeypatch.setitem(run._B, "radiomics-cuda", lib)
    r = run.run_case(suite, SUBJ, cfg, tier)
    _, failures, _ = run.write_report([r], tmp_path, tier)
    return failures, [x for x in r["agreement"] if not x["ok"]]


@pytest.mark.parametrize("suite,cfg", [("nonibsi", FEATURE_CFG), ("maps", MAP_CFG)])
def test_correct_library_passes(monkeypatch, tmp_path, suite, cfg):
    assert go(monkeypatch, tmp_path, suite, cfg) == (0, [])


@pytest.mark.parametrize("scale,fails", [(1 + 0.9e-4, 0), (1 + 1.1e-4, 1)])
def test_feature_tolerance_is_1e_4(monkeypatch, tmp_path, scale, fails):
    def damage(d):
        d["firstorder_Energy"] *= scale
    n, bad = go(monkeypatch, tmp_path, "nonibsi", FEATURE_CFG, damage)
    assert n == fails and [b["feature"] for b in bad] == ["firstorder_Energy"] * fails


@pytest.mark.parametrize("scale,fails", [(1 + 0.9e-2, 0), (1 + 1.1e-2, 1)])
def test_one_wrong_voxel_fails_its_map(monkeypatch, tmp_path, scale, fails):
    def damage(d):
        d["firstorder_Energy"][6, 7, 6] *= scale
    n, bad = go(monkeypatch, tmp_path, "maps", MAP_CFG, damage)
    assert n == fails
    if fails:
        assert bad[0]["n_bad"] == 1 and bad[0]["worst"] == [6, 7, 6]


@pytest.mark.parametrize("damage", [
    lambda d: d.pop("glcm_MCC"),
    lambda d: d.update(glcm_MCC=float("nan")),
    lambda d: d.update(glcm_NotAFeature=1.0),
    lambda d: d.update(glcm_MCC=float("inf")),
])
def test_missing_nan_extra_and_inf_fail(monkeypatch, tmp_path, damage):
    assert go(monkeypatch, tmp_path, "nonibsi", FEATURE_CFG, damage)[0] == 1


def test_values_outside_the_roi_are_rejected(monkeypatch, tmp_path):
    def damage(d):
        d["glcm_Contrast"][0, 0, 0] = 1.0
    with pytest.raises(ValueError, match="outside the ROI"):
        go(monkeypatch, tmp_path, "maps", MAP_CFG, damage)


def test_placeholder_never_counts_as_a_pass(tmp_path, monkeypatch):
    lib = RadiomicsCuda()
    lib.placeholder = True
    monkeypatch.setitem(run._B, "radiomics-cuda", lib)
    r = run.run_case("nonibsi", SUBJ, FEATURE_CFG, "smoke")
    text, _, placeholder = run.write_report([r], tmp_path, "smoke")
    assert placeholder and "PLACEHOLDER" in text
    assert ",pass," not in (tmp_path / "agreement.csv").read_text()


def test_crashes_are_failures(tmp_path):
    r = run._safe(("nonibsi", cases.Subject("no_such_patient/CT", "sarcoma", "CT"),
                   FEATURE_CFG, "smoke"))
    assert "crashed" in r and run.write_report([r], tmp_path, "smoke")[1] == 1


@pytest.mark.parametrize("cfg", cases.map_configs(SUBJ), ids=lambda c: c.id)
def test_sampled_voxels_equal_the_full_map(cfg):
    """Smoke and standard tiers check a sample: it must equal the full computation."""
    im, ma, sp = SUBJ.load()
    p = preprocess.prepare(im, ma, sp, cfg.pre, cfg.settings["kernelRadius"])
    every, some = np.argwhere(p.mask), cases.sample_coords(p.mask, 25)
    full, part = run.reference(p, cfg.settings, every), run.reference(p, cfg.settings, some)
    where = {tuple(c): i for i, c in enumerate(every)}
    ix = [where[tuple(c)] for c in some]
    for f in full:
        assert (compare.error(part[f], full[f][ix]) < 1e-9).all(), f


def test_icc_matches_shrout_and_fleiss_1979():
    x = [[9, 2, 5, 8], [6, 1, 3, 2], [8, 4, 6, 8], [7, 1, 2, 6], [10, 5, 6, 9], [6, 2, 4, 7]]
    icc, lo, hi = compare.icc_2_1(x)
    assert (icc, lo, hi) == (pytest.approx(0.29, abs=5e-3), pytest.approx(0.019, abs=2e-3),
                             pytest.approx(0.761, abs=2e-3))


@pytest.mark.parametrize("order", [1, 3])
def test_resampling_matches_scipy(order):
    a = np.random.default_rng(0).normal(size=(9, 11, 10))
    sp, new = (3.0, 0.977, 0.977), (2.0, 2.0, 2.0)
    got = preprocess._resample(a, sp, new, order)
    n, m = np.array(a.shape), np.array(got.shape)
    r = np.array(new) / np.array(sp)
    g = np.indices(got.shape).reshape(3, -1) * r[:, None] + (0.5 * ((n - 1) - (m - 1) * r))[:, None]
    want = ndimage.map_coordinates(a, np.clip(g, 0, (n - 1)[:, None]), order=order, mode="mirror")
    np.testing.assert_allclose(got.ravel(), want, atol=1e-10)


def test_a_silent_pyradiomics_failure_is_raised(monkeypatch):
    b = run.backend("pyradiomics")

    def boom(self):
        raise ValueError("broken")
    monkeypatch.setattr(b.classes["ngtdm"], "getBusynessFeatureValue", boom)
    im, ma, sp = SUBJ.load()
    p = preprocess.prepare(im, ma, sp, {}, 1)
    s = dict(classes=("ngtdm",), binWidth=25)
    with pytest.raises(RuntimeError, match="broken"):
        b.features(p, s)
    with pytest.raises(RuntimeError, match="broken"):
        b.maps(p, s, np.argwhere(p.mask)[:3])


@pytest.mark.parametrize("subject", [SUBJ, cases.DIGITAL], ids=lambda s: s.id)
@pytest.mark.parametrize("name,bins", [("r1_masked", None), ("r2_unmasked", None),
                                       ("r1_masked_force2d", None), ("r1_masked", 100)])
def test_reference_maps_equal_pyradiomics_one_voxel_at_a_time(subject, name, bins):
    """Unmodified PyRadiomics is only right with voxelBatch=1; see _batch_independent."""
    b = run.backend("pyradiomics")
    s = next(c for c in cases.map_configs(subject) if c.id == name).settings
    if bins:  # many gray levels, few of them in any one kernel
        s = {k: v for k, v in s.items() if k != "binWidth"} | {"binCount": bins}
    im, ma, sp = subject.load()
    p = preprocess.prepare(im, ma, sp, {}, s["kernelRadius"])
    c = np.argwhere(p.mask)
    kw = {k: v for k, v in s.items() if k != "classes"}

    def native(batch):
        out, failed = {}, 0
        for cls in cases.MAP_CLASSES:
            f = b.classes[cls](b._image(p.image, p.spacing),
                               b._image(p.mask.astype(np.uint8), p.spacing),
                               label=1, voxelBased=True, voxelBatch=batch, **kw)
            b.failures.seen.clear()
            with np.errstate(all="ignore"):
                for k, m in f.execute().items():
                    out[f"{cls}_{k}"] = np.real(b.sitk.GetArrayFromImage(m))[tuple(c.T)]
            failed += len(b.failures.seen)
        return out, failed

    ours, (one, failed) = b.maps(p, s, c), native(1)
    assert failed == 0 and set(ours) == set(one) and len(ours) == 93
    for k, v in one.items():
        assert (compare.error(ours[k], v) < 1e-6).all(), k
    if subject is cases.DIGITAL and name == "r1_masked" and not bins:  # documents the bugs themselves
        every, failed = native(-1)
        assert failed == 1 and (every["glcm_MCC"] == 0).all() and np.nanmax(one["glcm_MCC"]) > 0.9
        diff = {k for k in one if (compare.error(every[k], one[k]) > 1e-9).any()}
        assert diff == {"glcm_MCC", "glcm_JointAverage"}
