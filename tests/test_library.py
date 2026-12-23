"""The library itself: CPU backend, and the GPU source run in emulation."""
import shutil
import subprocess

import numpy as np
import pytest

import radiomics_cuda as rc
from radiomics_cuda import _native
from validation import cases, compare
from validation.preprocess import prepare

SMALL = [cases.DIGITAL] + cases.SYNTHETIC
ROOT = cases.ROOT


@pytest.mark.parametrize("subject", SMALL, ids=lambda s: s.id)
def test_emulated_gpu_equals_cpu(subject):
    im, ma, sp = subject.load()
    for c in cases.map_configs(subject):
        p = prepare(im, ma, sp, c.pre, c.settings["kernelRadius"])
        a, b = (rc.extract_feature_maps(p.image, p.mask, p.spacing, c.settings, device=d)
                for d in ("cpu", "emulated"))
        for k in a:
            np.testing.assert_array_equal(a[k], b[k], err_msg=f"{c.id} {k}")
    for c in cases.nonibsi_configs(subject):
        p = prepare(im, ma, sp, c.pre)
        a, b = (rc.extract_features(p.image, p.mask, p.spacing, c.settings, device=d)
                for d in ("cpu", "emulated"))
        for k in a:
            assert compare.error(b[k], a[k]) < 1e-12, (c.id, k)


def test_batches_do_not_change_the_result(monkeypatch):
    im, ma, sp = cases.SYNTHETIC[-1].load()
    s = dict(binWidth=25, kernelRadius=1)
    whole = rc.extract_feature_maps(im, ma, sp, s, device="emulated")
    monkeypatch.setenv("RC_EMULATED_MEMORY", "100000")  # room for about 20 voxels
    split = rc.extract_feature_maps(im, ma, sp, s, device="emulated")
    for k in whole:
        np.testing.assert_array_equal(whole[k], split[k])
    monkeypatch.setenv("RC_EMULATED_MEMORY", "100")
    with pytest.raises(RuntimeError, match="not enough device memory"):
        rc.extract_feature_maps(im, ma, sp, s, device="emulated")


@pytest.mark.parametrize("levels", [2, 3, 6])
def test_lock_free_zones_equal_flood_fill(levels):
    """Large tangled zones, many threads: the hard case for the union-find."""
    im = np.random.default_rng(levels).integers(0, levels, (30, 40, 35)) * 25.0
    s = dict(classes=("glszm",), binWidth=25)
    a, b = (rc.extract_features(im, np.ones(im.shape, bool), (1, 1, 1), s, device=d)
            for d in ("cpu", "emulated"))
    assert a == b and a["glszm_LargeAreaEmphasis"] > 1


def test_voxel_subset_equals_full_map():
    im, ma, sp = cases.SYNTHETIC[-1].load()
    s = dict(binWidth=25, kernelRadius=2, maskedKernel=False)
    some = np.argwhere(ma)[::7]
    full = rc.extract_feature_maps(im, ma, sp, s, device="cpu")
    part = rc.extract_feature_maps(im, ma, sp, s, voxels=some, device="cpu")
    for k in full:
        np.testing.assert_array_equal(part[k][tuple(some.T)], full[k][tuple(some.T)])
        assert np.count_nonzero(part[k]) <= len(some)


def test_bad_input_is_refused():
    im, ma, sp = cases.SYNTHETIC[-1].load()
    with pytest.raises(ValueError, match="unsupported settings"):
        rc.extract_features(im, ma, sp, dict(binwidth=25))
    with pytest.raises(ValueError, match="empty"):
        rc.extract_features(im, ma & False, sp, {})
    with pytest.raises(ValueError, match="inside the mask"):
        rc.extract_feature_maps(im, ma, sp, {}, voxels=[[0, 0, 0]])
    with pytest.raises(NotImplementedError):
        rc.extract_feature_maps(im, ma, sp, dict(weightingNorm="euclidean"))


@pytest.mark.skipif(not shutil.which("clang++"), reason="clang++ not installed")
@pytest.mark.parametrize("side", ["device", "host"])
def test_cuda_source_compiles(side, tmp_path):
    """clang can generate NVIDIA code without the CUDA toolkit, given declarations."""
    out = tmp_path / "kernels.ptx"
    how = (["-S", "-O2", "-ffp-contract=off", "-o", str(out)] if side == "device"
           else ["-fsyntax-only"])
    r = subprocess.run(
        ["clang++", "-x", "cuda", "-nocudainc", "-nocudalib", "-fms-extensions", "-std=c++17",
         "--offload-arch=sm_80", "-D__CUDACC__", "-Wno-unknown-cuda-version",
         f"-I{ROOT}/tests/cuda_stub", f"--cuda-{side}-only", *how,
         str(_native.NATIVE / "cuda.cu")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    if side == "device":
        assert out.read_text().count(".visible .entry") == 7


def test_generated_header_is_current():
    text = (_native.NATIVE / "feature_index.h").read_text()
    for i, n in enumerate(rc.MAP_FEATURES):
        assert f"F_{n} = {i}," in text
