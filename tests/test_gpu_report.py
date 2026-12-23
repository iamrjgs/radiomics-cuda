"""The troubleshooting script must produce a usable file, also when things go wrong."""
import json
import shutil
import subprocess
import sys
import zipfile

import pytest

from validation.cases import ROOT


@pytest.fixture
def copy(tmp_path):
    """A scratch copy of the code, so that bugs can be planted in it."""
    for d in ("src", "scripts", "tests", "validation"):
        shutil.copytree(ROOT / d, tmp_path / d, ignore=shutil.ignore_patterns("build", "__pycache__"))
    (tmp_path / ".deps").symlink_to(ROOT / ".deps")
    return tmp_path


def report(copy):
    r = subprocess.run([sys.executable, "scripts/gpu_report.py", "--device", "emulated", "--quick"],
                       cwd=copy, capture_output=True, text=True)
    z = zipfile.ZipFile(next(copy.glob("gpu_report_*.zip")))
    stages = {s["stage"]: s for s in json.loads(z.read("stages.json"))}
    return r.returncode, stages, z


def plant(copy, old, new):
    f = copy / "src/radiomics_cuda/native/cuda.cu"
    text = f.read_text()
    assert old in text
    f.write_text(text.replace(old, new, 1))


def test_clean_run(copy):
    code, stages, z = report(copy)
    assert code == 0 and all(s["status"] == "ok" for s in stages.values())
    assert {"summary.md", "environment.txt", "build emulated.log"} <= set(z.namelist())


def test_wrong_values_are_located(copy):
    call = "voxel_features(P, c, mem, make_arr(out + v, (size_t)stride));"
    plant(copy, call, call + " if (v % 64 == 63) out[v + (size_t)stride * F_glcm_Contrast] = 0;")
    code, stages, _ = report(copy)
    f = stages["small"]["result"]["failures"][0]
    assert code == 1 and [x["feature"] for x in f["features"]] == ["glcm_Contrast"]
    assert sum(f["bad_positions_mod_64"]) == f["bad_positions_mod_64"][63] > 0


def test_a_crash_is_traced_to_its_cases(copy):
    line = "  if (v >= n) return;"
    plant(copy, line, line + " if (P.radius == 3 && P.nz < 5) __builtin_trap();")
    _, stages, _ = report(copy)
    s = stages["small"]
    assert s["status"] == "CRASHED" and s["result"]["finished"]
    assert [x["case"] for x in s["stopped"]] == ["digital r3_masked", "digital r3_unmasked"]


FAKE_NVCC = """#!/bin/sh
# Behaves like nvcc in the ways that matter here, and builds the emulated library
echo "$@" >> "$(dirname "$0")/calls"
[ "$1" = --version ] && { echo fake; exit 0; }
touch "$TMPDIR/x" 2>/dev/null || { echo "nvcc fatal   : Could not open output file '$TMPDIR/x'" >&2; exit 1; }
case "$*" in *-arch=native*) echo "nvcc fatal   : Unsupported gpu architecture 'native'" >&2; exit 1;; esac
for a; do case "$a" in *.cu) src=$a;; *.so) out=$a;; esac; done
exec g++ -O1 -std=c++17 -shared -fPIC -fopenmp -pthread -DRC_EMULATE_CUDA -x c++ "$src" -o "$out"
"""


def test_cuda_build_survives_a_missing_tmpdir_and_an_unknown_arch(tmp_path):
    nvcc = tmp_path / "nvcc"
    nvcc.write_text(FAKE_NVCC)
    nvcc.chmod(0o755)
    code = ("from radiomics_cuda import _native as n; print(n.build('cuda')); "
            "print(n.Library('cuda').device_count())")
    env = dict(PATH="/usr/local/bin:/usr/bin:/bin", NVCC=str(nvcc), TMPDIR="/scratch/no_such_job",
               PYTHONPATH=str(ROOT / "src"), RADIOMICS_CUDA_BUILD=str(tmp_path / "build"))
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.split()[-1] == "1", r.stderr
    assert "-arch=all-major" in (tmp_path / "calls").read_text().splitlines()[-1]
    assert not list((tmp_path / "build").glob("tmp_*"))
