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
