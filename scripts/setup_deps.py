"""Fetch and build what the harness needs into .deps/ (git and a C compiler required).

    python scripts/setup_deps.py              # PyRadiomics + IBSI images (~300 MB)
    python scripts/setup_deps.py --no-data    # PyRadiomics only

If SimpleITK, PyWavelets and pykwalify are installed they are used; otherwise a small shim
stands in for them (see validation/sitk_shim.py).
"""
import argparse
import os
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

import numpy

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from validation.backends import PYRAD_COMMIT  # noqa: E402

DATA_COMMIT = "6da96021bc91faf4c0cb7fd7fa56a4225d2064a8"
DEPS = ROOT / ".deps"
ENV = {**os.environ, "GIT_LFS_SKIP_SMUDGE": "1", "GIT_TERMINAL_PROMPT": "0"}


def git(*a, cwd=None):
    subprocess.run(["git", *a], cwd=cwd, check=True, env=ENV)


def checkout(url, commit, dest, paths=()):
    if not (dest / ".git").is_dir():
        dest.mkdir(parents=True, exist_ok=True)
        git("init", "-q", cwd=dest)
        git("remote", "add", "origin", url, cwd=dest)
    git("fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", commit, cwd=dest)
    git("checkout", "-q", commit, "--", *(paths or ["."]), cwd=dest)


def build_pyradiomics():
    src, out = DEPS / "pyradiomics", DEPS / "pyradiomics_build" / "radiomics"
    checkout("https://github.com/AIM-Harvard/pyradiomics", PYRAD_COMMIT, src)
    shutil.rmtree(out, ignore_errors=True)
    shutil.copytree(src / "radiomics", out)
    (out / "_version.py").write_text(f'__version__ = version = "git-{PYRAD_COMMIT[:8]}"\n')
    suffix = sysconfig.get_config_var("EXT_SUFFIX")
    for ext in ("cmatrices", "cshape"):
        subprocess.run(
            [os.environ.get("CC", "cc"), "-O2", "-shared", "-fPIC",
             "-I" + sysconfig.get_paths()["include"], "-I" + numpy.get_include(),
             str(out / "src" / f"_{ext}.c"), str(out / "src" / f"{ext}.c"),
             "-o", str(out / f"_{ext}{suffix}"), "-lm"], check=True)
    print("built PyRadiomics", PYRAD_COMMIT[:8])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-data", action="store_true")
    a = ap.parse_args()
    build_pyradiomics()
    if not a.no_data:
        checkout("https://github.com/theibsi/data_sets", DATA_COMMIT, DEPS / "ibsi_data",
                 ["ibsi_1_digital_phantom", "ibsi_1_ct_radiomics_phantom/nifti",
                  "ibsi_1_ct_radiomics_phantom/LICENSE.md", "ibsi_validation/nifti",
                  "ibsi_validation/LICENSE.md"])
        print("fetched IBSI images")
