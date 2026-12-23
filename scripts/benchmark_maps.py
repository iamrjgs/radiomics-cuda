"""Voxels per second for feature maps on one CT.  python scripts/benchmark_maps.py cpu cuda

Backends: pyradiomics, cpu, cuda (and emulated, which says nothing about GPU speed).
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
import radiomics_cuda as rc  # noqa: E402
from validation import cases  # noqa: E402
from validation.preprocess import prepare  # noqa: E402
from validation.run import backend  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("backends", nargs="+")
ap.add_argument("--voxels", type=int, help="time a sample of this many voxels")
a = ap.parse_args()
s = cases.Subject("STS_002/CT", "sarcoma", "CT")
im, ma, sp = s.load()
print(f"{'backend':12} {'radius':>6} {'voxels':>8} {'seconds':>8} {'voxels/s':>10}")
for r in (1, 2, 3):
    p = prepare(im, ma, sp, {}, r)
    st = dict(classes=cases.MAP_CLASSES, binWidth=25, kernelRadius=r)
    c = cases.sample_coords(p.mask, a.voxels)
    for b in a.backends:
        if b == "pyradiomics":
            def go(c):
                backend(b).maps(p, dict(st, maskedKernel=True), c)
        else:
            def go(c):
                rc.extract_feature_maps(p.image, p.mask, p.spacing, st, voxels=c, device=b)
        go(c[:64])  # warm-up
        t = time.time()
        go(c)
        t = time.time() - t
        print(f"{b:12} {r:6} {len(c):8} {t:8.2f} {len(c) / t:10.0f}", flush=True)
