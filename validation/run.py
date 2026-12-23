"""Run the comparisons.

    python -m validation.run --tier smoke                # quick check, minutes on a CPU
    python -m validation.run --tier full --suite ibsi nonibsi --jobs 8
    python -m validation.run --reference-only --tier full   # precompute PyRadiomics, no GPU

PyRadiomics results are cached in .cache/, keyed by the exact input, settings and version, so
they can be computed on a cheap CPU machine and copied to the GPU one. Exit code: 0 = no
failure; 1 = failure; 2 = radiomics-cuda is a placeholder (add --allow-placeholder to get 0).

$RADIOMICS_CUDA_DEVICE selects the backend: cpu, cuda or emulated.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
import traceback
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import cases, compare
from .backends import PYRAD_COMMIT, ROOT, PyRadiomics, RadiomicsCuda
from .preprocess import prepare

CACHE = Path(os.environ.get("RCUDA_CACHE", ROOT / ".cache"))
CACHE_VERSION = 3
REFERENCE = ROOT / "validation/reference/ibsi_1_reference.json"
DEVIATIONS = ROOT / "validation/reference/pyradiomics_known_deviations.json"
_B = {}


def backend(name):
    if name not in _B:
        _B[name] = {"pyradiomics": PyRadiomics, "radiomics-cuda": RadiomicsCuda}[name]()
    return _B[name]


def _key(p, settings, coords):
    # Maps and single values are versioned apart, so a map fix keeps the feature cache
    h = hashlib.sha256(f"{CACHE_VERSION + (coords is not None)}|{PYRAD_COMMIT}|{p.spacing}|".encode())
    h.update(json.dumps(settings, sort_keys=True).encode())
    for a in (p.image, p.mask, p.shape_mask, p.levels, coords):
        if a is not None:
            h.update(str((a.shape, a.dtype)).encode() + np.ascontiguousarray(a).tobytes())
    return h.hexdigest()[:32]


def reference(p, settings, coords=None):
    """PyRadiomics result, from the cache when available."""
    path = CACHE / f"{_key(p, settings, coords)}.npz"
    if path.exists():
        with np.load(path) as z:
            return {k: z[k] if coords is not None else float(z[k]) for k in z.files}
    r = (backend("pyradiomics").features(p, settings) if coords is None
         else backend("pyradiomics").maps(p, settings, coords))
    CACHE.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp.npz")
    np.savez_compressed(tmp, **r)
    tmp.replace(path)
    return r


def ibsi_table(config_id):
    """Published IBSI values for e.g. 'C/3d_avg', or None (phase 3 has none)."""
    cfg, agg = config_id.split("/")
    return json.loads(REFERENCE.read_text()).get(cfg, {}).get(agg)


def known_deviations():
    return json.loads(DEVIATIONS.read_text()) if DEVIATIONS.exists() else {}


def deviation(feature, config_id):
    d = known_deviations().get(feature)
    return d["reason"] if d and any(config_id.startswith(c) for c in d["configs"]) else None


def check_ibsi(values, config_id):
    """Compare one library's values with the published IBSI values."""
    rows = []
    for f, ref in (ibsi_table(config_id) or {}).items():
        v = values.get(f, np.nan)
        # PyRadiomics defines kurtosis without the -3 that IBSI uses
        shown = v - 3.0 if f == "firstorder_Kurtosis" else v
        rows.append(dict(feature=f, value=shown, reference=ref["value"], tol=ref["tol"],
                         ok=compare.ibsi_ok(shown, ref["value"], ref["tol"]),
                         known=deviation(f, config_id)))
    return rows


def run_case(suite, subject, config, tier, reference_only=False, map_voxels=None):
    """Everything for one image and one configuration."""
    t0 = time.time()
    settings = config.settings
    is_map = suite == "maps"
    margin = settings.get("kernelRadius", 0) if is_map else 0
    image, mask, spacing = subject.load()
    p = prepare(image, mask, spacing, config.pre, margin)
    coords = (cases.sample_coords(p.mask, map_voxels or cases.MAP_VOXELS[tier])
              if is_map else None)
    ref = reference(p, settings, coords)
    out = dict(suite=suite, subject=subject.id, group=subject.group, modality=subject.modality,
               config=config.id, roi=int(p.mask.sum()),
               checked=len(coords) if is_map else None, reference=None if is_map else ref)
    if suite == "ibsi":
        out["ibsi_pyradiomics"] = check_ibsi(ref, config.id)
    if not reference_only:
        lib = backend("radiomics-cuda")
        out["placeholder"], out["device"] = lib.placeholder, lib.device
        got = lib.maps(p, settings, coords) if is_map else lib.features(p, settings)
        out["agreement"] = compare.compare(got, ref,
                                           compare.MAP_TOL if is_map else compare.FEATURE_TOL)
        if is_map:
            for r in out["agreement"]:
                if "worst" in r:
                    r["worst"] = coords[r["worst"]].tolist()
        else:
            out["result"] = got
        if suite == "ibsi":
            out["ibsi_cuda"] = check_ibsi(got, config.id)
    out["seconds"] = round(time.time() - t0, 2)
    return out


def _safe(args):
    try:
        return run_case(*args)
    except Exception:
        suite, s, c = args[:3]
        return dict(suite=suite, subject=s.id, group=s.group, modality=s.modality, config=c.id,
                    crashed=traceback.format_exc())


def phase3_icc(results):
    """IBSI phase 3 statistic: ICC(2,1) across the cohort, per modality and feature."""
    vals = defaultdict(list)
    for r in results:
        if r["group"] == "sarcoma" and r["suite"] == "ibsi" and "result" in r:
            for f, v in r["reference"].items():
                vals[r["modality"], f].append((v, r["result"].get(f, np.nan)))
    rows = []
    for (m, f), v in sorted(vals.items()):
        if len(v) >= 3:
            icc, lo, hi = compare.icc_2_1(v)
            rows.append(dict(modality=m, feature=f, n=len(v), icc=icc, lower=lo, upper=hi,
                             category=compare.icc_category(lo)))
    return rows


def write_report(results, out, tier):
    out.mkdir(parents=True, exist_ok=True)
    placeholder = any(r.get("placeholder") for r in results)
    device = next((r["device"] for r in results if r.get("device")), None)
    crashed = [r for r in results if "crashed" in r]
    good = [r for r in results if "crashed" not in r]
    L = ["# Validation report", "", f"Tier `{tier}`, {len(results)} image/configuration pairs."]
    if device:
        L.append(f"radiomics-cuda backend: `{device}`.")
    if placeholder:
        L += ["", "> **radiomics-cuda is the placeholder.** Its columns show PLACEHOLDER, "
              "not a result."]
    failures = len(crashed)

    ib = [r for r in good if r["suite"] == "ibsi" and r["ibsi_pyradiomics"]]
    if ib:
        L += ["", "## 1. Against published IBSI values (phases 1 and 2)", "",
              "| Configuration | PyRadiomics | Known deviations | radiomics-cuda |",
              "|---|---|---|---|"]
        for r in ib:
            x = r["ibsi_pyradiomics"]
            k = sum(bool(i["known"]) and not i["ok"] for i in x)
            bad = [i["feature"] for i in x if not i["ok"] and not i["known"]]
            failures += len(bad)
            c = r.get("ibsi_cuda")
            if c and not r["placeholder"]:
                failures += sum(not i["ok"] and not i["known"] for i in c)
            cu = ("not run" if c is None else "PLACEHOLDER" if r["placeholder"]
                  else f"{sum(i['ok'] for i in c)}/{len(c)}")
            L.append(f"| {r['config']} | {sum(i['ok'] for i in x)}/{len(x)}"
                     f"{' UNEXPECTED: ' + ', '.join(bad) if bad else ''} | {k} | {cu} |")
    icc = phase3_icc(good)
    if icc:
        L += ["", "## Phase 3 (sarcoma cohort): PyRadiomics vs radiomics-cuda, ICC(2,1)", "",
              "| Modality | Patients | Features | Excellent (CI lower bound > 0.90) |",
              "|---|---|---|---|"]
        for m in cases.MODALITIES:
            x = [i for i in icc if i["modality"] == m]
            if x:
                e = sum(i["category"] == "excellent" for i in x)
                L.append(f"| {m} | {x[0]['n']} | {len(x)} | {'PLACEHOLDER' if placeholder else e} |")

    csv_rows = []
    titles = dict(ibsi="2. Agreement, IBSI settings", nonibsi="3. Agreement, other settings",
                  maps="4. Agreement, feature maps")
    for s, title in titles.items():
        rs = [r for r in good if r["suite"] == s]
        if not rs:
            continue
        L += ["", f"## {title}", "", "| Images | Configuration | Cases | Values compared | "
              "Failed | Worst error |", "|---|---|---|---|---|---|"]
        g = defaultdict(list)
        for r in rs:
            g[r["group"], r["config"]].append(r)
        for (grp, cfg), x in g.items():
            rows = [i for r in x for i in r.get("agreement", [])]
            nval = sum(len(r["reference"]) if s != "maps" else r["checked"] * 93 for r in x)
            if not rows:
                st = ("not run", "")
            elif placeholder:
                st = ("PLACEHOLDER", "")
            else:
                n = sum(not i["ok"] for i in rows)
                failures += n
                st = (str(n), f"{max(i['error'] for i in rows):.2e}")
            L.append(f"| {grp} | {cfg} | {len(x)} | {nval:,} | {st[0]} | {st[1]} |")
            for r in x:
                for i in r.get("agreement", []):
                    csv_rows.append(dict(suite=s, subject=r["subject"], config=cfg,
                                         status="placeholder" if placeholder
                                         else "pass" if i["ok"] else "fail", **{
                                             k: i.get(k) for k in ("feature", "value", "reference",
                                                                   "error", "rel", "n", "n_bad",
                                                                   "worst", "note")}))
    if crashed:
        L += ["", "## Crashed", ""] + [f"- {r['suite']} {r['subject']} {r['config']}: "
                                       f"`{r['crashed'].strip().splitlines()[-1]}`" for r in crashed]
    (out / "report.md").write_text("\n".join(L) + "\n")
    if csv_rows:
        with open(out / "agreement.csv", "w", newline="") as f:
            w = csv.DictWriter(f, csv_rows[0].keys())
            w.writeheader()
            w.writerows(csv_rows)
    (out / "results.json").write_text(json.dumps(dict(icc=icc, results=results), default=str))
    return "\n".join(L), failures, placeholder


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--tier", choices=("smoke", "standard", "full"), default="smoke")
    ap.add_argument("--suite", nargs="+", choices=tuple(cases.SUITES), default=list(cases.SUITES))
    ap.add_argument("--subject", help="only subjects whose id contains this text")
    ap.add_argument("--config", help="only configurations whose id contains this text")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--reference-only", action="store_true", help="PyRadiomics only")
    ap.add_argument("--map-voxels", type=int, metavar="N",
                    help="check N voxels per map instead of the tier's number")
    ap.add_argument("--allow-placeholder", action="store_true")
    ap.add_argument("--out", type=Path, default=ROOT / "reports" / "latest")
    a = ap.parse_args(argv)
    todo = [(s, sub, c, a.tier, a.reference_only, a.map_voxels) for s in a.suite
            for sub in cases.subjects(a.tier, s) for c in cases.SUITES[s](sub)
            if (not a.subject or a.subject in sub.id) and (not a.config or a.config in c.id)]
    if not todo:
        ap.error("nothing matches those filters")
    t0, results = time.time(), []
    if a.jobs > 1:
        with ProcessPoolExecutor(a.jobs) as ex:
            it = ex.map(_safe, todo)
            for i, r in enumerate(it, 1):
                results.append(r)
                _progress(i, len(todo), r)
    else:
        for i, t in enumerate(todo, 1):
            results.append(_safe(t))
            _progress(i, len(todo), results[-1])
    text, failures, placeholder = write_report(results, a.out, a.tier)
    print("\n" + text)
    print(f"\n{failures} failure(s) in {time.time() - t0:.0f} s. Details: {a.out}")
    return 1 if failures else 2 if placeholder and not a.allow_placeholder else 0


def _progress(i, n, r):
    print(f"[{i}/{n}] {r['suite']} {r['subject']} {r['config']} "
          f"{'CRASHED' if 'crashed' in r else str(r['seconds']) + ' s'}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    sys.exit(main())
