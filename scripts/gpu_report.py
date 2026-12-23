#!/usr/bin/env python3
"""Test the GPU backend and put everything needed for troubleshooting into ONE file.

    python3 scripts/gpu_report.py            # everything
    python3 scripts/gpu_report.py --quick    # build and correctness on small cases only

For you: results/<report name>/ with report.txt and plots. For troubleshooting: upload the
gpu_report_*.zip named at the end. Failures do not stop it: each stage runs in its
own process with a time limit; after a crash or hang it runs again without the guilty case. The
zip is rewritten after every stage, so even an interrupted run leaves a usable file.

The zip holds: system and tool versions, build logs, every mismatch with the voxel window
that caused it, timings, and local code changes. It contains no credentials, environment
variables other than CUDA/RADIOMICS/RC ones, or image files.
"""
import argparse
import faulthandler
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import traceback
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
MAX_CASES = 12      # mismatching configurations described in full
MAX_VOXELS = 6      # voxels described per configuration


def sh(cmd, timeout=60, **k):
    try:
        r = subprocess.run(cmd, shell=isinstance(cmd, str), capture_output=True, text=True,
                           timeout=timeout, cwd=ROOT, **k)
        return (r.stdout + r.stderr).strip()
    except Exception as e:
        return f"({type(e).__name__}: {e})"


# ================================================================== stages (child process)
class Result(dict):
    """Collects facts; ``fail`` marks the stage as failed but lets it continue."""

    def __init__(self, device="", path=None):
        super().__init__(ok=True, notes=[], failures=[], timings=[])
        self.device, self.path = device, path
        self.skip = json.loads(os.environ.get("RCUDA_REPORT_SKIP", "[]"))

    def save(self):
        self.path.write_text(json.dumps(self, default=str, indent=1))

    def attempt(self, name, work, **detail):
        """Run one case. Its name is on disk first, so a crash or hang can be traced to it."""
        if name in self.skip:
            return
        self["running"] = name
        self.save()
        try:
            work()
        except Exception as e:
            self.fail(name, error=traceback.format_exc(), **detail)
            if isinstance(e, RuntimeError) and str(e).startswith(f"{self.device} backend"):
                # A GPU fault poisons the whole process: every later call would fail as well
                self.save()
                os._exit(77)
        self["running"] = None

    def fail(self, what, **detail):
        self["ok"] = False
        self["n_failures"] = self.get("n_failures", 0) + 1
        if len(self["failures"]) < MAX_CASES:
            self["failures"].append(dict(what=what, **detail))


def describe_values(a):
    import numpy as np
    f = np.isfinite(a)
    return dict(nan=int(np.isnan(a).sum()), inf=int(np.isinf(a).sum()), zero=int((a == 0).sum()),
                n=int(a.size), min=float(a[f].min()) if f.any() else None,
                max=float(a[f].max()) if f.any() else None)


def compare_maps(res, name, p, settings, cpu, gpu, coords):
    """cpu, gpu: {feature: values at coords}. Tolerance 1e-2 decides; 1e-9 is reported too."""
    import numpy as np
    from validation import compare
    import radiomics_cuda as rc

    tol = compare.MAP_TOL
    feats, bad_any, slight = [], np.zeros(len(coords), bool), 0
    for k in cpu:
        e = compare.error(gpu[k], cpu[k])
        slight += int((e > 1e-9).any())
        bad = e > tol
        if bad.any():
            bad_any |= bad
            feats.append(dict(feature=k, n_bad=int(bad.sum()), worst=float(e.max()),
                              cuda=describe_values(gpu[k]), cpu=describe_values(cpu[k])))
    worst = max((float(compare.error(gpu[k], cpu[k]).max()) for k in cpu), default=0)
    summary = dict(case=name, voxels=len(coords), worst_error=worst,
                   features_beyond_1e_9=slight, features_failing=len(feats))
    if not feats:
        return summary
    feats.sort(key=lambda f: -f["n_bad"])
    idx = np.flatnonzero(bad_any)
    use = p.mask if settings.get("maskedKernel", True) else np.ones(p.image.shape, bool)
    levels = rc._discretise(p.image, use, settings)
    r = settings.get("kernelRadius", 1)
    voxels = []
    for i in idx[np.linspace(0, len(idx) - 1, min(MAX_VOXELS, len(idx))).astype(int)]:
        c = coords[i]
        sl = tuple(slice(max(0, v - r), v + r + 1) for v in c)
        w = np.where(use[sl], levels[sl], 0)
        v = dict(position_in_launch_order=int(i), zyx=[int(x) for x in c],
                 window_shape=list(w.shape), window_voxels=int(use[sl].sum()),
                 distinct_levels=int(len(np.unique(w[w > 0]))))
        if w.size <= 125:
            v["window_levels_0_is_unused"] = w.ravel().tolist()
            v["window_image"] = p.image[sl].ravel().tolist()
        v["values_cuda_cpu"] = {f["feature"]: [float(gpu[f["feature"]][i]), float(cpu[f["feature"]][i])]
                                for f in feats[:40]}
        voxels.append(v)
    res.fail(name, settings=settings, image_shape=list(p.image.shape), spacing=list(p.spacing),
             bad_voxels=int(len(idx)), of=len(coords),
             first_bad_positions=idx[:40].tolist(), last_bad_position=int(idx[-1]),
             bad_positions_mod_64=np.bincount(idx % 64, minlength=64).tolist(),
             features=feats, example_voxels=voxels)
    return summary


def compare_values(res, name, settings, cpu, gpu):
    from validation import compare
    bad = {k: [gpu.get(k), v] for k, v in cpu.items()
           if k not in gpu or compare.error(gpu[k], v) > compare.FEATURE_TOL}
    if bad:
        res.fail(name, settings=settings, values_cuda_cpu=bad)
    return dict(case=name, features_failing=len(bad),
                worst_error=max((float(compare.error(gpu.get(k, float("nan")), v))
                                 for k, v in cpu.items()), default=0))


def run_maps(p, s, device, coords=None):
    """-> ({feature: values at coords}, seconds, stats)"""
    import radiomics_cuda as rc
    from radiomics_cuda import _native
    t = time.time()
    m = rc.extract_feature_maps(p.image, p.mask, p.spacing, s, voxels=coords, device=device)
    t = time.time() - t
    at = tuple((coords if coords is not None else __import__("numpy").argwhere(p.mask)).T)
    return {k: v[at] for k, v in m.items()}, t, _native.load(device).map_stats()


def scan(subject_id):
    from validation import cases
    pid, mod = subject_id.split("/")
    return cases.Subject(subject_id, "sarcoma", mod)


def stage_small(res, device):
    """Every setting on tiny images, GPU vs CPU backend. One failing setting does not stop it."""
    import numpy as np
    import radiomics_cuda as rc
    from validation import cases
    from validation.preprocess import prepare
    subjects = list(cases.SYNTHETIC)
    try:
        cases.DIGITAL.load()
        subjects.insert(0, cases.DIGITAL)
    except FileNotFoundError:
        res["notes"].append("IBSI images missing: digital phantom skipped")
    done = []
    for s in subjects:
        im, ma, sp = s.load()
        for c in cases.map_configs(s) + cases.nonibsi_configs(s):
            name, r = f"{s.id} {c.id}", c.settings.get("kernelRadius", 0)
            p = prepare(im, ma, sp, c.pre, r)

            def work():
                if r:
                    done.append(compare_maps(res, name, p, c.settings, run_maps(p, c.settings, "cpu")[0],
                                             run_maps(p, c.settings, device)[0], np.argwhere(p.mask)))
                else:
                    a, b = (rc.extract_features(p.image, p.mask, p.spacing, c.settings, device=d)
                            for d in ("cpu", device))
                    done.append(compare_values(res, name, c.settings, a, b))
            res.attempt(name, work, settings=c.settings)
    res["cases_run"] = len(done)
    res["worst"] = sorted(done, key=lambda d: -d["worst_error"])[:8]


def stage_classes(res, device):
    """Each feature class alone at each radius: which one is wrong, and which one is slow."""
    import numpy as np
    from validation import cases
    from validation.preprocess import prepare
    im, ma, sp = scan("STS_030/CT").load()  # large enough to fill the GPU
    for r in (1, 2, 3):
        p = prepare(im, ma, sp, {}, r)
        xyz = np.argwhere(p.mask)
        for cls in cases.MAP_CLASSES:
            s = dict(classes=(cls,), binWidth=25, kernelRadius=r)

            def work():
                run_maps(p, s, device, xyz[:256])  # warm-up
                g, tg, st = run_maps(p, s, device)
                c, tc, _ = run_maps(p, s, "cpu")
                res["timings"].append(dict(case=f"{cls} r{r}", voxels=len(xyz), cuda_s=tg, cpu_s=tc, **st))
                compare_maps(res, f"STS_030/CT {cls} r{r}", p, s, c, g, xyz)
            res.attempt(f"{cls} r{r}", work)

        def without_mcc():
            os.environ["RC_PROFILE_SKIP_MCC"] = "1"
            try:
                _, tg, st = run_maps(p, dict(classes=("glcm",), binWidth=25, kernelRadius=r), device)
            finally:
                del os.environ["RC_PROFILE_SKIP_MCC"]
            res["timings"].append(dict(case=f"glcm without MCC r{r}", voxels=len(xyz), cuda_s=tg, **st))
        res.attempt(f"glcm without MCC r{r}", without_mcc)


def stage_large(res, device):
    """Complete maps of a large ROI (about 108,000 voxels), and whether a repeat is identical."""
    import numpy as np
    from validation import cases
    from validation.preprocess import prepare
    im, ma, sp = scan("STS_030/CT").load()
    warm = prepare(im, ma, sp, {}, 1)  # the first call in a process also starts CUDA
    res.attempt("warm-up", lambda: run_maps(warm, dict(binWidth=25), device))
    for r in (1, 2, 3):
        for masked in (True, False):
            p = prepare(im, ma, sp, {}, r)
            s = dict(classes=cases.MAP_CLASSES, binWidth=25, kernelRadius=r, maskedKernel=masked)
            name = f"STS_030/CT r{r} {'masked' if masked else 'unmasked'}"

            def work():
                g, tg, st = run_maps(p, s, device)
                c, tc, _ = run_maps(p, s, "cpu")
                row = dict(case=name, voxels=int(p.mask.sum()), cuda_s=tg, cpu_s=tc, **st)
                if masked:
                    again = run_maps(p, s, device)[0]
                    row["repeat_identical"] = all(np.array_equal(g[k], again[k], equal_nan=True) for k in g)
                    if not row["repeat_identical"]:
                        res.fail(f"{name}: two GPU runs differ",
                                 features=[k for k in g if not np.array_equal(g[k], again[k], equal_nan=True)])
                res["timings"].append(row)
                row.update(compare_maps(res, name, p, s, c, g, np.argwhere(p.mask)))
            res.attempt(name, work)


def stage_whole_roi(res, device):
    """Single-value features on large ROIs: the kernels that use atomics."""
    import radiomics_cuda as rc
    from validation import cases
    from validation.preprocess import prepare
    for sid in ("STS_002/CT", "STS_030/CT", "STS_030/MR_T1", "STS_030/PET"):
        s = scan(sid)
        im, ma, sp = s.load()
        p = prepare(im, ma, sp, {})
        for cls in rc.TEXTURE:
            st = dict(classes=(cls,), binWidth=cases.BIN_WIDTH[s.modality])

            def work():
                out = {}
                for d in (device, "cpu"):
                    t = time.time()
                    out[d] = rc.extract_features(p.image, p.mask, p.spacing, st, device=d)
                    out[d + "_s"] = time.time() - t
                res["timings"].append(dict(case=f"{sid} {cls}", voxels=int(p.mask.sum()),
                                           cuda_s=out[device + "_s"], cpu_s=out["cpu_s"]))
                compare_values(res, f"{sid} {cls}", st, out["cpu"], out[device])
            res.attempt(f"{sid} {cls}", work)


def stage_tuning(res, device):
    """Speed against block size and voxels per launch. The result must not change."""
    import numpy as np
    from validation import cases
    from validation.preprocess import prepare
    im, ma, sp = scan("STS_030/CT").load()
    res.attempt("warm-up", lambda: run_maps(prepare(im, ma, sp, {}, 1), dict(binWidth=25), device))
    for r in (1, 3):
        p = prepare(im, ma, sp, {}, r)
        s = dict(classes=cases.MAP_CLASSES, binWidth=25, kernelRadius=r)
        xyz, first = np.argwhere(p.mask), {}
        for block, batch in [(64, None), (32, None), (128, None), (256, None), (64, 4096),
                             (64, 16384), (64, 65536)]:
            for k, v in (("RC_BLOCK_SIZE", block), ("RC_MAX_BATCH", batch)):
                os.environ.pop(k, None)
                if v:
                    os.environ[k] = str(v)
            name = f"r{r} block={block} batch={batch or 'max'}"

            def work():
                g, t, st = run_maps(p, s, device)
                res["timings"].append(dict(case=name, voxels=len(xyz), cuda_s=t, **st))
                first.update(first or g)
                if any(not np.array_equal(g[k], first[k], equal_nan=True) for k in g):
                    res.fail(f"{name}: result differs from block=64")
            res.attempt(name, work)


def stage_pyradiomics(res, device):
    """The validation harness against PyRadiomics itself."""
    from validation import run
    out = Path(os.environ["RCUDA_REPORT_WORK"]) / "pyradiomics"
    code = run.main(["--tier", os.environ["RCUDA_REPORT_TIER"], "--out", str(out)])
    res["report"] = (out / "report.md").read_text()
    import csv
    with open(out / "agreement.csv") as f:
        rows = list(csv.DictReader(f))
    # Accuracy per feature class, for single values and for maps
    acc = {}
    for r in rows:
        kind = "maps" if r["suite"] == "maps" else "values"
        a = acc.setdefault(f"{kind} {r['feature'].split('_')[0]}", dict(
            kind=kind, feature_class=r["feature"].split("_")[0], compared=0, failed=0,
            worst_error=-1.0, worst_feature="", worst_case=""))
        a["compared"] += int(r["n"])
        a["failed"] += int(r["n_bad"]) or int(r["status"] == "fail")
        if float(r["error"]) > a["worst_error"]:
            a.update(worst_error=float(r["error"]), worst_feature=r["feature"],
                     worst_case=f"{r['subject']} {r['config']}")
    res["accuracy"] = list(acc.values())
    if code:
        bad = [r for r in rows if r["status"] == "fail"]
        res["n_bad_rows"] = len(bad)
        res.fail("PyRadiomics comparison", rows=bad[:300])


def stage_baseline(res, device):
    """PyRadiomics' own speed for maps, from a sample of voxels of the scan used in `large`.
    With its default maskedKernel=True."""
    from validation import cases
    from validation.preprocess import prepare
    from validation.run import backend
    im, ma, sp = scan("STS_030/CT").load()
    pyrad = backend("pyradiomics")
    for r in (1, 2, 3):
        def work():
            p = prepare(im, ma, sp, {}, r)
            s = dict(classes=cases.MAP_CLASSES, binWidth=25, kernelRadius=r, maskedKernel=True)
            xyz = cases.sample_coords(p.mask, 1000)
            pyrad.maps(p, s, xyz[:20])  # warm-up
            t = time.time()
            pyrad.maps(p, s, xyz)
            t = time.time() - t
            res.setdefault("pyradiomics", []).append(dict(
                radius=r, sampled=len(xyz), seconds=t, voxels=int(p.mask.sum()),
                estimated_full_s=t / len(xyz) * int(p.mask.sum())))
        res.attempt(f"PyRadiomics r{r}", work)


STAGES = {f.__name__[6:]: f for f in (stage_small, stage_classes, stage_whole_roi, stage_large,
                                      stage_tuning, stage_baseline, stage_pyradiomics)}


def child(name, device, out):
    faulthandler.enable()
    res, t = Result(device, Path(out)), time.time()
    try:
        STAGES[name](res, device)
    except Exception:
        res.fail("stage aborted", error=traceback.format_exc())
    res["seconds"] = round(time.time() - t, 1)
    res["finished"] = True
    res.save()


# ================================================================== parent process
class Report:
    def __init__(self, path, work):
        self.path, self.work, self.stages, self.files = path, work, [], {}

    def add(self, name, status, note="", **detail):
        self.stages.append(dict(stage=name, status=status, note=note, **detail))
        print(f"  {status:8} {name}{'  ' + note if note else ''}", flush=True)
        self.write()

    def summary(self):
        L = ["# GPU report", "", self.files.get("headline.txt", ""), "",
             "| Stage | Status | Seconds | Note |", "|---|---|---|---|"]
        for s in self.stages:
            L.append(f"| {s['stage']} | {s['status']} | {s.get('seconds', '')} | {s['note']} |")
        for s in self.stages:
            r = s.get("result") or {}
            if r.get("failures"):
                L += ["", f"## Failures: {s['stage']} ({r['n_failures']})", ""]
                for f in r["failures"]:
                    last = str(f.get("error", "")).strip().splitlines()[-1:] or [""]
                    what = ", ".join(x["feature"] if isinstance(x, dict) else str(x)
                                     for x in f.get("features", [])[:6])
                    L.append(f"- {f['what']}: {f.get('bad_voxels', '')} {last[0]} {what}")
            if r.get("timings"):
                L += ["", f"## Timings: {s['stage']}", "",
                      "| Case | Voxels | GPU s | CPU s | GPU voxels/s | Speedup | Kernel s | "
                      "Copy s | Other s | Launches | Batch |", "|---|---|---|---|---|---|---|---|---|---|---|"]
                for t in r["timings"]:
                    g, c = t["cuda_s"], t.get("cpu_s")
                    L.append(f"| {t['case']} | {t['voxels']} | {g:.3f} | {f'{c:.3f}' if c else ''} | "
                             f"{t['voxels'] / g:,.0f} | {f'{c / g:.1f}x' if c else ''} | "
                             f"{t.get('kernel_s', 0):.3f} | {t.get('copy_back_s', 0):.3f} | "
                             f"{g - t.get('kernel_s', 0) - t.get('copy_back_s', 0):.3f} | "
                             f"{t.get('launches', 0):.0f} | {t.get('batch', 0):.0f} |")
        return "\n".join(L) + "\n"

    def write(self):
        tmp = self.path.with_suffix(".tmp")
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("summary.md", self.summary())
            z.writestr("stages.json", json.dumps(self.stages, default=str, indent=1))
            for n, text in self.files.items():
                if len(text) > 2_000_000:
                    text = text[:1_000_000] + "\n...[cut]...\n" + text[-1_000_000:]
                z.writestr(n, text)
        tmp.replace(self.path)


def environment(rep, device):
    gpu = sh("nvidia-smi --query-gpu=name,memory.total,driver_version,compute_mode,ecc.mode.current,"
             "clocks.max.sm,power.limit --format=csv")
    commit = sh("git rev-parse HEAD")
    rep.files["headline.txt"] = (f"Commit `{commit[:10]}`, device `{device}`, GPU: "
                                 f"{gpu.splitlines()[-1] if gpu else 'none'}. CPU cores used for "
                                 f"comparison: {len(os.sched_getaffinity(0))}")
    cpu = [x for x in sh("lscpu").splitlines() if x.startswith(("Model name", "CPU(s)", "Flags"))]
    rep.files["environment.txt"] = "\n\n".join(f"### {k}\n{v}" for k, v in {
        "commit": commit, "local changes": sh("git status --short") or "none",
        "gpu": gpu, "nvidia-smi": sh("nvidia-smi"),
        "nvidia-smi -q": sh("nvidia-smi -q | grep -v -i -E 'serial|uuid'"),
        "nvcc": f"{os.environ.get('NVCC') or shutil.which('nvcc')}\n{sh([os.environ.get('NVCC') or 'nvcc', '--version'])}",
        "toolkits": sh("ls -d /usr/local/cuda* /opt/cuda* /usr/lib/cuda* 2>/dev/null"),
        "compiler": sh("g++ --version"), "system": platform.platform(),
        "python": sys.version, "packages": sh([sys.executable, "-m", "pip", "list"]),
        "cpu": "\n".join(cpu), "memory": sh("free -g"), "disk": sh("df -h ."), "limits": sh("ulimit -a"),
        "variables": "\n".join(f"{k}={v}" for k, v in sorted(os.environ.items())
                               if k.startswith(("CUDA", "NVCC", "NVIDIA_VISIBLE", "RADIOMICS", "RC_", "OMP_", "TMPDIR",
                                                "SLURM_CPUS", "SLURM_MEM", "SINGULARITY_NAME",
                                                "APPTAINER_NAME"))),
        "temporary folder": sh('echo "TMPDIR=$TMPDIR"; ls -ld "${TMPDIR:-/tmp}"; df -h "${TMPDIR:-/tmp}"'),
        "cpus available": str(len(os.sched_getaffinity(0))),
    }.items())
    rep.files["local_changes.diff"] = sh("git diff HEAD")


def build(rep, target, extra=(), build_dir=None, label=None):
    from radiomics_cuda import _native
    old, label = _native.BUILD, label or f"build {target}"
    if build_dir:
        _native.BUILD = build_dir
    t, ok, note = time.time(), True, ""
    try:
        _native.build(target, extra)
    except Exception as e:
        ok = False
        lines = [x for x in str(e).splitlines() if not x.startswith("$ ") and x.strip()]
        note = next((x for x in lines if "error" in x.lower() or "fatal" in x.lower()),
                    lines[-1] if lines else type(e).__name__)[:200]
        rep.files[f"{label}.error.txt"] = str(e)
    log = _native.library(target).with_suffix(".log")
    if log.exists():
        rep.files[f"{label}.log"] = log.read_text()
    _native.BUILD = old
    rep.add(label, "ok" if ok else "FAILED", note, seconds=round(time.time() - t, 1))
    return ok


def run_once(rep, name, device, timeout, label, env):
    """-> (exit code or "timeout", partial or full result, last useful log line)"""
    out, log_path = (rep.work / f"{label.replace(' ', '_')}.{x}" for x in ("json", "log"))
    out.unlink(missing_ok=True)
    e = {**os.environ, "RADIOMICS_CUDA_DEVICE": device, "RCUDA_REPORT_WORK": str(rep.work),
         "PYTHONPATH": str(ROOT / "src"), "PYTHONWARNINGS": "ignore", **env}
    cmd = [sys.executable, __file__, "--stage", name, "--device", device, "--stage-out", str(out)]
    with open(log_path, "w") as log:
        try:
            code = subprocess.run(cmd, env=e, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                  timeout=timeout).returncode
        except subprocess.TimeoutExpired:
            code = "timeout"
    text = log_path.read_text(errors="replace")
    rep.files[f"{label}.log"] = rep.files.get(f"{label}.log", "") + f"===== exit {code}\n{text}\n"
    line = next((x for x in text.splitlines() if "rror" in x or "what()" in x), "")
    try:
        res = json.loads(out.read_text())
    except (OSError, ValueError):
        res = None
    return code, res, line.strip()[:160]


def run_stage(rep, name, device, timeout, label=None, env=None):
    """Run a stage. After a crash or hang, run it again without the guilty case, a few times."""
    label, t = label or name, time.time()
    skip, stopped, merged = [], [], None
    while True:
        code, res, line = run_once(rep, name, device, timeout, label,
                                   {**(env or {}), "RCUDA_REPORT_SKIP": json.dumps(skip)})
        if merged and res:  # keep mismatches and errors found by the earlier attempts
            seen = {f["what"] for f in res["failures"]}
            old = [f for f in merged["failures"] if f["what"] not in seen]
            res["failures"] = old + res["failures"]
            res["n_failures"] = res.get("n_failures", 0) + len(old)
            res["ok"] = res["ok"] and not old
        merged = res or merged
        if res and res.get("finished"):
            break
        case = (res or {}).get("running")
        stopped.append(dict(case=case, exit=code, message=line))
        rep.files[f"{label}.driver.txt"] = sh("dmesg 2>&1 | grep -i -E 'nvrm|xid|oom' | tail -30")
        if not case or len(stopped) == 4 or time.time() - t > 2 * timeout:
            break
        skip.append(case)
    sec = round(time.time() - t, 1)
    if stopped:
        first = stopped[0]
        kind = {"timeout": "HUNG", 77: "GPU ERROR"}.get(first["exit"], "CRASHED")
        msg = first["message"]
        if first["exit"] == 77:
            f = next((f for f in merged["failures"] if f["what"] == first["case"]), {})
            msg = str(f.get("error", "")).strip().splitlines()[-1][:200]
        status = kind
        note = f"in {[s['case'] for s in stopped]} (exit {first['exit']}) {msg}"
        if not merged or not merged.get("finished"):
            note += "; gave up on the rest of this stage"
    elif not merged["ok"]:
        status = "FAILED"
        note = f"{merged['n_failures']} failure(s); first: {merged['failures'][0]['what'][:100]}"
    else:
        status, note = "ok", "; ".join(merged["notes"])
    rep.add(label, status, note, seconds=sec, stopped=stopped, result=merged)
    return status == "ok"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="skip large images, tuning and PyRadiomics")
    ap.add_argument("--only", nargs="+", choices=tuple(STAGES), help="run only these stages")
    ap.add_argument("--tier", choices=("smoke", "standard"), default="standard",
                    help="size of the PyRadiomics comparison")
    ap.add_argument("--timeout", type=int, default=1200, help="seconds allowed per stage")
    ap.add_argument("--device", default="cuda", choices=("cuda", "emulated"),
                    help="emulated: try this script without a GPU")
    ap.add_argument("--stage", help=argparse.SUPPRESS)
    ap.add_argument("--stage-out", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.stage:
        return child(a.stage, a.device, a.stage_out)

    os.environ["RCUDA_REPORT_TIER"] = a.tier
    stamp = time.strftime("%Y%m%d_%H%M%S")
    work = ROOT / "reports" / f"gpu_{stamp}"
    work.mkdir(parents=True, exist_ok=True)
    commit = sh("git rev-parse --short HEAD")
    name = f"gpu_report_{commit if commit.isalnum() else 'nogit'}_{stamp}.zip"
    rep = Report(ROOT / name, work)
    print(f"Writing {name}\n")
    try:
        environment(rep, a.device)
        need_data = not (ROOT / ".deps/ibsi_data/ibsi_validation/nifti").is_dir()
        if not a.quick and (need_data or not (ROOT / ".deps/pyradiomics_build/radiomics").is_dir()):
            log = sh([sys.executable, "scripts/setup_deps.py"], timeout=3600)
            rep.files["setup_deps.log"] = log
            have = (ROOT / ".deps/ibsi_data/ibsi_validation/nifti").is_dir()
            rep.add("download data", "ok" if have else "FAILED", "" if have else log[-200:].replace("\n", " "))
        cpu = build(rep, "cpu")
        extra = ["--resource-usage"] if a.device == "cuda" else []
        gpu = build(rep, a.device, extra)
        if cpu and gpu:
            from radiomics_cuda import _native
            code = ("import sys; sys.path.insert(0, 'src'); from radiomics_cuda import _native as n; "
                    f"print(n.Library('{a.device}').device_count())")
            n = sh([sys.executable, "-c", code])
            seen = n.splitlines()[-1:] not in (["0"], [])  and n.splitlines()[-1].isdigit()
            rep.add("find device", "ok" if seen else "FAILED", "" if seen else n[-200:])
            if seen:
                wanted = a.only or (["small"] if a.quick else list(STAGES))
                results = {s: run_stage(rep, s, a.device, a.timeout) for s in STAGES if s in wanted}
                if not all(results.values()):
                    # Again with every array access checked: turns silent corruption into a stop
                    dbg = work / "debug_build"
                    ok = (build(rep, "cpu", build_dir=dbg, label="build cpu (for debug run)")
                          and build(rep, a.device, ["-DRC_DEBUG"], dbg, f"build {a.device} (debug)"))
                    if ok:
                        run_stage(rep, "small", a.device, a.timeout, "small (debug)",
                                  {"RADIOMICS_CUDA_BUILD": str(dbg)})
    except BaseException:
        rep.files["report_script_error.txt"] = traceback.format_exc()
        rep.add("report script", "FAILED", "stopped early; see report_script_error.txt")
    finally:
        rep.write()
    bad = [s["stage"] for s in rep.stages if s["status"] != "ok"]
    results = None
    try:
        import plot_report
        results = plot_report.make(rep.path)
    except Exception:
        print("Could not make the plots:\n" + traceback.format_exc())
    print(f"\n{'Problems in: ' + ', '.join(bad) if bad else 'Everything passed.'}")
    if results:
        print(f"Your results (report.txt and plots): {results}")
    print(f"Upload this file: {rep.path}  ({rep.path.stat().st_size / 1024:.0f} KB)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
