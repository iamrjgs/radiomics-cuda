#!/usr/bin/env python3
"""Plots and a text summary from a gpu_report_*.zip, saved in results/<report name>/.

gpu_report.py calls this at the end. By hand: python3 scripts/plot_report.py gpu_report_x.zip
"""
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CLASSES = ["firstorder", "glcm", "gldm", "glrlm", "glszm", "ngtdm"]
LIMIT = {"values": 1e-4, "maps": 1e-2}
BLUE, ORANGE, GREEN = "#257de0", "#f47230", "#00b894"


def bars(ax, names, series, title):
    """Grouped bars of seconds on a log scale. series: [(label, colour, values)]."""
    width = 0.8 / len(series)
    for k, (label, colour, values) in enumerate(series):
        x = [i + (k - (len(series) - 1) / 2) * width for i in range(len(names))]
        b = ax.bar(x, [v or float("nan") for v in values], width * 0.92, label=label, color=colour)
        ax.bar_label(b, [f"{v:.2g}" if v else "" for v in values], fontsize=8, padding=2)
    ax.set_yscale("log")
    ax.margins(y=0.15)
    ax.set_xticks(range(len(names)), names)
    ax.set_ylabel("Seconds (log scale)")
    ax.set_title(title)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8)


def make(path):
    path = Path(path)
    with zipfile.ZipFile(path) as z:
        stages = {s["stage"]: s.get("result") or {} for s in json.loads(z.read("stages.json"))}
        summary = z.read("summary.md").decode()
    out = ROOT / "results" / path.stem
    out.mkdir(parents=True, exist_ok=True)
    timing = lambda stage: {t["case"]: t for t in stages.get(stage, {}).get("timings", [])}
    large, classes = timing("large"), timing("classes")
    pyrad = {b["radius"]: b for b in stages.get("baseline", {}).get("pyradiomics", [])}
    accuracy = stages.get("pyradiomics", {}).get("accuracy", [])

    # Text
    L = [summary, "\n## Accuracy against PyRadiomics\n"]
    for a in sorted(accuracy, key=lambda a: (a["kind"], a["feature_class"])):
        L.append(f"{a['kind']:7} {a['feature_class']:11} compared {a['compared']:>10,}   failed "
                 f"{a['failed']:>6,}   worst error {a['worst_error']:.1e} (limit {LIMIT[a['kind']]:g})   "
                 f"{a['worst_feature']}, {a['worst_case']}")
    if not accuracy:
        L.append("Not compared in this run.")
    L.append("\n## Complete feature maps, STS_030/CT, masked kernels\n")
    maps = {r: large[f"STS_030/CT r{r} masked"] for r in (1, 2, 3) if f"STS_030/CT r{r} masked" in large}
    for r, t in maps.items():
        line = (f"radius {r}: GPU {t['cuda_s']:.3f} s ({t['kernel_s']:.3f} s computing), CPU {t['cpu_s']:.3f} s "
                f"= {t['cpu_s'] / t['cuda_s']:.1f}x")
        if r in pyrad:
            p = pyrad[r]["estimated_full_s"]
            line += f", PyRadiomics {p:.0f} s (estimated from a sample) = {p / t['cuda_s']:.0f}x"
        L.append(line)
    (out / "report.txt").write_text("\n".join(L) + "\n")

    # Plots
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed: no plots")
        return out

    if maps:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        series = [("GPU", BLUE, [t["cuda_s"] for t in maps.values()]),
                  ("Our CPU version", ORANGE, [t["cpu_s"] for t in maps.values()])]
        if pyrad:
            series.append(("PyRadiomics (estimated)", GREEN,
                           [pyrad.get(r, {}).get("estimated_full_s") for r in maps]))
        bars(ax, [f"Radius {r}" for r in maps], series,
             f"Complete feature maps, {next(iter(maps.values()))['voxels']:,} voxels")
        fig.tight_layout()
        fig.savefig(out / "runtime_by_radius.png", dpi=150)

    if classes:
        fig, axes = plt.subplots(3, 1, figsize=(8, 11))
        for ax, r in zip(axes, (1, 2, 3)):
            rows = [classes.get(f"{c} r{r}", {}) for c in CLASSES]
            bars(ax, CLASSES, [("GPU", BLUE, [t.get("cuda_s") for t in rows]),
                               ("Our CPU version", ORANGE, [t.get("cpu_s") for t in rows])],
                 f"Maps of one feature class, radius {r}")
        fig.tight_layout()
        fig.savefig(out / "runtime_by_class.png", dpi=150)

    if accuracy:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
        for ax, kind in zip(axes, ("values", "maps")):
            rows = sorted((a for a in accuracy if a["kind"] == kind), key=lambda a: a["feature_class"])
            # Exact matches are drawn at 1e-17, missing or infinite values at 10
            ax.bar([a["feature_class"] for a in rows],
                   [min(max(a["worst_error"], 1e-17), 10) for a in rows], color=BLUE, width=0.6)
            ax.axhline(LIMIT[kind], color="#666666", ls="--", label=f"Limit {LIMIT[kind]:g}")
            ax.set_yscale("log")
            ax.set_ylim(1e-18, 100)
            ax.set_ylabel("Largest error (log scale)")
            ax.set_title(f"{'Single values' if kind == 'values' else 'Feature maps'}: "
                         f"{sum(a['failed'] for a in rows):,} of {sum(a['compared'] for a in rows):,} failed")
            ax.tick_params(axis="x", rotation=30)
            ax.spines[["top", "right"]].set_visible(False)
            ax.legend(frameon=False)
        fig.suptitle("Accuracy against PyRadiomics")
        fig.tight_layout()
        fig.savefig(out / "accuracy.png", dpi=150)
    plt.close("all")
    return out


if __name__ == "__main__":
    print("Saved in", make(sys.argv[1]))
