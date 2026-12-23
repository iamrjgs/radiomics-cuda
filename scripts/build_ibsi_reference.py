"""Regenerate validation/reference/ibsi_1_reference.json.

The numbers are the published IBSI 1 reference values and tolerances, read from the test
suite of MIRP (github.com/oncoray/mirp, maintained by the IBSI lead author).

    python scripts/build_ibsi_reference.py path/to/mirp/test/ibsi_1_test.py
"""
import json
import re
import sys
from pathlib import Path

STAT = dict(mean="Mean", var="Variance", skew="Skewness", kurt="Kurtosis", median="Median",
            min="Minimum", p10="10Percentile", p90="90Percentile", max="Maximum",
            iqr="InterquartileRange", range="Range", mad="MeanAbsoluteDeviation",
            rmad="RobustMeanAbsoluteDeviation", energy="Energy", rms="RootMeanSquared")
IH = dict(entropy="Entropy", uniformity="Uniformity")
MORPH = dict(volume="MeshVolume", vol_approx="VoxelVolume", area_mesh="SurfaceArea",
             av="SurfaceVolumeRatio", sphericity="Sphericity", diam="Maximum3DDiameter",
             pca_maj_axis="MajorAxisLength", pca_min_axis="MinorAxisLength",
             pca_least_axis="LeastAxisLength", pca_elongation="Elongation",
             pca_flatness="Flatness")
CM = dict(joint_max="MaximumProbability", joint_avg="JointAverage", joint_var="SumSquares",
          joint_entr="JointEntropy", diff_avg="DifferenceAverage", diff_var="DifferenceVariance",
          diff_entr="DifferenceEntropy", sum_avg="SumAverage", sum_entr="SumEntropy",
          energy="JointEnergy", contrast="Contrast", inv_diff="Id", inv_diff_norm="Idn",
          inv_diff_mom="Idm", inv_diff_mom_norm="Idmn", inv_var="InverseVariance",
          corr="Correlation", auto_corr="Autocorrelation", clust_tend="ClusterTendency",
          clust_shade="ClusterShade", clust_prom="ClusterProminence", info_corr1="Imc1",
          info_corr2="Imc2")
RLM = dict(sre="ShortRunEmphasis", lre="LongRunEmphasis", lgre="LowGrayLevelRunEmphasis",
           hgre="HighGrayLevelRunEmphasis", srlge="ShortRunLowGrayLevelEmphasis",
           srhge="ShortRunHighGrayLevelEmphasis", lrlge="LongRunLowGrayLevelEmphasis",
           lrhge="LongRunHighGrayLevelEmphasis", glnu="GrayLevelNonUniformity",
           glnu_norm="GrayLevelNonUniformityNormalized", rlnu="RunLengthNonUniformity",
           rlnu_norm="RunLengthNonUniformityNormalized", r_perc="RunPercentage",
           gl_var="GrayLevelVariance", rl_var="RunVariance", rl_entr="RunEntropy")
SZM = dict(sze="SmallAreaEmphasis", lze="LargeAreaEmphasis", lgze="LowGrayLevelZoneEmphasis",
           hgze="HighGrayLevelZoneEmphasis", szlge="SmallAreaLowGrayLevelEmphasis",
           szhge="SmallAreaHighGrayLevelEmphasis", lzlge="LargeAreaLowGrayLevelEmphasis",
           lzhge="LargeAreaHighGrayLevelEmphasis", glnu="GrayLevelNonUniformity",
           glnu_norm="GrayLevelNonUniformityNormalized", zsnu="SizeZoneNonUniformity",
           zsnu_norm="SizeZoneNonUniformityNormalized", z_perc="ZonePercentage",
           gl_var="GrayLevelVariance", zs_var="ZoneVariance", zs_entr="ZoneEntropy")
NGT = dict(coarseness="Coarseness", contrast="Contrast", busyness="Busyness",
           complexity="Complexity", strength="Strength")
NGL = dict(lde="SmallDependenceEmphasis", hde="LargeDependenceEmphasis",
           lgce="LowGrayLevelEmphasis", hgce="HighGrayLevelEmphasis",
           ldlge="SmallDependenceLowGrayLevelEmphasis",
           ldhge="SmallDependenceHighGrayLevelEmphasis",
           hdlge="LargeDependenceLowGrayLevelEmphasis",
           hdhge="LargeDependenceHighGrayLevelEmphasis", glnu="GrayLevelNonUniformity",
           dcnu="DependenceNonUniformity", dcnu_norm="DependenceNonUniformityNormalized",
           gl_var="GrayLevelVariance", dc_var="DependenceVariance", dc_entr="DependenceEntropy")
# IBSI aggregation -> harness aggregation. PyRadiomics has no per-slice (2D) averaging.
AGG_DIR = {"3d_avg": "3d_avg", "3d_v_mrg": "3d_mrg", "2.5d_d_mrg": "2.5d_avg", "2.5d_v_mrg": "2.5d_mrg"}
AGG_ONE = {"3d": ("3d_avg", "3d_mrg"), "2.5d": ("2.5d_avg", "2.5d_mrg")}


def target(name):
    """-> (pyradiomics feature, tuple of aggregations or None for 'any') or None."""
    name = re.sub(r"_fb[sn]_[wn][\d.]+$", "", name)
    for pre, table, cls in (("stat_", STAT, "firstorder"), ("ih_", IH, "firstorder"),
                            ("morph_", MORPH, "shape")):
        if name.startswith(pre):
            f = table.get(name[len(pre):])
            return (f"{cls}_{f}", None) if f else None
    for pre, table, cls, mid in (("cm_", CM, "glcm", "_d1"), ("rlm_", RLM, "glrlm", "")):
        m = re.fullmatch(rf"{pre}(.+?){mid}_(3d_avg|3d_v_mrg|2\.5d_d_mrg|2\.5d_v_mrg)", name)
        if m:
            f = table.get(m[1])
            return (f"{cls}_{f}", (AGG_DIR[m[2]],)) if f else None
    for pre, table, cls, mid in (("szm_", SZM, "glszm", ""), ("ngt_", NGT, "ngtdm", ""),
                                 ("ngl_", NGL, "gldm", r"_d1_a0\.0")):
        m = re.fullmatch(rf"{pre}(.+?){mid}_(3d|2\.5d)", name)
        if m:
            f = table.get(m[1])
            return (f"{cls}_{f}", AGG_ONE[m[2]]) if f else None
    return None


def main(path):
    text = Path(path).read_text()
    parts = re.split(r"^def (test_ibsi_1_\w+)", text, flags=re.M)
    out, total = {}, {}
    for fn, body in zip(parts[1::2], parts[2::2]):
        cfg = "digital" if "phantom" in fn else fn[-1].upper()
        rows = re.findall(r'^\s*assert within_tolerance\(([^,]+), ([^,]+), data\["([^"]+)"\]\)',
                          body, flags=re.M)
        total[cfg] = len(rows)
        aggs = ("3d_avg", "3d_mrg", "2.5d_avg", "2.5d_mrg")
        aggs = aggs if cfg == "digital" else aggs[2:] if cfg in "AB" else aggs[:2]
        out[cfg] = {a: {} for a in aggs}
        for v, t, n in rows:
            hit = target(n)
            if hit:
                for a in hit[1] or aggs:
                    out[cfg][a][hit[0]] = dict(value=float(v), tol=float(t), ibsi=n)
    dest = Path(__file__).parent.parent / "validation/reference/ibsi_1_reference.json"
    dest.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    for c in out:
        print(c, {a: len(v) for a, v in out[c].items()}, "of", total[c], "IBSI values")


if __name__ == "__main__":
    main(sys.argv[1])
