# radiomics-cuda

A planned GPU radiomics library that reproduces PyRadiomics' original features, with voxel-based
feature maps computed in parallel.

**Status: validation harness only.** `src/radiomics_cuda` is a placeholder that returns zeros.

## Requirements being checked

| Output | Must match PyRadiomics within |
|---|---|
| Feature values | 1e-4 |
| Feature maps | 1e-2 at every voxel |

The error is relative when the reference is above 1 in magnitude and absolute below that. A missing,
extra, NaN or infinite value fails unless PyRadiomics gives the same. The rules are in
`validation/compare.py`.

## Quick start

Needs git, a C compiler, Python 3.10+, numpy, scipy and pytest.

```
python scripts/setup_deps.py                          # PyRadiomics + IBSI images, into .deps/
python -m pytest                                      # harness self-tests + smoke tier
python -m validation.run --tier smoke --jobs 4        # report in reports/latest/report.md
```

## Plugging in the real library

1. Replace the two function bodies in `src/radiomics_cuda/__init__.py`. Their docstrings are the contract.
2. Set `IS_PLACEHOLDER = False`.

Until then, results are labelled PLACEHOLDER, pytest reports xfail, and the runner exits with 2.
Both libraries receive identical preprocessed arrays, so any disagreement comes from the features.

## What is compared

| Suite | Images | Checks |
|---|---|---|
| `ibsi` | digital phantom, lung CT, 51 sarcoma patients (CT, PET, MR) | Both libraries against published IBSI values (phases 1 and 2); against each other; ICC(2,1) for phase 3 |
| `nonibsi` | the same + 7 synthetic edge cases | 15 other settings: bin width/count, 2D, distances, weighting, asymmetric GLCM, ... |
| `maps` | the same + 7 synthetic edge cases | kernel radius 1, 2, 3, masked and unmasked, + 2D and fixed bin count |

| Tier | Sarcoma patients | Voxels checked per map |
|---|---|---|
| `smoke` | 1 | 32 |
| `standard` | 5 | 500 |
| `full` | 51 | all |

Samples are random but fixed, and include the extreme voxels of the ROI. Bins always come from the
full ROI. `--map-voxels N` overrides the number, e.g. all patients at 500 voxels.

**Saving GPU time:** `--reference-only` computes PyRadiomics' side without a GPU. Copy `.cache/` to the
GPU machine and it is reused.

## Things to know about the reference

- **Two PyRadiomics map bugs are worked around.** When some voxel has a direction without any valid
  pair, unmodified PyRadiomics sets GLCM MCC to 0 for the whole batch (by default the whole map) and
  JointAverage to NaN at that voxel. The reference uses the valid directions, as the other 91 maps do.
  It equals PyRadiomics with `voxelBatch=1`. radiomics-cuda should do the same.
- **Kurtosis** follows PyRadiomics; 3 is subtracted only when comparing with IBSI.
- **Two known deviations from IBSI**, both on the phantom: minor and least axis length. See
  `validation/reference/pyradiomics_known_deviations.json`.
- **IBSI settings use IBSI gray levels**, passed to both libraries as `levels`, because PyRadiomics
  starts fixed-width bins at a different value. The other suites use each library's own binning.
- **Phase 3 has no published feature values.** IBSI measured reproducibility between programs, so the
  harness reports the same statistic. Preprocessing follows the IBSI 2 manual, table 6.4. That table
  gives no discretisation; **32 bins is an assumption** (`SARCOMA_PRE` in `validation/cases.py`).
- **Not covered:** features PyRadiomics marks deprecated, IBSI features it lacks, and IBSI's per-slice
  2D averages, which it cannot compute.
- **1e-4 is lenient for tiny values** such as NGTDM Coarseness. `agreement.csv` has a purely relative
  error in the `rel` column.
- Without SimpleITK, `validation/sitk_shim.py` stands in as an array container. This setup reproduces
  PyRadiomics' own published baselines.

## Sources

- PyRadiomics, pinned commit `8ed57938` (BSD-3-Clause), fetched, not included.
- Images: github.com/theibsi/data_sets, fetched, not included. The lung CT is CC BY-NC 3.0.
- IBSI values: transcribed from the MIRP test suite by `scripts/build_ibsi_reference.py`.
