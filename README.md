# radiomics-cuda

PyRadiomics' original features on the CPU or an NVIDIA GPU, with voxel-based feature maps computed
in parallel. [How the maps work](docs/feature-maps.md).

| Backend | Status |
|---|---|
| `cpu` | Matches PyRadiomics on every check run so far |
| `cuda` | Commit `e300d4e` matched PyRadiomics on a V100 (quick check) and an A100 (standard tier). Later kernel changes have only been checked in emulation so far |
| `emulated` | The GPU source run on the CPU. For testing only |

```python
import radiomics_cuda as rc
s = dict(binWidth=25, kernelRadius=1, maskedKernel=True)
maps = rc.extract_feature_maps(image, mask, spacing, s)   # arrays are (z, y, x)
values = rc.extract_features(image, mask, spacing, s | {"classes": ("glcm", "shape")})
```

`device="cpu" | "cuda" | "emulated"` or `$RADIOMICS_CUDA_DEVICE` selects the backend. The default is the
GPU when there is one. The library is compiled on first use (g++ with OpenMP; nvcc for the GPU).

## Testing on a GPU machine

Needs an NVIDIA driver, the CUDA toolkit (`nvcc`), g++, git and Python 3.10+.

```
git clone https://github.com/iamrjgs/radiomics-cuda && cd radiomics-cuda
pip install numpy scipy
python3 scripts/gpu_report.py            # add --quick for a first check of build and correctness
```

It builds everything, compares the GPU with the CPU backend and with PyRadiomics, measures speed, and
writes **one file**, `gpu_report_*.zip`, for troubleshooting. Crashes and hangs are recorded and do not
stop it. For the next round: `git pull`, then run it again. `--only large tuning` runs selected stages.

Not supported yet: `weightingNorm` for maps; image filters, resampling and file reading.

## Requirements being checked

| Output | Must match PyRadiomics within |
|---|---|
| Feature values | 1e-4 |
| Feature maps | 1e-2 at every voxel |

The error is relative when the reference is above 1 in magnitude and absolute below that. A missing,
extra, NaN or infinite value fails unless PyRadiomics gives the same. The rules are in
`validation/compare.py`. Both libraries receive identical preprocessed arrays, so any disagreement
comes from the features.

## Quick start

Needs git, g++, Python 3.10+, numpy, scipy and pytest.

```
python scripts/setup_deps.py                          # PyRadiomics + IBSI images, into .deps/
python -m pytest                                      # all tests + smoke tier
python -m validation.run --tier smoke --jobs 4        # report in reports/latest/report.md
```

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
  harness reports the same statistic. Settings follow table E3 of the IBSI 1 supplement. **The MR
  files are divided by 1000 first**: the table's bin size of 0.05 assumes fat-normalised intensities,
  while the files hold integers with fat near 1000. This factor is inferred (`SARCOMA_PRE`).
- **MCC differs by up to 2.4e-5** on large ROIs. PyRadiomics adds a small constant to a denominator
  that can be almost as small; radiomics-cuda returns the exact value.
- **Not covered:** features PyRadiomics marks deprecated, IBSI features it lacks, and IBSI's per-slice
  2D averages, which it cannot compute.
- **1e-4 is lenient for tiny values** such as NGTDM Coarseness. `agreement.csv` has a purely relative
  error in the `rel` column.
- Without SimpleITK, `validation/sitk_shim.py` stands in as an array container. This setup reproduces
  PyRadiomics' own published baselines.

## Sources

- PyRadiomics, pinned commit `8ed57938` (BSD-3-Clause), fetched, not included.
- Images: github.com/theibsi/data_sets, fetched, not included. The lung CT is CC BY-NC 3.0.
- Marching cubes table: copied from PyRadiomics, license in `native/shape_tables.h`.
- IBSI values: transcribed from the MIRP test suite by `scripts/build_ibsi_reference.py`.
