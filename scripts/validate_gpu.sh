#!/bin/sh
# First thing to run on a machine with an NVIDIA GPU, a C compiler and the CUDA toolkit.
# Stops at the first problem. Reports go to reports/gpu_*.
set -e
cd "$(dirname "$0")/.."
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
[ -d .deps/pyradiomics_build ] || python3 scripts/setup_deps.py
export PYTHONPATH=src
python3 -W ignore -m radiomics_cuda._native cpu cuda
python3 -m pytest -q tests/test_library.py tests/test_harness.py tests/test_reference.py
export RADIOMICS_CUDA_DEVICE=cuda
python3 -m validation.run --tier smoke --out reports/gpu_smoke
python3 -m validation.run --tier standard --out reports/gpu_standard
python3 scripts/benchmark_maps.py cpu cuda
echo "All checks passed. Next: python3 -m validation.run --tier full --map-voxels 500"
