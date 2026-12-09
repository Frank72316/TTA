#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/runtime/wheels:/home/shenc/tta_depth_adaptive/runtime_junction_cv:/home/data/users/shenc/zhangyc/tta_pilot/.venv/lib/python3.10/site-packages"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
exec /home/shenc/tta_geometry_specificity_asus/runtime/bin/python -B "$@"
