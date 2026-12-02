#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=/home/shenc/tta_depth_adaptive/runtime_junction_cv:/home/data/users/shenc/zhangyc/tta_pilot/.venv/lib/python3.10/site-packages
exec /home/shenc/tta_geometry_specificity_asus/runtime/bin/python -B run.py "$@"
