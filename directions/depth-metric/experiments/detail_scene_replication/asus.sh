#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export PYTHONPATH=/home/shenc/tta_depth_adaptive/runtime_junction_cv:/home/data/users/shenc/zhangyc/tta_pilot/.venv/lib/python3.10/site-packages
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
exec /home/shenc/tta_geometry_specificity_asus/runtime/bin/python -B infer.py "$@"
