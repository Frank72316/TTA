#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 MKL_NUM_THREADS=8 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
export PYTHONPATH=/home/shenc/tta_depth_adaptive/runtime_junction_cv:/home/data/users/shenc/zhangyc/tta_pilot/.venv/lib/python3.10/site-packages
export HPS_CODE=/home/shenc/tta_prompt_flip/P2/geometry_specificity
PY=/home/shenc/tta_geometry_specificity_asus/runtime/bin/python
# CPU is the default; explicitly bind a free GPU by UUID to opt in.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-}"
case "$1" in
  analyze) "$PY" analyze.py ;;
  verify) "$PY" verify.py ;;
  illustrate) "$PY" illustrate_order.py ;;
  *) "$PY" run.py "$1" ;;
esac
