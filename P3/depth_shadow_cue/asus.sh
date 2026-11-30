#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH=/home/data/users/shenc/zhangyc/tta_pilot/.venv/lib/python3.10/site-packages
PY=/home/shenc/tta_geometry_specificity_asus/runtime/bin/python
case "${1:?freeze, predict, or analyze}" in
  freeze) CUDA_VISIBLE_DEVICES="" "$PY" experiment.py freeze ;;
  predict)
    card=$(nvidia-smi --query-gpu=uuid,name,memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F', ' '/RTX 4090/ && $3<100 && $4==0 && !found {print $1; found=1}')
    test -n "$card"
    CUDA_VISIBLE_DEVICES="$card" "$PY" experiment.py predict ;;
  analyze) CUDA_VISIBLE_DEVICES="" "$PY" analyze.py ;;
  *) exit 2 ;;
esac
