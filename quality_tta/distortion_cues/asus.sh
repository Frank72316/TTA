#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export PYTHONPATH="/home/shenc/tta_quality_iqa/pkg:/home/data/users/shenc/zhangyc/tta_pilot/.venv/lib/python3.10/site-packages"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
PY=/home/shenc/tta_geometry_specificity_asus/runtime/bin/python
case "$1" in
  score)
    model=$2
    dataset=$3
    workers=$4
    for ((i=0;i<workers;i++)); do
        "$PY" -B medium.py score --model "$model" --dataset "$dataset" --shard "$i" --workers "$workers" &
        pids[i]=$!
    done
    status=0
    for pid in "${pids[@]}"; do wait "$pid" || status=1; done
    exit "$status" ;;
  export) "$PY" -B medium.py export ;;
  check) "$PY" -B intervention.py ;;
  analyze) "$PY" -B analyze.py ;;
  *) echo "use: score <brisque|secondary> <kadid|tid> <workers>, export, check or analyze" >&2; exit 2 ;;
esac
