#!/usr/bin/env bash
# CoST multivariate forecasting: baseline and FoN loss.
# usage: bash scripts/cost_forecasting.sh DATASET [C=3]
source "$(dirname "$0")/_common.sh"
need_args $# 1 "$0 DATASET [C]"
DATA=$1; C=${2:-3}
cd "$ROOT/CoST"
COMMON="--archive forecast_csv --dataset $DATA --gpu $GPU --seed $SEED --batch-size 16 --lr 0.001 --max-train-length 201 --validation $VALIDATION"
if run_base; then $PY train.py $COMMON $EXTRA --clustering 0 --num_cluster 0 $FON_ARGS --save_path "$OUT/cost/${DATA}_base"; fi
if run_fon;  then $PY train.py $COMMON $EXTRA --clustering 1 --num_cluster "$C" $FON_ARGS --save_path "$OUT/cost/${DATA}_fon_C$C"; fi
