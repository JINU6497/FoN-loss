#!/usr/bin/env bash
# TimesURL multivariate forecasting: baseline and FoN loss (the paper uses seed 2025 for TimesURL forecasting).
# usage: bash scripts/timesurl_forecasting.sh DATASET [C=3]
SEED="${SEED:-2025}"
source "$(dirname "$0")/_common.sh"
need_args $# 1 "$0 DATASET [C]"
DATA=$1; C=${2:-3}
cd "$ROOT/TimesURL/src"
COMMON="--task forecasting --dataset $DATA --loader forecast_csv --max-train-length 201 --gpu $GPU --seed $SEED --eval --batch-size 16 --lr 0.0001 --lmd 1 --validation $VALIDATION"
if run_base; then $PY train.py $COMMON $EXTRA --clustering 0 --num_cluster 0 $FON_ARGS --save_path "$OUT/timesurl/forecast/${DATA}_base"; fi
if run_fon;  then $PY train.py $COMMON $EXTRA --clustering 1 --num_cluster "$C" $FON_ARGS --save_path "$OUT/timesurl/forecast/${DATA}_fon_C$C"; fi
