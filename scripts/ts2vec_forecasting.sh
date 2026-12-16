#!/usr/bin/env bash
# TS2Vec multivariate forecasting (ETTh1, ETTh2, ETTm1, WTH, exchange_rate): baseline and FoN loss.
# usage: bash scripts/ts2vec_forecasting.sh DATASET [C=3]
source "$(dirname "$0")/_common.sh"
need_args $# 1 "$0 DATASET [C]"
DATA=$1; C=${2:-3}
cd "$ROOT/ts2vec"
COMMON="--dataset $DATA --loader forecast_csv --max-train-length 201 --gpu $GPU --seed $SEED --batch-size 16 --lr 0.001 --validation $VALIDATION"
if run_base; then $PY train.py $COMMON $EXTRA --clustering 0 --save_path "$OUT/ts2vec/forecast/${DATA}_base"; fi
if run_fon;  then $PY train.py $COMMON $EXTRA --clustering 1 --num_cluster "$C" $FON_ARGS --save_path "$OUT/ts2vec/forecast/${DATA}_fon_C$C"; fi
