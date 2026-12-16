#!/usr/bin/env bash
# TimesURL on a UCR or UEA dataset: baseline and FoN loss.
# usage: bash scripts/timesurl_classification.sh {UCR|UEA} DATASET [C=3]
source "$(dirname "$0")/_common.sh"
need_args $# 2 "$0 {UCR|UEA} DATASET [C]"
ARCHIVE=$1; DATA=$2; C=${3:-3}
cd "$ROOT/TimesURL/src"
COMMON="--task classification --dataset $DATA --loader $ARCHIVE --gpu $GPU --seed $SEED --eval --batch-size 16 --lr 0.0001 --lmd 1 --validation $VALIDATION"
if run_base; then $PY train.py $COMMON $EXTRA --clustering 0 --num_cluster 0 $FON_ARGS --save_path "$OUT/timesurl/$ARCHIVE/${DATA}_base"; fi
if run_fon;  then $PY train.py $COMMON $EXTRA --clustering 1 --num_cluster "$C" $FON_ARGS --save_path "$OUT/timesurl/$ARCHIVE/${DATA}_fon_C$C"; fi
