#!/usr/bin/env bash
# TS2Vec on a UCR or UEA dataset: baseline and FoN loss with C clusters.
# usage: bash scripts/ts2vec_classification.sh {UCR|UEA} DATASET [C=3]
source "$(dirname "$0")/_common.sh"
need_args $# 2 "$0 {UCR|UEA} DATASET [C]"
ARCHIVE=$1; DATA=$2; C=${3:-3}
cd "$ROOT/ts2vec"
COMMON="--dataset $DATA --loader $ARCHIVE --gpu $GPU --seed $SEED --batch-size 16 --lr 0.001 --validation $VALIDATION"
if run_base; then $PY train.py $COMMON $EXTRA --clustering 0 --save_path "$OUT/ts2vec/$ARCHIVE/${DATA}_base"; fi
if run_fon;  then $PY train.py $COMMON $EXTRA --clustering 1 --num_cluster "$C" $FON_ARGS --save_path "$OUT/ts2vec/$ARCHIVE/${DATA}_fon_C$C"; fi
