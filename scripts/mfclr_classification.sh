#!/usr/bin/env bash
# MF-CLR on a UCR or UEA dataset: baseline and FoN loss.
# usage: bash scripts/mfclr_classification.sh {UCR|UEA} DATASET [C=3]
source "$(dirname "$0")/_common.sh"
need_args $# 2 "$0 {UCR|UEA} DATASET [C]"
ARCHIVE=$1; DATA=$2; C=${3:-3}
cd "$ROOT/MF-CLR"
COMMON="--is_training True --main_dataset $ARCHIVE --dataset $DATA --method MF-CLR --batch_size 16 --lr 0.001 --epochs 100 --enc_len 128 --use_gpu True --gpu $GPU --seed $SEED --validation $VALIDATION"
if run_base; then $PY -u EXP_CLSF_PUBLIC_DATASETS.py $COMMON $EXTRA --clustering 0 $FON_ARGS --results_save_dir "$OUT/mfclr/$ARCHIVE/${DATA}_base"; fi
if run_fon;  then $PY -u EXP_CLSF_PUBLIC_DATASETS.py $COMMON $EXTRA --clustering 1 --num_cluster "$C" $FON_ARGS --results_save_dir "$OUT/mfclr/$ARCHIVE/${DATA}_fon_C$C"; fi
