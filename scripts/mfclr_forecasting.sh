#!/usr/bin/env bash
# MF-CLR multivariate forecasting: baseline and FoN loss.
# usage: bash scripts/mfclr_forecasting.sh DATASET [C=3] [TARGET_FREQ=hourly]
#   TARGET_FREQ is the target-frequency option of MF-CLR (hourly for ETT and WTH, daily for exchange_rate).
source "$(dirname "$0")/_common.sh"
need_args $# 1 "$0 DATASET [C] [TARGET_FREQ]"
DATA=$1; C=${2:-3}; FREQ=${3:-hourly}
cd "$ROOT/MF-CLR"
COMMON="--is_training True --dataset $DATA --method MF-CLR --batch_size 16 --lr 0.001 --epochs 100 --enc_len 128 --ot_granu $FREQ --use_gpu True --device $GPU --seed $SEED --validation $VALIDATION"
if run_base; then $PY -u EXP_FCST_PUBLIC_DATASETS.py $COMMON $EXTRA --clustering 0 $FON_ARGS --results_save_dir "$OUT/mfclr/forecast/${DATA}_base"; fi
if run_fon;  then $PY -u EXP_FCST_PUBLIC_DATASETS.py $COMMON $EXTRA --clustering 1 --num_cluster "$C" $FON_ARGS --results_save_dir "$OUT/mfclr/forecast/${DATA}_fon_C$C"; fi
