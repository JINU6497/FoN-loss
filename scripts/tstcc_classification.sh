#!/usr/bin/env bash
# TS-TCC on a UCR or UEA dataset: converts the dataset once, then runs self-supervised training followed by
# linear evaluation for the baseline and for FoN loss.
# usage: bash scripts/tstcc_classification.sh {UCR|UEA} DATASET [C=3]
source "$(dirname "$0")/_common.sh"
need_args $# 2 "$0 {UCR|UEA} DATASET [C]"
ARCHIVE=$1; DATA=$2; C=${3:-3}
cd "$ROOT/TS-TCC"
if [[ ! -f "data/$ARCHIVE/$DATA/train.pt" ]]; then $PY "data_preprocessing/$ARCHIVE/preprocess.py" "$DATA"; fi
run_tstcc() {  # $1 = run name, remaining = clustering arguments
  local NAME=$1; shift
  for STAGE in self_supervised train_linear; do
    CUDA_VISIBLE_DEVICES=$GPU $PY main.py --selected_dataset "$ARCHIVE" --dataset_name "$DATA" --seed "$SEED" \
      --validation "$VALIDATION" --experiment_description "$ARCHIVE" --run_description "$NAME" \
      --logs_save_dir "$OUT/tstcc/logs" --results_dir "$OUT/tstcc/$ARCHIVE/$NAME" "$@" --training_mode $STAGE $EXTRA
  done
}
if run_base; then run_tstcc "${DATA}_base" --clustering 0 $FON_ARGS; fi
if run_fon;  then run_tstcc "${DATA}_fon_C$C" --clustering 1 --num_cluster "$C" $FON_ARGS; fi
