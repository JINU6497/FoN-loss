#!/usr/bin/env bash
# Validation-based selection of the number of clusters C (Algorithm 1 of the paper) for TS2Vec classification.
# Trains one FoN model per candidate C with a validation split held out from the training set and prints the
# validation scores. Re-run the chosen C with VALIDATION=0 to obtain the test score.
# usage: bash scripts/select_cluster_number.sh {UCR|UEA} DATASET [C_MIN=3] [C_MAX=10]
source "$(dirname "$0")/_common.sh"
need_args $# 2 "$0 {UCR|UEA} DATASET [C_MIN] [C_MAX]"
ARCHIVE=$1; DATA=$2; CMIN=${3:-3}; CMAX=${4:-10}
for C in $(seq "$CMIN" "$CMAX"); do
  VALIDATION=1 MODE=fon OUT="$OUT/select_C" bash "$ROOT/scripts/ts2vec_classification.sh" "$ARCHIVE" "$DATA" "$C"
done
echo "Validation results are under $OUT/select_C/ts2vec/$ARCHIVE/ (one folder per C)."
