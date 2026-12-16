#!/usr/bin/env bash
# Quick check of the installation: TS2Vec baseline and FoN loss (C=3) on the small UCR dataset GunPoint,
# then TS2Vec on ETTh1 forecasting. Requires datasets/UCR/GunPoint and datasets/ETTh1.csv.
source "$(dirname "$0")/_common.sh"
bash "$ROOT/scripts/ts2vec_classification.sh" UCR GunPoint 3
bash "$ROOT/scripts/ts2vec_forecasting.sh" ETTh1 3
echo "Done. Result CSV files are under $OUT/ts2vec/."
