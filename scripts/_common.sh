#!/usr/bin/env bash
# Shared settings for the run scripts. Override any of them from the environment, e.g.
#   GPU=1 SEED=0 MODE=fon bash scripts/ts2vec_classification.sh UCR GunPoint 3
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON:-python}"          # Python interpreter
GPU="${GPU:-0}"                 # GPU index
SEED="${SEED:-42}"              # random seed
MODE="${MODE:-both}"            # both | base | fon  (baseline, FoN loss, or both)
VALIDATION="${VALIDATION:-0}"   # 1: hold out a validation split and report validation scores (used to select C)
OUT="${OUT:-$ROOT/outputs}"     # root folder of all result files
EXTRA="${EXTRA:-}"              # extra arguments passed to every training command, e.g. EXTRA="--iters 50"
FON_ARGS="--cluster_method kmeans --distance_metric euclidean --weighting_method original"

run_base() { [[ "$MODE" == "both" || "$MODE" == "base" ]]; }
run_fon()  { [[ "$MODE" == "both" || "$MODE" == "fon"  ]]; }
need_args() { if [[ $1 -lt $2 ]]; then echo "usage: $3" >&2; exit 1; fi; }
