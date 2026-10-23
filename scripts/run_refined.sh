#!/bin/bash
# Evaluate the three models of a system for the training seeds in SEEDS on its test set into outputs/refined/, then
# write its RESULTS.md. Checkpoints come from runs/refined/ when the system's folder trained them, else from its
# checkpoints/; RETRAIN=1 trains the models in MODELS into runs/refined/ first (a run with a checkpoint is not trained
# again). Python from PY (default python), the data from DATA (default the system's data/, which its
# gen_data/make_data.sh writes). Each system's scripts/run_refined.sh calls this script.
#
# usage: bash scripts/run_refined.sh SYSTEM_FOLDER   (pendulum, double_pendulum, advection_diffusion, real_double_pendulum)
set -euo pipefail
cd "${1:?usage: bash scripts/run_refined.sh SYSTEM_FOLDER}"
ROOT=$PWD
PY=${PY:-python}
DATA=${DATA:-$ROOT/data}
MODELS=${MODELS:-meta_hybrid_vae hybrid_vae aphynity}
SEEDS=${SEEDS:-42 1000 1111}
RETRAIN=${RETRAIN:-0}
OUT=$ROOT/outputs/refined
RUNS=$ROOT/runs/refined
for f in "$DATA/data_train.pt" "$DATA/data_valid.pt" "$DATA/data_test.pt"; do
  [ -f "$f" ] || { echo "missing $f: run bash gen_data/make_data.sh, or set DATA"; exit 1; }
done
mkdir -p "$OUT" "$RUNS"

# pick RUN_CKPT SHIPPED: a checkpoint this folder trained itself if there is one, else the shipped one
pick() { if [ -f "$1" ]; then echo "$1"; else echo "$ROOT/checkpoints/$2"; fi; }

for m in $MODELS; do
  for s in $SEEDS; do
    run=${m}_s$s
    if [ "$RETRAIN" = 1 ] && [ ! -f "$RUNS/$run/model.pt" ]; then
      echo "training $run"
      $PY -u train.py --model "$m" --seed "$s" --data-dir "$DATA" --out "$RUNS/$run" > "$RUNS/$run.out" 2>&1
    fi
    $PY -u evaluate.py --model "$m" --seed "$s" --ckpt "$(pick "$RUNS/$run/model.pt" "$run.pt")" \
      --data "$DATA/data_test.pt" --out "$OUT/$run"
  done
done

$PY scripts/make_tables.py
