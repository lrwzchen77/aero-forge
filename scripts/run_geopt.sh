#!/usr/bin/env bash
# Main baseline run on C550: GeoPT-8L fine-tune on 11 super_scarce train runs.
set -e
source "$(dirname "$0")/env.sh"
mkdir -p /data/aero_work/runs
cd /data/aero_work
TRAIN="run_39,run_49,run_85,run_115,run_186,run_220,run_277,run_357,run_412,run_455,run_477"
VAL="run_4,run_22,run_56,run_109"
TEST="run_11,run_12,run_19,run_20"
python train_geopt.py \
  --train-runs "$TRAIN" --val-runs "$VAL" --test-runs "$TEST" \
  --epochs 200 --train-points 16000 --eval-points 70000 \
  --lr 1e-3 --weight-decay 1e-5 --seed 0 \
  --finetune /data/aero_work/repo/GeoPT/checkpoints/GeoPT_8layers.pt \
  --eval-every 25 --save-dir runs/geopt8l_e200
