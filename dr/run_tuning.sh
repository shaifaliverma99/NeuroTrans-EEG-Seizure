#!/usr/bin/env bash
# Stage 1: LR tuning, APTOS train/val ONLY (--tune_only never loads the test split or IDRiD). Seed 0, 15 epochs.
# Resumable: finished cells are skipped by train.py. Usage: bash run_tuning.sh [MODEL ...]  (default: mobilenetv3_large_100)
cd "$(dirname "$0")"; mkdir -p logs
MODELS=${@:-mobilenetv3_large_100}
for m in $MODELS; do for v in raw crop clahe ben clahe_ben; do for lr in 1e-4 3e-4 1e-3; do
  .venv/bin/python dr_pipeline/train.py data --model $m --variant $v --lr $lr --seed 0 --tune_only 2>&1 | grep -v -i warn >> logs/tune_$m.log
done; done; done
