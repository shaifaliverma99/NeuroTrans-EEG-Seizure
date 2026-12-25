#!/usr/bin/env bash
# EXPLORATORY sensitivity: ViT-S on RAW (the reference variant) re-run at LR 3e-5 (one step beyond the pre-registered grid; val QWK was higher in tuning), seeds 0-4.
# Outputs go to runs_sens_vitraw/ so the main results are untouched.
cd "$(dirname "$0")"
for s in 0 1 2 3 4; do .venv/bin/python -u dr_pipeline/train.py data --model vit_small_patch16_224 --variant raw --lr 3e-5 --seed $s --outdir runs_sens_vitraw > logs/sens_vitraw_s$s.log 2>&1; done
echo finished >> logs/sens_vitraw_done.txt
