#!/usr/bin/env bash
# Stage 1 of DSCAOF_PLAN.md: validation-only LR tuning, seed 0, 4 LRs x 9 arms, 4 parallel jobs.
cd "$(dirname "$0")"; mkdir -p logs
{ for lr in 3e-5 1e-4 3e-4 1e-3; do
  for arm in "resnet50 ce" "swinv2_tiny ce" "convnextv2_tiny ce" "fastvit_sa12 ce" "dscaof-concat ce" "dscaof-cross ce" "dscaof-cross focal" "dscaof-cross focal_coral" "dscaof-cross focal_qwk"; do
    set -- $arm; echo "--model $1 --loss $2 --lr $lr"; done; done; } | \
  xargs -P 4 -I{} sh -c '.venv/bin/python -u dr_pipeline/train_dscaof.py data {} --variant crop --seed 0 --tune_only > "logs/dtune_$(echo {} | tr -d " -").log" 2>&1'
echo "$(date +%T) dscaof tuning finished" >> logs/dscaof.log
