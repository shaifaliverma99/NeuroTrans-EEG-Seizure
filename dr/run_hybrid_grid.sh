#!/usr/bin/env bash
# EXPLORATORY (not in PREREG.md): the hybrid model, same protocol as the main grid: 5 variants x seeds 0-4, LR from selected_lr.json (tuned on val only).
cd "$(dirname "$0")"; mkdir -p logs
m=hybrid_mnv3_tf
for s in ${SEEDS:-0 1 2 3 4}; do for v in raw crop clahe ben clahe_ben; do
  lr=$(.venv/bin/python -c "import json;print(json.load(open('selected_lr.json'))['$m']['$v'])")
  echo "$(date +%T) seed=$s $m $v lr=$lr" >> logs/hybrid_grid.log
  .venv/bin/python -u dr_pipeline/train.py data --model $m --variant $v --lr $lr --seed $s > "logs/run_${m}_${v}_s${s}.log" 2>&1 || echo "FAILED $m $v s$s" >> logs/hybrid_grid.log
done; done
echo "$(date +%T) hybrid grid finished" >> logs/hybrid_grid.log
