#!/usr/bin/env bash
# Sensitivity analysis (EXPLORATORY, validation only): for cells whose selected LR is on the grid edge, try one step beyond
# (1e-3 -> 3e-3, 1e-4 -> 3e-5). Does NOT change selected_lr.json and the main grid is NOT re-run.
cd "$(dirname "$0")"; mkdir -p logs
.venv/bin/python - <<'PY' > logs/ext_cells.txt
import json; s = json.load(open("selected_lr.json"))
for m, d in s.items():
    for v, lr in d.items():
        if abs(lr - 1e-3) < 1e-12: print(m, v, "3e-3")
        if abs(lr - 1e-4) < 1e-12: print(m, v, "3e-5")
PY
while read m v lr; do
  .venv/bin/python dr_pipeline/train.py data --model $m --variant $v --lr $lr --seed 0 --tune_only > "logs/tune_ext_${m}_${v}_${lr}.log" 2>&1
done < logs/ext_cells.txt
echo finished >> logs/ext_cells.txt
