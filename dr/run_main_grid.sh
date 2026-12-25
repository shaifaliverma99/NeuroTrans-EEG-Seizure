#!/usr/bin/env bash
# Stage 2: main grid = 3 models x 5 preprocessing variants x SEEDS (default 0 1 2), 15 epochs, LR from selected_lr.json.
# Per run: per-epoch curves, best-val-QWK checkpoint (*_best.pt), APTOS test logits, zero-shot IDRiD logits -> runs/.
# Resumable (finished runs are skipped). Seeds are the OUTER loop so an interrupted grid still has balanced coverage.
# DO NOT start before PREREG.md is archived (OSF/Zenodo): this stage evaluates the APTOS test split and IDRiD.
# Usage: bash run_main_grid.sh            (seeds 0 1 2)   |   SEEDS="0 1 2 3 4" bash run_main_grid.sh
cd "$(dirname "$0")"; mkdir -p logs
MODELS="mobilenetv3_large_100 resnet50 vit_small_patch16_224"; VARIANTS="raw crop clahe ben clahe_ben"; SEEDS=${SEEDS:-"0 1 2"}
for m in $MODELS; do
  .venv/bin/python - "$m" <<'PY' || { echo "No tuning results for $m: run 'bash run_tuning.sh $m' first (same tuning budget for every model)."; exit 1; }
import json, sys; d = json.load(open("selected_lr.json")); assert sys.argv[1] in d and len(d[sys.argv[1]]) == 5
PY
done
for s in $SEEDS; do for m in $MODELS; do for v in $VARIANTS; do
  lr=$(.venv/bin/python -c "import json;print(json.load(open('selected_lr.json'))['$m']['$v'])")
  echo "$(date +%T) seed=$s $m $v lr=$lr" >> logs/main_grid.log
  .venv/bin/python -u dr_pipeline/train.py data --model $m --variant $v --lr $lr --seed $s > "logs/run_${m}_${v}_s${s}.log" 2>&1 || echo "FAILED $m $v s$s" >> logs/main_grid.log
done; done; done
echo "$(date +%T) grid finished; $(ls runs/*.json 2>/dev/null | wc -l) result files" >> logs/main_grid.log
