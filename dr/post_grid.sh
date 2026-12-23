#!/usr/bin/env bash
# Waits for run_main_grid.sh to write its "grid finished" line, then runs the full pre-registered analysis (B=2000).
cd "$(dirname "$0")"
until grep -q "grid finished" logs/main_grid.log 2>/dev/null; do sleep 30; done
.venv/bin/python -I dr_pipeline/analyze_main_grid.py --runs runs --out analysis --B 2000 --expect 75 > logs/post_grid.log 2>&1
echo "analysis exit=$? at $(date +%T)" >> logs/post_grid.log
