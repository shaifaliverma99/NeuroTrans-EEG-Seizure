#!/usr/bin/env bash
# Waits for the main-grid analysis to finish (all 75 checkpoints exist), then runs the Grad-CAM++ / rollout lesion analysis on ALL checkpoints.
cd "$(dirname "$0")"
true
.venv/bin/python -I dr_pipeline/rqc_gradcam.py --runs runs --data data --out analysis_rqc --B 5000 > logs/post_rqc.log 2>&1
echo "rqc exit=$? at $(date +%T)" >> logs/post_rqc.log
