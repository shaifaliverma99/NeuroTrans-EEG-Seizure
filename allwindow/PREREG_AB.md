# Pre-registration: all-window study, steps A (post-processing) and B (temporal stage) — offline

Written 2026-12-08, before any step-A/B result was computed. What had been looked at beforehand: the file layout of
`preds.npz`/`fold.json`, and `check_baseline.py` (reproduces stored event counts and AUPRC exactly on all 72 folds =
24 patients × 3 seeds). No candidate method has been scored.

## Question
On the all-window test data (every window of every recording, 4-s windows, ~0.4% seizure share), does (A) tuning the
post-processing of the existing window probabilities, and (B) adding a causal temporal second stage on top of them,
improve event-level detection compared with the fixed post-processing the study already uses?

## Data
`results_nt_lite/final_B/lopo/nt_lite/seed{0,1,2}/<patient>/preds.npz` (NT-Lite window probabilities from the existing
leave-one-patient-out runs). 24 patients, 3 seeds. Seizure intervals are reconstructed from the window labels
(validated against stored counts). Unit of replication = patient; seeds are averaged within patient first.
chb01/chb21 are the same person: they are never used to tune or train for each other.

## Systems compared
* **Baseline** — the study's existing setting: causal moving mean k=3, min. 2 consecutive windows, validation-chosen
  threshold stored in `fold.json`.
* **A** — for each held-out patient, choose (smoother, min-consecutive, threshold) from a fixed grid using only the
  *other* patients' predictions of the same seed, then apply it to the held-out patient.
  Grid: smoother ∈ {mean k=1,3,5,9,15; median k=3,5,9; EMA α=0.5,0.3,0.15}; min-consecutive ∈ {1,2,3,5};
  threshold ∈ {0.10,0.15,…,0.90}. Selection objective: pooled event-F1 (TP = detected seizures, FN = missed,
  FP = false alarms, counts summed over the tuning patients); tie-break fewer false alarms.
* **B** — a causal second stage that maps the recent history of first-stage probabilities to a new score, then the
  same A procedure on the new score. Features (all causal, per recording): logit(p) at lags 0,1,2,3,4,6,8,12,16
  windows; rolling mean, max over 3, 9, 30 windows; rolling std over 9; current logit minus rolling-30 mean.
  Primary model: L2 logistic regression (standardised features, balanced class weight).
  Secondary model: histogram gradient boosting (depth 3, 100 iterations).
  Cross-fitting: patients are split into 6 groups (chb01 and chb21 in the same group); each patient's second-stage score
  comes from a model fitted on the other 5 groups only.

## Endpoints
* **Primary:** per-patient event-F1 (from detected / missed / false-alarm counts), 24 patients.
  Contrast 1: A − Baseline. Contrast 2: B(logistic) − A.
* **Secondary:** per-patient AUPRC of the final score (threshold-free), event sensitivity, false alarms per hour,
  mean detection latency, and false alarms per hour at the patients' pooled sensitivity.
  B(gradient boosting) − A. Per-patient breakdown and the six previously hardest patients (incl. chb12, chb13).

## Decision rules
* Paired two-sided Wilcoxon signed-rank test over the 24 patients and a 95% percentile bootstrap interval of the mean
  paired difference (10,000 resamples, seed 12345).
* A (or B) is called an improvement only if p < 0.025 (Bonferroni for the two primary contrasts) **and** the bootstrap
  interval excludes zero **and** the mean difference is positive. Anything else is reported as "no demonstrated gain".
* Secondary results are descriptive; no correction is applied and none is claimed.
* All results are reported, including negative ones. No grid value, feature or rule is changed after seeing results.
  A deviation, if one is unavoidable, is dated in a deviation log at the end of this file.

## Known limitations (stated in advance)
1. The first-stage predictions of patient j came from a model trained on all other patients, including the held-out
   patient i. Using them to pick three post-processing settings (A) or to fit a small second stage (B) therefore leaks
   a little patient-i label information indirectly. It is mild, but not zero, and a full re-run would remove it.
2. B's second stage is trained on 20 patients (cross-fitting), fewer than A's 23, which is conservative for B.
3. Seizure intervals are reconstructed from window labels (±2 s); event scoring was validated against stored counts.
4. B only sees the first-stage probability, not the raw signal. A longer-context *network* (stacked windows or a
   sequence model over embeddings) needs the window cache and a GPU and is not part of this offline step.
5. One model family (NT-Lite), one dataset, 24 patients; patient-to-patient variance is large.

## Deviation log
- 2026-12-08 (before results): the secondary item "false alarms per hour at the patients' pooled sensitivity" was not
  implemented as written; pooled event sensitivity and pooled false alarms/hour (counts summed over patients and seeds)
  are reported instead. No other change.
