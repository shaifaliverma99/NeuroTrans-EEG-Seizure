# Pre-specified plan: NT-Lite follow-up experiment (frozen before the first NT-Lite fold is trained)

Written 2026-12-03 and committed to git before any NT-Lite run. The commit timestamp documents the order. This is a timestamp
in the authors' own repository, not an external registry.

## 1. Why this experiment exists, and what it is not
The first study (`PREREG.md`) found no demonstrated gain of NeuroTrans-Net over a 1-D CNN. Post hoc ablations then showed that variants
without the adversarial head, or with the gate replaced by a plain mean of the experts, scored higher AUPRC than the full network
(+0.076 and +0.072, Holm p = 0.015 each). Those ablations were chosen after the main result was known.

**NT-Lite is therefore NOT independent confirmation.** Its design was informed by results on the same 23 CHB-MIT subjects. A positive result
here shows that the simplified network is competitive under the frozen protocol on these subjects; it does not show generalisation to other
patients or datasets, and it will not be described as such. The test subjects are reused, which is a stated limitation.

## 2. Model (fixed now)
`nt_lite` in `seizure/models/registry.py`: the NeuroTrans-Net experts (spatio-temporal Conformer, STFT, CWT, hand-crafted features),
**no adversarial head**, **no learned gate**, experts fused by a **plain mean** of the four expert embeddings. No other architectural change.

## 3. Hyper-parameter selection (validation only)
Three candidate training settings, all other settings as in `configs/b200.yaml`:
* A: lr 0.002, 30 epochs, patience 6, weight decay 0.01 (the setting of the first study)
* B: lr 0.001, 60 epochs, patience 10, weight decay 0.01
* C: lr 0.001, 60 epochs, patience 10, weight decay 0.05

Tuning folds (fixed by a rule: every fourth case folder): chb04, chb08, chb12, chb16, chb20, chb24; seed 0.
**Selection rule:** the setting with the highest mean `best_val_auprc` (validation subjects only, best epoch) over these six folds.
Ties go to A. Test metrics of the tuning folds are not used for selection. The tuning runs are kept and reported.
No setting is changed after the selection.

## 4. Final run
The selected setting, all 24 folds, seeds 0, 1, 2, identical splits, validation subjects (2 per fold) and threshold rule as the first study.
The six tuning folds at seed 0 are re-used from the tuning run for the selected setting (same model, same setting); this is stated in the paper.

## 5. Primary comparison and decision rule (fixed now)
NT-Lite vs the **1-D CNN**: mean paired difference in subject-level AUPRC (seeds averaged, chb01/chb21 merged, n = 23), two-sided Wilcoxon
signed-rank test, 95% percentile bootstrap CI (10,000 resamples of subjects, seed 12345).
* "Improves on the CNN": CI excludes 0 in its favour **and** p < 0.05.
* "No difference demonstrated": CI includes 0.
* "Worse": CI excludes 0 against NT-Lite.
All three outcomes are reported with equal prominence.
Secondary, exploratory, Holm-corrected: NT-Lite vs random forest, vs full NeuroTrans-Net, vs TCN-BiGRU, SE-TCN-BiGRU, SVM, kNN.

## 6. Other outcomes (descriptive)
AUROC, AUPRC with prevalence, balanced accuracy, event sensitivity, false alarms per hour (own scoring), SzCORE false positives per day.
Plain accuracy is not reported as a performance measure (prevalence about 0.4%).

## 7. What will not be claimed
Whatever the outcome: state of the art, clinical readiness, superiority over other published work, generalisation beyond CHB-MIT, or a new
architecture (every component is published). If NT-Lite is not significantly better than the CNN, it will not be called an improved model.
"Best" is used only for a comparison that passes the rule in section 5, and then only "among the models tested here".

## Deviations (append below, with date and reason)
None yet.

## Selection outcome (2026-12-03, applied the rule in section 3, no change to the rule)
Mean `best_val_auprc` over the six tuning folds (seed 0): A 0.5544, B 0.5991, C 0.5989. B is highest (margin over C 0.0002, which is negligible; the rule still selects B).
Final run: setting B, 24 folds, seeds 0-2. Tuning folds are re-run within the final run rather than re-used (same setting, so equivalent up to nondeterminism).
