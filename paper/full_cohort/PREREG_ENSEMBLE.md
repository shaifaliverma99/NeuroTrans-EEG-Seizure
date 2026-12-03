# Pre-specified plan: ensemble analysis on stored predictions (frozen before any ensemble score is computed)

Written 2026-12-03 and committed to git before the analysis script is run. Timestamp in the authors' own repository, not an external registry.

## 1. What is evaluated
Test-window probabilities already stored in `results_full/lopo/<model>/seed<s>/<fold>/preds.npz` (identical windows and labels for all models; checked).
No model is retrained. No test label is used to build the ensemble.

* **ENS-ALL (primary):** for each (fold, seed), each of the seven main models' test scores is converted to within-fold ranks scaled to [0, 1]
  (so classifiers with different calibration are comparable), and the seven rank scores are averaged. Members: random forest, kNN, SVM,
  1-D CNN, TCN-BiGRU, SE-TCN-BiGRU, NeuroTrans-Net. No member selection, so nothing is chosen using test results.
* **ENS-PROB (secondary):** the plain mean of the seven probabilities.
* **ENS-TOP2 (exploratory, post hoc):** rank average of random forest and 1-D CNN. These two were picked because they scored best on the test folds,
  so any gain is optimistic and will be labelled as such.

## 2. Metrics and unit of analysis
Per-fold AUROC and AUPRC on labelled windows (label >= 0), computed as for the single models. Seeds averaged per subject, chb01/chb21 merged, n = 23.
Only threshold-free measures are used: choosing an operating threshold for an ensemble needs validation predictions, which were not stored.

## 3. Primary comparison and decision rule
ENS-ALL vs the **random forest** (highest single-model AUPRC) and vs the **1-D CNN** (primary comparator of the first study).
Paired subject-level AUPRC difference, two-sided Wilcoxon signed-rank test, 95% percentile bootstrap CI (10,000 resamples, seed 12345), Holm over these two.
"Improves": CI excludes 0 in its favour and Holm p < 0.05. Otherwise "no difference demonstrated", or "worse" if the CI excludes 0 against the ensemble.
All outcomes are reported with equal prominence. ENS-PROB and ENS-TOP2 are exploratory (Holm over all comparisons reported).

## 4. What will not be claimed
State of the art; clinical readiness; superiority over published work; generalisation beyond CHB-MIT. An ensemble of published models is not a new architecture.
Any ensemble gain is a gain on these 23 subjects under this protocol.

## Deviations (append below, with date and reason)
None yet.
