# Pre-specified analysis plan: full-cohort leave-one-patient-out study (frozen before any full-cohort result exists)

Written 2026-11-27, before the first full-cohort fold was trained. It is committed to git before results so the commit
timestamp documents the order. This is a timestamp in the authors' own repository, not an external registry
(an OSF registration would be stronger). Anything done differently is listed under "Deviations" at the bottom, with the reason.

## 1. Data
* All 24 CHB-MIT case folders (chb01-chb24; 686 EDF files, checksum-verified against PhysioNet SHA-256 sums).
* chb01 and chb21 are the same subject (recorded 1.5 years apart) -> **23 unique subjects**.
  When chb01 is the test case, chb21 is excluded from training and validation, and vice versa (`eval.same_subject_groups`).
  All 24 folders are test folds; for **all statistics the unit is the subject**: the chb01 and chb21 results are averaged into one subject (n = 23).
* Recordings lacking one of the 18 common bipolar channels are skipped by the pipeline with a warning; the number skipped is reported.

## 2. Protocol (identical to the five-patient study except where stated)
* `configs/b200.yaml`, `data.neg_files_per_patient=-1` (all seizure-free files), `train.compile=false`.
* **`eval.n_val_patients=2`** (the five-patient study used 1). Reason: threshold and epoch selection on one patient was noisy.
  This is a deliberate change, so full-cohort numbers are not expected to equal five-patient numbers.
* Seeds 0, 1, 2 (if time allows; if only seed 0 is completed for a model, that is stated and the model is analysed on seed 0 for all models).
* Hyper-parameters are those of `configs/b200.yaml`; **no tuning on any test fold**.

## 3. Models
Main: random forest, kNN, SVM, 1-D CNN, TCN-BiGRU, SE-TCN-BiGRU, NeuroTrans-Net (full).
Controls (run after the main models; reported whether or not they finish): `abl_no_vision`, `abl_no_adv`, `abl_no_gate`.
Note: the repository has no variant for "gate without confidence input" or "mean of experts"; `abl_no_gate` is a plain merge. Those two controls from the
gap analysis therefore remain untested and are listed as a limitation, not claimed.

## 4. Primary question and decision rule
Q1: does NeuroTrans-Net improve AUPRC over the strongest simple baseline?
* **Primary comparison (fixed now):** NeuroTrans-Net vs the **1-D CNN** (best mean AUPRC in the five-patient pilot).
* Statistic: mean paired difference in subject-level AUPRC (seeds averaged per subject), two-sided Wilcoxon signed-rank test, and a 95% percentile
  bootstrap CI of the mean paired difference (10,000 resamples of subjects, seed 12345).
* **Decision:** the network "improves on" the CNN only if the CI excludes 0 in its favour **and** Wilcoxon p < 0.05. If the CI includes 0 the result is reported as
  "no difference demonstrated"; if it excludes 0 against the network, as "worse". All three outcomes are reported with equal prominence.
* Secondary comparisons: NeuroTrans-Net vs each other main model; Holm correction across the six comparisons; reported as exploratory.

## 5. Other outcomes (descriptive, no decision rule)
AUROC; AUPRC with prevalence; balanced accuracy; precision; sensitivity; event sensitivity and false alarms per hour (own scoring);
SzCORE event sensitivity/precision/F1 and false alarms per **day** (`rescore_szcore.py`).
Per-subject tables, per-subject spread, seed spread. Accuracy is not reported (prevalence makes it uninformative).
Operating point: threshold chosen on the validation subjects (F1-optimal) exactly as in the five-patient study.

## 6. Diagnostics (exploratory, labelled as such)
Validation-vs-test AUPRC gap; seed SD; gate weights; ablation differences. Any ablation effect is compared with the seed-to-seed SD and called inconclusive if smaller.

## 7. What will not be claimed
State of the art; clinical readiness; superiority over published methods (other studies use other subsets, scoring and thresholds); a causal explanation of any failure
unless an intervention (ablation or capacity test) supports it.

## Deviations (append below, with date and reason)
None to the primary comparison, its statistic or its decision rule. Additions made after results were known (2026-11-28):
1. Precision is undefined when a fold predicts no positive window (40 of 504 main-model results); it is averaged over defined values only (first analysis returned nan).
2. Exploratory post-hoc paired comparisons for the ablation controls (vs full model, and the best ablation vs CNN and random forest), Holm over seven rows (the five original rows plus the two new controls, see 4). Not pre-specified; labelled exploratory in the paper.
3. Chb12_27/28/29 were skipped by the pipeline (channel names differ) and ten chb24 files are not in the summary file; this follows from the existing pipeline rules and was not known in advance (13 seizures not evaluated).
4. After the main run (2026-11-28) the repository branch `ablation-controls` was merged into main (defaults unchanged; adds `abl_gate_noconf`, `abl_mean_fusion`, `abl_temporal_only`). `abl_gate_noconf` and `abl_mean_fusion` were then started on the full cohort as exploratory controls; all 72 folds per control completed (2026-11-30) and the results are reported as exploratory; adding the two comparisons changed the Holm family from five to seven rows, so the Holm values of the earlier rows rose slightly (for example adversarial head 0.011 to 0.015).
