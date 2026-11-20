# v1 results - leave-one-patient-out on 5 CHB-MIT patients (FINAL for v1)

**Data:** chb01, chb02, chb03, chb05, chb08 - 175 EDF files, 173 h, 27 seizures (81 seizure-folds counted over the 3 seeds x 27).
Files verified against the official PhysioNet SHA-256 sums. 18 bipolar channels, 256 Hz, 4 s non-overlapping windows,
0.5-40 Hz band-pass, per-recording robust normalisation. **All** seizure-free files kept (`neg_files_per_patient=-1`).

**Protocol:** leave-one-patient-out; 1 validation patient per fold (early stopping on its AUPRC + threshold selection);
the test patient is used once after training. The same-subject rule (chb01/chb21) is built in but was **not triggered**: chb21 is not among these 5 patients, so this run
has no such leakage to remove and shows no effect of the rule. 3 seeds (0,1,2); seeds are averaged per
patient first, so "+-" below is the std **across the 5 patients**.
**Settings:** `configs/b200.yaml` + `eval.n_val_patients=1`, `data.neg_files_per_patient=-1`, `train.compile=false`
(AdamW, lr 2e-3, wd 0.01, dropout 0.3, focal loss, <=30 epochs, patience 6; epochs chosen by validation early stopping only).

## Results
See `summary_table.md` (also .csv/.tex), `per_patient_results.csv`, `per_fold_results.csv`, `comparison_boxplots.png`,
`per_patient_auprc_heatmap.png`, `folds/` (per-fold JSON incl. per-epoch histories; model weights are not included).

| Model | AUROC | AUPRC | Sens | Event sens | FA/h (pooled) | Seizures detected |
|---|---|---|---|---|---|---|
| 1-D CNN | 0.966 +- 0.035 | **0.449 +- 0.288** | 0.617 | 0.813 | 0.90 | 70/81 |
| SVM | 0.941 +- 0.046 | 0.374 +- 0.197 | 0.463 | 0.742 | **0.71** | 60/81 |
| **NeuroTrans-Net** | 0.957 +- 0.026 | 0.333 +- 0.059 | 0.624 | 0.849 | 1.16 | 69/81 |
| kNN | 0.917 +- 0.059 | 0.313 +- 0.133 | 0.641 | **0.908** | 0.96 | **74/81** |
| SE-TCN-BiGRU | 0.958 +- 0.029 | 0.296 +- 0.219 | 0.552 | 0.835 | 0.96 | 69/81 |
| RF | 0.963 +- 0.023 | 0.290 +- 0.175 | 0.480 | 0.716 | 2.13 | 58/81 |
| TCN-BiGRU | 0.818 +- 0.133 | 0.092 +- 0.033 | 0.402 | 0.603 | 4.70 | 49/81 |

## What these numbers do and do not show
* **NeuroTrans-Net does not beat the simple baselines on AUPRC** (CNN 0.449, SVM 0.374 vs 0.333). The differences are
  smaller than the across-patient spread, and with 5 patients the Wilcoxon test is unavailable (n<6), so no ranking is
  statistically supported.
* NeuroTrans-Net has the **smallest across-patient AUPRC spread** among the competitive models (0.059) and the highest
  event sensitivity of the neural models (0.849; kNN is higher overall at 0.908), but its pooled false-alarm rate (1.16/h) is worse than SVM/CNN/kNN.
* TCN-BiGRU is near chance on AUPRC and had best epoch == last epoch in several folds (under-trained); v2 gives it a
  longer budget. Treat it as a weak baseline, not a representative TCN-BiGRU.
* False alarms of 0.7-2/h are far above what a clinical system would accept.
* Limits: 5 of 23 subjects, 27 seizures, 1 validation patient (noisy threshold/epoch choice), CPU/GPU nondeterminism,
  a validation patient in one fold is a test patient in another (so any tuning across folds is mildly optimistic).
  Results are NOT comparable to papers using other protocols (e.g. subject-wise k-fold, other patient subsets).

## Event scoring under the SzCORE rules (`szcore/`)
Same predictions, thresholds and post-processing as above; only the event counting changes (official `timescoring` package,
`rescore_szcore.py`): any overlap with 30 s before / 60 s after tolerance, events closer than 90 s merged, events over 5 min split.
False alarms are per **day** here (per hour in the table above uses a 10 s tolerance and a 30 s refractory period, so the two
tables are not interchangeable). Even under these rules the false-alarm rate is 13-20 per day for the competitive models,
which is far too high for clinical use. Precision is low (about 0.3-0.45) for every model.
