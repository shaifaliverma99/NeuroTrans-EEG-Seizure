# INTERIM results - NOT final, do not cite

Snapshot taken while training was still running. Fold counts per model (5 patients x 3 seeds = 15 max):
rf/knn/svm/cnn1d 15/15, tcn_bigru 6/15, setcn_bigru 0/15, neurotrans 5/15. Rows with fewer than 5 patients
average over different patients than the others and are NOT comparable.

Setup: CHB-MIT chb01, chb02, chb03, chb05, chb08 (175 EDF files, 173 h, 27 seizures; files verified against the
official PhysioNet SHA-256 sums). Leave-one-patient-out, 1 validation patient per fold (early stopping on its AUPRC +
threshold selection; patience 6, max 30 epochs), chb01/chb21 same-subject exclusion enabled. `configs/b200.yaml` with
`eval.n_val_patients=1`, `data.neg_files_per_patient=-1`, `train.compile=false`. Epochs were chosen by validation early
stopping only - never by test performance.

Limits: 5 patients, so Wilcoxon tests are unavailable (n<6) and spreads are large; one validation patient makes the
threshold noisy; false-alarm rates (0.7-2 /h) are too high for clinical use. No claim that NeuroTrans-Net beats the
baselines is supported by these numbers.
