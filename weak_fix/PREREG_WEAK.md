# Pre-registration: label-free post-processing for weak patients
Written 2026-12-18 before any analysis of it. No retraining; uses the saved predictions of threshold_val (rf, knn, svm, cnn1d; 24 patients; seeds 0-2).

Motivation. The all-window study shows patients where the ranking is good but the threshold fails (chb15, 20, 08, 17, 16) and patients where the ranking is poor (AUROC 0.54-0.66: chb14, 06, 12, 13). Two label-free changes are tested: (S) smoothing the scores over neighbouring windows of the same file, because seizures last longer than one window; (G) a wider grid for the flagged fraction c, because c=6 was chosen in most folds.

Rules (all fixed now).
- V0 = the already reported R4: no smoothing, c in {1,2,3,4,6}.
- V1 = G only: no smoothing, c in {1,2,3,4,6,8,12,16}.
- V2 = S+G: centred moving mean of width w windows within each file (edges use the available windows), w in {1,3,5,9}, c in the wide grid.
- In each fold, (w,c) is chosen only from the two validation patients, by mean balanced accuracy of the "flag the top c x training-prevalence of the patient's own scores" rule on their smoothed scores. Ties go to smaller w, then smaller c. No test label is used to choose anything. Grids are not extended after seeing results.

Primary test. V2 vs V0, per model, 24 patients, per-patient mean over seeds, paired Wilcoxon and 10,000-resample percentile bootstrap (seed 12345). Success for a model: the CI of the balanced-accuracy difference excludes zero (positive) AND FP/h under V2 is not larger than under V0. The hypothesis is supported only if at least 3 of 4 models succeed.
Secondary (reported, not decisive). V1 vs V0 and V2 vs V1 (attribution). The weak-patient subgroup {chb15, chb20, chb08, chb17, chb16, chb14, chb06, chb12, chb13}; it was named after the earlier results for these test patients were seen, so it is descriptive. AUROC before and after smoothing for the four ranking-failure patients.
Limits stated in advance. Choosing c uses validation patients only, and smoothing does not add information to a score that does not rank. If it does not help, we report that.
