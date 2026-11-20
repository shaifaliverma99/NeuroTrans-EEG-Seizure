# Evaluation-methodology notes (subagent report, 2026-11-20; DOIs/arXiv ids re-checked by me; findings still need a hand read before citing)
- Leakage: Brookshire 2024 - segment vs subject split: Alzheimer's 99.8% vs 53.0% (98 subj); Siena seizure 79.1% vs 65.1%; only 17/63 papers clearly avoided subject-level leakage.
- SzCORE (Dan 2025, Epilepsia 66:14-24): event scoring = any overlap, 30 s pre / 60 s post tolerance, merge events <90 s apart, split events >5 min;
  recommended metrics: sensitivity, precision, F1, FP/day; split rule: no subject in both train and test. Lists CHB-MIT as 23 subjects, 982 h, 198 seizures.
- Generalisation gap (Dan 2025, arXiv 2505.18191): 28 algorithms on a private 65-subject set (4,360 h): best event F1 32%; self-reported vs challenge F1 e.g. 80 vs 5.
- Pale 2023 (arXiv 2302.10672): use all non-seizure data for final reporting (subsets give unrealistic false alarms); macro-average over patients; report window/step.
- Temko 2011: collar can raise good-detection rate 83% -> 98% at 1 FD/h => scoring parameters must be stated.
- Richardson 2024: ROC-AUC stable across imbalance, PR-AUC prevalence-dependent -> report prevalence next to AUPRC, never compare AUPRC across datasets.
- PhysioNet CHB-MIT page: 23 cases / 22 subjects; chb21 = same female subject as chb01 (1.5 y later); 198 seizures (182 in the original 23 cases);
  664 EDF files; 256 Hz; most files 23 channels; requested citations: Guttag 2010 dataset (10.13026/C2K01R), Shoeb 2009 thesis, Pollard 2026 platform paper.
  (Total hours not stated on the page; 982 h appears only in SzCORE.)
- Not verified: OVLP/TAES numbers (Ziyabari), Beniczky phase definitions, Roy 2019 review numbers, SzCORE table values (extraction garbled).
Consequences for this project: (1) add SzCORE-style event scoring next to our own (ours: 10 s tolerance, 30 s refractory - different, must be stated);
(2) report prevalence beside AUPRC; (3) macro-average over patients (done); (4) a 5-patient study can compare models within the cohort and show per-patient spread,
but cannot claim generalisation or ranking against published numbers.
