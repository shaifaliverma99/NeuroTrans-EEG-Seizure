# Pre-registration: sensitivity of the matched-protocol result to the label-aware filter

Written 2026-12-08, before the sweep dataset was built from the real CHB-MIT recordings and before any model was run on it.
Only synthetic EDFs were used so far, to test that the code runs and that the new builder selects exactly the same windows as
`matched/build_matched.py` for the settings `rand` and `filt_default` (verified on synthetic data).

## Question
The paper reports that removing the label-aware filter lowers balanced accuracy by 7.9–11.5 points (filtered vs random balanced sets).
The filter thresholds are our own choices. **How much of that gap survives when the filter settings are changed within a plausible range,
and which part of the filter (ambiguity rule, outlier cut, quality ranking) produces it?**

## Settings (all built from the same candidate windows, 20 patients, 1-s windows, same artefact screening)
| name | ambiguity rule (closer to other class prototype → drop) | outlier cut | choice of the kept windows |
|---|---|---|---|
| rand | no | no | random (artefact screening only) — the reference |
| filt_default | yes | 3.5 MAD | best-ranked (published filtered set) |
| rank_only | no | no | best-ranked by (d_opposite − d_own) |
| amb_nomad_best | yes | no | best-ranked |
| mad2_best | yes | 2.0 MAD | best-ranked |
| mad5_best | yes | 5.0 MAD | best-ranked |
| amb_mad35_random | yes | 3.5 MAD | random among kept |
| amb_nomad_random | yes | no | random among kept |

"Plausible range" = the six settings that use the ambiguity rule (filt_default, amb_nomad_best, mad2_best, mad5_best,
amb_mad35_random, amb_nomad_random). `rank_only` is a diagnostic for the ranking step.

## Models and protocol
rf, knn, svm, cnn1d, plus `trivial_ll` (logistic regression on the mean line length over channels, one feature).
Leave-one-patient-out, 20 patients, seeds 0, 1, 2, two validation patients per seed for early stopping and the F1 threshold
(identical to `run_matched.py`). The deep models tcn_bigru, setcn_bigru and neurotrans are not part of the sweep (cost); their
results on `rand` and `filt_default` already exist.

## Endpoints
* **Primary:** gap(s, m) = BAcc(setting s) − BAcc(rand), per model m, 20 patients (seeds averaged).
  Summaries: range of the gap across the six plausible settings, per model.
* **Secondary:** gap of `rank_only` (ranking alone); gap of `amb_nomad_random` (ambiguity rule alone); BAcc of `trivial_ll` on every set;
  number of balanced windows and surviving seizure windows per setting.
* Paired two-sided Wilcoxon signed-rank test and 95% percentile bootstrap interval over patients (10,000 resamples, seed 12345).

## Decision rules (fixed now)
1. "The gap is robust to the filter settings" is claimed only if, for every one of the six plausible settings, the gap CI excludes zero for at least
   3 of the 4 models rf, knn, svm, cnn1d.
2. "The gap depends strongly on the settings" is claimed if the largest and smallest mean gap among the six plausible settings differ by more than
   5 points for at least 2 of the 4 models.
3. Both statements can be false at the same time; then the paper says the sensitivity is moderate and reports the range.
4. If `trivial_ll` reaches within 3 points of the best of the four models on `filt_default`, we state that the filtered set is solvable
   with one feature. Otherwise we make no statement about it.
5. Secondary results are descriptive; no multiplicity correction is applied or claimed.
All results are reported, including unfavourable ones. Any change after seeing results is dated in the log below.

## Limits stated in advance
* One dataset (CHB-MIT), 20 patients; the ambiguity rule and ranking are our own reading of a paper that does not state them.
* The sweep varies the thresholds we chose; it cannot show what the base paper's thresholds were.
* The hand-crafted features that define the filter are also the input of rf, knn, svm and trivial_ll; this is part of why the filter helps them, and is a
  property of the protocol we are measuring, not a bug.
* Seeds average over validation-patient draws and model initialisation, not over the dataset construction (fixed seeds 0 and per-patient streams).

## Deviation log
(none yet)
