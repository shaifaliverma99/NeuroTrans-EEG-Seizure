# Pre-specified plan: matched-protocol experiment (comparison with Ahmad et al. 2026)

Written 2026-12-03 and committed before the dataset is built or any model is trained. Timestamp in the authors' own repository, not an external registry.

## 1. Purpose and honest limits
Question: how do our detectors score on a test set built the way the base paper builds its test sets (balanced, cleaned 1-s windows)?
This is a **separate experiment from the realistic study**, reported in its own table. It answers "how do we do on their kind of data", not "are we better than their model".

**It is an approximation of their protocol, not a replication.** Their paper states the window rules exactly but not the numeric thresholds of its artefact
screening, consistency screening and ambiguity filtering, nor the validation split inside LOPO, nor the number of patients' windows per class. Where the
paper is silent, the choice below is ours and is listed as such. Their pretrained image-CNN experts are not re-implemented; we run our own seven detectors.
No result of this experiment will be described as a replication of their numbers.

## 2. What is taken from the base paper (stated in their Section 3.1)
* 20 patients: chb01-05, 07-13, 17-24 (chb06, chb14, chb15, chb16 absent). chb01 and chb21 are treated as separate patients, as they do.
* Only recordings with at least one annotated seizure.
* 1-s non-overlapping windows at 256 Hz. Seizure windows only if the whole window lies inside the annotated seizure.
* Normal windows from the **same recording**, outside 30 min before onset, the seizure, and 10 min after offset; recording edges excluded; random subset.
* Per-patient quality control (artefact screening, class-consistency screening, patient-wise ambiguity filtering by distance to class prototypes
  on per-patient-normalised features), then per-patient balancing to the smaller class, choosing windows by a quality score.
* LOPO: each patient is the test set once; the other patients train.

## 3. Choices that are ours (the paper does not state them)
* Recording-edge margin: 60 s.
* Candidate normal windows per patient before filtering: up to 5 times the number of seizure windows, random, seed 0.
* Artefact screening: a window is rejected if, in more than 25% of channels, any of: peak-to-peak < 1 uV (flat), more than 1% of samples at the
  channel maximum (clipping), peak-to-peak > 1500 uV, or more than 50% of power above 40 Hz.
* Ambiguity filtering: per-patient robust z-scoring of our hand-crafted features (band power, line length, Hjorth, entropy, synchrony); class prototype =
  class median; a window is dropped if it is closer to the opposite prototype than to its own, or if its distance to its own prototype exceeds
  median + 3.5 x MAD of its class. Windows kept for balancing are ranked by (distance to opposite prototype minus distance to own prototype), best first.
* Signals use our standard preprocessing (18 common bipolar channels, 0.5-40 Hz band-pass, per-file robust scaling); they use all channels, no filtering stated.
* LOPO validation: 2 other patients (drawn per seed) for early stopping and the F1-optimal threshold; same-subject rule NOT applied in the headline table
  (to match them), and applied in a second table (chb21 excluded when chb01 is tested and vice versa).
* Models: random forest, kNN, SVM, 1-D CNN, TCN-BiGRU, SE-TCN-BiGRU, NeuroTrans-Net on 1-s windows; settings as in `configs/b200.yaml`; seeds 0, 1, 2.
  Any model that cannot run on 1-s windows is reported as not run, not dropped silently.

## 4. Important caveat built into the protocol
The ambiguity filter and the quality-ranked balancing use the class labels, and they are applied to the **test patient's** windows as well. That is how
their pipeline is described, and it makes the test set easier because windows near the class boundary are removed. We reproduce it so the comparison is like
for like, and we report a second test set for each patient that is balanced by **random** selection without ambiguity filtering (artefact screening only),
to show how much of any score comes from the filtering.

## 5. Outputs and decision rule
Per model: balanced accuracy, F1, sensitivity, specificity, precision; mean and std over the 20 LOPO folds (also over the subjects with chb01/chb21 merged for the
second table). Side by side with the base paper's Table 13. No significance claim against the base paper is made (different models, different filtering).
Within our models, the comparison NeuroTrans-Net vs the 1-D CNN uses the same Wilcoxon test as the main study and is exploratory here.

## 6. What will not be claimed
That our models beat, match or reproduce theirs; that the filtering is equivalent to theirs; state of the art; clinical readiness.

## Deviations (append below, with date and reason)
None yet.

### 2026-12-04: NeuroTrans-Net on 1-s windows
First run: NeuroTrans-Net failed on all 120 runs (tensor-shape error), because its learned positional embedding has a fixed 64 tokens (4-s windows).
Fix in `seizure/models/neurotrans.py`: when the token count differs from 64, the positional embedding is linearly interpolated to the token count. The 4-s path is unchanged
(the branch is not taken), so the main study is unaffected. No other change; training settings as for the other neural models. NeuroTrans-Net results are reported
with this change stated. The other six models were run before the fix and are not rerun.
