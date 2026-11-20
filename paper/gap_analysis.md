# Gap analysis and what this work may claim
Based on three literature reviews (2026-11-20). Limits: no access to IEEE Xplore, Scopus, Web of Science, ScienceDirect, Springer or
Google Scholar; summaries of many pages came from a fetch tool, and several papers were read at abstract level only. "Not found" below
means not found in this search. Every cited number must be re-read in the source before it goes into the paper.

## 1. What is already published (so NOT a novelty claim)
- Time-frequency image branches (STFT/CWT) fused with a raw-signal branch (Wang 2025, Chowdhury 2026, Hariharan 2026 [prediction]).
- Convolution-transformer / Conformer-style models, multi-scale kernels and channel attention for EEG.
- Gradient-reversal patient-adversarial training for cross-patient seizure detection (Yang 2023, Tazaki 2025, Zhang 2024, Xu 2026).
- Mixture-of-experts for seizure *subtype* classification (Du 2023); confidence gating on *signal quality* for prediction (Chen 2026).
- Leakage warnings (Brookshire 2024), event scoring standards (SzCORE 2025), the generalisation gap (Dan 2025).

## 2. What looks open (a narrow, checkable gap)
A. Architecture: a learned gate over several experts that takes each expert's own confidence as input, combined with a gradient-reversal
   patient-adversarial head, for seizure *detection*. Not found in ~25 papers read or skimmed. The nearest are Yang 2023 (multi-branch + GRL, no
   expert gate), Tazaki/Xu (GRL only) and CLSP-REQA (quality gate, prediction).
B. Evaluation practice: in the ~13 cross-patient CHB-MIT papers reviewed, chb01/chb21 are never handled as one subject, event-level false alarms
   appear in 4, numeric AUPRC in none, and a classical baseline under the same protocol in about 2.

## 3. What our data allow us to say (v1, 5 patients; v2/ablations pending)
- Leakage-safe evaluation incl. the chb01/chb21 rule, event scoring in two systems (own + SzCORE), AUPRC with prevalence, per-patient spread: claimable as METHOD contribution.
- NeuroTrans-Net did NOT beat the simple baselines on AUPRC in v1 (CNN 0.449, SVM 0.374 vs 0.333); no significance test is possible with 5 patients.
- Claim A cannot be called a contribution unless the ablations show that the confidence-conditioned gate beats (i) a gate without confidence input,
  (ii) mean-of-experts, (iii) the best single expert. Until then A is only "to our knowledge not previously combined".
- No claim of state of the art, of generalisation, or of ranking against published numbers (different subjects, scoring, thresholds).

## 4. The two objectives that follow
1. Leakage-safe, repeatable LOPO evaluation on CHB-MIT (same-subject rule, two event scorings, AUPRC+prevalence) used to compare NeuroTrans-Net with standard baselines.
2. Which NeuroTrans-Net parts help (ablations incl. the three controls above) and how over/under-fitting changes with v2 regularisation.
