# Cross-patient CHB-MIT papers (subagent report 2026-11-20; DOIs re-checked in Crossref; numbers must be hand-checked before citing)
Closest event-level, cross-patient numbers (all different patient sets / scoring / thresholds, so NOT comparable with ours):
- Ali et al. 2024 (RSOS 11:230601): 24 subjects, subject-wise LOO, event-level sensitivity 75.34%, FDR 4.79/h (macro); chb21 treated as separate subject; RF only; no AUC.
- Chung et al. 2026 (Clin Exp Pediatr 69:665): LOPO, 20 patients, event sensitivity 80.1% (113/141), 1.13 FA/h, latency 8.0 s; test patient's segments were expert-annotated beforehand (authors say so).
- Zhang et al. 2024 (BSPC 89:105664): patient-adversarial, segment-level, test-patient count varies per comparison (1 or 9); no FAR/h.
- Rehman & Mun 2026: LOSO on 6 patients, best model picked per patient on test results (optimistic); chb21 dropped as "corrupted".
Others: Chowdhury 2026 (14 subjects, segment-level LOSO 98% AUROC, preprint), Bakhtiarvand 2026 (LOSO bal. acc 0.558, preprint),
Chybowski 2025 (patient-grouped 3-fold, preprint), EEG-Bench 2025 (SVM/LDA bal. acc 0.57/0.53 at ~0.3% prevalence, preprint),
Zhang 2020 (random pooled split labelled "cross-subject" - not subject-held-out), Jemal 2024 and Chen 2026 (prediction, not detection).
Pattern across the 13 papers: protocols and subject subsets differ; chb01/chb21 never merged as one subject (one paper drops chb21 for "corruption");
event-level FA/h in only 4/13; no numeric AUPRC in any; a classical baseline under the same protocol in only ~2/13; tuning on test-patient data in several.
Not found by this search: a peer-reviewed 2019-2023 CHB-MIT LOPO paper reporting event-level FA/h plus a classical baseline under one protocol.
