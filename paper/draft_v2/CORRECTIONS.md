# Corrections made to draft v1 (checked 2026-11-27)

Everything below was checked against primary sources or against the stored fold files. "Verified" = read in the source text;
"abstract only" = only the abstract/metadata could be read; "snippet only" = only a search-result snippet was available.

## A. Novelty claims (corrected)
| Claim in draft v1 / repo | Problem | Correction in v2 |
|---|---|---|
| Title: "...with a Confidence-Gated Multi-Expert Model"; model labelled "(proposed)" | Presented the architecture as the contribution. Not supported: the model did not beat simple baselines, and the combination is not clearly new. | Title and labels no longer claim a proposed method. The network is called a "multi-expert reference model" built from published components. |
| "To the best of our search no prior work combines a confidence gate over STFT/CWT/waveform experts" (project notes, gap_analysis.md, prior_art_notes.md) | A 2026 paper appears to do closely related fusion: Ahmad et al., *Int. J. Comput. Intell. Syst.* 19(1):444, doi:10.1007/s44196-026-01544-0, "Leakage-Aware Multi-Representation EEG Fusion with Confidence-Gated Learnable MLP". Snippet only (full text and abstract not accessible: publisher page needs a cookie hand-shake, Crossref has no abstract). | v2 makes **no** novelty claim for the gate/fusion and cites this paper as closely related, flagged as snippet-level. The author must read the full text before submission. |
| Patient-adversarial (gradient-reversal) head as an addition | Already published for inter-patient detection (Tazaki 2025 [abstract only], Yang 2023 [abstract only; implementation not stated in abstract], Zhang 2024). | Cited as prior work; no novelty claim. |
| Implicit "our model is better" framing | Not supported: 5 patients, differences within across-patient spread; no significance test possible (n<6). | v2 states the opposite: no ranking is supported; the contribution is the benchmark + failure analysis. |

## B. Numbers taken from other papers (re-checked)
| Item in draft v1 | Finding | Status in v2 |
|---|---|---|
| Ali et al. 2024: 24 subjects, subject-wise LOO, event sens. 75.34 %, 4.79 FA/h | **Verified in full text** (open-access PDF, Aston repository): 24 subjects (chb01 and chb21 counted as separate subjects), LOO: sensitivity 75.34 % (SD 32.86), average FDR 4.79/h; 5-fold: 72.63 % and 5.32/h. LOO trains on the 23 other "subjects" (so chb21 stays in training when chb01 is tested; this follows from the text, the paper does not discuss it). | Kept, with SD and averaging stated. |
| Chung et al. 2026: "event sensitivity 80.1 % (113/141), 1.13 FA/h, latency 8.0 s, LOPO, 20 patients, test segments annotated beforehand" | **Not supported as a single operating point.** Abstract (Crossref) reports *ranges*: sensitivity 80.1-100 %, false alarms 0.64-1.13/h, latency 8.0-21.4 s; trained on 1,604 single-channel focal-onset ictal segments from two source datasets; external validation on another dataset. The "113/141", "20 patients" and "annotated beforehand" details could **not** be verified. | v2 quotes the abstract ranges only, drops the unverified details, and says the task (single-channel focal-onset) differs. |
| Original repo: ROC-AUC 0.865, recall ~28 % | Read directly in `original_repo/README_original.md`. | Kept. |

## C. Statements about our own data (re-checked)
| Statement | Result |
|---|---|
| "chb05: RF/SVM AUPRC near chance" | **Wrong.** AUPRC is 0.06-0.07, ~15x the patient's prevalence (about 0.4 %). Low, not chance. Fixed. |
| "event sensitivity moves in steps of ~4 % per seizure" | True only for the pooled 27 seizures (1/27 = 3.7 %). Per patient (7, 3, 7, 5, 5 seizures, verified from the fold files) steps are 14-33 %. Fixed. |
| Mean seizure prevalence | 0.47 % (mean over folds) vs 0.49 % (earlier quick estimate). v2 uses the script value. |
| "CNN validation-test gap 0.03" (quoted in chat from the v1 folds) | Depends on the run: one fold (chb02, seed 2) changed from val 0.797 / test 0.107 (v1) to val 0.404 / test 0.018 (this run) with the same seed. v2 reports the gap computed from this run by `make_tables.py`. |
| Reproduction of v1 | RF, kNN, SVM, CNN, TCN-BiGRU agree with v1 to 3 decimals on mean AUROC/AUPRC; SE-TCN-BiGRU AUPRC differs (0.316 vs 0.296). One CNN fold changed a lot (above). Reported in the paper. |

| "NeuroTrans-Net best epoch is often 1-3" (said in chat while diagnosing) | Overstated: best epoch is 1-3 in 4 of 15 NeuroTrans-Net folds (median 9) and in 3 of 15 CNN folds. Early peaking does not distinguish the models. | Removed as evidence; v2 states the numbers. |
| "chb05 AUPRC about 15x prevalence" / "prevalence 0.4-1.3 %" | chb05 prevalence 0.40 %: RF and SVM are 15-18x; per-patient prevalence is 0.14-1.28 %. | Fixed. |
| "STFT and CWT experts ignored by the gate" (said in chat) | Only STFT is ignored (mean weight 0.05). CWT has mean weight 0.25 on non-seizure windows (0.07 on seizure windows). | v2 states this precisely. |

| "5 of 23 cases / 23 cases / 22 unique subjects" (project notes, draft v1/v2, proposal) | The current CHB-MIT file list (PhysioNet SHA256SUMS.txt) has **24 case folders (chb01-chb24) and 686 EDF files**; chb01 and chb21 are one subject, so **23 unique subjects**. The notes' "23 cases / 22 subjects / 664 files" describe the version before chb24 was added. Ali et al. also use 24 subject folders and 686 records. | Fixed in draft_v2 and the proposal; the full-cohort paper uses 24 folders / 23 subjects. |

## D. Still not verified (author action needed)
1. Full text of Ahmad et al. 2026 (what exactly is gated, dataset, protocol, results).
2. Full text of Chung et al. 2026 (cohort, datasets, per-setting numbers) and Yang 2023 / Tazaki 2025 (adversarial implementation).
3. A systematic literature search in IEEE Xplore, Scopus, Web of Science, Google Scholar. All searching here was general web search plus Crossref.
4. Total number of seizures in the full CHB-MIT set (PhysioNet page: 198; Ali et al.: 198 events, 175 used).
