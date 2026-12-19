# Audit of the seizure paper: `newpaper/main.tex`

Date: 2026-12-19. Paper audited: "How Much of a High Seizure-Detection Score Comes from the Test Set? A Dated-Plan Filter-Sensitivity Study on CHB-MIT"
(6 pages, built in a scratch copy). This is an evaluation study, not a new-architecture paper, so the architecture, attention and graph-equation checks
in the audit brief are mostly not applicable. The only network code touched by the paper is the baseline set (1-D CNN, TCN-BiGRU, SE-TCN-BiGRU, multi-expert net).
An earlier audit (`research_new/AUDIT_REPORT.md`) covers a different paper (NT-Lite); I reused none of its conclusions except where stated.
Venue: not specified, so the standard IEEE conference template was used as the reference.

## What I did and did not do
| Item | Status |
|---|---|
| Sweep tables (rand, filt_default, ... 8 settings x 5 models), gaps, CIs, rules 1/2/4 | RECOMPUTED from `sweep_run/results/*.jsonl` with the author's own `analyze_sweep.py`: all match |
| Table "ours" (BAcc, F1, Sens, Spec, Prec) in the base-study comparison; seven-model table; "3 to 7 of 20 folds at 100%" | RECOMPUTED from the jsonl files: all match (std in the seven-model table uses ddof = 0, 0.3 below sample std; not stated) |
| R1 vs R4 table (24 patients, 4 models) | RECOMPUTED from `threshold_val/r4_per_fold.csv`: all match (CIs differ in the 3rd decimal from the bootstrap seed) |
| Longer-training test (0 of 8) | RE-RUN `analyze_epochs.py`: matches |
| Routing test | RE-RUN `analyze_routed.py`: matches (-0.001 [-0.004,+0.002], 10/24, AUROC 0.915/0.914) |
| Smoothing / wider grid, ranking-deviation score, ensemble, few-shot, event-level numbers | RE-RUN `analyze_weak.py`, `analyze_ranking.py`, `analyze_boost.py`: match |
| Dataset: SHA-256 of local CHB-MIT files against PhysioNet's list | DONE: 851 of 856 listed files present and identical; 0 mismatches; 5 listed metadata files absent locally (RECORDS, SUBJECT-INFO, ANNOTATORS, RECORDS-WITH-SEIZURES, shoeb-icml-2010.pdf) |
| Dataset counts | 686 EDF files and 198 seizures (sum of the `Number of Seizures in File` fields) agree with the PhysioNet totals; 150 seizures are in the 20 used patients |
| References: existence of all 35 cited keys | DONE: 32 DOIs resolved in Crossref with matching title and year; 3 entries have no DOI (ganin2016, shoeb2009, vaswani2017) |
| Do the cited papers support the sentences that cite them? | NOT DONE (only titles and years were checked) |
| Base-study (Ahmad et al. 2026) numbers in the comparison table | NOT VERIFIED: the publisher's PDF could not be downloaded automatically (it returned an HTML page), and I did not try to get around that. The numbers must be checked by hand against its Table 13 |
| Model code audit | Partly: `run_matched.py` (loop, splits, threshold, early stopping) and `build_sweep.py` read in full; model internals only for the 1-D CNN's input use |
| GPU re-training of any neural model | NOT DONE (no checkpoints are stored; the neural numbers were verified only against saved result files) |
| Formal similarity / plagiarism report | NOT DONE |
| Venue rules, copyright form, OSF registration | NOT DONE: the OSF link in the paper is still the placeholder `[OSF URL to be inserted]` |

## An error I made during the audit, and its repair
I ran `weak_fix/analyze_weak.py` and `analyze_ranking.py` without their required arguments (`rf knn svm cnn1d`). They then wrote empty files over
`weak_fix/weak_per_fold.csv` and `weak_fix/ranking_per_fold.csv`. The folder is untracked in git and had no backup, so the old bytes are gone.
I regenerated both files with the correct arguments from the stored predictions (`threshold_val/run/lopo`); every number the paper quotes from them reproduces.
I cannot prove the regenerated files are byte-identical to the originals. Nothing else was overwritten: the other scripts I ran print only.

## Findings
| # | Check | Evidence | Finding | Severity | Correction |
|---|---|---|---|---|---|
| 1 | R4 "passes the false-alarm rule" for kNN and the CNN | `r4_per_fold.csv`: CNN R1 FP/h is 175.5 for chb17 alone; without chb17 the CNN mean goes 8.65 -> 14.42. Median FP/h under R1 vs R4: CNN 2.3 -> 15.4, kNN 5.7 -> 15.2, RF 4.1 -> 14.8, SVM 5.2 -> 15.9 | The kNN and CNN "pass" comes from the mean, driven by a few patients. For every model the median patient gets 3 to 7 times more false positives under R4. The text says the gain comes from sensitivity "except for kNN", which understates this | High | Report medians next to means; state that the CNN pass depends on chb17; consider that only 0 or 1 of 4 detectors meets the rule at the median |
| 2 | Per-patient feature standardisation | `run_matched.py` lines 21-24: the mean and std are computed over each patient's selected (balanced, label-filtered) windows, including the test patient; code comment calls it "label-free" | The statistics depend on the class mix, which the label-aware selection fixes at 50/50. This helps a fixed threshold transfer and may favour the one-feature baseline. The Method section does not mention this step | Medium | Describe it. Experiment to bound it: standardise with each patient's unselected windows (or with training-patient statistics only) and rerun filt_default and rand for rf, knn, svm, trivial_ll. Inputs: `sweep_windows.npz` plus the all-window cache; run `run_matched.py` with a changed `Fz` block |
| 3 | chb01 / chb21 are one person | `same_subject = 0` in all 300 sweep rows; paper limitation 8 says the exclusion variant has not been run | Possible small leakage in two of 20 folds; disclosed | Low to medium | Run `run_matched.py --same_subject 1` for the 4 models on filt_default and rand; report as a sensitivity row |
| 4 | Label-aware filter applied to test windows | by design; paper says so | Not an error; it is the study's subject. Train, validation and test sets all use the same filtered selection | none | none |
| 5 | Threshold and early stopping | validation patients only; seed-dependent pair | correct | none | none |
| 6 | "Pre-specified" plans | plan files and SHA-256 files exist (`osf_package`, `boost`, `routed`, `epoch_test`, `weak_fix`); the paper says they have no external timestamp and the OSF link is a placeholder | Honest disclosure, but the claim "pre-specified" is only as strong as the local file dates; some plans were written after earlier looks at the same data (stated for the first sweep) | Medium | Deposit the registration and replace the placeholder before submission |
| 7 | Abstract length | 294 words | Too long for a typical IEEE conference abstract (about 150 to 250); one missing comma before "few-shot calibration" | Low | Shorten |
| 8 | PDF fonts | `fig_sweep.pdf` embeds `DejaVuSans` as Type 3 | PDF eXpress-style checks commonly reject Type 3 fonts | Low | Regenerate the figure with `pdf.fonttype = 42` |
| 9 | Dataset statement | "all 851 files that have a published checksum matched" | True for the local copy, but PhysioNet lists 856 and 5 are absent locally; two stray `.part` files sit in `chb05/` | Low | Reword to "851 of the 856 listed files" |
| 10 | CHB-MIT citation | the DOI 10.13026/C2K01R is a DataCite DOI, not in Crossref; DataCite lists the creator as "Shoeb, Ali", the bib says Guttag | Possible wrong author on `guttag2010chbmit` | Low | Check the author on PhysioNet's own "cite this" text |
| 11 | `ahmad2026` details | Crossref: IJCIS vol. 19, online 2026-08-27, no page number; the bib has number 1 and "pages = 444" | `pages = 444` is unverified (probably an article number) | Low | Check on the publisher page |
| 12 | Base-study numbers (Table 13) | not retrievable here | UNVERIFIED | High for the comparison table | Compare each value by hand; until then say so |

## Reviewer reports
**Reviewer 1: novelty and literature.** Strengths: a clear, honest framing; no novelty claim for a detector; the study asks a real question (how much of a headline score comes from the test set). Weaknesses: the main result (a label-aware cleaning step inflates balanced accuracy) is close to what Brookshire et al. and Pale et al. already argue about evaluation choices; the contribution is the quantification on one dataset; the related work does not compare with other balanced-window studies than one. Mandatory: say plainly that this is a replication-style sensitivity study. Rejection risk: "limited novelty".

**Reviewer 2: technical quality.** Strengths: simple, inspectable code; checksums; fixed seeds; every number reproduces from saved files. Weaknesses: the filter thresholds are guessed from a paper that does not give them; the per-patient standardisation (finding 2) is undisclosed and class-mix dependent; the hand-crafted features define both the filter and the classifiers, so the filter can only help them. Mandatory: describe the standardisation; add the standardisation control.

**Reviewer 3: experimental quality.** Strengths: 20 folds, 3 seeds, paired statistics, rules written in advance, failures reported. Weaknesses: one dataset, 20 patients; the R4 false-alarm "pass" is outlier-driven (finding 1); chb01/chb21 not excluded; no event-level or false-alarm-rate evaluation inside the main sweep; six further attempts all fail, which is informative but makes the paper long and diffuse; neural models not re-trained here, no checkpoints. Mandatory: findings 1 to 3.

**Reviewer 4: paper quality.** Strengths: readable, limitations section, AI-assistance declaration. Weaknesses: 294-word abstract; placeholder OSF link; Type 3 font; the paper packs seven analyses into six pages; authors' confirmation of the numbers is requested by the AI declaration itself. Mandatory: shorten the abstract and fix the placeholder and the figure font.

## Academic integrity
No formal similarity check was run. A read of the text found it to be the authors' own prose with citations where prior work is described; that is a preliminary similarity-risk review, not a plagiarism result. Run the venue's tool. The AI-assistance declaration exists; it should say what the assistant did in each stage, and the authors must confirm the numbers (the declaration already says they must).

## Decision
**DECISION C: MAJOR REVISION REQUIRED.** No fabricated or irreproducible result was found, and the numbers reproduce well. The paper is not ready because of findings 1, 2 and 12 (an outlier-driven "pass", an undisclosed label-dependent standardisation, and unverified base-study numbers), the unrun same-subject check, a placeholder registration link and the unchecked citations. With those closed this could move to B.

## Score (100)
| Criterion | Max | Score | Evidence |
|---|---|---|---|
| Research novelty | 20 | 8 | quantification of a known evaluation problem; no new method |
| Technical correctness | 20 | 14 | code and numbers reproduce; standardisation undisclosed; filter thresholds guessed |
| Experimental validity | 20 | 13 | patient-wise LOPO; outlier-driven pass; same-subject not excluded; one dataset |
| Literature and references | 15 | 10 | all 35 references exist; claim support and base-study numbers unverified |
| Reproducibility | 10 | 7 | scripts, hashes, jsonl logs; no checkpoints; OSF placeholder |
| IEEE paper quality | 10 | 6 | clean build; long abstract; Type 3 font; placeholder |
| Academic integrity and transparency | 5 | 3 | honest limits and AI declaration; no similarity report |
| **Total** | **100** | **61** | a high score does not override findings 1, 2 and 12 |

## Status after the fixes (2026-12-19, later)
Applied to `newpaper/main.tex`: median FP/h added to the R4 table and text (finding 1); standardisation described in the Method (finding 2); abstract cut to 242 words (finding 7); `fig_sweep.pdf` regenerated with embeddable fonts (finding 8); checksum wording (finding 9); ddof note; ganin2016 URL and the SzCORE issue number. Finding 10 withdrawn: PhysioNet's own citation text names Guttag, John.
Open: finding 2 and 3 controls are still running (`seizure_audit/runs`; plan `PLAN_AUDIT_CONTROLS.md`), so `sec:controls` in the paper is a placeholder; finding 12 (base-study Table 13), the OSF link, cited-paper support, the similarity report and venue rules cannot be closed from here.
`weak_fix/weak_per_fold.csv` and `ranking_per_fold.csv` were regenerated after an accidental overwrite (see above).
