# Phase 2 change log (papers A and B). Originals: papers/backup_pre_phase2/. Page counts now: A 6, B 6 (IEEEtran, target 6-7).
| # | Problem | Change | Before -> After | Why this option |
|---|---|---|---|---|
| 1 | Verification notes printed inside every bibitem | Moved to REFERENCE_TODO.md; bibitems cleaned | "[Verify...]" in 33 entries -> none in the PDFs | Notes are useful but must not print |
| 2 | Cite keys with wrong years | huang2021->huang2023, chokuwa2024->chokuwa2025, mensah2020->mensah2021 | keys only | Cosmetic, avoids confusion |
| 3 | timm DOI unverified | Cited as GitHub repo + installed version 1.0.32 (read from dr/.venv) | Zenodo DOI -> repo URL | Could not confirm the DOI; version is a fact about our environment |
| 4 | A abstract/discussion/conclusion overstated "crop explains gain; preprocessing reduced drop for CNNs" | Qualified: MobileNetV3-L only; mixed for ResNet-50/ViT-S; counts 6/12 and 4/12 | "most of the gain" -> "for MobileNetV3-L ... mixed" | Matches A's own Table/Sec. "control for image geometry" |
| 5 | A related-work claims (Huang et al., "accuracy only", "practitioners", CauDR saturation, elbellaj "tests directly") | Reworded to what the sources' abstracts support | see tex | Unsupported or over-specific statements |
| 6 | A: "4-5 times" calibration ratio | "about 5 times" | 4--5x -> ~5x (5.4-5.6) | Recomputed from stored ECE |
| 7 | A: label-shuffle control used 3 epochs | Disclosed | undisclosed -> stated, "rough check" | Audit found epochs=3 in runs_smoke |
| 8 | A: unsourced "eight null replicates, 1 in 96" sentence | Removed | sentence deleted | No script/CSV/log in repo |
| 9 | A: "reproduced every metric exactly" | "QWK (test, IDRiD) and best epoch" | wider -> checked scope | That is what was verified |
| 10 | A: ensemble paragraph omitted in-domain ViT-S gain | Added (+0.017 [0.007,0.028] on APTOS) | omitted -> reported | Stored a2_ensemble_qwk.csv |
| 11 | Accuracy-only risk on imbalanced grades | A: macro-F1 and referable AUC ranges added to Results; B: new Table (macro-F1, 13 arms) + sentence | none -> added | Numbers from stored CSVs / dr_pipeline/dscaof_macro_f1.py (reproducible) |
| 12 | Pre-registration wording | A limit (2): plan fixed hypothesis/primary comparison/LR grid, not models or 5-seed design; no external deposit; plan files untracked. B limit (5): PLAN_V2 untracked | "pre-specified" claims left but now qualified | git shows only DSCAOF_PLAN committed before runs |
| 13 | B: lesion-overlap labelled "seed 0" | Text, methods, captions: five-seed means (baselines seed 0; faithfulness seed-0 checkpoint) | "seed 0" -> "mean over five seeds" | rqc_summary.csv has n_seeds=5 |
| 14 | B: loss ablation text wrong | "soft-QWK and focal lowest IDRiD ECE (0.209, 0.216)" | focal+CORAL named -> focal | Table row 7 = 0.216 < 0.253 |
| 15 | B: "five" vs "six" edge arms; "local optima" | "Six of nine"; "none improved at the next grid step (single-seed probe)" | fixed | dscaof_selected.json has 6 edge arms |
| 16 | B: INT8 tables 0.275 vs 0.274, two latency sets, "one class predicted", 16 configs, 9.4 vs 10.1 ms | Each disclosed in text/caption; quantv2 labelled exploratory | undisclosed -> stated | Audit items 5,6,7,15,17 |
| 17 | B preprocessing ablation duplicated A | Cut to one sentence pointing to the table rows and Paper A | ~90 words with numbers -> 1 sentence | Your instruction |
| 18 | Near-verbatim overlap A/B (recipe, bootstrap rule, hardware, data counts, limitations) | B now cross-references A; data/limitation wording shortened | see tex | Distinct papers; shared facts stated once |
| 19 | B weak source claims (edgedr2025, hybridevidence2025 "on APTOS", fusion "rarely tested") | Softened | see tex | Abstract-level evidence only |
| 20 | B abstract 267 words | Trimmed to 245 | | IEEE 150-250 |
| 21 | Added existing figures to reach 6 pages without padding | A: Fig. (variant effects, IDRiD); B: Fig. (attribution overlays) | 5 -> 6 pages | Already in repo; captions state what they are |
## Not changed / [BLOCKED] or needs you
- [BLOCKED] Retraining, temperature-scaling re-run, seed-reproducibility re-run: not done (GPU time); numbers were re-derived from saved logits and CSVs.
- [BLOCKED] No patient IDs in APTOS; labels of mirrored datasets cannot be checked against the official releases (needs you to obtain them).
- Stale outputs: paper_*_springer.*, paper_*_procomm.* and ieee_conference_paper.* were built from older text and were NOT updated.
- The papers use an inline thebibliography (existing convention), not .bib files.

## Phase 2b (items that were "not done")
- Reference fields filled from Crossref / project citation file: Swin V2 pages+DOI, Grad-CAM++ pages, MICCAI (Springer DOI), localisation-of-lesions chapter (pages, DOI, editor), CauDR DOI, WACV 2025 DOI, Graham report URL, timm official citation. Not confirmed (left out): LNCS and LNNS volume numbers.
- Springer (llncs) and ProComm (.docx/.pdf) versions rebuilt from the updated text; make_docx.py now handles figure* and a BibTeX .bbl reference list.
- paper_a.bib / paper_b.bib generated and checked with IEEEtran.bst.
- Temperature scaling re-run on the GPU for all 75 checkpoints into a scratch folder: every stored per-run value (T, ECE before/after, NLL) reproduced with max difference 0.
- Seed-0 retraining of 15 cells into a scratch folder: 10/10 CNN cells identical (QWK, best epoch); 0/5 ViT-S/16 cells identical (APTOS QWK differs 0.002-0.037, IDRiD 0.001-0.047). Paper A text and limit (5) updated accordingly.
- Still not possible here: checking labels against the official APTOS/IDRiD/DDR releases; patient-level splits.
