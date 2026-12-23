# Data integrity notes (checked 2026-12-23, scripts: dr_pipeline/check_datasets.py + exact-md5 pass)
Sources (third-party Hugging Face mirrors; cite the original dataset papers, ideally re-verify against Kaggle/IEEE DataPort copies):
sngsfydy/aptos (APTOS), amin-nejad/idrid-disease-grading (IDRiD grading, CC-BY-4.0), MedOtter/IDRiD (IDRiD lesion masks).

* APTOS: 3662 images; grade counts match the known original (1805/370/999/193/295). 17 distinct image sizes (474x358 .. 4288x2848),
  i.e. mixed cameras/resolutions: resize policy must be fixed and stated.
* APTOS exact duplicates: 123 groups / 128 extra copies; 30 groups carry CONFLICTING labels. Must be resolved before splitting
  (drop conflicting groups; keep duplicates inside one split).
* IDRiD grading: 516 (413/103), all 4288x2848. 6 exact-duplicate pairs, 3 with conflicting labels. Unverified whether this is in the
  original data or a mirror artefact; compare with the IEEE DataPort copy.
* Cross-dataset: 0 exact-byte overlap (APTOS x IDRiD, lesion-set x grading). Perceptual-hash (4-bit, 64-bit DCT) near-dup counts are
  NOT reliable here (fundus images look alike); lesion-set vs grading overlap is NOT yet ruled out. Needs a stricter pixel-level check.

## Resolutions (2026-12-23) - scripts: overlap_check.py, overlap_check2.py, build_manifests.py -> data/manifests/*.csv
* Duplicates/conflicts: APTOS 3662 -> 3504 (62 images in 30 conflicting-label groups dropped, 96 redundant copies dropped).
  IDRiD grading 516 -> 507 (6 conflicting dropped, 3 redundant dropped). Cause of the IDRiD conflicts (original data vs mirror) still unverified.
* Splits: APTOS 70/15/15 stratified, seed 0 (group-level for exact duplicates). Counts are in build_manifests output. No patient IDs exist,
  so patient-level splitting is impossible: state this as a limitation. Re-encoded (non-byte-identical) APTOS near-duplicates are NOT yet
  detected; a pixel-MAD pass over APTOS is the remaining optional check.
* IDRiD is EXTERNAL-ONLY (never trained on, tuned on, or used for model selection), which makes the lesion-set/grading overlap harmless.
* Mask set vs grading set: by pixel MAD (re-encodes ~0; distinct eyes median ~6.3), 61/81 are the same photo as a grading image,
  14 ambiguous (MAD 3-10), 6 no match. RQ-C uses only the 61 confirmed (60 survive de-duplication); ambiguous ones are excluded.
  Small n: report lesion-overlap results with bootstrap CIs and no strong claims.

## Follow-up resolutions (2026-12-24)
* IDRiD duplicates / label conflicts: a second, independent third-party copy that keeps the original folder layout and label CSVs
  (MahsaTorki/IDRiD_Dataset, B. Disease Grading) contains the SAME 6 exact-duplicate image pairs and the SAME 3 pairs with conflicting grades
  (one conflicting pair spans the official train and test folders). So these are in the data as distributed, not an artefact of the first mirror.
  Only the official IEEE DataPort copy (needs an account) can confirm that those copies are faithful. Handling unchanged: conflicting pairs dropped, redundant copies dropped.
* Lesion analysis sample: the 81 mask images are all usable for RQ-C (the models never trained on IDRiD, so overlap with the grading set is irrelevant for that question);
  results with n=81 are in analysis_rqc_81/ (the n=60 run in analysis_rqc/ is kept for reference).
* Second external dataset: DDR grading TEST split (third-party mirror ctmedtech/DDR-dataset, CC-BY-4.0 listed on the mirror): 4105 listed, 346 ungradable (class 5) removed,
  34 redundant exact duplicates removed (no label conflicts), 0 near-copies of APTOS images (pixel MAD<1) -> n=3725 (grades 0-4: 1846/189/1344/71/275; majority-class accuracy 0.496).
  Never used for training, tuning or selection. Labels were not independently verified against the original release.
