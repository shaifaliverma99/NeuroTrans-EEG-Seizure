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
