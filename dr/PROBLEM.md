# DR grading: does preprocessing transfer, and do models look at lesions?

M.Tech dissertation, Graphic Era. Started 2026-12-23. Separate from the EEG code in `seizure/`.

## Problem
Fundus-based DR screening models are usually trained with preprocessing (CLAHE, Ben Graham
subtraction, circular crop) that is tuned on one dataset. Camera, illumination and field of
view differ between sites, so a gain in-domain may not carry over. Separately, a high QWK
does not show the model uses lesions: it may use borders, illumination or camera artefacts.

## Research questions
* RQ-A (preprocessing). Does each preprocessing variant change in-domain QWK and the
  cross-dataset QWK drop, relative to the raw image (resize + normalise only)?
* RQ-C (explanations). Do Grad-CAM++ (CNN) and Attention Rollout (transformer) put their
  mass on annotated lesions, and does this differ between architectures at equal QWK?

## Hypotheses (can be false)
* H-A: CLAHE/Ben Graham raise in-domain QWK, but the cross-dataset drop is NOT smaller than raw.
* H-C: at matched QWK, lesion-overlap differs between CNN and transformer by more than seed noise.
Report either outcome. A null result is a valid finding.

## Design
* Train: APTOS 2019. External test: IDRiD (grading + lesion masks, used for RQ-C); optionally DDR or EyePACS subset.
  Verify sizes, licences and label definitions from the official sources before citing.
* Preprocessing factors: raw | circle-crop | CLAHE | Ben Graham | CLAHE+Ben Graham.
* Models (same tuning budget each): MobileNetV3 or EfficientNet-B0 (strong baseline), ResNet-50,
  a small ViT/Swin-T, and one small hybrid (only if time allows; not a claimed contribution).
* Imbalance handling held fixed across the preprocessing comparison (weighted loss), so it is not confounded.
* Seeds: >= 3 per cell. Report mean +- sd, paired bootstrap CIs over images.

## Metrics
* Primary: quadratic weighted kappa (QWK) in-domain and external; drop = QWK_in - QWK_ext.
* Secondary: macro F1, recall for referable DR (grade >= 2), AUC for referable DR, per-grade confusion matrix.
* RQ-C: pointing game and energy-in-mask (fraction of normalised heatmap mass inside lesion masks)
  on IDRiD, vs a random-heatmap and a centre-prior baseline. Border-mass fraction as a shortcut check.

## Validity checks (must pass before any result is trusted)
* Patient-level split where IDs exist; perceptual-hash near-duplicate check across train/val/test and across datasets.
* Preprocessing statistics (e.g. normalisation) fit on train only.
* Model selection on validation only; external set touched once per final config.
* Sanity: label-shuffled training must give QWK ~ 0; border-only / image-statistics-only classifier as a shortcut baseline.

## Open items for the student to fill (not decided yet)
* Target user and clinical cost of a missed grade-2 case (screening technician? optometrist triage?).
* Edge device for any latency claim (name it; otherwise drop edge claims or say CPU-only ONNX).
* GPU availability, which fixes the number of seeds.
* Why the hybrid is worth including, versus dropping it and keeping the study as A+C only.

## Not to be claimed
Clinical readiness, a new architecture, or superiority over published work without same-protocol reruns.
