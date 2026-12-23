# DS-CAOF experiment plan (written BEFORE any DS-CAOF run; not part of PREREG.md, which is unchanged)

Status: **exploratory / new protocol**. Same cleaned APTOS splits, same near-copy exclusions, same 15 epochs, AdamW wd 0.01, OneCycle, bs 32, bf16, flips+rot90,
class-weighted (inverse-frequency) loss weights from TRAIN labels, ImageNet normalisation, best-val-QWK epoch, test/IDRiD/DDR evaluated once afterwards.
Differences from the main grid (all forced by the architectures): **256 px** input (SwinV2-T window 8 needs 256; the 384 cache is area-resized on the GPU), one LR grid of
{3e-5, 1e-4, 3e-4, 1e-3} (one more low value because pretrained transformers often prefer small LRs), tie rule as before (<=0.005 -> smaller LR). No progressive unfreezing.

Arms (crop preprocessing unless stated). Baselines use class-weighted CE.
 - B1 resnet50, B2 swinv2_tiny, B3 convnextv2_tiny (single-stream, the DS-CAOF streams alone), B4 fastvit_sa12 (single-stream light model; our reading of "lighter variant" -- there is no DS-CAOF-light)
 - F1 dscaof-concat (CE)  vs  F2 dscaof-cross (CE)               -> fusion effect (same streams, projections, heads)
 - L1 dscaof-cross + focal, L2 + focal+CORAL (lambda 0.5), L3 + focal+soft-QWK (lambda 0.5), vs F2 (CE) -> loss effect
 - P: dscaof-cross with the loss chosen by VALIDATION QWK among {CE, L1, L2, L3} (seed-0 tuning cells) on raw, clahe, ben, clahe_ben (crop already in the loss arms),
      each at the LR selected for the crop cell (no separate tuning) -> preprocessing effect
Seeds 0-4 per arm. Tuning: seed 0, all 4 LRs, validation only, APTOS test/IDRiD/DDR never loaded.

Pre-declared comparisons (paired by seed; image bootstrap B=2000 + seed-level t-interval; "distinguishable" requires BOTH intervals to exclude 0; no multiplicity claim beyond Holm over the listed families):
 1. F2 vs best single-stream baseline among B1-B3 (by mean validation QWK), 3 metrics: APTOS test QWK, IDRiD QWK, DDR QWK
 2. F2 vs F1 (fusion);   3. L1/L2/L3 vs F2 (loss);   4. P variants vs crop (preprocessing)
 Also reported: macro-F1, acc, referable recall, ECE, Brier, params, FLOPs (torch FlopCounterMode, 1x3x256x256), train seconds.
Hypotheses (not asserted): H1 cross-attention gives higher QWK than concat; H2 DS-CAOF beats its strongest single stream. We expect small effects (<~0.01 QWK on APTOS) and
will report null results as such. Success is NOT defined as "DS-CAOF wins".
Known limits declared in advance: one resolution; LR grid may still sit on an edge; hidden-test selection is impossible (APTOS test used once); DDR/IDRiD are zero-shot only.
