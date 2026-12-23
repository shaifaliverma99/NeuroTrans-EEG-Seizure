# DR pre-registration (NOT YET RUN)
Written 2026-12-23 before any experiment. Deposit on OSF/Zenodo before running for a third-party timestamp.

* Primary endpoint: paired difference in external-set QWK drop, preprocessing variant vs raw, same model and seed;
  95% bootstrap CI over images, averaged over seeds. Claim an effect only if the CI excludes 0.
* RQ-C endpoint: energy-in-mask difference between architectures on IDRiD images with lesion masks, matched on QWK;
  claim only if it exceeds the seed-to-seed spread and beats the random and centre-prior baselines.
* Multiplicity: 4 preprocessing variants vs raw -> Holm correction; report uncorrected as well.
* Tuning: learning rate {1e-4,3e-4,1e-3} x 1 schedule, same grid for every model, chosen on APTOS validation only.
* Deviations from this file must be listed in the paper.
