# Prior-art check for NeuroTrans-Net (2026-11-20). Limited search: 5 queries + 3 papers read. NOT exhaustive.

| Component in this project | Already published? | Evidence read |
|---|---|---|
| Gradient-reversal / domain-adversarial training for inter-patient seizure detection | YES | Tazaki et al. EMBC 2025 (arXiv:2505.15203; abstract only - dataset/protocol not stated); other hits not read |
| STFT/CWT time-frequency branch + raw-signal branch fusion on CHB-MIT | YES (STFT+raw, onset *prediction*) | Hariharan et al. 2026 (arXiv:2606.02166); CWT/STFT CNN-ViT paper in search results (not read) |
| Conformer / convolution-transformer for EEG, spatial channel attention, inception/dilated convs | Components YES, individually | search results only (DBConformer, CPRSCA-ResNet, lightweight conv-transformer) - not read |
| Learned confidence-conditioned gate over 4 experts + GRL on the fused embedding, LOPO with same-subject exclusion | NOT FOUND in this search (absence of evidence != evidence of absence) | needs a broader search (IEEE Xplore, Scopus, Google Scholar) before any claim |
| chb01/chb21 same subject; segment/subject leakage matters | Known | PhysioNet chb21 page; Kartali et al. 2026 (read); Brookshire et al. 2024 |

Consequence for claims: no single technique here is novel. Do not claim novelty of the parts. A claim about the specific
combination is allowed only as "to the best of our search we found no prior work combining ...", and only if a broader
search confirms it AND the data show a benefit. Otherwise the contribution is the leakage-safe benchmark + controlled ablations.
