# Literature notes: fusion / MoE / time-frequency / domain-adversarial EEG seizure work
Source: subagent report, 2026-11-20. Pages were read through a summarising fetch tool; several are abstract-only.
STATUS: LEADS ONLY - every entry must be opened and checked by hand before it is cited. Not exhaustive: IEEE Xplore, Scopus,
Web of Science, ScienceDirect, SpringerLink and Google Scholar were NOT accessible.

| # | Paper (ID) | What it does (as read) | Gate on expert confidence? | GRL? | Data / protocol | Read depth |
|---|---|---|---|---|---|---|
| 1 | Chowdhury & Hossain 2026, ConvNeXt-BiLSTM, arXiv 2609.22141 | CWT-ConvNeXt + raw BiLSTM, concat | no | not stated | CHB-MIT 14 subj, subject-wise + LOSO; LOSO acc 97.51 | abstract |
| 2 | Wang et al., Brain Sci 15(5):509, 2025 (10.3390/brainsci15050509) | CNN(CWT phase)+ViT(CWT power), concat | no | no | CHB-MIT, mostly patient-specific; threshold tuned on eval data | full text |
| 3 | Khan et al., Sensors 23(23):9572, 2023 | stats + CWT autoencoder, LSTM | no | no | Bonn single channel (leakage-prone) | full text |
| 4 | Yuan et al., Brain Sci 14(8):839, 2024 | DenseNet+ViT, softmax attention fusion | no (input-only) | no | CHB-MIT patient-specific prediction | full text |
| 5 | Hernandez-Nava et al., Sensors 24(3):716, 2024 | 7 parallel CNN + ECA | no | no | Bonn | full text |
| 6 | Ye et al., Front Neurosci 19:1693079, 2025 | ResNet-34 + multi-scale + attention | no | no | CHB-MIT LOSO acc 78.71+-13.06 | full text |
| 7 | Chen et al., arXiv 2402.09424 (ISCAS 2024) | spiking Conformer | n/a | no | CHB-MIT | abstract |
| 8 | Peh et al., arXiv 2208.00025 | CNN-transformer, belief matching | n/a | no | TUH-SZ train, 5 external test sets | abstract |
| 9 | Zhang et al., arXiv 1909.10868 (IEEE JBHI) | adversarial representation learning | not stated | yes (mechanism not stated) | TUH, patient-independent | abstract |
| 10 | Yang et al., Front Comput Neurosci 17:1195334, 2023 | multi-branch temporal conv + feature separation | no | yes (GRL, lambda 0.1) | TUH 14 subj LOSO; acc 85.7+-4.6; DANN-only 74.8; notes instability | full text |
| 11 | Tazaki et al., EMBC 2025, arXiv 2505.15203 | domain-adversarial CNN + BiLSTM | no | yes | 20 focal patients (dataset not stated) | abstract |
| 12 | Xu & Zheng, Sensors 26(3):938, 2026 | channel ResNet + BiLSTM + GRL | no | yes | neonatal Helsinki, 30 selected subj | full text |
| 13 | Bakhtiarvand et al., arXiv 2607.21384, 2026 | multimodal pretraining | n/a | not stated | CHB-MIT LOSO 19 subj, bal. acc 0.558 | abstract |
| 14 | Chen et al., CLSP-REQA, arXiv 2606.00074, 2026 | Mamba-BiLSTM + quality-gated confidence | gate on signal quality, not expert confidence | not stated | CHB-MIT cross-patient, prediction | abstract |
| 15 | Du et al., Mixture of Experts for seizure subtype, IEEE TNSRE 31:4781, 2023 | MoE, subtype classification | gate not stated | not stated | cross-subject | repo page only |
| - | BF-EML, AAAI 2026 (evidential multi-view); Zhou-group BSPC 2024 patient-adversarial | uncertainty-aware multi-view / patient-adversarial | unverified | unverified | - | snippets only, NOT read |

Closest to this project: #10 (multi-branch + GRL, no expert gate), #11/#12 (GRL only), BF-EML (uncertainty-based multi-view fusion, unread),
#14 (confidence gating on signal quality, prediction). No paper found that has BOTH a gate conditioned on each expert's own
confidence AND a gradient-reversal patient-adversarial head for seizure detection (absence in a limited search only).

Evaluation caveats seen: many headline numbers use patient-specific or segment splits; strict LOSO numbers are much lower (#6: 78.7+-13.1 on CHB-MIT).
Suggested baselines for a fair test of the gap: best single expert, mean-probability ensemble, attention fusion WITHOUT confidence input, GRL-only model.
