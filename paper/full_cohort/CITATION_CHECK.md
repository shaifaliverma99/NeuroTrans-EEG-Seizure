# Citation check (2026-12-01)

Each claim that cites a paper was compared with that paper's abstract (from Crossref) where one exists. "Abstract only" means the full text was not read.

| Claim in our paper | Source | Status |
|---|---|---|
| Epilepsy is diagnosed from, among other criteria, at least two unprovoked seizures >24 h apart | Fisher 2014 | **Fixed.** Earlier wording ("defined by recurrent unprovoked seizures") was looser than the source; abstract matches the new wording. |
| Same-patient segments in train and test inflate scores | Brookshire 2024 | Matches abstract (segment-based splits leak subject-specific patterns). |
| Guidelines/standards for testing and scoring seizure detectors exist | Beniczky 2018; Dan 2025 (SzCORE) | Match abstracts. |
| Seizure detection is widely studied | Siddiqui 2020 (review) | **Softened** from "could help review long recordings" to "widely studied". Abstract confirms a review of ML seizure detection. |
| Scoring of events affects reported performance | Temko 2011 | **Softened.** Abstract not available; only the title ("Performance assessment for EEG-based neonatal seizure detectors") was checked. Note: neonatal setting. |
| PR plots preferred for imbalanced data / ROC not distorted | Saito 2015 / Richardson 2024 | Titles match the two opposing views; abstracts not in Crossref. **Fixed** earlier: Richardson is now cited as the counter-view. |
| Cross-subject detection via transfer learning / domain adaptation | Zhang 2020; Wang 2024 | Match abstracts (detection). |
| Cross-subject domain adaptation | Jemal 2024 | **Fixed.** The paper is about seizure *prediction*, not detection; the text now says so. |
| Removing patient identity with adversarial / feature-separation training | Yang 2023; Zhang 2024 (BSPC) | Yang: abstract only, matches. Zhang: no abstract, title ("patient-adversarial neural network") only. |
| Ali et al. numbers (75.34 %, SD 32.86, 4.79 /h; 24 subjects) | Ali 2024 | Full text read earlier; abstract consistent. |
| Chung et al. ranges (80.1-100 %, 0.64-1.13 /h; single-channel focal-onset) | Chung 2026 | Abstract only, matches. |
| Confidence-gated fusion of waveform / STFT / CWT; balanced set of 2,598 windows; LOPO balanced accuracy 96.1-97.3 % (gated variants, Table 13) | Ahmad 2026 | **Full text read (2026-12-01).** Claims in our papers match the text: pretrained CNN experts, MLP fusion with a confidence rule, seizure-containing recordings only, artefact/ambiguity filtering and balancing before splitting, no false-alarm / AUPRC / event metrics found. |
| Dataset, tools and methods (CHB-MIT, MNE, RF, SVM, GRU, TCN, SE, focal loss, Conformer, CWT, Wilcoxon) | Goldberger 2000; Shoeb 2009; Gramfort 2013; Breiman 2001; Cortes 1995; Cho 2014; Lea 2017; Hu 2018; Lin 2017; Gulati 2020; Torrence 1998; Wilcoxon 1945; Lawhern 2018; Schirrmeister 2017; Ganin 2016 | Metadata verified in Crossref (JMLR / MIT thesis checked by record). These are cited for the method they introduced, not for results. |

Still open: Temko 2011 and Saito 2015 full text if the exact wording matters; a systematic literature search.
