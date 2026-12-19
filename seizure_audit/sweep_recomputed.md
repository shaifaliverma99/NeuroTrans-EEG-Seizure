## Mean balanced accuracy over patients (%)

| setting | rf | knn | svm | cnn1d | trivial_ll |
|---|---|---|---|---|---|
| rand | 86.0 | 84.9 | 85.0 | 83.8 | 79.8 |
| filt_default | 93.9 | 94.9 | 94.5 | 94.5 | 93.2 |
| rank_only | 91.5 | 91.4 | 92.6 | 92.9 | 88.1 |
| amb_nomad_best | 93.9 | 94.9 | 94.5 | 94.6 | 93.4 |
| mad2_best | 94.0 | 94.8 | 94.4 | 93.9 | 93.0 |
| mad5_best | 93.9 | 95.1 | 94.5 | 94.3 | 93.4 |
| amb_mad35_random | 91.6 | 91.7 | 91.6 | 87.4 | 88.0 |
| amb_nomad_random | 91.7 | 91.7 | 91.5 | 87.6 | 87.9 |

## Gap to `rand` (points), paired over patients

| setting | model | n | mean gap | 95% CI | Wilcoxon p | patients up |
|---|---|---|---|---|---|---|
| filt_default | rf | 20 | +7.89 | [+5.61, +10.16] | 0.0000 | 19/20 |
| filt_default | knn | 20 | +9.98 | [+7.86, +12.20] | 0.0000 | 20/20 |
| filt_default | svm | 20 | +9.48 | [+6.92, +12.17] | 0.0000 | 19/20 |
| filt_default | cnn1d | 20 | +10.65 | [+7.68, +13.67] | 0.0000 | 20/20 |
| rank_only | rf | 20 | +5.54 | [+4.00, +7.34] | 0.0000 | 20/20 |
| rank_only | knn | 20 | +6.48 | [+4.77, +8.25] | 0.0000 | 19/20 |
| rank_only | svm | 20 | +7.57 | [+5.69, +9.67] | 0.0000 | 20/20 |
| rank_only | cnn1d | 20 | +9.04 | [+6.86, +11.29] | 0.0000 | 20/20 |
| amb_nomad_best | rf | 20 | +7.87 | [+5.66, +10.20] | 0.0000 | 19/20 |
| amb_nomad_best | knn | 20 | +10.04 | [+7.99, +12.11] | 0.0000 | 20/20 |
| amb_nomad_best | svm | 20 | +9.45 | [+6.85, +12.14] | 0.0000 | 19/20 |
| amb_nomad_best | cnn1d | 20 | +10.73 | [+7.80, +13.73] | 0.0000 | 20/20 |
| mad2_best | rf | 20 | +7.97 | [+5.71, +10.24] | 0.0000 | 19/20 |
| mad2_best | knn | 20 | +9.90 | [+7.59, +12.11] | 0.0000 | 19/20 |
| mad2_best | svm | 20 | +9.39 | [+6.87, +12.10] | 0.0000 | 19/20 |
| mad2_best | cnn1d | 20 | +10.06 | [+7.51, +12.78] | 0.0000 | 20/20 |
| mad5_best | rf | 20 | +7.85 | [+5.60, +10.13] | 0.0000 | 19/20 |
| mad5_best | knn | 20 | +10.20 | [+8.09, +12.31] | 0.0000 | 20/20 |
| mad5_best | svm | 20 | +9.48 | [+6.94, +12.13] | 0.0000 | 19/20 |
| mad5_best | cnn1d | 20 | +10.47 | [+7.65, +13.47] | 0.0000 | 20/20 |
| amb_mad35_random | rf | 20 | +5.59 | [+4.01, +7.36] | 0.0000 | 20/20 |
| amb_mad35_random | knn | 20 | +6.80 | [+5.17, +8.60] | 0.0000 | 20/20 |
| amb_mad35_random | svm | 20 | +6.53 | [+4.79, +8.34] | 0.0000 | 20/20 |
| amb_mad35_random | cnn1d | 20 | +3.54 | [+1.44, +5.71] | 0.0056 | 15/20 |
| amb_nomad_random | rf | 20 | +5.70 | [+4.16, +7.41] | 0.0000 | 20/20 |
| amb_nomad_random | knn | 20 | +6.83 | [+5.24, +8.44] | 0.0000 | 20/20 |
| amb_nomad_random | svm | 20 | +6.52 | [+4.92, +8.26] | 0.0000 | 20/20 |
| amb_nomad_random | cnn1d | 20 | +3.77 | [+1.89, +5.84] | 0.0012 | 16/20 |

Rule 1 (gap CI excludes 0 in >=3/4 models for every plausible setting): True
Rule 2 (spread across plausible settings > 5 points in >=2 models): False  (models with spread>5: 1)
Rule 4: trivial_ll on filt_default = 93.2%, best of four = 94.9% -> within 3 points: True
