# Submission Readiness Report - DR preprocessing study

Runs found: **100/100**; seeds used per model: MobileNetV3-L=5, ResNet-50=5, ViT-S/16=5, Hybrid (MNv3+TF)=5; image-bootstrap resamples: 2000. **Grid complete.**

## Table - APTOS held-out test: mean +- sd over seeds [95% image-bootstrap CI of the seed mean]

| model | variant | QWK | Macro-F1 | Accuracy | AUC (ref. DR) | Recall (grade>=2) |
|---|---|---|---|---|---|---|
| MobileNetV3-L | raw | 0.889 +- 0.008 [0.863, 0.912] | 0.693 +- 0.027 [0.645, 0.734] | 0.848 +- 0.018 [0.821, 0.874] | 0.986 +- 0.002 [0.978, 0.992] | 0.946 +- 0.011 [0.918, 0.969] |
| MobileNetV3-L | crop | 0.887 +- 0.009 [0.861, 0.910] | 0.676 +- 0.019 [0.628, 0.718] | 0.834 +- 0.012 [0.806, 0.860] | 0.987 +- 0.002 [0.980, 0.993] | 0.912 +- 0.020 [0.878, 0.940] |
| MobileNetV3-L | clahe | 0.865 +- 0.007 [0.839, 0.888] | 0.640 +- 0.023 [0.593, 0.682] | 0.810 +- 0.017 [0.779, 0.839] | 0.985 +- 0.003 [0.977, 0.992] | 0.893 +- 0.022 [0.858, 0.925] |
| MobileNetV3-L | ben | 0.895 +- 0.012 [0.872, 0.916] | 0.675 +- 0.025 [0.629, 0.717] | 0.839 +- 0.016 [0.811, 0.865] | 0.986 +- 0.002 [0.978, 0.993] | 0.934 +- 0.032 [0.909, 0.956] |
| MobileNetV3-L | clahe_ben | 0.866 +- 0.011 [0.837, 0.891] | 0.636 +- 0.016 [0.585, 0.679] | 0.815 +- 0.019 [0.784, 0.842] | 0.984 +- 0.002 [0.976, 0.991] | 0.907 +- 0.025 [0.875, 0.938] |
| ResNet-50 | raw | 0.891 +- 0.013 [0.865, 0.915] | 0.699 +- 0.017 [0.649, 0.739] | 0.838 +- 0.013 [0.811, 0.864] | 0.987 +- 0.001 [0.980, 0.993] | 0.903 +- 0.030 [0.870, 0.934] |
| ResNet-50 | crop | 0.888 +- 0.015 [0.863, 0.911] | 0.677 +- 0.020 [0.630, 0.719] | 0.824 +- 0.013 [0.796, 0.852] | 0.987 +- 0.002 [0.980, 0.993] | 0.888 +- 0.028 [0.851, 0.921] |
| ResNet-50 | clahe | 0.893 +- 0.001 [0.866, 0.919] | 0.707 +- 0.013 [0.660, 0.747] | 0.849 +- 0.008 [0.822, 0.875] | 0.988 +- 0.002 [0.981, 0.993] | 0.902 +- 0.026 [0.867, 0.934] |
| ResNet-50 | ben | 0.892 +- 0.014 [0.868, 0.914] | 0.685 +- 0.017 [0.636, 0.726] | 0.836 +- 0.011 [0.808, 0.862] | 0.989 +- 0.001 [0.983, 0.994] | 0.927 +- 0.018 [0.896, 0.953] |
| ResNet-50 | clahe_ben | 0.885 +- 0.004 [0.860, 0.909] | 0.667 +- 0.005 [0.619, 0.711] | 0.822 +- 0.006 [0.793, 0.850] | 0.985 +- 0.004 [0.977, 0.992] | 0.891 +- 0.020 [0.853, 0.923] |
| ViT-S/16 | raw | 0.876 +- 0.020 [0.849, 0.899] | 0.649 +- 0.054 [0.604, 0.688] | 0.809 +- 0.043 [0.781, 0.836] | 0.985 +- 0.002 [0.978, 0.991] | 0.918 +- 0.015 [0.885, 0.948] |
| ViT-S/16 | crop | 0.891 +- 0.009 [0.866, 0.913] | 0.696 +- 0.030 [0.649, 0.736] | 0.837 +- 0.027 [0.810, 0.864] | 0.988 +- 0.001 [0.982, 0.994] | 0.939 +- 0.011 [0.910, 0.964] |
| ViT-S/16 | clahe | 0.894 +- 0.013 [0.870, 0.915] | 0.693 +- 0.029 [0.649, 0.732] | 0.845 +- 0.013 [0.819, 0.870] | 0.989 +- 0.004 [0.982, 0.994] | 0.949 +- 0.008 [0.922, 0.971] |
| ViT-S/16 | ben | 0.899 +- 0.006 [0.873, 0.923] | 0.700 +- 0.023 [0.653, 0.741] | 0.851 +- 0.013 [0.823, 0.876] | 0.990 +- 0.001 [0.985, 0.995] | 0.943 +- 0.013 [0.914, 0.968] |
| ViT-S/16 | clahe_ben | 0.901 +- 0.009 [0.878, 0.921] | 0.668 +- 0.024 [0.622, 0.709] | 0.822 +- 0.016 [0.794, 0.850] | 0.989 +- 0.001 [0.983, 0.995] | 0.949 +- 0.013 [0.919, 0.975] |
| Hybrid (MNv3+TF) | raw | 0.893 +- 0.007 [0.864, 0.917] | 0.683 +- 0.016 [0.632, 0.727] | 0.839 +- 0.012 [0.810, 0.865] | 0.987 +- 0.001 [0.979, 0.994] | 0.934 +- 0.017 [0.901, 0.961] |
| Hybrid (MNv3+TF) | crop | 0.895 +- 0.018 [0.871, 0.916] | 0.668 +- 0.026 [0.620, 0.712] | 0.827 +- 0.021 [0.798, 0.854] | 0.987 +- 0.002 [0.979, 0.994] | 0.914 +- 0.051 [0.881, 0.943] |
| Hybrid (MNv3+TF) | clahe | 0.886 +- 0.006 [0.857, 0.910] | 0.693 +- 0.011 [0.643, 0.737] | 0.838 +- 0.010 [0.811, 0.865] | 0.988 +- 0.002 [0.981, 0.994] | 0.880 +- 0.024 [0.840, 0.916] |
| Hybrid (MNv3+TF) | ben | 0.885 +- 0.009 [0.859, 0.908] | 0.658 +- 0.014 [0.607, 0.701] | 0.819 +- 0.012 [0.789, 0.847] | 0.988 +- 0.001 [0.980, 0.994] | 0.880 +- 0.027 [0.840, 0.916] |
| Hybrid (MNv3+TF) | clahe_ben | 0.880 +- 0.013 [0.853, 0.904] | 0.647 +- 0.018 [0.596, 0.691] | 0.813 +- 0.012 [0.782, 0.844] | 0.985 +- 0.001 [0.977, 0.992] | 0.895 +- 0.035 [0.859, 0.926] |

## Table - DDR zero-shot external (n=3725): mean +- sd over seeds [95% image-bootstrap CI of the seed mean]

| model | variant | QWK | Macro-F1 | Accuracy | AUC (ref. DR) | Recall (grade>=2) |
|---|---|---|---|---|---|---|
| MobileNetV3-L | raw | 0.454 +- 0.079 [0.432, 0.476] | 0.340 +- 0.028 [0.323, 0.358] | 0.567 +- 0.016 [0.552, 0.581] | 0.812 +- 0.021 [0.800, 0.824] | 0.263 +- 0.066 [0.246, 0.281] |
| MobileNetV3-L | crop | 0.547 +- 0.031 [0.523, 0.570] | 0.388 +- 0.019 [0.370, 0.406] | 0.598 +- 0.008 [0.584, 0.612] | 0.844 +- 0.051 [0.834, 0.855] | 0.340 +- 0.023 [0.321, 0.361] |
| MobileNetV3-L | clahe | 0.477 +- 0.038 [0.453, 0.502] | 0.355 +- 0.022 [0.337, 0.372] | 0.570 +- 0.011 [0.555, 0.584] | 0.832 +- 0.017 [0.821, 0.845] | 0.274 +- 0.023 [0.256, 0.293] |
| MobileNetV3-L | ben | 0.542 +- 0.037 [0.518, 0.566] | 0.390 +- 0.023 [0.370, 0.407] | 0.592 +- 0.014 [0.578, 0.606] | 0.853 +- 0.027 [0.842, 0.864] | 0.332 +- 0.019 [0.312, 0.353] |
| MobileNetV3-L | clahe_ben | 0.506 +- 0.031 [0.481, 0.530] | 0.374 +- 0.018 [0.355, 0.391] | 0.581 +- 0.009 [0.567, 0.596] | 0.785 +- 0.030 [0.772, 0.799] | 0.314 +- 0.028 [0.293, 0.333] |
| ResNet-50 | raw | 0.394 +- 0.026 [0.368, 0.420] | 0.317 +- 0.012 [0.299, 0.334] | 0.552 +- 0.012 [0.537, 0.566] | 0.791 +- 0.038 [0.777, 0.803] | 0.219 +- 0.023 [0.203, 0.236] |
| ResNet-50 | crop | 0.452 +- 0.011 [0.426, 0.479] | 0.333 +- 0.015 [0.315, 0.352] | 0.564 +- 0.007 [0.549, 0.578] | 0.801 +- 0.028 [0.789, 0.814] | 0.262 +- 0.019 [0.244, 0.282] |
| ResNet-50 | clahe | 0.453 +- 0.031 [0.429, 0.479] | 0.353 +- 0.025 [0.333, 0.372] | 0.573 +- 0.014 [0.559, 0.588] | 0.826 +- 0.009 [0.814, 0.839] | 0.267 +- 0.041 [0.249, 0.287] |
| ResNet-50 | ben | 0.505 +- 0.040 [0.481, 0.530] | 0.371 +- 0.017 [0.353, 0.390] | 0.584 +- 0.015 [0.569, 0.598] | 0.875 +- 0.020 [0.865, 0.885] | 0.299 +- 0.033 [0.280, 0.320] |
| ResNet-50 | clahe_ben | 0.524 +- 0.021 [0.500, 0.549] | 0.381 +- 0.009 [0.361, 0.402] | 0.588 +- 0.009 [0.574, 0.603] | 0.843 +- 0.012 [0.832, 0.855] | 0.307 +- 0.023 [0.287, 0.327] |
| ViT-S/16 | raw | 0.468 +- 0.056 [0.444, 0.492] | 0.343 +- 0.016 [0.324, 0.361] | 0.562 +- 0.008 [0.547, 0.576] | 0.858 +- 0.008 [0.847, 0.868] | 0.287 +- 0.035 [0.269, 0.307] |
| ViT-S/16 | crop | 0.514 +- 0.051 [0.490, 0.538] | 0.371 +- 0.015 [0.349, 0.392] | 0.587 +- 0.012 [0.572, 0.602] | 0.861 +- 0.008 [0.850, 0.872] | 0.317 +- 0.030 [0.297, 0.338] |
| ViT-S/16 | clahe | 0.550 +- 0.032 [0.527, 0.574] | 0.399 +- 0.018 [0.378, 0.420] | 0.608 +- 0.005 [0.594, 0.622] | 0.869 +- 0.003 [0.859, 0.880] | 0.360 +- 0.023 [0.339, 0.381] |
| ViT-S/16 | ben | 0.522 +- 0.022 [0.497, 0.545] | 0.364 +- 0.013 [0.346, 0.382] | 0.585 +- 0.014 [0.571, 0.599] | 0.871 +- 0.014 [0.860, 0.881] | 0.311 +- 0.021 [0.291, 0.331] |
| ViT-S/16 | clahe_ben | 0.597 +- 0.018 [0.576, 0.620] | 0.421 +- 0.021 [0.400, 0.442] | 0.605 +- 0.018 [0.591, 0.619] | 0.879 +- 0.010 [0.868, 0.889] | 0.379 +- 0.031 [0.358, 0.401] |
| Hybrid (MNv3+TF) | raw | 0.361 +- 0.089 [0.337, 0.384] | 0.290 +- 0.025 [0.273, 0.307] | 0.540 +- 0.012 [0.525, 0.555] | 0.817 +- 0.038 [0.805, 0.829] | 0.206 +- 0.062 [0.190, 0.222] |
| Hybrid (MNv3+TF) | crop | 0.525 +- 0.028 [0.502, 0.549] | 0.381 +- 0.018 [0.363, 0.399] | 0.590 +- 0.020 [0.576, 0.604] | 0.855 +- 0.046 [0.846, 0.866] | 0.328 +- 0.030 [0.308, 0.348] |
| Hybrid (MNv3+TF) | clahe | 0.507 +- 0.018 [0.483, 0.530] | 0.363 +- 0.007 [0.344, 0.381] | 0.577 +- 0.007 [0.562, 0.591] | 0.846 +- 0.018 [0.837, 0.857] | 0.267 +- 0.022 [0.249, 0.286] |
| Hybrid (MNv3+TF) | ben | 0.512 +- 0.027 [0.488, 0.538] | 0.370 +- 0.015 [0.350, 0.390] | 0.579 +- 0.009 [0.564, 0.593] | 0.843 +- 0.023 [0.831, 0.854] | 0.291 +- 0.022 [0.271, 0.312] |
| Hybrid (MNv3+TF) | clahe_ben | 0.520 +- 0.054 [0.496, 0.543] | 0.371 +- 0.028 [0.352, 0.390] | 0.580 +- 0.020 [0.565, 0.595] | 0.802 +- 0.037 [0.790, 0.816] | 0.310 +- 0.048 [0.291, 0.330] |

## Domain shift: QWK(APTOS test) - QWK(DDR)

| model | variant | APTOS QWK | DDR QWK | drop +- sd [95% CI] |
|---|---|---|---|---|
| MobileNetV3-L | raw | 0.889 | 0.454 | 0.436 +- 0.083 [0.400, 0.468] |
| MobileNetV3-L | crop | 0.887 | 0.547 | 0.340 +- 0.032 [0.304, 0.371] |
| MobileNetV3-L | clahe | 0.865 | 0.477 | 0.388 +- 0.038 [0.353, 0.422] |
| MobileNetV3-L | ben | 0.895 | 0.542 | 0.352 +- 0.044 [0.317, 0.384] |
| MobileNetV3-L | clahe_ben | 0.866 | 0.506 | 0.360 +- 0.041 [0.321, 0.395] |
| ResNet-50 | raw | 0.891 | 0.394 | 0.497 +- 0.034 [0.457, 0.531] |
| ResNet-50 | crop | 0.888 | 0.452 | 0.436 +- 0.024 [0.399, 0.472] |
| ResNet-50 | clahe | 0.893 | 0.453 | 0.440 +- 0.030 [0.400, 0.476] |
| ResNet-50 | ben | 0.892 | 0.505 | 0.387 +- 0.042 [0.351, 0.420] |
| ResNet-50 | clahe_ben | 0.885 | 0.524 | 0.361 +- 0.022 [0.325, 0.396] |
| ViT-S/16 | raw | 0.876 | 0.468 | 0.407 +- 0.064 [0.372, 0.440] |
| ViT-S/16 | crop | 0.891 | 0.514 | 0.377 +- 0.057 [0.342, 0.410] |
| ViT-S/16 | clahe | 0.894 | 0.550 | 0.344 +- 0.043 [0.311, 0.376] |
| ViT-S/16 | ben | 0.899 | 0.522 | 0.377 +- 0.024 [0.342, 0.410] |
| ViT-S/16 | clahe_ben | 0.901 | 0.597 | 0.303 +- 0.018 [0.271, 0.333] |
| Hybrid (MNv3+TF) | raw | 0.893 | 0.361 | 0.532 +- 0.094 [0.495, 0.566] |
| Hybrid (MNv3+TF) | crop | 0.895 | 0.525 | 0.370 +- 0.030 [0.335, 0.403] |
| Hybrid (MNv3+TF) | clahe | 0.886 | 0.507 | 0.380 +- 0.015 [0.342, 0.413] |
| Hybrid (MNv3+TF) | ben | 0.885 | 0.512 | 0.372 +- 0.028 [0.334, 0.406] |
| Hybrid (MNv3+TF) | clahe_ben | 0.880 | 0.520 | 0.360 +- 0.045 [0.323, 0.395] |

Average drop over all 20 cells: **0.391** (95% CI of the average 0.357 to 0.420). Every cell shows a positive drop.

## Do preprocessing variants differ from raw beyond noise?

PRE-REGISTERED reference (raw). PRIMARY-labelled endpoint = change in QWK drop vs the reference (negative = better transfer). 'Distinguishable' needs image-CI and seed-level CI both excluding 0 and Holm p < .05 (primary).

| model | endpoint | variant | delta | 95% image CI | p | p Holm | seed-level 95% CI | seeds delta>0 | distinguishable |
|---|---|---|---|---|---|---|---|---|---|
| MobileNetV3-L | drop_qwk (PRIMARY) | crop | -0.095 | [-0.114, -0.077] | 0.001 | 0.004 | [-0.209, +0.018] | 1/5 | no |
| MobileNetV3-L | drop_qwk (PRIMARY) | clahe | -0.047 | [-0.067, -0.028] | 0.001 | 0.004 | [-0.158, +0.064] | 1/5 | no |
| MobileNetV3-L | drop_qwk (PRIMARY) | ben | -0.083 | [-0.105, -0.062] | 0.001 | 0.004 | [-0.192, +0.026] | 1/5 | no |
| MobileNetV3-L | drop_qwk (PRIMARY) | clahe_ben | -0.076 | [-0.101, -0.051] | 0.001 | 0.004 | [-0.179, +0.027] | 0/5 | no |
| MobileNetV3-L | aptos_test_qwk (secondary) | crop | -0.002 | [-0.015, +0.010] | 0.776 | 0.936 | [-0.012, +0.008] | 2/5 | no |
| MobileNetV3-L | aptos_test_qwk (secondary) | clahe | -0.024 | [-0.039, -0.010] | 0.002 | 0.008 | [-0.033, -0.015] | 0/5 | YES |
| MobileNetV3-L | aptos_test_qwk (secondary) | ben | +0.005 | [-0.009, +0.020] | 0.468 | 0.936 | [-0.016, +0.027] | 2/5 | no |
| MobileNetV3-L | aptos_test_qwk (secondary) | clahe_ben | -0.024 | [-0.044, -0.004] | 0.019 | 0.057 | [-0.042, -0.005] | 0/5 | YES |
| MobileNetV3-L | ddr_qwk (secondary) | crop | +0.093 | [+0.079, +0.107] | 0.001 | 0.004 | [-0.021, +0.208] | 4/5 | no |
| MobileNetV3-L | ddr_qwk (secondary) | clahe | +0.023 | [+0.009, +0.036] | 0.001 | 0.004 | [-0.080, +0.127] | 3/5 | no |
| MobileNetV3-L | ddr_qwk (secondary) | ben | +0.089 | [+0.072, +0.104] | 0.001 | 0.004 | [-0.011, +0.189] | 5/5 | no |
| MobileNetV3-L | ddr_qwk (secondary) | clahe_ben | +0.052 | [+0.037, +0.068] | 0.001 | 0.004 | [-0.044, +0.149] | 4/5 | no |
| ResNet-50 | drop_qwk (PRIMARY) | crop | -0.061 | [-0.079, -0.042] | 0.001 | 0.004 | [-0.119, -0.003] | 1/5 | YES |
| ResNet-50 | drop_qwk (PRIMARY) | clahe | -0.057 | [-0.077, -0.036] | 0.001 | 0.004 | [-0.129, +0.015] | 1/5 | no |
| ResNet-50 | drop_qwk (PRIMARY) | ben | -0.111 | [-0.131, -0.089] | 0.001 | 0.004 | [-0.180, -0.041] | 0/5 | YES |
| ResNet-50 | drop_qwk (PRIMARY) | clahe_ben | -0.136 | [-0.158, -0.112] | 0.001 | 0.004 | [-0.185, -0.087] | 0/5 | YES |
| ResNet-50 | aptos_test_qwk (secondary) | crop | -0.003 | [-0.014, +0.008] | 0.610 | 1.000 | [-0.029, +0.023] | 3/5 | no |
| ResNet-50 | aptos_test_qwk (secondary) | clahe | +0.002 | [-0.013, +0.017] | 0.785 | 1.000 | [-0.014, +0.018] | 4/5 | no |
| ResNet-50 | aptos_test_qwk (secondary) | ben | +0.000 | [-0.012, +0.014] | 0.888 | 1.000 | [-0.012, +0.013] | 3/5 | no |
| ResNet-50 | aptos_test_qwk (secondary) | clahe_ben | -0.006 | [-0.019, +0.009] | 0.409 | 1.000 | [-0.025, +0.013] | 3/5 | no |
| ResNet-50 | ddr_qwk (secondary) | crop | +0.058 | [+0.043, +0.073] | 0.001 | 0.004 | [+0.021, +0.095] | 5/5 | YES |
| ResNet-50 | ddr_qwk (secondary) | clahe | +0.059 | [+0.046, +0.074] | 0.001 | 0.004 | [-0.002, +0.120] | 4/5 | no |
| ResNet-50 | ddr_qwk (secondary) | ben | +0.111 | [+0.094, +0.129] | 0.001 | 0.004 | [+0.048, +0.174] | 5/5 | YES |
| ResNet-50 | ddr_qwk (secondary) | clahe_ben | +0.130 | [+0.111, +0.149] | 0.001 | 0.004 | [+0.098, +0.161] | 5/5 | YES |
| ViT-S/16 | drop_qwk (PRIMARY) | crop | -0.030 | [-0.050, -0.010] | 0.005 | 0.010 | [-0.147, +0.086] | 1/5 | no |
| ViT-S/16 | drop_qwk (PRIMARY) | clahe | -0.064 | [-0.088, -0.039] | 0.001 | 0.004 | [-0.176, +0.048] | 1/5 | no |
| ViT-S/16 | drop_qwk (PRIMARY) | ben | -0.030 | [-0.052, -0.007] | 0.018 | 0.018 | [-0.132, +0.071] | 1/5 | no |
| ViT-S/16 | drop_qwk (PRIMARY) | clahe_ben | -0.104 | [-0.127, -0.079] | 0.001 | 0.004 | [-0.172, -0.036] | 0/5 | YES |
| ViT-S/16 | aptos_test_qwk (secondary) | crop | +0.015 | [-0.000, +0.030] | 0.053 | 0.106 | [-0.015, +0.046] | 4/5 | no |
| ViT-S/16 | aptos_test_qwk (secondary) | clahe | +0.018 | [-0.001, +0.038] | 0.062 | 0.106 | [-0.019, +0.054] | 3/5 | no |
| ViT-S/16 | aptos_test_qwk (secondary) | ben | +0.023 | [+0.006, +0.043] | 0.006 | 0.018 | [-0.004, +0.050] | 4/5 | no |
| ViT-S/16 | aptos_test_qwk (secondary) | clahe_ben | +0.025 | [+0.008, +0.044] | 0.004 | 0.016 | [+0.001, +0.049] | 5/5 | YES |
| ViT-S/16 | ddr_qwk (secondary) | crop | +0.045 | [+0.034, +0.056] | 0.001 | 0.004 | [-0.047, +0.138] | 4/5 | no |
| ViT-S/16 | ddr_qwk (secondary) | clahe | +0.081 | [+0.067, +0.096] | 0.001 | 0.004 | [-0.000, +0.163] | 4/5 | no |
| ViT-S/16 | ddr_qwk (secondary) | ben | +0.053 | [+0.039, +0.068] | 0.001 | 0.004 | [-0.032, +0.138] | 4/5 | no |
| ViT-S/16 | ddr_qwk (secondary) | clahe_ben | +0.129 | [+0.112, +0.146] | 0.001 | 0.004 | [+0.061, +0.197] | 5/5 | YES |
| Hybrid (MNv3+TF) | drop_qwk (PRIMARY) | crop | -0.162 | [-0.185, -0.138] | 0.001 | 0.004 | [-0.282, -0.042] | 0/5 | YES |
| Hybrid (MNv3+TF) | drop_qwk (PRIMARY) | clahe | -0.152 | [-0.177, -0.130] | 0.001 | 0.004 | [-0.266, -0.039] | 0/5 | YES |
| Hybrid (MNv3+TF) | drop_qwk (PRIMARY) | ben | -0.160 | [-0.184, -0.135] | 0.001 | 0.004 | [-0.299, -0.020] | 0/5 | YES |
| Hybrid (MNv3+TF) | drop_qwk (PRIMARY) | clahe_ben | -0.172 | [-0.197, -0.149] | 0.001 | 0.004 | [-0.267, -0.077] | 0/5 | YES |
| Hybrid (MNv3+TF) | aptos_test_qwk (secondary) | crop | +0.003 | [-0.012, +0.021] | 0.789 | 0.832 | [-0.022, +0.027] | 4/5 | no |
| Hybrid (MNv3+TF) | aptos_test_qwk (secondary) | clahe | -0.006 | [-0.022, +0.009] | 0.416 | 0.832 | [-0.017, +0.004] | 1/5 | no |
| Hybrid (MNv3+TF) | aptos_test_qwk (secondary) | ben | -0.008 | [-0.022, +0.007] | 0.271 | 0.813 | [-0.024, +0.008] | 1/5 | no |
| Hybrid (MNv3+TF) | aptos_test_qwk (secondary) | clahe_ben | -0.013 | [-0.027, +0.002] | 0.081 | 0.324 | [-0.033, +0.008] | 1/5 | no |
| Hybrid (MNv3+TF) | ddr_qwk (secondary) | crop | +0.164 | [+0.147, +0.182] | 0.001 | 0.004 | [+0.057, +0.272] | 5/5 | YES |
| Hybrid (MNv3+TF) | ddr_qwk (secondary) | clahe | +0.146 | [+0.130, +0.162] | 0.001 | 0.004 | [+0.038, +0.254] | 5/5 | YES |
| Hybrid (MNv3+TF) | ddr_qwk (secondary) | ben | +0.152 | [+0.132, +0.171] | 0.001 | 0.004 | [+0.027, +0.277] | 5/5 | YES |
| Hybrid (MNv3+TF) | ddr_qwk (secondary) | clahe_ben | +0.159 | [+0.139, +0.179] | 0.001 | 0.004 | [+0.073, +0.245] | 5/5 | YES |

**Primary endpoint result: 8 of 16 variant-vs-raw comparisons are distinguishable from noise.** ResNet-50 crop (-0.061); ResNet-50 ben (-0.111); ResNet-50 clahe_ben (-0.136); ViT-S/16 clahe_ben (-0.104); Hybrid (MNv3+TF) crop (-0.162); Hybrid (MNv3+TF) clahe (-0.152); Hybrid (MNv3+TF) ben (-0.160); Hybrid (MNv3+TF) clahe_ben (-0.172)
Secondary (exploratory, uncorrected across endpoints): 11 of 32 comparisons distinguishable: MobileNetV3-L clahe aptos_test_qwk (-0.024); MobileNetV3-L clahe_ben aptos_test_qwk (-0.024); ResNet-50 crop ddr_qwk (+0.058); ResNet-50 ben ddr_qwk (+0.111); ResNet-50 clahe_ben ddr_qwk (+0.130); ViT-S/16 clahe_ben aptos_test_qwk (+0.025); ViT-S/16 clahe_ben ddr_qwk (+0.129); Hybrid (MNv3+TF) crop ddr_qwk (+0.164); Hybrid (MNv3+TF) clahe ddr_qwk (+0.146); Hybrid (MNv3+TF) ben ddr_qwk (+0.152); Hybrid (MNv3+TF) clahe_ben ddr_qwk (+0.159)

## Artifacts ready for the paper (in `dr/analysis/`)

- Figures (PNG 300 dpi + PDF): `fig1_qwk_test_vs_ddr`, `fig2_domain_shift_drop`, `fig3_variant_effect_on_drop`, `fig4_validation_curves`
- Tables (CSV): `table_summary_metrics.csv`, `table_domain_shift.csv`, `table_variant_effects.csv`, `table_run_meta.csv`; also `dr/tune_summary.csv`, `dr/selected_lr.json`, `dr/data/manifests/*.csv`
- Also: this report as `report_main_grid.md`; per-run logits/checkpoints in `dr/runs/`

## Limitations to state (paste-ready)

- Learning rate was tuned on a 3-point grid {1e-4, 3e-4, 1e-3}; the selected value lies on the grid boundary for most cells (ViT-S: 1e-4 in 4/5 variants; MobileNetV3-L and ResNet-50: 1e-3 in several), so the true optimum may lie outside the grid and per-model tuning may be incomplete.
- Ties in validation QWK (<= 0.005) were resolved toward the smaller learning rate (e.g. ResNet-50 on `crop`: 3e-4). This rule was added after pre-registration.
- Tuning used one seed; validation differences between learning rates (about 0.01-0.02) are within run-to-run noise.
- Five near-copy images (4 test, 1 validation) of training photos were excluded after tuning; the tuning validation set included the validation one. Re-encoded copies that were re-cropped or rescaled would not be detected.
- APTOS has no patient identifiers, so splits are image-level (exact duplicates grouped); possible same-patient leakage between left/right eyes cannot be excluded.
- External set DDR (n=3725) was read from a third-party mirror; its labels and de-duplication status were not independently verified here; labels follow a different grading protocol from APTOS.
- ViT-S/16 replaced Swin-T (window size incompatible with 384 px); no hybrid CNN-Transformer was evaluated, so no claim about hybrid architectures is supported.
- Fixed class-weighted cross-entropy and a fixed 384x384 resolution and augmentation policy were used for all cells; conclusions apply to this training recipe.
- Image-bootstrap CIs account for test-sample variability only; training-run variability is covered by the (non-pre-registered) seed-level interval with n=5 seeds.
- GPU training is not bitwise deterministic (bf16, cuDNN); seeds fix initialisation, ordering and augmentation only.
- Explainability (RQ-C: Grad-CAM++/Attention Rollout vs lesion masks) is NOT part of these results; the lesion-mask subset is small (about 60 images).
- No clinical validation or deployment claim is made.

## Readiness verdict

- READY: numerical results for research question A (preprocessing and cross-dataset transfer), once the grid is complete and the primary-endpoint paragraph above is reported as is, whatever the outcome.
- NOT READY: (1) research question C (explanations) is not run; (2) PREREG.md deposit must be confirmed by a DOI/timestamp, which this script cannot check; (3) a second external dataset would strengthen the transfer claim; (4) a fixed-protocol comparison with published methods is absent, so no superiority claim.