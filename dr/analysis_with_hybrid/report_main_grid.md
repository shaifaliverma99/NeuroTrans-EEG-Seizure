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

## Table - IDRiD zero-shot external (n=507): mean +- sd over seeds [95% image-bootstrap CI of the seed mean]

| model | variant | QWK | Macro-F1 | Accuracy | AUC (ref. DR) | Recall (grade>=2) |
|---|---|---|---|---|---|---|
| MobileNetV3-L | raw | 0.668 +- 0.015 [0.624, 0.708] | 0.380 +- 0.011 [0.347, 0.410] | 0.442 +- 0.016 [0.408, 0.477] | 0.922 +- 0.009 [0.900, 0.943] | 0.794 +- 0.056 [0.755, 0.833] |
| MobileNetV3-L | crop | 0.728 +- 0.017 [0.686, 0.765] | 0.443 +- 0.015 [0.408, 0.476] | 0.505 +- 0.012 [0.469, 0.540] | 0.937 +- 0.004 [0.918, 0.954] | 0.837 +- 0.020 [0.800, 0.871] |
| MobileNetV3-L | clahe | 0.699 +- 0.008 [0.660, 0.732] | 0.421 +- 0.007 [0.386, 0.455] | 0.487 +- 0.024 [0.451, 0.522] | 0.929 +- 0.007 [0.908, 0.947] | 0.797 +- 0.038 [0.757, 0.836] |
| MobileNetV3-L | ben | 0.739 +- 0.016 [0.696, 0.774] | 0.459 +- 0.022 [0.422, 0.493] | 0.552 +- 0.023 [0.517, 0.586] | 0.938 +- 0.009 [0.919, 0.955] | 0.868 +- 0.018 [0.834, 0.900] |
| MobileNetV3-L | clahe_ben | 0.720 +- 0.021 [0.681, 0.755] | 0.429 +- 0.011 [0.398, 0.462] | 0.495 +- 0.010 [0.460, 0.531] | 0.930 +- 0.003 [0.911, 0.948] | 0.821 +- 0.020 [0.784, 0.858] |
| ResNet-50 | raw | 0.697 +- 0.018 [0.656, 0.736] | 0.397 +- 0.021 [0.361, 0.432] | 0.467 +- 0.024 [0.431, 0.505] | 0.934 +- 0.009 [0.915, 0.951] | 0.748 +- 0.030 [0.703, 0.791] |
| ResNet-50 | crop | 0.714 +- 0.020 [0.671, 0.751] | 0.416 +- 0.014 [0.380, 0.452] | 0.493 +- 0.017 [0.458, 0.529] | 0.938 +- 0.007 [0.918, 0.955] | 0.815 +- 0.044 [0.776, 0.852] |
| ResNet-50 | clahe | 0.725 +- 0.010 [0.685, 0.760] | 0.422 +- 0.013 [0.387, 0.454] | 0.489 +- 0.028 [0.455, 0.524] | 0.931 +- 0.009 [0.910, 0.950] | 0.813 +- 0.037 [0.773, 0.852] |
| ResNet-50 | ben | 0.752 +- 0.020 [0.710, 0.790] | 0.466 +- 0.018 [0.431, 0.501] | 0.563 +- 0.024 [0.528, 0.597] | 0.946 +- 0.007 [0.927, 0.963] | 0.869 +- 0.027 [0.835, 0.901] |
| ResNet-50 | clahe_ben | 0.743 +- 0.009 [0.704, 0.778] | 0.440 +- 0.011 [0.408, 0.473] | 0.525 +- 0.021 [0.490, 0.561] | 0.934 +- 0.005 [0.913, 0.952] | 0.837 +- 0.009 [0.799, 0.874] |
| ViT-S/16 | raw | 0.715 +- 0.026 [0.679, 0.747] | 0.384 +- 0.022 [0.354, 0.414] | 0.484 +- 0.043 [0.450, 0.516] | 0.946 +- 0.009 [0.929, 0.961] | 0.823 +- 0.021 [0.786, 0.860] |
| ViT-S/16 | crop | 0.696 +- 0.016 [0.653, 0.737] | 0.364 +- 0.011 [0.335, 0.395] | 0.496 +- 0.033 [0.461, 0.533] | 0.957 +- 0.006 [0.942, 0.971] | 0.753 +- 0.018 [0.710, 0.794] |
| ViT-S/16 | clahe | 0.720 +- 0.023 [0.681, 0.756] | 0.397 +- 0.022 [0.364, 0.431] | 0.527 +- 0.046 [0.491, 0.563] | 0.955 +- 0.005 [0.939, 0.969] | 0.805 +- 0.039 [0.766, 0.843] |
| ViT-S/16 | ben | 0.746 +- 0.016 [0.713, 0.778] | 0.410 +- 0.029 [0.377, 0.441] | 0.524 +- 0.039 [0.490, 0.560] | 0.958 +- 0.003 [0.944, 0.972] | 0.787 +- 0.053 [0.747, 0.825] |
| ViT-S/16 | clahe_ben | 0.733 +- 0.026 [0.697, 0.768] | 0.438 +- 0.024 [0.402, 0.472] | 0.514 +- 0.035 [0.479, 0.551] | 0.947 +- 0.003 [0.930, 0.962] | 0.841 +- 0.016 [0.804, 0.878] |
| Hybrid (MNv3+TF) | raw | 0.711 +- 0.034 [0.667, 0.751] | 0.424 +- 0.035 [0.388, 0.460] | 0.471 +- 0.032 [0.435, 0.507] | 0.936 +- 0.015 [0.918, 0.954] | 0.740 +- 0.022 [0.697, 0.785] |
| Hybrid (MNv3+TF) | crop | 0.740 +- 0.022 [0.701, 0.776] | 0.449 +- 0.028 [0.414, 0.483] | 0.490 +- 0.052 [0.456, 0.524] | 0.949 +- 0.014 [0.933, 0.964] | 0.801 +- 0.050 [0.762, 0.840] |
| Hybrid (MNv3+TF) | clahe | 0.718 +- 0.036 [0.677, 0.757] | 0.418 +- 0.013 [0.387, 0.451] | 0.498 +- 0.015 [0.461, 0.536] | 0.944 +- 0.009 [0.927, 0.960] | 0.803 +- 0.041 [0.762, 0.843] |
| Hybrid (MNv3+TF) | ben | 0.740 +- 0.010 [0.698, 0.778] | 0.454 +- 0.013 [0.418, 0.487] | 0.513 +- 0.040 [0.477, 0.547] | 0.934 +- 0.005 [0.914, 0.951] | 0.824 +- 0.030 [0.784, 0.863] |
| Hybrid (MNv3+TF) | clahe_ben | 0.727 +- 0.015 [0.687, 0.766] | 0.439 +- 0.030 [0.406, 0.471] | 0.478 +- 0.035 [0.443, 0.512] | 0.931 +- 0.007 [0.911, 0.949] | 0.803 +- 0.042 [0.763, 0.842] |

## Domain shift: QWK(APTOS test) - QWK(IDRiD)

| model | variant | APTOS QWK | IDRiD QWK | drop +- sd [95% CI] |
|---|---|---|---|---|
| MobileNetV3-L | raw | 0.889 | 0.668 | 0.221 +- 0.015 [0.172, 0.273] |
| MobileNetV3-L | crop | 0.887 | 0.728 | 0.159 +- 0.021 [0.114, 0.208] |
| MobileNetV3-L | clahe | 0.865 | 0.699 | 0.166 +- 0.011 [0.124, 0.212] |
| MobileNetV3-L | ben | 0.895 | 0.739 | 0.156 +- 0.018 [0.113, 0.202] |
| MobileNetV3-L | clahe_ben | 0.866 | 0.720 | 0.146 +- 0.025 [0.100, 0.193] |
| ResNet-50 | raw | 0.891 | 0.697 | 0.194 +- 0.022 [0.149, 0.243] |
| ResNet-50 | crop | 0.888 | 0.714 | 0.174 +- 0.031 [0.130, 0.222] |
| ResNet-50 | clahe | 0.893 | 0.725 | 0.168 +- 0.010 [0.123, 0.217] |
| ResNet-50 | ben | 0.892 | 0.752 | 0.139 +- 0.025 [0.094, 0.188] |
| ResNet-50 | clahe_ben | 0.885 | 0.743 | 0.142 +- 0.012 [0.099, 0.188] |
| ViT-S/16 | raw | 0.876 | 0.715 | 0.161 +- 0.040 [0.119, 0.204] |
| ViT-S/16 | crop | 0.891 | 0.696 | 0.195 +- 0.020 [0.149, 0.241] |
| ViT-S/16 | clahe | 0.894 | 0.720 | 0.174 +- 0.027 [0.129, 0.219] |
| ViT-S/16 | ben | 0.899 | 0.746 | 0.152 +- 0.016 [0.112, 0.192] |
| ViT-S/16 | clahe_ben | 0.901 | 0.733 | 0.168 +- 0.022 [0.126, 0.210] |
| Hybrid (MNv3+TF) | raw | 0.893 | 0.711 | 0.182 +- 0.041 [0.134, 0.233] |
| Hybrid (MNv3+TF) | crop | 0.895 | 0.740 | 0.156 +- 0.031 [0.111, 0.198] |
| Hybrid (MNv3+TF) | clahe | 0.886 | 0.718 | 0.168 +- 0.040 [0.122, 0.217] |
| Hybrid (MNv3+TF) | ben | 0.885 | 0.740 | 0.144 +- 0.015 [0.100, 0.191] |
| Hybrid (MNv3+TF) | clahe_ben | 0.880 | 0.727 | 0.153 +- 0.025 [0.107, 0.198] |

Average drop over all 20 cells: **0.166** (95% CI of the average 0.128 to 0.207). Every cell shows a positive drop.

## Do preprocessing variants differ from raw beyond noise?

PRE-REGISTERED reference (raw). PRIMARY-labelled endpoint = change in QWK drop vs the reference (negative = better transfer). 'Distinguishable' needs image-CI and seed-level CI both excluding 0 and Holm p < .05 (primary).

| model | endpoint | variant | delta | 95% image CI | p | p Holm | seed-level 95% CI | seeds delta>0 | distinguishable |
|---|---|---|---|---|---|---|---|---|---|
| MobileNetV3-L | drop_qwk (PRIMARY) | crop | -0.062 | [-0.085, -0.040] | 0.001 | 0.004 | [-0.105, -0.020] | 0/5 | YES |
| MobileNetV3-L | drop_qwk (PRIMARY) | clahe | -0.056 | [-0.087, -0.026] | 0.001 | 0.004 | [-0.067, -0.044] | 0/5 | YES |
| MobileNetV3-L | drop_qwk (PRIMARY) | ben | -0.066 | [-0.095, -0.037] | 0.001 | 0.004 | [-0.100, -0.032] | 0/5 | YES |
| MobileNetV3-L | drop_qwk (PRIMARY) | clahe_ben | -0.076 | [-0.115, -0.038] | 0.001 | 0.004 | [-0.122, -0.029] | 0/5 | YES |
| MobileNetV3-L | aptos_test_qwk (secondary) | crop | -0.002 | [-0.015, +0.010] | 0.776 | 0.936 | [-0.012, +0.008] | 2/5 | no |
| MobileNetV3-L | aptos_test_qwk (secondary) | clahe | -0.024 | [-0.039, -0.010] | 0.002 | 0.008 | [-0.033, -0.015] | 0/5 | YES |
| MobileNetV3-L | aptos_test_qwk (secondary) | ben | +0.005 | [-0.009, +0.020] | 0.468 | 0.936 | [-0.016, +0.027] | 2/5 | no |
| MobileNetV3-L | aptos_test_qwk (secondary) | clahe_ben | -0.024 | [-0.044, -0.004] | 0.019 | 0.057 | [-0.042, -0.005] | 0/5 | YES |
| MobileNetV3-L | idrid_qwk (secondary) | crop | +0.060 | [+0.042, +0.080] | 0.001 | 0.004 | [+0.023, +0.098] | 5/5 | YES |
| MobileNetV3-L | idrid_qwk (secondary) | clahe | +0.032 | [+0.006, +0.059] | 0.017 | 0.017 | [+0.018, +0.046] | 5/5 | YES |
| MobileNetV3-L | idrid_qwk (secondary) | ben | +0.071 | [+0.045, +0.097] | 0.001 | 0.004 | [+0.046, +0.096] | 5/5 | YES |
| MobileNetV3-L | idrid_qwk (secondary) | clahe_ben | +0.052 | [+0.018, +0.086] | 0.001 | 0.004 | [+0.015, +0.089] | 5/5 | YES |
| ResNet-50 | drop_qwk (PRIMARY) | crop | -0.020 | [-0.050, +0.010] | 0.201 | 0.246 | [-0.075, +0.036] | 2/5 | no |
| ResNet-50 | drop_qwk (PRIMARY) | clahe | -0.026 | [-0.059, +0.007] | 0.123 | 0.246 | [-0.059, +0.007] | 1/5 | no |
| ResNet-50 | drop_qwk (PRIMARY) | ben | -0.055 | [-0.091, -0.019] | 0.006 | 0.018 | [-0.080, -0.030] | 0/5 | YES |
| ResNet-50 | drop_qwk (PRIMARY) | clahe_ben | -0.052 | [-0.084, -0.020] | 0.003 | 0.012 | [-0.086, -0.018] | 0/5 | YES |
| ResNet-50 | aptos_test_qwk (secondary) | crop | -0.003 | [-0.014, +0.008] | 0.610 | 1.000 | [-0.029, +0.023] | 3/5 | no |
| ResNet-50 | aptos_test_qwk (secondary) | clahe | +0.002 | [-0.013, +0.017] | 0.785 | 1.000 | [-0.014, +0.018] | 4/5 | no |
| ResNet-50 | aptos_test_qwk (secondary) | ben | +0.000 | [-0.012, +0.014] | 0.888 | 1.000 | [-0.012, +0.013] | 3/5 | no |
| ResNet-50 | aptos_test_qwk (secondary) | clahe_ben | -0.006 | [-0.019, +0.009] | 0.409 | 1.000 | [-0.025, +0.013] | 3/5 | no |
| ResNet-50 | idrid_qwk (secondary) | crop | +0.017 | [-0.011, +0.046] | 0.246 | 0.246 | [-0.027, +0.060] | 3/5 | no |
| ResNet-50 | idrid_qwk (secondary) | clahe | +0.028 | [-0.002, +0.057] | 0.063 | 0.126 | [-0.000, +0.056] | 4/5 | no |
| ResNet-50 | idrid_qwk (secondary) | ben | +0.055 | [+0.021, +0.090] | 0.002 | 0.006 | [+0.026, +0.085] | 5/5 | YES |
| ResNet-50 | idrid_qwk (secondary) | clahe_ben | +0.046 | [+0.017, +0.076] | 0.001 | 0.004 | [+0.019, +0.074] | 5/5 | YES |
| ViT-S/16 | drop_qwk (PRIMARY) | crop | +0.033 | [+0.002, +0.066] | 0.034 | 0.136 | [-0.029, +0.096] | 4/5 | no |
| ViT-S/16 | drop_qwk (PRIMARY) | clahe | +0.013 | [-0.022, +0.050] | 0.497 | 1.000 | [-0.062, +0.087] | 4/5 | no |
| ViT-S/16 | drop_qwk (PRIMARY) | ben | -0.009 | [-0.040, +0.022] | 0.595 | 1.000 | [-0.072, +0.054] | 2/5 | no |
| ViT-S/16 | drop_qwk (PRIMARY) | clahe_ben | +0.006 | [-0.025, +0.036] | 0.696 | 1.000 | [-0.053, +0.066] | 3/5 | no |
| ViT-S/16 | aptos_test_qwk (secondary) | crop | +0.015 | [-0.000, +0.030] | 0.053 | 0.106 | [-0.015, +0.046] | 4/5 | no |
| ViT-S/16 | aptos_test_qwk (secondary) | clahe | +0.018 | [-0.001, +0.038] | 0.062 | 0.106 | [-0.019, +0.054] | 3/5 | no |
| ViT-S/16 | aptos_test_qwk (secondary) | ben | +0.023 | [+0.006, +0.043] | 0.006 | 0.018 | [-0.004, +0.050] | 4/5 | no |
| ViT-S/16 | aptos_test_qwk (secondary) | clahe_ben | +0.025 | [+0.008, +0.044] | 0.004 | 0.016 | [+0.001, +0.049] | 5/5 | YES |
| ViT-S/16 | idrid_qwk (secondary) | crop | -0.018 | [-0.047, +0.008] | 0.193 | 0.386 | [-0.060, +0.023] | 2/5 | no |
| ViT-S/16 | idrid_qwk (secondary) | clahe | +0.005 | [-0.026, +0.034] | 0.735 | 0.735 | [-0.046, +0.056] | 2/5 | no |
| ViT-S/16 | idrid_qwk (secondary) | ben | +0.032 | [+0.007, +0.057] | 0.010 | 0.040 | [-0.006, +0.069] | 4/5 | no |
| ViT-S/16 | idrid_qwk (secondary) | clahe_ben | +0.019 | [-0.005, +0.043] | 0.126 | 0.378 | [-0.022, +0.059] | 3/5 | no |
| Hybrid (MNv3+TF) | drop_qwk (PRIMARY) | crop | -0.026 | [-0.053, +0.001] | 0.059 | 0.177 | [-0.087, +0.034] | 2/5 | no |
| Hybrid (MNv3+TF) | drop_qwk (PRIMARY) | clahe | -0.014 | [-0.046, +0.018] | 0.400 | 0.400 | [-0.092, +0.064] | 3/5 | no |
| Hybrid (MNv3+TF) | drop_qwk (PRIMARY) | ben | -0.038 | [-0.071, -0.002] | 0.037 | 0.148 | [-0.096, +0.020] | 1/5 | no |
| Hybrid (MNv3+TF) | drop_qwk (PRIMARY) | clahe_ben | -0.029 | [-0.063, +0.005] | 0.097 | 0.194 | [-0.101, +0.043] | 1/5 | no |
| Hybrid (MNv3+TF) | aptos_test_qwk (secondary) | crop | +0.003 | [-0.012, +0.021] | 0.789 | 0.832 | [-0.022, +0.027] | 4/5 | no |
| Hybrid (MNv3+TF) | aptos_test_qwk (secondary) | clahe | -0.006 | [-0.022, +0.009] | 0.416 | 0.832 | [-0.017, +0.004] | 1/5 | no |
| Hybrid (MNv3+TF) | aptos_test_qwk (secondary) | ben | -0.008 | [-0.022, +0.007] | 0.271 | 0.813 | [-0.024, +0.008] | 1/5 | no |
| Hybrid (MNv3+TF) | aptos_test_qwk (secondary) | clahe_ben | -0.013 | [-0.027, +0.002] | 0.081 | 0.324 | [-0.033, +0.008] | 1/5 | no |
| Hybrid (MNv3+TF) | idrid_qwk (secondary) | crop | +0.029 | [+0.008, +0.052] | 0.007 | 0.028 | [-0.008, +0.066] | 5/5 | no |
| Hybrid (MNv3+TF) | idrid_qwk (secondary) | clahe | +0.007 | [-0.020, +0.036] | 0.615 | 0.615 | [-0.063, +0.077] | 2/5 | no |
| Hybrid (MNv3+TF) | idrid_qwk (secondary) | ben | +0.029 | [-0.003, +0.061] | 0.082 | 0.246 | [-0.013, +0.071] | 4/5 | no |
| Hybrid (MNv3+TF) | idrid_qwk (secondary) | clahe_ben | +0.016 | [-0.015, +0.048] | 0.301 | 0.602 | [-0.035, +0.068] | 4/5 | no |

**Primary endpoint result: 6 of 16 variant-vs-raw comparisons are distinguishable from noise.** MobileNetV3-L crop (-0.062); MobileNetV3-L clahe (-0.056); MobileNetV3-L ben (-0.066); MobileNetV3-L clahe_ben (-0.076); ResNet-50 ben (-0.055); ResNet-50 clahe_ben (-0.052)
Secondary (exploratory, uncorrected across endpoints): 9 of 32 comparisons distinguishable: MobileNetV3-L clahe aptos_test_qwk (-0.024); MobileNetV3-L clahe_ben aptos_test_qwk (-0.024); MobileNetV3-L crop idrid_qwk (+0.060); MobileNetV3-L clahe idrid_qwk (+0.032); MobileNetV3-L ben idrid_qwk (+0.071); MobileNetV3-L clahe_ben idrid_qwk (+0.052); ResNet-50 ben idrid_qwk (+0.055); ResNet-50 clahe_ben idrid_qwk (+0.046); ViT-S/16 clahe_ben aptos_test_qwk (+0.025)

## Artifacts ready for the paper (in `dr/analysis/`)

- Figures (PNG 300 dpi + PDF): `fig1_qwk_test_vs_idrid`, `fig2_domain_shift_drop`, `fig3_variant_effect_on_drop`, `fig4_validation_curves`
- Tables (CSV): `table_summary_metrics.csv`, `table_domain_shift.csv`, `table_variant_effects.csv`, `table_run_meta.csv`; also `dr/tune_summary.csv`, `dr/selected_lr.json`, `dr/data/manifests/*.csv`
- Also: this report as `report_main_grid.md`; per-run logits/checkpoints in `dr/runs/`

## Limitations to state (paste-ready)

- Learning rate was tuned on a 3-point grid {1e-4, 3e-4, 1e-3}; the selected value lies on the grid boundary for most cells (ViT-S: 1e-4 in 4/5 variants; MobileNetV3-L and ResNet-50: 1e-3 in several), so the true optimum may lie outside the grid and per-model tuning may be incomplete.
- Ties in validation QWK (<= 0.005) were resolved toward the smaller learning rate (e.g. ResNet-50 on `crop`: 3e-4). This rule was added after pre-registration.
- Tuning used one seed; validation differences between learning rates (about 0.01-0.02) are within run-to-run noise.
- Five near-copy images (4 test, 1 validation) of training photos were excluded after tuning; the tuning validation set included the validation one. Re-encoded copies that were re-cropped or rescaled would not be detected.
- APTOS has no patient identifiers, so splits are image-level (exact duplicates grouped); possible same-patient leakage between left/right eyes cannot be excluded.
- Data came from third-party mirrors; 62 APTOS and 9 IDRiD images (conflicting duplicate labels or redundant copies) were removed. The IDRiD duplicates and label conflicts also appear in a second independent mirror with the original folder layout, so they are in the distributed data; only the official portal could confirm this.
- Single external dataset (IDRiD, n=507 after cleaning, one camera/site); the domain-shift estimate does not generalise to other sites. IDRiD grading labels follow a different protocol from APTOS.
- ViT-S/16 replaced Swin-T (window size incompatible with 384 px); no hybrid CNN-Transformer was evaluated, so no claim about hybrid architectures is supported.
- Fixed class-weighted cross-entropy and a fixed 384x384 resolution and augmentation policy were used for all cells; conclusions apply to this training recipe.
- Image-bootstrap CIs account for test-sample variability only; training-run variability is covered by the (non-pre-registered) seed-level interval with n=5 seeds.
- GPU training is not bitwise deterministic (bf16, cuDNN); seeds fix initialisation, ordering and augmentation only.
- Explainability (RQ-C: Grad-CAM++/Attention Rollout vs lesion masks) is NOT part of these results; the lesion-mask subset is small (about 60 images).
- No clinical validation or deployment claim is made.

## Readiness verdict

- READY: numerical results for research question A (preprocessing and cross-dataset transfer), once the grid is complete and the primary-endpoint paragraph above is reported as is, whatever the outcome.
- NOT READY: (1) research question C (explanations) is not run; (2) PREREG.md deposit must be confirmed by a DOI/timestamp, which this script cannot check; (3) a second external dataset would strengthen the transfer claim; (4) a fixed-protocol comparison with published methods is absent, so no superiority claim.