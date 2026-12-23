<!-- Plain-text copy of ieee_conference_paper.tex; tables are in the .tex/CSV files. -->
\documentclass[conference]{IEEEtran}
\usepackage[utf8]{inputenc}
\usepackage{booktabs,array,amsmath,amssymb,graphicx,xcolor,cite}
\usepackage[hidelinks]{hyperref}

# Preprocessing, Calibration, Lesion Focus and INT8 Compression of Diabetic Retinopathy Graders Trained on APTOS and Tested on IDRiD and DDR
Shaifali Verma, Shailendra Narayan Singh — Dept. of CSE, Graphic Era (Deemed to be) University, Dehradun
\maketitle

We trained MobileNetV3-L, ResNet-50 and ViT-S/16 on APTOS 2019 with five preprocessing variants and five seeds (75 runs) after removing duplicate, label-conflicting and near-copy images, and tested them without adaptation on IDRiD and DDR. In-domain quadratic weighted kappa (QWK) was 0.87--0.90. It fell to 0.67--0.75 on IDRiD and 0.39--0.60 on DDR. Against raw images, 6 of 12 pre-planned comparisons on IDRiD showed a smaller drop, all in CNNs; a geometry-matched control shows that most of this comes from cropping, not contrast enhancement. Mean expected calibration error rose from 0.05--0.09 on APTOS to 0.24--0.34 on IDRiD. Grad-CAM++ maps of both CNNs overlapped IDRiD lesions more than random and centre-prior maps (enrichment 1.88 and 1.51 versus 1.00 and 1.12), but not for microaneurysms. FP16 kept QWK; naive INT8 cut QWK for MobileNetV3-L from 0.890 to 0.464. A dual-stream cross-attention model, ordinal losses and perceptual-hash deduplication were not run. These are research benchmarks, not clinical results.


diabetic retinopathy, domain shift, preprocessing, calibration, Grad-CAM++, quantization



## Introduction
Screening programs use many camera types, and a DR grader that loses agreement on a new camera is of little use there. Studies often report accuracy only, on imbalanced grades, on splits that may share near-identical images, and with preprocessing chosen on the same data. We address these points with a data audit, a pre-specified analysis, and external tests. Our work covers three objectives, with their status stated plainly:

- Objective 1 (done): audited and cleaned APTOS (exact-hash and pixel-level near-copy checks), five preprocessing variants, three baselines, validation-only learning-rate tuning, five seeds.
- Objective 2 (not done as specified): the proposed dual-stream cross-attention ordinal model (DS-CAOF), its ablation, focal/CORAL losses and the fastvit_sa12 variant were not run in this project. Only a small exploratory CNN--transformer hybrid (3.7\,M parameters) was trained; it is not DS-CAOF and gave no advantage.
- Objective 3 (partly done): zero-shot IDRiD and DDR evaluation, ECE and Brier score, Grad-CAM++ and rollout overlap with lesion masks, and ONNX FP32/FP16/INT8 benchmarking. Reliability diagrams and a temperature-scaling test are pending.

Prior work often skips controlled tests of whether preprocessing changes the drop on unseen cameras [graham2015,zuiderveld1994]. [VERIFY CITATION: related controlled studies were not checked for this draft.]


## Related Work
Datasets. APTOS 2019 [aptos2019], IDRiD [porwal2018] and DDR [li2019ddr] provide five-grade fundus labels from different sites. Preprocessing. CLAHE [zuiderveld1994] and local-mean subtraction [graham2015] are common. Architectures. Mobile CNN [howard2019], residual CNN [he2016] and vision transformer [dosovitskiy2021], via timm [wightman2019]. Calibration and explanation. ECE [guo2017]; Grad-CAM++ [chattopadhay2018]; Attention Rollout [abnar2020]. [VERIFY CITATION: no literature search on hybrid CNN-transformer DR models or domain generalisation was done for this draft; those parts of related work are [MISSING].]


## Materials and Methods

### Data and cleaning
We trained on APTOS 2019 and tested on its held-out split, then tested zero-shot on IDRiD and DDR. No model ever used IDRiD or DDR for training, tuning or epoch selection. A label-shuffle sanity check (MobileNetV3-L, raw, seven runs with shuffled training labels) gave test QWK between -0.12 and 0.18 (mean 0.06), far below the 0.89 of the real runs, so the pipeline does not produce agreement from nothing. We read the data from public third-party mirrors, so we audited it first. APTOS lists 3,662 images; we removed 62 images in groups with conflicting labels and 96 redundant exact copies, leaving 3,504. We split 70/15/15 by label with a fixed seed, keeping duplicate groups together. APTOS has no patient identifiers, so splits are by image. A pixel-level check found five near-copies of training images in the validation or test split; we excluded them (524 test images remain). IDRiD (516 images) lost nine images (six with conflicting labels, three redundant), leaving 507. The same duplicates and conflicts appear in a second independent copy, so they are in the data as distributed. From the DDR test split (4,105 listed) we removed 346 ungradable images and 34 redundant copies, leaving 3,725; none was a near-copy of an APTOS image.


### Preprocessing variants
All images were first reduced to at most 768 pixels on the long side. Variants were: raw (resize to 384{\times}384, which distorts non-square images); crop (crop to the retina and pad to a square, so the aspect ratio is kept); CLAHE on the lightness channel after cropping; Ben (local-mean subtraction with a Gaussian of 3\

### Models and training
Models were ImageNet-pretrained MobileNetV3-L, ResNet-50 and ViT-S/16 (at 384 px). All used class-weighted cross-entropy (weights from training labels only), AdamW (weight decay 0.01), a one-cycle schedule, batch size 32, 15 epochs, flips and 90-degree rotations, and bf16 precision. The learning rate was chosen per model and variant from \{10^{-4}, 3\!\times\!10^{-4}, 10^{-3}\} using validation QWK only (seed 0); ties within 0.005 went to the smaller value. We then trained five seeds per cell and kept the epoch with the best validation QWK. The test split and the external sets were evaluated once, afterwards.


### Calibration, explanations and compression
Calibration. Expected calibration error (ECE, 15 equal-width bins on top-class confidence) and multiclass Brier score were computed from the saved logits of the 75 baseline runs, without temperature scaling. Explanations. Grad-CAM++ [chattopadhay2018] was implemented for all three models, and Attention Rollout [abnar2020] for ViT-S/16, and scored against IDRiD lesion masks of 81 images (microaneurysms MA, haemorrhages HE, hard exudates EX, soft exudates SE). Enrichment is the share of normalised attribution inside lesions divided by the lesion area share (1.0 means no preference). We also report a pointing game (attribution maximum inside the mask dilated by 8 px), border-band mass, and two baselines: random maps and a centre prior. Compression. Checkpoints (crop variant, seed 0) were exported to ONNX and quantised with ONNX Runtime static INT8 (QDQ, 128 APTOS-train calibration images; calibration method and quantised-operator set chosen from \{min-max, percentile\}\times\{all operators, Conv only\} by validation QWK) and run in FP16 on a GPU. Latency is batch-1 on one CPU thread; it simulates an edge CPU and is not a device measurement.


### Metrics and statistics
The main metric is quadratic weighted kappa,

\kappa = 1-\frac{\sum_{ij} w_{ij}O_{ij}}{\sum_{ij} w_{ij}E_{ij}},\quad w_{ij}=\frac{(i-j)^2}{16},

where O is the confusion matrix and E its chance expectation. We also report accuracy, macro-F1, AUC and recall for referable DR (grade \ge 2). The domain-shift drop of a cell is

\Delta=\kappa_{\mathrm{APTOS\ test}}-\kappa_{\mathrm{external}},

and the effect of a variant v is \delta_v=\Delta_v-\Delta_{\mathrm{raw}}, paired by model and seed and averaged over seeds. A negative \delta_v means a smaller drop. Intervals come from 2,000 image bootstrap resamples (test and external images resampled independently, the same resample for all variants). Because this ignores training variance, we add a seed-level t-interval (n=5). We call an effect distinguishable from noise only if both intervals exclude zero and, for the main comparison, the Holm-corrected p<0.05 over the four variants of a model. This second interval was not in the original plan; it makes the rule stricter.



## Experimental Setup
All training used one GPU with bf16 autocast, batch size 32, 15 epochs and the augmentation listed above. [MISSING: GPU model and total compute hours; see train_seconds in the run JSON files.] Each of the 75 baseline cells used five seeds (0--4). We report mean \pm s.d. across seeds, effect sizes with image-bootstrap and seed-level intervals, and Holm correction, rather than 5-fold Wilcoxon tests, which have too little power with five folds. A calibration check on eight pure-null replicates flagged a difference only once in 96 tests, so the rule is conservative.

## Results and Discussion

### Accuracy and domain shift
Table \ref{tab:main} gives the results. On the APTOS test split, accuracy was 0.81--0.85 and QWK 0.87--0.90 for all 15 cells (the majority-class accuracy is 0.51). On IDRiD, accuracy fell to 0.44--0.56 and QWK to 0.67--0.75 (majority-class 0.33). On DDR, accuracy was 0.55--0.61 and QWK 0.39--0.60 (majority-class 0.50). The mean QWK drop was 0.17 (95\
[t]
\caption{Accuracy and QWK (mean \pm s.d.\ over five seeds) by model and preprocessing. ^{\ddagger}Exploratory model, not in the pre-specified plan.}
\label{tab:main}
\centering\scriptsize
[table: dr/paper/generated/table_main.tex]


[t]
\centering
\includegraphics[width=\columnwidth]{../analysis/fig1_qwk_test_vs_idrid.pdf}
\caption{QWK on APTOS test and zero-shot IDRiD. Marker: seed mean; bar: 95\\label{fig:q}



### Does preprocessing reduce the drop?
Against raw images, 6 of the 12 planned comparisons on IDRiD were distinguishable from noise (Table \ref{tab:eff}, left): all four variants for MobileNetV3-L (\delta from -0.056 to -0.076) and Ben and CLAHE+Ben for ResNet-50 (-0.055, -0.052). ViT-S/16 showed no detectable effect. On DDR, all 12 differences were negative, but only 4 passed both intervals: ResNet-50 with crop, Ben and CLAHE+Ben (-0.061, -0.111, -0.136) and ViT-S/16 with CLAHE+Ben (-0.104). The hypothesis H-A, that enhancement does not shrink the drop, is therefore not supported for the CNNs. In-domain QWK did not rise either: differences on APTOS were small and of both signs.

[t]
\caption{Change in QWK drop relative to raw images (\delta, 95\\label{tab:eff}
\centering\scriptsize
[table: dr/paper/generated/table_effect_vs_raw.tex]



### A control for image geometry
The raw variant squashes every image to a square, while the others keep the aspect ratio. IDRiD images are 3:2, so raw distorts them more. To separate geometry from contrast, we repeated the comparison with crop as the reference (an analysis added after the original plan; Table \ref{tab:effcrop}). On IDRiD, none of the three enhancement variants helped MobileNetV3-L beyond cropping, so its 0.06 gain over raw comes from geometry. For ResNet-50, Ben and CLAHE+Ben gave about -0.035, which passed the image interval but not the seed-level check. For ViT-S/16 only Ben was distinguishable (-0.042). On DDR, CLAHE+Ben reduced the drop for ResNet-50 by a further 0.075, and the ViT-S/16 difference of -0.074 passed only the image interval, while CLAHE was worse than crop for MobileNetV3-L (by 0.048). The evidence for contrast enhancement beyond cropping is therefore inconsistent across models and datasets.

[t]
\caption{As Table \ref{tab:eff}, with crop as the reference (exploratory).}
\label{tab:effcrop}
\centering\scriptsize
[table: dr/paper/generated/table_effect_vs_crop.tex]



### Probability calibration
Table \ref{tab:cal} gives ECE and Brier score from the baseline logits. On the APTOS test split, mean ECE was 0.054 (ResNet-50), 0.075 (ViT-S/16) and 0.089 (MobileNetV3-L). On IDRiD it rose to 0.244, 0.310 and 0.335, so the models were far more confident than correct on the new camera. Raw images gave the highest IDRiD ECE for MobileNetV3-L (0.415) and ResNet-50 (0.322); for ViT-S/16 crop was highest (0.346 versus 0.305 for raw). Across all 15 cells IDRiD ECE ranged from 0.21 to 0.42. We did not apply temperature scaling or any other recalibration; whether it would close the gap is [Not Run / Pending]. Reliability diagrams were not drawn [Not Run / Pending]; the per-run ECE values are in analysis_calibration/.
[t]
\caption{ECE and Brier score (mean over five seeds; ECE s.d.\ in the CSV). Mean ECE over variants: test / IDRiD.}
\label{tab:cal}
\centering\scriptsize
\begin{tabular}{lcccc}
\toprule
Model & ECE test & ECE IDRiD & Brier test & Brier IDRiD \\
\midrule
MobileNetV3-L & 0.089 & 0.335 & 0.259 & 0.798 \\
ResNet-50 & 0.054 & 0.244 & 0.242 & 0.708 \\
ViT-S/16 & 0.075 & 0.310 & 0.248 & 0.759 \\
\bottomrule
\end{tabular}



### Do the models look at lesions?
Table \ref{tab:rqc} lists the overlap on 81 IDRiD images (raw-variant models, seed 0). Both CNNs exceeded both baselines on enrichment (MobileNetV3-L 1.88, ResNet-50 1.51, against random 1.00 and centre prior 1.12). ViT-S/16 with Grad-CAM++ (1.24) exceeded random but its interval overlaps the centre prior. The ViT-versus-ResNet difference is excluded from zero by the image bootstrap but not by the seed-level interval, so we do not claim it. For rollout, the pointing game (0.63) and enrichment (1.18) disagree and we have no verified explanation. MA enrichment is about 1.1 for every method, the same as the centre prior (1.14); the CNNs exceed baselines on HE, EX and SE. Border-band mass was 0.147 for ViT Grad-CAM++, equal to a random map (0.149), and about 0.09 for the CNNs. The heatmaps are 12\times12 or 24\times24, too coarse for microaneurysms. Enrichment shows where attribution falls, not that the decision depends on it; no deletion or insertion test was run [Not Run / Pending]. A qualitative overlay grid is in analysis_rqc_81/fig6_rqc_examples.png; we did not curate failure cases from it for this draft [Pending].
[t]\centering\caption{Heatmap--lesion overlap, 81 IDRiD images. Per-lesion columns: enrichment. Point: pointing game. Border: border-band mass.}\label{tab:rqc}\scriptsize\setlength{\tabcolsep}{2.5pt}
[table: dr/paper/generated/table_rqc.tex]



### Compression
Table \ref{tab:quant} shows one run per model (crop variant, seed 0). FP16 changed APTOS QWK by at most +0.003 and halved the size. INT8 caused a large loss for MobileNetV3-L (0.890 to 0.464) and for the hybrid (0.897 to 0.418); quantising all operators of the hybrid gave QWK 0.0, and quantising only convolutions recovered part of it. ResNet-50 lost 0.030 QWK at 3.9 times smaller. For ViT-S/16 the chosen setting quantises only the patch embedding, so the model stays 82.5 MB; this is not a compression result. INT8 was slower than FP32 for MobileNetV3-L (12 to 25 ms) and the hybrid. FP16 latency was measured on a GPU and cannot be compared with CPU rows. Quantisation-aware training, mixed precision and larger calibration sets were not tried.
[t]\centering\caption{Compression (ONNX Runtime CPU, one thread; FP16 on GPU^{\S}). IDRiD is zero-shot. One seed, one run.}\label{tab:quant}\scriptsize\setlength{\tabcolsep}{2pt}
[table: dr/paper/generated/table_quant.tex]



### Robustness checks
The selected learning rate sat on the edge of the grid for nine cells. Trying one step beyond the grid (validation only) did not improve validation QWK in eight of them (mean change -0.009 across those eight). In the ninth, ViT-S/16 on raw images, it did (+0.017). Re-running that cell at 3\times10^{-5} with five seeds raised its APTOS QWK from 0.876 to 0.888, lowered its IDRiD QWK from 0.715 to 0.702, and left every ViT-S/16 comparison indistinguishable from noise. A small hybrid network (MobileNetV3 features to stride 16 plus two transformer blocks, 3.7 M parameters; exploratory) performed like the other models and did not stand out.



## Items Not Run
[h]\centering\caption{Requested items without results in this project.}\scriptsize
\begin{tabular}{p{3.2cm}p{4.4cm}}
\toprule Item & Status \\ \midrule
DS-CAOF, ablation, Focal/CORAL & [Not Run]; code exists only in an unrelated scratch folder, with no logged results \\
fastvit_sa12 variant & [Not Run] \\
4-orientation pHash dedup, cluster 5-fold CV & [Not Run]; we used exact MD5 groups, a pixel-difference near-copy check and one 70/15/15 split \\
Swin Transformer baseline & [Not Run]; Swin-T was rejected (window size versus 384 px); ViT-S/16 used \\
Reliability diagrams; temperature scaling & [Pending] \\
Global-to-local attention overlays; deletion tests & [Not Run] \\
5-fold Wilcoxon tests & Not used; we report bootstrap CIs and seed-level intervals \\
\bottomrule\end{tabular}


## Discussion and Limitations
What the results suggest. Cropping the retina and keeping its aspect ratio is the most consistent gain for the CNNs. Contrast enhancement has no reliable extra effect once geometry is fixed. This is a statement about our recipe and these datasets, not a general law.

Limits. (1) The learning-rate grid had three values and the best value was on its edge in many cells; we checked this on validation data but did not re-tune the main grid. (2) Ties in validation QWK were broken toward the smaller rate, a rule added after the plan. (3) The crop control, the second interval, the sensitivity runs and the hybrid model were added after the plan and are exploratory. (4) APTOS has no patient identifiers, so left and right eyes of one person may fall in different splits. (5) All data came from third-party mirrors; label origin was not checked against the official releases. (6) Two external sets differ in camera, population and grading practice, so one number cannot describe ``domain shift''. (7) Models were trained at one resolution with one loss and augmentation recipe. (8) Training was not bitwise deterministic. (9) Low referable recall on DDR means these models are not fit for screening, and we make no clinical claim. (10) Compression rows are single runs on a simulated CPU, and lesion results come from 81 images from one site. (11) APTOS has no patient IDs. (12) We do not claim to beat published methods, because the protocols differ.


## Conclusion
Preprocessing did reduce the cross-dataset drop for CNNs, but most of the gain came from cropping and aspect handling, and the benefit of contrast enhancement beyond that was small and inconsistent. All models lost much agreement on new cameras, and referable-case recall on DDR was low. Future work should test patient-level splits, more external sites, mixed-resolution training and tuning beyond our grid.


\bibitem{graham2015} B. Graham, ``Kaggle Diabetic Retinopathy Detection competition report,'' 2015. [VERIFY CITATION: exact title, publisher/URL]
\bibitem{zuiderveld1994} K. Zuiderveld, ``Contrast limited adaptive histogram equalization,'' in Graphics Gems IV, 1994. [VERIFY CITATION: pages, publisher]
\bibitem{aptos2019} Asia Pacific Tele-Ophthalmology Society, ``APTOS 2019 Blindness Detection,'' Kaggle competition, 2019. [VERIFY CITATION: URL, licence, preferred form]
\bibitem{porwal2018} P. Porwal et al., ``Indian Diabetic Retinopathy Image Dataset (IDRiD): A database for diabetic retinopathy screening research,'' Data, vol. 3, no. 3, art. 25, 2018. [VERIFY CITATION: author list, DOI 10.3390/DATA3030025]
\bibitem{li2019ddr} T. Li et al., ``Diagnostic assessment of deep learning algorithms for diabetic retinopathy screening,'' Information Sciences, 2019. [VERIFY CITATION: volume, pages, DOI; confirm this is the DDR dataset paper]
\bibitem{howard2019} A. Howard et al., ``Searching for MobileNetV3,'' in Proc. ICCV, 2019. [VERIFY CITATION: pages]
\bibitem{he2016} K. He, X. Zhang, S. Ren, and J. Sun, ``Deep residual learning for image recognition,'' in Proc. CVPR, 2016. [VERIFY CITATION: pages]
\bibitem{dosovitskiy2021} A. Dosovitskiy et al., ``An image is worth 16x16 words: Transformers for image recognition at scale,'' in Proc. ICLR, 2021. [VERIFY CITATION: details]
\bibitem{wightman2019} R. Wightman, ``PyTorch Image Models,'' software, 2019. [VERIFY CITATION: URL, version]
\bibitem{guo2017} C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, ``On calibration of modern neural networks,'' in Proc. ICML, 2017. [VERIFY CITATION: pages]
\bibitem{chattopadhay2018} A. Chattopadhay et al., ``Grad-CAM++: Generalized gradient-based visual explanations for deep convolutional networks,'' in Proc. WACV, 2018. [VERIFY CITATION: pages/DOI]
\bibitem{abnar2020} S. Abnar and W. Zuidema, ``Quantifying attention flow in transformers,'' in Proc. ACL, 2020. [VERIFY CITATION: pages/DOI]


