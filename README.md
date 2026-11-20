# NeuroTrans-EEG-Seizure — leakage-safe seizure detection on CHB-MIT (PyTorch)

A complete, runnable pipeline: **EDF → preprocessing → window cache → training → leave-one-patient-out evaluation →
ablations → tables/figures**. Runs on CPU, Colab (T4/L4/A100/H100) and NVIDIA B200 (bf16 + `torch.compile`).
It replaces the pure-Python prototype in the dissertation folder with real, trainable PyTorch models and real CHB-MIT I/O.

> **No results are shipped with this code.** Every number you report must come from running it on your CHB-MIT data.
> The synthetic data used by the tests is trivially separable (every model scores ~1.0) and proves nothing scientifically.

## The proposed model: NeuroTrans-Net (`seizure/models/neurotrans.py`)
| Component | What it is |
|---|---|
| Spatial multi-head cross-channel attention (SMH-CCA) | electrodes attend to each other → electrode gate + 18×18 learned connectivity matrix |
| Inception rhythm bank | 5 parallel dilated convs, d ∈ {1,2,4,8,16} (δ…γ time-scales) |
| Conformer encoder | self-attention + depth-wise conv blocks over 64 time tokens |
| STFT + CWT (Morlet) vision experts | 2-D CNNs on per-electrode time-frequency maps, computed on the GPU |
| Feature expert | MLP on band power, line length, Hjorth, spectral entropy, synchrony (your original repo's features, extended) |
| **Confidence-gated fusion** | learned soft gate over the 4 experts using each expert's own (detached) confidence |
| **Patient-adversarial head** | gradient-reversal layer that makes the fused embedding patient-invariant (targets the cross-patient gap your original repo found) |
| Post-processing | causal smoothing → min-duration → collar dilation, event-level scoring with false alarms/hour |

Differences from the dissertation text, so your paper stays accurate: the fusion is a *learned soft* gate (no hard τ=0.85
rule); CSP/DWT features and the LLM "neurologist" report are **not** implemented (`explain_report.py` prints only
measured quantities, no clinical claims); the patient-adversarial head is an addition. Describe in the paper what the code does.

## Evaluation protocols (no leakage)
* `eval.protocol: lopo` (default) – leave-one-patient-out. For each test patient, 2 *other* patients form a validation set
  (early stopping + threshold selection); the test patient is touched exactly once, after training.
* `eval.protocol: patient_specific` – leave-one-seizure-file-out inside each patient (no test seizure file is ever in training).
* Per-recording normalisation and per-patient feature standardisation are label-free (document this; it assumes offline use).
* Reported: AUROC, AUPRC, sensitivity, specificity, balanced acc., F1, MCC (window level, after post-processing),
  event sensitivity, **false alarms/hour**, latency. Primary summary = mean ± std **across patients**, Wilcoxon vs a reference.

## Quick start
```bash
pip install -r requirements.txt
python -m pytest -q tests                                    # 9 tests, ~30 s on CPU, uses synthetic EDFs
python make_synthetic_data.py --out synthetic_chbmit         # optional smoke-test data
python run_experiments.py --config configs/smoke_test.yaml --variants neurotrans rf
```

### On your CHB-MIT data
`data_dir` may point at the folder holding `chb01/ … chb24/` (nested download folders are found automatically).
```bash
python prepare_data.py   --config configs/default.yaml --set data.data_dir=/path/to/chbmit
python run_experiments.py --variants rf cnn1d setcn_bigru neurotrans      # baselines + proposed (LOPO, all patients found)
python run_experiments.py --variants ablations                            # one component removed at a time
python make_report.py    --protocol lopo --reference rf                   # tables (csv/md/tex), boxplots, heat-map, attention maps
python benchmark_speed.py --variants neurotrans setcn_bigru cnn1d         # real params / latency on your hardware
python explain_report.py --variant neurotrans --fold chb01
```
Everything is resumable (finished folds are skipped). Use `--seeds 0 1 2` for mean ± std over seeds and
`--test_patients chb01 chb05` for a quick try.

### Google Colab (data on Drive)
Upload this project zip and the dataset to Drive, open `notebooks/Colab_NeuroTrans_CHBMIT.ipynb`, set 3 paths, run all.
The notebook copies the dataset to Colab's local disk first (reading EDFs directly from Drive is very slow), writes results
back to Drive, and resumes after disconnects. Use `configs/colab.yaml`.

### NVIDIA B200 / H100 server
```bash
pip install torch --index-url https://download.pytorch.org/whl/cu128     # B200 (Blackwell) needs a CUDA>=12.8 build
pip install -r requirements.txt
python prepare_data.py    --config configs/b200.yaml --set data.data_dir=/data/chbmit
python run_experiments.py --config configs/b200.yaml --variants all --seeds 0 1 2
```
`configs/b200.yaml`: bf16, TF32, `torch.compile`, batch 512, 16 data workers. Several folds can run in parallel on one GPU
(e.g. different `--test_patients` per process, same `--out`); a B200's memory is far larger than this 1.3 M-parameter model needs.
Tune `train.num_workers`/`data.n_jobs` to your core count; data loading (memory-mapped windows) is usually the bottleneck.

## Layout
```
configs/        default | colab | b200 | smoke_test  (YAML, `_base_` inheritance, --set a.b=value overrides)
seizure/data/   chbmit.py (summary parser, EDF, filters)  cache.py  features.py  dataset.py
seizure/models/ neurotrans.py (proposed)  pidfnet.py (SE-TCN-BiGRU family)  baselines.py (CNN)  registry.py (all variants)
seizure/training/ trainer.py  splits.py (leakage-safe folds)  classical.py (RF/kNN/SVM)
seizure/evaluation/ metrics.py (window + event metrics, post-processing)
run_experiments.py  prepare_data.py  make_report.py  benchmark_speed.py  explain_report.py  make_synthetic_data.py
notebooks/      Colab notebook          original_repo/  your original RF script (kept for reference)
```
Variants: `neurotrans`, `abl_no_{spatial,inception,transformer,stft,cwt,vision,feat,gate,adv}`, `cnn1d`, `tcn_bigru`,
`setcn_bigru`, `pidfnet_light`, `rf`, `knn`, `svm`.

## CHB-MIT notes
* 18 bipolar channels common to all recordings are used (`seizure/data/chbmit.py`); recordings lacking one are skipped with a warning.
* `chb21` is the same subject as `chb01` recorded 1.5 years later. LOPO therefore drops chb21 from training *and* validation when chb01 is the test patient (and vice versa); see `eval.same_subject_groups`. Both still appear as test folds and in the averages, so report that these two folds come from one subject.
* Default cache keeps all seizure files plus `neg_files_per_patient` seizure-free files per patient. False-alarm rates are
  computed over the hours actually evaluated, so state that number in the paper (raise `-1` for all files if disk allows).
* The pipeline was tested end-to-end on CPU with CHB-MIT-format synthetic EDFs; it has **not** been run on a GPU or on the
  real dataset by the author of this code. If something fails on your first real run, send me the traceback.
