# dr/ : DR grading study (M.Tech)

**Authors:** Shaifali Verma and Shailendra Narayan Singh, Dept. of Computer Science and Engineering, Graphic Era (Deemed to be) University, Dehradun, India. Contact details are in `paper/authors_block.tex`, which both paper skeletons (`paper/paper1`, `paper/paper2`) include.

See PROBLEM.md (framing) and PREREG.md (analysis plan, fixed before running).
Next: dataset loaders with patient-level splits, QWK evaluation, baseline training.
Run Python on untrusted data dirs with `python -I`.

## Pipeline (run with `.venv/bin/python`; venv = system torch + timm + opencv-python-headless + numpy<2)
1. `dr_pipeline/build_manifests.py data data/manifests`   clean/dedupe + splits (see DATA_NOTES.md)
2. `dr_pipeline/cache_images.py data VARIANT`              VARIANT in raw|crop|clahe|ben|clahe_ben (384x384 uint8 cache, ~30 s each)
3. `dr_pipeline/train.py data --variant V --model M --seed S`   trains on APTOS, picks epoch by val QWK, evaluates APTOS test + IDRiD once
   `--shuffle_labels` = label-shuffle control. Results -> runs/*.json (+ logits).
Status: smoke-tested only (3 epochs, MobileNetV3-L, raw: test QWK 0.86, IDRiD QWK 0.65 - NOT a result, see runs_smoke/).
Label-shuffle null (7 seeds, 3 epochs): QWK mean 0.06 / 0.02 (test / IDRiD), SD 0.10 / 0.14 -> differences under ~0.1 from one short run are noise.
