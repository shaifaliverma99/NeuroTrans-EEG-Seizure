import numpy as np
import pytest

from seizure.config import load_config
from seizure.data.cache import build_cache, cache_root
from seizure.data.chbmit import label_windows, parse_summary
from seizure.data.dataset import WindowStore
from seizure.evaluation.metrics import causal_smooth, dilate, min_duration, runs
from seizure.synthetic import make_synthetic_chbmit
from seizure.training.splits import make_folds
from seizure.training.trainer import get_device, run_classical_fold, run_nn_fold


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    root = tmp_path_factory.mktemp("d")
    make_synthetic_chbmit(root / "data", n_patients=4, files_per_patient=4, seconds=120)
    cfg = load_config("configs/default.yaml", [f"data.data_dir={root/'data'}", f"data.cache_dir={root/'cache'}",
                                               "data.neg_files_per_patient=1", "data.n_jobs=1", "train.epochs=1",
                                               "train.num_workers=0", "train.batch_size=32", "train.eval_batch_size=64",
                                               "eval.n_val_patients=1", "train.device=cpu"])
    build_cache(cfg, verbose=False)
    return cfg, WindowStore(cache_root(cfg), None, "patient"), root


def test_summary_parser_both_layouts(setup):
    cfg, store, root = setup
    s1 = parse_summary(root / "data/chb01/chb01-summary.txt")      # "Seizure Start Time:" layout
    s2 = parse_summary(root / "data/chb02/chb02-summary.txt")      # "Seizure 1 Start Time:" layout
    assert sum(len(v) > 0 for v in s1.values()) == 3 and sum(len(v) > 0 for v in s2.values()) == 3


def test_labels_and_postprocessing():
    t0 = np.arange(0, 40, 4.0)
    y, sz = label_windows(t0, 4.0, [(10, 22)], 2.0)
    assert y.tolist().count(1) >= 2 and (y == 1).sum() + (y == -1).sum() + (y == 0).sum() == len(t0)
    assert np.allclose(causal_smooth(np.array([0, 1, 1, 0.]), 2), [0, .5, 1, .5])
    b = np.array([0, 1, 0, 1, 1, 0, 0], bool)
    assert runs(b) == [(1, 1), (3, 4)] and min_duration(b, 2).tolist() == [0, 0, 0, 1, 1, 0, 0]
    assert dilate(np.array([0, 0, 1, 0, 0], bool), 1).tolist() == [0, 1, 1, 1, 0]


def test_cache_and_store(setup):
    cfg, store, _ = setup
    assert store.n_channels == 18 and store.x[0].shape[1:] == (18, 1024) and (store.y == 1).sum() > 0


def test_folds_have_no_leakage(setup):
    cfg, store, _ = setup
    for f in make_folds(store, cfg):
        te = set(store.pat[f.test_all].tolist())
        assert te.isdisjoint(set(store.pat[f.train_idx].tolist())) and te.isdisjoint(set(store.pat[f.val_all].tolist()))


@pytest.mark.parametrize("variant", ["neurotrans", "abl_no_adv", "setcn_bigru", "cnn1d"])
def test_train_and_eval_nn(setup, variant):
    cfg, store, _ = setup
    fold = make_folds(store, cfg, only={"chb01"})[0]
    res, prob, _ = run_nn_fold(cfg, store, fold, variant, 0, get_device(cfg), log=lambda *_: None)
    assert len(prob) == len(fold.test_all) and np.isfinite(prob).all() and 0 <= res["raw"]["auroc"] <= 1


def test_classical(setup):
    cfg, store, _ = setup
    fold = make_folds(store, cfg, only={"chb02"})[0]
    res, prob, _ = run_classical_fold(cfg, store, fold, "rf", 0)
    assert res["event"]["n_seizures"] > 0


def test_same_subject_never_crosses_folds(setup):
    cfg, store, _ = setup
    cfg = load_config("configs/default.yaml", ["eval.n_val_patients=1", "eval.same_subject_groups=[[chb01, chb02]]"])
    for f in make_folds(store, cfg):
        if f.name in ("chb01", "chb02"):
            twin = "chb02" if f.name == "chb01" else "chb01"
            used = set(f.info["train"]) | set(f.info["val"])
            assert twin not in used and twin in f.info["excluded_same_subject"]
