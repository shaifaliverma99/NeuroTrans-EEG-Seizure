"""Step 2: train + evaluate one or more variants with leakage-safe folds (resumable).

  python run_experiments.py --variants neurotrans                       # proposed model, LOPO over all patients
  python run_experiments.py --variants rf cnn1d setcn_bigru neurotrans  # baselines + proposed
  python run_experiments.py --variants ablations                        # full ablation study
  python run_experiments.py --variants neurotrans --test_patients chb01 chb05 --set train.epochs=5   # quick try
Results: results/<protocol>/<variant>/seed<k>/<fold>/{fold.json,preds.npz,model.pt}
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from seizure.config import load_config, to_plain
from seizure.data.cache import build_cache, cache_root
from seizure.data.dataset import WindowStore
from seizure.models.registry import ABLATION_ORDER, BASELINE_ORDER, CLASSICAL, VARIANTS
from seizure.training.splits import make_folds
from seizure.training.trainer import device_summary, get_device, precision_of, run_classical_fold, run_nn_fold


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--variants", nargs="+", default=None, help="names, or: ablations | baselines | all")
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--test_patients", nargs="*", default=None, help="only these test folds (e.g. chb01 chb05)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--no_save_model", action="store_true")
    a = ap.parse_args()

    cfg = load_config(a.config, a.set)
    variants = a.variants or [cfg.model.variant]
    expanded = []
    for v in variants:
        expanded += {"ablations": ABLATION_ORDER, "baselines": BASELINE_ORDER, "all": BASELINE_ORDER + ABLATION_ORDER}.get(v, [v])
    variants = list(dict.fromkeys(expanded))
    for v in variants:
        if v not in VARIANTS and v not in CLASSICAL:
            raise SystemExit(f"unknown variant '{v}'. Options: {VARIANTS + list(CLASSICAL)}")
    seeds = a.seeds if a.seeds is not None else list(cfg.eval.seeds)

    if not (cache_root(cfg) / "manifest.json").exists():
        print("No cache found -> preprocessing first")
        build_cache(cfg)
    device = get_device(cfg)
    print("Device:", device_summary(device), "| precision:", precision_of(cfg, device))
    store = WindowStore(cache_root(cfg), None, cfg.data.feat_norm)
    n_pos = int((store.y == 1).sum())
    print(f"Store: {len(store.y)} windows, {n_pos} seizure windows, patients={store.patients}")

    for variant in variants:
        for seed in seeds:
            folds = make_folds(store, cfg, seed, set(a.test_patients) if a.test_patients else None)
            print(f"\n=== {variant} | protocol={cfg.eval.protocol} | seed={seed} | {len(folds)} folds ===")
            for fold in folds:
                out_dir = Path(a.out) / cfg.eval.protocol / variant / f"seed{seed}" / fold.name
                if (out_dir / "fold.json").exists():
                    print(f"[skip] {fold.name} (already done)")
                    continue
                out_dir.mkdir(parents=True, exist_ok=True)
                t0 = time.time()
                if variant in CLASSICAL:
                    res, pt, model = run_classical_fold(cfg, store, fold, variant, seed)
                else:
                    res, pt, model = run_nn_fold(cfg, store, fold, variant, seed, device)
                res.update(variant=variant, seed=seed, fold=fold.name, protocol=cfg.eval.protocol, info=fold.info,
                           config=to_plain(cfg))
                extra = res.pop("_extra", {})
                np.savez_compressed(out_dir / "preds.npz", idx=fold.test_all, prob=pt, y=store.y[fold.test_all],
                                    t0=store.t0[fold.test_all], file_id=store.file_idx[fold.test_all], **extra)
                if model is not None and not a.no_save_model:
                    torch.save(model.state_dict(), out_dir / "model.pt")
                (out_dir / "fold.json").write_text(json.dumps(res, indent=1, default=float))
                p, e = res["post"], res["event"]
                print(f"[{variant}] {fold.name}: AUROC {res['raw']['auroc']:.3f} AUPRC {res['raw']['auprc']:.3f} | "
                      f"sens {p['sensitivity']:.3f} spec {p['specificity']:.3f} | event-sens {e['event_sensitivity']:.2f} "
                      f"FA/h {e['fa_per_hour']:.2f}  ({time.time() - t0:.0f}s)")
            if device.type == "cuda":
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
