"""Leakage-safe fold generators. Test data never contributes to training, early stopping or threshold selection."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Fold:
    name: str
    train_idx: np.ndarray        # labelled windows used for gradient updates
    val_all: np.ndarray          # every window of the validation recordings (time ordered)
    test_all: np.ndarray         # every window of the test recordings (time ordered)
    domain_key: str              # 'patient' | 'file'  -> what the adversarial head tries to hide
    domain_map: dict = field(default_factory=dict)
    info: dict = field(default_factory=dict)


def make_folds(store, cfg, seed: int = 0, only=None) -> list[Fold]:
    proto = cfg.eval.protocol
    if proto == "lopo":
        return _lopo(store, cfg, seed, only)
    if proto == "patient_specific":
        return _patient_specific(store, cfg, seed, only)
    raise ValueError(f"unknown protocol {proto}")


DEFAULT_SAME_SUBJECT = [["chb01", "chb21"]]      # CHB-MIT: chb21 is chb01 recorded 1.5 years later


def _same_subject_groups(cfg):
    g = cfg.eval.get("same_subject_groups", None)
    return DEFAULT_SAME_SUBJECT if g is None else [list(x) for x in g]


def _lopo(store, cfg, seed, only):
    pats = [p for p in store.patients if store.patient_has_seizure(p)]
    groups = _same_subject_groups(cfg)
    if len(pats) < 3:
        raise RuntimeError(f"LOPO needs >= 3 patients with seizures, found {pats}")
    folds = []
    for test_p in pats:
        if only and test_p not in only:
            continue
        # recordings of the same subject as the test patient must not appear in training OR validation
        banned = {test_p} | {q for g in groups if test_p in g for q in g}
        others = [p for p in pats if p not in banned]
        if len(others) < 2:
            raise RuntimeError(f"fold {test_p}: only {len(others)} other subjects remain after excluding {sorted(banned)}")
        rng = np.random.default_rng(1000 * seed + pats.index(test_p))
        nv = max(1, min(int(cfg.eval.n_val_patients), len(others) - 1))
        val = sorted(rng.choice(others, nv, replace=False).tolist())
        train = [p for p in others if p not in val]
        dmap = {store.patients.index(p): k for k, p in enumerate(train)}
        folds.append(Fold(
            name=test_p, train_idx=store.idx_of_patients(train, labelled_only=True),
            val_all=store.idx_of_patients(val), test_all=store.idx_of_patients([test_p]),
            domain_key="patient", domain_map=dmap, info=dict(train=train, val=val, test=[test_p], excluded_same_subject=sorted(banned - {test_p}))))
    return folds


def _patient_specific(store, cfg, seed, only):
    """Leave-one-seizure-file-out inside every patient (no window of a test seizure file is ever seen in training)."""
    folds = []
    for p in store.patients:
        fids = [i for i, r in enumerate(store.records) if r["patient"] == p]
        sz = [i for i in fids if store.records[i]["seizures"]]
        clean = [i for i in fids if not store.records[i]["seizures"]]
        if len(sz) < 3:
            continue
        for j, f in enumerate(sz):
            name = f"{p}_{store.records[f]['file']}"
            if only and p not in only and name not in only:
                continue
            val_sz = sz[(j + 1) % len(sz)]
            test = [f] + ([clean[j % len(clean)]] if clean else [])
            val = [val_sz] + ([clean[(j + 1) % len(clean)]] if len(clean) > 1 else [])
            train = [i for i in fids if i not in test and i not in val]
            tr_idx = store.idx_of_files(train, labelled_only=True)
            if (store.y[tr_idx] == 1).sum() == 0:
                continue
            dmap = {i: k for k, i in enumerate(train)}
            folds.append(Fold(name=name, train_idx=tr_idx, val_all=store.idx_of_files(val), test_all=store.idx_of_files(test),
                              domain_key="file", domain_map=dmap, info=dict(patient=p, test=test, val=val)))
    return folds
