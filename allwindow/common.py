"""Offline utilities for the all-window study: load saved per-window predictions and re-score them.

Everything here works on `preds.npz` files written by run_experiments.py (prob, y, t0, file_id), so no EDF data,
cache or GPU is needed.  Event scoring mirrors seizure/evaluation/metrics.py exactly, except that seizure intervals are
reconstructed from the window labels (a run of y==1 windows -> [first t0, last t0 + window]).  The reconstruction is
checked against the stored fold.json event counts by `check_baseline.py`.
"""
from __future__ import annotations

import glob
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

WIN = 4.0      # window length = stride (s)
TOL = 10.0     # event tolerance (s), as in configs/default.yaml
REFR = 30.0    # refractory (s)


@dataclass
class Fold:
    patient: str
    seed: int
    prob: np.ndarray
    y: np.ndarray
    t0: np.ndarray
    fid: np.ndarray
    thr: float            # threshold stored by the original run (chosen on 2 validation patients)
    stored_event: dict
    stored_post_auprc: float
    stored_raw_auprc: float
    seizures: dict        # file id -> list of (onset, offset), reconstructed from labels


def runs(b):
    if len(b) == 0:
        return []
    d = np.diff(np.concatenate([[0], b.astype(np.int8), [0]]))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0] - 1))


def reconstruct_seizures(y, t0, fid):
    out = {}
    for f in np.unique(fid):
        m = np.where(fid == f)[0]
        out[int(f)] = [(float(t0[m][s]), float(t0[m][e]) + WIN) for s, e in runs(y[m] == 1)]
    return out


def load_folds(base: str, seeds=(0, 1, 2)):
    folds = []
    for s in seeds:
        for p in sorted(glob.glob(f"{base}/seed{s}/*/preds.npz")):
            d = np.load(p)
            j = json.load(open(p.replace("preds.npz", "fold.json")))
            y = d["y"].astype(int)
            if (y == 1).sum() == 0:
                continue
            folds.append(Fold(patient=Path(p).parent.name, seed=s, prob=d["prob"].astype(np.float64), y=y,
                              t0=d["t0"].astype(np.float64), fid=d["file_id"], thr=float(j["threshold"]),
                              stored_event=j["event"], stored_post_auprc=j["post"]["auprc"],
                              stored_raw_auprc=j["raw"]["auprc"],
                              seizures=reconstruct_seizures(y, d["t0"], d["file_id"])))
    return folds


# ------------------------------------------------------------------ post-processing primitives (per recording)
def causal_mean(p, k):
    if k <= 1:
        return p
    c = np.cumsum(np.insert(p, 0, 0.0))
    i = np.arange(len(p))
    lo = np.maximum(0, i - k + 1)
    return (c[i + 1] - c[lo]) / (i + 1 - lo)


def causal_median(p, k):
    if k <= 1:
        return p
    return np.array([np.median(p[max(0, i - k + 1): i + 1]) for i in range(len(p))])


def causal_ema(p, alpha):
    out = np.empty_like(p)
    acc = p[0] if len(p) else 0.0
    for i, v in enumerate(p):
        acc = alpha * v + (1 - alpha) * acc
        out[i] = acc
    return out


def per_file(fold_fid, fn, x):
    out = np.array(x, dtype=np.float64)
    for f in np.unique(fold_fid):
        m = np.where(fold_fid == f)[0]
        out[m] = fn(out[m])
    return out


def min_duration(b, m):
    out = np.zeros_like(b, dtype=bool)
    for s, e in runs(b):
        if e - s + 1 >= m:
            out[s: e + 1] = True
    return out


def alarms_from_scores(score, fid, thr, min_consec):
    """Boolean alarm vector after thresholding + minimum run length, per recording."""
    b = np.zeros(len(score), dtype=bool)
    for f in np.unique(fid):
        m = np.where(fid == f)[0]
        b[m] = min_duration(score[m] >= thr, min_consec)
    return b


def event_counts(alarm, t0, fid, seizures, min_consec):
    """Mirror of metrics.event_metrics; returns detected seizures, total seizures, false alarms, hours, latencies."""
    refr = int(round(REFR / WIN))
    n_sz = n_det = n_fa = 0
    lat, hours = [], 0.0
    for f in np.unique(fid):
        m = np.where(fid == f)[0]
        tt = t0[m]
        hours += len(m) * WIN / 3600.0
        merged = []
        for s, en in runs(alarm[m]):
            if merged and s - merged[-1][1] <= refr:
                merged[-1][1] = en
            else:
                merged.append([s, en])
        al = [(tt[s + min_consec - 1] + WIN if s + min_consec - 1 < len(tt) else tt[-1] + WIN, tt[s], tt[en] + WIN)
              for s, en in merged]
        sz = seizures.get(int(f), [])
        n_sz += len(sz)
        for a, b in sz:
            hit = [t for t, *_ in al if a - TOL <= t <= b + TOL]
            if hit:
                n_det += 1
                lat.append(min(hit) - a)
        for t, s0, s1 in al:
            if not any(s1 >= a - TOL and s0 <= b + TOL for a, b in sz):
                n_fa += 1
    return dict(n_sz=n_sz, n_det=n_det, n_fa=n_fa, hours=hours, lat=lat)


def auprc(y, score):
    lab = y >= 0
    return float(average_precision_score(y[lab], score[lab])) if (y[lab] == 1).any() else float("nan")


def event_f1(n_det, n_sz, n_fa):
    """Event-level F1 from counts: TP=detected, FN=missed, FP=false alarms."""
    d = 2 * n_det + (n_sz - n_det) + n_fa
    return 2 * n_det / d if d else 0.0
