"""Window-level + event-level metrics, post-processing (causal smoothing, min-duration, collar)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve


def safe_auc(y, p):
    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")


def safe_ap(y, p):
    return float(average_precision_score(y, p)) if len(np.unique(y)) == 2 else float("nan")


def causal_smooth(p: np.ndarray, k: int) -> np.ndarray:
    if k <= 1 or len(p) == 0:
        return p
    c = np.cumsum(np.insert(p, 0, 0.0))
    out = np.empty_like(p, dtype=np.float64)
    for i in range(len(p)):
        lo = max(0, i - k + 1)
        out[i] = (c[i + 1] - c[lo]) / (i + 1 - lo)
    return out


def runs(b: np.ndarray):
    """[(start, end_inclusive)] of consecutive True values."""
    if len(b) == 0:
        return []
    d = np.diff(np.concatenate([[0], b.astype(np.int8), [0]]))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0] - 1))


def min_duration(b: np.ndarray, m: int) -> np.ndarray:
    out = np.zeros_like(b, dtype=bool)
    for s, e in runs(b):
        if e - s + 1 >= m:
            out[s : e + 1] = True
    return out


def dilate(b: np.ndarray, n: int) -> np.ndarray:
    if n <= 0:
        return b
    out = b.copy()
    for s, e in runs(b):
        out[max(0, s - n) : e + n + 1] = True
    return out


def smooth_per_file(store, idx: np.ndarray, p: np.ndarray, k: int) -> np.ndarray:
    """Apply causal smoothing within each recording (idx must be sorted global window indices)."""
    out = np.array(p, dtype=np.float64)
    fi = store.file_idx[idx]
    for f in np.unique(fi):
        m = np.where(fi == f)[0]
        out[m] = causal_smooth(out[m], k)
    return out


def choose_threshold(y, p, criterion="f1", fixed=0.5):
    if criterion == "fixed" or len(np.unique(y)) < 2:
        return float(fixed)
    if criterion == "youden":
        fpr, tpr, thr = roc_curve(y, p)
        return float(thr[np.argmax(tpr - fpr)])
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    return float(thr[np.argmax(f1[:-1])]) if len(thr) else float(fixed)


def window_metrics(y, pred, prob=None) -> dict:
    y, pred = np.asarray(y).astype(int), np.asarray(pred).astype(int)
    tp = int(((y == 1) & (pred == 1)).sum()); tn = int(((y == 0) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum()); fn = int(((y == 1) & (pred == 0)).sum())
    sens = tp / max(tp + fn, 1) if (tp + fn) else float("nan")
    spec = tn / max(tn + fp, 1) if (tn + fp) else float("nan")
    prec = tp / max(tp + fp, 1) if (tp + fp) else float("nan")
    f1 = 2 * tp / max(2 * tp + fp + fn, 1) if (tp + fn) else float("nan")
    mcc_den = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (tp * tn - fp * fn) / mcc_den if mcc_den > 0 else float("nan")
    bacc = np.nanmean([sens, spec])
    out = dict(tp=tp, tn=tn, fp=fp, fn=fn, sensitivity=sens, specificity=spec, precision=prec, f1=f1, mcc=float(mcc),
               balanced_acc=float(bacc), accuracy=(tp + tn) / max(len(y), 1))
    if prob is not None:
        out["auroc"], out["auprc"] = safe_auc(y, prob), safe_ap(y, prob)
        out["prevalence"] = float(y.mean()) if len(y) else float("nan")
    return out


def event_metrics(store, idx: np.ndarray, b_alarm: np.ndarray, cfg) -> dict:
    """Event-based sensitivity, false alarms / hour and detection latency over the files in `idx`."""
    e = cfg.eval
    tol, win, stride = float(e.event_tolerance_sec), store.window_sec, store.stride_sec
    mc = int(e.min_consecutive)
    refr = int(round(float(e.refractory_sec) / stride))
    fi = store.file_idx[idx]
    n_sz = n_det = n_fa = 0
    lat, hours = [], 0.0
    for f in np.unique(fi):
        m = np.where(fi == f)[0]
        t0 = store.t0[idx[m]]
        hours += len(m) * stride / 3600.0
        rs = runs(b_alarm[m])
        merged = []
        for s, en in rs:                                  # merge alarms closer than the refractory period
            if merged and s - merged[-1][1] <= refr:
                merged[-1][1] = en
            else:
                merged.append([s, en])
        alarms = [(t0[s + mc - 1] + win if s + mc - 1 < len(t0) else t0[-1] + win, t0[s], t0[en] + win) for s, en in merged]
        seiz = store.records[f]["seizures"]
        n_sz += len(seiz)
        for a, b in seiz:
            hit = [t for t, *_ in alarms if a - tol <= t <= b + tol]
            if hit:
                n_det += 1
                lat.append(min(hit) - a)
        for t, s0, s1 in alarms:
            if not any(s1 >= a - tol and s0 <= b + tol for a, b in seiz):
                n_fa += 1
    return dict(n_seizures=n_sz, n_detected=n_det, event_sensitivity=(n_det / n_sz) if n_sz else float("nan"),
                n_false_alarms=n_fa, hours=hours, fa_per_hour=n_fa / hours if hours > 0 else float("nan"),
                latency_mean_s=float(np.mean(lat)) if lat else float("nan"))


def evaluate_fold(store, idx_all, prob, thr, cfg) -> dict:
    """idx_all: all windows (sorted) of the evaluation set; prob: raw probabilities for them."""
    e = cfg.eval
    y_all = store.y[idx_all]
    lab = y_all >= 0
    ps = smooth_per_file(store, idx_all, prob, int(e.smooth_k))
    b0 = ps >= thr
    b1 = np.zeros_like(b0)
    fi = store.file_idx[idx_all]
    for f in np.unique(fi):                              # min-duration filter per recording
        m = np.where(fi == f)[0]
        b1[m] = min_duration(b0[m], int(e.min_consecutive))
    b2 = np.zeros_like(b1)
    for f in np.unique(fi):                              # collar dilation per recording
        m = np.where(fi == f)[0]
        b2[m] = dilate(b1[m], int(e.collar_windows))
    res = dict(threshold=float(thr))
    res["raw"] = window_metrics(y_all[lab], (prob >= thr)[lab], prob[lab])
    res["post"] = window_metrics(y_all[lab], b2[lab], ps[lab])
    res["event"] = event_metrics(store, idx_all, b1, cfg)
    return res
