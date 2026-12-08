"""Steps A (tuned post-processing) and B (causal temporal second stage), offline, as specified in PREREG_AB.md.

python -I allwindow/run_ab.py            # writes allwindow/out/*.csv and allwindow/out/report.md
"""
import itertools
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import *  # noqa

BASE = "results_nt_lite/final_B/lopo/nt_lite"
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)

SMOOTHERS = [("mean", k) for k in (1, 3, 5, 9, 15)] + [("median", k) for k in (3, 5, 9)] + \
            [("ema", a) for a in (0.5, 0.3, 0.15)]
MINC = (1, 2, 3, 5)
THR = np.round(np.arange(0.10, 0.901, 0.05), 2)
N_GROUPS = 6


def smooth(score, fid, kind, par):
    if kind == "mean":
        fn = lambda x: causal_mean(x, par)
    elif kind == "median":
        fn = lambda x: causal_median(x, par)
    else:
        fn = lambda x: causal_ema(x, par)
    return per_file(fid, fn, score)


# ------------------------------------------------------------------ grid of counts for one fold and one base score
def grid_task(args):
    score, y, t0, fid, seizures = args
    S, M, T = len(SMOOTHERS), len(MINC), len(THR)
    cnt = np.zeros((S, M, T, 3))      # n_det, n_sz, n_fa
    hours = 0.0
    ap = np.zeros(S)
    for si, (kind, par) in enumerate(SMOOTHERS):
        sm = smooth(score, fid, kind, par)
        ap[si] = auprc(y, sm)
        for mi, mc in enumerate(MINC):
            for ti, thr in enumerate(THR):
                al = alarms_from_scores(sm, fid, thr, mc)
                ec = event_counts(al, t0, fid, seizures, mc)
                cnt[si, mi, ti] = (ec["n_det"], ec["n_sz"], ec["n_fa"])
                hours = ec["hours"]
    return cnt, hours, ap


def compute_grid(folds, scores, pool):
    """scores: list aligned with folds. Returns dict (seed, patient) -> (cnt, hours, ap)."""
    res = pool.map(grid_task, [(s, f.y, f.t0, f.fid, f.seizures) for f, s in zip(folds, scores)], chunksize=1)
    return {(f.seed, f.patient): r for f, r in zip(folds, res)}


# ------------------------------------------------------------------ selection (nested leave-one-patient-out)
SAME = {"chb01": "chb21", "chb21": "chb01"}


def select(grid, seed, patient):
    tot = np.zeros((len(SMOOTHERS), len(MINC), len(THR), 3))
    for (s, p), (cnt, *_rest) in grid.items():
        if s != seed or p == patient or p == SAME.get(patient):
            continue
        tot += cnt
    det, sz, fa = tot[..., 0], tot[..., 1], tot[..., 2]
    den = 2 * det + (sz - det) + fa
    f1 = np.where(den > 0, 2 * det / np.maximum(den, 1e-9), 0.0)
    best = f1.max()
    cand = np.argwhere(np.isclose(f1, best))
    cand = sorted(cand.tolist(), key=lambda c: (fa[tuple(c)], c))   # tie-break: fewer false alarms
    return tuple(cand[0]), float(best)


# ------------------------------------------------------------------ stage-2 features and cross-fitting
LAGS = (0, 1, 2, 3, 4, 6, 8, 12, 16)


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def features(prob, fid):
    z = logit(prob)
    F = np.zeros((len(z), len(LAGS) + 3 * 2 + 1 + 1))
    for f in np.unique(fid):
        m = np.where(fid == f)[0]
        s = pd.Series(z[m])
        cols = [s.shift(l).bfill().to_numpy() if l else s.to_numpy() for l in LAGS]
        for w in (3, 9, 30):
            cols.append(s.rolling(w, min_periods=1).mean().to_numpy())
        for w in (3, 9, 30):
            cols.append(s.rolling(w, min_periods=1).max().to_numpy())
        cols.append(s.rolling(9, min_periods=2).std().fillna(0).to_numpy())
        cols.append(s.to_numpy() - s.rolling(30, min_periods=1).mean().to_numpy())
        F[m] = np.column_stack(cols)
    return F


def groups_of(patients):
    ps = sorted(patients)
    g = {p: i % N_GROUPS for i, p in enumerate(ps)}
    if "chb01" in g and "chb21" in g:
        g["chb21"] = g["chb01"]
    return g


def fit_predict(kind, Xtr, ytr, Xte):
    w = np.where(ytr == 1, (ytr == 0).sum() / max((ytr == 1).sum(), 1), 1.0)
    if kind == "lr":
        sc = StandardScaler().fit(Xtr)
        m = LogisticRegression(C=1.0, max_iter=500, class_weight="balanced").fit(sc.transform(Xtr), ytr)
        return m.predict_proba(sc.transform(Xte))[:, 1]
    m = HistGradientBoostingClassifier(max_depth=3, max_iter=100, learning_rate=0.1, random_state=0)
    m.fit(Xtr, ytr, sample_weight=w)
    return m.predict_proba(Xte)[:, 1]


def stage2_scores(folds, kind):
    """Cross-fitted second-stage score for every fold (seed-wise)."""
    out = {}
    feats = {(f.seed, f.patient): features(f.prob, f.fid) for f in folds}
    grp = groups_of({f.patient for f in folds})
    for seed in sorted({f.seed for f in folds}):
        fs = [f for f in folds if f.seed == seed]
        for g in range(N_GROUPS):
            tr = [f for f in fs if grp[f.patient] != g]
            te = [f for f in fs if grp[f.patient] == g]
            if not te:
                continue
            Xtr = np.vstack([feats[(f.seed, f.patient)][f.y >= 0] for f in tr])
            ytr = np.concatenate([f.y[f.y >= 0] for f in tr])
            for f in te:
                out[(f.seed, f.patient)] = fit_predict(kind, Xtr, ytr, feats[(f.seed, f.patient)])
            print(f"  stage2 {kind} seed{seed} group{g}: trained on {len(tr)} patients", flush=True)
    return [out[(f.seed, f.patient)] for f in folds]


# ------------------------------------------------------------------ evaluation of a chosen config on the held-out fold
def evaluate(f, score, sel):
    (si, mi, ti), _ = sel
    kind, par = SMOOTHERS[si]
    sm = smooth(score, f.fid, kind, par)
    mc, thr = MINC[mi], THR[ti]
    ec = event_counts(alarms_from_scores(sm, f.fid, thr, mc), f.t0, f.fid, f.seizures, mc)
    return dict(det=ec["n_det"], sz=ec["n_sz"], fa=ec["n_fa"], hours=ec["hours"],
                lat=float(np.mean(ec["lat"])) if ec["lat"] else np.nan, auprc=auprc(f.y, sm),
                cfg=f"{kind}{par}/mc{mc}/thr{thr}")


def evaluate_baseline(f):
    sm = per_file(f.fid, lambda x: causal_mean(x, 3), f.prob)
    ec = event_counts(alarms_from_scores(sm, f.fid, f.thr, 2), f.t0, f.fid, f.seizures, 2)
    return dict(det=ec["n_det"], sz=ec["n_sz"], fa=ec["n_fa"], hours=ec["hours"],
                lat=float(np.mean(ec["lat"])) if ec["lat"] else np.nan, auprc=auprc(f.y, sm),
                cfg=f"mean3/mc2/thr{f.thr:.3f}")


def run_system(name, folds, scores, pool, rows):
    grid = compute_grid(folds, scores, pool)
    for f, sc in zip(folds, scores):
        sel = select(grid, f.seed, f.patient)
        r = evaluate(f, sc, sel)
        r.update(system=name, patient=f.patient, seed=f.seed, tune_f1=sel[1])
        rows.append(r)
    print(f"{name} done", flush=True)


def per_patient(df):
    d = df.groupby(["system", "patient"]).agg(det=("det", "sum"), sz=("sz", "sum"), fa=("fa", "sum"),
                                              hours=("hours", "sum"), lat=("lat", "mean"), auprc=("auprc", "mean")).reset_index()
    d["event_sens"] = d.det / d.sz
    d["fa_per_h"] = d.fa / d.hours
    den = 2 * d.det + (d.sz - d.det) + d.fa
    d["event_f1"] = 2 * d.det / den
    return d


def paired(d, a, b, col, rng):
    x = d[d.system == a].set_index("patient")[col]
    y = d[d.system == b].set_index("patient")[col]
    diff = (x - y).dropna()
    boots = [rng.choice(diff.values, len(diff)).mean() for _ in range(10000)]
    try:
        p = wilcoxon(diff.values).pvalue
    except ValueError:
        p = float("nan")
    return dict(contrast=f"{a} - {b}", metric=col, n=len(diff), mean_diff=diff.mean(),
                ci_lo=np.percentile(boots, 2.5), ci_hi=np.percentile(boots, 97.5), wilcoxon_p=p,
                wins=int((diff > 0).sum()), losses=int((diff < 0).sum()))


def main():
    folds = load_folds(BASE)
    print(len(folds), "folds", flush=True)
    rows = [dict(evaluate_baseline(f), system="baseline", patient=f.patient, seed=f.seed, tune_f1=np.nan) for f in folds]
    with Pool(96) as pool:
        run_system("A", folds, [f.prob for f in folds], pool, rows)
        for kind, name in (("lr", "B_logistic"), ("gbm", "B_gbm")):
            sc = stage2_scores(folds, kind)
            run_system(name, folds, sc, pool, rows)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "per_fold.csv", index=False)
    d = per_patient(df)
    d.to_csv(OUT / "per_patient.csv", index=False)

    rng = np.random.default_rng(12345)
    st = [paired(d, "A", "baseline", "event_f1", rng), paired(d, "B_logistic", "A", "event_f1", rng)]
    for col in ("auprc", "event_sens", "fa_per_h", "lat"):
        st.append(paired(d, "A", "baseline", col, rng))
        st.append(paired(d, "B_logistic", "A", col, rng))
        st.append(paired(d, "B_gbm", "A", col, rng))
    st.append(paired(d, "B_gbm", "A", "event_f1", rng))
    pd.DataFrame(st).to_csv(OUT / "paired_stats.csv", index=False)

    pooled = df.groupby("system").agg(det=("det", "sum"), sz=("sz", "sum"), fa=("fa", "sum"), hours=("hours", "sum"))
    pooled["event_sens"] = pooled.det / pooled.sz
    pooled["fa_per_h"] = pooled.fa / pooled.hours
    pooled["event_f1"] = [event_f1(r.det, r.sz, r.fa) for r in pooled.itertuples()]
    summ = d.groupby("system")[["event_f1", "event_sens", "fa_per_h", "auprc", "lat"]].mean()
    (OUT / "report.md").write_text("## Mean over 24 patients\n\n" + summ.round(3).to_markdown() +
                                   "\n\n## Pooled counts (3 seeds)\n\n" + pooled.round(3).to_markdown() +
                                   "\n\n## Paired contrasts (24 patients)\n\n" +
                                   pd.DataFrame(st).round(4).to_markdown(index=False) + "\n")
    print((OUT / "report.md").read_text())


if __name__ == "__main__":
    main()
