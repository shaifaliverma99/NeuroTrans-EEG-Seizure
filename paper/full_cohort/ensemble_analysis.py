"""Ensemble analysis on stored test predictions, as pre-specified in PREREG_ENSEMBLE.md. No retraining, no test labels used to build ensembles."""
import numpy as np, pandas as pd, json
from pathlib import Path
from scipy.stats import rankdata, wilcoxon
from sklearn.metrics import average_precision_score, roc_auc_score
ROOT = Path(__file__).resolve().parents[2]; R = ROOT / "results_full" / "lopo"
MAIN = ["rf", "knn", "svm", "cnn1d", "tcn_bigru", "setcn_bigru", "neurotrans"]
FOLDS = [f"chb{i:02d}" for i in range(1, 25)]; SEEDS = [0, 1, 2]
SUBJ = lambda f: "chb01/chb21" if f in ("chb01", "chb21") else f
def rk(p): return (rankdata(p) - 1) / (len(p) - 1)
rows = []
for f in FOLDS:
    for s in SEEDS:
        P, y = {}, None
        for m in MAIN:
            z = np.load(R / m / f"seed{s}" / f / "preds.npz"); P[m] = z["prob"].astype(float)
            if y is None: y = z["y"]
            else: assert np.array_equal(y, z["y"])
        lab = y >= 0; yl = y[lab]
        sc = {m: P[m][lab] for m in MAIN}
        sc["ENS-ALL"] = np.mean([rk(sc[m]) for m in MAIN], axis=0)
        sc["ENS-PROB"] = np.mean([sc[m] for m in MAIN], axis=0)
        sc["ENS-TOP2"] = np.mean([rk(sc["rf"]), rk(sc["cnn1d"])], axis=0)
        for k, v in sc.items():
            ok = yl.sum() > 0
            rows.append(dict(model=k, fold=f, seed=s, subj=SUBJ(f), auprc=average_precision_score(yl, v) if ok else np.nan,
                             auroc=roc_auc_score(yl, v) if ok else np.nan))
d = pd.DataFrame(rows)
subj = d.groupby(["model", "subj"])[["auprc", "auroc"]].mean().reset_index()
A = subj.pivot(index="subj", columns="model", values="auprc"); U = subj.pivot(index="subj", columns="model", values="auroc")
# sanity: reproduce the stored single-model AUPRC (tolerance: stored 'raw' metric)
chk = []
for m in ["rf", "cnn1d"]:
    st = {}
    for f in FOLDS:
        for s in SEEDS:
            st.setdefault(SUBJ(f), []).append(json.load(open(R / m / f"seed{s}" / f / "fold.json"))["raw"]["auprc"])
    chk.append((m, round(np.mean([np.mean(v) for v in st.values()]), 3), round(A[m].mean(), 3)))
print("sanity (stored vs recomputed mean AUPRC):", chk)
print(pd.DataFrame({"AUPRC": A.mean(), "AUPRC_sd": A.std(ddof=1), "AUROC": U.mean()}).loc[MAIN + ["ENS-ALL", "ENS-PROB", "ENS-TOP2"]].round(3))
rng = np.random.default_rng(12345)
def paired(a, b):
    x = (A[a] - A[b]).values; n = len(x)
    ci = np.percentile([x[rng.integers(0, n, n)].mean() for _ in range(10000)], [2.5, 97.5])
    return x.mean(), ci[0], ci[1], wilcoxon(x).pvalue, int((x > 0).sum())
res = [(a, b) + paired(a, b) for a, b in [("ENS-ALL", "rf"), ("ENS-ALL", "cnn1d"), ("ENS-PROB", "rf"), ("ENS-PROB", "cnn1d"), ("ENS-TOP2", "rf"), ("ENS-TOP2", "cnn1d")]]
T = pd.DataFrame(res, columns=["ensemble", "vs", "mean_dAUPRC", "ci_lo", "ci_hi", "p", "n_better"])
def holm(ps):
    o = np.argsort(ps); out = np.empty(len(ps)); mx = 0
    for i, k in enumerate(o): mx = max(mx, (len(ps) - i) * ps[k]); out[k] = min(1, mx)
    return out
T["holm_primary"] = np.nan; T.loc[:1, "holm_primary"] = holm(T.p[:2].values)   # primary: ENS-ALL vs rf, cnn (2 comparisons)
T["holm_all6"] = holm(T.p.values)
print(T.round(3).to_string(index=False))
A.to_csv(Path(__file__).parent / "ensemble_subject_auprc.csv"); T.to_csv(Path(__file__).parent / "ensemble_paired.csv", index=False)
