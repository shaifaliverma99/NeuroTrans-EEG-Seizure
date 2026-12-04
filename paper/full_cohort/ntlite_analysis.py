"""NT-Lite analysis as fixed in PREREG_NT_LITE.md section 5. Subject-level AUPRC (seeds averaged, chb01/chb21 merged, n=23)."""
import numpy as np, pandas as pd, json
from pathlib import Path
from scipy.stats import wilcoxon
from sklearn.metrics import average_precision_score, roc_auc_score
ROOT = Path(__file__).resolve().parents[2]
SRC = {m: ROOT / "results_full" / "lopo" / m for m in ["rf", "knn", "svm", "cnn1d", "tcn_bigru", "setcn_bigru", "neurotrans"]}
SRC["nt_lite"] = ROOT / "results_nt_lite" / "final_B" / "lopo" / "nt_lite"
FOLDS = [f"chb{i:02d}" for i in range(1, 25)]; SEEDS = [0, 1, 2]
SUBJ = lambda f: "chb01/chb21" if f in ("chb01", "chb21") else f
rows = []
for m, R in SRC.items():
    for f in FOLDS:
        for s in SEEDS:
            z = np.load(R / f"seed{s}" / f / "preds.npz"); y = z["y"]; p = z["prob"].astype(float); lab = y >= 0
            ok = y[lab].sum() > 0
            post = json.load(open(R / f"seed{s}" / f / "fold.json")).get("post", {})
            rows.append(dict(model=m, fold=f, seed=s, subj=SUBJ(f), auprc=average_precision_score(y[lab], p[lab]) if ok else np.nan,
                             auroc=roc_auc_score(y[lab], p[lab]) if ok else np.nan, bal=post.get("balanced_acc", np.nan)))
d = pd.DataFrame(rows)
S = d.groupby(["model", "subj"])[["auprc", "auroc", "bal"]].mean().reset_index()
A = S.pivot(index="subj", columns="model", values="auprc")
print("n subjects", len(A)); print(S.groupby("model")[["auprc", "auroc", "bal"]].mean().round(3).sort_values("auprc", ascending=False))
rng = np.random.default_rng(12345)
def paired(a, b):
    x = (A[a] - A[b]).values; n = len(x)
    ci = np.percentile([x[rng.integers(0, n, n)].mean() for _ in range(10000)], [2.5, 97.5])
    return x.mean(), ci[0], ci[1], wilcoxon(x).pvalue, int((x > 0).sum())
def holm(ps):
    o = np.argsort(ps); out = np.empty(len(ps)); mx = 0
    for i, k in enumerate(o): mx = max(mx, (len(ps) - i) * ps[k]); out[k] = min(1, mx)
    return out
prim = paired("nt_lite", "cnn1d")
print("PRIMARY nt_lite vs cnn1d: d=%.3f CI [%.3f, %.3f] p=%.3f better in %d/23" % prim)
sec = ["rf", "neurotrans", "tcn_bigru", "setcn_bigru", "svm", "knn"]
T = pd.DataFrame([(b,) + paired("nt_lite", b) for b in sec], columns=["vs", "d", "lo", "hi", "p", "n_better"]); T["holm"] = holm(T.p.values)
print(T.round(3).to_string(index=False))
A.to_csv(Path(__file__).parent / "ntlite_subject_auprc.csv"); T.to_csv(Path(__file__).parent / "ntlite_paired.csv", index=False)
