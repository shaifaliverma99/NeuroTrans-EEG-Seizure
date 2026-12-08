"""Test the paper's statement 'deep models lose more than classical models' when the filter is removed.
Paired over the 20 held-out patients (seeds averaged).  Exploratory, uncorrected, same conventions as the paper
(Wilcoxon signed-rank, 95% percentile bootstrap, 10,000 resamples, seed 12345).  Reads matched/results/*."""
import json, numpy as np
from scipy.stats import wilcoxon
R = "results/"
def load(f): return [json.loads(l) for l in open(R + f)]
rows = {s: [x for x in load(f"{s}_main") + load(f"{s}_neurotrans") if "bal_acc" in x] for s in ("filt", "rand")}
models = ["rf", "svm", "knn", "cnn1d", "tcn_bigru", "setcn_bigru", "neurotrans"]
folds = sorted({x["fold"] for x in rows["filt"]})
def bacc(s, m):
    return np.array([np.mean([x["bal_acc"] for x in rows[s] if x["model"] == m and x["fold"] == f]) for f in folds]) * 100
drop = {m: bacc("filt", m) - bacc("rand", m) for m in models}
print("patients:", len(folds))
for m in models:
    print(f"{m:12s} filt {bacc('filt', m).mean():5.1f}  rand {bacc('rand', m).mean():5.1f}  drop {drop[m].mean():5.2f}")
rng = np.random.default_rng(12345)
def paired(name, d):
    b = [rng.choice(d, len(d)).mean() for _ in range(10000)]
    print(f"{name:42s} mean {d.mean():+5.2f}  CI [{np.percentile(b,2.5):+5.2f}, {np.percentile(b,97.5):+5.2f}]  "
          f"Wilcoxon p={wilcoxon(d).pvalue:.3f}  (>0 in {(d>0).sum()}/20)")
classical = np.mean([drop[m] for m in ("rf", "svm", "knn")], axis=0)
deep = np.mean([drop[m] for m in ("cnn1d", "tcn_bigru", "setcn_bigru")], axis=0)
print("\nExtra drop of deep family over classical family (points):")
paired("deep(CNN,TCN,SE-TCN) - classical(RF,SVM,kNN)", deep - classical)
paired("CNN - random forest", drop["cnn1d"] - drop["rf"])
paired("TCN-BiGRU - random forest", drop["tcn_bigru"] - drop["rf"])
paired("SE-TCN-BiGRU - random forest", drop["setcn_bigru"] - drop["rf"])
paired("NeuroTrans-Net - random forest", drop["neurotrans"] - drop["rf"])
