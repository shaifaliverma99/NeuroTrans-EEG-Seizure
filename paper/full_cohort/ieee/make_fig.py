"""Per-subject AUPRC figure and AUPRC-vs-prevalence scatter, from results_full fold files."""
import glob, json, collections
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = Path(__file__).resolve().parents[3] / "results_full" / "lopo"
F = [f"chb{i:02d}" for i in range(1, 25)]
SUBJ = {f: ("chb01/21" if f in ("chb01", "chb21") else f[3:]) for f in F}
S = list(dict.fromkeys(SUBJ.values()))
def vals(v, key):
    pf = {f: np.mean([json.load(open(R / v / f"seed{s}" / f / "fold.json"))[key[0]][key[1]] for s in (0, 1, 2)]) for f in F}
    return np.array([np.mean([pf[f] for f in F if SUBJ[f] == s]) for s in S])
M = [("rf", "Random forest", "#1b6ca8", "s"), ("cnn1d", "1-D CNN", "#2a9d8f", "o"), ("neurotrans", "NeuroTrans-Net", "#d1495b", "D")]
base = vals("cnn1d", ("raw", "auprc")); o = np.argsort(base)
fig, ax = plt.subplots(figsize=(7.2, 2.6))
x = np.arange(len(S))
for v, n, c, m in M:
    ax.plot(x, vals(v, ("raw", "auprc"))[o], m + "-", ms=4, lw=0.8, color=c, label=n, alpha=.9)
ax.set_xticks(x); ax.set_xticklabels([S[i] for i in o], rotation=60, fontsize=7); ax.set_ylabel("Test AUPRC"); ax.set_xlabel("Held-out subject (sorted by CNN AUPRC)")
ax.grid(alpha=.3); ax.legend(fontsize=7, ncol=3, frameon=False, loc="upper left"); plt.tight_layout()
plt.savefig(Path(__file__).parent / "fig_persubject.pdf"); plt.savefig(Path(__file__).parent / "fig_persubject.png", dpi=200)

# ---- AUPRC vs prevalence (all seven main models pooled per subject) ----
from scipy.stats import spearmanr
prev = vals("neurotrans", ("post", "prevalence"))
fig, ax = plt.subplots(figsize=(3.4, 2.6))
rhos = {}
for v, n, c, m in M:
    a = vals(v, ("raw", "auprc")); ax.scatter(100 * prev, a, s=14, marker=m, color=c, label=n, alpha=.85)
    rhos[v] = spearmanr(prev, a)
ax.plot(100 * np.sort(prev), np.sort(prev), "k:", lw=.8, label="chance (= prevalence)")
ax.set_xscale("log"); ax.set_xlabel("Test prevalence (%)"); ax.set_ylabel("Test AUPRC"); ax.grid(alpha=.3); ax.legend(fontsize=5.5, frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.22))
plt.tight_layout(); plt.savefig(Path(__file__).parent / "fig_prev.pdf", bbox_inches="tight")
(Path(__file__).parent / "rho.tex").write_text("".join(f"\\newcommand{{\\rho{k.replace('_','').replace('1','one')}}}{{{r.statistic:.2f}}}\\newcommand{{\\rhop{k.replace('_','').replace('1','one')}}}{{{r.pvalue:.3f}}}\n" for k, r in rhos.items()))
print({k: (round(r.statistic, 2), round(r.pvalue, 3)) for k, r in rhos.items()})
