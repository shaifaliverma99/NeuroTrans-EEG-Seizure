"""Column-width figures for the Word (template) version, from results_full fold files. Black/grey markers so they stay readable in grayscale."""
import json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"], "font.size": 7})
HERE = Path(__file__).parent
R = HERE.parents[2] / "results_full" / "lopo"
F = [f"chb{i:02d}" for i in range(1, 25)]
SUBJ = {f: ("01/21" if f in ("chb01", "chb21") else f[3:]) for f in F}
S = list(dict.fromkeys(SUBJ.values()))
def vals(v, key):
    pf = {f: np.mean([json.load(open(R / v / f"seed{s}" / f / "fold.json"))[key[0]][key[1]] for s in (0, 1, 2)]) for f in F}
    return np.array([np.mean([pf[f] for f in F if SUBJ[f] == s]) for s in S])
M = [("rf", "Random forest", "s", "black", "none"), ("cnn1d", "1-D CNN", "o", "0.35", "full"), ("neurotrans", "Multi-expert network", "^", "black", "full")]
base = vals("cnn1d", ("raw", "auprc")); o = np.argsort(base)
fig, ax = plt.subplots(figsize=(3.3, 2.5)); x = np.arange(len(S))
for v, n, m, c, fs in M:
    ax.plot(x, vals(v, ("raw", "auprc"))[o], m, ms=3.6, color=c, mfc=("white" if fs == "none" else c), mew=0.7, label=n, ls="none")
ax.set_xticks(x); ax.set_xticklabels([S[i] for i in o], rotation=90, fontsize=5.5)
ax.set_ylabel("Test AUPRC"); ax.set_xlabel("Held-out subject (chb number), sorted by 1-D CNN")
ax.grid(alpha=.25, lw=.4); ax.legend(fontsize=6, frameon=False, loc="upper left"); plt.tight_layout(pad=.3)
plt.savefig(HERE / "docx_persubject.png", dpi=300)
from scipy.stats import spearmanr
prev = vals("neurotrans", ("post", "prevalence"))
fig, ax = plt.subplots(figsize=(3.3, 2.3))
for v, n, m, c, fs in M:
    a = vals(v, ("raw", "auprc")); ax.scatter(100 * prev, a, s=11, marker=m, edgecolor=c, facecolor=("white" if fs == "none" else c), linewidths=.7, label=n)
ax.plot(100 * np.sort(prev), np.sort(prev), "k:", lw=.8, label="Chance (= prevalence)")
ax.set_xscale("log"); ax.set_xlabel("Test prevalence (%)"); ax.set_ylabel("Test AUPRC"); ax.grid(alpha=.25, lw=.4)
ax.legend(fontsize=5.5, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, borderaxespad=0.2); plt.tight_layout(pad=.3)
plt.savefig(HERE / "docx_prev.png", dpi=300, bbox_inches="tight")
