"""Build the LaTeX result tables for main.tex directly from results/lopo/*/seed*/*/fold.json.

No number in the paper tables is typed by hand. Run from the repository root:
    python paper/draft/make_tables.py
Seeds are averaged per patient first; mean +- std (ddof=1) is then taken ACROSS patients.
A model is only listed as complete if every (patient, seed) fold exists; otherwise it is marked.
"""
import collections
import glob
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
PATIENTS = ["chb01", "chb02", "chb03", "chb05", "chb08"]
SEEDS = [0, 1, 2]
NAMES = {"cnn1d": "1-D CNN", "svm": "SVM", "setcn_bigru": "SE-TCN-BiGRU", "knn": "kNN", "rf": "Random Forest",
         "tcn_bigru": "TCN-BiGRU", "neurotrans": "NeuroTrans-Net (proposed)"}
ORDER = ["rf", "knn", "svm", "cnn1d", "tcn_bigru", "setcn_bigru", "neurotrans"]

# metric extractors: (header, function(fold dict) -> float)
METRICS = [
    ("AUROC", lambda d: d["raw"]["auroc"]),
    ("AUPRC", lambda d: d["raw"]["auprc"]),
    ("Bal.\\ acc.", lambda d: d["post"]["balanced_acc"]),
    ("Precision", lambda d: d["post"]["precision"]),
    ("Sens.", lambda d: d["post"]["sensitivity"]),
    ("Event sens.", lambda d: d["event"]["event_sensitivity"]),
    ("FA/h", lambda d: d["event"]["fa_per_hour"]),
]

data = collections.defaultdict(lambda: collections.defaultdict(dict))  # variant -> patient -> seed -> fold dict
for f in glob.glob(str(ROOT / "results/lopo/*/seed*/*/fold.json")):
    d = json.load(open(f))
    data[d["variant"]][d["fold"]][d["seed"]] = d


def complete(v):
    return all(s in data[v].get(p, {}) for p in PATIENTS for s in SEEDS)


def per_patient(v, fn):
    return np.array([np.mean([fn(data[v][p][s]) for s in SEEDS]) for p in PATIENTS])


rows, incomplete = [], []
for v in ORDER:
    if v not in data:
        continue
    if not complete(v):
        n = sum(len(data[v].get(p, {})) for p in PATIENTS)
        incomplete.append(f"{NAMES[v]} ({n}/{len(PATIENTS) * len(SEEDS)} folds)")
        continue
    cells = []
    for _, fn in METRICS:
        x = per_patient(v, fn)
        cells.append(f"${x.mean():.3f} \\pm {x.std(ddof=1):.3f}$" if fn is not METRICS[6][1] else f"${x.mean():.2f} \\pm {x.std(ddof=1):.2f}$")
    rows.append((v, cells))

# bold the best value per column (higher is better except FA/h)
best = {}
for j in range(len(METRICS)):
    vals = [(float(r[1][j].split("\\pm")[0].strip("$ ")), r[0]) for r in rows]
    best[j] = (min if METRICS[j][0] == "FA/h" else max)(vals)[1] if vals else None

lines = ["\\begin{tabular}{l" + "c" * len(METRICS) + "}", "\\toprule",
         "Model & " + " & ".join(h for h, _ in METRICS) + " \\\\", "\\midrule"]
for v, cells in rows:
    cells = [(c.replace("$", "").join(["$\\mathbf{", "}$"])) if best[j] == v else c for j, c in enumerate(cells)]
    lines.append(NAMES[v] + " & " + " & ".join(cells) + " \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
(OUT / "tab_main.tex").write_text("\n".join(lines) + "\n")

# per-patient AUPRC table
lines = ["\\begin{tabular}{l" + "c" * len(PATIENTS) + "}", "\\toprule", "Model & " + " & ".join(p.replace("chb", "chb") for p in PATIENTS) + " \\\\", "\\midrule"]
for v in ORDER:
    if v in data and complete(v):
        x = per_patient(v, lambda d: d["raw"]["auprc"])
        lines.append(NAMES[v] + " & " + " & ".join(f"{a:.3f}" for a in x) + " \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
(OUT / "tab_perpatient.tex").write_text("\n".join(lines) + "\n")

# prevalence (label-free property of the test data) for the caption
prev = np.mean([np.mean([data[v][p][s]["post"]["prevalence"] for s in data[v][p]]) for v in data for p in data[v]])
(OUT / "prevalence.tex").write_text(f"{100 * prev:.2f}\\%")
print("complete models:", [NAMES[v] for v, _ in rows])
print("INCOMPLETE (excluded from tables):", incomplete or "none")
print(f"mean test-window seizure prevalence: {100 * prev:.2f}%")
