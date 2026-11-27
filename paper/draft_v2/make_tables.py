"""Generate every table and number macro used by main.tex from the stored fold files (no hand-typed results).

Run from the repo root:  python paper/draft_v2/make_tables.py
Averaging rule everywhere: seeds are averaged per patient first, then mean +- sample std (ddof=1) across the 5 patients.
A model/ablation is listed only if all 5 patients x 3 seeds exist; otherwise it is reported as incomplete and left out.
"""
import collections
import glob
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
PAT = ["chb01", "chb02", "chb03", "chb05", "chb08"]
SEEDS = [0, 1, 2]
NAME = {"rf": "Random forest", "knn": "kNN", "svm": "SVM", "cnn1d": "1-D CNN", "tcn_bigru": "TCN-BiGRU",
        "setcn_bigru": "SE-TCN-BiGRU", "neurotrans": "NeuroTrans-Net (full)",
        "abl_no_vision": "\\quad w/o STFT+CWT experts", "abl_no_adv": "\\quad w/o adversarial head",
        "abl_no_gate": "\\quad w/o confidence gate (plain merge)"}
MAIN = ["rf", "knn", "svm", "cnn1d", "tcn_bigru", "setcn_bigru", "neurotrans"]
ABL = ["neurotrans", "abl_no_vision", "abl_no_adv", "abl_no_gate"]

D = collections.defaultdict(lambda: collections.defaultdict(dict))


def load(base):
    for f in glob.glob(str(base / "results/lopo/*/seed*/*/fold.json")):
        d = json.load(open(f))
        D[d["variant"]][d["fold"]][d["seed"]] = d


load(ROOT)


def complete(v):
    return v in D and all(s in D[v].get(p, {}) for p in PAT for s in SEEDS)


def pp(v, fn):  # per-patient value (seed mean)
    return np.array([np.mean([fn(D[v][p][s]) for s in SEEDS]) for p in PAT])


def ms(x, nd=3):
    return f"${x.mean():.{nd}f} \\pm {x.std(ddof=1):.{nd}f}$"


def bold(cell):
    return "$\\mathbf{" + cell.replace("$", "") + "}$"


M = [("AUROC", lambda d: d["raw"]["auroc"], 3), ("AUPRC", lambda d: d["raw"]["auprc"], 3),
     ("Bal.\\ acc.", lambda d: d["post"]["balanced_acc"], 3), ("Precision", lambda d: d["post"]["precision"], 3),
     ("Sens.", lambda d: d["post"]["sensitivity"], 3), ("Event sens.", lambda d: d["event"]["event_sensitivity"], 3),
     ("FA/h", lambda d: d["event"]["fa_per_hour"], 2)]


def table(variants, cols, bold_best=True, name_map=NAME):
    rows = [(v, [pp(v, f) for _, f, _ in cols]) for v in variants if complete(v)]
    best = {}
    for j, (h, _, _) in enumerate(cols):
        if rows:
            vals = [(r[1][j].mean(), r[0]) for r in rows]
            best[j] = (min if h == "FA/h" else max)(vals)[1]
    L = ["\\begin{tabular}{l" + "c" * len(cols) + "}", "\\toprule", "Model & " + " & ".join(h for h, _, _ in cols) + " \\\\", "\\midrule"]
    for v, xs in rows:
        cells = [ms(x, cols[j][2]) for j, x in enumerate(xs)]
        if bold_best:
            cells = [bold(c) if best[j] == v else c for j, c in enumerate(cells)]
        L.append(name_map[v] + " & " + " & ".join(cells) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(L) + "\n"


report = {}
(OUT / "tab_main.tex").write_text(table(MAIN, M))
report["main"] = [NAME[v] for v in MAIN if complete(v)]

# per-patient AUPRC
L = ["\\begin{tabular}{l" + "c" * len(PAT) + "}", "\\toprule", "Model & " + " & ".join(PAT) + " \\\\", "\\midrule"]
for v in MAIN:
    if complete(v):
        L.append(NAME[v] + " & " + " & ".join(f"{a:.3f}" for a in pp(v, lambda d: d["raw"]["auprc"])) + " \\\\")
L += ["\\bottomrule", "\\end{tabular}"]
(OUT / "tab_perpatient.tex").write_text("\n".join(L) + "\n")

# validation-vs-test optimism and seed instability
L = ["\\begin{tabular}{lcccc}", "\\toprule", "Model & Val.\\ AUPRC & Test AUPRC & Gap & Seed SD of test AUPRC \\\\", "\\midrule"]
gap = {}
for v in MAIN:
    if not complete(v) or "best_val_auprc" not in D[v][PAT[0]][0]:
        continue
    val = pp(v, lambda d: d["best_val_auprc"]).mean()
    te = pp(v, lambda d: d["raw"]["auprc"]).mean()
    sd = np.mean([np.std([D[v][p][s]["raw"]["auprc"] for s in SEEDS], ddof=1) for p in PAT])
    gap[v] = (val, te, val - te, sd)
    L.append(f"{NAME[v]} & {val:.3f} & {te:.3f} & {val - te:+.3f} & {sd:.3f} \\\\")
L += ["\\bottomrule", "\\end{tabular}"]
(OUT / "tab_valtest.tex").write_text("\n".join(L) + "\n")

# ablations
cols = [M[1], M[5], M[6]]
(OUT / "tab_abl.tex").write_text(table(ABL, cols))
report["ablations"] = [NAME[v] for v in ABL if complete(v)]
report["ablations_incomplete"] = {v: sum(len(D[v].get(p, {})) for p in PAT) for v in ABL if v in D and not complete(v)}

# gate weights of the full model (class-mean gate over experts, per held-out patient, seeds averaged)
if complete("neurotrans"):
    names = ["temporal", "STFT", "CWT", "feat."]
    L = ["\\begin{tabular}{lcccccccc}", "\\toprule", " & \\multicolumn{4}{c}{seizure windows} & \\multicolumn{4}{c}{non-seizure windows} \\\\",
         "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}", "Held-out & " + " & ".join(names * 2) + " \\\\", "\\midrule"]
    allg = {"seizure": [], "non_seizure": []}
    for p in PAT:
        g = {k: np.mean([D["neurotrans"][p][s]["explain"][k]["gate"] for s in SEEDS], 0) for k in allg}
        for k in allg:
            allg[k].append(g[k])
        L.append(p + " & " + " & ".join(f"{x:.2f}" for x in list(g["seizure"]) + list(g["non_seizure"])) + " \\\\")
    L.append("\\midrule")
    L.append("mean & " + " & ".join(f"{x:.2f}" for x in list(np.mean(allg["seizure"], 0)) + list(np.mean(allg["non_seizure"], 0))) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    (OUT / "tab_gate.tex").write_text("\n".join(L) + "\n")

# reproducibility against the committed v1 report
v1 = {}
import csv
for r in csv.DictReader(open(ROOT / "reports/v1_lopo_5patients/per_patient_results.csv")):
    v1.setdefault(r["variant"], {})[r["fold"]] = (float(r["AUROC"]), float(r["AUPRC"]))
L = ["\\begin{tabular}{lcccc}", "\\toprule", "Model & AUROC (v1) & AUROC (this run) & AUPRC (v1) & AUPRC (this run) \\\\", "\\midrule"]
for v in MAIN:
    if complete(v) and v in v1:
        a1 = np.mean([v1[v][p][0] for p in PAT]); p1 = np.mean([v1[v][p][1] for p in PAT])
        a2 = pp(v, M[0][1]).mean(); p2 = pp(v, M[1][1]).mean()
        L.append(f"{NAME[v]} & {a1:.3f} & {a2:.3f} & {p1:.3f} & {p2:.3f} \\\\")
L += ["\\bottomrule", "\\end{tabular}"]
(OUT / "tab_repro.tex").write_text("\n".join(L) + "\n")

# number macros for the prose
prev = np.mean([np.mean([D[v][p][s]["post"]["prevalence"] for s in D[v][p]]) for v in D for p in D[v]])
mac = {"prev": f"{100 * prev:.2f}\\%"}
for v in MAIN:
    if complete(v):
        k = v.replace("_", "").replace("1", "one")
        mac[f"auprc{k}"] = f"{pp(v, M[1][1]).mean():.3f}"
        mac[f"auroc{k}"] = f"{pp(v, M[0][1]).mean():.3f}"
        mac[f"fah{k}"] = f"{pp(v, M[6][1]).mean():.2f}"
        mac[f"evsens{k}"] = f"{pp(v, M[5][1]).mean():.3f}"
if "neurotrans" in gap:
    mac["ntvalgap"] = f"{gap['neurotrans'][2]:.2f}"
if "cnn1d" in gap:
    mac["cnnvalgap"] = f"{gap['cnn1d'][2]:.2f}"
(OUT / "numbers.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in mac.items()))
print("main complete:", report["main"])
print("ablations complete:", report["ablations"], "| incomplete (folds):", report["ablations_incomplete"])
print({k: round(float(x), 3) for k, x in [(a, b[2]) for a, b in gap.items()]})

# SzCORE event scoring (rescore_szcore.py output; run it after the folds finish):  only the 7 main models
sz = OUT / "szcore" / "szcore_summary.csv"
if sz.exists():
    import pandas as pd
    df = pd.read_csv(sz).set_index("Variant")
    L = ["\\begin{tabular}{lcccc}", "\\toprule", "Model & Sens. & Precision & F1 & FP/day \\\\", "\\midrule"]
    for v in MAIN:
        if complete(v) and v in df.index:
            r = df.loc[v]
            L.append(NAME[v] + " & " + " & ".join(f"${str(r[c]).replace('±', '\\pm')}$" for c in ["Sens", "Prec", "F1", "FP_per_day"]) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    (OUT / "tab_szcore.tex").write_text("\n".join(L) + "\n")
