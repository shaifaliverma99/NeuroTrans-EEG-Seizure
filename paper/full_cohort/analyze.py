"""Full-cohort analysis implementing PREREG.md. Every table/number in the paper comes from here.

  python paper/full_cohort/analyze.py [--results results_full] [--seeds 0 1 2]

Unit of analysis = SUBJECT: chb01 and chb21 are the same person, so their fold results are averaged (n = 23 subjects).
Seeds are averaged per subject first. A model is analysed only if every (fold, seed) exists; otherwise it is listed as incomplete.
"""
import argparse
import collections
import csv
import glob
import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

ap = argparse.ArgumentParser()
ap.add_argument("--results", default="results_full")
ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
ap.add_argument("--out", default=str(Path(__file__).resolve().parent))
a = ap.parse_args()
ROOT = Path(__file__).resolve().parents[2]
OUT = Path(a.out)
SEEDS = a.seeds
FOLDS = [f"chb{i:02d}" for i in range(1, 25)]
SUBJ = {f: ("chb01/chb21" if f in ("chb01", "chb21") else f) for f in FOLDS}
SUBJECTS = list(dict.fromkeys(SUBJ.values()))  # 23 subjects
NAME = {"rf": "Random forest", "knn": "kNN", "svm": "SVM", "cnn1d": "1-D CNN", "tcn_bigru": "TCN-BiGRU",
        "setcn_bigru": "SE-TCN-BiGRU", "neurotrans": "NeuroTrans-Net (full)",
        "abl_no_vision": "\\quad w/o STFT+CWT experts", "abl_no_adv": "\\quad w/o adversarial head",
        "abl_no_gate": "\\quad w/o confidence gate (plain merge)",
        "abl_gate_noconf": "\\quad gate without confidence input", "abl_mean_fusion": "\\quad plain mean of experts"}
MAIN = ["rf", "knn", "svm", "cnn1d", "tcn_bigru", "setcn_bigru", "neurotrans"]
CTRL = ["neurotrans", "abl_no_vision", "abl_no_adv", "abl_no_gate", "abl_gate_noconf", "abl_mean_fusion"]
D = collections.defaultdict(lambda: collections.defaultdict(dict))
for f in glob.glob(str(ROOT / a.results / "lopo/*/seed*/*/fold.json")):
    d = json.load(open(f))
    D[d["variant"]][d["fold"]][d["seed"]] = d


def complete(v):
    return v in D and all(s in D[v].get(f, {}) for f in FOLDS for s in SEEDS)


def folds_done(v):
    return sum(len(D[v].get(f, {})) for f in FOLDS) if v in D else 0


def subj_vals(v, fn):
    """per-subject values (seeds averaged, chb01/chb21 averaged) as an array aligned with SUBJECTS"""
    # nan = undefined metric (e.g. precision when no window is predicted positive): averaged over the defined values only
    nm = lambda xs: float(np.nanmean(xs)) if np.any(~np.isnan(xs)) else float("nan")
    fv = lambda d: float("nan") if fn(d) is None else float(fn(d))
    per_fold = {f: nm(np.array([fv(D[v][f][s]) for s in SEEDS])) for f in FOLDS}
    return np.array([nm(np.array([per_fold[f] for f in FOLDS if SUBJ[f] == s])) for s in SUBJECTS])


M = [("AUROC", lambda d: d["raw"]["auroc"], 3), ("AUPRC", lambda d: d["raw"]["auprc"], 3),
     ("Bal.\\ acc.", lambda d: d["post"]["balanced_acc"], 3), ("Precision", lambda d: d["post"]["precision"], 3),
     ("Sens.", lambda d: d["post"]["sensitivity"], 3), ("Event sens.", lambda d: d["event"]["event_sensitivity"], 3),
     ("FA/h", lambda d: d["event"]["fa_per_hour"], 2)]
AUPRC = M[1][1]


def ms(x, nd):
    return f"${np.nanmean(x):.{nd}f} \\pm {np.nanstd(x, ddof=1):.{nd}f}$"


def table(variants, cols):
    rows = [(v, [subj_vals(v, f) for _, f, _ in cols]) for v in variants if complete(v)]
    best = {j: (min if cols[j][0] == "FA/h" else max)([(np.nanmean(r[1][j]), r[0]) for r in rows])[1] for j in range(len(cols))} if rows else {}
    L = ["\\begin{tabular}{l" + "c" * len(cols) + "}", "\\toprule", "Model & " + " & ".join(h for h, _, _ in cols) + " \\\\", "\\midrule"]
    for v, xs in rows:
        cells = [ms(x, cols[j][2]) for j, x in enumerate(xs)]
        cells = [("$\\mathbf{" + c.replace("$", "") + "}$") if best[j] == v else c for j, c in enumerate(cells)]
        L.append(NAME[v] + " & " + " & ".join(cells) + " \\\\")
    return "\n".join(L + ["\\bottomrule", "\\end{tabular}"]) + "\n"


(OUT / "tab_main.tex").write_text(table(MAIN, M))
(OUT / "tab_ctrl.tex").write_text(table([v for v in CTRL if complete(v)], [M[1], M[5], M[6]]))

# ---- primary + secondary paired comparisons (PREREG section 4) ----
rng = np.random.default_rng(12345)


def paired(vA, vB):
    x, y = subj_vals(vA, AUPRC), subj_vals(vB, AUPRC)
    diff = x - y
    try:
        p = float(wilcoxon(x, y, alternative="two-sided").pvalue)
    except ValueError:
        p = float("nan")
    bs = np.array([diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(10000)])
    return diff.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), p, int((diff > 0).sum()), len(diff)


res = {}
if complete("neurotrans"):
    for b in MAIN[:-1]:
        if complete(b):
            res[b] = paired("neurotrans", b)
# Holm over the secondary comparisons (everything except the pre-registered primary: cnn1d)
sec = [b for b in res if b != "cnn1d"]
order = sorted(sec, key=lambda b: res[b][3])
holm = {}
mx = 0.0
for i, b in enumerate(order):
    adj = min(1.0, (len(order) - i) * res[b][3])
    mx = max(mx, adj)
    holm[b] = mx
L = ["\\begin{tabular}{lccccc}", "\\toprule", "NeuroTrans-Net vs & mean $\\Delta$AUPRC & 95\\% bootstrap CI & Wilcoxon $p$ & Holm $p$ & subjects better \\\\", "\\midrule"]
for b, (m, lo, hi, p, k, n) in res.items():
    tag = " (primary)" if b == "cnn1d" else ""
    L.append(f"{NAME[b]}{tag} & {m:+.3f} & [{lo:+.3f}, {hi:+.3f}] & {p:.3f} & {'n/a' if b == 'cnn1d' else f'{holm[b]:.3f}'} & {k}/{n} \\\\")
(OUT / "tab_paired.tex").write_text("\n".join(L + ["\\bottomrule", "\\end{tabular}"]) + "\n")
verdict = "not available"
if "cnn1d" in res:
    m, lo, hi, p, k, n = res["cnn1d"]
    verdict = ("improves on the CNN" if (lo > 0 and p < 0.05) else "is worse than the CNN" if (hi < 0 and p < 0.05) else "shows no demonstrated difference from the CNN")

# ---- per-subject AUPRC table ----
mods = [v for v in MAIN if complete(v)]
L = ["\\begin{tabular}{l" + "c" * len(mods) + "}", "\\toprule", "Subject & " + " & ".join(NAME[v] for v in mods) + " \\\\", "\\midrule"]
cols = {v: subj_vals(v, AUPRC) for v in mods}
for i, s in enumerate(SUBJECTS):
    L.append(s + " & " + " & ".join(f"{cols[v][i]:.3f}" for v in mods) + " \\\\")
(OUT / "tab_persubject.tex").write_text("\n".join(L + ["\\bottomrule", "\\end{tabular}"]) + "\n")

# ---- validation optimism / seed SD ----
L = ["\\begin{tabular}{lcccc}", "\\toprule", "Model & Val.\\ AUPRC & Test AUPRC & Gap & Seed SD of test AUPRC \\\\", "\\midrule"]
gap = {}
for v in MAIN:
    if complete(v) and "best_val_auprc" in D[v][FOLDS[0]][SEEDS[0]]:
        val = subj_vals(v, lambda d: d["best_val_auprc"]).mean()
        te = subj_vals(v, AUPRC).mean()
        sd = np.mean([np.std([D[v][f][s]["raw"]["auprc"] for s in SEEDS], ddof=1) for f in FOLDS]) if len(SEEDS) > 1 else float("nan")
        gap[v] = (val, te, val - te, sd)
        L.append(f"{NAME[v]} & {val:.3f} & {te:.3f} & {val - te:+.3f} & {sd:.3f} \\\\")
(OUT / "tab_valtest.tex").write_text("\n".join(L + ["\\bottomrule", "\\end{tabular}"]) + "\n")

# ---- gate weights (mean over folds) ----
if complete("neurotrans"):
    g = {k: np.mean([np.mean([D["neurotrans"][f][s]["explain"][k]["gate"] for s in SEEDS], 0) for f in FOLDS], 0) for k in ("seizure", "non_seizure")}
    L = ["\\begin{tabular}{lcccc}", "\\toprule", "Windows & temporal & STFT & CWT & features \\\\", "\\midrule",
         "seizure & " + " & ".join(f"{x:.2f}" for x in g["seizure"]) + " \\\\", "non-seizure & " + " & ".join(f"{x:.2f}" for x in g["non_seizure"]) + " \\\\"]
    (OUT / "tab_gate.tex").write_text("\n".join(L + ["\\bottomrule", "\\end{tabular}"]) + "\n")

# ---- SzCORE table (python rescore_szcore.py --results results_full --protocol lopo --cache <cache> --out paper/full_cohort/szcore) ----
sz = OUT / "szcore" / "szcore_summary.csv"
if sz.exists():
    import pandas as pd
    df = pd.read_csv(sz).set_index("Variant")
    L = ["\\begin{tabular}{lcccc}", "\\toprule", "Model & Sens. & Precision & F1 & FP/day \\\\", "\\midrule"]
    for v in MAIN:
        if complete(v) and v in df.index:
            r = df.loc[v]
            L.append(NAME[v] + " & " + " & ".join("$" + str(r[c]).replace("\u00b1", "\\pm") + "$" for c in ["Sens", "Prec", "F1", "FP_per_day"]) + " \\\\")
    (OUT / "tab_szcore.tex").write_text("\n".join(L + ["\\bottomrule", "\\end{tabular}"]) + "\n")


mac = {}
# ---- exploratory post-hoc paired comparisons for the ablation controls (NOT pre-registered; Holm over all rows) ----
post = [("abl_no_vision", "neurotrans"), ("abl_no_adv", "neurotrans"), ("abl_no_gate", "neurotrans"),
        ("abl_no_adv", "cnn1d"), ("abl_no_adv", "rf"),
        ("abl_gate_noconf", "neurotrans"), ("abl_mean_fusion", "neurotrans")]
post = [(a_, b_) for a_, b_ in post if complete(a_) and complete(b_)]
rows = {(a_, b_): paired(a_, b_) for a_, b_ in post}
order = sorted(rows, key=lambda k: rows[k][3])
holm2, mx = {}, 0.0
for i, k in enumerate(order):
    mx = max(mx, min(1.0, (len(order) - i) * rows[k][3]))
    holm2[k] = mx
L = ["\\begin{tabular}{llccccc}", "\\toprule", "Variant & vs & mean $\\Delta$AUPRC & 95\\% bootstrap CI & Wilcoxon $p$ & Holm $p$ & subjects better \\\\", "\\midrule"]
for (a_, b_), (m, lo, hi, p_, k, n) in rows.items():
    L.append(f"{NAME[a_].replace(chr(92) + 'quad ', '')} & {NAME[b_]} & {m:+.3f} & [{lo:+.3f}, {hi:+.3f}] & {p_:.3f} & {holm2[(a_, b_)]:.3f} & {k}/{n} \\\\")
(OUT / "tab_abl_paired.tex").write_text("\n".join(L + ["\\bottomrule", "\\end{tabular}"]) + "\n")
for (a_, b_), (m, lo, hi, p_, k, n) in rows.items():
    kk = a_.replace("_", "") + "vs" + b_.replace("_", "").replace("1", "one")
    mac_post = {"d": f"{m:+.3f}", "lo": f"{lo:+.3f}", "hi": f"{hi:+.3f}", "p": f"{p_:.3f}", "h": f"{holm2[(a_, b_)]:.3f}", "k": f"{k}/{n}"}
    for q, val in mac_post.items():
        mac[f"post{q}{kk}"] = val

# ---- macros + report ----
for v in MAIN:
    if complete(v):
        k = v.replace("_", "").replace("1", "one")
        for nm, fn, nd in [("auprc", AUPRC, 3), ("auroc", M[0][1], 3), ("fah", M[6][1], 2), ("evsens", M[5][1], 3)]:
            mac[f"{nm}{k}"] = f"{subj_vals(v, fn).mean():.{nd}f}"
prev = np.mean([np.mean([D[v][f][s]["post"]["prevalence"] for s in D[v][f]]) for v in D for f in D[v]]) if D else float("nan")
mac["prev"] = f"{100 * prev:.2f}\\%"
if "neurotrans" in gap:
    mac["ntvalgap"] = f"{gap['neurotrans'][2]:.2f}"
if "cnn1d" in gap:
    mac["cnnvalgap"] = f"{gap['cnn1d'][2]:.2f}"
if "cnn1d" in res:
    m, lo, hi, p, k, n = res["cnn1d"]
    mac.update(primdiff=f"{m:+.3f}", primlo=f"{lo:+.3f}", primhi=f"{hi:+.3f}", primp=f"{p:.3f}", primk=f"{k}/{n}", verdict=verdict)

# ---- extra facts for the paper text (all computed, none typed) ----
for v in [x for x in CTRL if complete(x)]:
    if complete(v):
        k = v.replace("_", "")
        x = subj_vals(v, AUPRC)
        mac["auprc" + k] = f"{x.mean():.3f}"
        mac["fah" + k] = f"{subj_vals(v, M[6][1]).mean():.2f}"
        mac["dauprc" + k] = f"{(x - subj_vals('neurotrans', AUPRC)).mean():+.3f}"
        mac["kdauprc" + k] = f"{int(((x - subj_vals('neurotrans', AUPRC)) > 0).sum())}/{len(x)}"
        mac["seedsd" + k] = f"{np.mean([np.std([D[v][f][s_]['raw']['auprc'] for s_ in SEEDS], ddof=1) for f in FOLDS]):.3f}"
base = "neurotrans" if complete("neurotrans") else MAIN[0]
fd = D[base]
mac["nseiz"] = str(sum(fd[f][SEEDS[0]]["event"]["n_seizures"] for f in FOLDS))
mac["hours"] = f"{sum(fd[f][SEEDS[0]]['event']['hours'] for f in FOLDS):.0f}"
pv = [fd[f][SEEDS[0]]["post"]["prevalence"] for f in FOLDS]
mac["prevmin"] = f"{100 * min(pv):.2f}\\%"
mac["prevmax"] = f"{100 * max(pv):.2f}\\%"
mac["ntrainposmin"] = str(min(fd[f][SEEDS[0]]["n_train_pos"] for f in FOLDS))
mac["ntrainposmax"] = str(max(fd[f][SEEDS[0]]["n_train_pos"] for f in FOLDS))
mac["nparamsnt"] = f"{fd[FOLDS[0]][SEEDS[0]]['n_params'] / 1e6:.2f}"
if "cnn1d" in D:
    mac["nparamscnn"] = f"{D['cnn1d'][FOLDS[0]][SEEDS[0]]['n_params'] / 1e6:.2f}"
sd_subj = {v: subj_vals(v, AUPRC) for v in MAIN if complete(v)}
mac["bestcount"] = "; ".join(f"{NAME[v]} {c}" for v, c in sorted(collections.Counter(max(sd_subj, key=lambda v: sd_subj[v][i]) for i in range(len(SUBJECTS))).items(), key=lambda t: -t[1]))
mac["nprecnan"] = str(sum(1 for v in MAIN if complete(v) for f in FOLDS for s_ in SEEDS if D[v][f][s_]["post"]["precision"] is None or np.isnan(D[v][f][s_]["post"]["precision"])))
mac["nfoldsmodels"] = str(sum(1 for v in MAIN if complete(v)) * len(FOLDS) * len(SEEDS))
mac["nsubj"] = str(len(SUBJECTS))
(OUT / "numbers.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in mac.items()))
print("subjects:", len(SUBJECTS), "| seeds:", SEEDS)
print("complete models:", [v for v in MAIN + CTRL[1:] if complete(v)])
print("folds done:", {v: f"{folds_done(v)}/{len(FOLDS) * len(SEEDS)}" for v in MAIN + CTRL[1:] if v in D})
print("PRIMARY verdict:", verdict, "|", res.get("cnn1d"))
