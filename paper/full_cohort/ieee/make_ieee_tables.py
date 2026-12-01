"""Builds compact IEEE tables from the generated tab_*.tex (no numbers typed by hand)."""
import re
from pathlib import Path
D = Path(__file__).resolve().parent.parent
def rows(f):
    out = []
    for l in (D / f).read_text().splitlines():
        if l.rstrip().endswith("\\\\") and "&" in l and not l.startswith("Model") and "NeuroTrans-Net vs" not in l and not l.startswith("Variant"):
            out.append([c.strip().rstrip("\\").strip() for c in l.rstrip().rstrip("\\\\").split("&")])
    return out
def strip_pm(c, nd=None):
    return c
main, sz = rows("tab_main.tex"), {r[0]: r for r in rows("tab_szcore.tex")}
L = ["\\begin{tabular}{lcccccc}", "\\toprule", "Model & AUROC & AUPRC & Ev.\\ sens. & FA/h & SzC.\\ sens. & SzC.\\ FP/day \\\\", "\\midrule"]
for r in main:
    s = sz[r[0]]
    L.append(f"{r[0]} & {r[1]} & {r[2]} & {r[6]} & {r[7]} & {s[1]} & {s[4]} \\\\")
txt = "\n".join(L + ["\\bottomrule", "\\end{tabular}"]) + "\n"
(D / "ieee/tab_ieee_main.tex").write_text(re.sub(r"\\mathbf\{([^}]*)\}", r"\1", txt))

# ---- cost table: parameters and mean training time per fold (from fold.json; training only, excludes feature extraction/data loading) ----
import glob, json
import numpy as np
R = D.parents[1] / "results_full" / "lopo"
NM = {"rf": "Random forest", "knn": "kNN", "svm": "SVM", "cnn1d": "1-D CNN", "tcn_bigru": "TCN-BiGRU", "setcn_bigru": "SE-TCN-BiGRU",
      "neurotrans": "NeuroTrans-Net (full)", "abl_no_vision": "\\quad w/o STFT+CWT", "abl_no_adv": "\\quad w/o adversarial head", "abl_no_gate": "\\quad w/o gate",
      "abl_gate_noconf": "\\quad gate w/o confidence", "abl_mean_fusion": "\\quad plain mean of experts"}
CLS = {"rf": "300 trees", "knn": "$k=15$", "svm": "RBF kernel"}
L = ["\\begin{tabular}{lcc}", "\\toprule", "Model & Size / setting & Train s/fold \\\\", "\\midrule"]
for v, n in NM.items():
    fs = [json.load(open(f)) for f in glob.glob(str(R / v / "seed*/*/fold.json"))]
    p = fs[0].get("n_params") or 0
    L.append(f"{n} & {CLS[v] if not p else f'{p / 1e6:.2f}\\,M params'} & {np.mean([d['train_seconds'] for d in fs]):.0f} \\\\")
(D / "ieee/tab_ieee_cost.tex").write_text("\n".join(L + ["\\bottomrule", "\\end{tabular}"]) + "\n")
