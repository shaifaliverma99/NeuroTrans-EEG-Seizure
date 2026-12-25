"""Macro-F1 of the 13 DS-CAOF-study arms on APTOS test, IDRiD and DDR (mean over seeds 0-4), from the saved logits.
Run from dr/. Writes paper/generated/table_dscaof_f1.tex and analysis_dscaof/macro_f1.csv. No number is typed by hand."""
import json, glob, csv, collections, numpy as np
from sklearn.metrics import f1_score
ARMS = [("resnet50","ce","crop","ResNet-50","CE, crop"),("swinv2_tiny","ce","crop","SwinV2-T","CE, crop"),("convnextv2_tiny","ce","crop","ConvNeXt-V2-T","CE, crop"),
        ("fastvit_sa12","ce","crop","FastViT-SA12","CE, crop"),("dscaof-concat","ce","crop","DS-CAOF concat","CE, crop"),("dscaof-cross","ce","crop","DS-CAOF cross","CE, crop"),
        ("dscaof-cross","focal","crop","DS-CAOF cross","focal, crop"),("dscaof-cross","focal_coral","crop","DS-CAOF cross","focal+CORAL, crop"),
        ("dscaof-cross","focal_qwk","crop","DS-CAOF cross","focal+sQWK, crop"),("dscaof-cross","ce","raw","DS-CAOF cross","CE, raw"),
        ("dscaof-cross","ce","clahe","DS-CAOF cross","CE, clahe"),("dscaof-cross","ce","ben","DS-CAOF cross","CE, ben"),("dscaof-cross","ce","clahe_ben","DS-CAOF cross","CE, clahe+ben")]
acc = collections.defaultdict(lambda: collections.defaultdict(list))
for f in sorted(glob.glob("dscaof_runs/*_s[0-9].json")):
    a = json.load(open(f))["args"]; z = np.load(f.replace(".json", "_logits.npz"))
    for k, (p, y) in {"aptos": ("test", "y_test"), "idrid": ("ext", "y_ext"), "ddr": ("ddr", "y_ddr")}.items():
        acc[(a["model"], a["loss"], a["variant"])][k].append(f1_score(z[y], z[p].argmax(1), average="macro", labels=range(5), zero_division=0))
rows, out = [], []
for m, l, v, mn, ln in ARMS:
    d = acc[(m, l, v)]; assert all(len(d[k]) == 5 for k in ("aptos", "idrid", "ddr")), (m, l, v)
    r = [np.mean(d[k]) for k in ("aptos", "idrid", "ddr")]; out.append([m, l, v] + [round(x, 4) for x in r])
    rows.append(f"{mn} & {ln} & " + " & ".join(f"{x:.3f}" for x in r) + r" \\")
    if (m, l, v) in (("convnextv2_tiny","ce","crop"), ("dscaof-concat","ce","crop"), ("fastvit_sa12","ce","crop")): rows.append("%")
tab = "\\begin{tabular}{llccc}\n\\toprule\nModel & Loss/prep. & APTOS & IDRiD & DDR \\\\\n\\midrule\n" + "\n".join(r for r in rows if r != "%") + "\n\\bottomrule\n\\end{tabular}\n"
open("paper/generated/table_dscaof_f1.tex", "w").write(tab)
csv.writer(open("analysis_dscaof/macro_f1.csv", "w")).writerows([["model","loss","variant","macro_f1_aptos","macro_f1_idrid","macro_f1_ddr"]] + out)
print(tab)
