"""Generate LaTeX tables for the papers from the result CSVs (no number is typed by hand). Run from dr/. Writes paper/generated/*.tex
Inputs: analysis/ (APTOS + IDRiD, 3 models, pre-registered), analysis_ddr/ (DDR), analysis_vs_crop/ + analysis_ddr_vs_crop/ (exploratory), analysis_rqc_81/, quant/, analysis_with_hybrid/ (optional).
"""
import csv, os, glob
os.makedirs("paper/generated", exist_ok=True)
MN = {"mobilenetv3_large_100": "MobileNetV3-L", "resnet50": "ResNet-50", "vit_small_patch16_224": "ViT-S/16", "hybrid_mnv3_tf": "Hybrid"}
VN = {"raw": "raw", "crop": "crop", "clahe": "CLAHE", "ben": "Ben", "clahe_ben": "CLAHE+Ben"}
V = ["raw", "crop", "clahe", "ben", "clahe_ben"]
def rd(p): return list(csv.DictReader(open(p))) if os.path.exists(p) else []
def summ(d):
    return {(r["model"], r["variant"], r["set"], r["metric"]): (float(r["mean_over_seeds"]), float(r["sd_over_seeds"]), float(r["ci95_lo_image_bootstrap"]), float(r["ci95_hi_image_bootstrap"])) for r in rd(f"{d}/table_summary_metrics.csv")}
def w(name, s): open(f"paper/generated/{name}.tex", "w").write(s)
def tex(s): return s.replace("_", r"\_").replace("%", r"\%").replace("+", "+")

# ---- Table I: accuracy and QWK on three test sets ------------------------------------------------------------------------------------------
A, D = summ("analysis"), summ("analysis_ddr"); H, HD = summ("analysis_with_hybrid"), summ("analysis_ddr_with_hybrid")
def cell(S, m, v, st, k, sd=True):
    x = S.get((m, v, st, k)); return "--" if not x else (f"{x[0]:.3f}" + (f"\\,{{\\scriptsize$\\pm${x[1]:.3f}}}" if sd else ""))
rows = []
models = ["mobilenetv3_large_100", "resnet50", "vit_small_patch16_224"] + (["hybrid_mnv3_tf"] if H else [])
for m in models:
    for v in V:
        SA, SD = (H, HD) if m == "hybrid_mnv3_tf" else (A, D)
        rows.append(f"{MN[m]}{'$^{\\ddagger}$' if m == 'hybrid_mnv3_tf' else ''} & {VN[v]} & {cell(SA, m, v, 'aptos_test', 'acc', False)} & {cell(SA, m, v, 'aptos_test', 'qwk')} & {cell(SA, m, v, 'idrid_zero_shot', 'acc', False)} & {cell(SA, m, v, 'idrid_zero_shot', 'qwk')} & {cell(SD, m, v, 'ddr_zero_shot', 'acc', False)} & {cell(SD, m, v, 'ddr_zero_shot', 'qwk')} \\\\")
    rows.append("\\midrule")
w("table_main", "\\begin{tabular}{llcccccc}\n\\toprule\n & & \\multicolumn{2}{c}{APTOS test} & \\multicolumn{2}{c}{IDRiD (zero-shot)} & \\multicolumn{2}{c}{DDR (zero-shot)} \\\\\nModel & Prep. & Acc & QWK & Acc & QWK & Acc & QWK \\\\\n\\midrule\n" + "\n".join(rows[:-1]) + "\n\\bottomrule\n\\end{tabular}\n")

# ---- Table II: change in QWK drop vs a reference variant ---------------------------------------------------------------------------------------
def eff(d): return {(r["model"], r["endpoint"], r["variant"]): r for r in rd(f"{d}/table_variant_effects.csv")}
def eff_table(name, ref_dirs, label_ref):
    E = [eff(d) for d in ref_dirs]; rows = []
    for m in ["mobilenetv3_large_100", "resnet50", "vit_small_patch16_224"]:
        for v in V:
            cells = []
            for e in E:
                r = e.get((m, "drop_qwk (PRIMARY)", v))
                cells.append("--" if not r else f"{float(r['delta']):+.3f} [{float(r['ci_lo']):+.3f}, {float(r['ci_hi']):+.3f}]{'$^{*}$' if r['distinguishable'] == 'True' else ''}")
            if any(c != "--" for c in cells): rows.append(f"{MN[m]} & {VN[v]} & " + " & ".join(cells) + " \\\\")
        rows.append("\\midrule")
    w(name, "\\begin{tabular}{ll" + "c" * len(E) + "}\n\\toprule\nModel & Variant & " + " & ".join(["IDRiD", "DDR"][:len(E)]) + " \\\\\n\\midrule\n" + "\n".join(rows[:-1]) + "\n\\bottomrule\n\\end{tabular}\n")
eff_table("table_effect_vs_raw", ["analysis", "analysis_ddr"], "raw"); eff_table("table_effect_vs_crop", ["analysis_vs_crop", "analysis_ddr_vs_crop"], "crop")

# ---- Table III: lesion enrichment (n=81) --------------------------------------------------------------------------------------------------------
S = {(r["variant"], r["model"], r["method"], r["lesion"]): r for r in rd("analysis_rqc_81/rqc_summary.csv")}
rows = []
for lab, m, me in (("MobileNetV3-L (Grad-CAM++)", "mobilenetv3_large_100", "gradcampp"), ("ResNet-50 (Grad-CAM++)", "resnet50", "gradcampp"), ("ViT-S/16 (Grad-CAM++)", "vit_small_patch16_224", "gradcampp"),
                   ("ViT-S/16 (rollout)", "vit_small_patch16_224", "rollout"), ("Random map", "baseline_random", "random"), ("Centre prior", "baseline_centre", "centre")):
    r = S.get(("raw", m, me, "all"))
    if r: rows.append(f"{lab} & {float(r['enrichment']):.2f} [{float(r['enr_ci_lo']):.2f}, {float(r['enr_ci_hi']):.2f}] & {float(r['pointing']):.2f} & " + " & ".join(f"{float(S[('raw', m, me, l)]['enrichment']):.2f}" for l in ("MA", "HE", "EX", "SE")) + f" & {float(r['border_mass']):.2f} \\\\")
w("table_rqc", "\\begin{tabular}{lccccccc}\n\\toprule\nMethod & Enrichment [95\\% CI] & Point & MA & HE & EX & SE & Border \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# ---- Table IV: quantization ----------------------------------------------------------------------------------------------------------------------
Q = rd("quant/quant_results.csv")
if Q:
    rows = [f"{MN[r['model']]} & {r['precision']} & {r['size_mb']} & {float(r['aptos_qwk']):.3f} & {float(r['idrid_qwk']):.3f} & {r['latency_ms_median']}{'$^{\\S}$' if r['device'] == 'gpu' else ''} \\\\" for r in Q]
    w("table_quant", "\\begin{tabular}{llcccc}\n\\toprule\nModel & Precision & Size (MB) & APTOS QWK & IDRiD QWK & Latency (ms) \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
print("wrote", sorted(os.listdir("paper/generated")))
