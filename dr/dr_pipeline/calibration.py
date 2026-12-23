"""ECE (15 equal-width bins, top-class confidence) and multiclass Brier from SAVED logits. No retraining; no temperature scaling."""
import glob, json, re, sys, numpy as np, pandas as pd
sel = json.load(open("selected_lr.json"))
def sm(z): z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)
def ece(p, y, b=15):
    c = p.max(1); ok = (p.argmax(1) == y); edges = np.linspace(0, 1, b + 1); e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (c > lo) & (c <= hi)
        if m.any(): e += m.mean() * abs(ok[m].mean() - c[m].mean())
    return e
def brier(p, y): return ((p - np.eye(p.shape[1])[y]) ** 2).sum(1).mean()
rows = []
for f in sorted(glob.glob("runs/*_logits.npz")):
    m = re.match(r"runs/(.+?)_(raw|crop|clahe_ben|clahe|ben)_lr([0-9.e-]+)_s(\d)_logits\.npz", f)
    if not m: continue
    model, var, lr, s = m.group(1), m.group(2), m.group(3), int(m.group(4))
    if model == "hybrid_mnv3_tf": continue
    d = np.load(f); r = dict(model=model, variant=var, seed=s)
    for k, y in (("test", "y_test"), ("ext", "y_ext")):
        p = sm(d[k].astype(np.float64)); r[f"{k}_ece"] = ece(p, d[y]); r[f"{k}_brier"] = brier(p, d[y])
    rows.append(r)
df = pd.DataFrame(rows); df.to_csv("analysis_calibration/calibration_per_run.csv", index=False)
g = df.groupby(["model", "variant"]).agg(n=("seed", "count"), **{c + "_mean": (c, "mean") for c in ("test_ece", "ext_ece", "test_brier", "ext_brier")}, **{c + "_sd": (c, "std") for c in ("test_ece", "ext_ece")}).round(4)
g.to_csv("analysis_calibration/calibration_summary.csv"); print(g.to_string()); print(df.groupby("model")[["test_ece", "ext_ece"]].mean().round(4))
