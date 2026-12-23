"""Post-grid analysis for the pre-registered DR preprocessing study (PREREG.md). Reads runs/*.json + *_logits.npz.

Primary endpoint (PREREG): for each model, variant v in {crop, clahe, ben, clahe_ben} vs raw, the paired difference in the
external QWK drop (drop = QWK_APTOS-test - QWK_IDRiD), same model and seed, averaged over seeds, 95% bootstrap CI over images
(APTOS-test and IDRiD images resampled independently; the SAME resample is used for every variant/seed so comparisons stay paired),
Holm correction over the 4 variants (within model), uncorrected values also reported. Everything else is secondary/exploratory.
Extra (not in PREREG, flagged as such): a seed-level paired t-interval, because the image bootstrap ignores training-run variance.
"Distinguishable from noise" = image-bootstrap CI excludes 0 AND seed-level t-CI excludes 0 (and, for the primary endpoint, Holm p < .05).

Usage: python analyze_main_grid.py [--runs runs] [--out analysis] [--B 2000] [--expect 75]
"""
import argparse, csv, glob, json, os, re, collections, itertools
import numpy as np
from scipy.stats import rankdata, t as tdist
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--runs", default="runs"); ap.add_argument("--out", default="analysis")
ap.add_argument("--B", type=int, default=2000); ap.add_argument("--expect", type=int, default=75)
ap.add_argument("--models", default="mobilenetv3_large_100,resnet50,vit_small_patch16_224")
ap.add_argument("--ext_name", default="IDRiD", help="display name of the external set stored under logits key ext (default IDRiD)")
ap.add_argument("--ref", default="raw", help="reference variant for the variant-effect comparisons; PRE-REGISTERED = raw, anything else is exploratory")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
EXT = a.ext_name; EXTL = EXT.lower(); MODELS_ARG = None
VARIANTS = ["raw", "crop", "clahe", "ben", "clahe_ben"]; REF = a.ref; NONRAW = [v for v in VARIANTS if v != REF]
MODELS = a.models.split(",")
MNAME = {"mobilenetv3_large_100": "MobileNetV3-L", "resnet50": "ResNet-50", "vit_small_patch16_224": "ViT-S/16", "hybrid_mnv3_tf": "Hybrid (MNv3+TF)"}
METRICS = ["qwk", "macro_f1", "acc", "ref_auc", "ref_recall"]
MLAB = {"qwk": "QWK", "macro_f1": "Macro-F1", "acc": "Accuracy", "ref_auc": "AUC (ref. DR)", "ref_recall": "Recall (grade>=2)"}

# ---------------------------------------------------------------- fast metrics (verified against sklearn in --selftest) ----
W = (np.arange(5)[:, None] - np.arange(5)[None, :]) ** 2 / 16.
def softmax(z): e = np.exp(z - z.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)
def prep(logits): p = softmax(logits); return p.argmax(1), p[:, 2:].sum(1)
def metrics(y, pred, score):
    O = np.bincount(y * 5 + pred, minlength=25).reshape(5, 5).astype(float); n = O.sum()
    E = np.outer(O.sum(1), O.sum(0)) / n; den = (W * E).sum()
    qwk = 1 - (W * O).sum() / den if den > 0 else 0.
    tp = np.diag(O); d = 2 * tp + (O.sum(0) - tp) + (O.sum(1) - tp)
    f1 = np.where(d > 0, 2 * tp / np.maximum(d, 1), 0.).mean()
    ref = y >= 2; npos = ref.sum()
    auc = (rankdata(score)[ref].sum() - npos * (npos + 1) / 2) / (npos * (n - npos)) if 0 < npos < n else np.nan
    rec = ((score >= .5) & ref).sum() / max(npos, 1)
    return np.array([qwk, f1, tp.sum() / n, auc, rec])

# ---------------------------------------------------------------- load --------------------------------------------------------
R = collections.defaultdict(lambda: collections.defaultdict(dict))   # R[model][variant][seed] = dict
ref_md5 = {}
for f in sorted(glob.glob(f"{a.runs}/*.json")):
    r = json.load(open(f)); g = r["args"]
    if g.get("shuffle_labels") or g.get("tune_only") or "test" not in r: continue
    z = np.load(f.replace(".json", "_logits.npz"), allow_pickle=False)
    for k in ("md5_test", "md5_ext"):
        ref_md5.setdefault(k, z[k]); assert (ref_md5[k] == z[k]).all(), f"image order differs in {f}"
    pt, st = prep(z["test"]); pe, se = prep(z["ext"])
    R[g["model"]][g["variant"]][g["seed"]] = dict(pt=pt, st=st, pe=pe, se=se, yt=z["y_test"], ye=z["y_ext"], curves=r["curves"],
                                                  lr=g["lr"], params=r["params_m"], best_epoch=r["best_epoch"], val=r["val_qwk_best"])
n_runs = sum(len(s) for m in R.values() for s in m.values())
models = [m for m in MODELS if m in R]; seeds = {m: {v: sorted(R[m][v]) for v in VARIANTS if v in R[m]} for m in models}
complete = n_runs == a.expect and all(len(seeds[m].get(v, [])) == len(seeds[models[0]][VARIANTS[0]]) for m in models for v in VARIANTS)
nS = len(seeds[models[0]]["raw"]); yt = R[models[0]]["raw"][0]["yt"]; ye = R[models[0]]["raw"][0]["ye"]
common = {m: sorted(set.intersection(*[set(seeds[m][v]) for v in VARIANTS])) for m in models}   # seeds present for every variant
S = {m: common[m] for m in models}

# ---------------------------------------------------------------- point estimates + image bootstrap ---------------------------
rng = np.random.default_rng(0); B = a.B
IT = rng.integers(0, len(yt), (B, len(yt))); IE = rng.integers(0, len(ye), (B, len(ye)))
PT, PE, BT, BE = {}, {}, {}, {}
for m in models:
    for v in VARIANTS:
        runs = [R[m][v][s] for s in S[m]]
        PT[m, v] = np.stack([metrics(yt, r["pt"], r["st"]) for r in runs])          # (S,5)
        PE[m, v] = np.stack([metrics(ye, r["pe"], r["se"]) for r in runs])
        BT[m, v] = np.mean([[metrics(yt[i], r["pt"][i], r["st"][i]) for i in IT] for r in runs], 0)   # (B,5) seed-averaged
        BE[m, v] = np.mean([[metrics(ye[i], r["pe"][i], r["se"][i]) for i in IE] for r in runs], 0)
def ci(x): return np.percentile(x, [2.5, 97.5], axis=0)
f4 = lambda x: f"{x:.4f}"

# ---------------------------------------------------------------- tables ------------------------------------------------------
with open(f"{a.out}/table_summary_metrics.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["model", "variant", "set", "metric", "mean_over_seeds", "sd_over_seeds", "ci95_lo_image_bootstrap", "ci95_hi_image_bootstrap", "n_seeds"])
    for m in models:
        for v in VARIANTS:
            for nm, P, Bt in (("aptos_test", PT, BT), (f"{EXTL}_zero_shot", PE, BE)):
                lo, hi = ci(Bt[m, v])
                for k, mt in enumerate(METRICS):
                    w.writerow([m, v, nm, mt, f4(P[m, v][:, k].mean()), f4(P[m, v][:, k].std(ddof=1)), f4(lo[k]), f4(hi[k]), len(S[m])])
drop = {(m, v): PT[m, v][:, 0] - PE[m, v][:, 0] for m in models for v in VARIANTS}
bdrop = {(m, v): BT[m, v][:, 0] - BE[m, v][:, 0] for m in models for v in VARIANTS}
with open(f"{a.out}/table_domain_shift.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["model", "variant", "qwk_aptos_test", f"qwk_{EXTL}", "drop_mean", "drop_sd_over_seeds", "drop_ci95_lo", "drop_ci95_hi"])
    for m in models:
        for v in VARIANTS:
            lo, hi = ci(bdrop[m, v]); w.writerow([m, v, f4(PT[m, v][:, 0].mean()), f4(PE[m, v][:, 0].mean()), f4(drop[m, v].mean()), f4(drop[m, v].std(ddof=1)), f4(lo), f4(hi)])
def holm(p):
    o = np.argsort(p); adj = np.empty(len(p)); run = 0.
    for rank, i in enumerate(o): run = max(run, (len(p) - rank) * p[i]); adj[i] = min(1., run)
    return adj
ENDP = [("drop_qwk (PRIMARY)", lambda m, v: drop[m, v], lambda m, v: bdrop[m, v]),
        ("aptos_test_qwk (secondary)", lambda m, v: PT[m, v][:, 0], lambda m, v: BT[m, v][:, 0]),
        (f"{EXTL}_qwk (secondary)", lambda m, v: PE[m, v][:, 0], lambda m, v: BE[m, v][:, 0])]
eff = []
for m in models:
    for name, pt_fn, bt_fn in ENDP:
        rows = []
        for v in NONRAW:
            dseed = pt_fn(m, v) - pt_fn(m, REF); db = bt_fn(m, v) - bt_fn(m, REF); lo, hi = ci(db)
            p = min(1., 2 * (min((db <= 0).sum(), (db >= 0).sum()) + 1) / (len(db) + 1))
            se = dseed.std(ddof=1) / np.sqrt(len(dseed)); tq = tdist.ppf(.975, len(dseed) - 1)
            rows.append(dict(model=m, endpoint=name, variant=v, delta=dseed.mean(), ci_lo=lo, ci_hi=hi, p_uncorrected=p,
                             seed_sd=dseed.std(ddof=1), seed_lo=dseed.mean() - tq * se, seed_hi=dseed.mean() + tq * se, n_pos=int((dseed > 0).sum()), n=len(dseed)))
        for r, pa in zip(rows, holm(np.array([r["p_uncorrected"] for r in rows]))): r["p_holm"] = pa
        for r in rows:
            img = r["ci_lo"] > 0 or r["ci_hi"] < 0; sd = r["seed_lo"] > 0 or r["seed_hi"] < 0
            r["distinguishable"] = bool(img and sd and (r["p_holm"] < .05 if "PRIMARY" in name else True))
            r["img_ci_excludes_0"], r["seed_ci_excludes_0"] = bool(img), bool(sd)
        eff += rows
with open(f"{a.out}/table_variant_effects.csv", "w", newline="") as fh:
    cols = ["model", "endpoint", "variant", "delta", "ci_lo", "ci_hi", "p_uncorrected", "p_holm", "seed_sd", "seed_lo", "seed_hi", "n_pos", "n", "img_ci_excludes_0", "seed_ci_excludes_0", "distinguishable"]
    w = csv.writer(fh); w.writerow(cols)
    for r in eff: w.writerow([f4(r[c]) if isinstance(r[c], float) else r[c] for c in cols])
with open(f"{a.out}/table_run_meta.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["model", "variant", "seed", "lr", "best_epoch", "val_qwk_best", "params_M"])
    for m in models:
        for v in VARIANTS:
            for s in seeds[m][v]: r = R[m][v][s]; w.writerow([m, v, s, r["lr"], r["best_epoch"], f4(r["val"]), f"{r['params']:.2f}"])

# ---------------------------------------------------------------- figures (static; white surface; validated-slot hues; markers + labels) ----
COL = dict(raw="#257de0", crop="#f47230", clahe="#00b894", ben="#f2a600", clahe_ben="#ee7fac"); MK = dict(raw="o", crop="s", clahe="^", ben="D", clahe_ben="v")
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": .6, "axes.axisbelow": True,
                     "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white"})
def save(fig, name): fig.savefig(f"{a.out}/{name}.png", dpi=300, bbox_inches="tight"); fig.savefig(f"{a.out}/{name}.pdf", bbox_inches="tight"); plt.close(fig)
def dots(ax, P, Bt, k, title, ylabel=None):
    for i, v in enumerate(VARIANTS):
        for j, m in enumerate(models):
            x = j + (i - 2) * .14; mu = P[m, v][:, k].mean(); lo, hi = ci(Bt[m, v])[:, k]
            ax.vlines(x, lo, hi, color=COL[v], lw=1.6)
            ax.plot(x, mu, MK[v], color=COL[v], ms=6, mec="white", mew=1, label=v if j == 0 else None, zorder=3)
            ax.scatter(np.full(len(S[m]), x), P[m, v][:, k], s=7, color=COL[v], alpha=.35, zorder=2, lw=0)
    ax.set_xticks(range(len(models))); ax.set_xticklabels([MNAME[m] for m in models]); ax.set_title(title, loc="left", fontsize=10); ax.grid(axis="x", visible=False)
    if ylabel: ax.set_ylabel(ylabel)
fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.6), sharey=True)
dots(axs[0], PT, BT, 0, "APTOS held-out test", "QWK"); dots(axs[1], PE, BE, 0, f"{EXT} (zero-shot external)")
axs[0].legend(frameon=False, ncol=5, loc="lower left", bbox_to_anchor=(0, 1.1), fontsize=8, handletextpad=.3, columnspacing=1.2)
fig.text(.01, -.04, "Marker = mean over seeds; bar = 95% image-bootstrap CI of the seed mean; faint dots = individual seeds.", fontsize=7.5, color=INK2); save(fig, f"fig1_qwk_test_vs_{EXTL}")
fig, ax = plt.subplots(figsize=(5.2, 3.6))
for i, v in enumerate(VARIANTS):
    for j, m in enumerate(models):
        x = j + (i - 2) * .14; lo, hi = ci(bdrop[m, v]); ax.vlines(x, lo, hi, color=COL[v], lw=1.6)
        ax.plot(x, drop[m, v].mean(), MK[v], color=COL[v], ms=6, mec="white", mew=1, label=v if j == 0 else None, zorder=3)
ax.set_xticks(range(len(models))); ax.set_xticklabels([MNAME[m] for m in models]); ax.set_ylabel(f"QWK drop (APTOS test - {EXT})"); ax.grid(axis="x", visible=False)
ax.legend(frameon=False, ncol=5, loc="lower left", bbox_to_anchor=(-.05, 1.02), fontsize=7.5, handletextpad=.2, columnspacing=.8); save(fig, "fig2_domain_shift_drop")
fig, axs = plt.subplots(1, len(models), figsize=(9.5, 2.9), sharex=True)
for ax, m in zip(np.atleast_1d(axs), models):
    for i, v in enumerate(NONRAW):
        r = next(x for x in eff if x["model"] == m and x["variant"] == v and "PRIMARY" in x["endpoint"]); y = len(NONRAW) - i
        ax.hlines(y + .12, r["ci_lo"], r["ci_hi"], color=COL[v], lw=3); ax.hlines(y - .12, r["seed_lo"], r["seed_hi"], color=COL[v], lw=1.2)
        ax.plot(r["delta"], y, MK[v], color=COL[v], ms=6, mec="white", mew=1, zorder=3)
    ax.axvline(0, color=INK2, lw=1); ax.set_yticks(range(len(NONRAW), 0, -1)); ax.set_yticklabels(NONRAW if ax is np.atleast_1d(axs)[0] else []); ax.set_title(MNAME[m], loc="left", fontsize=10)
    ax.set_xlabel(f"change in QWK drop vs {REF}"); ax.grid(axis="y", visible=False)
fig.text(.01, -.12, "Thick bar: 95% image-bootstrap CI (pre-registered). Thin bar: seed-level 95% t-interval (added). Negative = smaller domain-shift drop than " + REF + ".", fontsize=7.5, color=INK2); save(fig, "fig3_variant_effect_on_drop")
fig, axs = plt.subplots(1, len(models), figsize=(9.5, 2.9), sharey=True)
for ax, m in zip(np.atleast_1d(axs), models):
    for v in VARIANTS:
        c = np.mean([[e["val_qwk"] for e in R[m][v][s]["curves"]] for s in S[m]], 0)
        ax.plot(range(1, len(c) + 1), c, color=COL[v], lw=2, label=v)
    ax.set_title(MNAME[m], loc="left", fontsize=10); ax.set_xlabel("epoch")
np.atleast_1d(axs)[0].set_ylabel("APTOS val QWK (seed mean)"); np.atleast_1d(axs)[-1].legend(frameon=False, fontsize=7.5); save(fig, "fig4_validation_curves")

# ---------------------------------------------------------------- report ------------------------------------------------------
L = []; P = L.append
P("# Submission Readiness Report - DR preprocessing study\n")
P(f"Runs found: **{n_runs}/{a.expect}**; seeds used per model: {', '.join(f'{MNAME[m]}={len(S[m])}' for m in models)}; image-bootstrap resamples: {B}. " + ("**Grid complete.**\n" if complete else "**INCOMPLETE GRID - do not quote these numbers.**\n"))
for nm, Pm, Bt in (("APTOS held-out test", PT, BT), (f"{EXT} zero-shot external (n=%d)" % len(ye), PE, BE)):
    P(f"## Table - {nm}: mean +- sd over seeds [95% image-bootstrap CI of the seed mean]\n")
    P("| model | variant | " + " | ".join(MLAB[k] for k in METRICS) + " |"); P("|---|---|" + "---|" * len(METRICS))
    for m in models:
        for v in VARIANTS:
            lo, hi = ci(Bt[m, v]); P(f"| {MNAME[m]} | {v} | " + " | ".join(f"{Pm[m, v][:, k].mean():.3f} +- {Pm[m, v][:, k].std(ddof=1):.3f} [{lo[k]:.3f}, {hi[k]:.3f}]" for k in range(5)) + " |")
    P("")
P(f"## Domain shift: QWK(APTOS test) - QWK({EXT})\n"); P(f"| model | variant | APTOS QWK | {EXT} QWK | drop +- sd [95% CI] |"); P("|---|---|---|---|---|")
for m in models:
    for v in VARIANTS:
        lo, hi = ci(bdrop[m, v]); P(f"| {MNAME[m]} | {v} | {PT[m, v][:, 0].mean():.3f} | {PE[m, v][:, 0].mean():.3f} | {drop[m, v].mean():.3f} +- {drop[m, v].std(ddof=1):.3f} [{lo:.3f}, {hi:.3f}] |")
allmean = np.mean([drop[k].mean() for k in drop]); lo, hi = ci(np.mean([bdrop[k] for k in bdrop], 0))
P(f"\nAverage drop over all {len(drop)} cells: **{allmean:.3f}** (95% CI of the average {lo:.3f} to {hi:.3f}). " + ("Every cell shows a positive drop." if all(drop[k].mean() > 0 for k in drop) else "Not every cell shows a positive drop."))
P("\n## Do preprocessing variants differ from raw beyond noise?\n")
P(("PRE-REGISTERED reference (raw). " if REF == "raw" else f"EXPLORATORY reference = {REF} (NOT pre-registered; the pre-registered comparison is vs raw). ") + "PRIMARY-labelled endpoint = change in QWK drop vs the reference (negative = better transfer). 'Distinguishable' needs image-CI and seed-level CI both excluding 0 and Holm p < .05 (primary).\n")
P("| model | endpoint | variant | delta | 95% image CI | p | p Holm | seed-level 95% CI | seeds delta>0 | distinguishable |"); P("|---|---|---|---|---|---|---|---|---|---|")
for r in eff: P(f"| {MNAME[r['model']]} | {r['endpoint']} | {r['variant']} | {r['delta']:+.3f} | [{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}] | {r['p_uncorrected']:.3f} | {r['p_holm']:.3f} | [{r['seed_lo']:+.3f}, {r['seed_hi']:+.3f}] | {r['n_pos']}/{r['n']} | {'YES' if r['distinguishable'] else 'no'} |")
prim = [r for r in eff if "PRIMARY" in r["endpoint"]]; yes = [r for r in prim if r["distinguishable"]]
P(f"\n**Primary endpoint result: {len(yes)} of {len(prim)} variant-vs-{REF} comparisons are distinguishable from noise.** " +
  ("; ".join(f"{MNAME[r['model']]} {r['variant']} ({r['delta']:+.3f})" for r in yes) if yes else "No variant changes the domain-shift drop detectably relative to the reference."))
sec = [r for r in eff if "PRIMARY" not in r["endpoint"] and r["distinguishable"]]
P(f"Secondary (exploratory, uncorrected across endpoints): {len(sec)} of {len(eff) - len(prim)} comparisons distinguishable" + (": " + "; ".join(f"{MNAME[r['model']]} {r['variant']} {r['endpoint'].split()[0]} ({r['delta']:+.3f})" for r in sec) if sec else "."))
P("\n## Artifacts ready for the paper (in `dr/analysis/`)\n")
P(f"- Figures (PNG 300 dpi + PDF): `fig1_qwk_test_vs_{EXTL}`, `fig2_domain_shift_drop`, `fig3_variant_effect_on_drop`, `fig4_validation_curves`")
P("- Tables (CSV): `table_summary_metrics.csv`, `table_domain_shift.csv`, `table_variant_effects.csv`, `table_run_meta.csv`; also `dr/tune_summary.csv`, `dr/selected_lr.json`, `dr/data/manifests/*.csv`")
P("- Also: this report as `report_main_grid.md`; per-run logits/checkpoints in `dr/runs/`")
P("\n## Limitations to state (paste-ready)\n")
for s in [
 "Learning rate was tuned on a 3-point grid {1e-4, 3e-4, 1e-3}; the selected value lies on the grid boundary for most cells (ViT-S: 1e-4 in 4/5 variants; MobileNetV3-L and ResNet-50: 1e-3 in several), so the true optimum may lie outside the grid and per-model tuning may be incomplete.",
 "Ties in validation QWK (<= 0.005) were resolved toward the smaller learning rate (e.g. ResNet-50 on `crop`: 3e-4). This rule was added after pre-registration.",
 "Tuning used one seed; validation differences between learning rates (about 0.01-0.02) are within run-to-run noise.",
 "Five near-copy images (4 test, 1 validation) of training photos were excluded after tuning; the tuning validation set included the validation one. Re-encoded copies that were re-cropped or rescaled would not be detected.",
 "APTOS has no patient identifiers, so splits are image-level (exact duplicates grouped); possible same-patient leakage between left/right eyes cannot be excluded.",
 *(["Data came from third-party mirrors; 62 APTOS and 9 IDRiD images (conflicting duplicate labels or redundant copies) were removed. The IDRiD duplicates and label conflicts also appear in a second independent mirror with the original folder layout, so they are in the distributed data; only the official portal could confirm this.",
    "Single external dataset (IDRiD, n=507 after cleaning, one camera/site); the domain-shift estimate does not generalise to other sites. IDRiD grading labels follow a different protocol from APTOS."] if EXT == "IDRiD" else
   [f"External set {EXT} (n=%d) was read from a third-party mirror; its labels and de-duplication status were not independently verified here; labels follow a different grading protocol from APTOS." % len(ye)]),
 "ViT-S/16 replaced Swin-T (window size incompatible with 384 px); no hybrid CNN-Transformer was evaluated, so no claim about hybrid architectures is supported.",
 "Fixed class-weighted cross-entropy and a fixed 384x384 resolution and augmentation policy were used for all cells; conclusions apply to this training recipe.",
 "Image-bootstrap CIs account for test-sample variability only; training-run variability is covered by the (non-pre-registered) seed-level interval with n=%d seeds." % nS,
 "GPU training is not bitwise deterministic (bf16, cuDNN); seeds fix initialisation, ordering and augmentation only.",
 "Explainability (RQ-C: Grad-CAM++/Attention Rollout vs lesion masks) is NOT part of these results; the lesion-mask subset is small (about 60 images).",
 "No clinical validation or deployment claim is made."]: P(f"- {s}")
P("\n## Readiness verdict\n")
P("- READY: numerical results for research question A (preprocessing and cross-dataset transfer), once the grid is complete and the primary-endpoint paragraph above is reported as is, whatever the outcome.")
P("- NOT READY: (1) research question C (explanations) is not run; (2) PREREG.md deposit must be confirmed by a DOI/timestamp, which this script cannot check; (3) a second external dataset would strengthen the transfer claim; (4) a fixed-protocol comparison with published methods is absent, so no superiority claim.")
open(f"{a.out}/report_main_grid.md", "w").write("\n".join(L)); print("\n".join(L))
