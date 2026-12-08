"""Analyse the sweep as pre-registered in PREREG_SWEEP.md.   python matched/sweep/analyze_sweep.py <results_dir>
Expects <results_dir>/<setting>.jsonl (one JSON line per run, as written by run_matched.py)."""
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon

R = Path(sys.argv[1])
SETTINGS = ["rand", "filt_default", "rank_only", "amb_nomad_best", "mad2_best", "mad5_best", "amb_mad35_random", "amb_nomad_random"]
PLAUS = ["filt_default", "amb_nomad_best", "mad2_best", "mad5_best", "amb_mad35_random", "amb_nomad_random"]
MODELS = ["rf", "knn", "svm", "cnn1d"]; ALL = MODELS + ["trivial_ll"]
rng = np.random.default_rng(12345)
bacc = {}
for s in SETTINGS:
    f = R / f"{s}.jsonl"
    if not f.exists(): continue
    rows = [json.loads(l) for l in f.read_text().splitlines()]
    rows = [r for r in rows if "bal_acc" in r]
    for m in ALL:
        folds = sorted({r["fold"] for r in rows if r["model"] == m})
        if folds: bacc[(s, m)] = {fo: 100 * np.mean([r["bal_acc"] for r in rows if r["model"] == m and r["fold"] == fo]) for fo in folds}
print("## Mean balanced accuracy over patients (%)\n\n| setting | " + " | ".join(ALL) + " |\n|---|" + "---|" * len(ALL))
for s in SETTINGS:
    print(f"| {s} | " + " | ".join(f"{np.mean(list(bacc[(s, m)].values())):.1f}" if (s, m) in bacc else "n/a" for m in ALL) + " |")
def gap(s, m):
    a, b = bacc.get((s, m)), bacc.get(("rand", m))
    if not a or not b: return None
    ks = sorted(set(a) & set(b)); return np.array([a[k] - b[k] for k in ks])
print("\n## Gap to `rand` (points), paired over patients\n\n| setting | model | n | mean gap | 95% CI | Wilcoxon p | patients up |\n|---|---|---|---|---|---|---|")
gaps = {}
for s in SETTINGS[1:]:
    for m in MODELS:
        d = gap(s, m)
        if d is None: continue
        gaps[(s, m)] = d
        bs = [rng.choice(d, len(d)).mean() for _ in range(10000)]
        try: p = wilcoxon(d).pvalue
        except ValueError: p = float("nan")
        print(f"| {s} | {m} | {len(d)} | {d.mean():+.2f} | [{np.percentile(bs, 2.5):+.2f}, {np.percentile(bs, 97.5):+.2f}] | {p:.4f} | {(d > 0).sum()}/{len(d)} |")
# decision rules 1 and 2
ci = lambda d: (np.percentile([rng.choice(d, len(d)).mean() for _ in range(10000)], 2.5), np.percentile([rng.choice(d, len(d)).mean() for _ in range(10000)], 97.5))
robust = all(sum(1 for m in MODELS if (s, m) in gaps and ci(gaps[(s, m)])[0] > 0 for _ in [0]) >= 3 for s in PLAUS if any((s, m) in gaps for m in MODELS))
wide = sum(1 for m in MODELS if all((s, m) in gaps for s in PLAUS) and
           max(gaps[(s, m)].mean() for s in PLAUS) - min(gaps[(s, m)].mean() for s in PLAUS) > 5)
print(f"\nRule 1 (gap CI excludes 0 in >=3/4 models for every plausible setting): {robust}")
print(f"Rule 2 (spread across plausible settings > 5 points in >=2 models): {wide >= 2}  (models with spread>5: {wide})")
if ("filt_default", "trivial_ll") in bacc:
    t = np.mean(list(bacc[("filt_default", "trivial_ll")].values())); best = max(np.mean(list(bacc[("filt_default", m)].values())) for m in MODELS if ("filt_default", m) in bacc)
    print(f"Rule 4: trivial_ll on filt_default = {t:.1f}%, best of four = {best:.1f}% -> within 3 points: {best - t <= 3}")
