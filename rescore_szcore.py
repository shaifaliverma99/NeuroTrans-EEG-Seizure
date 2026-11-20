"""Re-score saved predictions with the community SzCORE event rules (official `timescoring` package).

Uses the SAME decisions as the original evaluation (threshold chosen on validation recordings, causal smoothing,
minimum-duration filter) and only changes how events are counted: any overlap with a 30 s pre / 60 s post tolerance,
events closer than 90 s merged, events longer than 5 min split.  No retraining is needed.

  python rescore_szcore.py --results results --protocol lopo --cache <cache dir with manifest.json> --out report_szcore
Metrics: sensitivity, precision, F1 (event-based) and false alarms per DAY, per fold; macro-averaged over test patients
(seeds averaged first) plus pooled counts.  Requires: pip install timescoring
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from timescoring.annotations import Annotation
from timescoring.scoring import EventScoring

from seizure.config import to_plain  # noqa: F401  (keeps the package importable from the repo root)
from seizure.evaluation.metrics import causal_smooth, min_duration


def score_fold(preds, thr, cfg_eval, files, win_sec):
    prob, t0, fid = preds["prob"], preds["t0"], preds["file_id"]
    tp = fp = n_ref = 0
    hours = 0.0
    for f in np.unique(fid):
        m = np.where(fid == f)[0]
        p = causal_smooth(np.asarray(prob[m], float), int(cfg_eval["smooth_k"]))
        b = min_duration(p >= thr, int(cfg_eval["min_consecutive"]))
        n_sec = int(np.ceil(t0[m][-1] + win_sec))
        hours += n_sec / 3600.0
        runs, start = [], None
        for i, v in enumerate(b):
            if v and start is None:
                start = i
            if (not v or i == len(b) - 1) and start is not None:
                end = i if v else i - 1
                runs.append((float(t0[m][start]), float(t0[m][end] + win_sec)))
                start = None
        ref = Annotation([tuple(s) for s in files[int(f)]["seizures"]], 1, n_sec)
        hyp = Annotation(runs, 1, n_sec)
        sc = EventScoring(ref, hyp)
        tp += sc.tp; fp += sc.fp; n_ref += sc.refTrue
    return tp, fp, n_ref, hours


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--protocol", default="lopo")
    ap.add_argument("--cache", required=True, help="cache dir containing manifest.json")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    files = json.loads((Path(a.cache) / "manifest.json").read_text())["files"]
    win = json.loads((Path(a.cache) / "manifest.json").read_text())["window_sec"]
    rows = []
    for fj in Path(a.results, a.protocol).glob("*/seed*/*/fold.json"):
        r = json.loads(fj.read_text())
        pz = np.load(fj.parent / "preds.npz")
        tp, fp, n_ref, hours = score_fold(pz, r["threshold"], r["config"]["eval"], files, win)
        rows.append(dict(variant=r["variant"], seed=r["seed"], fold=r["fold"], tp=tp, fp=fp, n_ref=n_ref, hours=hours))
    d = pd.DataFrame(rows)
    d["sens"] = d.tp / d.n_ref.clip(lower=1)
    d["prec"] = d.tp / (d.tp + d.fp).clip(lower=1)
    d["f1"] = 2 * d.tp / (2 * d.tp + d.fp + (d.n_ref - d.tp)).clip(lower=1)
    d["fp_per_day"] = d.fp / (d.hours / 24)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    d.sort_values(["variant", "fold", "seed"]).to_csv(out / "szcore_per_fold.csv", index=False)
    pp = d.groupby(["variant", "fold"])[["sens", "prec", "f1", "fp_per_day"]].mean().reset_index()   # seeds first
    rows = []
    for v, g in pp.groupby("variant"):
        s = d[d.variant == v]
        rows.append(dict(Variant=v, Patients=len(g),
                         Sens=f"{g.sens.mean():.3f} ± {g.sens.std():.3f}", Prec=f"{g.prec.mean():.3f} ± {g.prec.std():.3f}",
                         F1=f"{g.f1.mean():.3f} ± {g.f1.std():.3f}", FP_per_day=f"{g.fp_per_day.mean():.1f} ± {g.fp_per_day.std():.1f}",
                         Pooled_FP_per_day=f"{s.fp.sum() / (s.hours.sum() / 24):.1f}",
                         Seizures_detected=f"{int(s.tp.sum())}/{int(s.n_ref.sum())}"))
    t = pd.DataFrame(rows).sort_values("Variant")
    t.to_csv(out / "szcore_summary.csv", index=False)
    (out / "szcore_summary.md").write_text(t.to_markdown(index=False))
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
