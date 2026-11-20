"""Auto-generated plain-text summary of one test fold, built ONLY from quantities the pipeline measured
(metrics, learned electrode gate, expert gate). It is a research aid, not a clinical diagnosis.
   python explain_report.py --results results --variant neurotrans --fold chb01"""
import argparse
import json
from pathlib import Path

import numpy as np

from seizure.data.chbmit import COMMON_CHANNELS

ap = argparse.ArgumentParser()
ap.add_argument("--results", default="results"); ap.add_argument("--protocol", default="lopo")
ap.add_argument("--variant", default="neurotrans"); ap.add_argument("--fold", required=True); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
r = json.loads((Path(a.results, a.protocol, a.variant, f"seed{a.seed}", a.fold, "fold.json")).read_text())
m, e, ex = r["post"], r["event"], r.get("explain", {})
L = [f"Research summary - variant '{a.variant}', unseen test fold '{a.fold}' ({a.protocol}, seed {a.seed})",
     "NOT a clinical diagnosis; all numbers are measured on this fold only.", "-" * 78,
     f"Decision threshold (chosen on validation patients only): {r['threshold']:.3f}",
     f"Window level  : AUROC {r['raw']['auroc']:.3f} | AUPRC {r['raw']['auprc']:.3f} (prevalence {r['raw']['prevalence']:.3f}) | "
     f"sens {m['sensitivity']:.3f} | spec {m['specificity']:.3f} | F1 {m['f1']:.3f}",
     f"Event level   : {e['n_detected']}/{e['n_seizures']} seizures detected | {e['n_false_alarms']} false alarms in {e['hours']:.1f} h "
     f"({e['fa_per_hour']:.2f}/h) | mean latency {e['latency_mean_s']:.1f} s"]
if "seizure" in ex and "w" in ex["seizure"] and "non_seizure" in ex:
    diff = np.array(ex["seizure"]["w"]) - np.array(ex["non_seizure"]["w"])
    top = np.argsort(-np.abs(diff))[:3]
    L.append("Electrode gate (SMH-CCA) differs most between seizure and non-seizure windows at: " +
             ", ".join(f"{COMMON_CHANNELS[i]} ({diff[i]:+.3f})" for i in top))
if "seizure" in ex and "gate" in ex["seizure"]:
    names = ["temporal", "stft", "cwt", "feat"]
    g = ex["seizure"]["gate"]
    L.append("Mean confidence-gate weight on seizure windows: " + ", ".join(f"{n} {w:.2f}" for n, w in zip(names, g)))
print("\n".join(L))
