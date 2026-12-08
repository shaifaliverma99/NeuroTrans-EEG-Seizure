"""Sanity check: do the offline re-scoring functions reproduce the numbers stored in fold.json?"""
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from common import *  # noqa

BASE = "results_nt_lite/final_B/lopo/nt_lite"
folds = load_folds(BASE)
print(len(folds), "folds with >=1 seizure window")
bad = 0
for f in folds:
    sm = per_file(f.fid, lambda x: causal_mean(x, 3), f.prob)
    al = alarms_from_scores(sm, f.fid, f.thr, 2)
    ec = event_counts(al, f.t0, f.fid, f.seizures, 2)
    se = f.stored_event
    ok = (ec["n_sz"] == se["n_seizures"] and ec["n_det"] == se["n_detected"] and ec["n_fa"] == se["n_false_alarms"])
    ap_ok = abs(auprc(f.y, f.prob) - f.stored_raw_auprc) < 1e-4
    if not (ok and ap_ok):
        bad += 1
        print("MISMATCH", f.patient, f.seed, ec["n_sz"], se["n_seizures"], ec["n_det"], se["n_detected"],
              ec["n_fa"], se["n_false_alarms"], round(auprc(f.y, f.prob), 4), round(f.stored_raw_auprc, 4))
print("mismatching folds:", bad, "of", len(folds))
