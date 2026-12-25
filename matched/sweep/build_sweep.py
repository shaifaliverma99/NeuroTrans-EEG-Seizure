"""Filter-sensitivity sweep for the matched protocol (see PREREG_SWEEP.md).

Same window logic as ../build_matched.py (same seeds, same order of random draws, so the settings 'rand' and
'filt_default' reproduce the published sets exactly; this is asserted against matched_counts.json when it is present),
but several label-aware filtering variants are computed from the SAME candidate windows and stored side by side:

  sel_<name> = boolean mask over the stored windows for each setting.

python matched/sweep/build_sweep.py --data_dir /content/chbmit --out matched/sweep/data
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from seizure.data.chbmit import parse_summary, load_edf, preprocess, MissingChannelError
from seizure.data.features import window_features

ap = argparse.ArgumentParser()
ap.add_argument("--data_dir", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--patients", nargs="*", default=None)
a = ap.parse_args()
DATA, OUT, FS = Path(a.data_dir), Path(a.out), 256
OUT.mkdir(parents=True, exist_ok=True)
PATIENTS = a.patients or [f"chb{i:02d}" for i in [1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 13, 17, 18, 19, 20, 21, 22, 23, 24]]
PRE, POST, EDGE, CAND_X = 1800.0, 600.0, 60.0, 5

# name -> (ambiguity rule on, outlier cut in MADs or None, selection: 'best' = quality-ranked, 'random')
SETTINGS = {
    "filt_default":     (True,  3.5,  "best"),     # the published filtered set
    "rank_only":        (False, None, "best"),     # no ambiguity rule, no outlier cut: only the quality ranking
    "amb_nomad_best":   (True,  None, "best"),     # ambiguity rule alone (+ ranking)
    "mad2_best":        (True,  2.0,  "best"),     # stricter outlier cut
    "mad5_best":        (True,  5.0,  "best"),     # looser outlier cut
    "amb_mad35_random": (True,  3.5,  "random"),   # same filter, but random choice among kept windows (no ranking)
    "amb_nomad_random": (True,  None, "random"),   # ambiguity rule only, random choice
}
rng = np.random.default_rng(0)          # SAME stream/order as build_matched.py -> 'rand' and 'filt_default' reproduce exactly

def artefact(raw):
    ptp = raw.max(-1) - raw.min(-1)
    flat = ptp < 1.0; big = ptp > 1500.0
    clip = (np.isclose(np.abs(raw), np.abs(raw).max(-1, keepdims=True)).mean(-1) > 0.01)
    sp = np.abs(np.fft.rfft(raw - raw.mean(-1, keepdims=True), axis=-1)) ** 2; fr = np.fft.rfftfreq(raw.shape[-1], 1 / FS)
    hf = sp[..., fr > 40].sum(-1) / (sp.sum(-1) + 1e-12) > 0.5
    return ((flat | big | clip | hf).mean(1) > 0.25)

rows, meta, t_all = [], {}, time.time()
for pi, p in enumerate(PATIENTS):
    summ = parse_summary(DATA / p / f"{p}-summary.txt")
    sfiles = {f: s for f, s in summ.items() if s}
    cand = []
    for f, seiz in sfiles.items():
        for (a_, b_) in seiz:
            t = np.arange(np.ceil(a_), np.floor(b_) - 1 + 1e-9)
            cand += [(f, float(x), 1) for x in t if x + 1 <= b_]
    n_seiz_pre = len(cand)
    normal = [f for f in sfiles if (DATA / p / f"{f}.edf").exists()]
    meta[p] = dict(seizure_windows_prefilter=n_seiz_pre)
    cache = {}
    def get(f):
        if f not in cache:
            try: raw, fs = load_edf(DATA / p / f"{f}.edf")
            except (MissingChannelError, Exception) as e: cache[f] = None; print("skip", f, str(e)[:60]); return None
            assert int(round(fs)) == FS
            cache[f] = (raw, preprocess(raw, fs, FS, [0.5, 40.0], "robust_file", 20.0))
        return cache[f]
    nc = []
    for f in normal:
        g = get(f)
        if g is None: continue
        T = g[0].shape[1] / FS; zones = [(max(0, x - PRE), y_ + POST) for x, y_ in sfiles[f]]
        starts = np.arange(EDGE, T - EDGE - 1, 1.0)
        ok = np.ones(len(starts), bool)
        for lo, hi in zones: ok &= ~((starts + 1 > lo) & (starts < hi))
        nc += [(f, float(s), 0) for s in starts[ok]]
    want = CAND_X * max(n_seiz_pre, 1)
    if len(nc) > want: nc = [nc[i] for i in rng.choice(len(nc), want, replace=False)]
    allc = [c for c in cand if get(c[0]) is not None] + nc
    Xr, Xp, ys, fl, t0s = [], [], [], [], []
    for f, t, y_ in allc:
        g = get(f); i = int(round(t * FS))
        if i + FS > g[0].shape[1]: continue
        Xr.append(g[0][:, i:i + FS]); Xp.append(g[1][:, i:i + FS]); ys.append(y_); fl.append(f); t0s.append(t)
    cache.clear()
    Xr = np.stack(Xr).astype(np.float32); Xp = np.stack(Xp).astype(np.float32); y = np.array(ys)
    keep = ~artefact(Xr)
    F = window_features(Xp, FS)
    med = np.median(F[keep], 0); mad = np.median(np.abs(F[keep] - med), 0) * 1.4826 + 1e-6
    Z = np.clip((F - med) / mad, -10, 10)
    protos = {c: np.median(Z[keep & (y == c)], 0) for c in (0, 1) if (keep & (y == c)).sum() > 0}
    d_own = np.where(y == 1, np.linalg.norm(Z - protos[1], axis=1), np.linalg.norm(Z - protos[0], axis=1))
    d_opp = np.where(y == 1, np.linalg.norm(Z - protos[0], axis=1), np.linalg.norm(Z - protos[1], axis=1))
    amb = d_own >= d_opp
    score = d_opp - d_own
    sel = {}
    # random artefact-only set: drawn from `rng` AFTER the candidate draw, as in build_matched.py
    # (the published filtered set does not use rng, so drawing order is unchanged)
    sel_r = np.zeros(len(y), bool)
    n_r = min((keep & (y == 1)).sum(), (keep & (y == 0)).sum())
    for c in (0, 1):
        idx = np.where(keep & (y == c))[0]; sel_r[rng.choice(idx, n_r, replace=False)] = True
    sel["rand"] = sel_r
    rng_sel = np.random.default_rng(10_000 + pi)        # separate stream for the new random selections
    info = dict(seiz_after_artefact=int((keep & (y == 1)).sum()), normal_after_artefact=int((keep & (y == 0)).sum()),
                n_balanced_rand=int(n_r))
    for name, (use_amb, madk, how) in SETTINGS.items():
        good = keep.copy()
        if use_amb: good &= ~amb
        if madk is not None:
            for c in (0, 1):
                m = keep & (y == c)
                thr = np.median(d_own[m]) + madk * (np.median(np.abs(d_own[m] - np.median(d_own[m]))) * 1.4826)
                good &= ~(m & (d_own > thr))
        n_f = int(min((good & (y == 1)).sum(), (good & (y == 0)).sum()))
        s_ = np.zeros(len(y), bool)
        for c in (0, 1):
            idx = np.where(good & (y == c))[0]
            if how == "best": s_[idx[np.argsort(-score[idx])[:n_f]]] = True
            else: s_[rng_sel.choice(idx, n_f, replace=False)] = True
        sel[name] = s_
        info[f"seiz_kept_{name}"] = int((good & (y == 1)).sum()); info[f"n_balanced_{name}"] = n_f
    meta[p].update(info)
    print(p, {k: v for k, v in info.items() if k.startswith("n_balanced")}, f"{time.time() - t_all:.0f}s", flush=True)
    u = np.zeros(len(y), bool)
    for v in sel.values(): u |= v
    rows.append(dict(X=Xp[u].astype(np.float16), F=F[u], y=y[u], pat=np.array([p] * u.sum()), fname=np.array(fl)[u], t0=np.array(t0s)[u],
                     **{f"sel_{k}": v[u] for k, v in sel.items()}))
cat = lambda k: np.concatenate([r[k] for r in rows])
np.savez_compressed(OUT / "sweep_windows.npz", **{k: cat(k) for k in rows[0]})
json.dump(meta, open(OUT / "sweep_counts.json", "w"), indent=1)

# --- reproduction check against the published matched sets
ref = ROOT / "matched" / "data" / "matched_counts.json"
if ref.exists():
    r = json.load(open(ref))
    bad = [p for p in meta if p in r and (meta[p]["n_balanced_filt_default"] != r[p]["n_balanced_filt"]
                                          or meta[p]["n_balanced_rand"] != r[p]["n_balanced_rand"])]
    print(("REPRODUCES matched_counts.json for %d patients" % len([p for p in meta if p in r])) if not bad
          else f"DIFFERS from matched_counts.json for {bad} (expected only if the input is not the real CHB-MIT data)")
