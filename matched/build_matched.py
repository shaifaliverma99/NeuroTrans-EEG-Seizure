"""Build the matched-protocol dataset (see matched/PREREG_MATCHED.md): balanced, cleaned 1-s windows for 20 patients, in the style of Ahmad et al. 2026.
Writes matched/data/matched_windows.npz with two balanced selections per patient: 'filt' (ambiguity-filtered, quality-ranked) and 'rand' (artefact screen only, random)."""
import sys, json, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from seizure.data.chbmit import parse_summary, load_edf, preprocess, MissingChannelError
from seizure.data.features import window_features
DATA = ROOT / "chbmit_data"; OUT = ROOT / "matched" / "data"; FS = 256
PATIENTS = [f"chb{i:02d}" for i in [1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 13, 17, 18, 19, 20, 21, 22, 23, 24]]
PRE, POST, EDGE, CAND_X = 1800.0, 600.0, 60.0, 5
rng = np.random.default_rng(0)

def artefact(raw):                      # raw: [N, C, 256] in uV ; True = reject (our thresholds, see PREREG_MATCHED.md section 3)
    ptp = raw.max(-1) - raw.min(-1)
    flat = ptp < 1.0; big = ptp > 1500.0
    clip = (np.isclose(np.abs(raw), np.abs(raw).max(-1, keepdims=True)).mean(-1) > 0.01)
    sp = np.abs(np.fft.rfft(raw - raw.mean(-1, keepdims=True), axis=-1)) ** 2; fr = np.fft.rfftfreq(raw.shape[-1], 1 / FS)
    hf = sp[..., fr > 40].sum(-1) / (sp.sum(-1) + 1e-12) > 0.5
    return ((flat | big | clip | hf).mean(1) > 0.25)

rows = []   # collected per window
meta = {}
t_all = time.time()
for p in PATIENTS:
    summ = parse_summary(DATA / p / f"{p}-summary.txt")
    sfiles = {f: s for f, s in summ.items() if s}
    cand = []                                              # (file, t0, label)
    for f, seiz in sfiles.items():
        for (a, b) in seiz:
            t = np.arange(np.ceil(a), np.floor(b) - 1 + 1e-9)            # 1-s windows fully inside [a, b]
            cand += [(f, float(x), 1) for x in t if x + 1 <= b]
    n_seiz_pre = len(cand)
    normal = []
    for f, seiz in sfiles.items():
        p_edf = DATA / p / f"{f}.edf"
        if not p_edf.exists(): continue
        # recording length from the EDF header is read at load time; here use a generous upper bound then clip when loading
        normal.append(f)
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
        T = g[0].shape[1] / FS; zones = [(max(0, a - PRE), b + POST) for a, b in sfiles[f]]
        starts = np.arange(EDGE, T - EDGE - 1, 1.0)
        ok = np.ones(len(starts), bool)
        for lo, hi in zones: ok &= ~((starts + 1 > lo) & (starts < hi))
        nc += [(f, float(s), 0) for s in starts[ok]]
    want = CAND_X * max(n_seiz_pre, 1)
    if len(nc) > want: nc = [nc[i] for i in rng.choice(len(nc), want, replace=False)]
    allc = [c for c in cand if get(c[0]) is not None] + nc
    Xr, Xp, ys, fl, t0s = [], [], [], [], []
    for f, t, y in allc:
        g = get(f)
        i = int(round(t * FS))
        if i + FS > g[0].shape[1]: continue
        Xr.append(g[0][:, i:i + FS]); Xp.append(g[1][:, i:i + FS]); ys.append(y); fl.append(f); t0s.append(t)
    cache.clear()
    Xr = np.stack(Xr).astype(np.float32); Xp = np.stack(Xp).astype(np.float32); y = np.array(ys)
    bad = artefact(Xr); keep = ~bad
    F = window_features(Xp, FS)
    # --- patient-wise ambiguity filtering on per-patient robust-z features
    med = np.median(F[keep], 0); mad = np.median(np.abs(F[keep] - med), 0) * 1.4826 + 1e-6
    Z = (F - med) / mad; Z = np.clip(Z, -10, 10)
    protos = {c: np.median(Z[keep & (y == c)], 0) for c in (0, 1) if (keep & (y == c)).sum() > 0}
    d_own = np.where(y == 1, np.linalg.norm(Z - protos[1], axis=1), np.linalg.norm(Z - protos[0], axis=1))
    d_opp = np.where(y == 1, np.linalg.norm(Z - protos[0], axis=1), np.linalg.norm(Z - protos[1], axis=1))
    amb = d_own >= d_opp
    out = np.zeros(len(y), bool)
    for c in (0, 1):
        m = keep & (y == c); thr = np.median(d_own[m]) + 3.5 * (np.median(np.abs(d_own[m] - np.median(d_own[m]))) * 1.4826)
        out |= m & (d_own > thr)
    good = keep & ~amb & ~out
    score = d_opp - d_own
    sel_f = np.zeros(len(y), bool); sel_r = np.zeros(len(y), bool)
    n_f = min((good & (y == 1)).sum(), (good & (y == 0)).sum())
    for c in (0, 1):
        idx = np.where(good & (y == c))[0]; sel_f[idx[np.argsort(-score[idx])[:n_f]]] = True
    n_r = min((keep & (y == 1)).sum(), (keep & (y == 0)).sum())
    for c in (0, 1):
        idx = np.where(keep & (y == c))[0]; sel_r[rng.choice(idx, n_r, replace=False)] = True
    meta[p].update(seiz_after_artefact=int((keep & (y == 1)).sum()), normal_after_artefact=int((keep & (y == 0)).sum()),
                   seiz_after_ambiguity=int((good & (y == 1)).sum()), normal_after_ambiguity=int((good & (y == 0)).sum()),
                   n_balanced_filt=int(n_f), n_balanced_rand=int(n_r))
    print(p, meta[p], f"{time.time() - t_all:.0f}s", flush=True)
    s = sel_f | sel_r
    rows.append(dict(X=Xp[s].astype(np.float16), F=F[s], y=y[s], pat=np.array([p] * s.sum()), fname=np.array(fl)[s], t0=np.array(t0s)[s],
                     sel_filt=sel_f[s], sel_rand=sel_r[s]))
cat = lambda k: np.concatenate([r[k] for r in rows])
np.savez_compressed(OUT / "matched_windows.npz", **{k: cat(k) for k in rows[0]})
json.dump(meta, open(OUT / "matched_counts.json", "w"), indent=1)
print("total balanced windows (filtered set):", sum(m["n_balanced_filt"] * 2 for m in meta.values()), "| random set:", sum(m["n_balanced_rand"] * 2 for m in meta.values()))
