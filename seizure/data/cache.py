"""Build (and reuse) a window cache from raw CHB-MIT EDF files.

Per EDF file we store   <cache>/<hash>/<patient>/<stem>_x.npy   float16 windows [N, C, W]  (memory-mapped later)
                        <cache>/<hash>/<patient>/<stem>_meta.npz  y, seizure id, t0, hand-crafted features
plus a manifest.json listing every file.  The hash encodes all preprocessing options, so changing
window size / filter etc. automatically creates a fresh cache.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

from .chbmit import (COMMON_CHANNELS, MissingChannelError, label_windows, list_patients, load_edf,
                     make_windows, parse_summary, preprocess, resolve_data_dir)
from .features import window_features


def cache_key(cfg) -> str:
    d = cfg.data
    blob = json.dumps(
        dict(fs=d.fs, w=d.window_sec, s=d.stride_sec, bp=list(d.bandpass) if d.bandpass else None, n=d.normalize,
             c=d.clip, mo=d.min_overlap_sec, ch=COMMON_CHANNELS, v=2),
        sort_keys=True,
    )
    return hashlib.md5(blob.encode()).hexdigest()[:10]


def cache_root(cfg) -> Path:
    return Path(cfg.data.cache_dir) / cache_key(cfg)


def _select_files(summary: dict, patient_dir: Path, n_neg: int):
    """All seizure files + evenly spaced seizure-free files (only those that exist on disk)."""
    exists = {s: (patient_dir / f"{s}.edf").exists() for s in summary}
    sz = [s for s, v in summary.items() if v and exists[s]]
    clean = sorted(s for s, v in summary.items() if not v and exists[s])
    if n_neg is not None and n_neg >= 0 and len(clean) > n_neg:
        pick = np.unique(np.linspace(0, len(clean) - 1, n_neg).round().astype(int)) if n_neg > 0 else []
        clean = [clean[i] for i in pick]
    missing = [s for s, v in summary.items() if v and not exists[s]]
    return sorted(sz), clean, missing


def _process_one(cfg, patient: str, stem: str, seizures, out_dir: Path):
    xp, mp = out_dir / f"{stem}_x.npy", out_dir / f"{stem}_meta.npz"
    d = cfg.data
    rec = dict(patient=patient, file=stem, x=f"{patient}/{stem}_x.npy", meta=f"{patient}/{stem}_meta.npz",
               seizures=[list(map(float, s)) for s in seizures])
    if xp.exists() and mp.exists():
        n = int(np.load(mp)["y"].shape[0])
        rec["n_windows"] = n
        return rec, None
    try:
        data, fs = load_edf(Path(d.data_dir) / patient / f"{stem}.edf")
    except MissingChannelError as e:
        return None, f"{stem}: skipped ({e})"
    except Exception as e:  # corrupt / unreadable file
        return None, f"{stem}: skipped ({type(e).__name__}: {e})"
    data = preprocess(data, fs, int(d.fs), d.bandpass, d.normalize, d.clip)
    wins, t0 = make_windows(data, int(d.fs), d.window_sec, d.stride_sec)
    if len(wins) == 0:
        return None, f"{stem}: skipped (too short)"
    y, sz = label_windows(t0, d.window_sec, seizures, d.min_overlap_sec)
    feats = window_features(wins, int(d.fs))
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(xp, wins.astype(np.float16))
    np.savez(mp, y=y, sz=sz, t0=t0, feats=feats)
    rec["n_windows"] = int(len(y))
    return rec, None


def build_cache(cfg, patients=None, verbose: bool = True) -> Path:
    """Create the cache (idempotent / resumable). Returns the cache directory."""
    root = cache_root(cfg)
    root.mkdir(parents=True, exist_ok=True)
    data_dir = resolve_data_dir(cfg.data.data_dir)
    cfg.data.data_dir = str(data_dir)
    avail = list_patients(data_dir)
    want = patients if patients not in (None, "all") else cfg.data.patients
    patients = avail if want in (None, "all") else [p for p in want if p in avail]
    if not patients:
        raise RuntimeError(f"No chbXX folders found in {data_dir}")

    jobs, missing_all = [], []
    for p in patients:
        pdir = data_dir / p
        summ_path = pdir / f"{p}-summary.txt"
        if not summ_path.exists():
            print(f"[warn] {p}: no summary file, skipping patient")
            continue
        summary = parse_summary(summ_path)
        sz, clean, missing = _select_files(summary, pdir, cfg.data.neg_files_per_patient)
        missing_all += [f"{p}/{m}" for m in missing]
        for stem in sz + clean:
            jobs.append((p, stem, summary[stem]))
    if verbose:
        print(f"Preprocessing {len(jobs)} EDF files from {len(patients)} patients -> {root}")
        if missing_all:
            print(f"[warn] {len(missing_all)} seizure files listed in summaries but not on disk: {missing_all[:8]}...")

    def run(p, stem, seiz):
        return _process_one(cfg, p, stem, seiz, root / p)

    results = Parallel(n_jobs=int(cfg.data.n_jobs), verbose=10 if verbose else 0)(delayed(run)(*j) for j in jobs)
    files, skipped = [], []
    for rec, err in results:
        if rec is not None:
            files.append(rec)
        else:
            skipped.append(err)
    for s in skipped:
        print("[warn]", s)
    manifest = dict(key=cache_key(cfg), channels=COMMON_CHANNELS, fs=int(cfg.data.fs), window_sec=cfg.data.window_sec,
                    stride_sec=cfg.data.stride_sec, files=files)
    (root / "manifest.json").write_text(json.dumps(manifest, indent=1))
    n_sz = sum(len(f["seizures"]) for f in files)
    if verbose:
        print(f"Cache ready: {len(files)} files, {sum(f['n_windows'] for f in files)} windows, {n_sz} seizures")
    return root
