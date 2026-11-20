"""Window store (memory-mapped) + torch Dataset + epoch-resampling sampler."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler


class WindowStore:
    """All cached windows of the requested patients, concatenated in file order (time-ordered within a file)."""

    def __init__(self, cache_dir: str | Path, patients=None, feat_norm: str = "patient"):
        cache_dir = Path(cache_dir)
        man = json.loads((cache_dir / "manifest.json").read_text())
        recs = [r for r in man["files"] if patients is None or r["patient"] in patients]
        if not recs:
            raise RuntimeError("no cached files for the requested patients")
        self.records = recs
        self.channels = man["channels"]
        self.fs, self.window_sec, self.stride_sec = man["fs"], man["window_sec"], man["stride_sec"]
        self.patients = sorted({r["patient"] for r in recs})
        pid = {p: i for i, p in enumerate(self.patients)}

        self.x, ys, szs, t0s, fs_, pat, fidx, widx = [], [], [], [], [], [], [], []
        self.file_slices = []
        pos = 0
        for fi, r in enumerate(recs):
            m = np.load(cache_dir / r["meta"])
            self.x.append(np.load(cache_dir / r["x"], mmap_mode="r"))
            n = len(m["y"])
            ys.append(m["y"]); szs.append(m["sz"]); t0s.append(m["t0"]); fs_.append(m["feats"])
            pat.append(np.full(n, pid[r["patient"]], np.int16)); fidx.append(np.full(n, fi, np.int32))
            widx.append(np.arange(n, dtype=np.int32))
            self.file_slices.append((pos, pos + n)); pos += n
        self.y = np.concatenate(ys).astype(np.int8)
        self.sz = np.concatenate(szs)
        self.t0 = np.concatenate(t0s)
        self.pat = np.concatenate(pat)
        self.file_idx = np.concatenate(fidx)
        self.win_idx = np.concatenate(widx)
        feats = np.concatenate(fs_).astype(np.float32)
        self.feats = self._normalise(feats, feat_norm)
        self.n_features = self.feats.shape[1]
        self.n_channels = len(self.channels)

    def _normalise(self, feats, mode):
        if mode == "none":
            return feats
        out = feats.copy()
        if mode == "patient":          # label-free, per-subject standardisation (domain alignment)
            for p in range(len(self.patients)):
                m = (self.pat == p) & (self.y >= 0)
                mu, sd = feats[m].mean(0), feats[m].std(0) + 1e-6
                sel = self.pat == p
                out[sel] = (feats[sel] - mu) / sd
        elif mode == "global":
            m = self.y >= 0
            out = (feats - feats[m].mean(0)) / (feats[m].std(0) + 1e-6)
        else:
            raise ValueError(mode)
        return np.clip(out, -8, 8).astype(np.float32)

    # ----- helpers -----
    def idx_of_patients(self, patients, labelled_only=False):
        ids = [self.patients.index(p) for p in patients if p in self.patients]
        m = np.isin(self.pat, ids)
        if labelled_only:
            m &= self.y >= 0
        return np.where(m)[0]

    def idx_of_files(self, file_ids, labelled_only=False):
        m = np.isin(self.file_idx, list(file_ids))
        if labelled_only:
            m &= self.y >= 0
        return np.where(m)[0]

    def patient_has_seizure(self, p):
        return bool(((self.pat == self.patients.index(p)) & (self.y == 1)).any())


class EEGDataset(Dataset):
    def __init__(self, store: WindowStore, indices, domain_of=None, augment=False):
        self.s, self.idx, self.augment = store, np.asarray(indices), augment
        self.domain_of = domain_of            # dict: global-key -> domain id, or None
        if domain_of is not None:
            key = store.pat if domain_of["key"] == "patient" else store.file_idx
            self.dom = np.array([domain_of["map"].get(int(key[i]), -1) for i in self.idx], np.int64)
        else:
            self.dom = -np.ones(len(self.idx), np.int64)

    def __len__(self):
        return len(self.idx)

    @property
    def labels(self):
        return self.s.y[self.idx]

    def __getitem__(self, k):
        i = self.idx[k]
        x = np.asarray(self.s.x[self.s.file_idx[i]][self.s.win_idx[i]], dtype=np.float32)
        f = self.s.feats[i]
        if self.augment:
            rng = np.random
            x = x * rng.uniform(0.8, 1.25)
            if rng.rand() < 0.5:
                x = -x
            x = x + rng.randn(*x.shape).astype(np.float32) * rng.uniform(0.0, 0.1)
            drop = rng.rand(x.shape[0]) < 0.08                     # electrode drop-out
            x = x * (~drop)[:, None]
        return (torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(f),
                torch.tensor(max(int(self.s.y[i]), 0), dtype=torch.float32), torch.tensor(self.dom[k]))


class BalancedEpochSampler(Sampler):
    """Each epoch: all positives + `neg_ratio` x random negatives (fresh draw every epoch)."""

    def __init__(self, labels: np.ndarray, neg_ratio: float, seed: int = 0):
        self.pos = np.where(labels == 1)[0]
        self.neg = np.where(labels == 0)[0]
        self.ratio, self.seed, self.epoch = neg_ratio, seed, 0
        self.n = len(self.pos) + min(len(self.neg), int(neg_ratio * len(self.pos)))

    def set_epoch(self, e):
        self.epoch = e

    def __len__(self):
        return self.n

    def __iter__(self):
        rng = np.random.default_rng(self.seed * 10_007 + self.epoch)
        k = min(len(self.neg), int(self.ratio * len(self.pos)))
        idx = np.concatenate([self.pos, rng.choice(self.neg, k, replace=False)])
        rng.shuffle(idx)
        return iter(idx.tolist())
