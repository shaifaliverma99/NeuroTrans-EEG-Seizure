"""Hand-crafted window features (extends the original repo: band power, line length, synchronisation)
with Hjorth parameters and spectral entropy.  Fully vectorised."""
from __future__ import annotations

import numpy as np

BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 40)}


def n_features(n_channels: int) -> int:
    # 5 band powers + spectral entropy + line length + 2 Hjorth = 9 per channel, + global synchronisation
    return 9 * n_channels + 1


def window_features(x: np.ndarray, fs: int, chunk: int = 512) -> np.ndarray:
    """x: [N, C, T] float32 -> [N, 9*C+1] float32."""
    out = [_feat_chunk(x[i : i + chunk].astype(np.float32), fs) for i in range(0, len(x), chunk)]
    return np.concatenate(out, 0) if out else np.zeros((0, n_features(x.shape[1])), np.float32)


def _feat_chunk(x: np.ndarray, fs: int) -> np.ndarray:
    N, C, T = x.shape
    win = np.hanning(T).astype(np.float32)
    spec = np.fft.rfft(x * win, axis=-1)
    psd = (np.abs(spec) ** 2) / (fs * (win ** 2).sum())
    freqs = np.fft.rfftfreq(T, 1.0 / fs)

    feats = []
    for lo, hi in BANDS.values():                                      # 1) log band power  (N, C) x 5
        m = (freqs >= lo) & (freqs < hi)
        feats.append(np.log(psd[..., m].mean(-1) + 1e-10))
    m = (freqs >= 0.5) & (freqs <= 40)                                  # 2) spectral entropy
    p = psd[..., m]
    p = p / (p.sum(-1, keepdims=True) + 1e-12)
    feats.append(-(p * np.log(p + 1e-12)).sum(-1) / np.log(p.shape[-1]))
    d1 = np.diff(x, axis=-1)
    feats.append(np.log(np.abs(d1).sum(-1) + 1e-6))                     # 3) line length
    d2 = np.diff(d1, axis=-1)
    v0, v1, v2 = x.var(-1) + 1e-8, d1.var(-1) + 1e-8, d2.var(-1) + 1e-8
    mob = np.sqrt(v1 / v0)                                              # 4) Hjorth mobility / complexity
    comp = np.sqrt(v2 / v1) / mob
    feats += [mob, comp]
    per_chan = np.concatenate(feats, axis=1)                            # (N, 9C)

    xz = (x - x.mean(-1, keepdims=True)) / (x.std(-1, keepdims=True) + 1e-6)   # 5) mean |corr| over channel pairs
    corr = np.einsum("nct,ndt->ncd", xz, xz) / T
    iu = np.triu_indices(C, k=1)
    sync = np.abs(corr[:, iu[0], iu[1]]).mean(-1, keepdims=True)
    out = np.concatenate([per_chan, sync], axis=1)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
