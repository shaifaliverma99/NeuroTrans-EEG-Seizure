"""CHB-MIT specific I/O: summary-file parsing, channel selection, EDF reading, preprocessing."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

# 18 bipolar channels present in every CHB-MIT recording (standard double-banana montage).
COMMON_CHANNELS = [
    "FP1-F7", "F7-T7", "T7-P7", "P7-O1",
    "FP1-F3", "F3-C3", "C3-P3", "P3-O1",
    "FP2-F4", "F4-C4", "C4-P4", "P4-O2",
    "FP2-F8", "F8-T8", "T8-P8", "P8-O2",
    "FZ-CZ", "CZ-PZ",
]


class MissingChannelError(RuntimeError):
    pass


def parse_summary(path: str | Path) -> dict[str, list[tuple[float, float]]]:
    """Parse a CHB-MIT ``chbXX-summary.txt``.

    Returns {file_name_without_extension: [(onset_s, offset_s), ...]} for *every* file
    listed in the summary (empty list = seizure-free file).  Handles both the
    ``Seizure Start Time:`` (chb01) and ``Seizure 1 Start Time:`` (chb02+) layouts.
    """
    text = Path(path).read_text(errors="ignore")
    blocks = re.split(r"(?im)^\s*File Name:\s*", text)
    out: dict[str, list[tuple[float, float]]] = {}
    for b in blocks[1:]:
        fname = b.splitlines()[0].strip()
        stem = fname[:-4] if fname.lower().endswith(".edf") else fname
        starts = [float(s) for s in re.findall(r"Seizure\s*\d*\s*Start Time:\s*(\d+)", b, flags=re.I)]
        ends = [float(s) for s in re.findall(r"Seizure\s*\d*\s*End Time:\s*(\d+)", b, flags=re.I)]
        out[stem] = list(zip(starts, ends[: len(starts)]))
    return out


def resolve_data_dir(path: str | Path) -> Path:
    """Find the folder that directly contains chb01/, chb02/, ... (handles e.g. Drive/chb-mit-scalp-eeg-database-1.0.0/)."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"data_dir does not exist: {p}")
    level = [p]
    for _ in range(3):
        for c in level:
            if any(d.is_dir() and re.fullmatch(r"chb\d{2}", d.name) for d in c.iterdir()):
                return c
        level = [d for c in level for d in c.iterdir() if d.is_dir()]
    raise FileNotFoundError(f"no chbXX folders found under {p} (looked 3 levels deep)")


def list_patients(data_dir: str | Path) -> list[str]:
    d = Path(data_dir)
    return sorted(p.name for p in d.iterdir() if p.is_dir() and re.fullmatch(r"chb\d{2}", p.name))


def _resolve_channels(ch_names: list[str], wanted: list[str]) -> list[int]:
    up = [n.upper().strip() for n in ch_names]
    idx = []
    for w in wanted:
        found = None
        for cand in (w, w + "-0"):          # CHB-MIT has files where T8-P8 is stored as T8-P8-0 / T8-P8-1
            if cand in up:
                found = up.index(cand)
                break
        if found is None:
            raise MissingChannelError(f"channel {w} not found in {ch_names}")
        idx.append(found)
    return idx


def load_edf(path: str | Path, channels: list[str] = COMMON_CHANNELS) -> tuple[np.ndarray, float]:
    """Read selected channels of an EDF file. Returns (data [C, T] in microvolts, fs)."""
    import mne

    raw = mne.io.read_raw_edf(str(path), preload=True, verbose="ERROR")
    idx = _resolve_channels(raw.ch_names, channels)
    data = raw.get_data(picks=idx).astype(np.float64) * 1e6   # V -> uV
    return data, float(raw.info["sfreq"])


def preprocess(data: np.ndarray, fs: float, fs_target: int, band, normalize: str, clip: float) -> np.ndarray:
    """Resample -> band-pass -> label-free per-recording normalisation -> clip. Returns float32 [C, T]."""
    if abs(fs - fs_target) > 1e-6:
        from math import gcd
        up, down = int(fs_target), int(round(fs))
        g = gcd(up, down)
        data = resample_poly(data, up // g, down // g, axis=1)
    if band is not None:
        sos = butter(4, band, btype="bandpass", fs=fs_target, output="sos")
        data = sosfiltfilt(sos, data, axis=1)
    if normalize == "robust_file":      # median / IQR : insensitive to the (rare) seizure segments
        med = np.median(data, axis=1, keepdims=True)
        iqr = np.subtract(*np.percentile(data, [75, 25], axis=1))[:, None] / 1.349
        data = (data - med) / np.maximum(iqr, 1e-2)
    elif normalize == "zscore_file":
        data = (data - data.mean(1, keepdims=True)) / np.maximum(data.std(1, keepdims=True), 1e-2)
    elif normalize not in ("none", None):
        raise ValueError(f"unknown normalize={normalize}")
    if clip:
        data = np.clip(data, -clip, clip)
    return data.astype(np.float32)


def make_windows(data: np.ndarray, fs: int, win_sec: float, stride_sec: float) -> tuple[np.ndarray, np.ndarray]:
    """Slice [C, T] into windows [N, C, W]; returns (windows, start_times_in_s)."""
    W, S = int(round(win_sec * fs)), int(round(stride_sec * fs))
    if data.shape[1] < W:
        return np.zeros((0, data.shape[0], W), np.float32), np.zeros(0, np.float32)
    view = np.lib.stride_tricks.sliding_window_view(data, W, axis=1)[:, ::S]      # [C, N, W]
    wins = np.ascontiguousarray(view.transpose(1, 0, 2))
    t0 = (np.arange(wins.shape[0]) * S / fs).astype(np.float32)
    return wins, t0


def label_windows(t0: np.ndarray, win_sec: float, seizures, min_overlap: float):
    """Window labels: 1 = seizure (>= min_overlap seconds inside a seizure), 0 = clean, -1 = ambiguous edge.

    Also returns the index of the overlapping seizure (-1 if none).
    """
    y = np.zeros(len(t0), np.int8)
    sz = -np.ones(len(t0), np.int16)
    min_overlap = min(min_overlap, 0.5 * win_sec)
    for k, (a, b) in enumerate(seizures):
        ov = np.clip(np.minimum(t0 + win_sec, b) - np.maximum(t0, a), 0, None)
        y[(ov >= min_overlap)] = 1
        amb = (ov > 0) & (ov < min_overlap) & (y != 1)
        y[amb] = -1
        sz[ov > 0] = k
    return y, sz
