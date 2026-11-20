"""Generate a tiny CHB-MIT-*formatted* dataset (EDF + chbXX-summary.txt) to smoke-test the whole pipeline.
The signals are synthetic (1/f noise + rhythmic seizure bursts) -> results on it are meaningless; it only
proves that parsing, caching, training and evaluation run end-to-end on your machine."""
from __future__ import annotations

from pathlib import Path

import numpy as np

CH23 = ["FP1-F7", "F7-T7", "T7-P7", "P7-O1", "FP1-F3", "F3-C3", "C3-P3", "P3-O1", "FP2-F4", "F4-C4", "C4-P4", "P4-O2",
        "FP2-F8", "F8-T8", "T8-P8-0", "P8-O2", "FZ-CZ", "CZ-PZ", "P7-T7", "T7-FT9", "FT9-FT10", "FT10-T8", "T8-P8-1"]


def _pink(rng, n_ch, n, fs):
    w = rng.standard_normal((n_ch, n))
    f = np.fft.rfftfreq(n, 1 / fs); f[0] = f[1]
    return np.fft.irfft(np.fft.rfft(w, axis=1) / np.sqrt(f), n=n, axis=1)


def make_synthetic_chbmit(root, n_patients=5, files_per_patient=4, seconds=240, fs=256, seed=0):
    import pyedflib
    from pyedflib import highlevel

    rng = np.random.default_rng(seed)
    root = Path(root); root.mkdir(parents=True, exist_ok=True)
    for pi in range(1, n_patients + 1):
        pid = f"chb{pi:02d}"
        pdir = root / pid; pdir.mkdir(exist_ok=True)
        f0 = rng.uniform(3, 9)                                   # patient specific seizure rhythm
        chans = rng.choice(18, 6, replace=False)                 # patient specific focus
        lines = [f"Data Sampling Rate: {fs} Hz", "*************************", ""]
        for fi in range(1, files_per_patient + 1):
            stem = f"{pid}_{fi:02d}"
            n = seconds * fs
            sig = _pink(rng, 23, n, fs) * 12
            sz = []
            if fi in (2, 3, 4) and fi <= files_per_patient:      # three files with a seizure
                dur = int(min(rng.integers(20, 45), seconds // 3)); on = int(rng.integers(10, max(11, seconds - dur - 10)))
                t = np.arange(dur * fs) / fs
                env = np.minimum(1, t / 5) * np.minimum(1, (dur - t) / 5)
                burst = np.sin(2 * np.pi * f0 * t) + 0.5 * np.sin(2 * np.pi * 2 * f0 * t + 1)
                for c in range(23):
                    gain = 6.0 if c in chans else 1.5
                    sig[c, on * fs : on * fs + dur * fs] += gain * 25 * env * burst + rng.standard_normal(dur * fs) * 4
                sz = [(on, on + dur)]
            sig = np.clip(sig, -400, 400)
            hdr = highlevel.make_signal_headers(CH23, sample_frequency=fs, physical_min=-500, physical_max=500, dimension="uV")
            highlevel.write_edf(str(pdir / f"{stem}.edf"), sig, hdr, header=highlevel.make_header(patientcode=pid))
            lines += [f"File Name: {stem}.edf", "File Start Time: 10:00:00", "File End Time: 10:04:00",
                      f"Number of Seizures in File: {len(sz)}"]
            for k, (a, b) in enumerate(sz, 1):
                tag = "Seizure" if pi == 1 else f"Seizure {k}"          # exercise both summary layouts
                lines += [f"{tag} Start Time: {a} seconds", f"{tag} End Time: {b} seconds"]
            lines.append("")
        (pdir / f"{pid}-summary.txt").write_text("\n".join(lines))
    return root
