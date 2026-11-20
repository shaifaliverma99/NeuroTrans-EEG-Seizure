"""Black-and-white flow / architecture diagrams, drawn from the real pipeline and model code (no colours).
   python make_figures.py   ->  docs/figures/{fig_pipeline,fig_architecture,fig_lopo}.{pdf,png}"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path("docs/figures"); OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42})


def box(ax, x, y, w, h, text, fs=8.5, lw=1.2, dashed=False, fill="white", bold=False):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06", fc=fill, ec="black", lw=lw,
                       ls="--" if dashed else "-")
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal",
            wrap=True, linespacing=1.25)


def arrow(ax, x1, y1, x2, y2, text=None, dashed=False, fs=7.5, off=(0, 0.08)):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color="black", lw=1.1, ls="--" if dashed else "-", shrinkA=0, shrinkB=0))
    if text:
        ax.text((x1 + x2) / 2 + off[0], (y1 + y2) / 2 + off[1], text, ha="center", va="bottom", fontsize=fs)


def fresh(w, h):
    fig, ax = plt.subplots(figsize=(w, h)); ax.set_xlim(0, w); ax.set_ylim(0, h); ax.axis("off")
    return fig, ax


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ------------------------------------------------------------------ Fig 1: end-to-end pipeline
def fig_pipeline():
    steps = [
        ("CHB-MIT EDF files + summary files with seizure times\n5 patients, 175 files, 173 h, 27 seizures", False),
        ("Read the 18 bipolar channels common to all files\nresample to 256 Hz", False),
        ("Band-pass 0.5-40 Hz (zero-phase Butterworth)\nper-recording robust normalisation (median / IQR), clip at 20", False),
        ("Cut into 4 s windows (18 x 1024), no overlap\nseizure label if >= 2 s overlap; edge windows ignored", False),
        ("Window cache (float16, memory-mapped)\n+ 163 hand-made features per window", False),
        ("Leave-one-patient-out folds\n1 test patient | 1 validation patient | others train\nsame-person rule: chb01 and chb21 never train/validate for each other\n(built in; not triggered here, chb21 is not among the 5 patients)", True),
        ("Train on the training patients only\nall seizure windows + 4x random clean windows per epoch\nfocal loss, AdamW, early stopping on validation AUPRC", False),
        ("Choose the decision threshold on the validation patient only", False),
        ("Test patient used once: smoothing, minimum length, collar", False),
        ("Report: AUROC, AUPRC (with prevalence), sensitivity, event sensitivity,\nfalse alarms per hour; SzCORE event scoring (per day)\nmean and std over patients; 3 seeds", True),
    ]
    heights = [0.75 if t.count("\n") < 2 else (0.95 if t.count("\n") < 3 else 1.2) for t, _ in steps]
    gap, W = 0.32, 7.0
    H = sum(heights) + gap * (len(steps) - 1) + 1.0
    fig, ax = fresh(W + 0.6, H)
    ax.text(0.3, H - 0.1, "Fig. 1  Data and evaluation pipeline", fontsize=10, fontweight="bold", va="top")
    y = H - 0.65
    prev_bottom = None
    for (t, bold), h in zip(steps, heights):
        box(ax, 0.3, y - h, W, h, t, bold=bold, fs=8.3)
        if prev_bottom is not None:
            arrow(ax, 0.3 + W / 2, prev_bottom, 0.3 + W / 2, y)
        prev_bottom = y - h
        y -= h + gap
    save(fig, "fig_pipeline")


# ------------------------------------------------------------------ Fig 2: NeuroTrans-Net
def fig_architecture():
    W, H = 10.4, 10.6
    fig, ax = fresh(W, H)
    ax.text(0.1, H - 0.05, "Fig. 2  NeuroTrans-Net: one 4 s window (18 channels x 1024 samples)", fontsize=10, fontweight="bold", va="top")
    box(ax, 3.9, 9.35, 2.3, 0.6, "EEG window x\n[18 x 1024]", bold=True)
    box(ax, 8.1, 9.35, 2.1, 0.6, "163 hand-made\nfeatures f")
    cols, cw = [0.1, 2.7, 5.3, 7.9], 2.4
    heads = ["Expert 1\nspatio-temporal", "Expert 2\nSTFT image", "Expert 3\nwavelet image", "Expert 4\nfeatures"]
    for c, t in zip(cols, heads):
        box(ax, c, 8.35, cw, 0.65, t, bold=True, lw=1.6, fs=8)
    for c in cols[:3]:
        arrow(ax, 5.05, 9.35, c + cw / 2, 9.0)
    arrow(ax, 9.15, 9.35, cols[3] + cw / 2, 9.0)
    # expert 1 stack
    e1 = ["Cross-channel attention\n(electrode gate g, context)", "x multiplied by g", "Inception bank\ndilations 1, 2, 4, 8, 16",
          "64 tokens + position\n+ spatial context", "2 Conformer blocks", "Attention pooling"]
    y = 8.35; bottoms = {}
    for i, t in enumerate(e1):
        h, g = 0.5, 0.22
        box(ax, cols[0] + 0.05, y - g - h, cw - 0.1, h, t, fs=7.2)
        arrow(ax, cols[0] + cw / 2, y, cols[0] + cw / 2, y - g)
        y = y - g - h
    bottoms[0] = y
    # experts 2 and 3
    for k in (1, 2):
        c = cols[k]
        front = "STFT (128 points, hop 16)\n0.5-45 Hz, each electrode" if k == 1 else "Morlet wavelets, 24 scales\n2-45 Hz, each electrode"
        box(ax, c + 0.05, 7.5, cw - 0.1, 0.55, front, fs=7.4)
        box(ax, c + 0.05, 6.5, cw - 0.1, 0.6, "2-D CNN\n3 conv blocks + pooling", fs=7.4)
        arrow(ax, c + cw / 2, 8.35, c + cw / 2, 8.05); arrow(ax, c + cw / 2, 7.5, c + cw / 2, 7.1)
        bottoms[k] = 6.5
    box(ax, cols[3] + 0.05, 7.5, cw - 0.1, 0.55, "LayerNorm + 2-layer MLP", fs=7.4)
    arrow(ax, cols[3] + cw / 2, 8.35, cols[3] + cw / 2, 8.05)
    bottoms[3] = 7.5
    # embeddings
    ey = 2.95
    for k, c in enumerate(cols):
        box(ax, c + 0.4, ey, cw - 0.8, 0.45, f"embedding e{k + 1} (128)", fs=7.4)
        arrow(ax, c + cw / 2, bottoms[k], c + cw / 2, ey + 0.45)
    # gate
    gx, gw = 1.3, 7.8
    box(ax, gx, 1.55, gw, 0.95,
        "Confidence-gated fusion\neach embedding has a small side classifier; confidence c_i = |2 p_i - 1| (no gradient)\n"
        "weights a = softmax( MLP([e1..e4, c1..c4]) );  fused h = sum of a_i * e_i", bold=False, fs=7.6, lw=1.6)
    for k, c in enumerate(cols):
        arrow(ax, c + cw / 2, ey, gx + gw * (k + 0.5) / 4, 2.5)
    box(ax, 0.8, 0.2, 3.9, 0.8, "Classifier head\nseizure probability for the window", bold=True, fs=8)
    box(ax, 5.5, 0.2, 4.1, 0.8, "Gradient reversal -> patient classifier\n(training patients only, training time only)", dashed=True, fs=8)
    arrow(ax, gx + gw * 0.35, 1.55, 2.75, 1.0)
    arrow(ax, gx + gw * 0.7, 1.55, 7.55, 1.0, dashed=True)
    save(fig, "fig_architecture")


# ------------------------------------------------------------------ Fig 3: LOPO folds from a real run
def fig_lopo(fold_dir="/workspace/Shaifali/runs/results/lopo/neurotrans/seed0"):
    import json
    folds = {}
    for f in sorted(Path(fold_dir).glob("*/fold.json")):
        r = json.loads(f.read_text()); folds[r["fold"]] = r["info"]
    pats = sorted({p for i in folds.values() for k in ("train", "val", "test") for p in i[k]})
    n = len(pats)
    fig, ax = fresh(1.4 + 1.25 * len(folds) + 0.6, 1.3 + 0.55 * n)
    ax.text(0.1, 1.3 + 0.55 * n - 0.05, "Fig. 3  Leave-one-patient-out folds (seed 0)", fontsize=10, fontweight="bold", va="top")
    top = 0.55 * n + 0.2
    for j, fold in enumerate(folds):
        ax.text(1.4 + 1.25 * j + 0.55, top + 0.15, f"fold {j + 1}", ha="center", fontsize=8, fontweight="bold")
    for i, p in enumerate(pats):
        ax.text(1.25, top - 0.55 * i - 0.27, p, ha="right", va="center", fontsize=8.5)
        for j, fold in enumerate(folds):
            info = folds[fold]
            role = "TEST" if p in info["test"] else ("VAL" if p in info["val"] else "train")
            fc, tc = {"TEST": ("black", "white"), "VAL": ("0.75", "black"), "train": ("white", "black")}[role]
            ax.add_patch(plt.Rectangle((1.4 + 1.25 * j, top - 0.55 * i - 0.5), 1.1, 0.45, fc=fc, ec="black", lw=1.0))
            ax.text(1.4 + 1.25 * j + 0.55, top - 0.55 * i - 0.275, role, ha="center", va="center", color=tc, fontsize=8)
    ax.text(0.1, 0.1, "black = test patient (used once)   grey = validation patient (early stopping + threshold)   white = training patients",
            fontsize=7.5)
    save(fig, "fig_lopo")


if __name__ == "__main__":
    fig_pipeline(); fig_architecture(); fig_lopo()
    print("written", sorted(p.name for p in OUT.iterdir()))
