"""Strict pixel-level overlap: 48x48 grayscale thumbnails, zero-mean normalised, Pearson correlation.
Reports the best match per query image and the score distribution, so a threshold is justified, not assumed.
Usage: python -I overlap_check.py DATA_DIR
"""
import glob, io, sys
import numpy as np, pyarrow.parquet as pq
from PIL import Image

def thumbs(pat, extra=None):
    V, ids = [], []
    for f in sorted(glob.glob(pat)):
        cols = ["image"] + ([extra] if extra else [])
        for r in pq.read_table(f, columns=cols).to_pylist():
            im = Image.open(io.BytesIO(r["image"]["bytes"])).convert("L")
            im.draft("L", (400, 300))
            v = np.asarray(im.resize((48, 48), Image.BILINEAR), np.float32).ravel()
            V.append((v - v.mean()) / (v.std() + 1e-6)); ids.append(r[extra] if extra else len(ids))
    return np.stack(V), ids

d = sys.argv[1]
L, lid = thumbs(f"{d}/idrid_lesions/*.parquet", "image_id")
G, _ = thumbs(f"{d}/idrid_grading/*.parquet")
A, _ = thumbs(f"{d}/aptos_hf/*.parquet")
def best(Q, R, self_=False):
    C = Q @ R.T / Q.shape[1]
    if self_: np.fill_diagonal(C, -1)
    return C.max(1)
b = best(L, G)
print("lesion-set -> grading best corr: min %.3f median %.3f max %.3f; >0.99: %d, >0.95: %d of %d" % (b.min(), np.median(b), b.max(), (b>.99).sum(), (b>.95).sum(), len(b)))
bg = best(G, G, True)
print("grading -> grading (excluding self) >0.99: %d, >0.95: %d (reference for 'what a near-copy scores')" % ((bg>.99).sum(), (bg>.95).sum()))
ba = best(G[:200], A)
print("grading[:200] -> APTOS best corr: max %.3f, >0.95: %d" % (ba.max(), (ba>.95).sum()))
print("top lesion matches:", sorted(zip(np.round(b,3).tolist(), lid), reverse=True)[:5])
