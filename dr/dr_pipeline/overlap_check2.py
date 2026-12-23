"""Fine overlap test. For each lesion-set image: candidates = top-5 grading images by 48x48 correlation;
then mean absolute difference (0-255 gray) at 429x285 (1/10 res). Re-encodes of one photo give MAD ~ <3; different eyes >> 10.
Also computes the same statistic for distinct grading images as a negative control.
Usage: python -I overlap_check2.py DATA_DIR
"""
import glob, io, sys
import numpy as np, pyarrow.parquet as pq
from PIL import Image
d = sys.argv[1]
def load(pat, extra=None):
    S, T, ids = [], [], []
    for f in sorted(glob.glob(pat)):
        cols = ["image"] + ([extra] if extra else [])
        for r in pq.read_table(f, columns=cols).to_pylist():
            im = Image.open(io.BytesIO(r["image"]["bytes"])).convert("L")
            s = np.asarray(im.resize((48, 48), Image.BILINEAR), np.float32).ravel()
            S.append((s - s.mean()) / (s.std() + 1e-6))
            T.append(np.asarray(im.resize((429, 285), Image.BILINEAR), np.float32))
            ids.append(r[extra] if extra else len(ids))
    return np.stack(S), T, ids
LS, LT, lid = load(f"{d}/idrid_lesions/*.parquet", "image_id")
GS, GT, _ = load(f"{d}/idrid_grading/*.parquet")
C = LS @ GS.T / LS.shape[1]
mad = []
for i in range(len(LT)):
    cand = np.argsort(-C[i])[:5]
    m = min((np.abs(LT[i] - GT[j]).mean(), j) for j in cand)
    mad.append(m[0])
mad = np.array(mad)
print("lesion-set best MAD vs grading: min %.2f median %.2f max %.2f" % (mad.min(), np.median(mad), mad.max()))
print("count MAD<3 (same photo): %d; MAD 3-10: %d; MAD>=10 (different photo): %d of %d" % ((mad<3).sum(), ((mad>=3)&(mad<10)).sum(), (mad>=10).sum(), len(mad)))
# negative control: nearest *other* grading image
G2 = GS @ GS.T / GS.shape[1]; np.fill_diagonal(G2, -1)
neg = []
for i in range(0, len(GT), 5):
    cand = np.argsort(-G2[i])[:5]
    neg.append(min(np.abs(GT[i] - GT[j]).mean() for j in cand))
neg = np.array(neg)
print("negative control (grading vs nearest other grading): min %.2f median %.2f" % (neg.min(), np.median(neg)))
