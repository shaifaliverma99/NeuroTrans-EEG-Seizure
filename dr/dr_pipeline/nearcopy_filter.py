"""Find re-encoded copies of one photo that sit in DIFFERENT splits (pixel MAD < 1 on 96x96 gray of the 384 raw cache;
candidates = top-5 by 24x24 correlation). Writes data/manifests/aptos_nearcopy_excluded.csv: the non-train member of each pair
is excluded from val/test (the train copy stays). Threshold rationale: cross-split best-candidate MADs show 5 pairs < 2 (all < 0.5,
visually identical) and then a smooth continuum (45 < 3, 1074 < 5) of look-alike but different eyes (inspected), so 1.0 separates them.
Usage: python nearcopy_filter.py DATA_DIR
"""
import csv, sys
import numpy as np
d = sys.argv[1]; Z = np.load(f"{d}/cache/aptos_raw_384.npz"); X, S, H = Z["images"], Z["split"], Z["md5"]
g = X.mean(3).astype(np.float32); n = len(g)
g96 = g.reshape(n, 96, 4, 96, 4).mean((2, 4)); g24 = g.reshape(n, 24, 16, 24, 16).mean((2, 4))
f = g24.reshape(n, -1); f = (f - f.mean(1, keepdims=True)) / (f.std(1, keepdims=True) + 1e-6); C = f @ f.T / f.shape[1]; np.fill_diagonal(C, -9)
out = {}
for i in range(n):
    for j in np.argsort(-C[i])[:5]:
        if S[i] != S[j]:
            m = float(np.abs(g96[i] - g96[j]).mean())
            if m < 1.0:
                a, b = (i, int(j)) if S[i] != "train" else (int(j), i)   # a = member to exclude (non-train)
                if S[a] == "train": a, b = (i, int(j))                     # both non-train (val vs test): exclude the test one
                if S[i] == "test" or S[j] == "test": a = i if S[i] == "test" else int(j); b = int(j) if a == i else i
                out[H[a]] = (S[a], H[b], S[b], round(m, 3))
with open(f"{d}/manifests/aptos_nearcopy_excluded.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["md5_excluded", "split_excluded", "md5_partner", "split_partner", "mad"])
    for k, v in sorted(out.items()): w.writerow([k, *v])
print(len(out), "images excluded:", [(v[0], v[2], v[3]) for v in out.values()])
