"""Integrity checks for the downloaded parquet mirrors (reads parquet only; no code from the data).
Usage: python -I check_datasets.py DATA_DIR
Checks: label counts vs known APTOS distribution, image sizes, exact + perceptual duplicates,
IDRiD grading vs lesion-mask image overlap, APTOS vs IDRiD cross-dataset overlap.
"""
import glob, hashlib, io, sys, collections
import numpy as np, pyarrow.parquet as pq
from PIL import Image

KNOWN_APTOS = {0: 1805, 1: 370, 2: 999, 3: 193, 4: 295}


def phash(im, size=32):
    g = np.asarray(im.convert("L").resize((size, size), Image.BILINEAR), dtype=np.float32)
    # 2D DCT via separable matrix
    n = size
    k = np.arange(n)
    C = np.cos(np.pi * (2 * k[None, :] + 1) * k[:, None] / (2 * n))
    d = (C @ g @ C.T)[:8, :8]
    return (d > np.median(d[1:])).flatten()


def scan(pattern, imgcol="image", extra=()):
    rows = []
    for f in sorted(glob.glob(pattern)):
        pf = pq.ParquetFile(f)
        cols = [imgcol] + [c for c in extra if c in pf.schema_arrow.names]
        for b in pf.iter_batches(batch_size=32, columns=cols):
            for r in b.to_pylist():
                by = r[imgcol]["bytes"]
                im = Image.open(io.BytesIO(by))
                rows.append(dict(md5=hashlib.md5(by).hexdigest(), size=im.size,
                                 ph=phash(im), **{c: r[c] for c in extra if c in r}))
    return rows


def dups(rows, name, dist=4):
    md = collections.Counter(r["md5"] for r in rows)
    exact = sum(v - 1 for v in md.values() if v > 1)
    H = np.stack([r["ph"] for r in rows])
    near = 0
    for i in range(len(H) - 1):
        near += int(((H[i + 1:] != H[i]).sum(1) <= dist).sum())
    print(f"{name}: n={len(rows)} exact-dup extra copies={exact} near-dup pairs(<= {dist} bits)={near}")


def cross(a, b, na, nb, dist=4):
    Ha, Hb = np.stack([r["ph"] for r in a]), np.stack([r["ph"] for r in b])
    n = sum(int(((Hb != h).sum(1) <= dist).sum()) for h in Ha)
    print(f"overlap {na} x {nb}: {n} pairs within {dist} bits")


def main(d):
    ap = scan(f"{d}/aptos_hf/*.parquet", extra=("label",))
    print("APTOS label counts:", dict(sorted(collections.Counter(r["label"] for r in ap).items())),
          "| known original:", KNOWN_APTOS)
    sz = collections.Counter(r["size"] for r in ap)
    print("APTOS distinct sizes:", len(sz), "min", min(sz), "max", max(sz), "most common", sz.most_common(3))
    dups(ap, "APTOS")
    gr = scan(f"{d}/idrid_grading/*.parquet", extra=("label",))
    print("IDRiD grading label counts:", dict(sorted(collections.Counter(r["label"] for r in gr).items())))
    print("IDRiD grading sizes:", collections.Counter(r["size"] for r in gr).most_common(3))
    dups(gr, "IDRiD grading")
    ls = scan(f"{d}/idrid_lesions/*.parquet", extra=("image_id",))
    print("IDRiD lesion-set images:", len(ls), "sizes", collections.Counter(r["size"] for r in ls).most_common(2))
    cross(ls, gr, "IDRiD lesion-set", "IDRiD grading")
    cross(ap, gr, "APTOS", "IDRiD grading")
    cross(ap, ls, "APTOS", "IDRiD lesion-set")


if __name__ == "__main__":
    main(sys.argv[1])
