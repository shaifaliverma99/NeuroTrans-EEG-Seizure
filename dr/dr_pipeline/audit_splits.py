"""Split audit: near-duplicate images across train/val/test and across datasets (perceptual hash).
Usage: python -I audit_splits.py --dirs APTOS_DIR IDRID_DIR [--max-dist 4]
"""
import argparse
import pathlib
import numpy as np
import cv2


def phash(path, size=32):
    im = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    im = cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
    d = cv2.dct(im)[:8, :8]
    return (d > np.median(d[1:])).flatten()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", required=True)
    ap.add_argument("--max-dist", type=int, default=4)
    a = ap.parse_args()
    items = []
    for d in a.dirs:
        for p in sorted(pathlib.Path(d).rglob("*")):
            if p.suffix.lower() in {".png", ".jpg", ".jpeg"}:
                items.append((d, p, phash(p)))
    H = np.stack([h for _, _, h in items])
    n = 0
    for i in range(len(items)):
        dist = (H[i + 1:] != H[i]).sum(1)
        for j in np.where(dist <= a.max_dist)[0]:
            j += i + 1
            n += 1
            print(f"{items[i][1]}  ~  {items[j][1]}  (hamming {(H[i]!=H[j]).sum()})")
    print(f"{n} near-duplicate pairs among {len(items)} images")


if __name__ == "__main__":
    main()
