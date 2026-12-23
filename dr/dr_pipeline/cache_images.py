"""Decode manifest images once, apply a preprocessing variant, store uint8 arrays [N,S,S,3] + labels.
Usage: python cache_images.py DATA_DIR VARIANT [--size 384]
Output: data/cache/{aptos,idrid}_{variant}_{size}.npz  (images, labels, split, md5)
Order of ops: decode -> downscale to <=768 px long side (keeps aspect) -> variant chain -> resize SxS.
"""
import argparse, csv, io, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pyarrow.parquet as pq, cv2
sys.path.insert(0, os.path.dirname(__file__))
from preprocess import VARIANTS

def work(args):
    d, variant, size, items = args            # items: list of (file, row)
    out, cache = [], {}
    for f, r in items:
        if f not in cache: cache = {f: pq.read_table(f"{d}/{f}", columns=["image"]).column("image").to_pylist()}
        b = cache[f][r]["bytes"]
        im = cv2.cvtColor(cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        s = 768 / max(im.shape[:2])
        if s < 1: im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        im = VARIANTS[variant](im)
        out.append(cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA))
    return np.stack(out)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("data"); ap.add_argument("variant"); ap.add_argument("--size", type=int, default=384)
    a = ap.parse_args()
    for name, man in (("aptos", "aptos_manifest.csv"), ("idrid", "idrid_manifest.csv")):
        rows = list(csv.DictReader(open(f"{a.data}/manifests/{man}")))
        rows.sort(key=lambda r: (r["file"], int(r["row"])))      # group by file so each shard is read once per worker
        files = sorted({r["file"] for r in rows})
        jobs = []
        for f in files:
            items = [(r["file"], int(r["row"])) for r in rows if r["file"] == f]
            for i in range(0, len(items), 40): jobs.append((a.data, a.variant, a.size, items[i:i + 40]))
        with ProcessPoolExecutor(32) as ex: parts = list(ex.map(work, jobs))
        X = np.concatenate(parts)
        os.makedirs(f"{a.data}/cache", exist_ok=True)
        np.savez(f"{a.data}/cache/{name}_{a.variant}_{a.size}.npz", images=X, labels=np.array([int(r["label"]) for r in rows]),
                 split=np.array([r.get("split") or r.get("official_split") for r in rows]), md5=np.array([r["md5"] for r in rows]),
                 has_masks=np.array([int(r.get("has_lesion_masks", 0)) for r in rows]))
        print(name, a.variant, X.shape, flush=True)

if __name__ == "__main__": main()
