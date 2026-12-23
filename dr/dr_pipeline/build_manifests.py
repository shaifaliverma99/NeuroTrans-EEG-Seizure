"""Build clean, deterministic manifests (CSV) from the parquet mirrors. No images are copied.
Rules (documented in DATA_NOTES.md):
 APTOS : exact-duplicate groups (md5 of file bytes). Group with conflicting labels -> ALL members dropped.
         Consistent group -> keep one copy. Remaining images split 70/15/15 stratified by label, seed 0.
         (APTOS has no patient IDs, so patient-level splitting is impossible; this is a stated limitation.)
 IDRiD : same duplicate rules. IDRiD is EXTERNAL-ONLY: never used for training, tuning or model selection.
         Official train/test partition is kept as a column; lesion-mask images are mapped to grading images by pixel MAD.
Usage: python -I build_manifests.py DATA_DIR OUT_DIR
"""
import csv, glob, hashlib, io, os, sys, collections
import numpy as np, pyarrow.parquet as pq
from PIL import Image

d, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)

def rows(pat, extra):
    res = []
    for f in sorted(glob.glob(pat)):
        t = pq.read_table(f, columns=["image", extra]).to_pylist()
        for i, r in enumerate(t):
            res.append(dict(file=os.path.relpath(f, d), row=i, md5=hashlib.md5(r["image"]["bytes"]).hexdigest(),
                            label=r[extra], bytes=r["image"]["bytes"]))
    return res

def dedupe(rs):
    g = collections.defaultdict(list)
    for r in rs: g[r["md5"]].append(r)
    keep, dropped_conf, dropped_dup = [], 0, 0
    for v in g.values():
        if len({x["label"] for x in v}) > 1: dropped_conf += len(v); continue
        keep.append(v[0]); dropped_dup += len(v) - 1
    return keep, dropped_conf, dropped_dup

def write(path, rs, cols):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, cols, extrasaction="ignore"); w.writeheader(); w.writerows(rs)

# APTOS
ap = rows(f"{d}/aptos_hf/*.parquet", "label")
keep, dc, dd = dedupe(ap)
rng = np.random.default_rng(0)
for lab in sorted({r["label"] for r in keep}):
    idx = [i for i, r in enumerate(keep) if r["label"] == lab]; rng.shuffle(idx)
    n = len(idx); a, b = int(.7 * n), int(.85 * n)
    for k, i in enumerate(idx): keep[i]["split"] = "train" if k < a else "val" if k < b else "test"
write(f"{out}/aptos_manifest.csv", keep, ["file", "row", "md5", "label", "split"])
print("APTOS: input %d, dropped %d (conflicting-label groups), %d (redundant copies), kept %d" % (len(ap), dc, dd, len(keep)))
print("  split x label:", {s: dict(sorted(collections.Counter(r["label"] for r in keep if r["split"] == s).items())) for s in ("train", "val", "test")})

# IDRiD grading (official split from file name)
gr = []
for part in ("train", "test"):
    for r in rows(f"{d}/idrid_grading/{part}-*.parquet", "label"): r["official_split"] = part; gr.append(r)
gkeep, gdc, gdd = dedupe(gr)
print("IDRiD grading: input %d, dropped %d (conflicting), %d (redundant), kept %d" % (len(gr), gdc, gdd, len(gkeep)))

# map lesion-set -> grading by pixel MAD
def th(b):
    im = Image.open(io.BytesIO(b)).convert("L")
    s = np.asarray(im.resize((48, 48), Image.BILINEAR), np.float32).ravel()
    return (s - s.mean()) / (s.std() + 1e-6), np.asarray(im.resize((429, 285), Image.BILINEAR), np.float32)
GT = [th(r["bytes"]) for r in gr]  # all grading rows (incl. dropped) so matches are not missed
GS = np.stack([x[0] for x in GT])
lesion = []
for f in sorted(glob.glob(f"{d}/idrid_lesions/*.parquet")):
    for i, r in enumerate(pq.read_table(f, columns=["image", "image_id"]).to_pylist()):
        s, t = th(r["image"]["bytes"])
        cand = np.argsort(-(GS @ s))[:5]
        m, j = min((float(np.abs(t - GT[j][1]).mean()), int(j)) for j in cand)
        lesion.append(dict(image_id=r["image_id"], file=os.path.relpath(f, d), row=i, mad=round(m, 2),
                           match=("same_photo" if m < 3 else "ambiguous" if m < 10 else "no_match"),
                           grading_md5=gr[j]["md5"] if m < 3 else ""))
write(f"{out}/idrid_lesion_map.csv", lesion, ["image_id", "file", "row", "mad", "match", "grading_md5"])
mm = {r["grading_md5"]: r for r in lesion if r["match"] == "same_photo"}
for r in gkeep: r["has_lesion_masks"] = int(r["md5"] in mm)
write(f"{out}/idrid_manifest.csv", gkeep, ["file", "row", "md5", "label", "official_split", "has_lesion_masks"])
print("lesion-set:", dict(collections.Counter(r["match"] for r in lesion)),
      "| kept grading images with masks:", sum(r["has_lesion_masks"] for r in gkeep))
