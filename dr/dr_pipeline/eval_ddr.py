"""Zero-shot evaluation of every saved checkpoint on a SECOND external dataset (DDR grading test split).
Nothing here is used for training, tuning or selection. Output mirrors runs/ so analyze_main_grid.py can be reused:
  ddrruns/{tag}.json (+ {tag}_logits.npz with test = APTOS test logits, ext = DDR logits)
Steps: parse labels (drop class 5 = ungradable) -> exact-duplicate handling (conflicting-label groups dropped, redundant copies dropped) ->
near-copy check against APTOS (pixel MAD on 96px gray; matches with MAD<1 are dropped from DDR) -> preprocess per variant exactly like cache_images.py
-> predict with bf16 autocast (same as train.py) -> metrics.
Usage: python eval_ddr.py DATA_DIR [--models m1,m2,...]
"""
import argparse, csv, glob, hashlib, json, os, re, shutil, sys, collections
from concurrent.futures import ProcessPoolExecutor
import numpy as np, torch, timm, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocess import VARIANTS
from metrics import evaluate

ap = argparse.ArgumentParser(); ap.add_argument("data"); ap.add_argument("--runs", default="runs"); ap.add_argument("--out", default="ddrruns")
ap.add_argument("--models", default=""); ap.add_argument("--size", type=int, default=384); a = ap.parse_args(); SZ = a.size
RE = re.compile(r"^(?P<m>.+?)_(?P<v>raw|crop|clahe_ben|clahe|ben)_lr(?P<lr>[0-9.e+-]+)_s(?P<s>\d+)_best\.pt$")
root = f"{a.data}/ddr_test/DR_grading"

def load(path):
    im = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR); return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
def work(args):
    variant, paths = args; out = []
    for p in paths:
        im = load(p); s = 768 / max(im.shape[:2])
        if s < 1: im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        out.append(cv2.resize(VARIANTS[variant](im), (SZ, SZ), interpolation=cv2.INTER_AREA))
    return np.stack(out)

# ---- labels + duplicate handling -------------------------------------------------------------------------------------------------
rows = []
for line in open(f"{root}/test.txt"):
    p = line.split()
    if len(p) >= 2: rows.append((p[0], int(p[1])))
n0 = len(rows); rows = [(n, l) for n, l in rows if l in (0, 1, 2, 3, 4) and os.path.exists(f"{root}/test/{n}")]
print(f"labels listed {n0}; gradable and present {len(rows)}", flush=True)
md = {n: hashlib.md5(open(f"{root}/test/{n}", "rb").read()).hexdigest() for n, _ in rows}
g = collections.defaultdict(list)
for n, l in rows: g[md[n]].append((n, l))
keep, conflict, redundant = [], 0, 0
for v in g.values():
    if len({l for _, l in v}) > 1: conflict += len(v); continue
    keep.append(v[0]); redundant += len(v) - 1
print(f"exact duplicates: dropped {conflict} (conflicting labels) + {redundant} (redundant); kept {len(keep)}", flush=True)
keep.sort()
# ---- near-copy check against APTOS (all splits) ----------------------------------------------------------------------------------
Z = np.load(f"{a.data}/cache/aptos_raw_384.npz"); Ag = Z["images"].mean(3).astype(np.float32)
def small(g): n = len(g); return g.reshape(n, 96, 4, 96, 4).mean((2, 4)), g.reshape(n, 24, 16, 24, 16).mean((2, 4))
A96, A24 = small(Ag)
raw = np.concatenate([work(("raw", [f"{root}/test/{n}" for n, _ in keep[i:i + 200]])) for i in range(0, len(keep), 200)])
D96, D24 = small(raw.mean(3).astype(np.float32))
z = lambda f: (f.reshape(len(f), -1) - f.reshape(len(f), -1).mean(1, keepdims=True)) / (f.reshape(len(f), -1).std(1, keepdims=True) + 1e-6)
C = z(D24) @ z(A24).T / 576; drop = set()
for i in range(len(keep)):
    for j in np.argsort(-C[i])[:5]:
        if np.abs(D96[i] - A96[j]).mean() < 1.0: drop.add(i)
print(f"near-copies of APTOS images found in DDR test (MAD<1): {len(drop)}", flush=True)
keep = [k for i, k in enumerate(keep) if i not in drop]; names = [n for n, _ in keep]; y = np.array([l for _, l in keep])
print("final DDR test n =", len(keep), "grade counts", dict(sorted(collections.Counter(y.tolist()).items())), "majority-class acc %.3f" % (collections.Counter(y.tolist()).most_common(1)[0][1] / len(y)), flush=True)
json.dump(dict(listed=n0, gradable=len(rows), dropped_conflicting=conflict, dropped_redundant=redundant, dropped_aptos_nearcopy=len(drop), final=len(keep)), open("ddr_integrity.json", "w"), indent=1)
# ---- cache per variant ------------------------------------------------------------------------------------------------------------
os.makedirs(f"{a.data}/cache", exist_ok=True); CACHE = {}
for v in VARIANTS:
    f = f"{a.data}/cache/ddr_{v}_{SZ}.npz"
    if os.path.exists(f): CACHE[v] = np.load(f)["images"]; continue
    jobs = [(v, [f"{root}/test/{n}" for n in names[i:i + 40]]) for i in range(0, len(names), 40)]
    with ProcessPoolExecutor(32) as ex: X = np.concatenate(list(ex.map(work, jobs)))
    np.savez(f, images=X, labels=y, names=np.array(names)); CACHE[v] = X; print("cached", v, X.shape, flush=True)
# ---- evaluate checkpoints --------------------------------------------------------------------------------------------------------
os.makedirs(a.out, exist_ok=True); want = set(a.models.split(",")) if a.models else None; dev = "cuda"; md5_ext = np.array(names)
for p in sorted(glob.glob(f"{a.runs}/*_best.pt")):
    g = RE.match(os.path.basename(p))
    if not g or (want and g["m"] not in want): continue
    tag = os.path.basename(p)[:-8]
    if os.path.exists(f"{a.out}/{tag}.json"): continue
    if g["m"] == "hybrid_mnv3_tf":
        from hybrid import Hybrid; m = Hybrid(pretrained=False, size=SZ)
    else:
        m = timm.create_model(g["m"], pretrained=False, num_classes=5, **(dict(img_size=SZ) if "vit" in g["m"] else {}))
    m.load_state_dict(torch.load(p, map_location="cpu")); m.to(dev).eval(); cfg = m.pretrained_cfg
    mean = torch.tensor(cfg["mean"], device=dev).view(1, 3, 1, 1); std = torch.tensor(cfg["std"], device=dev).view(1, 3, 1, 1); X = CACHE[g["v"]]; out = []
    with torch.no_grad():
        for i in range(0, len(X), 64):
            xb = ((torch.from_numpy(X[i:i + 64]).to(dev).permute(0, 3, 1, 2).float() / 255) - mean) / std
            with torch.autocast("cuda", dtype=torch.bfloat16): out.append(m(xb.contiguous(memory_format=torch.channels_last)).float().cpu())
    le = torch.cat(out).numpy(); src = np.load(f"{p[:-8]}_logits.npz"); res = json.load(open(f"{p[:-8]}.json"))
    res["external_idrid"] = evaluate(y, le); res["ddr_external"] = res["external_idrid"]
    json.dump(res, open(f"{a.out}/{tag}.json", "w"))
    np.savez(f"{a.out}/{tag}_logits.npz", test=src["test"], ext=le, y_test=src["y_test"], y_ext=y, md5_test=src["md5_test"], md5_ext=md5_ext)
    del m; print("done", tag, "DDR QWK %.4f acc %.4f" % (res["ddr_external"]["qwk"], res["ddr_external"]["acc"]), flush=True)
