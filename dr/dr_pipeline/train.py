"""Train one (model, variant, lr, seed) cell on APTOS; select the epoch by val QWK.
Class-weighted CE (train-only weights) is fixed across all cells so imbalance handling never confounds comparisons.

Two modes:
  --tune_only : uses ONLY APTOS train/val. The APTOS test split and IDRiD are never loaded or evaluated.
                Output: tune/{model}_{variant}_lr{lr}_s{seed}.json (per-epoch val curves)
  (default)   : final run. Picks the best-val epoch, then evaluates APTOS test and zero-shot IDRiD ONCE.
                Output: runs/{tag}.json (per-epoch curves, test + external metrics), {tag}_logits.npz, {tag}_best.pt
Runs whose result file exists are skipped (resumable) unless --force.
Usage: python train.py DATA_DIR --variant clahe --model mobilenetv3_large_100 --lr 3e-4 --seed 0 [--tune_only]
"""
import argparse, json, os, sys, time
import numpy as np, torch, torch.nn.functional as F, timm
sys.path.insert(0, os.path.dirname(__file__))
from metrics import evaluate

ap = argparse.ArgumentParser(); ap.add_argument("data")
ap.add_argument("--variant", default="raw"); ap.add_argument("--model", default="mobilenetv3_large_100")
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--epochs", type=int, default=15)
ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--size", type=int, default=384)
ap.add_argument("--bs", type=int, default=32); ap.add_argument("--tune_only", action="store_true")
ap.add_argument("--no_pretrained", action="store_true"); ap.add_argument("--shuffle_labels", action="store_true", help="sanity control")
ap.add_argument("--force", action="store_true"); ap.add_argument("--outdir", default=None, help="override output dir (sensitivity runs only)")
a = ap.parse_args()
lr_s = f"{a.lr:g}"
tag = f"{a.model}_{a.variant}_lr{lr_s}_s{a.seed}{'_shuf' if a.shuffle_labels else ''}"
outdir = a.outdir or ("tune" if a.tune_only else "runs"); os.makedirs(outdir, exist_ok=True)
if os.path.exists(f"{outdir}/{tag}.json") and not a.force:
    print("exists, skipping", tag); sys.exit(0)
torch.manual_seed(a.seed); np.random.seed(a.seed); dev = "cuda"
A = np.load(f"{a.data}/cache/aptos_{a.variant}_{a.size}.npz")
split = A["split"].copy()
import csv  # near-copies of a training photo that sit in val/test are excluded (see nearcopy_filter.py)
_ex = {r["md5_excluded"] for r in csv.DictReader(open(f"{a.data}/manifests/aptos_nearcopy_excluded.csv"))}
split[np.isin(A["md5"], list(_ex))] = "excluded"
tr, va = split == "train", split == "val"
Xtr, ytr = A["images"][tr], A["labels"][tr].copy(); Xva, yva = A["images"][va], A["labels"][va]
if not a.tune_only: te = split == "test"; Xte, yte = A["images"][te], A["labels"][te]; I = np.load(f"{a.data}/cache/idrid_{a.variant}_{a.size}.npz")
if a.shuffle_labels: np.random.default_rng(a.seed).shuffle(ytr)
cw = torch.tensor(len(ytr) / (5 * np.maximum(np.bincount(ytr, minlength=5), 1)), dtype=torch.float32, device=dev)
kw = dict(img_size=a.size) if any(k in a.model for k in ("vit", "swin", "deit")) else {}
if a.model == "hybrid_mnv3_tf":
    from hybrid import Hybrid; m = Hybrid(pretrained=not a.no_pretrained, size=a.size).to(dev).to(memory_format=torch.channels_last)
else:
    m = timm.create_model(a.model, pretrained=not a.no_pretrained, num_classes=5, **kw).to(dev).to(memory_format=torch.channels_last)
cfg = m.pretrained_cfg; mean = torch.tensor(cfg["mean"], device=dev).view(1, 3, 1, 1); std = torch.tensor(cfg["std"], device=dev).view(1, 3, 1, 1)
def prep(xb, train):
    x = torch.from_numpy(xb).to(dev).permute(0, 3, 1, 2).float() / 255
    if train:
        if np.random.rand() < .5: x = x.flip(3)
        if np.random.rand() < .5: x = x.flip(2)
        x = torch.rot90(x, np.random.randint(4), (2, 3))
    return ((x - mean) / std).contiguous(memory_format=torch.channels_last)
@torch.no_grad()
def predict(X):
    m.eval(); out = []
    for i in range(0, len(X), 64):
        with torch.autocast("cuda", dtype=torch.bfloat16): out.append(m(prep(X[i:i + 64], False)).float().cpu())
    return torch.cat(out).numpy()
opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=1e-2)
nb = len(Xtr) // a.bs; sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * nb, pct_start=.1)
best, best_state, curves, t0 = -9, None, [], time.time()
for ep in range(a.epochs):
    m.train(); perm = np.random.permutation(len(Xtr)); tl = 0.
    for i in range(nb):
        idx = np.sort(perm[i * a.bs:(i + 1) * a.bs]); x = prep(Xtr[idx], True); y = torch.from_numpy(ytr[idx]).to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16): loss = F.cross_entropy(m(x).float(), y, weight=cw)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step(); tl += loss.item()
    v = evaluate(yva, predict(Xva)); curves.append(dict(epoch=ep, train_loss=tl / nb, val_qwk=v["qwk"], val_macro_f1=v["macro_f1"], val_acc=v["acc"]))
    print(f"{tag} ep{ep} loss {tl/nb:.3f} val_qwk {v['qwk']:.4f} ({time.time()-t0:.0f}s)", flush=True)
    if v["qwk"] > best: best, best_ep = v["qwk"], ep; best_state = {k: t.detach().clone() for k, t in m.state_dict().items()}
res = dict(args=vars(a), tag=tag, val_qwk_best=best, best_epoch=best_ep, curves=curves,
           params_m=sum(p.numel() for p in m.parameters()) / 1e6, train_seconds=time.time() - t0)
if not a.tune_only:
    m.load_state_dict(best_state); lt, le = predict(Xte), predict(I["images"])
    res["test"] = evaluate(yte, lt); res["external_idrid"] = evaluate(I["labels"], le)
    res["qwk_drop"] = res["test"]["qwk"] - res["external_idrid"]["qwk"]
    np.savez(f"{outdir}/{tag}_logits.npz", test=lt, ext=le, y_test=yte, y_ext=I["labels"], md5_test=A["md5"][te], md5_ext=I["md5"])
    torch.save(best_state, f"{outdir}/{tag}_best.pt")
json.dump(res, open(f"{outdir}/{tag}.json", "w"), indent=1)
print("DONE", tag, "best val QWK %.4f @ep%d" % (best, best_ep))
