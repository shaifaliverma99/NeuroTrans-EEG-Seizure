"""Train one DS-CAOF-study cell (see DSCAOF_PLAN.md). --tune_only: APTOS train/val ONLY. Otherwise best-val epoch, then APTOS test + IDRiD + DDR evaluated once.
Usage: train_dscaof.py DATA --model dscaof-cross --loss ce --variant crop --lr 3e-4 --seed 0 [--tune_only]"""
import argparse, csv, json, os, sys, time
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from metrics import evaluate
from dscaof import build, loss_fn
ap = argparse.ArgumentParser(); ap.add_argument("data"); ap.add_argument("--model", required=True); ap.add_argument("--loss", default="ce")
ap.add_argument("--variant", default="crop"); ap.add_argument("--lr", type=float, required=True); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--epochs", type=int, default=15); ap.add_argument("--bs", type=int, default=32); ap.add_argument("--size", type=int, default=256)
ap.add_argument("--lam", type=float, default=0.5); ap.add_argument("--tune_only", action="store_true"); ap.add_argument("--outdir", default=None)
a = ap.parse_args(); dev = "cuda"
tag = f"{a.model}_{a.loss}_{a.variant}_lr{a.lr:g}_s{a.seed}"; outdir = a.outdir or ("dscaof_tune" if a.tune_only else "dscaof_runs"); os.makedirs(outdir, exist_ok=True)
if os.path.exists(f"{outdir}/{tag}.json"): print("exists", tag); sys.exit(0)
torch.manual_seed(a.seed); np.random.seed(a.seed)
A = np.load(f"{a.data}/cache/aptos_{a.variant}_384.npz"); split = A["split"].copy()
ex = {r["md5_excluded"] for r in csv.DictReader(open(f"{a.data}/manifests/aptos_nearcopy_excluded.csv"))}; split[np.isin(A["md5"], list(ex))] = "excluded"
tr, va, te = split == "train", split == "val", split == "test"
Xtr, ytr, Xva, yva = A["images"][tr], A["labels"][tr], A["images"][va], A["labels"][va]
cw = torch.tensor(len(ytr) / (5 * np.maximum(np.bincount(ytr, minlength=5), 1)), dtype=torch.float32, device=dev)
m = build(a.model, a.size).to(dev).to(memory_format=torch.channels_last)
mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1); std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
def prep(xb, train):
    x = torch.from_numpy(xb).to(dev).permute(0, 3, 1, 2).float() / 255
    if x.shape[-1] != a.size: x = F.interpolate(x, size=(a.size, a.size), mode="bilinear", antialias=True, align_corners=False)
    if train:
        if np.random.rand() < .5: x = x.flip(3)
        if np.random.rand() < .5: x = x.flip(2)
        x = torch.rot90(x, np.random.randint(4), (2, 3))
    return ((x - mean) / std).contiguous(memory_format=torch.channels_last)
@torch.no_grad()
def predict(X):
    m.eval(); o = []
    for i in range(0, len(X), 64):
        with torch.autocast("cuda", dtype=torch.bfloat16): o.append(m(prep(X[i:i + 64], False))["logits"].float().cpu())
    return torch.cat(o).numpy()
opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=1e-2); nb = len(Xtr) // a.bs
sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * nb, pct_start=.1)
best, best_state, curves, t0 = -9, None, [], time.time()
for ep in range(a.epochs):
    m.train(); perm = np.random.permutation(len(Xtr)); tl = 0.
    for i in range(nb):
        idx = np.sort(perm[i * a.bs:(i + 1) * a.bs]); x = prep(Xtr[idx], True); y = torch.from_numpy(ytr[idx]).to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16): out = m(x)
        loss = loss_fn(a.loss, out, y, cw, a.lam); opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step(); tl += loss.item()
    v = evaluate(yva, predict(Xva)); curves.append(dict(epoch=ep, train_loss=tl / nb, val_qwk=v["qwk"], val_macro_f1=v["macro_f1"], val_acc=v["acc"]))
    print(f"{tag} ep{ep} loss {tl/nb:.3f} val_qwk {v['qwk']:.4f} ({time.time()-t0:.0f}s)", flush=True)
    if v["qwk"] > best: best, best_ep = v["qwk"], ep; best_state = {k: t.detach().clone() for k, t in m.state_dict().items()}
res = dict(args=vars(a), tag=tag, val_qwk_best=best, best_epoch=best_ep, curves=curves, params_m=sum(p.numel() for p in m.parameters()) / 1e6, train_seconds=time.time() - t0)
if not a.tune_only:
    m.load_state_dict(best_state); I = np.load(f"{a.data}/cache/idrid_{a.variant}_384.npz"); D = np.load(f"{a.data}/cache/ddr_{a.variant}_384.npz")
    lt, li, ld = predict(A["images"][te]), predict(I["images"]), predict(D["images"]); yt = A["labels"][te]
    res.update(test=evaluate(yt, lt), external_idrid=evaluate(I["labels"], li), external_ddr=evaluate(D["labels"], ld))
    np.savez(f"{outdir}/{tag}_logits.npz", test=lt, ext=li, ddr=ld, y_test=yt, y_ext=I["labels"], y_ddr=D["labels"])
json.dump(res, open(f"{outdir}/{tag}.json", "w"), indent=1); print("DONE", tag, "val %.4f @%d" % (best, best_ep))
