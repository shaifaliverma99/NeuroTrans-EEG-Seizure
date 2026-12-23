"""Train one (model, variant, seed) cell on APTOS; select epoch by val QWK; evaluate test + external IDRiD ONCE.
IDRiD is never used for selection. Loss/imbalance handling is fixed (class-weighted CE) across all cells.
Usage: python train.py DATA_DIR --variant clahe --model mobilenetv3_large_100 --seed 0 [--epochs 15 --lr 3e-4 --size 384]
Output: runs/{model}_{variant}_s{seed}.json (+ test/external logits npz)
"""
import argparse, json, os, sys, time
import numpy as np, torch, torch.nn.functional as F, timm
sys.path.insert(0, os.path.dirname(__file__))
from metrics import evaluate

ap = argparse.ArgumentParser(); ap.add_argument("data")
ap.add_argument("--variant", default="raw"); ap.add_argument("--model", default="mobilenetv3_large_100")
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--epochs", type=int, default=15)
ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--size", type=int, default=384)
ap.add_argument("--bs", type=int, default=32); ap.add_argument("--max_train", type=int, default=0, help="debug: subsample")
ap.add_argument("--no_pretrained", action="store_true"); ap.add_argument("--shuffle_labels", action="store_true", help="sanity control")
a = ap.parse_args()
torch.manual_seed(a.seed); np.random.seed(a.seed); dev = "cuda"
A = np.load(f"{a.data}/cache/aptos_{a.variant}_{a.size}.npz"); I = np.load(f"{a.data}/cache/idrid_{a.variant}_{a.size}.npz")
tr, va, te = (A["split"] == s for s in ("train", "val", "test"))
Xtr, ytr = A["images"][tr], A["labels"][tr].copy()
if a.max_train: Xtr, ytr = Xtr[:a.max_train], ytr[:a.max_train]
if a.shuffle_labels: np.random.default_rng(a.seed).shuffle(ytr)
cw = torch.tensor(len(ytr) / (5 * np.maximum(np.bincount(ytr, minlength=5), 1)), dtype=torch.float32, device=dev)  # train-only stats
m = timm.create_model(a.model, pretrained=not a.no_pretrained, num_classes=5, img_size=a.size) if "vit" in a.model or "swin" in a.model \
    else timm.create_model(a.model, pretrained=not a.no_pretrained, num_classes=5)
m = m.to(dev).to(memory_format=torch.channels_last)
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
steps = a.epochs * (len(Xtr) // a.bs); sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=.1)
best, best_state, hist = -9, None, []; t0 = time.time()
for ep in range(a.epochs):
    m.train(); perm = np.random.permutation(len(Xtr))
    for i in range(len(Xtr) // a.bs):
        idx = np.sort(perm[i * a.bs:(i + 1) * a.bs]); x = prep(Xtr[idx], True); y = torch.from_numpy(ytr[idx]).to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16): loss = F.cross_entropy(m(x).float(), y, weight=cw)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
    v = evaluate(A["labels"][va], predict(A["images"][va])); hist.append(v["qwk"])
    print(f"ep{ep} loss {loss.item():.3f} val_qwk {v['qwk']:.4f} ({time.time()-t0:.0f}s)", flush=True)
    if v["qwk"] > best: best = v["qwk"]; best_state = {k: t.detach().clone() for k, t in m.state_dict().items()}
m.load_state_dict(best_state)
lt, le = predict(A["images"][te]), predict(I["images"])
res = dict(args=vars(a), val_qwk_best=best, val_qwk_history=hist,
           test=evaluate(A["labels"][te], lt), external_idrid=evaluate(I["labels"], le),
           params_m=sum(p.numel() for p in m.parameters()) / 1e6, train_seconds=time.time() - t0)
res["qwk_drop"] = res["test"]["qwk"] - res["external_idrid"]["qwk"]
os.makedirs("runs", exist_ok=True); tag = f"{a.model}_{a.variant}_s{a.seed}{'_shuf' if a.shuffle_labels else ''}"
json.dump(res, open(f"runs/{tag}.json", "w"), indent=1)
np.savez(f"runs/{tag}_logits.npz", test=lt, ext=le, y_test=A["labels"][te], y_ext=I["labels"])
print(json.dumps({k: res[k] for k in ("val_qwk_best", "test", "external_idrid", "qwk_drop")}, indent=1))
