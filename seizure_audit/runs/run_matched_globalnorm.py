"""Matched-protocol LOPO (see matched/PREREG_MATCHED.md): balanced 1-s windows, 20 patients. One JSON line per (model, setting, same_subject, seed, fold)."""
import argparse, json, math, sys, time, copy
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
ROOT = Path("/workspace/shaifali/sweep_run/NeuroTrans-EEG-Seizure"); sys.path.insert(0, str(ROOT))
from seizure.config import load_config
from seizure.models.registry import build_model
from seizure.training.classical import make_classical
from seizure.training.trainer import cls_loss
from seizure.evaluation.metrics import choose_threshold, safe_ap
ap = argparse.ArgumentParser()
ap.add_argument("--setting", default="filt", help="filt | rand | any sweep setting name (sel_<name> in the npz)"); ap.add_argument("--npz", default="matched/data/matched_windows.npz"); ap.add_argument("--same_subject", type=int, default=0)
ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2]); ap.add_argument("--models", nargs="+", default=["rf", "knn", "svm", "cnn1d", "tcn_bigru", "setcn_bigru", "neurotrans"], help="also: trivial_ll = logistic regression on mean line length")
ap.add_argument("--folds", nargs="*", default=None); ap.add_argument("--epochs", type=int, default=40); ap.add_argument("--out", required=True)
a = ap.parse_args()
cfg = load_config(str(ROOT / "configs/b200.yaml"), ["data.neg_files_per_patient=-1"])
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
Z = np.load(ROOT / a.npz, allow_pickle=True)
sel = Z["sel_" + a.setting]
X, Fe, y, pat = Z["X"][sel], Z["F"][sel], Z["y"][sel].astype(np.float32), Z["pat"][sel]
PAT = sorted(set(pat)); folds = a.folds or PAT
# per-patient label-free standardisation of the hand-crafted features
Fz = np.zeros_like(Fe)
for p in PAT:
    m = pat == p; Fz[m] = (Fe[m] - Fe[m].mean(0)) / (Fe[m].std(0) + 1e-6)
Fz = np.clip(Fz, -10, 10).astype(np.float32)
def metrics(yt, pr, thr):
    pd_ = pr >= thr; tp = int((pd_ & (yt == 1)).sum()); fp = int((pd_ & (yt == 0)).sum()); tn = int((~pd_ & (yt == 0)).sum()); fn = int((~pd_ & (yt == 1)).sum())
    sens = tp / max(tp + fn, 1); spec = tn / max(tn + fp, 1); prec = tp / (tp + fp) if tp + fp else float("nan")
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    return dict(bal_acc=(sens + spec) / 2, f1=f1, sens=sens, spec=spec, prec=prec, tp=tp, fp=fp, tn=tn, fn=fn)
def thr_of(yv, pv): return choose_threshold(yv.astype(int), pv, "f1", 0.5)
def run_nn(variant, tr, va, te, seed, doms):
    torch.manual_seed(seed); np.random.seed(seed)
    net = build_model(variant, cfg, 18, Fz.shape[1], int(doms.max()) + 1).to(dev)
    xt, ft = torch.from_numpy(X[tr].astype(np.float32)).to(dev), torch.from_numpy(Fz[tr]).to(dev)
    yt, dt = torch.from_numpy(y[tr]).to(dev), torch.from_numpy(doms[tr]).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.01); bs = 128
    def pred(idx):
        net.eval(); o = []
        with torch.no_grad():
            for i in range(0, len(idx), 1024):
                j = idx[i:i + 1024]
                o.append(torch.sigmoid(net(torch.from_numpy(X[j].astype(np.float32)).to(dev), torch.from_numpy(Fz[j]).to(dev))["logit"].float()).cpu().numpy())
        return np.concatenate(o)
    best, bad, state = -1, 0, None; total = a.epochs * math.ceil(len(tr) / bs); step = 0
    for ep in range(a.epochs):
        net.train(); perm = torch.randperm(len(tr), device=dev)
        for i in range(0, len(tr) - bs + 1, bs):
            b = perm[i:i + bs]
            net.set_grl_lambda(0.5 * (2.0 / (1.0 + math.exp(-10.0 * step / total)) - 1.0))
            out = net(xt[b], ft[b]); loss = cls_loss(out["logit"], yt[b], "focal", 2.0)
            if out["aux"]: loss = loss + 0.3 * sum(cls_loss(o, yt[b], "focal", 2.0) for o in out["aux"]) / len(out["aux"])
            if out["dom"] is not None: loss = loss + F.cross_entropy(out["dom"].float(), dt[b])
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); step += 1
        s = safe_ap(y[va].astype(int), pred(va)); s = 0.0 if math.isnan(s) else s
        if s > best: best, bad, state = s, 0, copy.deepcopy({k: v.detach().cpu() for k, v in net.state_dict().items()})
        else:
            bad += 1
            if bad >= 8: break
    net.load_state_dict(state); return pred(va), pred(te)
def run_classical(variant, tr, va, te, seed):
    if variant == "trivial_ll":      # one-feature baseline: mean line length over the 18 channels (feature block 6 of 9 per channel)
        from sklearn.linear_model import LogisticRegression
        ll = Fz[:, 6 * 18:7 * 18].mean(1, keepdims=True)
        clf = LogisticRegression().fit(ll[tr], y[tr].astype(int)); return clf.predict_proba(ll[va])[:, 1], clf.predict_proba(ll[te])[:, 1]
    clf = make_classical(variant, seed); clf.fit(Fz[tr], y[tr].astype(int))
    return clf.predict_proba(Fz[va])[:, 1], clf.predict_proba(Fz[te])[:, 1]
out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
done = set()
if out.exists():
    for l in out.read_text().splitlines(): r = json.loads(l); done.add((r["model"], r["seed"], r["fold"]))
for seed in a.seeds:
    for fold in folds:
        te = np.where(pat == fold)[0]
        _tr_mask = pat != fold                                           # AUDIT CONTROL: standardise with statistics of the non-test patients only
        _mu, _sd = Fe[_tr_mask].mean(0), Fe[_tr_mask].std(0) + 1e-6
        Fz = np.clip((Fe - _mu) / _sd, -10, 10).astype(np.float32)
        excl = {"chb01": "chb21", "chb21": "chb01"}.get(fold) if a.same_subject else None
        pool = [p for p in PAT if p != fold and p != excl]
        rng = np.random.default_rng(1000 * seed + int(fold[3:]))
        vp = list(rng.choice(pool, 2, replace=False)); va = np.where(np.isin(pat, vp))[0]
        tr = np.where(np.isin(pat, [p for p in pool if p not in vp]))[0]
        doms = np.zeros(len(pat), np.int64)
        for k, p in enumerate([p for p in pool if p not in vp]): doms[pat == p] = k
        for m in a.models:
            if (m, seed, fold) in done: continue
            t0 = time.time()
            try:
                pv, pt = run_classical(m, tr, va, te, seed) if m in ("rf", "knn", "svm", "trivial_ll") else run_nn(m, tr, va, te, seed, doms)
                thr = thr_of(y[va], pv); r = dict(model=m, setting=a.setting, same_subject=a.same_subject, seed=seed, fold=fold, n_test=len(te), thr=float(thr),
                                                  **metrics(y[te], pt, thr), seconds=time.time() - t0)
            except Exception as e:
                r = dict(model=m, setting=a.setting, same_subject=a.same_subject, seed=seed, fold=fold, error=str(e)[:200])
            with open(out, "a") as f: f.write(json.dumps(r) + "\n")
            print(m, fold, seed, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k in ("bal_acc", "f1", "error")}, flush=True)
