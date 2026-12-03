"""Training / inference for one fold (works on CPU, Colab T4/A100/L4 and NVIDIA H100/B200)."""
from __future__ import annotations

import contextlib
import copy
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ..data.dataset import BalancedEpochSampler, EEGDataset
from ..evaluation.metrics import choose_threshold, evaluate_fold, safe_ap, safe_auc, smooth_per_file
from ..models.registry import build_model


# ---------------------------------------------------------------- device / precision
def get_device(cfg) -> torch.device:
    d = str(cfg.train.device)
    if d == "auto":
        d = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(d)


def setup_backend(cfg, device):
    if device.type == "cuda":
        t = bool(cfg.train.tf32)
        torch.backends.cuda.matmul.allow_tf32 = t
        torch.backends.cudnn.allow_tf32 = t
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high" if t else "highest")


def precision_of(cfg, device) -> str:
    p = str(cfg.train.precision)
    if device.type != "cuda":
        return "fp32"
    if p == "auto":
        return "bf16" if torch.cuda.is_bf16_supported() else "fp16"
    return p


def autocast_ctx(device, prec):
    if prec == "bf16":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    if prec == "fp16":
        return torch.autocast("cuda", dtype=torch.float16)
    return contextlib.nullcontext()


def device_summary(device) -> str:
    if device.type == "cuda":
        p = torch.cuda.get_device_properties(device)
        return f"cuda:{device.index or 0} {p.name} ({p.total_memory / 2**30:.0f} GiB, sm_{p.major}{p.minor}), torch {torch.__version__}"
    return f"cpu, torch {torch.__version__}"


# ---------------------------------------------------------------- losses
def cls_loss(logits, y, kind, gamma):
    logits = logits.float()
    bce = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
    if kind == "focal":
        pt = torch.exp(-bce)
        bce = (1 - pt) ** gamma * bce
    return bce.mean()


_SHM_WARNED = False


def _safe_num_workers(nw: int) -> int:
    """DataLoader workers hand batches to the main process through /dev/shm. Docker containers default to 64 MB,
    which makes workers die with 'Bus error' / 'No space left on device'. Fall back to in-process loading then."""
    global _SHM_WARNED
    if nw <= 0:
        return 0
    try:
        st = os.statvfs("/dev/shm")
        free = st.f_bavail * st.f_frsize
    except OSError:
        return nw
    if free < 2 * 2**30:
        if not _SHM_WARNED:
            print(f"[warn] /dev/shm has only {free / 2**20:.0f} MB free -> using num_workers=0 "
                  f"(start the container with --shm-size=16g to use {nw} workers)")
            _SHM_WARNED = True
        return 0
    return nw


def make_loader(ds, cfg, device, sampler=None, train=False, batch_size=None):
    nw = _safe_num_workers(int(cfg.train.num_workers))
    return DataLoader(ds, batch_size=batch_size or int(cfg.train.batch_size), sampler=sampler, shuffle=False,
                      num_workers=nw, pin_memory=device.type == "cuda", persistent_workers=nw > 0 and train,
                      drop_last=train, prefetch_factor=4 if nw > 0 else None)


# ---------------------------------------------------------------- inference
@torch.no_grad()
def predict(model, store, idx, cfg, device, prec, collect=False):
    model.eval()
    ds = EEGDataset(store, idx)
    dl = make_loader(ds, cfg, device, batch_size=int(cfg.train.eval_batch_size))
    probs, off = [], 0
    acc = {c: dict(n=0, w=None, conn=None, gate=None) for c in (0, 1)}
    for x, f, _, _ in dl:
        x, f = x.to(device, non_blocking=True), f.to(device, non_blocking=True)
        with autocast_ctx(device, prec):
            out = model(x, f)
        probs.append(torch.sigmoid(out["logit"].float()).cpu().numpy())
        if collect:
            yb = store.y[idx[off : off + len(x)]]
            for c in (0, 1):
                m = torch.from_numpy(yb == c).to(device)
                if m.any():
                    a = acc[c]; a["n"] += int(m.sum())
                    for key, name in (("w", "chan_w"), ("conn", "conn"), ("gate", "gate")):
                        v = out.get(name)
                        if v is not None:
                            s = v[m].float().sum(0).cpu().numpy()
                            a[key] = s if a[key] is None else a[key] + s
        off += len(x)
    prob = np.concatenate(probs) if probs else np.zeros(0)
    if not collect:
        return prob
    expl = {}
    for c, nm in ((1, "seizure"), (0, "non_seizure")):
        a = acc[c]
        if a["n"]:
            expl[nm] = {k: (a[k] / a["n"]).tolist() for k in ("w", "conn", "gate") if a[k] is not None}
    return prob, expl


@torch.no_grad()
def predict_adabn(model, store, idx, cfg, device, prec):
    """Label-free per-patient adaptation (AdaBN): for every patient in `idx`, re-estimate the BatchNorm statistics on that patient's own
    unlabelled windows, predict, then restore the training statistics. Returns None if the model has no BatchNorm layer."""
    bns = [m for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    if not bns:
        return None
    base = {k: v.detach().clone() for k, v in model.state_dict().items()}
    out = np.zeros(len(idx))
    pats = store.pat[idx]
    for pid in np.unique(pats):
        sel = np.where(pats == pid)[0]
        model.load_state_dict(base)
        model.eval()
        for m in bns:
            m.reset_running_stats(); m.momentum = None; m.train()          # cumulative average over this patient's windows
        dl = make_loader(EEGDataset(store, idx[sel]), cfg, device, batch_size=int(cfg.train.eval_batch_size))
        for x, f, _, _ in dl:
            with autocast_ctx(device, prec):
                model(x.to(device, non_blocking=True), f.to(device, non_blocking=True))
        for m in bns:
            m.eval(); m.momentum = 0.1
        out[sel] = predict(model, store, idx[sel], cfg, device, prec)
    model.load_state_dict(base)
    return out


# ---------------------------------------------------------------- one fold
def run_nn_fold(cfg, store, fold, variant, seed, device, log=print):
    torch.manual_seed(seed); np.random.seed(seed)
    setup_backend(cfg, device)
    prec = precision_of(cfg, device)
    t = cfg.train
    n_dom = len(fold.domain_map)
    model = build_model(variant, cfg, store.n_channels, store.n_features, n_dom).to(device)
    net = torch.compile(model) if (bool(t.compile) and device.type == "cuda") else model
    n_params = sum(p.numel() for p in model.parameters())

    ds = EEGDataset(store, fold.train_idx, domain_of=dict(key=fold.domain_key, map=fold.domain_map), augment=bool(t.augment))
    sampler = BalancedEpochSampler(ds.labels, float(t.neg_ratio), seed)
    dl = make_loader(ds, cfg, device, sampler=sampler, train=True)
    steps_per_epoch = max(len(dl), 1)
    total = steps_per_epoch * int(t.epochs)
    opt = torch.optim.AdamW(model.parameters(), lr=float(t.lr), weight_decay=float(t.weight_decay))
    warm = max(1, int(float(t.get("warmup_frac", 0.05)) * total))
    k_sel = max(1, int(t.get("select_smooth", 1)))      # epoch selection on a k-epoch moving average of val AUPRC (noise reduction)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))) * 0.98 + 0.02)
    scaler = torch.amp.GradScaler("cuda", enabled=(prec == "fp16"))

    best, best_state, bad, hist, step = -1.0, None, 0, [], 0
    t_start = time.time()
    for ep in range(int(t.epochs)):
        model.train(); sampler.set_epoch(ep)
        tot = dict(loss=0.0, cls=0.0, aux=0.0, adv=0.0, n=0)
        for x, f, y, d in dl:
            x, f, y, d = (a.to(device, non_blocking=True) for a in (x, f, y, d))
            p = step / total
            model.set_grl_lambda(float(t.adv_weight) * (2.0 / (1.0 + math.exp(-10.0 * p)) - 1.0))
            with autocast_ctx(device, prec):
                out = net(x, f)
                cls = cls_loss(out["logit"], y, t.loss, float(t.focal_gamma))
                loss, aux_l, adv_l = cls, None, None
                if out["aux"]:
                    aux_l = sum(cls_loss(a, y, t.loss, float(t.focal_gamma)) for a in out["aux"]) / len(out["aux"])
                    loss = loss + float(t.aux_weight) * aux_l
                if out["dom"] is not None and (d >= 0).any():
                    adv_l = F.cross_entropy(out["dom"].float()[d >= 0], d[d >= 0])
                    loss = loss + adv_l
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(t.grad_clip))
            scaler.step(opt); scaler.update(); sched.step(); step += 1
            tot["loss"] += float(loss.detach()) * len(y); tot["n"] += len(y)
            tot["cls"] += float(cls.detach()) * len(y)
            tot["aux"] += float(aux_l.detach()) * len(y) if aux_l is not None else 0.0
            tot["adv"] += float(adv_l.detach()) * len(y) if adv_l is not None else 0.0

        pv = predict(net, store, fold.val_all, cfg, device, prec)
        lab = store.y[fold.val_all] >= 0
        score = safe_ap(store.y[fold.val_all][lab], pv[lab])
        score = 0.0 if math.isnan(score) else score
        v_auc = safe_auc(store.y[fold.val_all][lab], pv[lab])
        n_ = max(tot["n"], 1)
        raw_scores = [h["val_auprc"] for h in hist] + [score]
        sm = float(np.mean(raw_scores[-k_sel:]))               # selection score (== score when select_smooth=1)
        hist.append(dict(epoch=ep + 1, train_loss=tot["loss"] / n_, train_cls_loss=tot["cls"] / n_,
                         train_aux_loss=tot["aux"] / n_, train_adv_loss=tot["adv"] / n_,
                         val_auprc=score, val_auroc=v_auc, val_auprc_smooth=sm))
        log(f"  [{fold.name}] ep {ep + 1:02d}/{t.epochs}  loss {hist[-1]['train_loss']:.4f} (cls {hist[-1]['train_cls_loss']:.4f})"
            f"  val AUPRC {score:.4f} (sel {sm:.4f})  ({time.time() - t_start:.0f}s)")
        score = sm
        if score > best:
            best, bad = score, 0
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
        else:
            bad += 1
            if bad >= int(t.patience):
                log(f"  [{fold.name}] early stop (best val AUPRC {best:.4f})")
                break
    model.load_state_dict(best_state)

    # ---- threshold from VALIDATION recordings only, then one pass over the untouched test recordings
    pv = predict(net, store, fold.val_all, cfg, device, prec)
    lab = store.y[fold.val_all] >= 0
    pv_s = smooth_per_file(store, fold.val_all, pv, int(cfg.eval.smooth_k))
    thr = choose_threshold(store.y[fold.val_all][lab], pv_s[lab], cfg.eval.threshold_criterion, float(cfg.eval.fixed_threshold))
    pt, expl = predict(net, store, fold.test_all, cfg, device, prec, collect=True)
    res = evaluate_fold(store, fold.test_all, pt, thr, cfg)
    res.update(history=hist, n_params=n_params, best_val_auprc=best, explain=expl, train_seconds=time.time() - t_start,
               n_train=int(len(fold.train_idx)), n_train_pos=int((store.y[fold.train_idx] == 1).sum()))
    if bool(cfg.eval.get("save_val", False)):       # validation predictions: lets ensembles / adapted variants pick thresholds on validation only
        res["_extra"] = dict(val_idx=fold.val_all, val_prob=pv)
        if bool(cfg.eval.get("adabn", False)):
            pv_a = predict_adabn(model, store, fold.val_all, cfg, device, prec)
            pt_a = predict_adabn(model, store, fold.test_all, cfg, device, prec) if pv_a is not None else None
            if pt_a is not None:
                thr_a = choose_threshold(store.y[fold.val_all][lab], smooth_per_file(store, fold.val_all, pv_a, int(cfg.eval.smooth_k))[lab],
                                         cfg.eval.threshold_criterion, float(cfg.eval.fixed_threshold))
                res["adabn"] = evaluate_fold(store, fold.test_all, pt_a, thr_a, cfg)
                res["_extra"].update(val_prob_adabn=pv_a, prob_adabn=pt_a)
    return res, pt, model


def run_classical_fold(cfg, store, fold, variant, seed):
    from .classical import fit_predict_classical

    t0 = time.time()
    pv, pt = fit_predict_classical(variant, store, fold.train_idx, [fold.val_all, fold.test_all], seed)
    lab = store.y[fold.val_all] >= 0
    pv_s = smooth_per_file(store, fold.val_all, pv, int(cfg.eval.smooth_k))
    thr = choose_threshold(store.y[fold.val_all][lab], pv_s[lab], cfg.eval.threshold_criterion, float(cfg.eval.fixed_threshold))
    res = evaluate_fold(store, fold.test_all, pt, thr, cfg)
    res.update(history=[], n_params=0, train_seconds=time.time() - t0, n_train=int(len(fold.train_idx)),
               n_train_pos=int((store.y[fold.train_idx] == 1).sum()), explain={})
    if bool(cfg.eval.get("save_val", False)):
        res["_extra"] = dict(val_idx=fold.val_all, val_prob=pv)
    return res, pt, None
