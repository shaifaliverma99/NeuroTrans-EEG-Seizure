"""RQ-C: do models look at lesions? Grad-CAM++ (all architectures, primary) + Attention Rollout (ViT, secondary) vs IDRiD lesion masks.

Images: the 60 IDRiD grading images that were confirmed (pixel MAD<3) to be the same photo as a lesion-mask image and survived
de-duplication. The model is run on the LESION-SET copy processed through the exact training pipeline (decode -> <=768px -> variant -> 384),
and the masks go through the identical geometry (downscale, bbox-crop+pad for non-raw variants, resize), so heatmap and mask are aligned.
Checks per checkpoint: (a) fp32 argmax vs the saved zero-shot IDRiD logits on the cached images (pipeline parity),
(b) argmax agreement between the lesion-set copy and its grading-set twin (alignment / same-photo parity).

Metrics (heatmap H >= 0 restricted to the retina field-of-view, normalised to sum 1; M = soft lesion mask in [0,1]):
  energy      = sum(H*M)                     fraction of heatmap mass on lesions
  enrichment  = energy / area_fraction       1.0 = uniform heatmap; > 1 = looks at lesions more than chance
  pointing    = argmax(H) inside lesion mask dilated by 8 px (384 px space)
  border_mass = heatmap mass in the outer 5%-of-diameter ring of the retina (shortcut indicator)
  od_mass     = heatmap mass on the optic disc (shortcut indicator)
Baselines per image: random smooth map (12x12 noise upsampled like a CAM; mean of 20 draws), centre prior (Gaussian at retina centroid).
Not pre-registered choices (fixed BEFORE looking at results, stated in the report): primary variant = raw; target class = predicted class;
Grad-CAM++ applied to the ViT too (so method is constant across architectures); "matched on QWK" = |delta IDRiD QWK| < 0.03.
Usage: python rqc_gradcam.py [--runs runs] [--data data] [--out analysis_rqc]
"""
import argparse, csv, glob, json, os, re, sys, collections
import numpy as np, torch, timm, cv2, pyarrow.parquet as pq
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocess import VARIANTS, circle_crop
from scipy.stats import t as tdist
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

ap = argparse.ArgumentParser(); ap.add_argument("--runs", default="runs"); ap.add_argument("--data", default="data")
ap.add_argument("--out", default="analysis_rqc"); ap.add_argument("--B", type=int, default=5000); ap.add_argument("--size", type=int, default=384)
ap.add_argument("--all_masks", action="store_true", help="use all mask images (models never trained on IDRiD, so grading-set overlap is irrelevant for RQ-C)")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); dev = "cuda"; SZ = a.size
RE = re.compile(r"^(?P<m>.+?)_(?P<v>raw|crop|clahe_ben|clahe|ben)_lr(?P<lr>[0-9.e+-]+)_s(?P<s>\d+)_best\.pt$")
MNAME = {"mobilenetv3_large_100": "MobileNetV3-L", "resnet50": "ResNet-50", "vit_small_patch16_224": "ViT-S/16"}
LES = ["MA", "HE", "EX", "SE"]

# ------------------------------------------------------------------ lesion-set loading and geometry -------------------------------------
def dec(b, gray=False): return cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_GRAYSCALE if gray else cv2.IMREAD_COLOR)
lm = {r["image_id"]: r for r in csv.DictReader(open(f"{a.data}/manifests/idrid_lesion_map.csv"))}
man = {r["md5"]: r for r in csv.DictReader(open(f"{a.data}/manifests/idrid_manifest.csv"))}
keep = {i: r["grading_md5"] for i, r in lm.items() if r["match"] == "same_photo" and r["grading_md5"] in man and man[r["grading_md5"]]["has_lesion_masks"] == "1"}
LS = []
for f in sorted(glob.glob(f"{a.data}/idrid_lesions/*.parquet")):
    for r in pq.read_table(f).to_pylist():
        if r["image_id"] in keep or a.all_masks:
            LS.append(dict(id=r["image_id"], md5=keep.get(r["image_id"], ""), grade=int(man[keep[r["image_id"]]]["label"]) if r["image_id"] in keep else -1,
                           img=cv2.cvtColor(dec(r["image"]["bytes"]), cv2.COLOR_BGR2RGB),
                           masks={k: ((dec(r[f"mask_{k}"]["bytes"], True) > 0).astype(np.float32) if r.get(f"mask_{k}") else None) for k in LES + ["OD"]}))
print(f"{len(LS)} lesion images", flush=True)

def prepare(item, variant):
    """Returns model input uint8 SZxSZx3, soft masks dict (SZxSZ float), fg bool (SZxSZ), exactly following cache_images.py geometry."""
    img = item["img"]; s = 768 / max(img.shape[:2]); masks = {k: (np.zeros(img.shape[:2], np.float32) if m is None else m) for k, m in item["masks"].items()}
    if s < 1:
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA); masks = {k: cv2.resize(m, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_AREA) for k, m in masks.items()}
    x = cv2.resize(VARIANTS[variant](img), (SZ, SZ), interpolation=cv2.INTER_AREA)
    geo, mm = img, masks
    if variant != "raw":                                  # replicate preprocess.circle_crop geometry on image and masks
        g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY); ys, xs = np.where(g > 10); y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        def cp(arr):
            c = arr[y0:y1, x0:x1]; h, w = c.shape[:2]; n = max(h, w); o = np.zeros((n, n) + c.shape[2:], c.dtype)
            o[(n - h) // 2:(n - h) // 2 + h, (n - w) // 2:(n - w) // 2 + w] = c; return o
        geo, mm = cp(img), {k: cp(m) for k, m in masks.items()}
        assert geo.shape == circle_crop(img).shape and np.array_equal(geo, circle_crop(img)), "mask geometry != image geometry"
    fg = cv2.resize((cv2.cvtColor(geo, cv2.COLOR_RGB2GRAY) > 10).astype(np.uint8), (SZ, SZ), interpolation=cv2.INTER_NEAREST).astype(bool)
    mm = {k: cv2.resize(m, (SZ, SZ), interpolation=cv2.INTER_AREA) for k, m in mm.items()}
    return x, mm, fg
PREP = {v: [prepare(it, v) for it in LS] for v in ("raw", "crop", "clahe", "ben", "clahe_ben")}

# ------------------------------------------------------------------ explainers -----------------------------------------------------
class Expl:
    def __init__(self, name, path):
        kw = dict(img_size=SZ) if "vit" in name else {}
        self.m = timm.create_model(name, pretrained=False, num_classes=5, **kw); self.m.load_state_dict(torch.load(path, map_location="cpu")); self.m.to(dev).eval()
        cfg = self.m.pretrained_cfg; self.mean = torch.tensor(cfg["mean"], device=dev).view(1, 3, 1, 1); self.std = torch.tensor(cfg["std"], device=dev).view(1, 3, 1, 1)
        self.vit = "vit" in name; layer = self.m.blocks[-1].norm1 if self.vit else (self.m.layer4 if "resnet" in name else self.m.blocks[-1])
        layer.register_forward_hook(self._fh); self.attns = []; self.cap = False   # attention is stored ONLY while computing rollout
        if self.vit:
            for blk in self.m.blocks: blk.attn.fused_attn = False; blk.attn.attn_drop.register_forward_hook(lambda mod, i, o: self.attns.append(i[0].detach()) if self.cap else None)
    def _fh(self, mod, inp, out):
        self.act = out
        if out.requires_grad: out.register_hook(lambda g: setattr(self, "grad", g))
    def inp(self, xb): return ((torch.from_numpy(xb).to(dev).permute(0, 3, 1, 2).float() / 255) - self.mean) / self.std
    def feat(self, t):
        if self.vit: n = int((t.shape[1] - 1) ** .5); return t[0, 1:].reshape(n, n, -1).permute(2, 0, 1)
        return t[0]
    @torch.no_grad()
    def predict(self, X): return torch.cat([self.m(self.inp(X[i:i + 32])).float().cpu() for i in range(0, len(X), 32)]).numpy()
    def gradcampp(self, xb):
        self.m.zero_grad(set_to_none=True); self.attns.clear(); out = self.m(self.inp(xb[None])); cls = int(out.argmax(1)); out[0, cls].backward()
        A, G = self.feat(self.act.detach()), self.feat(self.grad.detach()); g2, g3 = G ** 2, G ** 3
        alpha = g2 / (2 * g2 + A.sum((1, 2), keepdim=True) * g3 + 1e-7); w = (alpha * torch.relu(G)).sum((1, 2))
        return torch.relu((w[:, None, None] * A).sum(0)).cpu().numpy(), cls
    @torch.no_grad()
    def rollout(self, xb):
        self.attns.clear(); self.cap = True; self.m(self.inp(xb[None])); self.cap = False; N = self.attns[0].shape[-1]; R = torch.eye(N, device=dev)
        for A in self.attns: x = A[0].mean(0) + torch.eye(N, device=dev); R = (x / x.sum(-1, keepdim=True)) @ R
        n = int((N - 1) ** .5); return R[0, 1:].reshape(n, n).cpu().numpy()

# ------------------------------------------------------------------ metrics --------------------------------------------------------
def heat(cam, fg):
    H = cv2.resize(cam.astype(np.float32), (SZ, SZ), interpolation=cv2.INTER_LINEAR) * fg
    s = H.sum(); return H / s if s > 0 else fg / fg.sum()
def ring(fg):
    d = 2 * np.sqrt(fg.sum() / np.pi); k = int(0.05 * d) * 2 + 1
    return fg & ~cv2.erode(fg.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))).astype(bool)
KD = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
def score(H, mm, fg, rg):
    out = {}; union = np.clip(sum(mm[k] for k in LES), 0, 1) * fg; yx = np.unravel_index(H.argmax(), H.shape)
    for k, M in [("all", union)] + [(k, mm[k] * fg) for k in LES]:
        area = M.sum() / fg.sum()
        if area <= 0: continue
        e = float((H * M).sum()); out[k] = dict(energy=e, area=float(area), enrich=e / area, point=float(cv2.dilate((M >= .25).astype(np.uint8), KD)[yx] > 0))
    out["_shortcut"] = dict(border=float(H[rg].sum()), od=float((H * mm["OD"] * fg).sum())); return out
def baselines(fg, rg, mm, rng):
    yy, xx = np.mgrid[:SZ, :SZ]; cy, cx = yy[fg].mean(), xx[fg].mean(); sg = .25 * 2 * np.sqrt(fg.sum() / np.pi)
    cen = heat(np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * sg ** 2)), fg); res = {"centre": score(cen, mm, fg, rg)}
    runs = [score(heat(rng.random((12, 12)), fg), mm, fg, rg) for _ in range(20)]
    res["random"] = {k: {f: float(np.mean([r[k][f] for r in runs if k in r])) for f in runs[0][k]} for k in runs[0]}; return res

# ------------------------------------------------------------------ main loop ------------------------------------------------------
cells = []
for p in sorted(glob.glob(f"{a.runs}/*_best.pt")):
    g = RE.match(os.path.basename(p))
    if g: cells.append(dict(path=p, model=g["m"], variant=g["v"], seed=int(g["s"]), tag=os.path.basename(p)[:-8]))
print(len(cells), "checkpoints", flush=True)
rows, parity, examples = [], [], {}
rng = np.random.default_rng(0); BASE = {}
for v in PREP:
    BASE[v] = [baselines(fg, ring(fg), mm, rng) for (_, mm, fg) in PREP[v]]
for c in cells:
    m, v = c["model"], c["variant"]; ex = Expl(m, c["path"]); res = json.load(open(f"{c['path'][:-8]}.json")); z = np.load(f"{c['path'][:-8]}_logits.npz")
    C = np.load(f"{a.data}/cache/idrid_{v}_{SZ}.npz"); lp = ex.predict(C["images"]); agree_cache = float((lp.argmax(1) == z["ext"].argmax(1)).mean())
    X = np.stack([p[0] for p in PREP[v]]); lsp = ex.predict(X); idx = {h: i for i, h in enumerate(C["md5"])}
    agree_twin = float(np.mean([lsp[i].argmax() == lp[idx[it["md5"]]].argmax() for i, it in enumerate(LS) if it["md5"]]))
    parity.append(dict(tag=c["tag"], agree_cache_vs_saved_logits=agree_cache, agree_lesion_copy_vs_twin=agree_twin, idrid_qwk=res["external_idrid"]["qwk"]))
    for i, it in enumerate(LS):
        x, mm, fg = PREP[v][i]; rg = ring(fg); cam, cls = ex.gradcampp(x); methods = {"gradcampp": heat(cam, fg)}
        if ex.vit: methods["rollout"] = heat(ex.rollout(x), fg)
        if v == "raw" and c["seed"] == min(cc["seed"] for cc in cells): examples[(m, "gradcampp", i)] = methods["gradcampp"]; examples[(m, "rollout", i)] = methods.get("rollout")
        for meth, H in methods.items():
            sc = score(H, mm, fg, rg)
            for k in [k for k in sc if k != "_shortcut"]:
                rows.append(dict(model=m, variant=v, seed=c["seed"], method=meth, image=it["id"], grade=it["grade"], lesion=k, pred=cls, **sc[k], **sc["_shortcut"]))
    del ex; torch.cuda.empty_cache(); print("done", c["tag"], f"parity cache={agree_cache:.3f} twin={agree_twin:.3f}", flush=True)
# baselines as rows
for v in PREP:
    for i, it in enumerate(LS):
        for b, sc in BASE[v][i].items():
            for k in [k for k in sc if k != "_shortcut"]:
                rows.append(dict(model="baseline_" + b, variant=v, seed=0, method=b, image=it["id"], grade=it["grade"], lesion=k, pred=-1, **sc[k], **sc["_shortcut"]))
cols = ["model", "variant", "seed", "method", "image", "grade", "lesion", "pred", "energy", "area", "enrich", "point", "border", "od"]
with open(f"{a.out}/rqc_per_image.csv", "w", newline="") as f: w = csv.DictWriter(f, cols, extrasaction="ignore"); w.writeheader(); w.writerows(rows)
with open(f"{a.out}/rqc_parity_checks.csv", "w", newline="") as f: w = csv.DictWriter(f, list(parity[0])); w.writeheader(); w.writerows(parity)

# ------------------------------------------------------------------ statistics -----------------------------------------------------
imgs = [it["id"] for it in LS]; ii = {k: i for i, k in enumerate(imgs)}
def table(model, variant, method, lesion, field):
    """-> (n_seeds, n_images) array with NaN where the lesion type is absent from an image."""
    sd = sorted({r["seed"] for r in rows if r["model"] == model and r["variant"] == variant and r["method"] == method})
    T = np.full((len(sd), len(imgs)), np.nan)
    for r in rows:
        if r["model"] == model and r["variant"] == variant and r["method"] == method and r["lesion"] == lesion: T[sd.index(r["seed"]), ii[r["image"]]] = r[field]
    return sd, T
rngb = np.random.default_rng(1)
def boot(vec_fn, valid):
    """image-bootstrap of mean over valid images of a per-image vector."""
    ix = np.flatnonzero(valid); bs = rngb.integers(0, len(ix), (a.B, len(ix))); v = vec_fn(); return np.percentile(v[ix][bs].mean(1), [2.5, 97.5])
qwk = collections.defaultdict(list)
for p in parity: g = RE.match(p["tag"] + "_best.pt"); qwk[(g["m"], g["v"])].append(p["idrid_qwk"])
summ = []
for v in ("raw", "crop", "clahe", "ben", "clahe_ben"):
    for model, meth in [(m, "gradcampp") for m in MNAME] + [("vit_small_patch16_224", "rollout"), ("baseline_random", "random"), ("baseline_centre", "centre")]:
        for lesion in ["all"] + LES:
            sd, T = table(model, v, meth, lesion, "enrich")
            if not len(sd): continue
            per = np.nanmean(T, 0); valid = ~np.isnan(per); lo, hi = boot(lambda: per, valid)
            pt = table(model, v, meth, lesion, "point")[1]; bd = table(model, v, meth, lesion, "border")[1]; od = table(model, v, meth, lesion, "od")[1]; en = table(model, v, meth, lesion, "energy")[1]
            seedmeans = np.nanmean(T, 1)
            summ.append(dict(variant=v, model=model, method=meth, lesion=lesion, n_seeds=len(sd), n_images=int(valid.sum()), enrichment=np.nanmean(per), enr_ci_lo=lo, enr_ci_hi=hi,
                             enr_seed_sd=seedmeans.std(ddof=1) if len(sd) > 1 else np.nan, enr_median=np.nanmedian(per), energy=np.nanmean(en), pointing=np.nanmean(pt),
                             border_mass=np.nanmean(bd), od_mass=np.nanmean(od), idrid_qwk=np.mean(qwk[(model, v)]) if (model, v) in qwk else np.nan))
with open(f"{a.out}/rqc_summary.csv", "w", newline="") as f:
    w = csv.DictWriter(f, list(summ[0])); w.writeheader(); [w.writerow({k: (round(x, 4) if isinstance(x, float) else x) for k, x in r.items()}) for r in summ]
# comparisons: (A) model vs each baseline, (B) architecture pairs under Grad-CAM++ (+ ViT rollout vs ViT Grad-CAM++ and vs CNNs)
def cmp(v, A, mA, B, mB, lesion="all"):
    sa, Ta = table(A, v, mA, lesion, "enrich"); sb, Tb = table(B, v, mB, lesion, "enrich")
    if not len(sa) or not len(sb): return None
    da, db = np.nanmean(Ta, 0), np.nanmean(Tb, 0); valid = ~np.isnan(da) & ~np.isnan(db); d = da - db; lo, hi = boot(lambda: d, valid)
    out = dict(variant=v, lesion=lesion, A=f"{A}:{mA}", B=f"{B}:{mB}", delta_enrich=float(np.nanmean(d[valid])), ci_lo=lo, ci_hi=hi, n_images=int(valid.sum()), seeds_A=len(sa), seeds_B=len(sb))
    common = sorted(set(sa) & set(sb))
    if len(common) > 1 and not (A.startswith("baseline") or B.startswith("baseline")):
        ds = np.array([np.nanmean(Ta[sa.index(s)][valid] - Tb[sb.index(s)][valid]) for s in common]); tq = tdist.ppf(.975, len(ds) - 1); se = ds.std(ddof=1) / np.sqrt(len(ds))
        out.update(seed_lo=ds.mean() - tq * se, seed_hi=ds.mean() + tq * se, n_common_seeds=len(common))
    elif len(common) > 1:   # vs a baseline: seed spread of the model's own mean
        ds = np.array([np.nanmean(Ta[sa.index(s)][valid]) for s in common]) - float(np.nanmean(Tb[0][valid])); tq = tdist.ppf(.975, len(ds) - 1); se = ds.std(ddof=1) / np.sqrt(len(ds))
        out.update(seed_lo=ds.mean() - tq * se, seed_hi=ds.mean() + tq * se, n_common_seeds=len(common))
    qa, qb = qwk.get((A, v)), qwk.get((B, v)); out["delta_idrid_qwk"] = (np.mean(qa) - np.mean(qb)) if qa and qb else np.nan
    out["qwk_matched"] = bool(abs(out["delta_idrid_qwk"]) < .03) if not np.isnan(out["delta_idrid_qwk"]) else ""
    ex = lambda lo_, hi_: bool(lo_ > 0 or hi_ < 0); out["image_ci_excl0"] = ex(lo, hi); out["seed_ci_excl0"] = ex(out.get("seed_lo", np.nan), out.get("seed_hi", np.nan)) if "seed_lo" in out else ""
    return out
cmps = []
for v in ("raw", "crop", "clahe", "ben", "clahe_ben"):
    for m in MNAME:
        for b in ("baseline_random", "baseline_centre"): cmps.append(cmp(v, m, "gradcampp", b, b.split("_")[1]))
    cmps.append(cmp(v, "vit_small_patch16_224", "rollout", "baseline_random", "random")); cmps.append(cmp(v, "vit_small_patch16_224", "rollout", "baseline_centre", "centre"))
    for A, B in [("vit_small_patch16_224", "resnet50"), ("vit_small_patch16_224", "mobilenetv3_large_100"), ("resnet50", "mobilenetv3_large_100")]: cmps.append(cmp(v, A, "gradcampp", B, "gradcampp"))
    cmps.append(cmp(v, "vit_small_patch16_224", "rollout", "vit_small_patch16_224", "gradcampp"))
    for A, B in [("vit_small_patch16_224", "resnet50"), ("vit_small_patch16_224", "mobilenetv3_large_100")]: cmps.append(cmp(v, A, "rollout", B, "gradcampp"))
cmps = [c for c in cmps if c]
if cmps:
    ck = sorted({k for c in cmps for k in c}, key=lambda k: ["variant", "lesion", "A", "B"].index(k) if k in ["variant", "lesion", "A", "B"] else 9)
    with open(f"{a.out}/rqc_comparisons.csv", "w", newline="") as f:
        w = csv.DictWriter(f, ck); w.writeheader(); [w.writerow({k: (round(x, 4) if isinstance(x, float) else x) for k, x in c.items()}) for c in cmps]

# ------------------------------------------------------------------ figures --------------------------------------------------------
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": .6, "axes.axisbelow": True})
vs = [v for v in ("raw", "crop", "clahe", "ben", "clahe_ben") if any(s["variant"] == v for s in summ)]
if vs:
    fig, ax = plt.subplots(figsize=(8.2, 3.6)); labs = [(m, "gradcampp") for m in MNAME] + [("vit_small_patch16_224", "rollout")]; names = [MNAME[m] + (" (rollout)" if me == "rollout" else " (Grad-CAM++)") for m, me in labs]
    COL = {"raw": "#257de0", "crop": "#f47230", "clahe": "#00b894", "ben": "#f2a600", "clahe_ben": "#ee7fac"}; MK = {"raw": "o", "crop": "s", "clahe": "^", "ben": "D", "clahe_ben": "v"}
    for i, v in enumerate(vs):
        for j, (m, me) in enumerate(labs):
            r = [s for s in summ if s["variant"] == v and s["model"] == m and s["method"] == me and s["lesion"] == "all"]
            if r: x = j + (i - (len(vs) - 1) / 2) * .13; ax.vlines(x, r[0]["enr_ci_lo"], r[0]["enr_ci_hi"], color=COL[v], lw=1.6); ax.plot(x, r[0]["enrichment"], MK[v], color=COL[v], ms=6, mec="white", mew=1, label=v if j == 0 else None, zorder=3)
    for b, ls_, lab in (("random", ":", "random map"), ("centre", "--", "centre prior")):
        r = [s for s in summ if s["model"] == "baseline_" + b and s["lesion"] == "all"]
        if r: ax.axhline(np.mean([s["enrichment"] for s in r]), color=INK2, lw=1, ls=ls_); ax.text(len(labs) - .45, np.mean([s["enrichment"] for s in r]), " " + lab, va="center", fontsize=7.5, color=INK2)
    ax.axhline(1, color=INK, lw=.8); ax.text(len(labs) - .45, 1, " uniform = 1", va="center", fontsize=7.5, color=INK)
    ax.set_xticks(range(len(labs))); ax.set_xticklabels(names); ax.set_ylabel("lesion enrichment (all lesion types)"); ax.grid(axis="x", visible=False); ax.legend(frameon=False, ncol=5, loc="lower left", bbox_to_anchor=(0, 1.02), fontsize=8)
    ax.set_xlim(-.5, len(labs) + .15); fig.savefig(f"{a.out}/fig5_rqc_enrichment.png", dpi=300, bbox_inches="tight"); fig.savefig(f"{a.out}/fig5_rqc_enrichment.pdf", bbox_inches="tight"); plt.close(fig)
if examples:
    sel = sorted(range(len(LS)), key=lambda i: -sum(PREP["raw"][i][1][k].sum() for k in LES))[:: max(1, len(LS) // 4)][:4]
    cols_ = ["image", "mask"] + [f"{MNAME[m]}\nGrad-CAM++" for m in MNAME if (m, "gradcampp", sel[0]) in examples] + (["ViT-S/16\nrollout"] if examples.get(("vit_small_patch16_224", "rollout", sel[0])) is not None else [])
    fig, axs = plt.subplots(len(sel), len(cols_), figsize=(1.9 * len(cols_), 1.9 * len(sel)))
    for r, i in enumerate(sel):
        x, mm, fg = PREP["raw"][i]; union = np.clip(sum(mm[k] for k in LES), 0, 1)
        panels = [x, None] + [examples[(m, "gradcampp", i)] for m in MNAME if (m, "gradcampp", i) in examples] + ([examples[("vit_small_patch16_224", "rollout", i)]] if examples.get(("vit_small_patch16_224", "rollout", i)) is not None else [])
        for c_, (ax, pnl) in enumerate(zip(axs[r], panels)):
            ax.axis("off")
            if c_ == 0: ax.imshow(x)
            elif c_ == 1: ax.imshow(x); ax.contour(union > .25, levels=[.5], colors=["#00e5ff"], linewidths=.7)
            else: ax.imshow(x); ax.imshow(pnl, cmap="magma", alpha=.55, vmin=0, vmax=np.percentile(pnl, 99.5)); ax.contour(union > .25, levels=[.5], colors=["#00e5ff"], linewidths=.5)
            if r == 0: ax.set_title(cols_[c_], fontsize=7.5)
    fig.savefig(f"{a.out}/fig6_rqc_examples.png", dpi=250, bbox_inches="tight"); plt.close(fig)
print("wrote", a.out)
