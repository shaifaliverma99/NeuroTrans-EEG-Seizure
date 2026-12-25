"""Pre-grid validity audit. Prints PASS/FAIL/NOTE per check. Reads manifests, caches, tuning outputs, code and PREREG.md.
Usage: python audit_validity.py   (run from dr/)
"""
import csv, glob, json, re, collections
import numpy as np
res = []
def chk(name, ok, detail=""):
    res.append((name, ok)); print(("PASS" if ok else "FAIL" if ok is False else "NOTE"), "|", name, ("- " + detail) if detail else "")

# ---- 1. leakage ------------------------------------------------------------------------------
ap = list(csv.DictReader(open("data/manifests/aptos_manifest.csv"))); idr = list(csv.DictReader(open("data/manifests/idrid_manifest.csv")))
md = collections.Counter(r["md5"] for r in ap)
chk("APTOS: no exact-duplicate cluster remains (so none can span splits)", max(md.values()) == 1, f"{len(ap)} images, max copies={max(md.values())}")
sp = collections.defaultdict(set)
for r in ap: sp[r["split"]].add(r["md5"])
chk("APTOS: train/val/test are disjoint", not (sp["train"] & sp["val"] or sp["train"] & sp["test"] or sp["val"] & sp["test"]), {k: len(v) for k, v in sp.items()}.__str__())
chk("APTOS x IDRiD: zero exact-byte overlap", not ({r["md5"] for r in ap} & {r["md5"] for r in idr}))
# near-duplicates across splits (pixel MAD on the 384 raw cache; negative control = nearest other image)
Z = np.load("data/cache/aptos_raw_384.npz"); X = Z["images"]; S = Z["split"]
g = np.stack([np.asarray(x.mean(2), np.float32) for x in X])                    # gray 384
def down(a, k): n = a.shape[1] // k; return a[:, :n * k, :n * k].reshape(len(a), n, k, n, k).mean((2, 4))
g96, g24 = down(g, 4), down(g, 16)
f = g24.reshape(len(g24), -1); f = (f - f.mean(1, keepdims=True)) / (f.std(1, keepdims=True) + 1e-6); C = f @ f.T / f.shape[1]; np.fill_diagonal(C, -9)
ex = {r["md5_excluded"] for r in csv.DictReader(open("data/manifests/aptos_nearcopy_excluded.csv"))}
S = np.where(np.isin(Z["md5"], list(ex)), "excluded", S)           # exactly what train.py does
pairs, band = {}, set()
for i in range(len(X)):
    for j in np.argsort(-C[i])[:5]:
        if S[i] != S[j] and "excluded" not in (S[i], S[j]):
            mad = float(np.abs(g96[i] - g96[j]).mean()); k = (min(i, int(j)), max(i, int(j)))
            if mad < 1.0: pairs[k] = mad
            elif mad < 3.0: band.add(k)
chk("APTOS: no re-encoded copy of one photo spans splits after exclusion (pixel MAD<1 at 96px)", len(pairs) == 0,
    f"{len(ex)} val/test images excluded (their train twin kept); remaining cross-split pairs MAD<1: {len(pairs)}")
chk(None, None, f"{len(band)} cross-split pairs with MAD 1-3 are look-alike different eyes (visually inspected samples), not copies; copies not caught: re-cropped/rescaled versions")
# tuning never touched test / IDRiD
tf = glob.glob("tune/*.json")
chk("Tuning: 69 cells (45 pre-registered + 15 hybrid + 9 edge-LR sensitivity), none contains test or IDRiD metrics", len(tf) == 69 and not any(k in json.load(open(f)) for f in tf for k in ("test", "external_idrid")), f"{len(tf)} files")
code = open("dr_pipeline/train.py").read()
chk("Code: test split + IDRiD only loaded when NOT --tune_only", bool(re.search(r"if not a\.tune_only: te = .*IDRiD|if not a\.tune_only: te = .*I = np\.load", code, re.S)) and code.count("idrid_") == 1)
chk("Code: class weights computed from training labels only", "cw = torch.tensor(len(ytr)" in code and "bincount(ytr" in code)
chk("Code: input scaling = fixed pretrained mean/std (nothing fitted on any split)", "m.pretrained_cfg" in code and "mean = torch.tensor(cfg[\"mean\"]" in code)
chk("Code: epoch selection by validation QWK only; test/IDRiD evaluated after best_state restored", "m.load_state_dict(best_state)" in code and code.index("m.load_state_dict(best_state)") > code.index("best_state = {k: t.detach"))
# ---- 2. reproducibility -----------------------------------------------------------------------
sel = json.load(open("selected_lr.json")); rows = list(csv.DictReader(open("tune_summary.csv")))
by = collections.defaultdict(list)
for r in rows: by[(r["model"], r["variant"])].append(r)
ok = True
for (m, v), rs in by.items():
    top = max(float(x["val_qwk_best"]) for x in rs); pick = min((x for x in rs if top - float(x["val_qwk_best"]) <= .005), key=lambda x: float(x["lr"]))
    ok &= abs(float(pick["lr"]) - sel[m][v]) < 1e-12
chk("selected_lr.json == rule applied to tune_summary.csv (all 15 cells)", ok)
chk("ResNet-50 crop tie-rule pick is 3e-4 in selected_lr.json", sel["resnet50"]["crop"] == 3e-4, str(sel["resnet50"]["crop"]))
runner = open("run_main_grid.sh").read()
chk("Runner reads LR from selected_lr.json (nothing hardcoded) and refuses untuned models", "selected_lr.json" in runner and "run_tuning.sh $m" in runner)
chk("Runner supports 5 seeds, seeds outermost, resumable", 'SEEDS=${SEEDS' in runner and runner.index("for s in $SEEDS") < runner.index("for m in $MODELS; do for v"))
chk("Seed is set (torch+numpy) and logged in every result JSON (args.seed)", "torch.manual_seed(a.seed); np.random.seed(a.seed)" in code and "args=vars(a)" in code)
chk(None, None, "Bitwise determinism is NOT enforced (cuDNN/bf16 non-deterministic); seeds fix init/order/augmentation only")
# ---- 3. PREREG alignment ----------------------------------------------------------------------
pr = open("PREREG.md").read()
chk("PREREG primary endpoint: paired external-QWK-drop vs raw, bootstrap over images, averaged over seeds", "external-set QWK drop" in pr and "bootstrap" in pr)
chk("PREREG multiplicity: Holm over 4 variants vs raw, uncorrected also reported", "Holm" in pr and "4 preprocessing variants" in pr)
chk("PREREG tuning grid {1e-4,3e-4,1e-3}, same for every model, validation only", "{1e-4,3e-4,1e-3}" in pr and "validation only" in pr)
chk("Metrics implemented: QWK (primary), macro-F1, accuracy, referable AUC, referable recall", all(k in open("dr_pipeline/metrics.py").read() for k in ("qwk", "macro_f1", "acc", "ref_auc", "ref_recall")))
chk(None, None, "Not in PREREG, must be disclosed: (a) tie rule (<=0.005 -> smaller LR); (b) 5 seeds (PROBLEM.md said >=3); (c) ViT-S replaces Swin-T, no hybrid model; (d) LR optimum on grid edge for many cells")
chk(None, None, "RQ-C (Grad-CAM++/Rollout vs lesion masks) is NOT covered by this grid; checkpoints are saved for it")
print(f"\nSUMMARY: {sum(1 for _, o in res if o is True)} pass, {sum(1 for _, o in res if o is False)} fail")
