"""Post-training quantization benchmark: FP32 vs FP16 vs INT8 for one checkpoint per model (variant=crop, seed=0, chosen a priori, not by test score).
 FP32 : ONNX Runtime, CPU.            INT8 : ONNX Runtime static QDQ quantization (calibrated on 128 APTOS-TRAIN images), CPU.
 FP16 : PyTorch half precision on the GPU (accuracy + size; ORT has no usable CPU FP16 path here). Its latency is GPU time, NOT comparable to the CPU rows.
Latency = batch 1, ONE CPU thread, 10 warm-up + 50 timed runs, measured in a fresh subprocess (also gives resident memory). This is a SIMULATED edge
condition on a server CPU, not a measurement on a real edge device.
Accuracy: APTOS test (near-copies excluded as in train.py) and IDRiD (zero-shot).
Usage: python quantize_bench.py DATA_DIR [--models a,b,c] [--variant crop] [--seed 0]
       python quantize_bench.py --bench MODEL.onnx   (internal: prints JSON latency/RSS)
"""
import argparse, csv, glob, json, os, subprocess, sys, time
import numpy as np

if len(sys.argv) > 2 and sys.argv[1] == "--bench":           # ---- isolated latency/RSS probe -------------------------------------------------------
    import onnxruntime as ort, psutil
    so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
    base = psutil.Process().memory_info().rss
    s = ort.InferenceSession(sys.argv[2], so, providers=["CPUExecutionProvider"]); x = np.random.rand(1, 3, 384, 384).astype(np.float32)
    for _ in range(10): s.run(None, {s.get_inputs()[0].name: x})
    t = []
    for _ in range(50): t0 = time.perf_counter(); s.run(None, {s.get_inputs()[0].name: x}); t.append((time.perf_counter() - t0) * 1000)
    print(json.dumps(dict(median_ms=float(np.median(t)), p95_ms=float(np.percentile(t, 95)), rss_mb=(psutil.Process().memory_info().rss) / 2 ** 20, rss_delta_mb=(psutil.Process().memory_info().rss - base) / 2 ** 20)))
    sys.exit(0)

import torch, timm
import onnxruntime as ort
from onnxruntime.quantization import quantize_static, CalibrationDataReader, QuantFormat, QuantType, CalibrationMethod
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from metrics import evaluate

ap = argparse.ArgumentParser(); ap.add_argument("data"); ap.add_argument("--models", default="mobilenetv3_large_100,hybrid_mnv3_tf,resnet50,vit_small_patch16_224")
ap.add_argument("--variant", default="crop"); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out", default="quant"); ap.add_argument("--size", type=int, default=384)
a = ap.parse_args(); SZ = a.size; os.makedirs(a.out, exist_ok=True)
A = np.load(f"{a.data}/cache/aptos_{a.variant}_{SZ}.npz"); I = np.load(f"{a.data}/cache/idrid_{a.variant}_{SZ}.npz")
import csv as _csv
import csv
ex = {r["md5_excluded"] for r in _csv.DictReader(open(f"{a.data}/manifests/aptos_nearcopy_excluded.csv"))}
split = A["split"].copy(); split[np.isin(A["md5"], list(ex))] = "excluded"
Xte, yte = A["images"][split == "test"], A["labels"][split == "test"]; Xtr = A["images"][split == "train"]; Xva, yva = A["images"][split == "val"], A["labels"][split == "val"]
calib = Xtr[np.random.default_rng(0).choice(len(Xtr), 128, replace=False)]
rows = list(csv.DictReader(open(f"{a.out}/quant_results.csv"))) if os.path.exists(f"{a.out}/quant_results.csv") else []   # resume: keep finished models
done_models = {r["model"] for r in rows}

def build(name, ckpt):
    if name == "hybrid_mnv3_tf":
        from hybrid import Hybrid; m = Hybrid(pretrained=False, size=SZ)
    else: m = timm.create_model(name, pretrained=False, num_classes=5, **(dict(img_size=SZ) if "vit" in name else {}))
    m.load_state_dict(torch.load(ckpt, map_location="cpu")); m.eval()
    for mod in m.modules():
        if hasattr(mod, "fused_attn"): mod.fused_attn = False       # exportable explicit attention
    return m
def norm(X, cfg): return ((X.astype(np.float32) / 255 - np.array(cfg["mean"], np.float32)) / np.array(cfg["std"], np.float32)).transpose(0, 3, 1, 2).copy()
class Reader(CalibrationDataReader):
    def __init__(self, X, cfg, name): self.it = iter([{name: norm(x[None], cfg)} for x in X])
    def get_next(self): return next(self.it, None)
def ort_logits(path, X, cfg):
    s = ort.InferenceSession(path, providers=["CPUExecutionProvider"]); n = s.get_inputs()[0].name
    return np.concatenate([s.run(None, {n: norm(X[i:i + 16], cfg)})[0] for i in range(0, len(X), 16)])
def metr(le_a, le_i): return evaluate(yte, le_a), evaluate(I["labels"], le_i)
def bench(path):
    r = subprocess.run([sys.executable, "-I", os.path.abspath(__file__), "--bench", path], capture_output=True, text=True); return json.loads(r.stdout.strip().splitlines()[-1])

for name in a.models.split(","):
    if name in done_models: print("already done:", name); continue
    cks = sorted(glob.glob(f"runs/{name}_{a.variant}_lr*_s{a.seed}_best.pt"))
    if not cks: print("no checkpoint for", name); continue
    m = build(name, cks[0]); cfg = m.pretrained_cfg; onnx32 = f"{a.out}/{name}_fp32.onnx"
    torch.onnx.export(m, torch.randn(1, 3, SZ, SZ), onnx32, opset_version=17, input_names=["x"], output_names=["y"], dynamic_axes={"x": {0: "b"}, "y": {0: "b"}}, dynamo=False)
    onnx8 = f"{a.out}/{name}_int8.onnx"; cand = {}
    # INT8 setting chosen on VALIDATION QWK only: calibration {minmax, percentile} x quantised ops {all supported, Conv only (MatMul/attention stay FP32)}
    for cm, extra in (("minmax", {}), ("percentile", {"CalibPercentile": 99.99})):
        for opn, ops in (("all", None), ("conv", ["Conv"])):
            key = f"{cm}+{opn}"; pth = f"{a.out}/{name}_int8_{cm}_{opn}.onnx"
            quantize_static(onnx32, pth, Reader(calib, cfg, "x"), quant_format=QuantFormat.QDQ, activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, per_channel=True,
                            calibrate_method={"minmax": CalibrationMethod.MinMax, "percentile": CalibrationMethod.Percentile}[cm], extra_options=extra, op_types_to_quantize=ops)
            cand[key] = (evaluate(yva, ort_logits(pth, Xva, cfg))["qwk"], pth)
    best_cm = max(cand, key=lambda k: cand[k][0]); os.replace(cand[best_cm][1], onnx8)
    print(name, "INT8 candidates (val QWK):", {k: round(v[0], 4) for k, v in cand.items()}, "-> chosen", best_cm, flush=True)
    # FP32 / INT8 on ORT CPU
    res = {}
    for prec, path in (("fp32", onnx32), ("int8", onnx8)):
        ea, ei = metr(ort_logits(path, Xte, cfg), ort_logits(path, I["images"], cfg)); b = bench(path)
        res[prec] = dict(size_mb=os.path.getsize(path) / 2 ** 20, aptos=ea, idrid=ei, device="cpu-1thread", **b)
    # FP16 on GPU (PyTorch)
    mh = build(name, cks[0]).half().cuda(); mean = torch.tensor(cfg["mean"]).view(1, 3, 1, 1).cuda().half(); std = torch.tensor(cfg["std"]).view(1, 3, 1, 1).cuda().half()
    def gl(X):
        out = []
        with torch.no_grad():
            for i in range(0, len(X), 32): out.append(mh(((torch.from_numpy(X[i:i + 32]).cuda().permute(0, 3, 1, 2).half() / 255) - mean) / std).float().cpu())
        return torch.cat(out).numpy()
    ea, ei = metr(gl(Xte), gl(I["images"])); x1 = torch.randn(1, 3, SZ, SZ).cuda().half(); t = []
    with torch.no_grad():
        for _ in range(10): mh(x1)
        for _ in range(50): torch.cuda.synchronize(); t0 = time.perf_counter(); mh(x1); torch.cuda.synchronize(); t.append((time.perf_counter() - t0) * 1000)
    res["fp16"] = dict(size_mb=res["fp32"]["size_mb"] / 2, aptos=ea, idrid=ei, device="gpu", median_ms=float(np.median(t)), p95_ms=float(np.percentile(t, 95)), rss_mb=float("nan"), rss_delta_mb=float("nan"))
    for prec in ("fp32", "fp16", "int8"):
        r = res[prec]
        rows.append(dict(model=name, variant=a.variant, seed=a.seed, precision=prec + (f"({best_cm})" if prec == "int8" else ""), device=r["device"], size_mb=round(r["size_mb"], 2), aptos_qwk=round(r["aptos"]["qwk"], 4), aptos_acc=round(r["aptos"]["acc"], 4),
                         idrid_qwk=round(r["idrid"]["qwk"], 4), idrid_acc=round(r["idrid"]["acc"], 4), idrid_ref_recall=round(r["idrid"]["ref_recall"], 4),
                         aptos_qwk_change_vs_fp32=round(r["aptos"]["qwk"] - res["fp32"]["aptos"]["qwk"], 4), idrid_qwk_change_vs_fp32=round(r["idrid"]["qwk"] - res["fp32"]["idrid"]["qwk"], 4),
                         latency_ms_median=round(r["median_ms"], 2), latency_ms_p95=round(r["p95_ms"], 2), rss_mb=round(r["rss_mb"], 1)))
    print(name, {p: (round(res[p]["size_mb"], 1), round(res[p]["aptos"]["qwk"], 3), round(res[p]["median_ms"], 1)) for p in res}, flush=True)
    with open(f"{a.out}/quant_results.csv", "w", newline="") as f: w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
