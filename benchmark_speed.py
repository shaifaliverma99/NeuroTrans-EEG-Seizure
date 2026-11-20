"""Measure parameters, model size and inference latency of any variant on THIS machine (CPU / any NVIDIA GPU).
   python benchmark_speed.py --variants neurotrans setcn_bigru cnn1d"""
import argparse
import time

import torch

from seizure.config import load_config
from seizure.models.registry import VARIANTS, build_model
from seizure.training.trainer import autocast_ctx, device_summary, get_device, precision_of, setup_backend

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/default.yaml")
ap.add_argument("--set", action="append", default=[])
ap.add_argument("--variants", nargs="+", default=["neurotrans"])
ap.add_argument("--batch", type=int, default=256)
a = ap.parse_args()
cfg = load_config(a.config, a.set)
dev = get_device(cfg); setup_backend(cfg, dev); prec = precision_of(cfg, dev)
print("Device:", device_summary(dev), "| precision:", prec)
T = int(cfg.data.fs * cfg.data.window_sec)
nf = 9 * 18 + 1
print(f"{'variant':20s} {'params(M)':>10s} {'size(MB)':>9s} {'ms/window b=1':>14s} {'windows/s b=%d' % a.batch:>16s}")
for v in a.variants:
    m = build_model(v, cfg, 18, nf, 10).to(dev).eval()
    n = sum(p.numel() for p in m.parameters())
    def run(b):
        x, f = torch.randn(b, 18, T, device=dev), torch.randn(b, nf, device=dev)
        with torch.no_grad(), autocast_ctx(dev, prec):
            m(x, f)
    def timeit(b, it):
        for _ in range(3): run(b)
        if dev.type == "cuda": torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(it): run(b)
        if dev.type == "cuda": torch.cuda.synchronize()
        return (time.perf_counter() - t) / it
    t1 = timeit(1, 30); tb = timeit(a.batch, 5)
    print(f"{v:20s} {n / 1e6:10.3f} {n * 4 / 2**20:9.2f} {t1 * 1e3:14.2f} {a.batch / tb:16.0f}")
