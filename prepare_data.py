"""Step 1: preprocess CHB-MIT EDF files into a window cache (resumable).
   python prepare_data.py --config configs/default.yaml --set data.data_dir=/path/to/chbmit"""
import argparse

from seizure.config import load_config
from seizure.data.cache import build_cache

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--set", action="append", default=[], help="override, e.g. data.stride_sec=2.0")
    ap.add_argument("--patients", nargs="*", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config, a.set)
    build_cache(cfg, a.patients or "all")
