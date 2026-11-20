"""python make_synthetic_data.py --out ./synthetic_chbmit   (smoke-test data only!)"""
import argparse

from seizure.synthetic import make_synthetic_chbmit

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="synthetic_chbmit")
    ap.add_argument("--patients", type=int, default=5)
    ap.add_argument("--seconds", type=int, default=240)
    a = ap.parse_args()
    print("written to", make_synthetic_chbmit(a.out, a.patients, 4, a.seconds))
