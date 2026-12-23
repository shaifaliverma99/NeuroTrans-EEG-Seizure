"""Edge-LR sensitivity (EXPLORATORY, validation only, seed 0). For each cell whose pre-registered selection was on the grid edge, compare val QWK at one step
beyond the grid (3e-3 or 3e-5) with the selected value. Does not alter selected_lr.json. Writes tune_ext_summary.csv. Run from dr/."""
import csv, glob, json
sel = json.load(open("selected_lr.json")); base = {}
for r in csv.DictReader(open("tune_summary.csv")): base[(r["model"], r["variant"], float(r["lr"]))] = float(r["val_qwk_best"])
rows = []
for f in sorted(glob.glob("tune/*.json")):
    r = json.load(open(f)); g = r["args"]
    if abs(g["lr"] - 3e-3) > 1e-12 and abs(g["lr"] - 3e-5) > 1e-12: continue
    m, v = g["model"], g["variant"]; s = sel[m][v]; b = base[(m, v, s)]
    rows.append(dict(model=m, variant=v, selected_lr=s, val_qwk_selected=round(b, 4), ext_lr=g["lr"], val_qwk_ext=round(r["val_qwk_best"], 4), delta=round(r["val_qwk_best"] - b, 4)))
with open("tune_ext_summary.csv", "w", newline="") as f: w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows: print(f"{r['model'][:22]:22s} {r['variant']:9s} sel {r['selected_lr']:g}: {r['val_qwk_selected']:.4f} | ext {r['ext_lr']:g}: {r['val_qwk_ext']:.4f} | delta {r['delta']:+.4f}")
d = [r["delta"] for r in rows]; print(f"\n{len(rows)} cells; mean delta {sum(d)/len(d):+.4f}; max gain {max(d):+.4f}; cells where ext LR is better by >0.005 (the tie rule's margin): {sum(x > .005 for x in d)}")
