"""Summarise LR tuning from tune/*.json (validation QWK only). Writes tune_summary.csv and selected_lr.json.
Selection: highest best-epoch val QWK per (model, variant). Ties within 0.005 -> the smaller LR (more conservative).
Usage: python summarize_tuning.py
"""
import glob, json, csv, collections
rows = []
for f in sorted(glob.glob("tune/*.json")):
    r = json.load(open(f)); a = r["args"]
    if not any(abs(a["lr"] - g) < 1e-12 for g in (1e-4, 3e-4, 1e-3)): continue   # extended-grid sensitivity runs are analysed separately
    rows.append(dict(model=a["model"], variant=a["variant"], lr=a["lr"], seed=a["seed"], val_qwk_best=round(r["val_qwk_best"], 4),
                     best_epoch=r["best_epoch"], final_epoch_val_qwk=round(r["curves"][-1]["val_qwk"], 4), train_seconds=round(r["train_seconds"])))
with open("tune_summary.csv", "w", newline="") as f:
    w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
g = collections.defaultdict(list)
for r in rows: g[(r["model"], r["variant"])].append(r)
sel = {}
for (m, v), rs in sorted(g.items()):
    top = max(x["val_qwk_best"] for x in rs)
    pick = min((x for x in rs if top - x["val_qwk_best"] <= 0.005), key=lambda x: x["lr"])
    sel.setdefault(m, {})[v] = pick["lr"]
    print(f"{m:24s} {v:10s} " + "  ".join(f"lr{x['lr']:g}={x['val_qwk_best']:.4f}" for x in sorted(rs, key=lambda x: x['lr'])) + f"  -> {pick['lr']:g}")
json.dump(sel, open("selected_lr.json", "w"), indent=1)
