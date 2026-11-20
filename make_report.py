"""Step 3: aggregate results/ -> comparison tables (CSV / Markdown / LaTeX), significance tests and figures.
   python make_report.py --results results --protocol lopo --reference rf"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

METRICS = [("raw.auroc", "AUROC"), ("raw.auprc", "AUPRC"), ("post.sensitivity", "Sens"), ("post.specificity", "Spec"),
           ("post.balanced_acc", "BalAcc"), ("post.f1", "F1"), ("post.mcc", "MCC"), ("event.event_sensitivity", "EvSens"),
           ("event.fa_per_hour", "FA/h"), ("event.latency_mean_s", "Lat(s)")]


def get(d, path):
    for k in path.split("."):
        d = d[k]
    return d


def load(results, protocol):
    rows = []
    for fj in Path(results, protocol).glob("*/seed*/*/fold.json"):
        r = json.loads(fj.read_text())
        row = dict(variant=r["variant"], seed=r["seed"], fold=r["fold"], params=r.get("n_params", 0),
                   train_s=r.get("train_seconds", 0))
        for p, n in METRICS:
            row[n] = get(r, p)
        for k in ("tp", "tn", "fp", "fn"):
            row[k] = r["post"][k]
        row["n_seizures"], row["n_detected"], row["n_fa"], row["hours"] = (r["event"][k] for k in ("n_seizures", "n_detected", "n_false_alarms", "hours"))
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--protocol", default="lopo")
    ap.add_argument("--reference", default="rf", help="variant used as reference for Wilcoxon tests")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = Path(a.out or Path(a.results) / f"report_{a.protocol}"); out.mkdir(parents=True, exist_ok=True)
    df = load(a.results, a.protocol)
    if df.empty:
        raise SystemExit("no results found")
    df.to_csv(out / "per_fold_results.csv", index=False)
    names = [n for _, n in METRICS]
    per_patient = df.groupby(["variant", "fold"])[names].mean().reset_index()      # average seeds first
    per_patient.to_csv(out / "per_patient_results.csv", index=False)

    rows = []
    ref = per_patient[per_patient.variant == a.reference].set_index("fold") if a.reference in set(per_patient.variant) else None
    for v, g in per_patient.groupby("variant"):
        row = dict(Variant=v, Folds=len(g))
        for n in names:
            row[n] = f"{g[n].mean():.3f} ± {g[n].std():.3f}" if n != "Lat(s)" else f"{g[n].mean():.1f}"
        sub = df[df.variant == v]
        row["Pooled FA/h"] = f"{sub.n_fa.sum() / max(sub.hours.sum(), 1e-9):.2f}"
        row["Seizures detected"] = f"{int(sub.n_detected.sum())}/{int(sub.n_seizures.sum())}"
        if ref is not None and v != a.reference:
            from scipy.stats import wilcoxon
            m = g.set_index("fold").join(ref[["AUPRC"]], rsuffix="_ref", how="inner")
            try:
                row["p(AUPRC vs ref)"] = f"{wilcoxon(m['AUPRC'], m['AUPRC_ref']).pvalue:.3f}" if len(m) >= 6 else "n<6"
            except ValueError:
                row["p(AUPRC vs ref)"] = "n/a"
        rows.append(row)
    tab = pd.DataFrame(rows).sort_values("Variant")
    tab.to_csv(out / "summary_table.csv", index=False)
    try:
        md = tab.to_markdown(index=False)
    except ImportError:                                    # tabulate not installed
        md = tab.to_string(index=False)
    (out / "summary_table.md").write_text(md)
    (out / "summary_table.tex").write_text(tab.to_latex(index=False, escape=True))
    print(tab.to_string(index=False))

    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    order = tab.Variant.tolist()
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for k, (n, t) in enumerate([("AUPRC", "AUPRC (per unseen patient)"), ("EvSens", "Event sensitivity")]):
        data = [per_patient[per_patient.variant == v][n].dropna().values for v in order]
        try:
            ax[k].boxplot(data, tick_labels=order, showmeans=True)
        except TypeError:                                  # matplotlib < 3.9
            ax[k].boxplot(data, labels=order, showmeans=True)
        ax[k].set_title(t)
        ax[k].tick_params(axis="x", rotation=60); ax[k].grid(alpha=.3)
    plt.tight_layout(); plt.savefig(out / "comparison_boxplots.png", dpi=200); plt.close()

    # per-patient heat-map of AUPRC
    piv = per_patient.pivot(index="variant", columns="fold", values="AUPRC")
    fig, ax = plt.subplots(figsize=(max(6, 0.45 * piv.shape[1] + 2), 0.4 * piv.shape[0] + 2))
    im = ax.imshow(piv.values, aspect="auto", vmin=0, vmax=1, cmap="viridis")
    ax.set_xticks(range(piv.shape[1])); ax.set_xticklabels(piv.columns, rotation=90); ax.set_yticks(range(piv.shape[0])); ax.set_yticklabels(piv.index)
    plt.colorbar(im, label="AUPRC"); plt.tight_layout(); plt.savefig(out / "per_patient_auprc_heatmap.png", dpi=200); plt.close()

    # explainability of the proposed model: electrode gate + learned connectivity (seizure vs non-seizure)
    from seizure.data.chbmit import COMMON_CHANNELS
    for v in ("neurotrans",):
        acc = {"seizure": [], "non_seizure": []}; conn = {"seizure": [], "non_seizure": []}
        for fj in Path(a.results, a.protocol, v).glob("seed*/*/fold.json"):
            ex = json.loads(fj.read_text()).get("explain", {})
            for c in acc:
                if c in ex and "w" in ex[c]:
                    acc[c].append(ex[c]["w"]); conn[c].append(np.array(ex[c]["conn"]).reshape(len(COMMON_CHANNELS), -1))
        if acc["seizure"]:
            fig, ax = plt.subplots(1, 3, figsize=(17, 4.5))
            x = np.arange(len(COMMON_CHANNELS))
            ax[0].bar(x - .2, np.mean(acc["non_seizure"], 0), .4, label="non-seizure"); ax[0].bar(x + .2, np.mean(acc["seizure"], 0), .4, label="seizure")
            ax[0].set_xticks(x); ax[0].set_xticklabels(COMMON_CHANNELS, rotation=90); ax[0].set_title("SMH-CCA electrode gate"); ax[0].legend()
            for k, c in enumerate(("non_seizure", "seizure")):
                m = ax[k + 1].imshow(np.mean(conn[c], 0), cmap="magma"); ax[k + 1].set_title(f"learned connectivity ({c})")
                ax[k + 1].set_xticks(x); ax[k + 1].set_xticklabels(COMMON_CHANNELS, rotation=90, fontsize=6); ax[k + 1].set_yticks(x); ax[k + 1].set_yticklabels(COMMON_CHANNELS, fontsize=6)
                plt.colorbar(m, ax=ax[k + 1])
            plt.tight_layout(); plt.savefig(out / "explain_spatial_attention.png", dpi=200); plt.close()
    print("\nReport written to", out)


if __name__ == "__main__":
    main()
