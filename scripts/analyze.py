"""Merge raw logs, compute metrics, statistics (Wilcoxon + Holm), tables and Figure 2."""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dse.search import LABELS, METHODS  # noqa: E402

PROPOSED = "diag_cbo"
WLS = ["resnet50_conv", "bert_ffn"]


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(p) - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


def main():
    df = pd.concat(pd.read_csv(f) for f in sorted(glob.glob(str(ROOT / "results/raw/*.csv"))))
    df = df.sort_values(["method", "workload", "seed", "iter"]).reset_index(drop=True)
    df.to_csv(ROOT / "results/master_log.csv", index=False)
    assert len(df) == 6 * 2 * 20 * 60, len(df)
    opt = json.loads((ROOT / "results/exact_optimum.json").read_text())

    run = df.groupby(["method", "workload", "seed"]).apply(
        lambda g: pd.Series(dict(vmr=100 * g.valid.mean(),
                                 best=g.edp.min() if g.valid.any() else np.nan)),
        include_groups=False).reset_index()
    out = []

    # ---- Table: valid mapping ratio, mean +- sd
    t6 = run.groupby(["method", "workload"]).vmr.agg(["mean", "std"]).unstack("workload")
    # ---- Table: best EDP median (IQR)
    def iqr(x):
        return f"{np.nanmedian(x):.3g} ({np.nanpercentile(x,25):.3g}-{np.nanpercentile(x,75):.3g})"
    t7 = run.groupby(["method", "workload"]).best.apply(iqr).unstack("workload")
    # ---- repair success
    prev_nv = df.groupby(["method", "workload", "seed"]).n_violations.shift(1)
    df["prev_nv"] = prev_nv
    rep = df[df.is_repair == 1]
    t5 = rep.groupby(["method", "workload"]).valid.agg(["sum", "count"])
    t5["pct"] = 100 * t5["sum"] / t5["count"]
    multi = rep[rep.prev_nv >= 2].groupby(["method", "workload"]).valid.agg(["sum", "count"])
    single = rep[rep.prev_nv == 1].groupby(["method", "workload"]).valid.agg(["sum", "count"])

    # ---- statistics: proposed vs others, paired by seed, Holm over 5 comparisons
    stat_rows = []
    for wl in WLS:
        for metric in ("vmr", "best"):
            ps, rows = [], []
            a = run[(run.method == PROPOSED) & (run.workload == wl)].sort_values("seed")[metric].values
            for m in METHODS:
                if m == PROPOSED:
                    continue
                b = run[(run.method == m) & (run.workload == wl)].sort_values("seed")[metric].values
                ok = ~(np.isnan(a) | np.isnan(b))
                try:
                    p = wilcoxon(a[ok], b[ok], alternative="two-sided").pvalue
                except ValueError:
                    p = 1.0
                ps.append(p)
                rows.append(dict(workload=wl, metric=metric, vs=m,
                                 median_diff=float(np.median(a[ok] - b[ok])), p_raw=p))
            for r, adj in zip(rows, holm(ps)):
                r["p_holm"] = adj
                stat_rows.append(r)
    stats = pd.DataFrame(stat_rows)
    stats.to_csv(ROOT / "results/stats_wilcoxon_holm.csv", index=False)

    # ---- gap to exact optimum
    gap = {wl: {m: float(np.nanmedian(run[(run.method == m) & (run.workload == wl)].best)
                 / opt[wl]["optimum"]["edp"]) for m in METHODS} for wl in WLS}
    pd.DataFrame(gap).to_csv(ROOT / "results/gap_to_optimum.csv")

    with open(ROOT / "results/tables.md", "w") as f:
        f.write("## Valid mapping ratio (%), mean +- sd over 20 seeds\n\n")
        f.write(t6.round(1).to_markdown() + "\n\n## Best valid EDP, median (IQR), uJ*cycles\n\n")
        f.write(t7.to_markdown() + "\n\n## Repair success (valid / attempts)\n\n")
        f.write(t5.round(1).to_markdown() + "\n\n### multi-violation attempts\n\n")
        f.write(multi.to_markdown() + "\n\n### single-violation attempts\n\n" + single.to_markdown())
        f.write("\n\n## Wilcoxon (proposed vs other), Holm over 5\n\n" + stats.round(4).to_markdown(index=False))
        f.write("\n\n## Median best EDP / exact optimum\n\n" + pd.DataFrame(gap).round(1).to_markdown())
        f.write(f"\n\nRuns without any valid design: {int(run.best.isna().sum())}\n")
    print(open(ROOT / "results/tables.md").read())

    # ---- Figure 2: median best-valid-EDP vs evaluation
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, wl, tag in zip(axs, WLS, "ab"):
        for m in METHODS:
            g = df[(df.method == m) & (df.workload == wl)].copy()
            g["e"] = g.edp.fillna(np.inf)
            cur = g.groupby(["seed"]).apply(lambda x: x.sort_values("iter").e.cummin().values,
                                            include_groups=False)
            mat = np.vstack(cur.values)
            med = np.median(mat, axis=0)
            med[np.isinf(med)] = np.nan
            ax.plot(np.arange(1, 61), med, label=LABELS[m], lw=1.6,
                    ls="--" if m in ("random", "diag_only") else "-")
        ax.axhline(opt[wl]["optimum"]["edp"], color="k", lw=0.8, ls=":", label="Exact optimum")
        ax.set_yscale("log")
        ax.set_xlabel("Evaluation")
        ax.set_ylabel("Median best valid EDP (µJ·cycles)")
        ax.set_title(f"({tag}) {'Convolution' if wl == 'resnet50_conv' else 'Feed-forward'}", fontsize=10)
        ax.grid(alpha=0.3)
    axs[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(ROOT / "results/fig_convergence.png", dpi=300)


if __name__ == "__main__":
    main()
