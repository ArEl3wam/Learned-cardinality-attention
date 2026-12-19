"""Generate the 6 analysis figures from results/*/seed*.json and attn-stable/seed1.pt.

    uv run python -m lca.analyze
"""
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from lca.config import RESULTS, ROOT
from lca.data import load_schema, load_workload
from lca.models import build_model
from lca.summarize import load_results, mean_std

FIG_DIR = ROOT / "figures"
LOG_TRAIN_MAX = math.log(460_456_073)

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 8.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
    "grid.linestyle": "--", "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
})

COLORS = {
    "mscn": "#6c757d", "mscn-stable": "#495057", "mscn-matched": "#1f77b4",
    "mscn-logmse": "#4c72b0", "mscn-unbounded": "#5dade2",
    "attn": "#c0392b", "attn-stable": "#e67e22", "attn-stable-e200": "#c0392b",
    "attn-L2": "#d35400", "attn-L4": "#a04000", "attn-predonly": "#8e44ad",
    "attn-pool": "#16a085", "attn-unbounded": "#27ae60", "attn-nobitmaps": "#2ecc71",
}


def metric_ms(runs, name, workload, metric="p95", joins=None):
    if joins is None:
        return mean_std([r["workloads"][workload]["overall"][metric] for r in runs[name]])
    return mean_std([r["workloads"][workload]["by_joins"][str(joins)][metric] for r in runs[name]])


def series_ms(pairs):
    m, s = zip(*pairs)
    return np.array(m), np.array(s)


def save_fig(fig, stem):
    FIG_DIR.mkdir(exist_ok=True)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"{stem}.{ext}")
    plt.close(fig)


def plot_curves(ax, runs, specs, key, clamp_lo=None):
    for name, label, ls in specs:
        curves = np.array([r[key] for r in runs[name]], dtype=np.float64)
        ep = np.arange(1, curves.shape[1] + 1)
        m, s = curves.mean(0), curves.std(0, ddof=1)
        lo = np.maximum(clamp_lo, m - s) if clamp_lo is not None else m - s
        c = COLORS[name]
        ax.plot(ep, m, linestyle=ls, linewidth=1.8, color=c, label=label)
        ax.fill_between(ep, lo, m + s, color=c, alpha=0.11)


def grouped_bars(ax, xlabels, series, width=0.35, label_fmt=None, pad=0.0, xtick_size=None):
    x = np.arange(len(xlabels))
    offsets = (np.arange(len(series)) - (len(series) - 1) / 2) * width
    for dx, (vals, label, color) in zip(offsets, series):
        m, s = series_ms(vals)
        ax.bar(x + dx, m, width, yerr=s, label=label, color=color, capsize=3)
        if label_fmt:
            for xi, mi, si in zip(x + dx, m, s):
                y = mi + si + pad if mi >= 0 else mi - si - pad
                ax.text(xi, y, label_fmt.format(mi), ha="center", va="bottom" if mi >= 0 else "top", fontsize=8)
    ax.set_xticks(x, xlabels, fontsize=xtick_size)


def make_fig1(runs):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3), gridspec_kw={"width_ratios": [1.35, 1.0]})

    joins = [0, 1, 2, 3, 4]
    for name, label, ls, marker in (
        ("mscn", "MSCN (paper, 658k)", "--", "o"),
        ("mscn-matched", "MSCN-matched (1.19M)", "-.", "s"),
        ("attn-stable", "Attn-stable (1.19M)", "-", "^"),
        ("attn-L2", "Attn-L2 (1.71M)", "-", "D"),
        ("attn-unbounded", "Attn-unbounded (1.19M)", "-", "*"),
        ("attn-nobitmaps", "Attn-nobitmaps (1.19M)", ":", "v"),
    ):
        m, s = series_ms([metric_ms(runs, name, "scale", "p95", j) for j in joins])
        c = COLORS[name]
        ax1.plot(joins, m, linestyle=ls, marker=marker, linewidth=2.0, markersize=6, color=c, label=label)
        ax1.fill_between(joins, np.maximum(1.0, m - s), m + s, color=c, alpha=0.10)

    ax1.axvline(2.5, color="#333", linestyle=":", linewidth=1.2)
    ax1.text(1.0, 1300, "Seen in training\n(0–2 joins)", ha="center", va="top", fontsize=8.5, color="#444")
    ax1.text(3.45, 1300, "Out-of-distribution\n(3–4 joins)", ha="center", va="top", fontsize=8.5,
             color="#b03a2e", fontweight="bold")
    ax1.set_yscale("log")
    ax1.set_xticks(joins, ["0\n(n=115)", "1\n(n=115)", "2\n(n=107)", "3\n(n=88)", "4\n(n=75)"])
    ax1.set(xlabel="Number of joins (scale workload)", ylabel="95th percentile q-error (log scale)",
            title="(a) Tail q-error scaling across 0–4 joins")
    ax1.legend(loc="lower right", framealpha=0.92)

    bars = [
        ("attn-nobitmaps", "Attn-nobitmaps"), ("attn-q25k", "Attn-q25k"), ("attn-logmse", "Attn-logmse"),
        ("attn-unbounded", "Attn-unbounded"), ("mscn", "MSCN (paper)"), ("attn-tail", "Attn-tail"),
        ("attn-stable", "Attn-stable"), ("attn-L2", "Attn-L2"), ("mscn-matched", "MSCN-matched"),
        ("mscn-stable", "MSCN-stable"), ("mscn-unbounded", "MSCN-unbounded"),
    ]
    bm, bs = series_ms([metric_ms(runs, n, "scale", "p95", 4) for n, _ in bars])
    bcol = ["#27ae60" if n == "attn-unbounded" else "#7f8c8d" if n == "mscn"
            else "#e67e22" if n.startswith("attn") else "#3498db" for n, _ in bars]
    y = np.arange(len(bars))
    ax2.barh(y, bm, xerr=bs, color=bcol, alpha=0.88, capsize=3, height=0.68)
    ax2.set_yticks(y, [lbl for _, lbl in bars])
    ax2.invert_yaxis()
    for i, (m, s) in enumerate(zip(bm, bs)):
        ax2.text(m + s + 18, i, f"{m:,.0f}", va="center", fontsize=8)
    ax2.set(xlim=(0, bm.max() + 290), xlabel="Scale 4-join 95th percentile q-error (mean ± std)",
            title="(b) 4-join OOD tail comparison (lower is better)")
    save_fig(fig, "fig1_scale_by_joins")


def make_fig2(runs):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2))
    plot_curves(ax1, runs, [
        ("mscn", "MSCN (paper)", "--"), ("mscn-matched", "MSCN-matched", "-."),
        ("attn", "Attn (paper training)", ":"), ("attn-stable", "Attn-stable (L1)", "-"),
        ("attn-L2", "Attn-L2", "-"), ("attn-L4", "Attn-L4", "-"),
    ], "loss", clamp_lo=1e-2)
    ax1.set_yscale("log")
    ax1.set(xlabel="Epoch", ylabel="Training mean q-error loss (log scale)",
            title="(a) Training convergence: stabilized vs. original")
    ax1.legend(loc="upper right", framealpha=0.9)

    plot_curves(ax2, runs, [
        ("mscn-stable", "MSCN-stable (100e)", "--"), ("mscn-matched", "MSCN-matched (100e)", "-."),
        ("attn-stable", "Attn-stable (100e)", "-"), ("attn-stable-e200", "Attn-stable (200e)", "-"),
        ("attn-pool", "Attn-pool / PMA (100e)", ":"), ("attn-unbounded", "Attn-unbounded (100e)", "-"),
    ], "val_geo_qerror")
    pool_best = round(np.mean([r["best_epoch"] for r in runs["attn-pool"]])) + 1
    pool_y = np.mean([r["val_geo_qerror"][r["best_epoch"]] for r in runs["attn-pool"]])
    ax2.annotate(f"Attn-pool best\n(~ep {pool_best})", xy=(pool_best, pool_y), xytext=(108, 1.88),
                 arrowprops={"arrowstyle": "->", "color": "#16a085", "lw": 1.3}, fontsize=8.5,
                 color="#16a085", fontweight="bold",
                 bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "#16a085", "alpha": 0.9})
    ax2.set(ylim=(1.40, 2.25), xlabel="Epoch", ylabel="Validation geometric-mean q-error",
            title="(b) Validation curves (100 vs. 200 epochs)")
    ax2.legend(loc="upper right", framealpha=0.9)
    save_fig(fig, "fig2_learning_curves")


def make_fig3(runs):
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.5, 4.2))

    p3 = [("mscn-matched", "MSCN-\nmatched"), ("attn-stable", "Attn\nL1"), ("attn-L2", "Attn\nL2"),
          ("attn-L4", "Attn\nL4"), ("attn-predonly", "Attn\npredonly"), ("attn-pool", "Attn\npool")]
    grouped_bars(ax1, [lbl for _, lbl in p3], [
        ([metric_ms(runs, n, "scale", "p95", 4) for n, _ in p3], "scale 4-join p95", "#e67e22"),
        ([metric_ms(runs, n, "job-light", "p95") for n, _ in p3], "JOB-light p95", "#34495e"),
    ], width=0.36, xtick_size=8)
    ax1.set(ylabel="95th percentile q-error", title="(a) Phase 3: Attention design")
    ax1.legend(framealpha=0.9)

    budgets = [25, 50, 100]
    for names, label, marker, color in (
        (("mscn-q25k", "mscn-q50k", "mscn-stable"), "MSCN (scale 4-join)", "s", "#1f77b4"),
        (("attn-q25k", "attn-q50k", "attn-stable"), "Attention (scale 4-join)", "^", "#e67e22"),
    ):
        m, s = series_ms([metric_ms(runs, n, "scale", "p95", 4) for n in names])
        ax2.errorbar(budgets, m, yerr=s, marker=marker, linewidth=2, capsize=4, color=color, label=label)
    ax2.annotate("3.0× lower\nat 25k", xy=(25, metric_ms(runs, "attn-q25k", "scale", "p95", 4)[0]),
                 xytext=(40, 420), arrowprops={"arrowstyle": "->", "color": "#e67e22"},
                 fontsize=8.5, fontweight="bold", color="#d35400")
    ax2.set_xticks(budgets, ["25k", "50k", "100k"])
    ax2.set(xlabel="Training query budget", ylabel="Scale 4-join p95 q-error", title="(b) Phase 4: Data efficiency")
    ax2.legend(loc="upper right", framealpha=0.9)

    grouped_bars(ax3, ["With bitmaps\n(stable)", "No bitmaps\n(ablation)"], [
        ([metric_ms(runs, n, "scale", "p95", 4) for n in ("mscn-stable", "mscn-nobitmaps")], "MSCN", "#1f77b4"),
        ([metric_ms(runs, n, "scale", "p95", 4) for n in ("attn-stable", "attn-nobitmaps")], "Attention", "#e67e22"),
    ], width=0.36, label_fmt="{:.0f}", pad=20)
    ax3.set(ylim=(0, 1380), ylabel="Scale 4-join p95 q-error", title="(c) Phase 4: Bitmap ablation (−46% w/o bitmaps)")
    ax3.legend(framealpha=0.9)
    save_fig(fig, "fig3_ablations")


def make_fig4(runs):
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.8, 4.3))

    grouped_bars(ax1, ["qerror\n(stable)", "logmse", "tail\n(log-CVaR)"], [
        ([metric_ms(runs, n, "synthetic", "p95") for n in ("mscn-stable", "mscn-logmse", "mscn-tail")], "MSCN", "#1f77b4"),
        ([metric_ms(runs, n, "synthetic", "p95") for n in ("attn-stable", "attn-logmse", "attn-tail")], "Attention", "#e67e22"),
    ], label_fmt="{:.2f}", pad=0.08)
    ax1.axhline(6.84, color="#555", linestyle=":", linewidth=1.1, label="Kipf et al. (6.84)")
    ax1.set(ylim=(5.0, 8.6), ylabel="Synthetic 95th percentile q-error", title="(a) Phase S1: Training losses (synthetic p95)")
    ax1.legend(loc="upper right", framealpha=0.9)

    exps_b = ("mscn-logmse", "mscn-unbounded", "attn-logmse", "attn-unbounded")
    sc_all = [metric_ms(runs, n, "scale", "p95")[0] for n in exps_b]
    bm, bs = series_ms([metric_ms(runs, n, "scale", "p95", 4) for n in exps_b])
    xb = np.arange(4)
    ax2.bar(xb, bm, 0.56, yerr=bs, color=["#4c72b0", "#5dade2", "#e67e22", "#27ae60"], capsize=3)
    for i, (m, s, a) in enumerate(zip(bm, bs, sc_all)):
        ax2.text(i, m + s + 35, f"{m:,.0f}\n(all: {a:.0f})", ha="center", fontsize=7.8)
    ax2.set_xticks(xb, ["MSCN\n(sigmoid)", "MSCN\n(unbounded)", "Attn\n(sigmoid)", "Attn\n(unbounded)"], fontsize=8.5)
    ax2.set(ylim=(0, 1650), ylabel="Scale 4-join p95 q-error", title="(b) Sigmoid vs. unbounded head (logmse)")

    wk = ("synthetic", "scale", "job-light")
    sp = lambda name: [mean_std([r["workloads"][k]["uncertainty"]["spearman_std_vs_log_qerror"] for r in runs[name]]) for k in wk]
    grouped_bars(ax3, ["synthetic\n(ID)", "scale\n(OOD)", "JOB-light\n(OOD)"], [
        (sp("mscn-mc"), "MSCN-MC", "#1f77b4"),
        (sp("attn-mc"), "Attn-MC", "#e67e22"),
    ], label_fmt="{:+.2f}", pad=0.012)
    ax3.axhline(0.0, color="#333", linewidth=1.0)
    ax3.set(ylim=(-0.34, 0.48), ylabel="Spearman(std_log, log q-error)", title="(c) Phase S2: MC-dropout calibration")
    ax3.legend(loc="upper right", framealpha=0.9)
    save_fig(fig, "fig4_loss_ceiling_mc")


def _extract_attention(model, workload, schema):
    ds, raw = load_workload(workload, schema)
    ws = model.extract_attention(*ds.tensors[:-1])[0].numpy()
    sizes = tuple(t.shape[1] for t in ds.tensors[:3])
    masks = tuple(m.numpy().squeeze(-1) > 0 for m in ds.tensors[3:6])
    return ws, sizes, raw, masks


def _token_groups(sizes, masks, idx):
    ns, np_, _ = sizes
    return [np.where(masks[0][idx])[0], ns + np.where(masks[1][idx])[0], ns + np_ + np.where(masks[2][idx])[0]]


def make_fig5(runs):
    schema = load_schema()
    ckpt = torch.load(RESULTS / "attn-stable" / "seed1.pt", map_location="cpu", weights_only=False)
    model = build_model(ckpt["feats"], ckpt["config"])
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    ws_sc, sz_sc, raw_sc, msk_sc = _extract_attention(model, "scale", schema)
    ws_jl, sz_jl, raw_jl, msk_jl = _extract_attention(model, "job-light", schema)

    q_a = np.array(runs["attn-stable"][0]["workloads"]["scale"]["qerror"])
    q_m = np.array(runs["mscn-matched"][0]["workloads"]["scale"]["qerror"])
    nj_sc = np.array(runs["attn-stable"][0]["workloads"]["scale"]["num_joins"])
    # Both examples are extremes, not typical cases: the 4-join query with the largest MSCN/attention ratio,
    # and JOB-light q#58, a known failure. Needs results/attn-stable/seed1.pt (git-ignored):
    #   uv run python -m lca.run attn-stable --seeds 1 --force
    cand = np.where((nj_sc == 4) & (q_a < 10.0))[0]
    sc_idx = int(cand[np.argmax(q_m[cand] / np.maximum(q_a[cand], 1.0))])
    jl_idx = 58

    def submatrix(ws, sizes, raw, masks, idx):
        tables, preds, joins, _ = raw
        keep = [i for g in _token_groups(sizes, masks, idx) for i in g]
        labels = (
            [f"T:{t.split()[-1]}" for t in tables[idx]]
            + [f"P:{p[0]}{p[1]}{p[2]}" if len(p) == 3 else "P:<empty>" for p in preds[idx]]
            + [f"J:{j or '<none>'}" for j in joins[idx]]
        )
        return ws[idx].mean(0)[np.ix_(keep, keep)], labels, (len(tables[idx]), len(tables[idx]) + len(preds[idx]))

    ood = np.where(nj_sc >= 3)[0]
    w_mean = ws_sc.mean(1)
    flow = np.zeros((3, 3))
    for i in ood:
        groups = _token_groups(sz_sc, msk_sc, i)
        for r in range(3):
            for c in range(3):
                flow[r, c] += w_mean[i][np.ix_(groups[r], groups[c])].sum(1).mean()
    flow /= len(ood)

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9), gridspec_kw={"width_ratios": [1.15, 1.15, 0.9]})
    panels = (
        (*submatrix(ws_sc, sz_sc, raw_sc, msk_sc, sc_idx),
         f"(a) Scale 4-join q#{sc_idx} (Attn {q_a[sc_idx]:.1f}× vs MSCN {q_m[sc_idx]:.1f}×)"),
        (*submatrix(ws_jl, sz_jl, raw_jl, msk_jl, jl_idx),
         f"(b) JOB-light 4-join q#58 (Attn {runs['attn-stable'][0]['workloads']['job-light']['qerror'][jl_idx]:,.0f}×"
         f" vs MSCN {runs['mscn-matched'][0]['workloads']['job-light']['qerror'][jl_idx]:.0f}×)"),
    )
    for ax, (mat, lbls, (b1, b2), title) in zip(axes[:2], panels):
        im = ax.imshow(mat, cmap="YlOrRd", vmin=0.0, vmax=max(0.35, float(mat.max())))
        ax.set_xticks(range(len(lbls)), lbls, rotation=55, ha="right", fontsize=7.5)
        ax.set_yticks(range(len(lbls)), lbls, fontsize=7.5)
        for b in (b1 - 0.5, b2 - 0.5):
            ax.axhline(b, color="black", linewidth=1.1)
            ax.axvline(b, color="black", linewidth=1.1)
        ax.grid(False)
        ax.set_title(title, fontsize=9.8)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)

    im3 = axes[2].imshow(flow, cmap="Blues", vmin=0.0, vmax=0.75)
    types = ["Tables", "Predicates", "Joins"]
    axes[2].set_xticks(range(3), types)
    axes[2].set_yticks(range(3), types)
    axes[2].set(xlabel="Key (attended to)", ylabel="Query (attending from)",
                title="(c) Mean attention mass\n(scale 3–4 joins, row sums=1)")
    axes[2].grid(False)
    for r in range(3):
        for c in range(3):
            v = flow[r, c]
            axes[2].text(c, r, f"{v:.2f}", ha="center", va="center",
                         color="white" if v > 0.4 else "black", fontweight="bold", fontsize=10)
    fig.colorbar(im3, ax=axes[2], fraction=0.046, pad=0.03)
    save_fig(fig, "fig5_attention_heatmaps")


def make_fig6(runs):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.5), gridspec_kw={"width_ratios": [1.15, 1.0]})

    log_t = np.log(np.array(runs["attn-stable"][0]["workloads"]["scale"]["true"], dtype=np.float64))
    for name, label, color, marker, alpha in (
        ("mscn-unbounded", "MSCN-unbounded", "#3498db", "s", 0.45),
        ("attn-logmse", "Attn-logmse (sigmoid)", "#e67e22", "^", 0.45),
        ("attn-unbounded", "Attn-unbounded (no sigmoid)", "#27ae60", "o", 0.55),
    ):
        pl = np.mean([r["workloads"]["scale"]["pred_log"] for r in runs[name]], axis=0)
        ax1.scatter(log_t, pl, s=16, alpha=alpha, color=color, marker=marker, label=label, edgecolors="none")
    hi = float(log_t.max()) + 0.5
    ax1.plot([0.0, hi], [0.0, hi], color="black", linewidth=1.1, label="Perfect (y = x)")
    ax1.axhline(LOG_TRAIN_MAX, color="#c0392b", linestyle="--", linewidth=1.2,
                label=f"Train max = 460.5M (log={LOG_TRAIN_MAX:.1f})")
    ax1.axvline(LOG_TRAIN_MAX, color="#c0392b", linestyle=":", linewidth=1.0)
    ax1.text(LOG_TRAIN_MAX + 0.35, 5.0, "47 scale queries\nexceed train max\n(up to 1,008×)",
             fontsize=8.2, color="#c0392b", fontweight="bold")
    ax1.set(xlabel="True log(cardinality)", ylabel="Predicted log(cardinality) (3-seed mean)",
            title="(a) Scale predictions vs. truth & training ceiling")
    ax1.legend(loc="upper left", fontsize=8, framealpha=0.9)

    jl_models = (
        ("mscn-matched", "MSCN-matched", "#1f77b4"), ("attn-predonly", "Attn-predonly", "#8e44ad"),
        ("attn-pool", "Attn-pool", "#16a085"), ("attn-unbounded", "Attn-unbounded", "#27ae60"),
        ("attn-stable", "Attn-stable", "#e67e22"),
    )
    q_mean = {m: np.mean([r["workloads"]["job-light"]["qerror"] for r in runs[m]], axis=0) for m, _, _ in jl_models}
    njs = np.array(runs["attn-stable"][0]["workloads"]["job-light"]["num_joins"])
    top_idx = [int(i) for i in np.argsort(-q_mean["attn-stable"]) if njs[i] == 4][:7]
    x, bw = np.arange(len(top_idx)), 0.16
    for k, (m, lbl, col) in enumerate(jl_models):
        ax2.bar(x + (k - 2) * bw, [q_mean[m][i] for i in top_idx], bw, color=col, label=lbl)
    ax2.set_yscale("log")
    ax2.set_xticks(x, [f"q#{i}" for i in top_idx])
    ax2.set(xlabel="Worst JOB-light 4-join queries (all under-predicted)",
            ylabel="3-seed mean q-error (log scale)", title="(b) Per-query JOB-light 4-join failure diagnosis")
    ax2.legend(loc="upper right", fontsize=7.8, framealpha=0.9)
    save_fig(fig, "fig6_error_analysis")


def main():
    runs = load_results()
    print(f"Loaded {len(runs)} experiments ({sum(len(v) for v in runs.values())} runs)")
    for fn in (make_fig1, make_fig2, make_fig3, make_fig4, make_fig5, make_fig6):
        fn(runs)
        print(f"Saved {fn.__name__}")


if __name__ == "__main__":
    main()
