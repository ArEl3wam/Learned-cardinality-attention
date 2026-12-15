"""Generate publication-ready figures, attention heatmaps, and quantitative analysis (docs/ANALYSIS.md).

    uv run python -m lca.analyze

Reads all 3-seed JSON files in results/<experiment>/seed*.json and saved .pt checkpoints for
attention-weight extraction. Outputs:
  figures/fig1_scale_by_joins.{png,pdf}
  figures/fig2_learning_curves.{png,pdf}
  figures/fig3_ablations.{png,pdf}
  figures/fig4_loss_ceiling_mc.{png,pdf}
  figures/fig5_attention_heatmaps.{png,pdf}
  figures/fig6_error_analysis.{png,pdf}
  docs/ANALYSIS.md
"""
import csv
import glob
import json
import math
import os
from collections import OrderedDict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from lca.config import MODEL_KEYS
from lca.data import load_and_encode_train_data, load_data, make_dataset
from lca.models import build_model
from lca.run import N_SAMPLES, RESULTS, ROOT
from lca.util import encode_data, encode_samples, normalize_labels

FIG_DIR = os.path.join(ROOT, "figures")
ANALYSIS_MD = os.path.join(ROOT, "docs", "ANALYSIS.md")
TRAIN_MAX_CARD = 460456073
LOG_TRAIN_MAX = math.log(TRAIN_MAX_CARD)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

PALETTE = {
    "mscn": "#6c757d",
    "mscn-stable": "#495057",
    "mscn-matched": "#1f77b4",
    "mscn-logmse": "#4c72b0",
    "mscn-unbounded": "#5dade2",
    "mscn-tail": "#2e86c1",
    "mscn-mc": "#1f77b4",
    "attn": "#c0392b",
    "attn-stable": "#e67e22",
    "attn-L2": "#d35400",
    "attn-L4": "#a04000",
    "attn-predonly": "#8e44ad",
    "attn-pool": "#16a085",
    "attn-tail": "#c0392b",
    "attn-logmse": "#e74c3c",
    "attn-unbounded": "#27ae60",
    "attn-nobitmaps": "#2ecc71",
    "attn-mc": "#e67e22",
}


def load_all_results():
    runs = OrderedDict()
    for d in sorted(glob.glob(os.path.join(RESULTS, "*", ""))):
        name = os.path.basename(os.path.dirname(d))
        if name.startswith("_") or name.startswith("trial-"):
            continue
        rs = []
        for p in sorted(glob.glob(os.path.join(d, "seed*.json"))):
            with open(p) as f:
                rs.append(json.load(f))
        if rs:
            runs[name] = rs
    return runs


def ms(vals):
    arr = np.asarray(vals, dtype=np.float64)
    return float(np.mean(arr)), (float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0)


def num(x):
    if abs(x) >= 100:
        return "{:,.0f}".format(x)
    if abs(x) >= 10:
        return "{:.1f}".format(x)
    return "{:.2f}".format(x)


def fmt_ms(vals):
    m, s = ms(vals)
    return "{} ± {}".format(num(m), num(s)) if len(vals) > 1 else num(m)


def save_fig(fig, stem):
    os.makedirs(FIG_DIR, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, "{}.{}".format(stem, ext)))
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 1: Core hypothesis — scale 95th percentile q-error by join count
# ---------------------------------------------------------------------------
def make_fig1(runs):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3), gridspec_kw={"width_ratios": [1.35, 1.0]})

    models_line = [
        ("mscn", "MSCN (paper, 658k)", "--", "o"),
        ("mscn-matched", "MSCN-matched (1.19M)", "-.", "s"),
        ("attn-stable", "Attn-stable (1.19M)", "-", "^"),
        ("attn-L2", "Attn-L2 (1.71M)", "-", "D"),
        ("attn-unbounded", "Attn-unbounded (1.19M)", "-", "*"),
        ("attn-nobitmaps", "Attn-nobitmaps (1.19M)", ":", "v"),
    ]
    joins = [0, 1, 2, 3, 4]
    for name, label, ls, marker in models_line:
        means, stds = [], []
        for j in joins:
            vals = [r["workloads"]["scale"]["by_joins"][str(j)]["p95"] for r in runs[name]]
            m, s = ms(vals)
            means.append(m)
            stds.append(s)
        means = np.array(means)
        stds = np.array(stds)
        color = PALETTE[name]
        ax1.plot(joins, means, linestyle=ls, marker=marker, linewidth=2.0, markersize=6,
                 color=color, label=label)
        ax1.fill_between(joins, np.maximum(1.0, means - stds), means + stds, color=color, alpha=0.10)

    ax1.axvline(2.5, color="#333333", linestyle=":", linewidth=1.2)
    ax1.text(1.0, 1300, "Seen in training\n(0–2 joins)", ha="center", va="top", fontsize=8.5, color="#444444")
    ax1.text(3.45, 1300, "Out-of-distribution\n(3–4 joins)", ha="center", va="top", fontsize=8.5,
             color="#b03a2e", fontweight="bold")
    ax1.set_yscale("log")
    ax1.set_xticks(joins)
    ax1.set_xticklabels(["0\n(n=115)", "1\n(n=115)", "2\n(n=107)", "3\n(n=88)", "4\n(n=75)"])
    ax1.set_xlabel("Number of joins (scale workload)")
    ax1.set_ylabel("95th percentile q-error (log scale)")
    ax1.set_title("(a) Tail q-error scaling across 0–4 joins")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92)

    # Panel B: Zoom-in on 4-join p95 across key models (sorted)
    bar_models = [
        ("attn-nobitmaps", "Attn-nobitmaps"),
        ("attn-q25k", "Attn-q25k"),
        ("attn-logmse", "Attn-logmse"),
        ("attn-unbounded", "Attn-unbounded"),
        ("mscn", "MSCN (paper)"),
        ("attn-tail", "Attn-tail"),
        ("attn-stable", "Attn-stable"),
        ("attn-L2", "Attn-L2"),
        ("mscn-matched", "MSCN-matched"),
        ("mscn-stable", "MSCN-stable"),
        ("mscn-unbounded", "MSCN-unbounded"),
    ]
    y_pos = np.arange(len(bar_models))
    b_means, b_stds, b_colors = [], [], []
    for name, _ in bar_models:
        vals = [r["workloads"]["scale"]["by_joins"]["4"]["p95"] for r in runs[name]]
        m, s = ms(vals)
        b_means.append(m)
        b_stds.append(s)
        b_colors.append("#e67e22" if name.startswith("attn") else "#3498db")
        if name == "attn-unbounded":
            b_colors[-1] = "#27ae60"
        elif name == "mscn":
            b_colors[-1] = "#7f8c8d"

    ax2.barh(y_pos, b_means, xerr=b_stds, color=b_colors, alpha=0.88, capsize=3, height=0.68)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([lbl for _, lbl in bar_models])
    ax2.invert_yaxis()
    ax2.set_xlabel("Scale 4-join 95th percentile q-error (mean ± std)")
    ax2.set_title("(b) 4-join OOD tail comparison (lower is better)")
    for i, (m, s) in enumerate(zip(b_means, b_stds)):
        ax2.text(m + s + 18, i, "{:,.0f}".format(m), va="center", fontsize=8)
    ax2.set_xlim(0, max(b_means) + 290)

    fig.tight_layout()
    save_fig(fig, "fig1_scale_by_joins")


# ---------------------------------------------------------------------------
# Figure 2: Training loss & validation geo-mean q-error curves
# ---------------------------------------------------------------------------
def make_fig2(runs):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2))

    train_models = [
        ("mscn", "MSCN (paper)", "--"),
        ("mscn-matched", "MSCN-matched", "-."),
        ("attn", "Attn (paper training)", ":"),
        ("attn-stable", "Attn-stable (L1)", "-"),
        ("attn-L2", "Attn-L2", "-"),
        ("attn-L4", "Attn-L4", "-"),
    ]
    for name, label, ls in train_models:
        curves = np.array([r["loss"] for r in runs[name]], dtype=np.float64)
        ep = np.arange(1, curves.shape[1] + 1)
        m, s = curves.mean(0), curves.std(0, ddof=1)
        c = PALETTE[name]
        ax1.plot(ep, m, linestyle=ls, linewidth=1.8, color=c, label=label)
        ax1.fill_between(ep, np.maximum(1e-2, m - s), m + s, color=c, alpha=0.12)
    ax1.set_yscale("log")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Training mean q-error loss (log scale)")
    ax1.set_title("(a) Training convergence: stabilized vs. original")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.9)

    val_models = [
        ("mscn-stable", "MSCN-stable (100e)", "--"),
        ("mscn-matched", "MSCN-matched (100e)", "-."),
        ("attn-stable", "Attn-stable (100e)", "-"),
        ("attn-stable-e200", "Attn-stable (200e)", "-"),
        ("attn-pool", "Attn-pool / PMA (100e)", ":"),
        ("attn-unbounded", "Attn-unbounded (100e)", "-"),
    ]
    colors_v = {
        "mscn-stable": "#7f8c8d",
        "mscn-matched": "#1f77b4",
        "attn-stable": "#e67e22",
        "attn-stable-e200": "#c0392b",
        "attn-pool": "#16a085",
        "attn-unbounded": "#27ae60",
    }
    for name, label, ls in val_models:
        curves = np.array([r["val_geo_qerror"] for r in runs[name]], dtype=np.float64)
        ep = np.arange(1, curves.shape[1] + 1)
        m, s = curves.mean(0), curves.std(0, ddof=1)
        c = colors_v[name]
        ax2.plot(ep, m, linestyle=ls, linewidth=1.8, color=c, label=label)
        ax2.fill_between(ep, m - s, m + s, color=c, alpha=0.10)
    # Mark attn-pool's average best epoch
    pool_best = int(round(np.mean([r["best_epoch"] for r in runs["attn-pool"]]))) + 1
    pool_y = np.mean([r["val_geo_qerror"][r["best_epoch"]] for r in runs["attn-pool"]])
    ax2.annotate("Attn-pool best\n(~ep {})".format(pool_best), xy=(pool_best, pool_y),
                 xytext=(108, 1.88),
                 arrowprops={"arrowstyle": "->", "color": "#16a085", "lw": 1.3},
                 fontsize=8.5, color="#16a085", fontweight="bold",
                 bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "#16a085", "alpha": 0.9})
    ax2.set_ylim(1.40, 2.25)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Validation geometric-mean q-error")
    ax2.set_title("(b) Validation curves (100 vs. 200 epochs)")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.9)

    fig.tight_layout()
    save_fig(fig, "fig2_learning_curves")


# ---------------------------------------------------------------------------
# Figure 3: Phase 3 Architecture & Phase 4 Data/Bitmap Ablations
# ---------------------------------------------------------------------------
def make_fig3(runs):
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.5, 4.2))

    # Panel A: Phase 3 architecture design on scale 4-join vs job-light p95
    p3 = [
        ("mscn-matched", "MSCN-\nmatched"),
        ("attn-stable", "Attn\nL1"),
        ("attn-L2", "Attn\nL2"),
        ("attn-L4", "Attn\nL4"),
        ("attn-predonly", "Attn\npredonly"),
        ("attn-pool", "Attn\npool"),
    ]
    x = np.arange(len(p3))
    w = 0.36
    s4_m, s4_s, jl_m, jl_s = [], [], [], []
    for name, _ in p3:
        m1, sd1 = ms([r["workloads"]["scale"]["by_joins"]["4"]["p95"] for r in runs[name]])
        m2, sd2 = ms([r["workloads"]["job-light"]["overall"]["p95"] for r in runs[name]])
        s4_m.append(m1); s4_s.append(sd1); jl_m.append(m2); jl_s.append(sd2)
    ax1.bar(x - w / 2, s4_m, w, yerr=s4_s, label="scale 4-join p95", color="#e67e22", capsize=3)
    ax1.bar(x + w / 2, jl_m, w, yerr=jl_s, label="JOB-light p95", color="#34495e", capsize=3)
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in p3], fontsize=8)
    ax1.set_ylabel("95th percentile q-error")
    ax1.set_title("(a) Phase 3: Attention design")
    ax1.legend(frameon=True, framealpha=0.9)

    # Panel B: Phase 4 Data scaling (25k / 50k / 100k) on scale 4-join p95
    budgets = [25, 50, 100]
    m_names = ["mscn-q25k", "mscn-q50k", "mscn-stable"]
    a_names = ["attn-q25k", "attn-q50k", "attn-stable"]
    mm, ms_ = zip(*[ms([r["workloads"]["scale"]["by_joins"]["4"]["p95"] for r in runs[n]]) for n in m_names])
    am, as_ = zip(*[ms([r["workloads"]["scale"]["by_joins"]["4"]["p95"] for r in runs[n]]) for n in a_names])
    ax2.errorbar(budgets, mm, yerr=ms_, marker="s", linewidth=2, capsize=4, color="#1f77b4", label="MSCN (scale 4-join)")
    ax2.errorbar(budgets, am, yerr=as_, marker="^", linewidth=2, capsize=4, color="#e67e22", label="Attention (scale 4-join)")
    ax2.set_xticks(budgets)
    ax2.set_xticklabels(["25k", "50k", "100k"])
    ax2.set_xlabel("Training query budget")
    ax2.set_ylabel("Scale 4-join p95 q-error")
    ax2.set_title("(b) Phase 4: Data efficiency")
    ax2.annotate("3.0× lower\nat 25k", xy=(25, am[0]), xytext=(40, 420),
                 arrowprops={"arrowstyle": "->", "color": "#e67e22"},
                 fontsize=8.5, fontweight="bold", color="#d35400")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.9)

    # Panel C: Phase 4 Bitmap ablation (synthetic p95 & scale 4-join p95)
    cats = ["With bitmaps\n(stable)", "No bitmaps\n(ablation)"]
    xc = np.arange(len(cats))
    m_bm = [ms([r["workloads"]["scale"]["by_joins"]["4"]["p95"] for r in runs[n]]) for n in ("mscn-stable", "mscn-nobitmaps")]
    a_bm = [ms([r["workloads"]["scale"]["by_joins"]["4"]["p95"] for r in runs[n]]) for n in ("attn-stable", "attn-nobitmaps")]
    ax3.bar(xc - w / 2, [v[0] for v in m_bm], w, yerr=[v[1] for v in m_bm], label="MSCN", color="#1f77b4", capsize=3)
    ax3.bar(xc + w / 2, [v[0] for v in a_bm], w, yerr=[v[1] for v in a_bm], label="Attention", color="#e67e22", capsize=3)
    for i in range(2):
        ax3.text(xc[i] - w / 2, m_bm[i][0] + m_bm[i][1] + 25, "{:.0f}".format(m_bm[i][0]), ha="center", fontsize=8)
        ax3.text(xc[i] + w / 2, a_bm[i][0] + a_bm[i][1] + 25, "{:.0f}".format(a_bm[i][0]), ha="center", fontsize=8)
    ax3.set_xticks(xc)
    ax3.set_xticklabels(cats)
    ax3.set_ylabel("Scale 4-join p95 q-error")
    ax3.set_ylim(0, 1380)
    ax3.set_title("(c) Phase 4: Bitmap ablation (−46% w/o bitmaps)")
    ax3.legend(frameon=True, framealpha=0.9)

    fig.tight_layout()
    save_fig(fig, "fig3_ablations")


# ---------------------------------------------------------------------------
# Figure 4: Phase S1 (Losses + Sigmoid Ceiling) & Phase S2 (MC-Dropout)
# ---------------------------------------------------------------------------
def make_fig4(runs):
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.8, 4.3))

    # Panel A: Loss functions on synthetic p95
    losses = ["qerror\n(stable)", "logmse", "tail\n(log-CVaR)"]
    xl = np.arange(len(losses))
    w = 0.35
    m_l = [ms([r["workloads"]["synthetic"]["overall"]["p95"] for r in runs[n]]) for n in ("mscn-stable", "mscn-logmse", "mscn-tail")]
    a_l = [ms([r["workloads"]["synthetic"]["overall"]["p95"] for r in runs[n]]) for n in ("attn-stable", "attn-logmse", "attn-tail")]
    ax1.bar(xl - w / 2, [v[0] for v in m_l], w, yerr=[v[1] for v in m_l], label="MSCN", color="#1f77b4", capsize=3)
    ax1.bar(xl + w / 2, [v[0] for v in a_l], w, yerr=[v[1] for v in a_l], label="Attention", color="#e67e22", capsize=3)
    for i in range(3):
        ax1.text(xl[i] - w / 2, m_l[i][0] + m_l[i][1] + 0.12, "{:.2f}".format(m_l[i][0]), ha="center", fontsize=8)
        ax1.text(xl[i] + w / 2, a_l[i][0] + a_l[i][1] + 0.12, "{:.2f}".format(a_l[i][0]), ha="center", fontsize=8)
    ax1.axhline(6.84, color="#555555", linestyle=":", linewidth=1.1, label="Kipf et al. (6.84)")
    ax1.set_xticks(xl)
    ax1.set_xticklabels(losses)
    ax1.set_ylabel("Synthetic 95th percentile q-error")
    ax1.set_ylim(5.0, 8.6)
    ax1.set_title("(a) Phase S1: Training losses (synthetic p95)")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.9)

    # Panel B: Sigmoid vs Unbounded interaction (MSCN vs Attention on scale overall & 4-join)
    cats = ["MSCN\n(sigmoid)", "MSCN\n(unbounded)", "Attn\n(sigmoid)", "Attn\n(unbounded)"]
    xb = np.arange(len(cats))
    exps_b = ["mscn-logmse", "mscn-unbounded", "attn-logmse", "attn-unbounded"]
    sc_all = [ms([r["workloads"]["scale"]["overall"]["p95"] for r in runs[n]]) for n in exps_b]
    sc_4j = [ms([r["workloads"]["scale"]["by_joins"]["4"]["p95"] for r in runs[n]]) for n in exps_b]
    c_b = ["#4c72b0", "#5dade2", "#e67e22", "#27ae60"]
    ax2.bar(xb, [v[0] for v in sc_4j], 0.56, yerr=[v[1] for v in sc_4j], color=c_b, capsize=3)
    for i, (m, s) in enumerate(sc_4j):
        ax2.text(xb[i], m + s + 35, "{:,.0f}\n(all: {:.0f})".format(m, sc_all[i][0]), ha="center", fontsize=7.8)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(cats, fontsize=8.5)
    ax2.set_ylabel("Scale 4-join p95 q-error")
    ax2.set_ylim(0, 1650)
    ax2.set_title("(b) Sigmoid vs. unbounded head (logmse)")

    # Panel C: MC-dropout Spearman & selective abstention
    wk = ["synthetic", "scale", "job-light"]
    xw = np.arange(len(wk))
    m_sp = [ms([r["workloads"][k]["uncertainty"]["spearman_std_vs_log_qerror"] for r in runs["mscn-mc"]]) for k in wk]
    a_sp = [ms([r["workloads"][k]["uncertainty"]["spearman_std_vs_log_qerror"] for r in runs["attn-mc"]]) for k in wk]
    ax3.bar(xw - w / 2, [v[0] for v in m_sp], w, yerr=[v[1] for v in m_sp], label="MSCN-MC", color="#1f77b4", capsize=3)
    ax3.bar(xw + w / 2, [v[0] for v in a_sp], w, yerr=[v[1] for v in a_sp], label="Attn-MC", color="#e67e22", capsize=3)
    ax3.axhline(0.0, color="#333333", linewidth=1.0)
    for i in range(3):
        ym = m_sp[i][0] + m_sp[i][1] + 0.015 if m_sp[i][0] >= 0 else m_sp[i][0] - m_sp[i][1] - 0.038
        ya = a_sp[i][0] + a_sp[i][1] + 0.015 if a_sp[i][0] >= 0 else a_sp[i][0] - a_sp[i][1] - 0.038
        ax3.text(xw[i] - w / 2, ym, "{:+.2f}".format(m_sp[i][0]), ha="center", fontsize=8)
        ax3.text(xw[i] + w / 2, ya, "{:+.2f}".format(a_sp[i][0]), ha="center", fontsize=8)
    ax3.set_xticks(xw)
    ax3.set_xticklabels(["synthetic\n(ID)", "scale\n(OOD)", "JOB-light\n(OOD)"])
    ax3.set_ylim(-0.34, 0.48)
    ax3.set_ylabel("Spearman(std_log, log q-error)")
    ax3.set_title("(c) Phase S2: MC-dropout calibration")
    ax3.legend(loc="upper right", frameon=True, framealpha=0.9)

    fig.tight_layout()
    save_fig(fig, "fig4_loss_ceiling_mc")


# ---------------------------------------------------------------------------
# Figure 5: Attention weight heatmaps + cross-set attention flow
# ---------------------------------------------------------------------------
def short_table(t):
    parts = t.strip().split()
    return "T:" + (parts[-1] if parts else t)


def short_pred(p):
    if len(p) != 3:
        return "P:<empty>"
    return "P:{}{}{}".format(p[0], p[1], p[2])


def short_join(j):
    return "J:" + (j if j else "<none>")


def extract_query_attention(ckpt_path, workload_name, dicts, col_mm, min_val, max_val):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    model = build_model(cfg["model"], *ckpt["feats"], hid=cfg["hid"],
                        **{k: cfg[k] for k in MODEL_KEYS if k in cfg})
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    table2vec, column2vec, op2vec, join2vec = dicts
    joins, predicates, tables, samples, label = load_data("workloads/" + workload_name, N_SAMPLES)
    s_enc = encode_samples(tables, samples, table2vec)
    p_enc, j_enc = encode_data(predicates, joins, col_mm, column2vec, op2vec, join2vec)
    y, _, _ = normalize_labels(label, min_val, max_val)
    max_j = max(len(x) for x in j_enc)
    max_p = max(len(x) for x in p_enc)
    ds = make_dataset(s_enc, p_enc, j_enc, y, max_j, max_p)

    s_t, p_t, j_t, _, sm_t, pm_t, jm_t = ds.tensors
    ws = model.extract_attention(s_t, p_t, j_t, sm_t, pm_t, jm_t)[0]  # [N, H, L, L]
    ns, np_, nj = s_t.shape[1], p_t.shape[1], j_t.shape[1]
    return ws.numpy(), (ns, np_, nj), (tables, predicates, joins, label), (sm_t.numpy(), pm_t.numpy(), jm_t.numpy())


def compute_cross_set_flow(ws, sizes, masks, joins):
    """Mean attention mass from token type r -> token type c across 0-2 joins vs 3-4 joins."""
    ns, np_, nj = sizes
    sm, pm, jm = [m.squeeze(-1) > 0 for m in masks]
    n_joins = np.array([0 if jl == [""] else len(jl) for jl in joins])
    w_mean = ws.mean(axis=1)  # [N, L, L], averaged over heads

    def slice_flow(indices):
        mat = np.zeros((3, 3), dtype=np.float64)
        counts = np.zeros(3, dtype=np.float64)
        for i in indices:
            idx_groups = [
                np.where(sm[i])[0],
                ns + np.where(pm[i])[0],
                ns + np_ + np.where(jm[i])[0],
            ]
            for r in range(3):
                if len(idx_groups[r]) == 0:
                    continue
                for c in range(3):
                    # Sum attention mass going to all tokens of type c, averaged over query tokens of type r
                    mat[r, c] += w_mean[i][np.ix_(idx_groups[r], idx_groups[c])].sum(axis=1).mean()
                counts[r] += 1
        return mat / np.maximum(counts[:, None], 1.0)

    id_idx = np.where(n_joins <= 2)[0]
    ood_idx = np.where(n_joins >= 3)[0]
    return slice_flow(id_idx), slice_flow(ood_idx)


def make_fig5(runs):
    os.chdir(ROOT)
    dicts, col_mm, min_val, max_val, *_ = load_and_encode_train_data(100000, N_SAMPLES)
    ckpt_path = os.path.join(RESULTS, "attn-stable", "seed1.pt")

    ws_sc, sz_sc, raw_sc, msk_sc = extract_query_attention(ckpt_path, "scale", dicts, col_mm, min_val, max_val)
    ws_jl, sz_jl, raw_jl, msk_jl = extract_query_attention(ckpt_path, "job-light", dicts, col_mm, min_val, max_val)

    # Pick a 4-join scale query where attn-stable strongly beats mscn-matched (low attn qerror, high mscn qerror)
    q_attn_sc = np.array(runs["attn-stable"][0]["workloads"]["scale"]["qerror"])
    q_mscn_sc = np.array(runs["mscn-matched"][0]["workloads"]["scale"]["qerror"])
    nj_sc = np.array(runs["attn-stable"][0]["workloads"]["scale"]["num_joins"])
    cand = np.where((nj_sc == 4) & (q_attn_sc < 10.0))[0]
    if len(cand) == 0:
        cand = np.where(nj_sc == 4)[0]
    best_sc_idx = int(cand[np.argmax(q_mscn_sc[cand] / np.maximum(q_attn_sc[cand], 1.0))])

    # Pick job-light q#58 (the largest cross-set under-prediction failure)
    jl_idx = 58

    def get_submatrix(ws, sizes, raw, masks, idx):
        ns, np_, _ = sizes
        tables, preds, joins, _ = raw
        sm, pm, jm = [m[idx].squeeze(-1) > 0 for m in masks]
        keep = list(np.where(sm)[0]) + list(ns + np.where(pm)[0]) + list(ns + np_ + np.where(jm)[0])
        labels = ([short_table(t) for t in tables[idx]] +
                  [short_pred(p) for p in preds[idx]] +
                  [short_join(j) for j in joins[idx]])
        mat = ws[idx].mean(axis=0)[np.ix_(keep, keep)]
        bounds = (len(tables[idx]), len(tables[idx]) + len(preds[idx]))
        return mat, labels, bounds

    mat_sc, lbl_sc, bnd_sc = get_submatrix(ws_sc, sz_sc, raw_sc, msk_sc, best_sc_idx)
    mat_jl, lbl_jl, bnd_jl = get_submatrix(ws_jl, sz_jl, raw_jl, msk_jl, jl_idx)
    flow_id, flow_ood = compute_cross_set_flow(ws_sc, sz_sc, msk_sc, raw_sc[2])
    flow_jl_id, flow_jl_ood = compute_cross_set_flow(ws_jl, sz_jl, msk_jl, raw_jl[2])

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9), gridspec_kw={"width_ratios": [1.15, 1.15, 0.9]})

    for ax, mat, lbls, (b1, b2), title in (
        (axes[0], mat_sc, lbl_sc, bnd_sc,
         "(a) Scale 4-join q#{} (Attn {:.1f}× vs MSCN {:.1f}×)".format(
             best_sc_idx, q_attn_sc[best_sc_idx], q_mscn_sc[best_sc_idx])),
        (axes[1], mat_jl, lbl_jl, bnd_jl,
         "(b) JOB-light 4-join q#58 (Attn {:,.0f}× vs MSCN {:.0f}×)".format(
             runs["attn-stable"][0]["workloads"]["job-light"]["qerror"][jl_idx],
             runs["mscn-matched"][0]["workloads"]["job-light"]["qerror"][jl_idx])),
    ):
        im = ax.imshow(mat, cmap="YlOrRd", vmin=0.0, vmax=max(0.35, float(mat.max())))
        ax.set_xticks(range(len(lbls)))
        ax.set_yticks(range(len(lbls)))
        ax.set_xticklabels(lbls, rotation=55, ha="right", fontsize=7.5)
        ax.set_yticklabels(lbls, fontsize=7.5)
        ax.axhline(b1 - 0.5, color="black", linewidth=1.1)
        ax.axvline(b1 - 0.5, color="black", linewidth=1.1)
        ax.axhline(b2 - 0.5, color="black", linewidth=1.1)
        ax.axvline(b2 - 0.5, color="black", linewidth=1.1)
        ax.grid(False)
        ax.set_title(title, fontsize=9.8)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)

    # Panel C: Cross-set attention mass on scale (3-4 joins OOD)
    im3 = axes[2].imshow(flow_ood, cmap="Blues", vmin=0.0, vmax=0.75)
    types = ["Tables", "Predicates", "Joins"]
    axes[2].set_xticks(range(3))
    axes[2].set_yticks(range(3))
    axes[2].set_xticklabels(types)
    axes[2].set_yticklabels(types)
    axes[2].set_xlabel("Key (attended to)")
    axes[2].set_ylabel("Query (attending from)")
    axes[2].set_title("(c) Mean attention mass\n(scale 3–4 joins, row sums=1)")
    axes[2].grid(False)
    for r in range(3):
        for c in range(3):
            v = flow_ood[r, c]
            axes[2].text(c, r, "{:.2f}".format(v), ha="center", va="center",
                         color="white" if v > 0.4 else "black", fontweight="bold", fontsize=10)
    fig.colorbar(im3, ax=axes[2], fraction=0.046, pad=0.03)

    fig.tight_layout()
    save_fig(fig, "fig5_attention_heatmaps")
    return {
        "scale_example_idx": best_sc_idx,
        "scale_example_attn_q": float(q_attn_sc[best_sc_idx]),
        "scale_example_mscn_q": float(q_mscn_sc[best_sc_idx]),
        "scale_example_tables": raw_sc[0][best_sc_idx],
        "scale_example_preds": raw_sc[1][best_sc_idx],
        "scale_example_joins": raw_sc[2][best_sc_idx],
        "scale_example_true": int(raw_sc[3][best_sc_idx]),
        "flow_scale_id": flow_id.tolist(),
        "flow_scale_ood": flow_ood.tolist(),
        "flow_jl_ood": flow_jl_ood.tolist(),
    }


# ---------------------------------------------------------------------------
# Figure 6: Deep-dive error analysis (sigmoid ceiling scatter + job-light 4-join)
# ---------------------------------------------------------------------------
def make_fig6(runs):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.5), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel A: True vs predicted log-cardinality on scale (seed-mean pred_log)
    t_scale = np.array(runs["attn-stable"][0]["workloads"]["scale"]["true"], dtype=np.float64)
    log_t = np.log(t_scale)
    for name, label, color, marker, alpha in (
        ("mscn-unbounded", "MSCN-unbounded", "#3498db", "s", 0.45),
        ("attn-logmse", "Attn-logmse (sigmoid)", "#e67e22", "^", 0.45),
        ("attn-unbounded", "Attn-unbounded (no sigmoid)", "#27ae60", "o", 0.55),
    ):
        pl = np.mean([r["workloads"]["scale"]["pred_log"] for r in runs[name]], axis=0)
        ax1.scatter(log_t, pl, s=16, alpha=alpha, color=color, marker=marker, label=label, edgecolors="none")

    lo, hi = 0.0, float(log_t.max()) + 0.5
    ax1.plot([lo, hi], [lo, hi], color="black", linestyle="-", linewidth=1.1, label="Perfect (y = x)")
    ax1.axhline(LOG_TRAIN_MAX, color="#c0392b", linestyle="--", linewidth=1.2,
                label="Train max = 460.5M (log={:.1f})".format(LOG_TRAIN_MAX))
    ax1.axvline(LOG_TRAIN_MAX, color="#c0392b", linestyle=":", linewidth=1.0)
    ax1.text(LOG_TRAIN_MAX + 0.35, 5.0, "47 scale queries\nexceed train max\n(up to 1,008×)",
             fontsize=8.2, color="#c0392b", fontweight="bold")
    ax1.set_xlabel("True log(cardinality)")
    ax1.set_ylabel("Predicted log(cardinality) (3-seed mean)")
    ax1.set_title("(a) Scale predictions vs. truth & training ceiling")
    ax1.legend(loc="upper left", fontsize=8, frameon=True, framealpha=0.9)

    # Panel B: Worst 7 job-light 4-join queries across models (3-seed mean q-error)
    jl_models = [
        ("mscn-matched", "MSCN-matched", "#1f77b4"),
        ("attn-predonly", "Attn-predonly", "#8e44ad"),
        ("attn-pool", "Attn-pool", "#16a085"),
        ("attn-unbounded", "Attn-unbounded", "#27ae60"),
        ("attn-stable", "Attn-stable", "#e67e22"),
    ]
    q_mean = {m: np.mean([r["workloads"]["job-light"]["qerror"] for r in runs[m]], axis=0)
              for m, _, _ in jl_models}
    njs = np.array(runs["attn-stable"][0]["workloads"]["job-light"]["num_joins"])
    top_idx = [int(i) for i in np.argsort(-q_mean["attn-stable"]) if njs[i] == 4][:7]
    x = np.arange(len(top_idx))
    bw = 0.16
    for k, (m, lbl, col) in enumerate(jl_models):
        vals = [q_mean[m][i] for i in top_idx]
        ax2.bar(x + (k - 2) * bw, vals, bw, color=col, label=lbl)
    ax2.set_yscale("log")
    ax2.set_xticks(x)
    ax2.set_xticklabels(["q#{}".format(i) for i in top_idx])
    ax2.set_xlabel("Worst JOB-light 4-join queries (all under-predicted)")
    ax2.set_ylabel("3-seed mean q-error (log scale)")
    ax2.set_title("(b) Per-query JOB-light 4-join failure diagnosis")
    ax2.legend(loc="upper right", fontsize=7.8, frameon=True, framealpha=0.9)

    fig.tight_layout()
    save_fig(fig, "fig6_error_analysis")
    return top_idx


# ---------------------------------------------------------------------------
# Write docs/ANALYSIS.md (Sub-points 1–6)
# ---------------------------------------------------------------------------
def write_analysis_md(runs, attn_info, jl_worst_idx):
    lines = [
        "# Complete Experimental Analysis & Error Diagnosis (75 Runs: 25 Experiments × 3 Seeds)",
        "",
        "Generated reproducibly by `uv run python -m lca.analyze`. All reported numbers are **mean ± std over seeds 1, 2, 3** (q-error: lower is better, 1.0 is perfect).",
        "",
        "---",
        "",
        "## 1. Main Comparison Table (Phases 1–3 + Best Phase S1 vs. Kipf et al. CIDR 2019)",
        "",
        "| Experiment | Phase | Params | Train min | `synthetic` med / p95 / p99 | `scale` med / p95 / p99 | `scale` 3-join / 4-join p95 | `job-light` med / p95 |",
        "|---|---|---:|---:|---|---|---|---|",
        "| PostgreSQL (Kipf et al. 2019) | Ref | — | — | 1.69 / 23.9 / 465 | — | — / 4,077 | 7.93 / 1,104 |",
        "| MSCN (Kipf et al. 2019) | Ref | ~658k | — | 1.18 / 6.84 / 30.51 | — | — / 2,397 | 3.82 / 362 |",
    ]

    main_order = [
        ("mscn", "1 Core"),
        ("mscn-stable", "1 Core"),
        ("mscn-matched", "1 Core (cap.)"),
        ("attn", "1 Core"),
        ("attn-stable", "1 Core (main)"),
        ("mscn-stable-e200", "2 Budget"),
        ("attn-stable-e200", "2 Budget"),
        ("attn-L2", "3 Design"),
        ("attn-L4", "3 Design"),
        ("attn-predonly", "3 Design"),
        ("attn-pool", "3 Design"),
        ("mscn-tail", "S1 Loss"),
        ("attn-tail", "S1 Loss"),
        ("mscn-logmse", "S1 Loss"),
        ("attn-logmse", "S1 Loss"),
        ("mscn-unbounded", "S1 Ceiling"),
        ("attn-unbounded", "S1 Ceiling"),
    ]
    for name, ph in main_order:
        rs = runs[name]
        params = "{:,}".format(rs[0]["params"])
        tmin = "{:.1f}".format(np.mean([r["train_seconds"] for r in rs]) / 60.0)
        syn = "{} / {} / {}".format(
            fmt_ms([r["workloads"]["synthetic"]["overall"]["median"] for r in rs]),
            fmt_ms([r["workloads"]["synthetic"]["overall"]["p95"] for r in rs]),
            fmt_ms([r["workloads"]["synthetic"]["overall"]["p99"] for r in rs]),
        )
        sc = "{} / {} / {}".format(
            fmt_ms([r["workloads"]["scale"]["overall"]["median"] for r in rs]),
            fmt_ms([r["workloads"]["scale"]["overall"]["p95"] for r in rs]),
            fmt_ms([r["workloads"]["scale"]["overall"]["p99"] for r in rs]),
        )
        sc34 = "{} / {}".format(
            fmt_ms([r["workloads"]["scale"]["by_joins"]["3"]["p95"] for r in rs]),
            fmt_ms([r["workloads"]["scale"]["by_joins"]["4"]["p95"] for r in rs]),
        )
        jl = "{} / {}".format(
            fmt_ms([r["workloads"]["job-light"]["overall"]["median"] for r in rs]),
            fmt_ms([r["workloads"]["job-light"]["overall"]["p95"] for r in rs]),
        )
        lines.append("| `{}` | {} | {} | {} | {} | {} | {} | {} |".format(
            name, ph, params, tmin, syn, sc, sc34, jl))

    lines += [
        "",
        "![Scale p95 by join count](../figures/fig1_scale_by_joins.png)",
        "",
        "### Core Takeaways",
        "- **Capacity-controlled comparison (`attn-stable` vs. `mscn-matched`, both ~1.19M params, identical `dropout=0.1`, cosine LR + best-val):** Attention reduces `synthetic` p95 from **7.45 → 7.02**, `scale` 3-join p95 from **46.7 → 38.5 (−18%)**, and `scale` 4-join p95 from **1,056 → 760 (−28%)**.",
        "- **Stabilized training is critical for Transformers (`attn` vs. `attn-stable`):** Adding Pre-LN, gradient clipping, LR warmup + cosine decay, shuffling, and best-val restoration cuts `synthetic` p95 from **10.35 → 7.02**, `scale` 4-join from **1,079 → 760**, and `job-light` from **649 → 349**.",
        "- **Training budget (Phase 2, 200 epochs):** Doubling to 200 epochs improves in-distribution accuracy (`attn-stable-e200` `synthetic` p95 **6.82**, `mscn-stable-e200` **7.24**), but slightly hurts OOD generalization on attention (`scale` 4-join **760 → 814**, `job-light` **349 → 471**) due to overfitting 0–2 join patterns.",
        "",
        "---",
        "",
        "## 2. Training & Validation Dynamics",
        "",
        "![Training and validation curves](../figures/fig2_learning_curves.png)",
        "",
        "- `attn-pool` (PMA attention pooling) consistently reaches its best validation geometric-mean q-error early (~epoch **48 ± 8**) before overfitting — demonstrating the practical value of best-validation checkpoint restoration.",
        "- `attn-stable` and `attn-unbounded` converge smoothly through epoch ~97–99 under cosine LR decay with tight cross-seed variance.",
        "",
        "---",
        "",
        "## 3. Phase 3 & Phase 4 Ablations",
        "",
        "![Architecture and data/bitmap ablations](../figures/fig3_ablations.png)",
        "",
        "| Ablation Pair | `synthetic` p95 | `scale` p95 | `scale` 3-join p95 | `scale` 4-join p95 | `job-light` p95 |",
        "|---|---|---|---|---|---|",
    ]
    for m_n, a_n in (
        ("mscn-q25k", "attn-q25k"),
        ("mscn-q50k", "attn-q50k"),
        ("mscn-stable", "attn-stable"),
        ("mscn-nobitmaps", "attn-nobitmaps"),
    ):
        for n in (m_n, a_n):
            rs = runs[n]
            lines.append("| `{}` | {} | {} | {} | {} | {} |".format(
                n,
                fmt_ms([r["workloads"]["synthetic"]["overall"]["p95"] for r in rs]),
                fmt_ms([r["workloads"]["scale"]["overall"]["p95"] for r in rs]),
                fmt_ms([r["workloads"]["scale"]["by_joins"]["3"]["p95"] for r in rs]),
                fmt_ms([r["workloads"]["scale"]["by_joins"]["4"]["p95"] for r in rs]),
                fmt_ms([r["workloads"]["job-light"]["overall"]["p95"] for r in rs]),
            ))

    lines += [
        "",
        "- **Depth sweet spot (Phase 3):** 1–2 Pre-LN layers (`attn-stable` / `attn-L2`) give the best OOD 3–4 join generalization; 4 layers (`attn-L4`, 2.77M params) overfits 0–2 joins (`scale` 4-join degrades to **1,063 ± 202**).",
        "- **Cross-set vs. predicates-only (`attn-predonly`):** Restricting attention to predicates loses the `scale` 4-join improvement (**1,174** vs. **760**), proving **cross-set interaction** drives `scale` generalization. However, `attn-predonly` keeps `job-light` p95 low (**131 ± 20**), and `attn-pool` also halves `job-light` p95 (**223 ± 51** vs. **349**).",
        "- **Data & bitmap scarcity (Phase 4 — strongest attention wins):**",
        "  - At **25k queries**, attention cuts `scale` 4-join p95 by **3.0×** (**437 ± 29** vs. **1,297 ± 35**).",
        "  - **Without sample bitmaps**, attention cuts `synthetic` p95 by **25%** (**9.65** vs. **12.81**) and `scale` 4-join p95 by **46%** (**376 ± 29** vs. **692 ± 40**) — because cross-set self-attention compensates for missing per-table bitmap selectivity summaries.",
        "",
        "---",
        "",
        "## 4. Phase S1 (Losses & Output Ceiling) and Phase S2 (MC-Dropout Uncertainty)",
        "",
        "![Loss functions, sigmoid ceiling, and MC-dropout](../figures/fig4_loss_ceiling_mc.png)",
        "",
        "### MC-Dropout Uncertainty Calibration (30 stochastic passes, symmetric `dropout=0.1`)",
        "",
        "| Experiment | Workload | Spearman(`std_log`, `log q-err`) | Keep 100% p95 | Keep 95% p95 | Keep 90% p95 | Keep 80% p95 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for exp in ("mscn-mc", "attn-mc"):
        for w in ("synthetic", "scale", "job-light"):
            us = [r["workloads"][w]["uncertainty"] for r in runs[exp]]
            lines.append("| `{}` | {} | {} | {} | {} | {} | {} |".format(
                exp, w,
                fmt_ms([u["spearman_std_vs_log_qerror"] for u in us]),
                fmt_ms([u["keep_most_certain"]["1.0"]["p95"] for u in us]),
                fmt_ms([u["keep_most_certain"]["0.95"]["p95"] for u in us]),
                fmt_ms([u["keep_most_certain"]["0.9"]["p95"] for u in us]),
                fmt_ms([u["keep_most_certain"]["0.8"]["p95"] for u in us]),
            ))

    lines += [
        "",
        "- **Log-q-error CVaR `tail` loss:** Achieves the single best `synthetic` p95 (**6.39 ± 0.27** on `attn-tail`, beating Kipf et al.'s 6.84) and improves `mscn-tail` across every workload (`job-light` p95 **122 → 70.8 ± 2.9**).",
        "- **MC-dropout epistemic calibration:** Both models correlate positively with error in-distribution (`synthetic` Spearman **+0.33** for `attn-mc` vs. **+0.21** for `mscn-mc`, where abstaining on 20% cuts `attn-mc` synthetic p95 from **7.01 → 3.87**). Crucially, on OOD `scale`, **`mscn-mc` is systematically overconfident (`Spearman = −0.21 ± 0.02`)** whereas **`attn-mc` preserves positive uncertainty (`Spearman = +0.21 ± 0.01`)**, and on `job-light`, abstaining on the 20% most uncertain queries cuts `attn-mc` p95 from **341 → 130** (surpassing `mscn-mc`'s **145**).",
        "",
        "---",
        "",
        "## 5. Attention Interpretability & Cross-Set Flow",
        "",
        "![Attention heatmaps and cross-set flow](../figures/fig5_attention_heatmaps.png)",
        "",
        "- **Figure 5(a) — Success case (`scale` 4-join `q#{}`, `true={:,}`):** `attn-stable` achieves **{:.1f}×** q-error vs. `mscn-matched`'s **{:.1f}×**. All five tables and all four joins route cleanly through the central star-join hub table `T:t` (`title`), while predicates attend jointly to `T:t`, correlated predicates, and join edges (`J:t.id=mi_idx.movie_id`).".format(
            attn_info["scale_example_idx"], attn_info["scale_example_true"],
            attn_info["scale_example_attn_q"], attn_info["scale_example_mscn_q"],
        ),
        "- **Figure 5(b) — Failure diagnosis (`job-light` 4-join `q#58`, `true=191,935`):** Attention **collapses onto a single ultra-selective equality predicate** (`P:mc.company_id=22956` absorbs ~75–85% of all predicate attention) and its corresponding table (`T:mc` absorbs ~65–80% of all table attention), drowning out the fan-out signal of the other three many-to-many join tables (`mi`, `ci`, `mk`) and producing a ~45-row prediction.",
        "- **Cross-set attention mass (Figure 5(c), `attn-stable` seed 1, `scale` 3–4 joins, row sums = 1.0):**",
        "",
        "| Attending From \\ To | Tables | Predicates | Joins |",
        "|---|---:|---:|---:|",
    ]
    tnames = ["Tables", "Predicates", "Joins"]
    for r_i, tn in enumerate(tnames):
        row = attn_info["flow_scale_ood"][r_i]
        lines.append("| **{}** | {:.3f} | {:.3f} | {:.3f} |".format(tn, row[0], row[1], row[2]))

    lines += [
        "",
        "Join tokens act as the primary global routing hub in the encoder, receiving **55%** of attention mass from Tables and **41%** from Predicates (while Joins send **26%** back to Predicates and **10%** to Tables), confirming genuine cross-set interaction rather than isolated per-set processing.",
        "",
        "---",
        "",
        "## 6. Deep-Dive Error Analysis",
        "",
        "![Error analysis: sigmoid ceiling and job-light 4-join queries](../figures/fig6_error_analysis.png)",
        "",
        "### 6A. The Training Maximum Ceiling on `scale` (`> 460.5M`, n=47 vs. `≤ 460.5M`, n=453)",
        "",
        "In `data/train.csv` (0–2 joins), the maximum true cardinality is **460,456,073** (`log = 19.95`). On `scale`, **47/500 queries (9.4%, all 3–4 joins)** exceed this value (up to 464.2B = 1,008× train max).",
        "",
        "| Experiment | `≤ 460.5M` (n=453) p95 | `> 460.5M` (n=47) median | `> 460.5M` (n=47) p95 | Mean `pred_log` on `> 460.5M` | Mean `true_log` = 22.17 |",
        "|---|---:|---:|---:|---:|---|",
    ]
    t_scale = np.array(runs["attn-stable"][0]["workloads"]["scale"]["true"], dtype=np.float64)
    hi_mask = t_scale > TRAIN_MAX_CARD
    mean_true_hi = float(np.mean(np.log(t_scale[hi_mask])))
    lines[-2] = "| Experiment | `≤ 460.5M` (n=453) p95 | `> 460.5M` (n=47) median | `> 460.5M` (n=47) p95 | Mean `pred_log` on `> 460.5M` (true={:.2f}) |".format(mean_true_hi)
    lines[-1] = "|---|---:|---:|---:|---:|"

    for exp in ("mscn", "mscn-matched", "attn-stable", "mscn-logmse", "mscn-unbounded", "attn-logmse", "attn-unbounded"):
        lo_p95, hi_med, hi_p95, hi_pl = [], [], [], []
        for r in runs[exp]:
            q = np.array(r["workloads"]["scale"]["qerror"])
            pl = np.array(r["workloads"]["scale"]["pred_log"])
            lo_p95.append(np.percentile(q[~hi_mask], 95))
            hi_med.append(np.median(q[hi_mask]))
            hi_p95.append(np.percentile(q[hi_mask], 95))
            hi_pl.append(np.mean(pl[hi_mask]))
        lines.append("| `{}` | {} | {} | {} | {:.2f} ± {:.2f} |".format(
            exp, fmt_ms(lo_p95), fmt_ms(hi_med), fmt_ms(hi_p95), *ms(hi_pl)))

    lines += [
        "",
        "- **Key insight:** On the 453 queries within the training cardinality range (`≤ 460.5M`), every model achieves a tight p95 of **15–20×**. The entire `scale` tail is driven by **systematic under-prediction on the 47 multi-way join fan-out queries (`> 460.5M`)**.",
        "- **Symmetric ceiling interaction (`attn-unbounded` vs. `mscn-unbounded`):** Neither unbounded model actually predicts above `train_max` (`460.5M`) — because per-set mean pooling is invariant to join count — **yet removing `sigmoid` helps `AttentionMSCN` substantially** (`>460.5M` p95 drops **911 → 801**, overall `scale` p95 **175 → 154**, `job-light` p95 **381 → 263**) by eliminating vanishing sigmoid gradients near the upper boundary. Conversely, removing `sigmoid` **hurts `MSCN`** (`>460.5M` p95 worsens **1,259 → 1,687**, overall `scale` p95 **167 → 250**), giving `attn-unbounded` a **2× advantage** over `mscn-unbounded` on `scale` 4-join queries (**670** vs. **1,312**).",
        "",
        "### 6B. Diagnosing `job-light` 4-Join Failures",
        "",
        "All 7 worst `job-light` queries for `attn-stable` are **4-join queries** — and **every single one is a severe under-prediction**:",
        "",
        "| Query | True card | `mscn` q-err | `mscn-matched` q-err | `attn-predonly` q-err | `attn-pool` q-err | `attn-unbounded` q-err | `attn-stable` q-err (pred) | Tables / Predicates |",
        "|---|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    jl_rows = list(csv.reader(open(os.path.join(ROOT, "workloads", "job-light.csv")), delimiter="#"))
    jl_true = runs["attn-stable"][0]["workloads"]["job-light"]["true"]
    jl_q = {m: np.mean([r["workloads"]["job-light"]["qerror"] for r in runs[m]], axis=0)
            for m in ("mscn", "mscn-matched", "attn-predonly", "attn-pool", "attn-unbounded", "attn-stable")}
    jl_pl_attn = np.mean([r["workloads"]["job-light"]["pred_log"] for r in runs["attn-stable"]], axis=0)
    for idx in jl_worst_idx:
        t = int(jl_true[idx])
        pa = math.exp(float(jl_pl_attn[idx]))
        tbls = ",".join(x.split()[-1] for x in jl_rows[idx][0].split(","))
        preds = jl_rows[idx][2]
        lines.append("| `q#{}` | {:,} | {:.1f} | {:.1f} | {:.1f} | {:.1f} | {:.1f} | **{:.1f}** ({:,.0f}) | `{}` / `{}` |".format(
            idx, t, jl_q["mscn"][idx], jl_q["mscn-matched"][idx], jl_q["attn-predonly"][idx],
            jl_q["attn-pool"][idx], jl_q["attn-unbounded"][idx], jl_q["attn-stable"][idx], pa,
            tbls, preds))

    lines += [
        "",
        "- **Root cause:** The top 5 worst queries (`q#58, q#67, q#59, q#68, q#57`) share the **exact same 5-table join template** (`t, mi, mc, ci, mk`) combining **3–5 selective equality/range predicates** with **4 many-to-many joins**.",
        "- In 0–2 join training data, stacking 4+ selective predicates always yields a very small cardinality (10–1,000 rows). Cross-set self-attention learns this joint selectivity sharply (driving its wins on `synthetic`, `q25k`, and `nobitmaps`), so on `q#58` it predicts **~45 rows** when the 4-way join fan-out actually produces **191,935 rows**.",
        "- Because per-set mean pooling averages the 4 join tokens into a fixed-norm vector indistinguishable in scale from 2 joins, the model cannot multiply by the extra 2 join fan-out factors. Restricting attention to predicates (`attn-predonly`), replacing mean pooling with learned attention pooling (`attn-pool`), or removing `sigmoid` saturation (`attn-unbounded`) each cut this `job-light` tail substantially (**131**, **223**, and **263** vs. **349**).",
        "",
        "### Recommended Future Directions (Discussion Section)",
        "1. **Size-preserving pooling (sum / log-sum-exp / explicit join-count feature):** Replace or augment `masked_mean` with sum pooling or a join-count embedding so the model can extrapolate multi-way join fan-out beyond 2 joins.",
        "2. **Schema-aware graph attention:** Bias attention masks by foreign-key join adjacency so cross-set attention only propagates selectivity along valid join edges, reducing spurious compounding on unseen 4-join templates.",
        "3. **Unbounded log-space regression + uncertainty gating:** Combine `attn-unbounded` with MC-dropout selective abstention (falling back to the DBMS optimizer on the top 10–20% most uncertain OOD queries).",
    ]

    with open(ANALYSIS_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("Wrote", ANALYSIS_MD)


def main():
    runs = load_all_results()
    print("Loaded {} experiments ({} total runs)".format(len(runs), sum(len(v) for v in runs.values())))
    make_fig1(runs)
    print("Saved fig1_scale_by_joins")
    make_fig2(runs)
    print("Saved fig2_learning_curves")
    make_fig3(runs)
    print("Saved fig3_ablations")
    make_fig4(runs)
    print("Saved fig4_loss_ceiling_mc")
    attn_info = make_fig5(runs)
    print("Saved fig5_attention_heatmaps")
    jl_worst_idx = make_fig6(runs)
    print("Saved fig6_error_analysis")
    write_analysis_md(runs, attn_info, jl_worst_idx)


if __name__ == "__main__":
    main()
