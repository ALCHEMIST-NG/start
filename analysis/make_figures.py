"""Paper figures for the v2 manuscript (static PDF + PNG preview).

Reads the CSVs written by build_manuscript_assets.py (paper/v2_draft/stats/) and the
validated results in results/v2/. Writes paper/v2_draft/figures/*.{pdf,png}.

Style follows a small fixed system: categorical slots blue / orange / aqua in that order
(validated for colour-vision deficiency, all pairs), text in neutral inks, hairline solid
grid, dashed reference lines that carry their own name and number, and a second channel
(marker shape / line style) on every series so the figures survive greyscale printing.

Usage: python analysis/make_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
STATS = ROOT / "paper" / "v2_draft" / "stats"
FIG = ROOT / "paper" / "v2_draft" / "figures"
V2 = ROOT / "results" / "v2"

# ── style tokens ──
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
COL_W, TEXT_W = 3.5, 7.16  # IEEE column / text width, inches

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 7, "axes.titlesize": 7.5,
    "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
    "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "grid.linestyle": "-", "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "xtick.major.size": 0, "ytick.major.size": 0, "xtick.major.pad": 3, "ytick.major.pad": 3,
    "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "pdf.fonttype": 42, "ps.fonttype": 42, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
})
LW = 1.5           # data line
MS = 4.5           # marker size (pt)
RING = dict(markeredgecolor=SURFACE, markeredgewidth=0.9)


def ref_line(ax, y=None, x=None, label="", where="right", va="bottom"):
    """Dashed reference line in the secondary ink, labelled with its name and value."""
    if y is not None:
        ax.axhline(y, color=INK2, lw=1.0, ls=(0, (4, 3)), zorder=1)
        xpos = 0.99 if where == "right" else 0.01
        ax.text(xpos, y, label, transform=ax.get_yaxis_transform(), ha="right" if where == "right" else "left",
                va=va, fontsize=6, color=INK2)
    else:
        ax.axvline(x, color=INK2, lw=1.0, ls=(0, (4, 3)), zorder=1)


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png", dpi=300)
    plt.close(fig)


# ═══════════════ Fig. 1  consistency losses: CVR down, exact match down ═══════════════

def fig_tradeoff():
    runs = pd.read_csv(V2 / "nb1" / "results_nb1" / "all_runs_nb1.csv")
    noise = pd.read_csv(STATS / "noise_floor.csv")
    nf_ex = noise[noise.metric == "joint_exact_match"].delta.abs().max() * 100
    nf_cvr = noise[noise.metric == "cvr_pct"].delta.abs().max()
    methods = ["additive_v1", "exact_semantic", "entropy_gated_semantic", "cross_task_conditioned"]
    labels = ["Additive penalty", "Exact semantic", "EG", "EG + cross-task"]
    decs = [("raw", "Argmax", BLUE, "o"), ("repaired", "Rule repair", ORANGE, "s"), ("cal_legal_argmax", "Calibrated legal argmax", AQUA, "D")]

    def delta(m, d, met, scale):
        a = runs[(runs.method == m) & (runs.decoding == d)].sort_values("seed")[met].values
        b = runs[(runs.method == "unconstrained") & (runs.decoding == d)].sort_values("seed")[met].values
        return (a - b) * scale

    fig, axes = plt.subplots(1, 2, figsize=(TEXT_W, 1.75), gridspec_kw={"width_ratios": [1, 1.35], "wspace": 0.08}, sharey=True)
    ypos = np.arange(len(methods))[::-1]

    ax = axes[0]
    ax.axvspan(-nf_cvr, nf_cvr, color=GRID, lw=0, zorder=0)
    ax.axvline(0, color=AXIS, lw=0.8, zorder=1)
    for i, m in enumerate(methods):
        dd = delta(m, "raw", "cvr_pct", 1.0)
        ax.plot(dd, [ypos[i]] * 3, ls="none", marker="o", ms=3, mfc="none", mec=BLUE, mew=0.8, zorder=3)
        ax.plot(dd.mean(), ypos[i], ls="none", marker="o", ms=MS + 1, color=BLUE, zorder=4, **RING)
        ax.text(dd.mean(), ypos[i] + 0.28, f"{dd.mean():+.2f}", ha="center", va="bottom", fontsize=6, color=INK)
    ax.set_yticks(ypos, labels)
    ax.set_ylim(-0.6, len(methods) - 0.35)
    ax.set_xlabel("$\\Delta$ CVR vs. unconstrained, argmax (pp)")
    ax.set_title("(a) Violations fall under argmax decoding", loc="left", color=INK)
    ax.text(nf_cvr, -0.55, f" re-run noise $\\pm${nf_cvr:.2f}", fontsize=5.5, color=INK2, va="bottom", ha="left")

    ax = axes[1]
    ax.axvspan(-nf_ex, nf_ex, color=GRID, lw=0, zorder=0)
    ax.axvline(0, color=AXIS, lw=0.8, zorder=1)
    off = {"raw": 0.22, "repaired": 0.0, "cal_legal_argmax": -0.22}
    for d, dl, c, mk in decs:
        for i, m in enumerate(methods):
            dd = delta(m, d, "joint_exact_match", 100.0)
            ax.plot(dd, [ypos[i] + off[d]] * 3, ls="none", marker=mk, ms=2.6, mfc="none", mec=c, mew=0.7, zorder=3)
            ax.plot(dd.mean(), ypos[i] + off[d], ls="none", marker=mk, ms=MS, color=c, zorder=4, label=dl if i == 0 else None, **RING)
    ax.set_xlabel("$\\Delta$ joint exact match vs. unconstrained, same decoding (pp)")
    ax.set_title("(b) Joint exact match falls under every decoding", loc="left", color=INK)
    ax.text(nf_ex, -0.55, f" re-run noise $\\pm${nf_ex:.2f}", fontsize=5.5, color=INK2, va="bottom", ha="left")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.10), ncol=3, handletextpad=0.2, columnspacing=1.0, borderaxespad=0)
    for a in axes:
        a.grid(axis="y", visible=False)
    fig.text(0.5, -0.12, "Open marks: the three seeds. Filled: their mean. Grey band: largest change from re-training an identical configuration.",
             ha="center", fontsize=6, color=INK2)
    save(fig, "fig_consistency_tradeoff")


# ═══════════════ Fig. 2  lambda sweep ═══════════════

def fig_lambda():
    abl = pd.read_csv(V2 / "nb2" / "results_nb2" / "ablations_nb2.csv")
    lam = abl[abl.ablation.str.startswith("lambda=")].copy()
    lam["lam"] = lam.ablation.str.replace("lambda=", "").astype(float)
    lam = lam.sort_values("lam")
    x = np.arange(len(lam))
    xt = [f"{v:g}" for v in lam.lam]
    panels = [("cvr_pct", "CVR (%)", "(a) Violation rate", 2), ("joint_exact_match", "Joint exact match", "(b) Joint exact match", 4),
              ("official_1c", "Official 1C", "(c) Official 1C", 4)]
    fig, axes = plt.subplots(1, 3, figsize=(TEXT_W, 1.55), gridspec_kw={"wspace": 0.32})
    for ax, (c, yl, title, dg) in zip(axes, panels):
        y = lam[c].values
        ax.plot(x, y, color=BLUE, lw=LW, marker="o", ms=MS, zorder=3, **RING)
        ax.set_xticks(x, xt)
        ax.set_xlabel("$\\lambda_{\\max}$ (EG loss weight; 0 = no loss)")
        ax.set_ylabel(yl)
        ax.set_title(title, loc="left", color=INK)
        ax.grid(axis="x", visible=False)
        ax.annotate(f"{y[-1]:.{dg if c != 'cvr_pct' else 2}f}", (x[-1], y[-1]), xytext=(0, 5), textcoords="offset points",
                    ha="center", fontsize=6, color=INK)
        if c != "cvr_pct":
            ref_line(ax, y=y[0], label=f"$\\lambda_{{\\max}}=0$: {y[0]:.4f}", va="top" if c == "joint_exact_match" else "bottom")
        else:
            ax.annotate(f"{y[0]:.2f}", (x[0], y[0]), xytext=(4, 2), textcoords="offset points", fontsize=6, color=INK)
    fig.text(0.5, -0.14, "BanglaBERT, seed 42, argmax decoding. One run per point; re-training an identical configuration moved Official 1C by up to 0.0043.",
             ha="center", fontsize=6, color=INK2)
    save(fig, "fig_lambda_sweep")


# ═══════════════ Fig. 3  ERASER curves, Type head ═══════════════

def fig_eraser():
    e = pd.read_csv(STATS / "eraser_curves.csv")
    e = e[e["head"] == "type"]
    fig, axes = plt.subplots(2, 2, figsize=(COL_W, 2.55), sharex=True, gridspec_kw={"hspace": 0.32, "wspace": 0.38})
    series = [("unconstrained", "Unconstrained", BLUE, "o", "-"), ("eg", "EG", ORANGE, "s", (0, (3, 1.5)))]
    for j, (attr, an) in enumerate([("attention", "Attention"), ("grad_x_input", "Gradient$\\times$input")]):
        for i, (met, ml) in enumerate([("comprehensiveness", "Comprehensiveness $\\uparrow$"), ("sufficiency", "Sufficiency $\\downarrow$")]):
            ax = axes[i, j]
            for key, lab, c, mk, ls in series:
                s = e[(e.model == key) & (e.attributor == attr)].sort_values("k")
                ax.plot(s.k * 100, s[met], color=c, lw=LW, ls=ls, marker=mk, ms=MS - 0.5, label=lab, zorder=3, **RING)
            ax.set_xscale("log")
            ax.set_xticks([5, 10, 20, 50], ["5", "10", "20", "50"])
            ax.minorticks_off()
            if i == 0:
                ax.set_title(an, color=INK)
            if j == 0:
                ax.set_ylabel(ml)
            if i == 1:
                ax.set_xlabel("Top-$k$ tokens (%)")
    axes[0, 0].legend(loc="lower left", bbox_to_anchor=(0.0, 1.22), ncol=2, borderaxespad=0, handlelength=2.2)
    save(fig, "fig_eraser_type")


# ═══════════════ Fig. 4  LLM decoding ladder ═══════════════

def fig_llm():
    s = pd.read_csv(STATS / "llm_ladder.csv")
    ref = pd.read_csv(STATS / "llm_slice_bert_reference.csv")
    reg = json.load(open(ROOT / "paper" / "v2_draft" / "numbers.json"))
    maj = {"official_1c": reg["llm.slice.majority.official_1c"]["value"], "avg_macro_f1": reg["llm.slice.majority.avg_macro_f1"]["value"]}
    bert = {m: ref[(ref.model == "unconstrained") & (ref.decoding == "raw") & (ref.metric == m)]["mean"].iloc[0] for m in maj}
    models = [("TigerLLM_1B_5shot", "TigerLLM-1B, 6-shot"), ("Qwen25_3B_5shot", "Qwen2.5-3B, 6-shot"), ("TigerLLM_1B_QLoRA", "TigerLLM-1B, QLoRA")]
    levels = ["L0_freeform", "L1_schema_cfg", "L2a_logic_cfg_type_first", "L2b_logic_cfg_sev_first"]
    lv = ["L0", "L1", "L2a", "L2b"]
    fig, axes = plt.subplots(2, 3, figsize=(TEXT_W, 2.7), sharey="row", sharex=True, gridspec_kw={"hspace": 0.18, "wspace": 0.06})
    for r, (met, ml) in enumerate([("official_1c", "Official 1C"), ("avg_macro_f1", "Avg macro-F1")]):
        for c, (mk, mt) in enumerate(models):
            ax = axes[r, c]
            y = [s[(s.model == mk) & (s["mode"] == L)][met].iloc[0] for L in levels]
            x = np.arange(4)
            ax.vlines(x, 0, y, color=BLUE, lw=LW, zorder=2)
            ax.plot(x, y, ls="none", marker="o", ms=MS, color=BLUE, zorder=3, **RING)
            for xi, yi in zip(x, y):
                ax.text(xi, yi + 0.018, f"{yi:.2f}", ha="center", va="bottom", fontsize=5.8, color=INK)
            ref_line(ax, y=bert[met], label=f"BanglaBERT\n{bert[met]:.2f}", va="bottom")
            ref_line(ax, y=maj[met], label=f"All-None\n{maj[met]:.2f}", va="top")
            ax.set_xticks(x, lv)
            ax.set_xlim(-0.6, 4.9)  # right margin holds the reference-line labels
            ax.grid(axis="x", visible=False)
            if r == 0:
                ax.set_title(mt, color=INK)
            if c == 0:
                ax.set_ylabel(ml)
        axes[r, 0].set_ylim(0, 0.85 if met == "official_1c" else 0.68)
    fig.text(0.5, -0.04, "1,000-comment stratified test slice. L0 free generation; L1 schema-constrained; L2a/L2b rule-constrained (Type first / Severity first). "
             "Dashed: BanglaBERT unconstrained (3-seed mean) and the all-None baseline on the same slice.", ha="center", fontsize=6, color=INK2, wrap=True)
    save(fig, "fig_llm_ladder")


# ═══════════════ Fig. 5  dev-set dynamics ═══════════════

def fig_dynamics():
    h = pd.read_csv(STATS / "blp_dev_history.csv")
    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 1.45), gridspec_kw={"wspace": 0.45})
    for key, lab, c, mk, ls in [("unconstrained", "Unconstrained", BLUE, "o", "-"), ("entropy_gated_semantic", "EG", ORANGE, "s", (0, (3, 1.5)))]:
        for k, sd in enumerate(sorted(h.seed.unique())):
            s = h[(h.method == key) & (h.seed == sd)].sort_values("epoch")
            for ax, col in zip(axes, ["dev_cvr", "dev_official_1c"]):
                ax.plot(s.epoch, s[col], color=c, lw=1.0, ls=ls, label=lab if (k == 0 and col == "dev_cvr") else None, zorder=2)
                be = s[s.epoch == s.best_epoch.iloc[0]]
                ax.plot(be.epoch, be[col], ls="none", marker=mk, ms=MS - 0.5, color=c, zorder=3, **RING)
    axes[0].set_ylabel("Dev CVR (%)")
    axes[1].set_ylabel("Dev Official 1C")
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.set_xticks(range(1, int(h.epoch.max()) + 1))
        ax.grid(axis="x", visible=False)
    axes[0].legend(loc="lower left", bbox_to_anchor=(0.0, 1.03), ncol=2, borderaxespad=0, handlelength=2.2)
    fig.text(0.5, -0.2, "One line per seed; marker = epoch selected on dev. EG weight $\\lambda$ rises linearly from 0.01 to 1 over 8 epochs.",
             ha="center", fontsize=5.8, color=INK2)
    save(fig, "fig_dev_dynamics")


# ═══════════════ threshold curve: losses sit on the unconstrained model's threshold curve ═══════════════

def fig_threshold():
    R = V2 / "nb1" / "results_nb1" / "npz"
    seeds = [42, 1337, 2024]
    methods = [("additive_v1", "Additive", "s"), ("exact_semantic", "Exact sem.", "D"),
               ("entropy_gated_semantic", "EG", "^"), ("cross_task_conditioned", "EG + cross", "v")]

    def metrics(d, delta):
        lt = d["test_lt"].copy()
        lt[:, 0] += delta
        pt, pg, ps = lt.argmax(1), d["test_lg"].argmax(1), d["test_ls"].argmax(1)
        yt, yg, ys = d["test_yt"], d["test_yg"], d["test_ys"]
        rec = (pt[yt != 0] != 0).mean()
        ex = ((pt == yt) & (pg == yg) & (ps == ys)).mean()
        onec = ((pt == yt).mean() + (pg == yg).mean() + (ps == ys).mean()) / 3
        return rec, ex, onec

    deltas = np.linspace(-1.2, 0.6, 37)
    curve = np.array([[metrics(np.load(R / f"unconstrained_seed{sd}.npz"), dl) for dl in deltas] for sd in seeds]).mean(0)
    base = np.array([metrics(np.load(R / f"unconstrained_seed{sd}.npz"), 0.0) for sd in seeds]).mean(0)
    pts = {m: np.array([metrics(np.load(R / f"{m}_seed{sd}.npz"), 0.0) for sd in seeds]).mean(0) for m, _, _ in methods}

    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 1.6), gridspec_kw={"wspace": 0.42})
    for ax, k, yl in [(axes[0], 1, "Joint exact match"), (axes[1], 2, "Official 1C")]:
        ax.plot(curve[:, 0], curve[:, k], color=BLUE, lw=LW, zorder=2)
        ax.plot(base[0], base[k], ls="none", marker="o", ms=MS + 0.5, color=BLUE, zorder=4, **RING)
        for m, lab, mk in methods:
            ax.plot(pts[m][0], pts[m][k], ls="none", marker=mk, ms=MS + 1, color=ORANGE, zorder=5, label=lab, **RING)
        ax.set_xlabel("Hate recall (test)")
        ax.set_ylabel(yl)
        lo, hi = min(p[0] for p in pts.values()) - 0.03, max(base[0], max(p[0] for p in pts.values())) + 0.02
        ax.set_xlim(base[0] - 0.035, hi)
        sel = (curve[:, 0] >= base[0] - 0.035) & (curve[:, 0] <= hi)
        yv = np.r_[curve[sel, k], [p[k] for p in pts.values()], base[k]]
        pad = (yv.max() - yv.min()) * 0.12
        ax.set_ylim(yv.min() - pad, yv.max() + pad)
        ax.annotate("$\\delta=0$", (base[0], base[k]), xytext=(5, 3), textcoords="offset points", fontsize=6, color=INK, va="bottom")
        ax.text(0.04, 0.05, "unconstrained,\nshifted threshold", transform=ax.transAxes, fontsize=5.8, color=BLUE, va="bottom")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, ["Loss: " + l[0]] + l[1:], loc="lower center", bbox_to_anchor=(0.5, 0.98), ncol=4, fontsize=5.8, handletextpad=0.1,
               columnspacing=0.9, borderaxespad=0)
    save(fig, "fig_threshold_curve")


def fig_lambda_col():
    """Single-column version of the lambda sweep: CVR and exact match."""
    abl = pd.read_csv(V2 / "nb2" / "results_nb2" / "ablations_nb2.csv")
    lam = abl[abl.ablation.str.startswith("lambda=")].copy()
    lam["lam"] = lam.ablation.str.replace("lambda=", "").astype(float)
    lam = lam.sort_values("lam")
    x = np.arange(len(lam))
    xt = [f"{v:g}".lstrip("0") if 0 < v < 1 else f"{v:g}" for v in lam.lam]
    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 1.35), gridspec_kw={"wspace": 0.42})
    for ax, (c, yl, dg) in zip(axes, [("cvr_pct", "CVR (%)", 2), ("joint_exact_match", "Joint exact match", 3)]):
        y = lam[c].values
        ax.plot(x, y, color=BLUE, lw=LW, marker="o", ms=MS, zorder=3, **RING)
        ax.set_xticks(x, xt)
        ax.set_xlabel("$\\lambda_{\\max}$ (0 = no loss)")
        ax.set_ylabel(yl)
        ax.grid(axis="x", visible=False)
    save(fig, "fig_lambda_col")


if __name__ == "__main__":
    fig_tradeoff()
    fig_lambda()
    fig_eraser()
    fig_llm()
    fig_dynamics()
    fig_threshold()
    fig_lambda_col()
    print(sorted(p.name for p in FIG.glob("*.pdf")))
