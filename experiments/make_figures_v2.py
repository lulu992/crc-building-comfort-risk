"""Figures for the ERE manuscript (v2 protocol) from results_rolling/rolling_*.json (settings M, X) and, when present
next to it, results_tx/ (setting T, Texas).

Run: python experiments/make_figures_v2.py [results_rolling] [paper_ere/figures]
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
import analyze_rolling as ar  # noqa: E402

BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "lines.linewidth": 1.6, "pdf.fonttype": 42,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
TITLE = {"M": "(a) M · 6 buildings · July → August", "X": "(b) X · 3 buildings · R2 → R1 (June)",
         "T": "(c) T · 20 houses · July → August"}
SHORT = {"M": "(a) M, 6 buildings", "X": "(b) X, 3 buildings", "T": "(c) T, 20 houses"}
ORDER = ("M", "X", "T")
NOMONTH = {}   # setting T, month removed: arm -> summary (results_tx_nomonth/ANALYSIS_nomonth.json)


def order(d):
    return [s for s in ORDER if s in d]


def legend_below(fig, axes, y=-0.12, ncol=4):
    hs, ls_ = [], []
    for ax in np.atleast_1d(axes):
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in ls_:
                hs.append(h); ls_.append(l)
    fig.legend(hs, ls_, loc="lower center", ncol=ncol, frameon=False, bbox_to_anchor=(0.5, y))


def fig_tradeoff(runs, an, outdir):
    fig, grid = plt.subplots(2, 2, figsize=(6.6, 5.4))
    grid = grid.ravel(); sts = order(runs); axes = grid[:len(sts)]
    for ax in grid[len(sts):]:
        ax.axis("off")
    for ax, s in zip(axes, sts):
        rs = runs[s]; cp, a0, a1, dp, b0, b1 = ar.fixed_split(rs[0]); L = ar.n_lam(rs[0])
        rk = np.mean([[ar.losses(r, dp, f"lam{k}", b0, b1).mean() for k in range(L)] for r in rs], 0)
        ck = np.mean([[ar.cost_ratio(r, dp, f"lam{k}", b0, b1) for k in range(L)] for r in rs], 0)
        ax.plot(rk, ck, color=BLUE, lw=1.4, zorder=2, label="deferral family, λ = 0, 0.1, …, 1")
        ax.scatter(rk, ck, s=10, color=BLUE, zorder=3, edgecolor="white", linewidth=0.6)
        ax.annotate("λ = 0\n(grid-only SAC)", (rk[0], ck[0]), xytext=(-4, 6), textcoords="offset points",
                    ha="right", fontsize=6.8, color=INK2)
        low = rk[-1] < 0.04  # anchor at the left edge (setting T): label to the right, below the curve
        ax.annotate("λ = 1 (anchor)", (rk[-1], ck[-1]), xytext=(6, -11) if low else (-8, 6), textcoords="offset points",
                    ha="left" if low else "right", fontsize=6.8, color=INK2)
        for name, key, col, mk in (("Comfort-weighted SAC", "comfort_weighted_sac", AQUA, "D"),
                                   ("Shielded SAC", "shielded_sac", MAGENTA, "^"),
                                   ("Lagrangian SAC, τ = 0.1", "lagrangian_sac_0.1", VIOLET, "v"),
                                   ("Lagrangian SAC, τ = 0.2", "lagrangian_sac_0.2", YELLOW, "v")):
            nmv = NOMONTH.get({"comfort_weighted_sac": "cw_sac", "lagrangian_sac_0.1": "lagr_0.1",
                               "lagrangian_sac_0.2": "lagr_0.2"}.get(key)) if s == "T" else None
            if nmv is not None:   # setting T: month removed from the observation (same August risk and cost)
                x, y = nmv["mean"]["risk_aug"], nmv["mean"]["cost_aug"]
                ax.scatter([x], [y], s=46, marker=mk, color=col, edgecolor="white", linewidth=0.9, zorder=4, label=name)
                continue
            if key not in rs[0]["runs"][dp]:
                continue
            x = np.mean([ar.losses(r, dp, key, b0, b1).mean() for r in rs])
            y = np.mean([ar.cost_ratio(r, dp, key, b0, b1) for r in rs])
            ax.scatter([x], [y], s=46, marker=mk, color=col, edgecolor="white", linewidth=0.9, zorder=4, label=name)
        groups = {}
        for al in sorted(an[s]["fixed"], key=float):
            rows = an[s]["fixed"][al]
            if not all(r["certified"] for r in rows):
                continue
            key = (round(np.mean([r["risk"] for r in rows]), 3), round(np.mean([r["cost"] for r in rows]), 3))
            groups.setdefault(key, []).append(float(al))
        y0, y1 = ax.get_ylim()
        up = np.mean([k[1] for k in groups]) < y0 + 0.3 * (y1 - y0)   # points near the bottom: stack labels upwards
        items = sorted(groups.items(), key=lambda kv: kv[0][1] if up else -kv[0][1])
        gap = 0.07 * (y1 - y0) if up else max(0.06 * (max(ck) - min(ck)), 0.06 * (y1 - y0))
        x_lab = max(x for (x, _), _ in items) + (0.15 if up else 0.30)
        y_prev = None
        for (x, y), als in items:
            ax.scatter([x], [y], s=62, facecolor="none", edgecolor=INK, linewidth=1.3, zorder=5,
                       label="CRC-selected λ for target α")
            if up:
                y_lab = y + gap if y_prev is None else max(y + gap, y_prev + gap)
            else:
                y_lab = y if y_prev is None else min(y, y_prev - gap)
            y_prev = y_lab
            ax.annotate("α = " + ", ".join(f"{a:g}" for a in als), (x, y), xytext=(x_lab, y_lab), textcoords="data",
                        fontsize=6.8, color=INK, va="center", ha="left",
                        arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.7, shrinkA=0, shrinkB=4))
        ax.set_title(TITLE[s], loc="left", color=INK)
        ax.set_xlabel("comfort risk on deployment")
        ax.set_xlim(-0.02, 1.0)
        ax.set_ylabel("cost on deployment (1 = reference)" if s != "T" else "grid import on deployment\n(1 = reference)")
    if len(grid) > len(sts):
        hs, ls_ = [], []
        for ax in axes:
            for h, l in zip(*ax.get_legend_handles_labels()):
                if l not in ls_:
                    hs.append(h); ls_.append(l)
        grid[len(sts)].legend(hs, ls_, loc="center", frameon=False)
    else:
        legend_below(fig, axes, y=-0.16, ncol=3)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig_tradeoff.pdf")); plt.close(fig)


def window_rows(rs, W, alpha, H=ar.HORIZON):
    out = []
    for r in rs:
        D = ar.n_days(r, "E")
        for st in range(0, D - W - H + 1):
            x = ar.deploy_stats(r, "E", st, st + W, "E", st + W, st + W + H, alpha)
            x["start"] = st; x["seed"] = r["seed"]
            out.append(x)
    return out


def fig_rolling(runs, outdir, W=14, alphas=(0.10, 0.15, 0.20, 0.25, 0.30)):
    sts = order(runs)
    fig, axes = plt.subplots(1, len(sts), figsize=(6.6 if len(sts) < 3 else 7.4, 2.9), sharey=True)
    for ax, s in zip(axes, sts):
        rs = runs[s]
        lim = max(alphas) + 0.05
        ax.plot([0, lim], [0, lim], color=MUTED, ls="--", lw=1.0, zorder=1)
        ax.text(lim - 0.005, lim - 0.005, "risk = α", ha="right", va="top", fontsize=6.8, color=INK2)
        for a in alphas:
            rows = window_rows(rs, W, a)
            cert = np.array([x["certified"] for x in rows]); risk = np.array([x["risk"] for x in rows])
            if cert.any():
                ys = risk[cert]
                bp = ax.boxplot([ys], positions=[a], widths=0.018, whis=(5, 95), showfliers=False, patch_artist=True,
                                medianprops=dict(color=INK, lw=1.0), boxprops=dict(facecolor="#dbe8f8", edgecolor=BLUE),
                                whiskerprops=dict(color=BLUE), capprops=dict(color=BLUE))
                ax.scatter([a + 0.014], [(risk * cert).mean()], marker="D", s=22, color=ORANGE, zorder=5,
                           label="E[L · 1{certified}] (theorem)")
            ax.text(a, -0.035, f"{cert.mean():.0%}", ha="center", va="top", fontsize=6.5, color=INK2)
        ax.text(min(alphas) - 0.03, -0.035, "certified:", ha="right", va="top", fontsize=6.5, color=INK2)
        ax.set_xlim(min(alphas) - 0.06, lim); ax.set_ylim(-0.07, lim)
        ax.set_xticks(alphas); ax.set_xticklabels([f"{a:g}" for a in alphas])
        ax.set_yticks(np.arange(0, lim + 1e-9, 0.05))
        ax.set_title({"M": "(a) M, 6 buildings", "X": "(b) M3, 3 of M's buildings", "T": "(c) T, 20 houses"}[s],
                     loc="left", color=INK)
        ax.set_xlabel("target α")
    axes[0].set_ylabel("realised risk in deployment window")
    fig.text(0.5, -0.005, f"calibrate {W} d → deploy {ar.HORIZON} d, sliding by one day", ha="center", va="top",
             fontsize=7.5, color=INK2)
    hs = [plt.Rectangle((0, 0), 1, 1, facecolor="#dbe8f8", edgecolor=BLUE,
                        label="certified windows (box 25–75%, whiskers 5–95%)"),
          Line2D([], [], marker="D", ls="", color=ORANGE, ms=5, label="E[L · 1{certified}], the bounded quantity")]
    fig.legend(handles=hs, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.15))
    fig.savefig(os.path.join(outdir, "fig_rolling.pdf")); plt.close(fig)


def fig_timeline(runs, outdir, s="M", W=14, alpha=0.15):
    rs = runs[s]
    rows = window_rows(rs, W, alpha)
    starts = sorted({x["start"] for x in rows})
    risk = np.array([np.mean([x["risk"] for x in rows if x["start"] == st]) for st in starts])
    worst = np.array([np.mean([max(x["bldg_risk"]) for x in rows if x["start"] == st]) for st in starts])
    lam = np.array([np.mean([x["lambda"] for x in rows if x["start"] == st]) for st in starts])
    cert = np.array([np.mean([x["certified"] for x in rows if x["start"] == st]) for st in starts])
    calr = np.array([np.mean([x["cal_risk"] for x in rows if x["start"] == st]) for st in starts])
    x = np.array(starts) + W + 1  # deployment window starts on July (W+1)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.6, 3.2), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    a1.axhline(alpha, color=MUTED, ls="--", lw=1.0)
    a1.text(x[0], alpha + 0.01, f"target α = {alpha:g}", va="bottom", ha="left", fontsize=6.8, color=INK2)
    a1.plot(x, calr, color=MUTED, lw=1.2, ls="-.", label="risk on the preceding calibration days")
    a1.plot(x, risk, color=BLUE, label="district risk in the deployment week")
    a1.plot(x, worst, color=ORANGE, label="worst building")
    nc = cert < 1
    if nc.any():
        a1.scatter(x[nc], risk[nc], s=14, facecolor="white", edgecolor=MUTED, zorder=4, label="abstained (anchor deployed)")
    a1.set_ylabel("risk in the next 7 d")
    a1.set_ylim(bottom=0)
    a2.step(x, lam, where="mid", color=INK2, lw=1.4)
    a2.set_ylabel("selected λ")
    a2.set_ylim(-0.05, 1.05)
    ticks = [W + 1, 31, 32 + 10, 32 + 20, 62 - ar.HORIZON + 1]
    a2.set_xticks([t for t in ticks if x[0] <= t <= x[-1]])
    a2.set_xticklabels([("Jul " + str(t)) if t <= 31 else ("Aug " + str(t - 31)) for t in a2.get_xticks().astype(int)])
    a2.set_xlabel(f"start of the 7-day deployment window (setting {s}, calibration on the preceding {W} days)")
    a1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False, ncol=4)
    fig.savefig(os.path.join(outdir, "fig_timeline.pdf")); plt.close(fig)


def fig_perbuilding(an, outdir, alphas=(0.20, 0.30)):
    sts = order(an)
    if "T" in sts:
        fig = plt.figure(figsize=(6.6, 4.9))
        gs = fig.add_gridspec(2, 9, hspace=0.45)
        axes = [fig.add_subplot(gs[0, :6])]
        axes.append(fig.add_subplot(gs[0, 6:], sharey=axes[0]))
        axes.append(fig.add_subplot(gs[1, :], sharey=axes[0]))
        plt.setp(axes[1].get_yticklabels(), visible=False)
    else:
        fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.5), sharey=True, gridspec_kw={"width_ratios": [6, 3]})
    for ax, s in zip(axes, sts):
        nb = len(an[s]["fixed"]["0.2"][0]["bldg_risk"])
        for j, (a, col, mk) in enumerate(((alphas[0], BLUE, "o"), (alphas[1], ORANGE, "s"))):
            rows = an[s]["fixed"][str(a)]
            pooled = np.array([r["bldg_risk"] for r in rows]).mean(0)
            perb = np.array([[p["risk"] for p in r["perb"]] for r in rows]).mean(0)
            off = -0.2 + 0.4 * j
            ax.scatter(np.arange(nb) + off - 0.06, pooled, marker=mk, s=30, color=col, label=f"pooled CRC, α = {a:g}")
            ax.scatter(np.arange(nb) + off + 0.06, perb, marker=mk, s=30, facecolor="white", edgecolor=col,
                       linewidth=1.3, label=f"per-building CRC, α = {a:g}")
            ax.axhline(a, color=col, ls=":", lw=1.0)
        ax.set_xticks(range(nb)); ax.set_xticklabels([f"B{i + 1}" for i in range(nb)])
        ax.set_title(SHORT[s], loc="left", color=INK); ax.grid(axis="x", visible=False)
    top = max(max(c.get_offsets()[:, 1].max() for c in ax.collections if len(c.get_offsets())) for ax in axes)
    axes[0].set_ylim(0, min(1.0, top + 0.05)); axes[0].set_ylabel("risk on deployment (fixed split)")
    if len(axes) > 2:
        axes[2].set_ylabel("risk on deployment (fixed split)")
    legend_below(fig, axes, y=-0.16 if len(axes) < 3 else -0.08, ncol=2 if len(axes) < 3 else 4)
    fig.savefig(os.path.join(outdir, "fig_perbuilding.pdf")); plt.close(fig)


def fig_savings(runs, an, outdir, alpha=0.10):
    sts = order(runs)
    fig, axes = plt.subplots(1, len(sts), figsize=(6.6 if len(sts) < 3 else 7.4, 2.4), sharey=False)
    for ax, s in zip(axes, sts):
        rs = runs[s]; cp, a0, a1, dp, b0, b1 = ar.fixed_split(rs[0])
        A, B = [], []
        odd = list(range(0, a1 - a0, 2)); even = list(range(1, a1 - a0, 2))
        for r in rs:
            E = ar.envelope(ar.loss_cube(r, cp, a0, a1))[:, odd, :]
            k = ar.crc(E.reshape(-1, E.shape[-1]), ar.ALPHA_DEPLOY)
            key = f"lam{k if k is not None else ar.n_lam(r) - 1}"
            c = ar.arr(r, cp, key, "cost")[:, a0:a1]; c0 = ar.arr(r, cp, key, "cost_ref")[:, a0:a1]
            A += (1 - c[:, even] / np.maximum(c0[:, even], 1e-9)).ravel().tolist()
            B += ar.savings_units(r, dp, key, b0, b1)[0].tolist()
        bins = np.linspace(min(min(A), min(B)), max(max(A), max(B)), 40)
        ax.hist(A, bins=bins, color=MUTED, alpha=0.55, density=True, label="calibration days used for the floor (even days)")
        ax.hist(B, bins=bins, color=BLUE, alpha=0.55, density=True, label="deployment days")
        f = ar.conformal_floor(A, alpha)
        ax.axvline(f, color=INK, ls="--", lw=1.1, label=f"conformal floor, 1−α = {1 - alpha:.2f}")
        cov = np.mean(np.asarray(B) >= f)
        ax.text(f, ax.get_ylim()[1] * 0.92, f"  {cov:.0%} of deployment\n  days above", fontsize=6.8, color=INK2, va="top")
        ax.set_title(SHORT[s], loc="left", color=INK)
        ax.set_xlabel("daily cost saving vs reference" if s != "T" else "daily grid-import saving vs reference")
    axes[0].set_ylabel("density")
    legend_below(fig, axes, y=-0.2, ncol=3)
    fig.savefig(os.path.join(outdir, "fig_savings.pdf")); plt.close(fig)


def fig_chained(ch, outdir):
    """Chained deployment: realised weekly risk with the state carried over (y) against the independent-trajectory
    scoring of the same week with the same selected lambda (x); certified weeks only, coloured by target."""
    sts = [s for s in ORDER if s in ch["settings"]]
    fig, axes = plt.subplots(1, len(sts), figsize=(6.6, 2.5), squeeze=False)
    axes = axes[0]
    cols = {"0.05": RED, "0.075": ORANGE, "0.1": YELLOW, "0.15": GREEN, "0.2": AQUA, "0.25": BLUE, "0.3": VIOLET}
    name = {"M": "(a) M", "X": "(b) M3", "T": "(c) T"}
    for ax, s in zip(axes, sts):
        rows = ch["settings"][s]["rows"]
        hi = 0.0
        for al in sorted(rows, key=float):
            pts = [(r["ind_risk"], r["ch_risk"]) for r in rows[al] if r["certified"]]
            if not pts:
                continue
            x, y = np.array(pts).T
            hi = max(hi, x.max(), y.max())
            ax.scatter(x, y, s=9, color=cols.get(al, INK2), alpha=0.75, edgecolor="none", label=f"α = {float(al):g}")
        hi = min(1.0, hi * 1.08 + 0.01)
        ax.plot([0, hi], [0, hi], color=MUTED, lw=0.8, ls="--", zorder=0)
        ax.set_xlim(0, hi); ax.set_ylim(0, hi); ax.set_aspect("equal")
        ax.set_title(name[s], loc="left", color=INK)
        ax.set_xlabel("weekly risk, independent")
    axes[0].set_ylabel("weekly risk, chained")
    legend_below(fig, axes, y=-0.17, ncol=7)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig_chained.pdf")); plt.close(fig)


CMP_TITLE = {"M": "(a) M, 6 buildings", "X": "(b) M3, 3 buildings", "T": "(c) T, 20 houses"}
CMP_TITLE2 = {"M": "(d) M", "X": "(e) M3", "T": "(f) T"}


def fig_compare(cmp_, outdir, alphas=("0.1", "0.15", "0.2", "0.25", "0.3"), settings=ORDER, letter=False):
    """Main comparison on the rolling deployment weeks (14-day calibration): comfort-cost points of the selection
    rules over both deferral families and of the fixed controllers (top), weekly hit rates (bottom).
    letter=True: single-column version for the Electronics Letters manuscript (settings M and T, Lagrangian SACs and
    anchor as the fixed controllers), written to fig_compare_el.pdf."""
    sts = [s for s in settings if s in cmp_["settings"]]
    rc = {"font.size": 6.5, "axes.titlesize": 7, "axes.labelsize": 6.5, "xtick.labelsize": 6,
          "ytick.labelsize": 6, "legend.fontsize": 6} if letter else {}
    with plt.rc_context(rc):
        _fig_compare(cmp_, outdir, alphas, sts, letter)


def _fig_compare(cmp_, outdir, alphas, sts, letter):
    fig, ax2 = plt.subplots(2, len(sts), figsize=(3.45, 3.9) if letter else (6.9, 5.6),
                            gridspec_kw={"height_ratios": [1.45, 1]})
    title = {"M": "(a) M, 6 buildings", "T": "(b) T, 20 houses"} if letter else CMP_TITLE
    title2 = {"M": "(c) M", "T": "(d) T"} if letter else CMP_TITLE2
    rules = (("crc_sac", "CRC, SAC blend", BLUE, "o", True), ("plugin_sac", "plug-in, SAC blend", BLUE, "o", False),
             ("crc_anchor", "CRC, scaled anchor", ORANGE, "s", True),
             ("plugin_anchor", "plug-in, scaled anchor", ORANGE, "s", False))
    fixed = (("Comfort-weighted SAC", AQUA, "D"), ("Shielded SAC", MAGENTA, "^"),
             ("Lagrangian SAC, threshold 0.1", VIOLET, "v"), ("Lagrangian SAC, threshold 0.2", YELLOW, "v"))
    if letter:
        fixed = fixed[2:]
    flab = {"Lagrangian SAC, threshold 0.1": "Lagrangian SAC, τ = 0.1", "Lagrangian SAC, threshold 0.2": "Lagrangian SAC, τ = 0.2"}
    for j, s in enumerate(sts):
        c = cmp_["settings"][s]; ax = ax2[0, j]
        for fam, col, ls_, lab in (("sac", BLUE, "-", "SAC blend, λ = 0 … 1"),
                                   ("anchor", ORANGE, "--", "scaled anchor λ·a_anchor")):
            cv = c["curve"].get(fam)
            if cv:
                ax.plot(cv["risk"], cv["cost"], color=col, ls=ls_, lw=1.0, alpha=0.55, zorder=1, label=lab)
        for key, lab, col, mk, filled in rules:
            pts = [(c["select"][key][a]["cond"], c["select"][key][a]["cost_sel"]) for a in alphas
                   if c["select"][key][a]["cond"] is not None]
            x, y = zip(*pts)
            ax.scatter(x, y, s=26 if filled else 34, marker=mk, facecolor=col if filled else "none", edgecolor=col,
                       linewidth=1.0, zorder=4 if filled else 5, label=lab)
            if key == "crc_sac":
                for a, (xx, yy) in zip(alphas, pts):
                    ax.annotate(f"{float(a):g}", (xx, yy), xytext=(3, 3), textcoords="offset points", fontsize=6,
                                color=INK2)
        for key, col, mk in fixed:
            v = c["fixed"].get(key)
            if v is not None:
                ax.scatter([v["risk"]], [v["cost"]], s=40, marker=mk, color=col, edgecolor="white", linewidth=0.8,
                           zorder=6, label=flab.get(key, key))
        an_ = c["fixed"]["Demand-follow anchor"]
        ax.scatter([an_["risk"]], [an_["cost"]], s=46, marker="*", color=INK, zorder=6, label="anchor (λ = 1)")
        ax.set_xlim(0, 0.62)
        ys = [c["select"][k][a]["cost_sel"] for k, *_ in rules for a in alphas if c["select"][k][a]["cost_sel"]]
        ys += [v["cost"] for k, v in c["fixed"].items() if k != "Grid-only SAC"]   # lambda = 0 lies off the x range
        ax.set_ylim(min(ys) - 0.04, max(ys) + 0.04)
        ax.set_title(title[s], loc="left", color=INK)
        ax.set_xlabel("weekly risk" if letter else "weekly risk (certified weeks)")
        if j == 0:
            ax.set_ylabel("cost (1 = reference)")
        if s == "T":
            ax.set_ylabel("grid import (1 = reference)")
        # bottom: share of certified weeks meeting the target
        bx = ax2[1, j]; xa = [float(a) for a in alphas]
        for key, lab, col, mk, filled in rules:
            h = [c["select"][key][a]["hit"] for a in alphas]
            bx.plot(xa, [np.nan if v is None else v for v in h], color=col, ls="-" if filled else ":", lw=1.2,
                    marker=mk, ms=4, mfc=col if filled else "white", mec=col, label=lab)
        bx.plot(xa, [an_["hit"][a] for a in alphas], color=INK, ls="--", lw=0.9, marker="*", ms=5,
                label="anchor (λ = 1), every week")
        for key, col, mk in [f for f in fixed if f[0].startswith("Lagrangian")]:
            v = c["fixed"].get(key)
            if v is not None:
                t = "0.1" if key.endswith("0.1") else "0.2"
                bx.scatter([float(t)], [v["hit"][t]], s=40, marker=mk, color=col, edgecolor="white", zorder=6)
        bx.set_ylim(-0.05, 1.05); bx.set_xticks(xa)
        bx.set_title(title2[s], loc="left", color=INK)
        bx.set_xlabel("target α")
        if j == 0:
            bx.set_ylabel("share of certified weeks\nwith risk ≤ α")
    legend_below(fig, ax2.ravel(), y=-0.15 if letter else -0.13, ncol=2 if letter else 3)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig_compare_el.pdf" if letter else "fig_compare.pdf")); plt.close(fig)


def main():
    d = sys.argv[1] if len(sys.argv) > 1 else "results_rolling"
    out = sys.argv[2] if len(sys.argv) > 2 else "paper_ere/figures"
    os.makedirs(out, exist_ok=True)
    import json
    runs = ar.load(d)
    an = json.load(open(os.path.join(d, "ANALYSIS.json")))
    base = os.path.dirname(os.path.abspath(d))
    # setting T: the uniform no-month runs (docs/PLAN_T_texas.md amendment 4) when present, else the original runs
    tx = os.path.join(base, "results_tx_nm")
    uniform = os.path.exists(os.path.join(tx, "ANALYSIS.json"))
    if not uniform:
        tx = os.path.join(base, "results_tx")
    if os.path.exists(os.path.join(tx, "ANALYSIS.json")):
        runs.update(ar.load(tx)); an.update(json.load(open(os.path.join(tx, "ANALYSIS.json"))))
        print("setting T from", tx)
    nmf = os.path.join(base, "results_tx_nomonth", "ANALYSIS_nomonth.json")
    if os.path.exists(nmf) and not uniform:
        NOMONTH.update(json.load(open(nmf))["no_month"])
        print("no-month diagnostic from", nmf)
    fig_tradeoff(runs, an, out)
    fig_rolling(runs, out)
    fig_timeline(runs, out)
    fig_perbuilding(an, out)
    fig_savings(runs, an, out)
    cmpf = os.path.join(base, "results_compare", "COMPARE.json")
    if os.path.exists(cmpf):
        fig_compare(json.load(open(cmpf)), out)
        fig_compare(json.load(open(cmpf)), out, settings=("M", "T"), letter=True)
        print("controller comparison from", cmpf)
    chf = os.path.join(base, "results_chained", "ANALYSIS_chained.json")
    if os.path.exists(chf):
        fig_chained(json.load(open(chf)), out)
        print("chained deployment from", chf)
    print("figures written to", out)


if __name__ == "__main__":
    main()
