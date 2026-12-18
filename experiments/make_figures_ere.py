"""Figures for the ERE manuscript, drawn from results_holdout/holdout_*.json via analyze_holdout.

Run: python experiments/make_figures_ere.py [results_holdout] [paper_ere/figures]
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
import analyze_holdout as ah  # noqa: E402

# reference categorical palette (fixed order), text inks, recessive grid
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

TITLES = {"S1": "(a) S1 · 3 buildings · cross-record",
          "S2": "(b) S2 · 6 buildings · within-season"}
BASE_STYLE = {  # name -> (key, color, marker)
    "SAC (grid-only)": ("lam0", ORANGE, "s"),
    "Lagrangian SAC": ("lagrangian", AQUA, "D"),
    "Shielded SAC": ("shielding", MAGENTA, "^"),
    "Demand-follow anchor": (None, GREEN, "P"),
}  # RBC (cost 1.6-1.8, risk ~0.9) is off-scale; it is reported in the tables


def ci95(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return 0.0
    from statistics import NormalDist
    t = {2: 12.71, 3: 4.30, 4: 3.18, 5: 2.78, 6: 2.57, 7: 2.45, 8: 2.36, 9: 2.31, 10: 2.26}.get(
        len(x), NormalDist().inv_cdf(0.975))
    return float(t * x.std(ddof=1) / np.sqrt(len(x)))


def lam_curve(rs, period="B"):
    n_lam = len(rs[0]["lambda_grid"])
    risk = np.array([[ah.unit_losses(r["runs"][period], f"lam{k}").mean() for k in range(n_lam)] for r in rs])
    cost = np.array([[r["runs"][period][f"lam{k}"]["kpis"]["district"]["cost_total"] for k in range(n_lam)]
                     for r in rs])
    return risk.mean(0), cost.mean(0)


def anchor_floor(rs):
    """Smallest alpha for which pooled CRC on A is feasible (per seed, then max over seeds)."""
    n_lam = len(rs[0]["lambda_grid"])
    out = []
    for r in rs:
        L = ah.unit_losses(r["runs"]["A"], f"lam{n_lam - 1}")
        n = len(L)
        out.append(n / (n + 1) * L.mean() + 1 / (n + 1))
    return float(np.mean(out)), float(np.min(out)), float(np.max(out))


def fig_validity(runs, comforts, outdir):
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.75), sharey=False)
    for ax, (s, rs) in zip(axes, sorted(runs.items())):
        comfort = comforts[s]
        alphas = sorted(comfort)
        fl, flo, fhi = anchor_floor(rs)
        lim = max(alphas) + 0.03
        ax.axvspan(0, fl, color=GRID, alpha=0.7, lw=0, zorder=0)
        ax.text(fl / 2, lim * 0.93, "no certificate\n(below anchor floor)", ha="center", va="top", fontsize=6.8,
                color=INK2)
        ax.plot([0, lim], [0, lim], color=MUTED, lw=1.0, ls="--", zorder=1)
        ax.text(lim * 0.97, lim * 0.97, "risk = α", ha="right", va="top", fontsize=6.8, color=INK2, rotation=0)
        for a in alphas:
            rows = comfort[a]
            ys = [x["risk_B"] for x in rows]
            feas = [x["feasible"] for x in rows]
            jit = np.linspace(-0.004, 0.004, len(ys))
            for j, (y, f) in enumerate(zip(ys, feas)):
                ax.scatter(a + jit[j], y, s=9, color=BLUE if f else MUTED, alpha=0.45, lw=0, zorder=2)
            m = np.mean(ys); e = ci95(ys)
            allf = all(feas)
            ax.errorbar(a, m, yerr=e, fmt="o", ms=5, color=BLUE if allf else MUTED,
                        mfc=BLUE if allf else "white", mec=BLUE if allf else MUTED, elinewidth=1.2, capsize=2.5,
                        zorder=4)
        ax.set_xlim(0, lim); ax.set_ylim(0, lim)
        ax.set_title(TITLES[s], loc="left", color=INK)
        ax.set_xlabel("target risk level α (calibrated on A)")
    axes[0].set_ylabel("realised comfort risk on B")
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], marker="o", ls="", color=BLUE, ms=5, label="mean over seeds ± 95% CI (certificate issued)"),
          Line2D([], [], marker="o", ls="", mfc="white", mec=MUTED, ms=5, label="target infeasible: anchor deployed"),
          Line2D([], [], marker="o", ls="", color=BLUE, alpha=0.45, ms=3, label="individual seeds")]
    fig.legend(handles=hs, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.12))
    fig.savefig(os.path.join(outdir, "fig_validity.pdf"))
    plt.close(fig)


SHORT = {"S1": "(a) S1, 3 buildings", "S2": "(b) S2, 6 buildings"}


def fig_perbuilding(runs, comforts, outdir, alphas={"S1": 0.20, "S2": 0.25}):
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.5), sharey=True, gridspec_kw={"width_ratios": [3, 6]})
    for ax, (s, rs) in zip(axes, sorted(runs.items())):
        alpha = alphas[s]
        rows = comforts[s][alpha]
        blds = sorted(rows[0]["cond"])
        for j, b in enumerate(blds):
            pooled = [ah.building_losses(r["runs"]["B"], f"lam{row['k']}")[b].mean() for r, row in zip(rs, rows)]
            perb = [row["cond"][b]["risk_B"] for row in rows]
            for off, ys, col, mk, lab in ((-0.15, pooled, ORANGE, "s", "pooled CRC (one λ for all)"),
                                          (0.15, perb, BLUE, "o", "per-building CRC")):
                ax.scatter(np.full(len(ys), j + off), ys, s=9, color=col, alpha=0.4, lw=0)
                ax.errorbar(j + off, np.mean(ys), yerr=ci95(ys), fmt=mk, ms=5, color=col, capsize=2.5,
                            elinewidth=1.2, label=lab if j == 0 else None)
        ax.axhline(alpha, color=MUTED, ls="--", lw=1.0)
        ax.text(-0.4, alpha, f"target α = {alpha:.2f}", va="bottom", ha="left", fontsize=6.8, color=INK2)
        ax.set_xticks(range(len(blds))); ax.set_xticklabels([b.replace("Building_", "B") for b in blds])
        ax.set_title(SHORT[s], loc="left", color=INK)
        ax.grid(axis="x", visible=False)
    top = max(max(c.get_offsets()[:, 1].max() for c in ax.collections if len(c.get_offsets())) for ax in axes)
    axes[0].set_ylim(0, min(1.0, top + 0.05))
    axes[0].set_ylabel("comfort risk on B")
    h, lab = axes[1].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.1))
    fig.savefig(os.path.join(outdir, "fig_perbuilding.pdf"))
    plt.close(fig)


def fig_savings(runs, comforts, outdir, alpha=0.10, ref_idx=2):
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.5), sharey=True, gridspec_kw={"width_ratios": [3, 6]})
    for ax, (s, rs) in zip(axes, sorted(runs.items())):
        A = ah.savings_units(rs, "A", comforts[s]); B = ah.savings_units(rs, "B", comforts[s])
        blds = sorted({u[0] for u in A})
        floor = ah.conformal_floor([u[ref_idx] for u in A], alpha)
        for j, b in enumerate(blds):
            ya = [u[ref_idx] for u in A if u[0] == b]; yb = [u[ref_idx] for u in B if u[0] == b]
            ax.scatter(np.full(len(ya), j - 0.15), ya, s=11, color=MUTED, lw=0, alpha=0.7,
                       label="calibration period A" if j == 0 else None)
            ax.scatter(np.full(len(yb), j + 0.15), yb, s=11, color=BLUE, lw=0, alpha=0.8,
                       label="deployment period B" if j == 0 else None)
            lobo = ah.conformal_floor([u[ref_idx] for u in A if u[0] != b], alpha)
            if np.isfinite(lobo):
                ax.plot([j - 0.32, j + 0.32], [lobo, lobo], color=ORANGE, lw=1.6,
                        label="floor without this building (LOBO)" if j == 0 else None)
        if np.isfinite(floor):
            ax.axhline(floor, color=INK2, ls="--", lw=1.0, label=f"conformal floor from A, 1−α = {1 - alpha:.2f}")
        ax.set_xticks(range(len(blds))); ax.set_xticklabels([b.replace("Building_", "B") for b in blds])
        ax.set_title(SHORT[s], loc="left", color=INK)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("cost saving vs\nno-control reference")
    hs, ls_ = [], []
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in ls_:
                hs.append(h); ls_.append(l)
    fig.legend(hs, ls_, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.16))
    fig.savefig(os.path.join(outdir, "fig_savings.pdf"))
    plt.close(fig)


def main():
    results_dir = sys.argv[1] if len(sys.argv) > 1 else "results_holdout"
    outdir = sys.argv[2] if len(sys.argv) > 2 else "paper_ere/figures"
    os.makedirs(outdir, exist_ok=True)
    runs = ah.load(results_dir)
    comforts = {s: ah.comfort_analysis(rs) for s, rs in runs.items()}
    fig_tradeoff(runs, comforts, outdir)
    fig_validity(runs, comforts, outdir)
    fig_perbuilding(runs, comforts, outdir)
    fig_savings(runs, comforts, outdir)
    print("figures written to", outdir)


def fig_tradeoff(runs, comforts, outdir):
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.85))
    for ax, (s, rs) in zip(axes, sorted(runs.items())):
        r_l, c_l = lam_curve(rs)
        ax.plot(r_l, c_l, color=BLUE, lw=1.4, zorder=2, label="deferral family, λ = 0, 0.1, …, 1")
        ax.scatter(r_l, c_l, s=10, color=BLUE, zorder=3, edgecolor="white", linewidth=0.6)
        ax.annotate("λ = 0\n(grid-only SAC)", (r_l[0], c_l[0]), xytext=(-4, 6), textcoords="offset points",
                    ha="right", fontsize=6.8, color=INK2)
        ax.annotate("λ = 1 (anchor)", (r_l[-1], c_l[-1]), xytext=(8, 2), textcoords="offset points",
                    fontsize=6.8, color=INK2)
        for name in ("Lagrangian SAC", "Shielded SAC"):
            key, col, mk = BASE_STYLE[name]
            x = np.mean([ah.unit_losses(r["runs"]["B"], key).mean() for r in rs])
            y = np.mean([r["runs"]["B"][key]["kpis"]["district"]["cost_total"] for r in rs])
            ax.scatter([x], [y], s=46, marker=mk, color=col, edgecolor="white", linewidth=0.9, zorder=4, label=name)
        groups = {}
        for a in sorted(comforts[s]):
            rows = comforts[s][a]
            if a < 0.1 or not all(x["feasible"] for x in rows):
                continue
            x = np.mean([x["risk_B"] for x in rows]); y = np.mean([x["cost_B"] for x in rows])
            groups.setdefault((round(x, 3), round(y, 3)), []).append(a)
        for (x, y), al in groups.items():
            ax.scatter([x], [y], s=62, marker="o", facecolor="none", edgecolor=INK, linewidth=1.3, zorder=5,
                       label="CRC-selected λ for target α")
            txt = "α = " + ", ".join(f"{a:g}" for a in al)
            ax.annotate(txt, (x, y), xytext=(7, -2), textcoords="offset points", fontsize=6.8, color=INK, va="top")
        ax.set_title(TITLES[s], loc="left", color=INK)
        ax.set_xlabel("comfort risk on deployment period B")
        ax.set_xlim(-0.02, 1.08)
    axes[0].set_ylabel("district cost on B\n(1 = no-control reference)")
    hs, ls_ = [], []
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in ls_:
                hs.append(h); ls_.append(l)
    fig.legend(hs, ls_, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.1))
    fig.savefig(os.path.join(outdir, "fig_tradeoff.pdf"))
    plt.close(fig)


if __name__ == "__main__":
    main()
