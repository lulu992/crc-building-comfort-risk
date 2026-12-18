"""Publication figures from results_grid/.
Fig 1: cost-vs-comfort trade-off with all methods (baselines + ours marginal/conditional).
Fig 2: conformal validity (realized <= alpha) for marginal and conditional."""
import glob
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES, OUT = "results_grid", "paper/figures"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 11, "axes.grid": True, "grid.alpha": 0.3,
                     "figure.dpi": 150, "savefig.bbox": "tight"})


def load(kind, alpha=None):
    """kind in {rbc,sac,lagrangian,shielding,demand_follow,ours,ours_cond}."""
    rows = []
    for f in glob.glob(os.path.join(RES, "*.json")):
        b = os.path.basename(f)
        if kind == "ours" and (not b.startswith("ours_c") or b.startswith("ours_cond")):
            continue
        if kind == "ours_cond" and not b.startswith("ours_cond"):
            continue
        if kind not in ("ours", "ours_cond") and not b.startswith(kind + "_"):
            continue
        d = json.load(open(f)); k = d["kpis"]
        if alpha is not None and abs((d.get("alpha") or -1) - alpha) > 1e-6:
            continue
        rows.append((k["discomfort_proportion"], k["cost_total"]))
    if not rows:
        return None
    A = np.array(rows)
    return A[:, 0].mean(), A[:, 0].std(), A[:, 1].mean(), A[:, 1].std()


# ---- Fig 1: trade-off ----
fig, ax = plt.subplots(figsize=(6.4, 4.6))
static = {
    "SAC (grid-selfish)": (load("sac"), "#d62728", "s"),
    "RBC": (load("rbc"), "#7f7f7f", "^"),
    "Lagrangian (mixed reward)": (load("lagrangian"), "#ff7f0e", "P"),
    "Shielding (reactive)": (load("shielding"), "#9467bd", "X"),
    "Demand-follow (anchor)": (load("demand_follow"), "#2ca02c", "D"),
}
for label, (st, col, mk) in static.items():
    if st is None:
        continue
    dm, ds, cm, cs = st
    ax.errorbar(dm, cm, xerr=ds, yerr=cs, fmt=mk, color=col, ms=9, capsize=3, label=label)
alphas = [0.1, 0.15, 0.2]
for series, col, mk, lab in [("ours", "#1f77b4", "o", "Ours-marginal"),
                             ("ours_cond", "#17becf", "*", "Ours-conditional")]:
    xs, ys = [], []
    for a in alphas:
        st = load(series, a)
        if st is None:
            continue
        xs.append(st[0]); ys.append(st[2])
        ax.errorbar(st[0], st[2], xerr=st[1], fmt=mk, color=col, ms=11 if mk == "*" else 8,
                    capsize=3, label=lab if a == alphas[0] else None)
    ax.plot(xs, ys, "--", color=col, alpha=0.5)
ax.set_xlabel("Comfort-violation rate (lower = better)")
ax.set_ylabel("Grid cost (normalized, lower = better)")
ax.set_title("Cost–comfort trade-off (CityLearn 2023 phase 1)")
ax.legend(fontsize=7.5, ncol=2)
fig.savefig(os.path.join(OUT, "fig_tradeoff.pdf")); fig.savefig(os.path.join(OUT, "fig_tradeoff.png"))

# ---- Fig 2: validity (marginal vs conditional) ----
fig2, ax2 = plt.subplots(figsize=(5.4, 4.3))
ax2.plot([0, 0.25], [0, 0.25], "k--", alpha=0.5, label="y = α (guarantee boundary)")
for series, col, lab in [("ours", "#1f77b4", "marginal"), ("ours_cond", "#17becf", "conditional")]:
    m = [load(series, a) for a in alphas]
    ax2.errorbar(alphas, [x[0] for x in m], yerr=[x[1] for x in m], fmt="o-", color=col,
                 ms=8, capsize=4, label=f"Ours ({lab})")
ax2.fill_between([0, 0.25], [0, 0.25], 0.25, color="green", alpha=0.06)
ax2.set_xlabel("Target level α"); ax2.set_ylabel("Realized comfort-violation rate")
ax2.set_title("Conformal validity: realized rate ≤ α")
ax2.set_xlim(0.08, 0.22); ax2.set_ylim(0, 0.2); ax2.legend(fontsize=9)
fig2.savefig(os.path.join(OUT, "fig_validity.pdf")); fig2.savefig(os.path.join(OUT, "fig_validity.png"))
print("figures updated with baselines + conditional")
