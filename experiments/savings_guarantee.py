"""Distribution-free per-household SAVINGS guarantee (reconstructed, reproducible).

For each (schema, seed, building) unit we define realized savings vs the rule-based
control (RBC) reference:  s = (cost_rbc - cost_ours) / cost_rbc.

We then attach a conformal LOWER BOUND s_hat such that, for a target confidence 1-alpha,
    P( realized savings of a new household >= s_hat ) >= 1 - alpha    (marginal, distribution-free).

s_hat is the floor(alpha*(n+1))-th order statistic of calibration savings (one-sided
conformal / split-free jackknife+ style lower bound). We validate with leave-one-out
coverage and contrast against two naive promises that LIE (under-cover):
  * naive Gaussian lower bound  mu - z_{1-alpha} * sd  (breaks when savings are non-normal)
  * "promise the mean"          mu                      (covers ~50%, not 1-alpha)

This is the HONEST-PROMISE contribution: RL baselines give no certificate; parametric
promises under-cover; conformal delivers the stated coverage. Run: python experiments/savings_guarantee.py
"""
from __future__ import annotations
import glob, json, math, os, re, statistics
from statistics import NormalDist

RESULTS_DIR = os.environ.get("SAVINGS_DIR", "results_savings")
ALPHAS = (0.05, 0.10, 0.20)


def load_savings(results_dir: str) -> list[float]:
    """Per-building savings vs RBC across all matched (schema, seed) cells."""
    pat = re.compile(r"(ours|rbc)_(citylearn.*?)_seed(\d+)_a[\d.]+\.json")
    cost: dict[tuple[str, int], dict[str, dict]] = {}
    for f in glob.glob(os.path.join(results_dir, "*.json")):
        m = pat.match(os.path.basename(f))
        if not m:
            continue
        algo, schema, seed = m.group(1), m.group(2), int(m.group(3))
        cbb = json.load(open(f)).get("kpis", {}).get("cost_by_building", {})
        cost.setdefault((schema, seed), {})[algo] = cbb
    savings = []
    for (_schema, _seed), al in cost.items():
        if "ours" in al and "rbc" in al:
            for b, rc in al["rbc"].items():
                oc = al["ours"].get(b)
                if oc is not None and rc:
                    savings.append((rc - oc) / rc)
    return [s for s in savings if s == s]


def load_savings_by_district(results_dir: str) -> dict[str, list[float]]:
    """Same per-building savings as load_savings, but grouped by district schema."""
    pat = re.compile(r"(ours|rbc)_(citylearn.*?)_seed(\d+)_a[\d.]+\.json")
    cost: dict[tuple[str, int], dict[str, dict]] = {}
    for f in glob.glob(os.path.join(results_dir, "*.json")):
        m = pat.match(os.path.basename(f))
        if not m:
            continue
        algo, schema, seed = m.group(1), m.group(2), int(m.group(3))
        cbb = json.load(open(f)).get("kpis", {}).get("cost_by_building", {})
        cost.setdefault((schema, seed), {})[algo] = cbb
    by_district: dict[str, list[float]] = {}
    for (schema, _seed), al in cost.items():
        if "ours" in al and "rbc" in al:
            key = schema.replace("citylearn_challenge_2023_", "")
            for b, rc in al["rbc"].items():
                oc = al["ours"].get(b)
                if oc is not None and rc and (rc - oc) / rc == (rc - oc) / rc:
                    by_district.setdefault(key, []).append((rc - oc) / rc)
    return by_district


def conformal_lb(cal: list[float], alpha: float) -> float:
    """Distribution-free one-sided conformal lower bound (finite-sample corrected)."""
    m = len(cal)
    k = max(1, math.floor(alpha * (m + 1)))            # the (n+1) correction is the point
    return sorted(cal)[k - 1]


def uncorrected_quantile(cal: list[float], alpha: float) -> float:
    """Plain empirical alpha-quantile, NO finite-sample (n+1) correction."""
    s = sorted(cal)
    k = max(1, math.floor(alpha * len(cal)))
    return s[k - 1]


def bootstrap_lb(cal: list[float], alpha: float, n_boot: int = 400) -> float:
    """Bootstrap estimate of the alpha-quantile (percentile heuristic, no DF guarantee)."""
    import random
    m = len(cal)
    qs = []
    for _ in range(n_boot):
        samp = [cal[random.randrange(m)] for _ in range(m)]
        s = sorted(samp)
        qs.append(s[max(1, math.floor(alpha * m)) - 1])
    return statistics.median(qs)


def gaussian_lb(cal: list[float], alpha: float) -> float:
    z = NormalDist().inv_cdf(1 - alpha)
    return statistics.mean(cal) - z * statistics.pstdev(cal)


def mean_promise(cal: list[float], _alpha: float) -> float:
    return statistics.mean(cal)


METHODS = {
    "conformal (ours)": conformal_lb,
    "empirical q (no corr)": uncorrected_quantile,
    "bootstrap q": bootstrap_lb,
    "naive Gaussian LB": gaussian_lb,
    "promise the mean": mean_promise,
}


def loo_coverage(savings: list[float], method, alpha: float) -> float:
    n = len(savings)
    covered = 0
    for i in range(n):
        loo = savings[:i] + savings[i + 1:]
        if savings[i] >= method(loo, alpha):
            covered += 1
    return covered / n


def subsample_coverage(savings: list[float], method, alpha: float, n_sub: int,
                       reps: int = 40) -> float:
    """Avg LOO coverage over `reps` random calibration subsets of size n_sub —
    exposes small-sample breakdown of methods that lack finite-sample validity."""
    import random
    covs = []
    for _ in range(reps):
        sub = random.sample(savings, n_sub)
        covs.append(loo_coverage(sub, method, alpha))
    return statistics.mean(covs)


def main() -> None:
    import random
    random.seed(0)  # deterministic small-sample stress subsets (paper-reproducible)
    savings = load_savings(RESULTS_DIR)
    n = len(savings)
    print(f"n_units={n}  mean_savings={statistics.mean(savings):.3f} "
          f"min={min(savings):.3f} max={max(savings):.3f}\n")

    print("=== [1] Full-sample (n=%d): coverage + guaranteed savings ===" % n)
    print("%-24s %-6s %-8s %-9s %-9s %-9s" %
          ("method", "alpha", "target", "s_hat", "LOO_cov", "honest?"))
    for alpha in ALPHAS:
        target = 1 - alpha
        for name, meth in METHODS.items():
            cov = loo_coverage(savings, meth, alpha)
            honest = "YES" if cov >= target - 0.03 else "NO (under-covers)"
            print("%-24s %-6.2f %-8.2f %-9.3f %-9.3f %-9s" %
                  (name, alpha, target, meth(savings, alpha), cov, honest))
        print()

    print("=== [2] Small-sample stress @ alpha=0.10 (target 0.90): where naive methods break ===")
    print("%-24s %s" % ("method", "  ".join("n=%d" % ns for ns in (15, 30, n))))
    for name, meth in METHODS.items():
        cells = ["%.3f" % subsample_coverage(savings, meth, 0.10, ns) for ns in (15, 30, n)]
        print("%-24s %s" % (name, "  ".join("%-6s" % c for c in cells)))

    # ---- Authoritative dump: the single reproducible source the paper cites ----
    by_district = load_savings_by_district(RESULTS_DIR)
    districts = {
        k: {"n": len(v), "mean": statistics.mean(v), "min": min(v), "max": max(v)}
        for k, v in sorted(by_district.items())
    }
    levels = {}
    for alpha in ALPHAS:
        levels[f"{alpha}"] = {
            "s_hat": conformal_lb(savings, alpha),
            "loo_coverage": loo_coverage(savings, conformal_lb, alpha),
            "target": round(1 - alpha, 2),
        }
    authoritative = {
        "definition": "s = (cost_rbc - cost_ours)/cost_rbc per (district,seed,building) at alpha_c=0.10",
        "n_units": n,
        "pooled_mean": statistics.mean(savings),
        "pooled_min": min(savings),
        "pooled_max": max(savings),
        "per_district": districts,
        "levels": levels,
    }
    out = os.path.join(RESULTS_DIR, "AUTHORITATIVE_savings.json")
    with open(out, "w") as fh:
        json.dump(authoritative, fh, indent=2)
    print(f"\nWROTE {out} (n={n}, pooled mean={statistics.mean(savings):.3f})")


if __name__ == "__main__":
    main()
