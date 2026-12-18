"""Aggregate results/*.json into the phase-1 results tables (mean±std over seeds) and
check the paper claims C1 (validity), C2 (cheap guarantee), C3 (per-building), plus the
alpha trade-off. Writes docs/RESULTS_phase1.md and prints to stdout. Pure stdlib + numpy.
"""
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

RES = sys.argv[1] if len(sys.argv) > 1 else "results"
OUT = sys.argv[2] if len(sys.argv) > 2 else "docs/RESULTS_phase1.md"

rows = []
for f in glob.glob(os.path.join(RES, "*.json")):
    d = json.load(open(f))
    k = d.get("kpis", {})
    perb = k.get("discomfort_by_building", {}) or {}
    rows.append(dict(
        algo=d["algo"], seed=d["seed"], schema=d.get("schema", ""), alpha=d.get("alpha"),
        discomfort=k.get("discomfort_proportion", float("nan")),
        cost=k.get("cost_total", float("nan")),
        carbon=k.get("carbon_emissions_total", float("nan")),
        perb_max=max(perb.values()) if perb else float("nan"),
        crc_test=(d.get("crc") or {}).get("realized_test_risk"),
        lam=(d.get("crc") or {}).get("lambda_hat"),
    ))

# only phase_1 for this table
rows = [r for r in rows if "phase_1" in r["schema"]]


def agg(sub, key):
    vals = [r[key] for r in sub if r[key] is not None
            and not (isinstance(r[key], float) and np.isnan(r[key]))]
    return (float(np.mean(vals)), float(np.std(vals)), len(vals)) if vals else (float("nan"), float("nan"), 0)


groups = defaultdict(list)
for r in rows:
    label = r["algo"] if r["algo"] != "ours" else f"ours(a={r['alpha']})"
    groups[label].append(r)

L = []
L.append("# Phase-1 results (CityLearn 2023 phase_1, mean±std over seeds)\n")
L.append("| method | n | discomfort | cost | carbon | per-building max viol |")
L.append("|---|---|---|---|---|---|")
for label in sorted(groups):
    s = groups[label]
    dm, ds, n = agg(s, "discomfort"); cm, cs, _ = agg(s, "cost")
    em, es, _ = agg(s, "carbon"); pm, _, _ = agg(s, "perb_max")
    L.append(f"| {label} | {n} | {dm:.3f}±{ds:.3f} | {cm:.3f}±{cs:.3f} | {em:.3f}±{es:.3f} | {pm:.3f} |")

L.append("\n## C1 validity — ours: realized discomfort vs alpha")
L.append("| alpha | n | mean discomfort | <= alpha? | CRC held-out test risk | mean lambda_hat |")
L.append("|---|---|---|---|---|---|")
for label in sorted(groups):
    if not label.startswith("ours"):
        continue
    s = groups[label]; a = s[0]["alpha"]
    dm, ds, n = agg(s, "discomfort"); tm, _, _ = agg(s, "crc_test"); lm, _, _ = agg(s, "lam")
    L.append(f"| {a} | {n} | {dm:.3f} | {'YES' if dm <= a else 'NO'} | {tm:.3f} | {lm:.3f} |")

# C2: compare ours(a=0.1) cost to sac (savings floor) and demand_follow (comfort anchor)
def mean_of(label, key):
    return agg(groups.get(label, []), key)[0]

L.append("\n## C2 — cost of the guarantee (lower cost = more savings)")
L.append(f"- SAC (savings, comfort-unsafe): cost={mean_of('sac','cost'):.3f}, discomfort={mean_of('sac','discomfort'):.3f}")
L.append(f"- demand_follow (comfort anchor): cost={mean_of('demand_follow','cost'):.3f}, discomfort={mean_of('demand_follow','discomfort'):.3f}")
L.append(f"- ours(a=0.1): cost={mean_of('ours(a=0.1)','cost'):.3f}, discomfort={mean_of('ours(a=0.1)','discomfort'):.3f}")
L.append(f"- rbc: cost={mean_of('rbc','cost'):.3f}, discomfort={mean_of('rbc','discomfort'):.3f}")

report = "\n".join(L)
os.makedirs(os.path.dirname(OUT), exist_ok=True)
open(OUT, "w").write(report + "\n")
print(report)
print(f"\n[written to {OUT}]  ({len(rows)} phase_1 rows]")
