"""Setting T, uniform no-month version (analysis-plan amendment 4): put the Lagrangian SAC runs of the no-month
diagnostic (nomonth_eval_tx.py, results_tx_nomonth/nomonth_T_lagr_<tau>_seed<s>.json, already trained and evaluated
without `month`) into the lagrangian_T_seed<s>.json layout that analyze_rolling.load merges, in the uniform
results directory. Nothing is re-simulated; the per-day records are copied unchanged.

Run: python experiments/merge_lagr_nomonth_tx.py ~/hcsg/results_tx_nomonth ~/hcsg/results_tx_nm
"""
import json
import os
import sys


def main():
    src, dst = sys.argv[1], sys.argv[2]
    os.makedirs(dst, exist_ok=True)
    for seed in range(10):
        out = {"setting": "T", "seed": seed, "variant": "no_month", "source": [], "runs": {"E": {}, "T": {}},
               "dual_history": {}}
        for thr in ("0.1", "0.2"):
            f = os.path.join(src, f"nomonth_T_lagr_{thr}_seed{seed}.json")
            r = json.load(open(f))
            assert r["seed"] == seed and "month" not in r["obs_eval"]["active_observations"] \
                and "month" not in r["obs_train"]["active_observations"]
            key = f"lagrangian_sac_{float(thr)}"
            out["runs"]["E"][key] = r["runs"]["E"][key]
            out["runs"]["T"][key] = r["runs"]["T"][key]
            out["dual_history"].update(r["dual_history"])
            out["source"].append(os.path.basename(f))
            out["git_commit"] = r["git_commit"]
            out["buildings"] = r["buildings"]
        json.dump(out, open(os.path.join(dst, f"lagrangian_T_seed{seed}.json"), "w"))
        print("wrote", seed, out["source"])


if __name__ == "__main__":
    main()
