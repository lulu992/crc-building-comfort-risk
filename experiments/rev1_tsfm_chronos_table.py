"""Write chronos_<S>_metrics.json in the layout of timesfm_<S>_metrics.json (key "metrics_julaug") from the full output
chronos_<S><tag>.json of rev1_tsfm_chronos.py. Metrics are recomputed from the stored hourly Jul-Aug predictions.

Run: python experiments/rev1_tsfm_chronos_table.py --setting M --tag _cpu --dir ~/hcsg/rev1/tsfm
"""
import argparse
import json
import os

import numpy as np

KEYS = {"a": "ridge", "b": "ridge_lag", "b_da": "ridge_lag_da", "c": "chronos_cov", "d": "chronos",
        "c_h1": "chronos_cov_1h", "d_h1": "chronos_1h", "e": "chronos_cov_ft"}


def metrics(y, p):
    e = p - y
    ss = float(((y - y.mean()) ** 2).sum())
    return {"n": int(y.size), "rmse": float(np.sqrt(np.mean(e ** 2))), "mae": float(np.mean(np.abs(e))),
            "r2": float(1 - (e ** 2).sum() / ss), "nmae": float(np.abs(e).sum() / max(np.abs(y).sum(), 1e-9)),
            "bias": float((p.sum() - y.sum()) / max(y.sum(), 1e-9))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", required=True, choices=["M", "T"])
    ap.add_argument("--tag", default="")
    ap.add_argument("--dir", default="~/hcsg/rev1/tsfm")
    args = ap.parse_args()
    d = os.path.expanduser(args.dir)
    src = json.load(open(os.path.join(d, f"chronos_{args.setting}{args.tag}.json")))
    if src.get("smoke"):
        raise ValueError("refusing to tabulate a smoke run")
    pr = src["predictions"]
    names = list(pr["ideal_load"].keys())
    Y = np.array([pr["ideal_load"][n] for n in names])
    out = {k: v for k, v in src.items() if k not in ("predictions", "metrics")}
    out["source_file"] = f"chronos_{args.setting}{args.tag}.json"
    out["buildings"] = names
    out["labels"] = {KEYS[k]: src["methods"][k] for k in KEYS}
    out["metrics_julaug"] = {}
    for k, key in KEYS.items():
        P = np.array([pr[k][n] for n in names])
        per = {n: metrics(Y[i], P[i]) for i, n in enumerate(names)}
        r2 = [per[n]["r2"] for n in names]
        w = names[int(np.argmin(r2))]
        out["metrics_julaug"][key] = {
            "per_building": per, "pooled": metrics(Y.ravel(), P.ravel()),
            "mean_building": {m: float(np.mean([per[n][m] for n in names])) for m in ("rmse", "mae", "r2", "nmae")},
            "worst_building": {"name": w, "r2": per[w]["r2"], "rmse": per[w]["rmse"]}}
        old = src["metrics"][k]["pooled"]
        if abs(old["r2"] - out["metrics_julaug"][key]["pooled"]["r2"]) > 1e-5:   # rounding of stored predictions only
            raise ValueError(f"{k}: recomputed pooled R2 differs from the run's own metrics")
    path = os.path.join(d, f"chronos_{args.setting}_metrics.json")
    json.dump(out, open(path, "w"), indent=1)
    for key, m in out["metrics_julaug"].items():
        print(f"[{args.setting}] {key:15s} pooled R2 {m['pooled']['r2']:.4f} RMSE {m['pooled']['rmse']:.4f} "
              f"MAE {m['pooled']['mae']:.4f} | mean bldg R2 {m['mean_building']['r2']:.4f} | worst "
              f"{m['worst_building']['name']} {m['worst_building']['r2']:.4f}")
    print("wrote", path)


if __name__ == "__main__":
    main()
