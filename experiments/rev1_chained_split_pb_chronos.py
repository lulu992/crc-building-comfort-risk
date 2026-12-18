"""Per-building split-calibrated fallback (rev1_chained_split_pb.py) with the anchor driven by a Chronos-2 load forecast.

The anchor source "chronos" uses the day-ahead Chronos-2 forecast with covariates, fine-tuned on June (method "e" of
rev1_tsfm_chronos.py, chronos_<S>.json), for the July-August hours, and the ridge estimate of the Letter for the lead-in
hours before July (T only). The forecast assumes the past hourly ideal cooling load is metered and the weather of the
forecast day is known, so it is an optimistic estimate. Everything else (gain anchor_gain_est, MS, members, CRC,
mechanics check) is exactly rev1_chained_split_pb.py; the source is added to SCALES with scale 1.0.

Alignment: the forecast file stores the ideal load next to the forecast; it must equal the environment's
cooling_demand_without_control on exactly one contiguous block of hours (max abs diff <= 1e-5; the file rounds to 6
decimals), else the run stops.

Run: python experiments/rev1_chained_split_pb_chronos.py --chronos_json ~/hcsg/rev1/tsfm/chronos_T.json --method e \
       --setting T --seed 0 --anchor chronos --alphas 0.2 --model_dir ... --prep_dir ... --cf_dir ... --output_dir ...
"""
import json
import sys

import numpy as np

import rev1_chained_split as rcs
import rev1_chained_split_pb as pb
import rev1_tools as rt


class ChronosEstimator:
    def __init__(self, ridge_est, path, method):
        d = json.load(open(path))
        if d.get("smoke"):
            raise ValueError("refusing a smoke forecast file")
        self.ridge, self.method = ridge_est, method
        self.pred = {n: np.asarray(v, float) for n, v in d["predictions"][method].items()}
        self.ideal = {n: np.asarray(v, float) for n, v in d["predictions"]["ideal_load"].items()}
        self.align = {}

    def predict_env(self, env):
        """Ridge estimate with the forecast pasted over the hours it covers. A short (smoke) episode may hold only the
        first part of the forecast block; the overlap must then be at least one day."""
        out = self.ridge.predict_env(env)
        n = env.time_steps
        for b in env.buildings:
            ref, fc = self.ideal[b.name], np.clip(self.pred[b.name], 0.0, None)
            key = (b.name, n)
            if key not in self.align:
                y = rt._series(b, "cooling_demand_without_control")[:n]
                hits = [o for o in range(0, n - 24 + 1)
                        if np.max(np.abs(y[o:o + min(len(ref), n - o)] - ref[:min(len(ref), n - o)])) <= 1e-5]
                if len(hits) != 1:
                    raise RuntimeError(f"{b.name}: forecast ideal load matches the episode at {len(hits)} offsets")
                self.align[key] = int(hits[0])
            o = self.align[key]
            m = min(len(fc), n - o)
            p = out[b.name].copy()
            p[o:o + m] = fc[:m]
            out[b.name] = p
        return out

def main():
    argv = sys.argv[1:]
    cj = argv[argv.index("--chronos_json") + 1]
    method = argv[argv.index("--method") + 1]
    for k in ("--chronos_json", "--method"):
        i = argv.index(k)
        del argv[i:i + 2]
    rcs.SCALES["chronos"] = 1.0                    # same dict object as pb.SCALES
    import pickle

    def load(f, *a, **k):                          # only rev1_chained_split_pb's own pickle.load is wrapped
        obj = pickle.load(f, *a, **k)
        if isinstance(obj, dict) and "estimator" in obj:
            obj = dict(obj)
            obj["estimator"] = ChronosEstimator(obj["estimator"], cj, method)
        return obj

    class _Pickle:
        def __getattr__(self, name):
            return getattr(pickle, name)
    shim = _Pickle()
    shim.load = load
    pb.pickle = shim
    sys.argv = [sys.argv[0]] + argv
    pb.main()


if __name__ == "__main__":
    main()
