"""Counterfactual rollouts (rev1_counterfactual.py) with the CityLearn observation correction (src/obs_fix.py) enabled,
for SAC models trained with the same correction (rev2_obsfix_train.py). Arguments are those of rev1_counterfactual.py;
--model_dir must point to the corrected-observation models and --output_dir must differ from the rev1 one. The output
file gets an "obs_fix" field with the corrected keys, and every loaded model must carry the same "obs_fix" record.

Run: python experiments/rev2_obsfix_counterfactual.py --setting M --seed 0 --model_dir ~/hcsg/rev2/models_obsfix \
       --prep_dir ~/hcsg/rev1/prep --output_dir ~/hcsg/rev2/obsfix/counterfactual --only lam
"""
import json
import os
import sys

import rev1_common as rc  # puts src/ on sys.path before obs_fix is imported
import obs_fix


def main():
    keys = obs_fix.enable()
    a = sys.argv
    md, od = a[a.index("--model_dir") + 1], a[a.index("--output_dir") + 1]
    if os.path.realpath(od) == os.path.realpath(os.path.expanduser("~/hcsg/rev1/counterfactual")):
        raise RuntimeError("refusing to write into the rev1 counterfactual directory")
    S, seed = a[a.index("--setting") + 1], int(a[a.index("--seed") + 1])
    meta = json.load(open(rc.model_path(md, S, seed, "grid").replace(".pkl", ".json")))
    if meta.get("obs_fix") != list(keys):
        raise RuntimeError(f"model {S} seed {seed} was not trained with the same observation correction")
    # output path exactly as rev1_counterfactual.main builds it
    groups = ["lam", "est", "est085", "est115", "estnoop", "cost", "lagrdi"]
    if "--only" in a:
        only = a[a.index("--only") + 1].split(",")
        groups = [g for g in groups if g in only]
        suffix = "_" + "-".join(groups)
    else:
        suffix = ""
    if any(g in ("cost", "lagrdi") for g in groups):
        raise RuntimeError("only the grid SAC is retrained with the correction")
    path = os.path.join(od, f"cf_{S}_seed{seed}{suffix}.json")
    import rev1_counterfactual
    rev1_counterfactual.main()
    r = json.load(open(path))
    r["obs_fix"] = list(keys)
    json.dump(r, open(path + ".tmp", "w"))
    os.replace(path + ".tmp", path)
    print("obs_fix recorded in", path, flush=True)


if __name__ == "__main__":
    main()
