"""Train one learned controller with the CityLearn observation correction (src/obs_fix.py) enabled.

Same as rev1_train.py (same kinds, reward, hyper-parameters, 25 episodes on June, seeds, reload check) except that the
agent observes the realised state of the hour just simulated for every controlled observation (obs_fix.CONTROLLED)
instead of CityLearn's placeholder. The correction is enabled before any environment is built, so it applies to the
training environment, to the reload check and to every later deployment in a process that also enables it. The saved
model's metadata (pickle and JSON sidecar) records the corrected keys; the model directory must differ from the rev1 one.

Run: python experiments/rev2_obsfix_train.py --setting M --seed 0 --kind grid --model_dir ~/hcsg/rev2/models_obsfix
"""
import json
import os
import pickle
import sys

import rev1_common as rc
import obs_fix


def main():
    keys = obs_fix.enable()
    md = sys.argv[sys.argv.index("--model_dir") + 1]
    if os.path.realpath(md) == os.path.realpath(os.path.expanduser("~/hcsg/rev1/models")):
        raise RuntimeError("refusing to write corrected-observation models into the rev1 model directory")
    import rev1_train
    rev1_train.main()
    S = sys.argv[sys.argv.index("--setting") + 1]; seed = int(sys.argv[sys.argv.index("--seed") + 1])
    kind = sys.argv[sys.argv.index("--kind") + 1]
    pk = rc.model_path(md, S, seed, kind)
    state = pickle.load(open(pk, "rb"))
    state["meta"]["obs_fix"] = list(keys)
    pickle.dump(state, open(pk + ".tmp", "wb"))
    os.replace(pk + ".tmp", pk)
    p = pk.replace(".pkl", ".json")
    meta = json.load(open(p))
    meta["obs_fix"] = list(keys)
    json.dump(meta, open(p + ".tmp", "w"), indent=1)
    os.replace(p + ".tmp", p)
    print("obs_fix recorded in", p, flush=True)


if __name__ == "__main__":
    main()
