"""Setting adapter of the third-round experiments: rev1_common.Setting plus the Travis County house groups.

label  M          the six 2023-challenge buildings (as rev1_common)
       T1 .. T5   setting T with house group G1 .. G5 of configs/tx_groups.json (T1 = the Letter's 20 houses)
Model files are <model_dir>/<label>_seed<seed>_<kind>.pkl.
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)

import rev1_common as rc  # noqa: E402
import rev3_tools as r3  # noqa: E402

LABELS = ("M", "T1", "T2", "T3", "T4", "T5")
EQ_LAGR_TAUS = rc.LAGR_TAUS                       # 0.05, 0.10, 0.20, 0.30
EQ_KINDS = ("eqgrid", "eqcost") + tuple(f"eqlagr{t:.2f}" for t in EQ_LAGR_TAUS)
KINDS = ("grid",) + EQ_KINDS
GROUPS_FILE = os.path.join(HERE, "..", "configs", "tx_groups.json")


def tx_group(label):
    groups = json.load(open(GROUPS_FILE))["groups"]
    return groups["G" + label[1:]]


class Setting3(rc.Setting):
    def __init__(self, label, days=None):
        if label not in LABELS:
            raise ValueError(label)
        super().__init__("M" if label == "M" else "T", days=days)
        self.label = label
        if label != "M":
            self.blds = tx_group(label)
            if label == "T1":
                import rolling_eval_tx as rtx
                if self.blds != rtx.load_buildings(20):
                    raise RuntimeError("group G1 differs from the Letter's setting-T houses")


def model_path(model_dir, label, seed, kind):
    return os.path.join(model_dir, f"{label}_seed{seed}_{kind}.pkl")


def load_model(model_dir, S, seed, kind, env):
    p = model_path(model_dir, S.label, seed, kind)
    if not os.path.isfile(p):
        raise FileNotFoundError(p)
    agent = r3.load_agent(p, env)
    fx = sys.modules.get("obs_fix")
    active = list(fx.enabled()["keys"]) if fx is not None and fx.enabled()["enabled"] else None
    trained = agent.loaded_meta.get("obs_fix")
    if trained != active:
        raise RuntimeError(f"{p}: trained with obs_fix={trained}, process has obs_fix={active}")
    return agent, {"path": p, "mtime": time.ctime(os.path.getmtime(p)), "meta": agent.loaded_meta}
