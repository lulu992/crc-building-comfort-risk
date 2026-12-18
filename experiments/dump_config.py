"""Write configs/effective_config.json: every parameter that the experiments of the Letter and its Supplementary
Material actually use, read from the code and the result summaries rather than typed by hand.

The script does not import the experiment modules (they need CityLearn and PyTorch); it parses them with `ast`:

  code_constants   module-level UPPER_CASE constants of the scripts below whose values are literals or are built from
                   earlier constants of the same module (e.g. SETTINGS of rolling_eval.py)
  cli_defaults     the argparse defaults of every script that runs a simulation (the values used unless a job overrides
                   them; the job lists in experiments/slurm_rev1, slurm_rev2 give the overrides)
  class_defaults   keyword defaults of the estimators of src/rev1_tools.py (ridge penalties)
  anchor_gains     per seed, from results_rev1/ANALYSIS_R1.json (chosen on June by rev1_common.choose_gain)
  sac              CityLearn 2.5.0 SAC defaults (citylearn/agents/rlc.py; SAC(env) is constructed without overrides) and
                   the number of training episodes
  arx_regressors   regressors of the ARX twin (results_rev1/prep_*.json)

Run: python experiments/dump_config.py [configs/effective_config.json]
configs/base.yaml is the template of the first project plan and is not read by any experiment.
"""
import ast
import json
import os
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
CONST_FILES = ["experiments/rolling_eval.py", "experiments/rolling_eval_tx.py", "experiments/analyze_rolling.py",
               "experiments/rev1_common.py", "experiments/rev1_offline.py", "experiments/rev1_chained.py",
               "experiments/rev1_chained_split.py", "experiments/rev1_perbuilding_analyze.py",
               "experiments/rev1_counterfactual.py", "experiments/rev1_ladder.py", "experiments/rev2_chained_pb.py",
               "experiments/slurm_rev2/make_lists.py", "src/citylearn_env.py", "src/comfort_fallback.py"]
CLI_FILES = ["experiments/rev1_train.py", "experiments/rev1_prep.py", "experiments/rev1_counterfactual.py",
             "experiments/rev1_ladder.py", "experiments/rev1_chained.py", "experiments/rev1_chained_split.py",
             "experiments/rev1_chained_split_pb.py", "experiments/rev1_chained_split_pb_chronos.py",
             "experiments/rev2_chained_pb.py", "experiments/rolling_eval.py", "experiments/rolling_eval_tx.py",
             "experiments/chained_eval.py", "experiments/lagrangian_eval.py"]
CLASS_DEFAULTS = {"src/rev1_tools.py": ("DemandEstimator", "ArxTwin", "PriceCostReward")}
# CityLearn 2.5.0, citylearn/agents/rlc.py (RLC property setters); SAC(env) is built without keyword overrides
SAC_DEFAULTS = {"hidden_dimension": [256, 256], "discount": 0.99, "tau": 5e-3, "alpha": 0.2, "lr": 3e-4,
                "batch_size": 256, "replay_buffer_capacity": 100000,
                "standardize_start_time_step": "episode_time_steps - 1",
                "end_exploration_time_step": "episode_time_steps", "action_scaling_coefficient": 0.5,
                "reward_scaling": 5.0, "update_per_time_step": 2}


def literal(node, env):
    """Evaluate a constant expression that may refer to earlier constants (names in env)."""
    code = compile(ast.Expression(node), "<const>", "eval")
    names = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
    if not names <= set(env):
        raise ValueError(names - set(env))
    for n in ast.walk(node):
        if isinstance(n, ast.Call):
            raise ValueError("call")
    return eval(code, {"__builtins__": {}}, dict(env))


def jsonable(v):
    if isinstance(v, (tuple, list)):
        return [jsonable(x) for x in v]
    if isinstance(v, (set, frozenset)):
        return sorted(jsonable(x) for x in v)
    if isinstance(v, dict):
        return {str(k): jsonable(x) for k, x in v.items()}
    return v


def constants(path):
    tree = ast.parse(open(os.path.join(ROOT, path)).read())
    env, out, skipped = {}, {}, []
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        targets = node.targets[0].elts if isinstance(node.targets[0], ast.Tuple) else node.targets
        values = node.value.elts if isinstance(node.value, ast.Tuple) and len(targets) > 1 else [node.value]
        for t, v in zip(targets, values):
            if not isinstance(t, ast.Name):
                continue
            try:
                env[t.id] = literal(v, env)
            except (ValueError, SyntaxError, NameError, TypeError):
                if t.id.isupper():
                    skipped.append(t.id)
                continue
            if t.id.isupper():
                out[t.id] = jsonable(env[t.id])
    if skipped:
        out["_not_literal"] = skipped
    return out


def cli_defaults(path):
    tree = ast.parse(open(os.path.join(ROOT, path)).read())
    out = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and getattr(n.func, "attr", None) == "add_argument" and n.args:
            if not isinstance(n.args[0], ast.Constant):
                continue
            name = n.args[0].value.lstrip("-")
            kw = {k.arg: k.value for k in n.keywords}
            entry = {}
            for k in ("default", "choices", "required"):
                if k in kw:
                    try:
                        entry[k] = jsonable(ast.literal_eval(kw[k]))
                    except ValueError:
                        entry[k] = ast.unparse(kw[k])
            if "action" in kw:
                entry["action"] = ast.literal_eval(kw["action"])
            out[name] = entry
    return out


def class_defaults(path, classes):
    tree = ast.parse(open(os.path.join(ROOT, path)).read())
    out = {}
    for n in tree.body:
        if isinstance(n, ast.ClassDef) and n.name in classes:
            for f in n.body:
                if isinstance(f, ast.FunctionDef) and f.name == "__init__":
                    a = f.args
                    pos = a.args[len(a.args) - len(a.defaults):]
                    out[n.name] = {p.arg: ast.literal_eval(d) for p, d in zip(pos, a.defaults)}
    missing = set(classes) - set(out)
    if missing:
        raise RuntimeError(f"{path}: classes not found {missing}")
    return out


def main():
    out_f = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "configs", "effective_config.json")
    res = {"generated_by": "experiments/dump_config.py", "citylearn_version": "2.5.0",
           "code_constants": {}, "cli_defaults": {}, "class_defaults": {}}
    # second-revision scripts and modules are added as they appear (rev2_*.py, mpc_controller.py)
    import glob
    extra = sorted(os.path.relpath(p, ROOT) for p in glob.glob(os.path.join(ROOT, "experiments", "rev2_*.py"))
                   + glob.glob(os.path.join(ROOT, "src", "mpc_controller.py")))
    for f in CONST_FILES + [e for e in extra if e not in CONST_FILES]:
        if not os.path.isfile(os.path.join(ROOT, f)):
            raise FileNotFoundError(f)
        res["code_constants"][f] = constants(f)
    for f in CLI_FILES + [e for e in extra if e not in CLI_FILES and e.startswith("experiments/")]:
        res["cli_defaults"][f] = cli_defaults(f)
    for f, cl in CLASS_DEFAULTS.items():
        res["class_defaults"][f] = class_defaults(f, cl)
    an = json.load(open(os.path.join(ROOT, "results_rev1", "ANALYSIS_R1.json")))["counterfactual"]
    res["anchor_gains"] = {S: {"seeds": list(range(len(an[S]["anchor_gain"]))), "ideal_load": an[S]["anchor_gain"],
                               "estimated_load": an[S]["anchor_gain_est"],
                               "rule": "lowest occupied-hour violation rate on June over "
                                       + str(res["code_constants"]["experiments/rev1_common.py"]["ANCHOR_GAINS"])}
                           for S in ("M", "T")}
    tr = res["cli_defaults"]["experiments/rev1_train.py"]
    res["sac"] = {"citylearn_defaults": SAC_DEFAULTS, "train_episodes": tr["train_episodes"]["default"],
                  "lagrangian_multiplier_lr": tr["lagr_lr"]["default"],
                  "reward_performance_policy": res["code_constants"]["experiments/rolling_eval.py"]["GRID_REWARD"],
                  "seeds": list(range(10))}
    for S in ("M", "T"):
        p = json.load(open(os.path.join(ROOT, "results_rev1", f"prep_{S}.json")))
        res.setdefault("arx_regressors", {})[S] = p["arx"]["names"]
        res.setdefault("train_period", {})[S] = p["train_period"]
    os.makedirs(os.path.dirname(out_f), exist_ok=True)
    json.dump(res, open(out_f, "w"), indent=1)
    print("written", out_f)


if __name__ == "__main__":
    main()
