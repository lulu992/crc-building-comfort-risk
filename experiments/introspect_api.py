"""Probe the installed CityLearn API so we can write the env wrapper against reality,
not against a guessed version. Robust to version differences; dumps everything it finds.
Run on dghpc after install: python introspect_api.py 2>&1 | tee api_probe.txt
"""
import json
import traceback


def sec(t):
    print("\n" + "=" * 8 + f" {t} " + "=" * 8)


def safe(fn, label):
    try:
        return fn()
    except Exception as e:
        print(f"[{label}] ERROR: {type(e).__name__}: {e}")
        traceback.print_exc()
        return None


sec("versions")
import citylearn, gymnasium
print("citylearn", citylearn.__version__)
print("gymnasium", gymnasium.__version__)

sec("dataset names")
def list_datasets():
    from citylearn.data import DataSet
    for m in ("get_dataset_names", "get_names"):
        if hasattr(DataSet, m):
            obj = DataSet() if not isinstance(getattr(DataSet, m), staticmethod) else DataSet
            try:
                names = getattr(DataSet(), m)()
            except TypeError:
                names = getattr(DataSet, m)()
            print(f"via {m}:")
            print(json.dumps(list(names), indent=1))
            return names
    print("no dataset-name method found; DataSet dir:", [x for x in dir(DataSet) if not x.startswith("_")])
names = safe(list_datasets, "datasets")

sec("build env (central_agent=False)")
SCHEMA = "citylearn_challenge_2023_phase_1"
def build():
    from citylearn.citylearn import CityLearnEnv
    env = CityLearnEnv(SCHEMA, central_agent=False)
    print("num buildings:", len(env.buildings))
    print("action_space (per agent):", [s.shape for s in env.action_space])
    print("observation_space (per agent):", [s.shape for s in env.observation_space])
    return env
env = safe(build, "build")

sec("reset/step structure")
def rollout():
    obs, info = env.reset() if isinstance(env.reset(), tuple) else (env.reset(), {})
    print("reset obs type:", type(obs), "len:", len(obs) if hasattr(obs, "__len__") else "n/a")
    acts = [s.sample() for s in env.action_space]
    out = env.step(acts)
    print("step returns", len(out), "items")
    print("  types:", [type(o).__name__ for o in out])
    return out
safe(rollout, "rollout")

sec("KPIs / evaluate()")
def kpis():
    df = env.evaluate()
    print("evaluate() columns:", list(df.columns))
    print("cost_function values present:", sorted(df["cost_function"].unique().tolist()) if "cost_function" in df.columns else "n/a")
    print(df.head(30).to_string())
safe(kpis, "kpis")

sec("comfort signals in observation names")
def comfort():
    b = env.buildings[0]
    names = None
    for attr in ("active_observations", "observation_metadata"):
        if hasattr(b, attr):
            print(f"building[0].{attr}:", getattr(b, attr))
    # look for temperature / setpoint / comfort fields
    for attr in dir(b):
        if any(k in attr.lower() for k in ("temperature", "setpoint", "comfort", "cooling", "occup", "dhw")):
            print("  building attr:", attr)
safe(comfort, "comfort")

sec("builtin agents")
def agents():
    for mod, cls in (("citylearn.agents.rbc", "RBC"), ("citylearn.agents.sac", "SAC"),
                     ("citylearn.agents.marlisa", "MARLISA")):
        try:
            m = __import__(mod, fromlist=[cls])
            c = getattr(m, cls)
            print(f"{mod}.{cls}: OK; init params:",
                  list(getattr(c.__init__, "__annotations__", {}).keys()))
        except Exception as e:
            print(f"{mod}.{cls}: {type(e).__name__}: {e}")
safe(agents, "agents")

print("\n=== PROBE COMPLETE ===")
