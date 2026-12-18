"""First-step heat-pump capacity check behind amendment (2) of docs/PLAN_T_texas.md. Run as a short Slurm job."""
# For each selected building: does the ideal load at the first step of a candidate episode fit in the capacity left
# after CityLearn's reset has already booked that same load (2 * demand / COP <= nominal)?
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from rolling_eval_tx import make_env, load_buildings
blds = load_buildings()
for start in (3624, 4320, 4344):
    env = make_env(blds, (start, start + 48), 0); env.reset()
    bad = []
    for b in env.buildings:
        T = float(np.asarray(b.weather.outdoor_dry_bulb_temperature)[0]); d = float(np.asarray(b.energy_simulation.cooling_demand)[0])
        cop = float(b.cooling_device.get_cop(T, heating=False)); nom = float(b.cooling_device.nominal_power)
        if 2 * d / cop > nom + 1e-6:
            bad.append((b.name[-6:], round(d, 2), round(2 * d / cop, 2), round(nom, 2)))
    print("start", start, "violating buildings", len(bad), bad, flush=True)
