"""
Data-driven water & electricity report.
INPUT (real):  plant-health classes per sector from the Tayseer GeoJSON (data/pivot_zones.json).
Everything else (weather, ET0, PV, price, soil, crop growth) is SIMULATED by env v3 - stated in the report.

For each pivot / sector:
  crop water need   = sum of actual crop ET over 30 d when never water-stressed (smart controller)  [mm and m3]
  conventional use  = what a fixed no-feedback schedule applies (proxy until real irrigation logs exist)
  saving            = 1 - need-based / conventional
  electricity       = pump+booster kWh needed (load), split PV/grid, and cost
Run: python -m analysis.data_driven_report [--seeds 10] [--learned]
"""
import argparse, csv, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from env.farm_env import FarmEnv, AREA, NZ, KC_MAX
from env.baselines import BASELINES
from env.common import SPLITS

ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, default=10); ap.add_argument("--learned", action="store_true")
ap.add_argument("--scenario", default="normal"); a = ap.parse_args()
Z = json.load(open("data/pivot_zones.json"))["pivots"]
split_of = {p: s for s, ps in SPLITS.items() for p in ps}
seeds = list(range(700, 700 + a.seeds))
env = FarmEnv()

def run(act, pivot, seed):
    o, _ = env.reset(seed=seed, options={"pivot": pivot, "scenario": a.scenario})
    c0 = list(env.canopy); et = np.zeros(NZ); wz = np.zeros(NZ); done = False
    while not done:
        t = env.t; sun = env.sun(t); et0 = 0.9 * sun * (env.temp(t) / 30.0)
        w0 = env.stats["water_m3"]; ac = int(act(o, env))
        for i in range(NZ):
            ks = min(max(env.theta[i] / 0.5, 0), 1)
            et[i] += KC_MAX * (0.25 + 0.75 * env.canopy[i]) * et0 * ks
        j = ac % 9; z = (j - 1) % 4 if j >= 1 else -1
        o, r, done, _, info = env.step(ac)
        if z >= 0: wz[z] += env.stats["water_m3"] - w0
    m = info["metrics"]; m["et_mm"] = et; m["w_sector"] = wz; m["canopy0"] = c0
    m["load_kwh"] = env.stats["load_kwh"]; m["pv_used"] = env.stats["pv_used"]
    return m

ctrls = {"fixed": BASELINES["fixed"], "smart": BASELINES["smart"]}
if a.learned:
    from algos.reinforce.train_reinforce import PolicyAgent
    ag = [PolicyAgent(f"results/reinforce/reinforce_extendedF_s{s}_best.pt") for s in range(5)]
    ctrls["extendedF(5 seeds)"] = None
rows, sect = [], []
for p in Z:
    res = {}
    for name, fn in ctrls.items():
        ms = []
        for sd in seeds:
            if fn is None: continue
            ms.append(run(fn, p, sd))
        if ms: res[name] = ms
    if a.learned and split_of[p] != "test":
        ms = []
        for k, agent in enumerate(ag):
            for sd in seeds: ms.append(run(lambda o, e, ag_=agent: ag_.act(o), p, sd))
        res["extendedF"] = ms
    avg = lambda ms, k: float(np.mean([m[k] for m in ms]))
    for name, ms in res.items():
        rows.append(dict(pivot=p, split=split_of[p], controller=name, water_m3=avg(ms, "water_m3"), load_kwh=avg(ms, "load_kwh"),
                         grid_kwh=avg(ms, "grid_kwh"), pv_used_kwh=avg(ms, "pv_used"), cost_egp=avg(ms, "cost"),
                         wstress_per_day=avg(ms, "wstress"), yield_index=avg(ms, "yield_index"),
                         mean_canopy0=float(np.mean([np.mean(m["canopy0"]) for m in ms]))))
    for i in range(NZ):
        need = float(np.mean([m["et_mm"][i] for m in res["smart"]]))
        sect.append(dict(pivot=p, sector=i + 1, area_ha=Z[p]["sectors"][i]["area_ha"],
                         dominant_class=max(Z[p]["sectors"][i]["frac"], key=Z[p]["sectors"][i]["frac"].get),
                         canopy0=float(np.mean([m["canopy0"][i] for m in res["smart"]])),
                         crop_need_mm=need, crop_need_m3=need / 1000 * AREA,
                         conventional_m3=float(np.mean([m["w_sector"][i] for m in res["fixed"]])),
                         applied_smart_m3=float(np.mean([m["w_sector"][i] for m in res["smart"]]))))
os.makedirs("results", exist_ok=True)
def dump(path, rs):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, rs[0].keys()); w.writeheader(); w.writerows(rs)
dump("results/data_driven_pivots.csv", rows); dump("results/data_driven_sectors.csv", sect)

# ---- markdown
L = [f"# Data-driven water & electricity report (scenario={a.scenario}, {len(seeds)} weather seeds, 30 days)\n",
     "**Real input:** plant-health class per sector from the Tayseer GeoJSON (2026-11-01..27). **Simulated:** weather, ET0, PV, price, soil, growth. "
     "'Conventional' = fixed no-feedback schedule (3 h/sector 06-18h every day) - a PROXY until real irrigation logs exist.\n",
     "## Per pivot (all controllers)\n", "| pivot | split | controller | water m3 | pump kWh | grid kWh | cost | wstress/day |", "|---|---|---|---|---|---|---|---|"]
for r in rows:
    L.append(f"| {r['pivot']} | {r['split']} | {r['controller']} | {r['water_m3']:.0f} | {r['load_kwh']:.0f} | {r['grid_kwh']:.0f} | {r['cost_egp']:.0f} | {r['wstress_per_day']:.2f} |")
L += ["\n## Saving vs conventional (per pivot)\n", "| pivot | mean canopy0 | conventional m3 | need-based (smart) m3 | water saved | kWh saved (pump) | grid kWh saved |", "|---|---|---|---|---|---|---|"]
T = dict(cw=0, sw=0, ck=0, sk=0, cg=0, sg=0)
for p in Z:
    f = next(r for r in rows if r["pivot"] == p and r["controller"] == "fixed"); s = next(r for r in rows if r["pivot"] == p and r["controller"] == "smart")
    L.append(f"| {p} | {f['mean_canopy0']:.2f} | {f['water_m3']:.0f} | {s['water_m3']:.0f} | {100*(1-s['water_m3']/f['water_m3']):.0f}% | {f['load_kwh']-s['load_kwh']:.0f} | {f['grid_kwh']-s['grid_kwh']:.0f} |")
    T["cw"] += f["water_m3"]; T["sw"] += s["water_m3"]; T["ck"] += f["load_kwh"]; T["sk"] += s["load_kwh"]; T["cg"] += f["grid_kwh"]; T["sg"] += s["grid_kwh"]
L.append(f"| **ALL 15** | | {T['cw']:.0f} | {T['sw']:.0f} | {100*(1-T['sw']/T['cw']):.0f}% | {T['ck']-T['sk']:.0f} | {T['cg']-T['sg']:.0f} |")
L += ["\n## Per sector: what the plants need (from their health class)\n", "| pivot | sec | class | canopy0 | need mm | need m3 | conventional m3 | smart applied m3 |", "|---|---|---|---|---|---|---|---|"]
for s in sect:
    L.append(f"| {s['pivot']} | {s['sector']} | {s['dominant_class']} | {s['canopy0']:.2f} | {s['crop_need_mm']:.0f} | {s['crop_need_m3']:.0f} | {s['conventional_m3']:.0f} | {s['applied_smart_m3']:.0f} |")
open("results/data_driven_report.md", "w").write("\n".join(L))
print("done")
