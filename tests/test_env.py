"""Run:  python -m tests.test_env     (all must print OK).  JS parity: python -m tests.export_parity && node tests/parity_test.js"""
import json, math, subprocess, sys
import numpy as np
from env.farm_env import FarmEnv, RNG, PIVOTS, PIVOT_DATA, NZ, TANK_CAP, ENV_VERSION, N_ACTIONS, OBS_DIM
from env.common import CFG, SPLITS, SCEN, eval_grid, run_episode
from env.baselines import BASELINES

def t_rng():
    r = RNG(1); got = [r.next(), r.next(), r.normal()]
    exp = [float(x) for x in "0.62707394058816135 0.0027357211802154779 1.2157546192705377".split()]
    assert all(abs(a - b) < 1e-15 for a, b in zip(got, exp)), (got, exp)

def t_determinism():
    a = run_episode(BASELINES["smart"], "Pivot_06", "heatwave", 42); b = run_episode(BASELINES["smart"], "Pivot_06", "heatwave", 42)
    assert a == b
    c = run_episode(BASELINES["smart"], "Pivot_06", "heatwave", 43)
    assert a != c

def t_gym_api():
    e = FarmEnv(); o, _ = e.reset(seed=1)
    assert o.shape == (OBS_DIM,) and e.action_space.n == N_ACTIONS == 27 and OBS_DIM == 20 and ENV_VERSION == 3
    n = 0; d = False
    while not d:
        o, r, d, tr, info = e.step(e.action_space.sample()); n += 1
        assert np.all(np.isfinite(o)) and np.isfinite(r) and r <= 0.0 and not tr
        eps = 1e-9; assert abs(o[0]) <= 1 + eps and -eps <= o[2] <= 1 + eps and np.all((o[3:7] >= -eps) & (o[3:7] <= 1 + eps)) and -eps <= o[18] <= 1 + eps
    assert n == 720 and "metrics" in info

def t_physics():
    e = FarmEnv(); e.reset(seed=3, options={"pivot": "Pivot_01"}); tank0 = e.tank
    e.step(2 * 9 + 0); assert abs(e.tank - (tank0 + 400)) < 1e-9          # high pump, no irrigation: +400 m3
    e2 = FarmEnv(scenario="pumpfail"); e2.reset(seed=3, options={"pivot": "Pivot_01"}); t0 = e2.tank; e2.step(2 * 9)
    assert abs(e2.tank - (t0 + 200)) < 1e-9                                 # 50% pump failure
    e3 = FarmEnv(); e3.reset(seed=3, options={"pivot": "Pivot_01"}); n0 = list(e3.nit); e3.step(0 * 9 + 5)  # irrigate + N sector 1
    assert e3.nit[0] > n0[0] and e3.stats["fert_n"] == 1

def t_data():
    assert set(sum(SPLITS.values(), [])) <= set(PIVOTS) and len(sum(SPLITS.values(), [])) == len(set(sum(SPLITS.values(), []))) == 15
    for n, p in PIVOT_DATA.items():
        assert len(p["sectors"]) == 4
        for s in p["sectors"]: assert abs(sum(s["frac"].values()) - 1.0) < 1e-3, (n, sum(s["frac"].values()))
    assert abs(sum(CFG["train_mix"].values()) - 1.0) < 1e-9 and sorted(CFG["train_mix"]) == sorted(SCEN)

def t_grids():
    v, t = eval_grid("val"), eval_grid("test")
    assert len(v) == 3 * 6 * 10 == 180 and len(t) == 3 * 6 * 20 == 360
    assert not ({w for _, _, w in v} & {w for _, _, w in t}) and not ({p for p, _, _ in v} & {p for p, _, _ in t})

def t_baseline_order():
    G = eval_grid("val", 3); m = {n: np.mean([run_episode(BASELINES[n], p, s, w)["reward"] for p, s, w in G]) for n in ["fixed", "threshold", "smart", "random"]}
    assert m["smart"] > m["threshold"] > m["fixed"] > m["random"], m

def t_test_guard():
    r = subprocess.run([sys.executable, "eval.py", "--algo", "smart", "--split", "test"], capture_output=True, text=True)
    assert r.returncode != 0 and "REFUSED" in (r.stdout + r.stderr)

if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("t_"): f(); print("OK ", k)
    print("all tests passed")
