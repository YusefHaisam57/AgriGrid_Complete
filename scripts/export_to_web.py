"""Export a trained REINFORCE checkpoint for the website.
    python scripts/export_to_web.py --ckpt results/reinforce/reinforce_extended_s0_best.pt
Writes web/reinforce_policy.json (same layout as agents.json["reinforce"]) and tests/reinforce_parity.json (observations + torch logits,
used by web/parity_reinforce.js to prove the JavaScript network gives the same numbers).  To put it live, merge the weights into the
website's agents.json:   python scripts/export_to_web.py --ckpt ... --merge ../agrigrid_pack/web/agents.json"""
import argparse, json, os
import numpy as np, torch
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); os.chdir(ROOT); import sys; sys.path.insert(0, os.path.abspath(ROOT))
from env.farm_env import FarmEnv
from algos.reinforce.train_reinforce import mlp, feats, N_ACTIONS, OBS_DIM
p = argparse.ArgumentParser(); p.add_argument("--ckpt", required=True); p.add_argument("--merge"); a = p.parse_args()
ck = torch.load(a.ckpt, map_location="cpu", weights_only=False); sd = ck["policy"]; FEAT = bool(ck.get("features", False))
keys = ["0.weight", "0.bias", "2.weight", "2.bias", "4.weight", "4.bias"]
w = {k: np.round(sd[k].numpy().astype(np.float64), 5).tolist() for k in keys}
if FEAT: w["features"] = True
json.dump(w, open("web/reinforce_policy.json", "w"), separators=(",", ":"))
pi = mlp(N_ACTIONS, din=OBS_DIM + (8 if FEAT else 0)); pi.load_state_dict(sd); env = FarmEnv(); rng = np.random.default_rng(0); obs = []
for pv, sc, sd_ in [("Pivot_08", "normal", 700), ("Pivot_10", "heatwave", 701), ("Pivot_19", "cloudy", 702)]:
    o, _ = env.reset(seed=sd_, options={"pivot": pv, "scenario": sc}); d = False; t = 0
    while not d:
        if t % 15 == 0: obs.append(o.tolist())
        o, r, d, _, _ = env.step(int(rng.integers(27))); t += 1
with torch.no_grad(): lg = pi(torch.tensor(np.array([feats(o, FEAT) for o in obs]), dtype=torch.float32)).numpy()
json.dump({"obs": obs, "logits": lg.tolist()}, open("tests/reinforce_parity.json", "w"))
print(f"wrote web/reinforce_policy.json ({os.path.getsize('web/reinforce_policy.json')//1024} KB) and {len(obs)} parity vectors")
if a.merge:
    ag = json.load(open(a.merge)); ag["reinforce"] = w; json.dump(ag, open(a.merge, "w"), separators=(",", ":")); print("merged into", a.merge)
