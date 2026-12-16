"""Two more checks on REINFORCE (validation split only):
  D) does the policy TARGET the driest sector?  (share of irrigation hours that go to argmin moisture; chance = 25%; and how often it irrigates when a sector is below 50%)
  E) sampling noise: the same checkpoint evaluated with 4 different sampling seeds (the deployed policy samples actions)
    python scripts/policy_checks.py [--jobs 2]   ->  results/policy_checks.md"""
import argparse, glob, os, sys
from multiprocessing import Pool
import numpy as np, torch
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); os.chdir(ROOT); sys.path.insert(0, os.path.abspath(ROOT))
from env.farm_env import FarmEnv
from env.common import eval_grid
from env.baselines import smart_rule
from algos.reinforce.train_reinforce import PolicyAgent
torch.set_num_threads(1)


def run(job):
    kind, path, gseed = job
    ag = None
    if path: ag = PolicyAgent(path); ag.gen = torch.Generator().manual_seed(gseed)
    env, R, hit, irr, dry, dry_irr, dry_hit = FarmEnv(), [], 0, 0, 0, 0, 0
    for pivot, scen, ws in eval_grid("val"):
        o, _ = env.reset(seed=ws, options={"pivot": pivot, "scenario": scen}); done = False
        while not done:
            a = smart_rule(o, env) if ag is None else ag.act(o)
            j = a % 9; th = o[3:7]; z = int(np.argmin(th)); stressed = th[z] < 0.5
            if j >= 1:
                irr += 1; hit += int((j - 1) % 4 == z)
            if stressed:
                dry += 1; dry_irr += int(j >= 1); dry_hit += int(j >= 1 and (j - 1) % 4 == z)
            o, r, done, _, info = env.step(a)
        R.append(info["metrics"]["reward"])
    return dict(kind=kind, path=path, gseed=gseed, reward=float(np.mean(R)), target=hit / max(irr, 1), stressed_steps=dry,
                irrigate_when_stressed=dry_irr / max(dry, 1), driest_when_stressed=dry_hit / max(dry, 1))


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--jobs", type=int, default=2); p.add_argument("--pattern", default="results/reinforce/*_best.pt"); p.add_argument("--out", default="results/policy_checks.md"); a = p.parse_args()
    ext = sorted(f for f in glob.glob(a.pattern) if "extended" in f)
    jobs = [("target", f, 12345) for f in ext] + [("target", None, 0)] + [("noise", f, g) for f in ext for g in (1, 2, 3)]
    with Pool(a.jobs) as pool: res = pool.map(run, jobs)
    L = []; P = L.append
    P("## D) targeting the driest sector (validation, 180 episodes)")
    P("| policy | irrigation hours aimed at the driest sector (chance 25%) | steps with a sector < 50% moisture | irrigates when stressed | aims at driest when stressed |"); P("|---|---:|---:|---:|---:|")
    for r in [r for r in res if r["kind"] == "target"]:
        nm = "smart rule" if r["path"] is None else "extended " + os.path.basename(r["path"]).split("_s")[1][0]
        P(f"| {nm} | {r['target']*100:.0f}% | {r['stressed_steps']} | {r['irrigate_when_stressed']*100:.0f}% | {r['driest_when_stressed']*100:.0f}% |")
    P("\n## E) sampling noise (same checkpoint, different sampling seed; validation mean reward)")
    P("| checkpoint | seed 12345 (official) | seed 1 | seed 2 | seed 3 | spread (max-min) |"); P("|---|---:|---:|---:|---:|---:|")
    for f in ext:
        o = [r for r in res if r["kind"] == "target" and r["path"] == f][0]["reward"]
        s = [[r for r in res if r["kind"] == "noise" and r["path"] == f and r["gseed"] == g][0]["reward"] for g in (1, 2, 3)]
        allv = [o] + s; P(f"| extended {os.path.basename(f).split('_s')[1][0]} | {o:.0f} | {s[0]:.0f} | {s[1]:.0f} | {s[2]:.0f} | {max(allv)-min(allv):.0f} |")
    open(a.out, "w").write("\n".join(L) + "\n"); print("\n".join(L))
