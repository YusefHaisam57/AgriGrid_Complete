"""Extra evidence about REINFORCE (everything on the VALIDATION split only):
  A) greedy (argmax) vs stochastic deployment     B) *_best vs *_final checkpoint (how optimistic is checkpoint selection?)
  C) what the policy actually does: pump / irrigation / fertiliser / sector shares + mean policy entropy, vs the smart rule
    python scripts/diagnostics.py [--jobs 2]   ->  results/diagnostics.json  +  results/diagnostics.md"""
import argparse, glob, json, os, sys
from multiprocessing import Pool
import numpy as np, torch
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); os.chdir(ROOT); sys.path.insert(0, os.path.abspath(ROOT))
from env.farm_env import FarmEnv
from env.common import eval_grid
from env.baselines import smart_rule
from algos.reinforce.train_reinforce import PolicyAgent
torch.set_num_threads(1)


def run(job):
    kind, path, stochastic = job
    env, rewards, A, ent = FarmEnv(), [], [], []
    ag = PolicyAgent(path, stochastic=stochastic) if path else None
    for pivot, scen, ws in eval_grid("val"):
        o, _ = env.reset(seed=ws, options={"pivot": pivot, "scenario": scen}); done = False
        while not done:
            if ag is None: a = smart_rule(o, env)
            else:
                a = ag.act(o)
                if kind == "behaviour":
                    with torch.no_grad(): p = torch.softmax(ag.pi(torch.as_tensor(o, dtype=torch.float32)), -1).numpy()
                    ent.append(float(-(p * np.log(p + 1e-12)).sum()))
            A.append(a); o, r, done, _, info = env.step(a)
        rewards.append(info["metrics"]["reward"])
    A = np.array(A); pm, j = A // 9, A % 9
    irr = j >= 1; zone = (j - 1) % 4
    out = {"kind": kind, "path": path, "stochastic": stochastic, "reward": float(np.mean(rewards)),
           "pump_off": float((pm == 0).mean()), "pump_low": float((pm == 1).mean()), "pump_high": float((pm == 2).mean()),
           "irrigate": float(irr.mean()), "fertilise": float((j >= 5).mean()),
           "sector_share": [float(((zone == k) & irr).sum() / max(irr.sum(), 1)) for k in range(4)],
           "entropy": float(np.mean(ent)) if ent else None, "distinct_actions": int(len(np.unique(A)))}
    print("done", kind, path, stochastic, round(out["reward"]), flush=True); return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--jobs", type=int, default=2); a = p.parse_args()
    best = sorted(glob.glob("results/reinforce/*_best.pt")); final = sorted(glob.glob("results/reinforce/*_final.pt"))
    ext = [f for f in best if "extended" in f]
    jobs = [("greedy", f, s) for f in ext for s in (True, False)] + [("final", f, True) for f in final] + [("behaviour", f, True) for f in ext] + [("behaviour", None, True)]
    with Pool(a.jobs) as pool: res = pool.map(run, jobs)
    json.dump(res, open("results/diagnostics.json", "w"), indent=1)
    L = []; P = L.append
    P("## A) stochastic vs greedy deployment (extended, best checkpoints, validation mean reward)")
    P("| seed | stochastic | greedy |"); P("|---|---:|---:|")
    for f in ext:
        s = [r for r in res if r["kind"] == "greedy" and r["path"] == f]
        P(f"| {os.path.basename(f).split('_s')[1][0]} | {[r for r in s if r['stochastic']][0]['reward']:.0f} | {[r for r in s if not r['stochastic']][0]['reward']:.0f} |")
    P("\n## B) best vs final checkpoint (validation mean reward over 180 episodes)")
    P("| run | best (selected on 36 val episodes) | final (episode 5000) | best - final |"); P("|---|---:|---:|---:|")
    import pandas as pd
    d = pd.read_json("results/eval_val_reinforce.jsonl", lines=True); d = d[d.algo == "reinforce"]
    for f in final:
        tag = os.path.basename(f)[:-len("_final.pt")]; v, sd = tag[len("reinforce_"):].rsplit("_s", 1)
        b = d[(d.variant == "reinforce_" + v) & (d.train_seed == int(sd))].reward.mean(); fr = [r for r in res if r["kind"] == "final" and r["path"] == f][0]["reward"]
        P(f"| {v} s{sd} | {b:.0f} | {fr:.0f} | {b - fr:+.0f} |")
    P("\n## C) behaviour (validation, all 180 episodes x 720 steps)")
    P("| policy | pump off | pump low | pump high | irrigate hours | fertilise hours | sector shares S1/S2/S3/S4 | mean entropy (nats, max 3.30) | distinct actions |"); P("|---|---:|---:|---:|---:|---:|---|---:|---:|")
    for r in [r for r in res if r["kind"] == "behaviour"]:
        nm = "smart rule" if r["path"] is None else "extended " + os.path.basename(r["path"]).split("_s")[1][0]
        ss = "/".join(f"{x:.2f}" for x in r["sector_share"]); en = "-" if r["entropy"] is None else f"{r['entropy']:.2f}"
        P(f"| {nm} | {r['pump_off']:.2f} | {r['pump_low']:.2f} | {r['pump_high']:.2f} | {r['irrigate']:.2f} | {r['fertilise']:.3f} | {ss} | {en} | {r['distinct_actions']} |")
    open("results/diagnostics.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))
