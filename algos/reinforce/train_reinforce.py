"""
REINFORCE (lecture 5) in three variants, from scratch in PyTorch.   Owner: Yousef.
  original : vanilla REINFORCE, returns-to-go with gamma, no baseline, 1 episode per update, no tricks
  lab      : lab-improved version: normalised returns + entropy bonus + grad-clip 1.0 + Adam lr 3e-3
  extendedF: extended + 8 engineered inputs (moisture relative to the driest sector + one-hot of the driest sector), see feats()
  extended : lab tricks + learned state-value baseline V(s) (instead of return normalisation) + K episodes per update
             (still REINFORCE family: full Monte-Carlo returns, no bootstrapping -> not actor-critic)
Example: python -m algos.reinforce.train_reinforce --variant lab --train_seed 0
"""
import argparse, json, os, time
import numpy as np
import torch, torch.nn as nn
from torch.distributions import Categorical
from env.farm_env import FarmEnv, OBS_DIM, N_ACTIONS
from env.common import CFG, TrainSampler, quick_val

torch.set_num_threads(1)


def feats(o, on=False):
    """Optional derived inputs (inside the agent only; the env/action space stay frozen): moisture relative to the driest sector
    (4 numbers) and a one-hot of the driest sector (4 numbers) -> 28 inputs. Off by default (= the 20-number state)."""
    o = np.asarray(o, np.float32)
    if not on: return o
    th = o[3:7]; oh = np.zeros(4, np.float32); oh[int(th.argmin())] = 1.0
    return np.concatenate([o, th - th.min(), oh])


def mlp(out, h=128, din=OBS_DIM):
    return nn.Sequential(nn.Linear(din, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, out))


class PolicyAgent:
    """Agent loaded from a checkpoint (.pt). REINFORCE learns a STOCHASTIC policy, so by default it is deployed as such
    (sampling with a fixed generator seed -> reproducible). stochastic=False gives the argmax version (reported separately)."""
    def __init__(self, path, stochastic=True):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.features = bool(ck.get("features", False))  
        self.pi = mlp(N_ACTIONS, din=OBS_DIM + (8 if self.features else 0)); self.pi.load_state_dict(ck["policy"]); self.pi.eval()
        self.stochastic = stochastic; self.gen = torch.Generator().manual_seed(12345)

    def act(self, o):
        with torch.no_grad():
            lg = self.pi(torch.as_tensor(feats(o, self.features)))
            if self.stochastic: return int(torch.multinomial(torch.softmax(lg, -1), 1, generator=self.gen))
            return int(lg.argmax())

    def __call__(self, o, env=None): return self.act(o)


def returns_to_go(rewards, gamma):
    g, out = 0.0, np.zeros(len(rewards), np.float32)
    for t in range(len(rewards) - 1, -1, -1):
        g = rewards[t] + gamma * g; out[t] = g
    return out


def train(a):
    if a.variant == "extendedF": a.variant, a.features = "extended", True      # alias: extended + engineered inputs (tag ...extendedF...)
    cfgv = {"original": dict(norm=False, ent=0.0, clip=None, vbase=False, K=1, lr=1e-3 if a.lr is None else a.lr),
            "lab": dict(norm=True, ent=a.entropy, clip=1.0, vbase=False, K=1, lr=3e-3 if a.lr is None else a.lr),
            "extended": dict(norm=False, ent=a.entropy, clip=1.0, vbase=True, K=a.K, lr=3e-3 if a.lr is None else a.lr)}[a.variant]
    torch.manual_seed(a.train_seed); np.random.seed(a.train_seed)
    din = OBS_DIM + (8 if a.features else 0)
    pi = mlp(N_ACTIONS, din=din); opt = torch.optim.Adam(pi.parameters(), lr=cfgv["lr"])
    if cfgv["vbase"]:
        vf = mlp(1, din=din); vopt = torch.optim.Adam(vf.parameters(), lr=a.vlr)
    tag = f"reinforce_{a.variant}{'F' if a.features else ''}_s{a.train_seed}"; os.makedirs(a.out, exist_ok=True)
    sampler, env = TrainSampler(a.train_seed), FarmEnv()
    best, curve, t0, recent, collapses = -1e18, [], time.time(), [], 0

    gen = torch.Generator().manual_seed(12345)
    def greedy(o, e=None):          # the deployed policy = sampling from pi (see PolicyAgent)
        with torch.no_grad(): return int(torch.multinomial(torch.softmax(pi(torch.as_tensor(feats(o, a.features))), -1), 1, generator=gen))

    def save(path): torch.save({"policy": pi.state_dict(), "variant": a.variant, "features": a.features}, path)

    batch_S, batch_A, batch_G = [], [], []
    for ep in range(a.episodes):
        pivot, scen, wseed = sampler.next()
        o, _ = env.reset(seed=wseed, options={"pivot": pivot, "scenario": scen}); done = False
        S, Ac, R = [], [], []
        while not done:
            fo = feats(o, a.features); x = torch.as_tensor(fo)
            with torch.no_grad(): act = int(Categorical(logits=pi(x)).sample())
            o2, r, done, _, _ = env.step(act)
            S.append(fo); Ac.append(act); R.append(r / CFG["reward_scale"]); o = o2
        recent.append(sum(R) * CFG["reward_scale"])
        batch_S.append(np.array(S, np.float32)); batch_A.append(np.array(Ac)); batch_G.append(returns_to_go(R, a.gamma))
        if len(batch_S) >= cfgv["K"]:
            Sx = torch.from_numpy(np.concatenate(batch_S)); Ax = torch.from_numpy(np.concatenate(batch_A)); Gx = torch.from_numpy(np.concatenate(batch_G))
            if cfgv["vbase"]:
                v = vf(Sx).squeeze(1); vloss = ((v - Gx) ** 2).mean()
                vopt.zero_grad(); vloss.backward(); nn.utils.clip_grad_norm_(vf.parameters(), 1.0); vopt.step()
                adv = (Gx - v.detach()); adv = adv / (adv.std() + 1e-8)
            elif cfgv["norm"]:
                adv = (Gx - Gx.mean()) / (Gx.std() + 1e-8)
            else:
                adv = Gx
            dist = Categorical(logits=pi(Sx))
            loss = -(dist.log_prob(Ax) * adv).mean() - cfgv["ent"] * dist.entropy().mean()
            opt.zero_grad(); loss.backward()
            if cfgv["clip"]: nn.utils.clip_grad_norm_(pi.parameters(), cfgv["clip"])
            opt.step(); batch_S, batch_A, batch_G = [], [], []
        if (ep + 1) % a.val_every == 0 or ep + 1 == a.episodes:
            val = quick_val(greedy)
            if best > -1e17 and val < best - 0.5 * abs(best): collapses += 1          # "collapse" = val falls >50% below the best so far
            curve.append({"episode": ep + 1, "train_return": float(np.mean(recent[-50:])), "val_reward": val, "sec": time.time() - t0})
            print(f"[{tag}] ep {ep+1:5d} train(50) {np.mean(recent[-50:]):10.0f} val {val:10.0f} best {max(best, val):10.0f} collapses {collapses} {time.time()-t0:.0f}s", flush=True)
            if val > best: best = val; save(os.path.join(a.out, tag + "_best.pt"))
    save(os.path.join(a.out, tag + "_final.pt"))
    json.dump({"tag": tag, "args": vars(a), "best_val": best, "collapse_checks": collapses, "curve": curve}, open(os.path.join(a.out, tag + "_curve.json"), "w"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--variant", choices=["original", "lab", "extended", "extendedF"], default="lab"); p.add_argument("--train_seed", type=int, default=0)
    p.add_argument("--episodes", type=int, default=CFG["train_episodes"]); p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--lr", type=float, default=None, help="policy lr; default: original 1e-3, lab/extended 3e-3"); p.add_argument("--vlr", type=float, default=1e-3)
    p.add_argument("--entropy", type=float, default=0.01); p.add_argument("--K", type=int, default=4)
    p.add_argument("--features", action="store_true", help="add relative-moisture + driest-sector inputs (28-dim input)"); p.add_argument("--val_every", type=int, default=250); p.add_argument("--out", default="results/reinforce")
    train(p.parse_args())
