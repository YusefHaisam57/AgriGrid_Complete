"""
DQN (lecture 4) with optional Double DQN and Dueling network, written from scratch in PyTorch.
Variants: dqn | double | dueling
Example:  python -m algos.dqn.train_dqn --variant dueling --train_seed 0
"""
import argparse, json, os, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from env.farm_env import FarmEnv, OBS_DIM, N_ACTIONS
from env.common import CFG, TrainSampler, quick_val

VARIANTS = {
    "dqn": dict(double=False, dueling=False),
    "double": dict(double=True, dueling=False),
    "dueling": dict(double=False, dueling=True),
}
torch.set_num_threads(1)


class QNet(nn.Module):
    def __init__(self, dueling=False, h=128):
        super().__init__()
        self.dueling = dueling
        self.body = nn.Sequential(nn.Linear(OBS_DIM, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU())
        if dueling:
            self.v = nn.Linear(h, 1); self.adv = nn.Linear(h, N_ACTIONS)
        else:
            self.q = nn.Linear(h, N_ACTIONS)

    def forward(self, x):
        z = self.body(x)
        if self.dueling:
            adv = self.adv(z)
            return self.v(z) + adv - adv.mean(1, keepdim=True)
        return self.q(z)


class Replay:
    """Uniform experience replay buffer."""
    def __init__(self, cap):
        self.cap = cap
        self.s = np.zeros((cap, OBS_DIM), np.float32); self.s2 = np.zeros((cap, OBS_DIM), np.float32)
        self.a = np.zeros(cap, np.int64); self.r = np.zeros(cap, np.float32); self.d = np.zeros(cap, np.float32)
        self.n = 0; self.i = 0

    def add(self, s, a, r, s2, d):
        i = self.i
        self.s[i], self.a[i], self.r[i], self.s2[i], self.d[i] = s, a, r, s2, d
        self.i = (i + 1) % self.cap; self.n = min(self.n + 1, self.cap)

    def sample(self, bs, rng):
        return rng.integers(0, self.n, bs)


class DQNAgent:
    def __init__(self, path):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.net = QNet(dueling=ck["dueling"]); self.net.load_state_dict(ck["state"]); self.net.eval()

    def act(self, o):
        with torch.inference_mode():
            return int(self.net(torch.as_tensor(o, dtype=torch.float32).unsqueeze(0)).argmax(1))

    def __call__(self, o, env=None): return self.act(o)


def _sync_numpy_policy(net, dueling):
    """Extract weights as float32 NumPy arrays for fast single-observation greedy argmax."""
    sd = net.state_dict()
    w0 = sd["body.0.weight"].numpy().copy(); b0 = sd["body.0.bias"].numpy().copy()
    w1 = sd["body.2.weight"].numpy().copy(); b1 = sd["body.2.bias"].numpy().copy()
    if dueling:
        wa = sd["adv.weight"].numpy().copy(); ba = sd["adv.bias"].numpy().copy()
        return (w0, b0, w1, b1, wa, ba)
    wq = sd["q.weight"].numpy().copy(); bq = sd["q.bias"].numpy().copy()
    return (w0, b0, w1, b1, wq, bq)


def train(a):
    v = VARIANTS[a.variant]
    torch.manual_seed(a.train_seed); rng = np.random.default_rng(a.train_seed)
    net, tgt = QNet(v["dueling"]), QNet(v["dueling"]); tgt.load_state_dict(net.state_dict())
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    buf = Replay(a.buffer)
    tag = f"dqn_{a.variant}_s{a.train_seed}"; os.makedirs(a.out, exist_ok=True)
    sampler, env = TrainSampler(a.train_seed), FarmEnv()
    total = a.episodes * 720; eps_steps = int(a.eps_frac * total); step = 0
    best, curve, t0, recent = -1e18, [], time.time(), []
    np_weights = [_sync_numpy_policy(net, v["dueling"])]

    def greedy(o, e=None):
        w0, b0, w1, b1, w2, b2 = np_weights[0]
        x = np.asarray(o, dtype=np.float32)
        z = np.maximum(0.0, w0 @ x + b0)
        z = np.maximum(0.0, w1 @ z + b1)
        # Note: for dueling, V(z) is constant across actions so argmax(V + A - mean(A)) == argmax(A)
        return int(np.argmax(w2 @ z + b2))

    def save(path): torch.save({"state": net.state_dict(), "dueling": v["dueling"], "variant": a.variant}, path)

    for ep in range(a.episodes):
        pivot, scen, wseed = sampler.next()
        o, _ = env.reset(seed=wseed, options={"pivot": pivot, "scenario": scen}); done, ret = False, 0.0
        while not done:
            eps = max(a.eps_end, 1.0 - (1.0 - a.eps_end) * step / max(eps_steps, 1))
            act = int(rng.integers(N_ACTIONS)) if rng.random() < eps else greedy(o)
            o2, r, done, _, _ = env.step(act); ret += r
            buf.add(o, act, r / CFG["reward_scale"], o2, float(done)); o = o2; step += 1
            if buf.n >= a.warmup and step % a.update_every == 0:
                idx = buf.sample(a.batch, rng)
                s, ac, rr, s2, dd = (torch.from_numpy(x[idx]) for x in (buf.s, buf.a, buf.r, buf.s2, buf.d))
                with torch.no_grad():
                    if v["double"]:
                        nxt = tgt(s2).gather(1, net(s2).argmax(1, keepdim=True)).squeeze(1)
                    else:
                        nxt = tgt(s2).max(1).values
                    y = rr + a.gamma * (1 - dd) * nxt
                q = net(s).gather(1, ac.unsqueeze(1)).squeeze(1)
                loss = F.smooth_l1_loss(q, y)
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 10.0); opt.step()
                np_weights[0] = _sync_numpy_policy(net, v["dueling"])
            if step % a.target_every == 0: tgt.load_state_dict(net.state_dict())
        recent.append(ret)
        if (ep + 1) % a.val_every == 0 or ep + 1 == a.episodes:
            val = quick_val(greedy)
            curve.append({"episode": ep + 1, "train_return": float(np.mean(recent[-50:])), "val_reward": val, "eps": eps, "sec": time.time() - t0})
            print(f"[{tag}] ep {ep+1:5d} eps {eps:.2f} train(50) {np.mean(recent[-50:]):10.0f} val {val:10.0f} best {max(best, val):10.0f}  {time.time()-t0:.0f}s", flush=True)
            if val > best: best = val; save(os.path.join(a.out, tag + "_best.pt"))
    save(os.path.join(a.out, tag + "_final.pt"))
    with open(os.path.join(a.out, tag + "_curve.json"), "w") as f:
        json.dump({"tag": tag, "args": vars(a), "best_val": best, "curve": curve}, f)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--variant", choices=list(VARIANTS), default="dueling"); p.add_argument("--train_seed", type=int, default=0)
    p.add_argument("--episodes", type=int, default=CFG["train_episodes"]); p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--lr", type=float, default=3e-4); p.add_argument("--batch", type=int, default=64); p.add_argument("--buffer", type=int, default=100_000)
    p.add_argument("--target_every", type=int, default=500); p.add_argument("--update_every", type=int, default=4); p.add_argument("--warmup", type=int, default=5000)
    p.add_argument("--eps_end", type=float, default=0.005); p.add_argument("--eps_frac", type=float, default=0.6)
    p.add_argument("--val_every", type=int, default=250); p.add_argument("--out", default="results/dqn")
    train(p.parse_args())
