"""
Q-learning (lecture 3/4) on the shared FarmEnv, full 27 actions.
Owner: Hagar.

Designs (state discretisation of the 20-number observation):
  A = 2,560 states (~2k): power regime, tank pressure, driest sector/moisture, multi-dry flag, N need.
  B = 9,600 states (~10k): finer moisture bins (5), 3-level dry count, and electricity tariff level.
  C = 38,400 states (~40-50k): + which specific sector has the lowest chlorophyll.
  --macro uses the 15 macro actions on the 1,920-state compact view "M" (Q+macro ablation).
"""
import argparse, json, os, time
import numpy as np
from env.farm_env import FarmEnv
from env.baselines import hour_from_obs, compact_state, compact_action, N_CSTATES, N_CACTIONS
from env.common import CFG, TrainSampler, quick_val

N_ACT = 27


def _power(o):
    h = hour_from_obs(o)
    pv = o[16]
    if 18 <= h < 22:
        return 4
    if h >= 22 or h < 6:
        return 0
    if pv > 0.60:
        return 3
    if pv > 0.35:
        return 2
    return 1


def _dry(o, bins=4):
    th = o[3:7]
    z = min(range(4), key=lambda k: th[k])
    d = th[z]
    if bins == 4:
        b = 0 if d < .45 else 1 if d < .55 else 2 if d < .65 else 3
    else:
        b = 0 if d < .35 else 1 if d < .45 else 2 if d < .55 else 3 if d < .65 else 4
    return z, b


def _tank(o):
    return 0 if o[2] < .22 else 1 if o[2] < .45 else 2 if o[2] < .85 else 3


def state_M(o):
    return compact_state(o)


def state_A(o):
    """2,560 states (~2k)."""
    z, db = _dry(o, 4)
    ci = o[11:15]
    cnt2 = int(sum(1 for x in o[3:7] if x < 0.55) >= 2)
    s = _power(o)
    for n, v in ((4, _tank(o)), (4, z), (4, db), (2, cnt2), (2, int(ci[z] < .55)), (2, int(min(ci) < .45))):
        s = s * n + v
    return s


def state_B(o):
    """9,600 states (~10k)."""
    z, db = _dry(o, 5)
    ci = o[11:15]
    cnt = min(sum(1 for x in o[3:7] if x < 0.55), 2)
    s = _power(o)
    for n, v in ((4, _tank(o)), (4, z), (5, db), (3, cnt), (2, int(ci[z] < .55)), (2, int(min(ci) < .45)), (2, int(o[17] > .75))):
        s = s * n + v
    return s


def state_C(o):
    """38,400 states (~40-50k)."""
    zc = min(range(4), key=lambda k: o[11 + k])
    return state_B(o) * 4 + zc


DESIGNS = {
    "M": (state_M, 1920),
    "A": (state_A, 5 * 4 * 4 * 4 * 2 * 2 * 2),
    "B": (state_B, 5 * 4 * 4 * 5 * 3 * 2 * 2 * 2),
    "C": (state_C, 5 * 4 * 4 * 5 * 3 * 2 * 2 * 2 * 4),
}


class QAgent:
    """Greedy agent loaded from a checkpoint (.npz). act(obs) -> action."""
    def __init__(self, path):
        z = np.load(path, allow_pickle=False)
        self.Q = z["Q"]
        self.design = str(z["design"])
        self.macro = bool(z["macro"])
        self.sfn = DESIGNS[self.design][0]

    def act(self, o):
        a = int(np.argmax(self.Q[self.sfn(o)]))
        return compact_action(a, o) if self.macro else a

    def __call__(self, o, env=None):
        return self.act(o)


def train(a):
    if a.macro:
        a.design = "M"
    sfn, n_states = DESIGNS[a.design]
    n_act = N_CACTIONS if a.macro else N_ACT
    rng = np.random.default_rng(a.train_seed)
    Q1 = np.full((n_states, n_act), a.q_init, dtype=np.float64)
    Q2 = np.full((n_states, n_act), a.q_init, dtype=np.float64) if a.double else None
    visits = np.zeros((n_states, n_act), dtype=np.int32)
    mode = "double" if a.double else "plain"
    suf = "_macro" if a.macro else ""
    tag = f"q_{mode}_{a.design}{suf}_s{a.train_seed}"
    os.makedirs(a.out, exist_ok=True)
    sampler, env = TrainSampler(a.train_seed), FarmEnv()
    best, curve, t0 = -1e18, [], time.time()
    eps_end_ep = int(a.eps_frac * a.episodes)

    def to_env_action(c, o):
        return compact_action(c, o) if a.macro else c

    def greedy(o, env_=None):
        s = sfn(o)
        q = Q1[s] + Q2[s] if a.double else Q1[s]
        return to_env_action(int(np.argmax(q)), o)

    for ep in range(a.episodes):
        eps = max(a.eps_end, 1.0 - (1.0 - a.eps_end) * ep / max(eps_end_ep, 1))
        alpha = a.alpha0 * (a.alpha1 / a.alpha0) ** (ep / max(a.episodes - 1, 1))
        pivot, scen, wseed = sampler.next()
        o, _ = env.reset(seed=wseed, options={"pivot": pivot, "scenario": scen})
        s = sfn(o)
        done, ret = False, 0.0
        while not done:
            if rng.random() < eps:
                c = int(rng.integers(n_act))
            else:
                q = Q1[s] + Q2[s] if a.double else Q1[s]
                c = int(rng.choice(np.flatnonzero(q == q.max())))
            o2, r, done, _, _ = env.step(to_env_action(c, o))
            s2 = sfn(o2)
            rs = r / CFG["reward_scale"]
            ret += r
            visits[s, c] += 1
            if a.double:
                if rng.random() < 0.5:
                    a2 = int(np.argmax(Q1[s2]))
                    tgt = rs + (0.0 if done else a.gamma * Q2[s2, a2])
                    Q1[s, c] += alpha * (tgt - Q1[s, c])
                else:
                    a2 = int(np.argmax(Q2[s2]))
                    tgt = rs + (0.0 if done else a.gamma * Q1[s2, a2])
                    Q2[s, c] += alpha * (tgt - Q2[s, c])
            else:
                tgt = rs + (0.0 if done else a.gamma * Q1[s2].max())
                Q1[s, c] += alpha * (tgt - Q1[s, c])
            o, s = o2, s2
        if (ep + 1) % a.val_every == 0 or ep + 1 == a.episodes:
            v = quick_val(greedy)
            curve.append({"episode": ep + 1, "train_return": ret, "val_reward": v, "eps": eps, "alpha": alpha, "sec": time.time() - t0})
            print(f"[{tag}] ep {ep+1:5d} eps {eps:.2f} alpha {alpha:.3f} val {v:10.0f} best {max(best, v):10.0f} visited {int((visits.sum(1) > 0).sum())}/{n_states}  {time.time()-t0:.0f}s", flush=True)
            if v > best:
                best = v
                Q_save = Q1 + Q2 if a.double else Q1
                np.savez(os.path.join(a.out, tag + "_best.npz"), Q=Q_save, design=a.design, macro=a.macro)
                np.save(os.path.join(a.out, tag + "_best_Q.npy"), Q_save)
    Q_final = Q1 + Q2 if a.double else Q1
    np.savez(os.path.join(a.out, tag + "_final.npz"), Q=Q_final, design=a.design, macro=a.macro)
    np.save(os.path.join(a.out, tag + "_final_Q.npy"), Q_final)
    np.save(os.path.join(a.out, tag + "_visits.npy"), visits)
    with open(os.path.join(a.out, tag + "_curve.json"), "w", encoding="utf-8") as f:
        json.dump({"tag": tag, "args": vars(a), "best_val": best, "curve": curve}, f)
    return tag


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--design", choices=["A", "B", "C", "M"], default="B")
    p.add_argument("--double", action="store_true")
    p.add_argument("--macro", action="store_true")
    p.add_argument("--train_seed", type=int, default=0)
    p.add_argument("--episodes", type=int, default=CFG["train_episodes"])
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--alpha0", type=float, default=0.3)
    p.add_argument("--alpha1", type=float, default=0.02)
    p.add_argument("--eps_end", type=float, default=0.05)
    p.add_argument("--eps_frac", type=float, default=0.6)
    p.add_argument("--q_init", type=float, default=-40.0)
    p.add_argument("--val_every", type=int, default=250)
    p.add_argument("--out", default="results/q_learning")
    train(p.parse_args())
