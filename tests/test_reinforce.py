"""REINFORCE tests.   Run:  python -m tests.test_reinforce     (every line must print OK)
They check the maths (returns-to-go, policy gradient direction), the checkpoint format that the evaluator / website rely on,
reproducibility, and that the three variants train end-to-end for a few episodes."""
import json, os, shutil, tempfile, types
import numpy as np, torch
from torch.distributions import Categorical
from env.farm_env import OBS_DIM, N_ACTIONS, FarmEnv
from env.common import run_episode
from algos.reinforce.train_reinforce import mlp, returns_to_go, PolicyAgent, train


def t_returns_to_go():
    g = returns_to_go([1.0, 1.0, 1.0], 0.5)
    assert np.allclose(g, [1.75, 1.5, 1.0]), g
    assert np.allclose(returns_to_go([-2.0], 0.99), [-2.0])
    g = returns_to_go(np.full(720, -1.0), 1.0); assert abs(g[0] + 720) < 1e-3 and abs(g[-1] + 1) < 1e-6


def t_policy_shapes():
    pi = mlp(N_ACTIONS); x = torch.zeros(5, OBS_DIM)
    assert pi(x).shape == (5, N_ACTIONS)
    assert [n for n, _ in pi.named_parameters()] == ["0.weight", "0.bias", "2.weight", "2.bias", "4.weight", "4.bias"]   # the website reads these names


def t_gradient_direction():
    """One REINFORCE step with a positive advantage on action a must raise pi(a|s); a negative one must lower it."""
    torch.manual_seed(0); pi = mlp(N_ACTIONS); opt = torch.optim.SGD(pi.parameters(), lr=0.05)
    s = torch.randn(1, OBS_DIM); a = torch.tensor([7])
    for adv, sign in [(1.0, +1), (-1.0, -1)]:
        before = Categorical(logits=pi(s)).log_prob(a).item()
        loss = -(Categorical(logits=pi(s)).log_prob(a) * adv).mean(); opt.zero_grad(); loss.backward(); opt.step()
        after = Categorical(logits=pi(s)).log_prob(a).item()
        assert sign * (after - before) > 0, (adv, before, after)


def t_learns_bandit():
    """Sanity: the same update rule solves a trivial 27-armed bandit (arm 3 pays +1, others 0) -> proves the gradient code works."""
    torch.manual_seed(1); pi = mlp(N_ACTIONS); opt = torch.optim.Adam(pi.parameters(), lr=3e-3); s = torch.zeros(64, OBS_DIM)
    for _ in range(300):
        d = Categorical(logits=pi(s)); a = d.sample(); r = (a == 3).float(); adv = r - r.mean()
        loss = -(d.log_prob(a) * adv).mean(); opt.zero_grad(); loss.backward(); opt.step()
    p = torch.softmax(pi(s[:1]), -1)[0, 3].item(); assert p > 0.8, p


def _args(**kw):
    d = dict(variant="lab", train_seed=0, episodes=4, gamma=0.99, lr=None, features=False, vlr=1e-3, entropy=0.01, K=2, val_every=2, out=None)
    d.update(kw); return types.SimpleNamespace(**d)


def t_train_all_variants_and_checkpoint():
    out = tempfile.mkdtemp()
    try:
        for v in ["original", "lab", "extended"]:
            train(_args(variant=v, out=out))
            tag = f"reinforce_{v}_s0"
            for suf in ["_best.pt", "_final.pt", "_curve.json"]: assert os.path.exists(os.path.join(out, tag + suf)), (v, suf)
            c = json.load(open(os.path.join(out, tag + "_curve.json"))); assert len(c["curve"]) == 2 and np.isfinite(c["best_val"])
            ag = PolicyAgent(os.path.join(out, tag + "_best.pt"))
            a = ag.act(np.zeros(OBS_DIM)); assert 0 <= a < N_ACTIONS
    finally: shutil.rmtree(out)


def t_agent_reproducible():
    out = tempfile.mkdtemp()
    try:
        train(_args(out=out, episodes=2, val_every=2)); ck = os.path.join(out, "reinforce_lab_s0_best.pt")
        r1 = run_episode(lambda o, e, ag=PolicyAgent(ck): ag.act(o), "Pivot_08", "normal", 700)["reward"]
        r2 = run_episode(lambda o, e, ag=PolicyAgent(ck): ag.act(o), "Pivot_08", "normal", 700)["reward"]
        assert r1 == r2
    finally: shutil.rmtree(out)


def t_training_seed_reproducible():
    o1, o2 = tempfile.mkdtemp(), tempfile.mkdtemp()
    try:
        train(_args(out=o1, variant="extended")); train(_args(out=o2, variant="extended"))
        a = torch.load(os.path.join(o1, "reinforce_extended_s0_final.pt"), weights_only=False)["policy"]
        b = torch.load(os.path.join(o2, "reinforce_extended_s0_final.pt"), weights_only=False)["policy"]
        assert all(torch.equal(a[k], b[k]) for k in a)
    finally: shutil.rmtree(o1); shutil.rmtree(o2)


def t_lr_plumbing():
    """--lr must reach every variant: default == the documented per-variant lr, and an explicit value changes the result."""
    outs = [tempfile.mkdtemp() for _ in range(3)]
    try:
        train(_args(variant="original", out=outs[0], lr=None)); train(_args(variant="original", out=outs[1], lr=1e-3)); train(_args(variant="original", out=outs[2], lr=3e-2))
        w = [torch.load(os.path.join(o, "reinforce_original_s0_final.pt"), weights_only=False)["policy"] for o in outs]
        assert all(torch.equal(w[0][k], w[1][k]) for k in w[0]), "default must equal 1e-3 for original"
        assert not all(torch.equal(w[0][k], w[2][k]) for k in w[0]), "--lr was ignored"
    finally:
        for o in outs: shutil.rmtree(o)


def t_features_variant():
    out = tempfile.mkdtemp()
    try:
        train(_args(variant="extended", out=out, features=True))
        ck = os.path.join(out, "reinforce_extendedF_s0_best.pt"); assert os.path.exists(ck)
        ag = PolicyAgent(ck); assert ag.features and 0 <= ag.act(np.zeros(OBS_DIM)) < N_ACTIONS
        from algos.reinforce.train_reinforce import feats
        o = np.zeros(OBS_DIM); o[3:7] = [0.9, 0.3, 0.8, 0.7]; f = feats(o, True)
        assert f.shape == (28,) and np.allclose(f[20:24], [0.6, 0.0, 0.5, 0.4]) and np.allclose(f[24:], [0, 1, 0, 0])
    finally: shutil.rmtree(out)


def t_extendedF_alias():
    out = tempfile.mkdtemp()
    try:
        train(_args(variant="extendedF", out=out)); assert os.path.exists(os.path.join(out, "reinforce_extendedF_s0_best.pt"))
        assert PolicyAgent(os.path.join(out, "reinforce_extendedF_s0_best.pt")).features
    finally: shutil.rmtree(out)


def t_real_checkpoints_if_present():
    import glob
    fs = glob.glob("results/reinforce/*_best.pt")
    for f in fs[:3]:
        ag = PolicyAgent(f); m = run_episode(lambda o, e: ag.act(o), "Pivot_08", "normal", 700)
        assert m["reward"] < 0 and np.isfinite(m["reward"])


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("t_"): f(); print("OK  ", n)
    print("all REINFORCE tests passed")
