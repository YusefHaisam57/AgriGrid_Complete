"""
Unified evaluation harness. Everybody evaluates with THIS script so results are comparable.

  python eval.py --algo smart --split val
  python eval.py --algo q --ckpt results/q_learning/q_double_B_s0_best.npz --variant q_double_B --train_seed 0 --split val
  python eval.py --algo dqn --ckpt results/dqn/dqn_all_s0_best.pt --variant dqn_all --train_seed 0 --split val
  python eval.py --algo reinforce --ckpt results/reinforce/reinforce_lab_s0_best.pt --variant reinforce_lab --train_seed 0 --split val
  python eval.py ... --split test --final        # test pivots: ONLY after the checkpoint freeze (Wed 9/12); each use is logged

Appends one JSON line per episode to --out (default results/eval_<split>.jsonl) with the fields in env.common.RESULT_FIELDS.
"""
import argparse, json, os, sys, time, datetime
from env.farm_env import FarmEnv, ENV_VERSION
from env.baselines import BASELINES, compact_action
from env.common import eval_grid, run_episode, RESULT_FIELDS


def load_policy(algo, ckpt):
    if algo in BASELINES: return BASELINES[algo]
    if algo == "q":
        from algos.q_learning.train_q import QAgent; return QAgent(ckpt)
    if algo == "dqn":
        from algos.dqn.train_dqn import DQNAgent; return DQNAgent(ckpt)
    if algo == "reinforce":
        from algos.reinforce.train_reinforce import PolicyAgent; return PolicyAgent(ckpt)
    raise SystemExit(f"unknown algo {algo}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--algo", required=True, choices=list(BASELINES) + ["q", "dqn", "reinforce"])
    p.add_argument("--ckpt"); p.add_argument("--variant"); p.add_argument("--train_seed", type=int, default=-1)
    p.add_argument("--split", choices=["val", "test"], default="val"); p.add_argument("--final", action="store_true")
    p.add_argument("--out"); p.add_argument("--n_seeds", type=int, help="debug only: use fewer weather seeds")
    a = p.parse_args()
    if a.algo not in BASELINES and not a.ckpt: sys.exit("--ckpt is required for learned algorithms")
    if a.split == "test":
        if not a.final: sys.exit("REFUSED: the test split is reserved for a single frozen evaluation. Add --final only when the split is still unused.")
        if a.n_seeds: sys.exit("REFUSED: --n_seeds is for debugging on val only.")
        # This merged delivery includes documented prior test-split use by REINFORCE and Q-learning.
        # Keep the test set locked: another run would add leakage and cannot be called an independent test.
        if os.path.exists("results/prior_test/TEST_SPLIT_STATUS.md"):
            sys.exit("REFUSED: this repository records prior test-split access. Do not run another test evaluation; see results/prior_test/TEST_SPLIT_STATUS.md.")
        os.makedirs("results", exist_ok=True)
        open("results/test_access.log", "a", encoding="utf-8").write(f"{datetime.datetime.now().isoformat()} algo={a.algo} variant={a.variant} ckpt={a.ckpt} seed={a.train_seed}\n")
    policy = load_policy(a.algo, a.ckpt)
    act = policy if a.algo in BASELINES else (lambda o, env: policy.act(o))
    variant = a.variant or a.algo
    out = a.out or f"results/eval_{a.split}.jsonl"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    env, t0, n = FarmEnv(), time.time(), 0
    with open(out, "a") as f:
        for pivot, scen, wseed in eval_grid(a.split, a.n_seeds):
            m = run_episode(act, pivot, scen, wseed, env)
            row = {"algo": a.algo, "variant": variant, "train_seed": a.train_seed, "split": a.split, "scenario": scen, "pivot": pivot,
                   "weather_seed": wseed, **{k: round(m[k], 6) for k in ["reward", "cost", "grid_kwh", "pv_share", "wstress", "nstress", "wds", "water_m3", "viol", "yield_index"]}}
            assert list(row) == RESULT_FIELDS, list(row)
            f.write(json.dumps(row) + "\n"); n += 1
    print(f"[eval] {variant} seed={a.train_seed} {a.split}: {n} episodes -> {out}  ({time.time()-t0:.1f}s, env v{ENV_VERSION})")


if __name__ == "__main__":
    main()
