"""ONE-TIME frozen TEST evaluation of the whole team (run after the checkpoint freeze).
  python scripts/run_final_test.py --confirm-frozen [--reinforce-variant extendedF] [--dqn-variant dueling] [--q-variant q_double_B]
Runs: 4 baselines + DQN (5 seeds) + REINFORCE (5 seeds) [+ Q-learning if its checkpoints exist] on pivots 06/09/21
-> results/eval_test_all.jsonl, then results/summary_test_all.md and results/report_assets_test_all/ (figures+tables).
Every eval.py call is logged to results/test_access.log. Do NOT run it before the freeze; do NOT re-run to 'improve' numbers."""
import argparse, glob, os, subprocess, sys
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
p = argparse.ArgumentParser()
p.add_argument("--confirm-frozen", action="store_true"); p.add_argument("--reinforce-variant", default="extendedF")
p.add_argument("--dqn-variant", default="dueling"); p.add_argument("--q-variant", default=None)
a = p.parse_args()
if not a.confirm_frozen: sys.exit("REFUSED: add --confirm-frozen only when all checkpoints are frozen and the test split has never been used.")
if os.path.exists("results/prior_test/TEST_SPLIT_STATUS.md"):
    sys.exit("REFUSED: this delivery records earlier test-split access by REINFORCE and Q-learning. Do not rerun the held-out test; see results/prior_test/TEST_SPLIT_STATUS.md.")
OUT = "results/eval_test_all.jsonl"
if os.path.exists(OUT): sys.exit(f"REFUSED: {OUT} already exists - the test was already run. Keep it; do not overwrite.")
def run(*x):
    if subprocess.run([sys.executable, *x]).returncode: sys.exit("failed: " + " ".join(x))
for b in ["fixed", "threshold", "smart", "random"]: run("eval.py", "--algo", b, "--split", "test", "--final", "--out", OUT)
for s in range(5):
    run("eval.py", "--algo", "dqn", "--ckpt", f"results/dqn/dqn_{a.dqn_variant}_s{s}_best.pt", "--variant", f"dqn_{a.dqn_variant}", "--train_seed", str(s), "--split", "test", "--final", "--out", OUT)
    run("eval.py", "--algo", "reinforce", "--ckpt", f"results/reinforce/reinforce_{a.reinforce_variant}_s{s}_best.pt", "--variant", f"reinforce_{a.reinforce_variant}", "--train_seed", str(s), "--split", "test", "--final", "--out", OUT)
if a.q_variant:
    for f in sorted(glob.glob(f"results/q_learning/{a.q_variant}_s*_best.npz")):
        s = f.rsplit("_s", 1)[1].split("_")[0]
        run("eval.py", "--algo", "q", "--ckpt", f, "--variant", a.q_variant, "--train_seed", s, "--split", "test", "--final", "--out", OUT)
run("analyze.py", OUT, "--ref", "smart", "--out", "results/summary_test_all.md")
run("scripts/report_stats_and_plots.py", OUT, "--curves_root", "results", "--out_dir", "results/report_assets_test_all")
