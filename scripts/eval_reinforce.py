"""Evaluate every REINFORCE checkpoint (results/reinforce/*_best.pt) + the 4 baselines on the VALIDATION split and write the summary.
    python scripts/eval_reinforce.py            ->  results/eval_val_reinforce.jsonl  +  results/summary_val_reinforce.md
Same harness (eval.py) as the other algorithms, so the numbers can be merged with Hagar's / Jana's / Donya's files for the final comparison."""
import glob, os, subprocess, sys
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
OUT = "results/eval_val_reinforce.jsonl"
if os.path.exists(OUT): os.remove(OUT)
def run(*a):
    if subprocess.run([sys.executable, *a]).returncode: sys.exit("failed: " + " ".join(a))
for b in ["fixed", "threshold", "smart", "random"]: run("eval.py", "--algo", b, "--split", "val", "--out", OUT)
for f in sorted(glob.glob("results/reinforce/*_best.pt")):
    tag = os.path.basename(f)[:-len("_best.pt")]; variant, seed = tag.rsplit("_s", 1)
    run("eval.py", "--algo", "reinforce", "--ckpt", f, "--variant", variant, "--train_seed", seed, "--split", "val", "--out", OUT)
run("analyze.py", OUT, "--ref", "smart", "--out", "results/summary_val_reinforce.md")
