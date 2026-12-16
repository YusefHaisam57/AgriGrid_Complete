"""One command for the whole REINFORCE part:   python scripts/run_all.py [--jobs 2] [--episodes N]
  1) trains 4 variants (original, lab, extended, extendedF) x 5 seeds (skips runs whose *_final.pt already exists)   2) evaluates on validation   3) plots curves
  4) exports the 'extendedF' checkpoint of seed 0 for the website.
Quick smoke test (2 min):  python scripts/run_all.py --episodes 40 --seeds 0 --jobs 1"""
import argparse, os, subprocess, sys
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
p = argparse.ArgumentParser(); p.add_argument("--jobs", default="2"); p.add_argument("--seeds", nargs="+", default=["0", "1", "2", "3", "4"]); p.add_argument("--episodes")
a = p.parse_args()
def run(*c):
    if subprocess.run([sys.executable, *c]).returncode: sys.exit("failed: " + " ".join(c))
todo = [s for s in a.seeds if not all(os.path.exists(f"results/reinforce/reinforce_{v}_s{s}_final.pt") for v in ["original", "lab", "extended", "extendedF"])]
if todo: run("scripts/run_grid.py", "--algo", "reinforce", "--variants", "original", "lab", "extended", "extendedF", "--seeds", *todo, "--jobs", a.jobs, *(["--", "--episodes", a.episodes] if a.episodes else []))
run("scripts/eval_reinforce.py"); run("scripts/plot_curves.py")
run("scripts/export_to_web.py", "--ckpt", f"results/reinforce/reinforce_extendedF_s{a.seeds[0]}_best.pt")
print("\nDONE. Summary: results/summary_val_reinforce.md   Curves: results/reinforce_curves.png   Website weights: web/reinforce_policy.json")
