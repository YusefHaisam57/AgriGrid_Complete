"""Windows/Linux/Mac replacement for run_q.sh / run_dqn.sh / run_reinforce.sh. Runs a seeds x variants grid, N jobs in parallel.

  python scripts/run_grid.py --algo reinforce --variants original lab extended --seeds 0 1 2 3 4 --jobs 2     (Yousef)
  python scripts/run_grid.py --algo q --variants A B C --double both --seeds 0 1 2 3 4 --jobs 2                (Hagar; add --macro for the ablation)
  python scripts/run_grid.py --algo dqn --variants dqn double dueling --seeds 0 1 2 3 4 --jobs 2              (Jana)
  python scripts/run_grid.py --algo dqn --variants per all --seeds 0 1 2 3 4 --jobs 2                         (Donya)
Extra training flags can be appended after --, e.g.  ... -- --episodes 300      Logs go to results/logs/.
"""
import argparse, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
os.chdir(ROOT); os.makedirs("results/logs", exist_ok=True)
p = argparse.ArgumentParser()
p.add_argument("--algo", required=True, choices=["q", "dqn", "reinforce"]); p.add_argument("--variants", nargs="+", required=True)
p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4]); p.add_argument("--jobs", type=int, default=2)
p.add_argument("--double", choices=["no", "yes", "both"], default="both", help="q only"); p.add_argument("--macro", action="store_true", help="q only: also run the Q+macro ablation")
a, extra = p.parse_known_args()
if extra and extra[0] == "--": extra = extra[1:]
mod = {"q": "algos.q_learning.train_q", "dqn": "algos.dqn.train_dqn", "reinforce": "algos.reinforce.train_reinforce"}[a.algo]
jobs = []
for s in a.seeds:
    for v in a.variants:
        if a.algo == "q":
            for dbl in ({"no": [False], "yes": [True], "both": [False, True]}[a.double]):
                jobs.append((f"q_{'double' if dbl else 'plain'}_{v}_s{s}", ["--design", v, "--train_seed", str(s)] + (["--double"] if dbl else [])))
        else:
            jobs.append((f"{a.algo}_{v}_s{s}", ["--variant", v, "--train_seed", str(s)]))
    if a.algo == "q" and a.macro: jobs.append((f"q_macro_s{s}", ["--macro", "--train_seed", str(s)]))


def go(job):
    name, args = job
    with open(f"results/logs/{name}.log", "w") as log:
        r = subprocess.run([sys.executable, "-m", mod, *args, *extra], stdout=log, stderr=subprocess.STDOUT)
    print(("done  " if r.returncode == 0 else "FAILED"), name, flush=True)
    return r.returncode


print(f"{len(jobs)} runs, {a.jobs} in parallel -> results/logs/")
with ThreadPoolExecutor(a.jobs) as ex: codes = list(ex.map(go, jobs))
sys.exit(1 if any(codes) else 0)
