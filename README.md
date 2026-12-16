# AgriGrid — Complete merged project

This is the consolidated project containing the shared FarmEnv v3 environment, baseline controllers, REINFORCE, DQN, Q-learning, the common evaluation/reporting tools, and a standalone browser dashboard.

> **Important:** use the instructions in this README and the current `MERGED.md` / `AUDIT.md`. Older team READMEs and merge notes are retained under `docs/source_versions/` for provenance; they describe earlier, incomplete states of the project.

## 1. What is included

- `env/`, `configs/`, `data/`: shared FarmEnv v3, controller baselines, configuration and pivot-zone data.
- `algos/reinforce/`: REINFORCE (`original`, `lab`, `extended`, and `extendedF`).
- `algos/dqn/`: DQN variants and training implementation.
- `algos/q_learning/`: integrated tabular Q-learning / Double Q-learning implementation, using Hagar's delivered state designs A/B/C/M.
- `eval.py`, `analyze.py`, `scripts/`: the shared evaluation pipeline, report generation and the website-data builder.
- `results/`: validation episodes, checkpoints, curves, reports, and archived prior test-split files/logs.
- `web/`: the complete static website (`index.html`) and the generated model/results/pivot JSON assets.

The dashboard uses three frozen example agents: Q-learning `q_plain_A` seed 2, Dueling-DQN seed 3, and REINFORCE `extendedF` seed 0. Its results table contains 17 controller variants and validation data only.

## 2. Requirements

Use **Python 3.11 or 3.12** (recommended) and Node.js is not required to run the website. Python packages are listed in `requirements.txt`:

- NumPy
- Gymnasium
- PyTorch
- pandas
- tabulate
- Shapely
- matplotlib

The browser dashboard is static and only needs a local HTTP server. It does not need a running Flask/API backend.

## 3. Install on Windows (PowerShell)

Open PowerShell in the `AgriGrid_Complete` project folder:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If Python 3.11 is not installed, install Python 3.11 or 3.12 and repeat the commands. On macOS/Linux, create and activate the virtual environment with `python3.11 -m venv .venv` and `source .venv/bin/activate`.

## 4. Verify the Python project

Run from the project root after installing requirements:

```powershell
python -m tests.test_env
python -m tests.test_reinforce
python -m tests.test_q_learning
python -m compileall -q algos env scripts tests analysis eval.py analyze.py
```

The tests cover the shared environment, REINFORCE, and Q-learning checkpoints. The DQN implementation and checkpoints are included; the DQN training/evaluation commands are shown below. The test suite does not run a full multi-thousand-episode training job.

## 5. Run the website

From the project root, start a static server:

```powershell
python -m http.server 8000 --directory web
```

Then open this address in your browser:

**http://127.0.0.1:8000**

Keep the terminal open while using the site. Press `Ctrl+C` to stop the server. Do not double-click `index.html`; a local HTTP server is used so the browser can load `agents.json`, `results.json`, and `pivots.json` correctly.

The website includes the dashboard, controller selection, pivot selection, one-day simulation, play/pause/reset, and controller race view. It works independently of the Python training environment once the static server is running.

## 6. Rebuild the website data (optional)

After changing checkpoints or validation results, regenerate the browser data from the frozen validation artifacts:

```powershell
python scripts/build_site_bundle.py
```

This exports `web/agents.json` and `web/results.json`. It validates the expected architectures, dimensions, controller variants, and validation split. It does not read test-split files. The website's pivot definitions are in `web/pivots.json`.

## 7. Evaluate or train controllers (validation only)

Examples (run from the project root):

```powershell
# Evaluate the frozen Dueling-DQN checkpoint on validation
python eval.py --algo dqn --ckpt results/dqn/dqn_dueling_s3_best.pt --variant dqn_dueling --train_seed 3 --split val --out results/tmp_dqn_val.jsonl

# Evaluate the frozen REINFORCE extendedF checkpoint on validation
python eval.py --algo reinforce --ckpt results/reinforce/reinforce_extendedF_s0_best.pt --variant reinforce_extendedF --train_seed 0 --split val --out results/tmp_reinforce_val.jsonl

# Evaluate the delivered Q-learning policy on validation
python eval.py --algo q --ckpt results/q_learning/q_plain_A_s2_best.npz --variant q_plain_A --train_seed 2 --split val --out results/tmp_q_val.jsonl

# Retrain one controller (writes new artifacts; use a new output folder for experiments)
python -m algos.q_learning.train_q --design A --train_seed 0 --out results/experiments/q_learning
python -m algos.dqn.train_dqn --variant dueling --train_seed 0 --out results/experiments/dqn
python -m algos.reinforce.train_reinforce --variant extendedF --train_seed 0 --out results/experiments/reinforce
```

Do not overwrite the delivered checkpoints or the consolidated validation data when experimenting. Use a separate `--out` folder and a distinct JSONL output path.

## 8. Test-split status — read before running any evaluation

**The held-out test split has already been accessed in the supplied team artifacts.** Existing REINFORCE and Q-learning test files and access logs are preserved under `results/prior_test/`. Therefore, test results must not be described as untouched or as an independent final comparison. This delivery excludes all prior test rows from the website dashboard and locks additional test evaluations in `eval.py` and `scripts/run_final_test.py`.

Do **not** run `eval.py --split test`, and do **not** run `scripts/run_final_test.py`. The repository intentionally refuses another test run. See `results/prior_test/TEST_SPLIT_STATUS.md` and `AUDIT.md` for the provenance and details.

## 9. Scientific/data limitation

The environment uses the uploaded GeoJSON's initial plant-health classes as real input. Weather, evapotranspiration/growth dynamics, soil response, solar/PV generation, electricity prices, and related operating dynamics are simulated by FarmEnv v3. Results therefore describe performance in the documented simulation, not field-validated savings. See `results/data_driven_report.md` and `AUDIT.md`.
