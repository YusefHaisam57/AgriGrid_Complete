# AgriGrid - merged project (REINFORCE + DQN)  | merged Dec 11
One tree, one env (v3, fingerprint verified identical to the DQN team's), one eval harness (`eval.py`).

| Part | Owner | Where | Status |
|---|---|---|---|
| env v3 + baselines + eval harness | shared | `env/`, `eval.py`, `configs/`, `data/` | frozen (`ENV_FINGERPRINT.txt` OK) |
| REINFORCE (4 variants x 5 seeds) | Yousef | `algos/reinforce/`, `results/reinforce/` | val done |
| DQN (5 variants x 5 seeds) + sweeps + stats + report/slides | Jana, Donya | `algos/dqn/`, `results/dqn*/`, `scripts/report_stats_and_plots.py`, `docs/` | val done |
| Q-learning | Hagar | `algos/q_learning/` (slot exists in `eval.py`) | NOT in this merge - not delivered yet |

## Verified at merge time
- DQN checkpoint `dqn_dueling_s3_best.pt` re-evaluated inside this tree on val: 180 episodes, max |reward diff| vs Jana/Donya's file = 0.0 (bit-exact). Baselines (fixed/threshold/smart/random) identical in both teams' files (diff 0.0).
- `tests/test_env.py`, `tests/test_reinforce.py` pass (`python -m tests.test_env`, `python -m tests.test_reinforce`); JS parity OK; DQN training smoke run OK.
- `results/site/results.json` + `agents.json` are byte-identical to the files you sent (DQN-only website data; NOT regenerated with REINFORCE).
- Test split untouched: no `results/test_access.log`.

## Unified validation results (pivots 08/10/19, 180 episodes per model-seed, mean of 5 seeds)
Files: `results/eval_val_all.jsonl`, `results/summary_val_all.md`, `results/report_assets_val_all/` (6 figures + CSV tables incl. learning curves of all algos).
| model | reward | vs smart (95% CI) |
|---|---|---|
| reinforce_extendedF | -11,743 | +2,255 [+1,180,+3,315] better |
| smart (baseline) | -13,998 | - |
| threshold | -18,225 | worse |
| reinforce_extended | -19,627 | worse |
| reinforce_lab / original | -22,644 / -22,965 | worse |
| dqn_dueling / dqn / double / all / per | -24,300 / -24,455 / -24,878 / -25,935 / -26,074 | worse (all) |
| fixed / random | -129,257 / -193,696 | |
Criterion 1 (beat fixed AND threshold in >=4/6 scenarios): extendedF PASS 6/6; all DQN variants FAIL (0-1/6); other REINFORCE variants FAIL.
DQN: lowest cost/grid kWh (best PV share) but highest N-stress (2.7-3.0 vs 0.6-0.9) - it under-fertilises, which the reward penalises.

## Read before comparing (honest caveats)
1. Fairness: `extendedF` has 8 engineered inputs (moisture relative to driest sector); DQN uses the raw 20 inputs. The gap is partly features, not only the algorithm. Either give DQN the same features or report REINFORCE with and without (`reinforce_extended` = same method, raw inputs).
2. All numbers are VALIDATION (used for checkpoint selection; extendedF features were designed after looking at val behaviour). Only the test run is unbiased.
3. Real data = initial plant-health classes only; weather/solar/price/soil/growth are simulated (see `results/data_driven_report.md`).
4. DQN's own sweeps/ablations are in `results/dqn_sweep/`; the freeze choice `dqn_dueling` is in `results/dqn/FREEZE_MANIFEST.json`.

## Final test (once, after the freeze)
`python scripts/run_final_test.py --confirm-frozen --reinforce-variant extendedF --dqn-variant dueling [--q-variant NAME]`
It refuses without the flag and refuses to overwrite an existing `results/eval_test_all.jsonl`. DQN-only alternatives: `scripts/run_dqn_test.sh|.ps1`.

## Run everything (from this folder)
```
pip install -r requirements.txt
python eval.py --algo dqn --ckpt results/dqn/dqn_dueling_s3_best.pt --variant dqn_dueling --train_seed 3 --split val --out results/tmp.jsonl
python eval.py --algo reinforce --ckpt results/reinforce/reinforce_extendedF_s0_best.pt --variant reinforce_extendedF --train_seed 0 --split val --out results/tmp.jsonl
python analyze.py results/eval_val_all.jsonl --out results/summary_val_all.md
python scripts/report_stats_and_plots.py results/eval_val_all.jsonl --curves_root results --out_dir results/report_assets_val_all
python -m algos.dqn.train_dqn --variant dueling --train_seed 0        # retrain DQN
python -m algos.reinforce.train_reinforce --variant extendedF --train_seed 0  # retrain REINFORCE
```
