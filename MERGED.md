# AgriGrid — unified merge record (December 11, 2026)

This delivery consolidates the common FarmEnv v3, REINFORCE, DQN, Q-learning, validation results, reports, and a standalone interactive website. It supersedes the earlier two-algorithm note preserved at `docs/source_versions/project_history/MERGED_2026-12-11_before_q_integration.md`.

## Component integration

| Component | Included source | Integration status |
|---|---|---|
| Shared FarmEnv v3, baselines, configs, pivot data | Main merged package | Kept as the common frozen environment; fingerprint files are included |
| REINFORCE | Main package + Yousef deliverables | Original variants and `extendedF` checkpoints/results included |
| DQN | Main package + Jana/Donya deliverables | Five variants, checkpoints, sweeps, reports and validation data included |
| Q-learning / Double Q-learning | Hagar deliverables | Trainer integrated at `algos/q_learning/train_q.py`; state designs A/B/C/M and delivered checkpoints retained |
| Website | Hagar static website + current checkpoints/results | `web/index.html` plus generated `agents.json`, `results.json`, and `pivots.json` |
| Evaluation and reports | Main merged project | Common `eval.py`; `analyze.py`; report/statistics scripts |

## Delivered website agents

- Q-learning: `q_plain_A`, seed 2, design A, 2,560 states × 27 actions.
- DQN: `dqn_dueling`, seed 3, 20 inputs and dueling output head.
- REINFORCE: `reinforce_extendedF`, seed 0, engineered 28-input policy.

The website's validation results combine the common main validation data with Hagar's Q-only validation rows. The baseline rows in Hagar's source validation file were checked against the main validation file across all 180 evaluation keys; baseline metrics matched exactly, so they are not double-counted. The dashboard contains 17 controller variants and 12,420 validation episode rows (before aggregation).

## Validation snapshot

Mean cumulative reward (higher is better), across the supplied validation design:

| Controller | Mean reward | Seeds |
|---|---:|---:|
| `reinforce_extendedF` | -11,743 | 5 |
| `smart` baseline | -13,998 | 1 |
| `threshold` baseline | -18,225 | 1 |
| `reinforce_extended` | -19,627 | 5 |
| `q_plain_M_macro` | -20,176 | 5 |
| `reinforce_lab` | -22,644 | 5 |
| `reinforce_original` | -22,965 | 5 |
| `dqn_dueling` | -24,300 | 5 |

These are validation results, not a clean held-out test comparison. The full 17-controller table is in `web/results.json`; source validation summaries are retained under `results/` and `docs/`.

## Important test-split correction

The early two-algorithm merge note claimed the test split was untouched. That statement was true only for the contents of that specific merge. The other supplied team archives include prior test-split use:

- REINFORCE `reinforce_extended`, seed 0: 360 prior test episodes.
- Q-learning `q_plain_A`: 1,800 prior test episodes.
- Q-learning `q_plain_M_macro`: 1,800 prior test episodes.

The associated access logs and JSONL rows are preserved under `results/prior_test/`. No new test run was performed during this merge. The new `eval.py` and `scripts/run_final_test.py` guards refuse further test-split evaluation. See `results/prior_test/TEST_SPLIT_STATUS.md`.

## Data caveats

The input GeoJSON contributes initial plant-health classes. Weather, water/soil dynamics, crop growth, solar/PV output, and energy-price conditions are simulated. `extendedF` has eight engineered moisture-relative inputs while the delivered DQN observes the raw 20-dimensional environment observation; their rewards should not be read as a pure algorithm-only comparison.

## Reproducible startup

Use the current root `README.md` for venv setup, package installation, tests, training/evaluation examples, and website startup. To serve the website from the project root:

```bash
python -m http.server 8000 --directory web
```

Open `http://127.0.0.1:8000`.
