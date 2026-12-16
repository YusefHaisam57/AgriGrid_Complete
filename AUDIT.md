# AgriGrid integration and verification audit — December 11, 2026

## Scope

Reviewed and combined the supplied archives and loose files: `agrigrid_merged.zip`, `agrigrid_web_hagar.zip`, `hagar_q_deliverables (1).zip`, `Jana_Donya_DQN_Deliverable_2.zip`, `yousef_reinforce (2).zip`, `agents.json`, `results.json`, `MERGED.md`, and `export_site_json.py`.

All four ZIP archives passed their archive CRC check (`ZipFile.testzip()` returned no corrupt member). Loose website-export files were compared with the corresponding main-project copies; the overlapping `agents.json`, `results.json`, and `MERGED.md` files matched. Different pre-merge source versions were retained under `docs/source_versions/` rather than silently discarded. The original four-file Hagar web bundle is kept byte-for-byte under `docs/source_versions/hagar_web_original/`; differing historical DQN artifacts and the older REINFORCE validation JSONL/evaluator are also kept in dedicated history folders.

## Integration work performed

1. Preserved the shared FarmEnv v3 environment, configuration, pivot data, DQN code/checkpoints, REINFORCE code/checkpoints, analysis scripts, reports, and validation outputs.
2. Added Hagar's Q-learning / Double Q-learning implementation at `algos/q_learning/train_q.py`, following the delivered checkpoint format and supporting state designs A/B/C/M. Added Q-learning tests at `tests/test_q_learning.py`.
3. Preserved Hagar's Q-learning checkpoints, curves, visits, source validation JSONL, and selected Q policy documentation under `results/q_learning/` and `docs/q_learning/`.
4. Built one validation-only website dataset combining the main validation set with Q-only validation rows. Duplicate baseline rows were not appended; their metrics were compared against the main baseline rows over the 180 shared evaluation keys and matched exactly.
5. Reused Hagar's self-contained static web app and generated fresh website data from the delivered frozen checkpoints. Added support for the 28-input `extendedF` REINFORCE policy in the browser policy code and expanded the model labels to cover all merged variants.
6. Archived divergent team source files and older documentation under `docs/source_versions/`.
7. Preserved prior test-split artifacts separately and added guards to prevent further test evaluation.

## Test-split provenance (critical)

The supplied files show prior test-split evaluation on December 6, 2026:

| Algorithm / variant | Seed | Existing rows | Preserved file |
|---|---:|---:|---|
| REINFORCE `reinforce_extended` | 0 | 360 | `results/prior_test/reinforce/reinforce_extended_s0_existing_test.jsonl` |
| Q-learning `q_plain_A` | 5 seeds in source run | 1,800 | `results/prior_test/q_learning/q_plain_A_existing_test.jsonl` |
| Q-learning `q_plain_M_macro` | 5 seeds in source run | 1,800 | `results/prior_test/q_learning/q_plain_M_macro_existing_test.jsonl` |

The original access logs are retained beside the result files. These prior test results are not included in `web/results.json` or in the validation aggregation. No further test-split evaluation was run while preparing this merge. `results/prior_test/TEST_SPLIT_STATUS.md` records the restriction, and the test evaluation entry points refuse to run when that marker exists.

The earlier `MERGED.md` claim that the test split was untouched applied only to the earlier REINFORCE+DQN tree. It is not a valid statement about all supplied team artifacts after the separate Q-learning and REINFORCE archives are considered.

## Data and comparison caveats

- The shared environment is a simulation. Uploaded GeoJSON-derived plant-health classes are the real input; weather, ET0/evapotranspiration, soil moisture response, crop growth, solar/PV generation, tariffs/prices, and operational dynamics are simulated.
- REINFORCE `extendedF` consumes 28 inputs (20 raw observation values plus eight engineered moisture-relative features). The delivered DQN consumes the raw 20-value observation. Differences in scores therefore do not isolate algorithm choice alone.
- Hagar's Q-learning includes a compact 15-action macro design M and 27-action designs A/B/C. The website's selected Q policy is the explicitly documented 27-action design-A seed-2 checkpoint, not the stronger-on-mean macro variant, because the delivered browser demo is wired to the 27-action policy interface. The leaderboard still includes both.
- All website metrics are validation-only. The validation set was involved in checkpoint selection and model/design iteration, so the results are not an unbiased final generalization estimate.

## Checks performed in this workspace

- ZIP archive integrity and loose-file duplicate comparison.
- Validation JSONL split/row schema checks and 17-variant combined dashboard data generation.
- Q checkpoint dimensions, finite-value checks, and Q policy agent loading/action range tests (see `tests/test_q_learning.py`).
- Python source compilation (`compileall`) and JavaScript syntax checks.
- FarmEnv and Q-learning test functions passed under a minimal local Gymnasium API shim; all REINFORCE test functions passed across two invocations under that shim. This checks project logic but does not certify the real Gymnasium package integration.
- Python validation smoke evaluations completed for the selected Q, Dueling-DQN and REINFORCE extendedF agents (180 validation episodes each; no test data read).
- Python/JavaScript policy parity checked over 20 observations: Q states/actions exact, DQN greedy actions exact, and REINFORCE logits within 8.1e-7 maximum absolute difference.
- Local HTTP server returned 200 for all four website assets. The website booted in Chromium at desktop/mobile widths, rendered 17 result rows and 15 pivots, and passed controller selection, day-step, play/pause/reset and race interactions without JavaScript runtime errors.

### Environment limitation

The inspection container had Python 3.13 but did not have Gymnasium installed, and package installation could not reach the package index. The FarmEnv, Q-learning and REINFORCE test functions were therefore exercised with a minimal local shim for Gymnasium’s small API surface used by this project; this is not equivalent to installing Gymnasium. A real Gymnasium-backed run and a complete multi-thousand-episode training run were not certified in this container. The 180-episode validation smoke checks above ran against the unchanged FarmEnv logic with the temporary shim. Install from `requirements.txt` in a Python 3.11/3.12 virtual environment and run the commands in `README.md` to perform those checks on the target machine. A static/logic test harness is not a substitute for the real Gymnasium runtime.

## Final status

The project files are consolidated and the website bundle is generated from the selected checkpoints. The browser app has been exercised with the merged data. Python dependencies still need to be installed on the target system; the full real-environment test suite was not run in this container. No honest audit can guarantee that a complex research project is free of every possible defect, but the known integration and provenance issues above are documented rather than hidden.
