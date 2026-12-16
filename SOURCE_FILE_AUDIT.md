# Supplied file/archive audit

| Supplied item | Role in final project | Notes |
|---|---|---|
| `agrigrid_merged.zip` | Base shared project | Common environment, REINFORCE, DQN, reports and evaluation pipeline |
| `Jana_Donya_DQN_Deliverable_2.zip` | DQN source/report comparison | Existing source overlap retained; differing deliverable/report files archived under `docs/source_versions/dqn_pre_merge/` |
| `yousef_reinforce (2).zip` | REINFORCE source and prior evaluation artifacts | Distinct older source versions (including `eval.py`) retained under `docs/source_versions/reinforce_pre_merge/`; older validation JSONL retained under `results/history_reinforce/`; existing test result/log preserved under `results/prior_test/reinforce/` |
| `hagar_q_deliverables (1).zip` | Q-learning source, checkpoints, curves, validation and prior test outputs | Q trainer integrated; Q artifacts kept under `results/q_learning/`; older differing DQN seed-0 artifacts kept under `results/history_q_learning/dqn/`; prior test files/logs kept under `results/prior_test/q_learning/` |
| `agrigrid_web_hagar.zip` | Static browser dashboard | Original four-file website bundle preserved byte-for-byte in `docs/source_versions/hagar_web_original/`; active `web/` data regenerated from selected project checkpoints and unified validation rows |
| `agents.json`, `results.json` | Website data snapshots | Exact copies of the corresponding base merged project files; the dashboard's final JSON is newly rebuilt and differs intentionally |
| `MERGED.md` | Earlier merge note | Archived under `docs/source_versions/project_history/`; replaced by this project's current root `MERGED.md` |
| `export_site_json.py` | Earlier DQN export utility | Preserved in the project; current three-agent site generation is `scripts/build_site_bundle.py` |

The source archives were unpacked and integrity-checked. Files with differing content were retained as historical source copies instead of being overwritten silently. The `docs/source_versions/` tree exists for traceability; it is not the active runtime package.

The six changed files relative to the original `agrigrid_merged.zip` base are intentional: the root README, merge note and audit were replaced with current consolidated documentation; `eval.py` and `scripts/run_final_test.py` were guarded to prevent reuse of the already-accessed test split; and `web/agents.js` was updated for the selected Q-learning design and `extendedF` feature vector. The original versions are retained where they differed (`README_before_unified_merge.md`, `MERGED_2026-12-11_before_q_integration.md`, `AUDIT_reinforce_2026-12-07.md`, `run_final_test_before_test_lock.py`, and `web_agents_before_unified_merge.js`). The original `eval.py` is preserved in `docs/source_versions/reinforce_pre_merge/eval.py` (same original bytes).
