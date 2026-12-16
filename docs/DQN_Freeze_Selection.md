# DQN Checkpoint Freeze Selection (Validation Only)

**Selected Representative Variant:** `dqn_dueling`  
**Selected Checkpoints (5 seeds):**
- `results/dqn/dqn_dueling_s0_best.pt` (Val: `-24,696.9`)
- `results/dqn/dqn_dueling_s1_best.pt` (Val: `-23,825.8`)
- `results/dqn/dqn_dueling_s2_best.pt` (Val: `-25,406.4`)
- `results/dqn/dqn_dueling_s3_best.pt` (Val: `-21,552.3` — best single DQN checkpoint)
- `results/dqn/dqn_dueling_s4_best.pt` (Val: `-26,019.0`)

**Why `dqn_dueling` (and important Criterion 3 statistical caveat):**
1. **Statistical Indistinguishability (`Criterion 3`):** On validation, `dqn_dueling` (`-24,300.1 ± 1,740.0` across seeds) and vanilla `dqn_dqn` (`-24,455.4 ± 833.8`) differ by only `+155.3` points—well below cross-seed noise—with a paired 95% bootstrap CI of `[-319.8, +635.0]` (crossing zero, **not statistically significant**; `dqn_dueling` vs `dqn_double` is likewise inconclusive at `+577.6`, 95% CI `[-58.4, +1,272.7]`).
2. **Tie-Breaker for Representative Selection:** Because the top variants overlap within seed noise, `dqn_dueling` is selected as the representative checkpoint on point-estimate criteria: highest mean validation reward (`-24,300.1`), lowest `nstress` (`2.70`), highest `yield_index` (`44.94`), and best single seed (`dqn_dueling_s3_best.pt` at `-21,552.3`), while preserving `58%` operating cost savings vs `smart` (`3,081` vs `7,343 EGP`) and `72%` solar PV share.

*(Test protocol: Held-out `--split test --final` has **not** been run yet. Per the project schedule, checkpoint freeze is **Wed 9/12** and the single test evaluation runs **Thu 10/12** via `bash scripts/run_dqn_test.sh` or `.\scripts\run_dqn_test.ps1`.)*
