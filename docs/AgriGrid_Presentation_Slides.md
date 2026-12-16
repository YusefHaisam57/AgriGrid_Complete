# AgriGrid: Satellite-Guided Solar Irrigation & Fertigation — Presentation Slides (DQN & Statistical Evaluation)

---

## Slide 1: Title & Team Scope
**AgriGrid: Deep Q-Network Control for Satellite-Guided Solar Irrigation & Fertigation**  
*Reinforcement Learning Term Project — Validation Ablation & Statistical Evaluation*

- **Environment:** `FarmEnv v3` (67.3-feddan centre pivot, Wadi El Natrun, 30-day hourly simulation)
- **DQN Scope:** Vanilla DQN, Double DQN, Dueling DQN, Prioritized Experience Replay (PER), and Combined (`all`)
- **Scale:** 5 variants × 5 random seeds = **25 full runs (90M steps)** + **5,220 paired validation episodes**

> **Speaker Notes:** Welcome. Today we present the Deep Q-Network design, speed optimizations, hyperparameter tuning, and full 5-seed statistical evaluation on AgriGrid `FarmEnv v3`, along with a diagnostic breakdown explaining where DQN beats hand-tuned heuristics and where the 5-day satellite observation delay limits performance.

---

## Slide 2: Real-World Motivation & Tayseer GeoJSON Data
- **Real Snapshot Input (`data/pivot_zones.json`):**
  - Derived via `data/prep_geo.py` from Tayseer satellite health zones (`1–27 Nov 2026` single snapshot, 6 Health Codes).
  - 15 centre pivots in Wadi El Natrun (`radius = 300 m`, `28.27 ha = 67.3 feddan`, 4 sectors × `16.8 feddan`).
- **Disjoint Pivot Splits (Generalization across crop vigor):**
  - **Train (9 pivots):** `01, 04, 05, 11, 12_A, 12_B, 13, 16, 22`
  - **Validation (3 pivots, seeds `700–709`):** `Pivot_08` (bare soil), `Pivot_10` (sparse), `Pivot_19` (highest val canopy)
  - **Test (3 pivots, frozen until Wed 9/12):** `06, 09, 21`
- **Explicit Assumptions:** Wheat (`Kc_max = 1.15`), sandy desert soil (`TAW = 60 mm`), FAO-56-style water/N dynamics; simulation results, not field trials.

> **Speaker Notes:** Highlight that the GeoJSON provides realistic spatial heterogeneity across sectors at season start, while the hourly weather, solar, and soil dynamics come from an explicit FAO-56-style simulator.

---

## Slide 3: `FarmEnv v3` — MDP & Microgrid Economics
- **State (`20-D` continuous):** `sin/cos(hour)`, `tank/1500`, `4×theta` (hourly), `4×ndvi_obs`, `4×ci_obs` (5-day satellite pass), `sat_age/240`, `pv_frac`, `TOU_price/2.5`, `battery SoC`, `temp`.
- **Action (`Discrete(27)`):** `pump_mode ∈ {off, 150 m³/h, 400 m³/h} × {idle, irrigate 1..4, irrigate+N 1..4}`.
- **Microgrid & Tariffs:** `120 kW` PV + `200 kWh` battery (`92%` eff.) + `1500 m³` tank; grid TOU `1.0 / 1.5 / 2.5 EGP/kWh`; fertilizer `200 EGP/dose`.
- **Objective (Season Reward):** Minimize `grid_cost + fert_cost + 600·wstress + 250·nstress + 150·viol + 0.3·waste_m3`.

> **Speaker Notes:** Notice the structural asymmetry in observability: soil moisture updates every hour, battery and PV update every hour, while chlorophyll index `ci_obs` only updates every 5 days (and never during satellite outage).

---

## Slide 4: DQN Variants & Engineering Optimizations
- **Network & Training:** MLP `20 → 128 → 128 → 27` (ReLU), Adam, Huber loss, grad clip `10`, `buffer = 100k`, `batch = 64`, `update_every = 4`, `warmup = 5,000`.
- **5 Ablation Variants:** `dqn` (base), `double`, `dueling`, `per` (`α=0.6, β: 0.4→1.0`), `all` (Double + Dueling + PER).
- **Speed Optimizations (100% PyTorch-Equivalent):**
  1. Pure-NumPy `greedy()` inference (`_sync_numpy_policy`, using `argmax(A)` for Dueling).
  2. Vectorized `O(log N)` binary `SumTree` (`set_batch` + stratified `sample`), cutting 100-ep `all` runtime from **~81s → 59s**.

> **Speaker Notes:** Profiling showed PyTorch per-step inference and O(N) numpy cumsum in PER were the two main bottlenecks. Vectorizing both gave exact numerical equivalence while letting us run all 25 5,000-episode seeds in parallel.

---

## Slide 5: Hyperparameter Sweep & Exploration Discovery
- **Bug/Behavior Found in Starter Runs:** With `eps_end = 0.05` (`~36` random actions/episode), DQN relied on accidental random fertigations during training and executed **0 greedy fertigations** during validation!
- **2-Stage Sweep Results (`1,000–1,500` eps):**
  - `lr = 3e-4` beat `1e-3` across stability & violations (`0.07` vs `4.83` at `t=500`).
  - Lowering `eps_end = 0.005` (`eps_frac = 0.6`) forced greedy fertigation learning and improved 1,000-ep `dqn_all` to **`-27,395.4`**.
  - Increasing `γ = 0.995` hurt stability (`-33,873.4`).
- **Final Frozen Config:** `lr = 3e-4`, `target_every = 500`, `eps_end = 0.005`, `eps_frac = 0.6`, `γ = 0.99`, `5,000` episodes.

> **Speaker Notes:** This sweep insight was critical: reducing epsilon floor from 5% to 0.5% eliminated the "free-rider" exploration effect on nitrogen dosing.

---

## Slide 6: Overall Validation Benchmark (180 Paired Episodes)
| Controller | Mean Reward (± SD) | Cost (EGP) | Grid (kWh) | PV Share | WDS | Water Saving |
|:---|---:|---:|---:|---:|---:|---:|
| **`smart`** | **`-13,998.1`** | 7,343 | 3,209 | 54% | 1.00 | 53.7% |
| **`threshold`** | **`-18,225.5`** | 10,839 | 3,728 | 58% | 1.00 | 56.1% |
| **`dqn_dueling`** | **`-24,300.1`** ± 1,740 | 3,081 | 1,291 | 72% | 0.97 | 52.2% |
| **`dqn_dqn`** | `-24,455.4` ± 834 | 2,259 | 1,273 | 73% | 0.97 | 54.2% |
| **`dqn_double`** | `-24,877.7` ± 1,387 | 1,894 | 1,132 | 74% | 0.96 | 54.0% |
| **`dqn_all`** | `-25,934.8` ± **514** | 2,430 | 1,308 | 75% | 0.94 | **55.0%** |
| **`dqn_per`** | `-26,074.4` ± 1,239 | **1,843** | **1,107** | **77%** | 0.95 | 54.8% |
| `fixed` | `-129,256.8` | 33,211 | 15,211 | 52% | 0.96 | 0.0% |

> **Speaker Notes:** Every DQN variant beats `fixed` by over +103,000 reward and `random` by over +167,000, while cutting operating cost far below `smart` and `threshold`. Let's look at the ablation details next.

---

## Slide 7: DQN Component Ablation (5 Seeds Each)
*(Visual: `fig2_dqn_ablation.png` + `fig1_learning_curves.png`)*
- **Best Point Estimate:** `dqn_dueling` (`-24,300.1 ± 1,740.0`) and best single seed `dqn_dueling_s3` (**`-21,552.3`**, `nstress = 2.33`).
- **Statistical Tie (`Criterion 3`):** `dqn_dueling` vs `dqn_dqn` (`-24,455.4 ± 833.8`) differs by only `+155.3` (< seed noise, paired 95% CI **`[-319.8, +635.0]`**) — **statistically indistinguishable**.
- **Lowest Variance Across Seeds:** `dqn_all` (`SD = 514.4`, range `-25,037` to `-26,278`).
- **Lowest Cost & Highest PV Share:** `dqn_per` (`1,843 EGP`, `77%` PV share, `1,107 kWh` grid draw).

> **Speaker Notes:** Be explicit about Criterion 3: although `dqn_dueling` has the highest point-estimate mean, its 155-point difference over vanilla `dqn_dqn` is well inside cross-seed noise and their 95% bootstrap CIs overlap.

---

## Slide 8: Major Win — Solar Microgrid & Water Efficiency
*(Visual: `fig5_tradeoffs_metrics.png`)*
- **Operating Cost Cut:** `1,843–3,081 EGP` vs `7,343 EGP` (`smart`) and `10,839 EGP` (`threshold`) → **58%–83% cheaper**.
- **Grid Electricity Cut:** `1,107–1,308 kWh` vs `3,209–3,728 kWh` → **60%–70% less grid draw**.
- **Solar PV Utilization:** **72%–77%** vs **54%–58%** for baselines.
- **Agronomic Water Safety:** `wds = 0.94–0.97`, `wstress = 0.03–0.08`, **52%–55% water saved** vs `fixed`.

> **Speaker Notes:** On the continuous, hourly-observable subproblem (pumping, tank buffering, battery dispatch, TOU tariff avoidance, and soil moisture), DQN outperforms even the hand-tuned `smart` controller!

---

## Slide 9: Diagnostic Breakthrough — Exact Penalty Decomposition
*(Visual: `fig6_stress_cost_decomposition.png` Panel A)*
Where does DQN's `-24.3k` to `-26.1k` penalty actually come from?

| Variant | Cost (EGP) | N-Stress Penalty | W-Stress + Viol + Waste | Total Penalty |
|:---|---:|---:|---:|---:|
| `smart` | `7,343` (52.5%) | `6,655` (47.5%) | `0` (0%) | `13,998` |
| `threshold` | `10,839` (59.5%) | `7,386` (40.5%) | `0.2` (0%) | `18,225` |
| **`dqn_dueling`** | **`3,081` (12.7%)** | **`20,222` (83.2%)** | `997` (4.1%) | `24,300` |
| **`dqn_dqn`** | **`2,259` (9.2%)** | **`21,663` (88.6%)** | `533` (2.2%) | `24,455` |
| **`dqn_per`** | **`1,843` (7.1%)** | **`22,843` (87.6%)** | `1,388` (5.3%) | `26,074` |

**83%–89% of DQN's total penalty comes solely from Nitrogen Stress!**

> **Speaker Notes:** This single decomposition chart explains the entire project: DQN dominates energy optimization, saving 4,260–5,500 EGP over `smart`, but loses 13,500–16,200 points on nitrogen stress.

---

## Slide 10: Why N-Stress Happens — Scenarios & Pivot Heterogeneity
*(Visual: `fig3_scenario_comparison.png` & `fig6` Panel B)*
1. **The Satellite POMDP Bottleneck:** `ci_obs` updates only once every **5 days (120 hours)**; a memoryless MLP sees identical stale `ci_obs` before and after applying nitrogen, breaking Markov credit assignment.
2. **Satellite Outage (`satout`) Validation:** When `p_clear = 0`, baselines also suffer N-stress (`2.09–2.17`) while burning `5,925–8,049 EGP` -> **`dqn_double` beats `threshold`** (`-24,197.5` vs `-24,356.0`, cost `728 EGP`, `0.00` viol).
3. **Canopy Effect (`Pivot_19` vs `Pivot_08`):** High-canopy `Pivot_19` depletes N fastest (`nstress = 3.44–4.32` for DQN), creating `-34.6k` to `-39.8k` vs `-13.6k` to `-15.2k` on bare-soil `Pivot_08`.

> **Speaker Notes:** The GeoJSON-derived initial canopy directly explains the per-pivot variance, and the `satout` scenario confirms that DQN's energy policy is genuinely resilient.

---

## Slide 11: Statistical Verdict & Pre-Registered Criterion 1
*(Visual: `fig4_bootstrap_ci.png`)*
- **Paired 95% Bootstrap CIs (180 episodes):**
  - vs `fixed`: All 5 DQN variants are **statistically better** (`+103,182` to `+104,957`, CI strictly `> 0`).
  - vs `threshold` & `smart`: All 5 DQN variants are **statistically worse** in aggregate reward (`-6,075` to `-7,849` vs `threshold`; `-10,302` to `-12,076` vs `smart`).
- **Pre-Registered Criterion 1 (`beat BOTH fixed & threshold in ≥ 4/6 scenarios`):**
  - `dqn_double`: **`1/6`** (`satout`) → **FAIL**
  - `dqn_dueling`, `dqn_dqn`, `dqn_all`, `dqn_per`: **`0/6`** → **FAIL**

> **Speaker Notes:** Reporting honest statistical verdicts and pre-registered criteria builds scientific credibility and isolates the exact cause of the Criterion 1 gap.

---

## Slide 12: Limitations, Future Work & Next Steps
- **Limitations:** Simulation assumes wheat (`Kc_max=1.15`), sandy soil (`TAW=60 mm`), single Nov 2026 GeoJSON snapshot; memoryless MLP state lacks fertigation action history.
- **Proposed Fixes:**
  1. **DRQN (GRU/LSTM) or History Stack:** Track recent fertigation doses across the 5-day satellite blackout.
  2. **Estimated Soil-N Tracker:** Add a simple nitrogen-decay state feature analogous to `theta`.
- **Immediate Team Next Steps:**
  - Integrate finalized 5-seed **Q-learning** (Hagar) and **REINFORCE** (Yousef) validation evaluations into `scripts/report_stats_and_plots.py`.
  - Checkpoint freeze is **Wed 9/12**; run the single `--split test --final` evaluation (`Pivot_06, 09, 21`, seeds `1000–1019`) on **Thu 10/12** via `bash scripts/run_dqn_test.sh`.

> **Speaker Notes:** Thank you. With our reusable `report_stats_and_plots.py` pipeline ready, integrating Q-learning and REINFORCE and running the final frozen test evaluation will take only minutes once the team freezes.
