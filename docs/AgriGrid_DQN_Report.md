# AgriGrid: Deep Q-Network Ablation & Statistical Evaluation Report

**Project:** AgriGrid — Satellite-Guided Solar Irrigation & Fertigation (`FarmEnv v3`)  
**Scope:** DQN Implementation, Speed Optimization, Hyperparameter Sweeps, 5-Seed Ablation Study, Statistical Analysis & Diagnostic Evaluation (Validation Split)  
**Date:** December 6, 2026  

---

## 1. Executive Summary

This report documents the engineering, hyperparameter tuning, multi-seed ablation study, and statistical evaluation of Deep Q-Network (DQN) controllers on **AgriGrid (`FarmEnv v3`)**, a 30-day hourly simulation of solar-powered irrigation and fertigation for a 67.3-feddan (28.27 ha) centre pivot in Wadi El Natrun, Egypt.

Across **25 full training runs** (5 DQN variants × 5 training seeds × 5,000 episodes = **90 million environment steps**) evaluated over **180 paired validation episodes** per checkpoint (**4,500 DQN episodes** + **720 baseline episodes** = **5,220 total validation episodes**):

1. **Energy & Water Efficiency:** All five DQN variants dramatically outperform the heuristic baselines on energy cost and solar utilization, reducing operating cost (`grid + fertilizer`) by **58%–75% vs `smart`** (`1,843–3,081 EGP` vs `7,343 EGP`) and **72%–83% vs `threshold`** (`10,839 EGP`), cutting grid electricity draw by **60%–70%** (`1,107–1,308 kWh` vs `3,209–3,728 kWh`), raising solar PV utilization (`pv_share`) to **72%–77%** (vs `54%` for `smart` and `58%` for `threshold`), and achieving **52.2%–55.0% water savings** relative to `fixed` while keeping water demand satisfaction (`wds`) at **94%–97%** and water stress near zero (`0.03–0.08`).
2. **Overall Season Reward & Criterion 1:** Against the `fixed` schedule (`-129,257`) and `random` (`-193,696`), every DQN variant achieves a massive statistically significant gain (`+103,182` to `+104,957` paired reward improvement over `fixed`, 95% bootstrap CI strictly positive). However, against `threshold` (`-18,225.5`) and `smart` (`-13,998.1`), DQN trails in total reward (`-24,300.1` for `dqn_dueling` to `-26,074.4` for `dqn_per`), failing Pre-registered Criterion 1 (`0/6` scenarios beating both `fixed` and `threshold` for most variants; `dqn_double` beats both in `1/6` scenarios — **`satout`**, `-24,197.5` vs `-24,356.0`).
3. **Root-Cause Scientific Finding (POMDP Satellite Lag):** Exact penalty decomposition proves that **83.2%–88.6%** of DQN's total penalty comes from a single term: **nitrogen stress (`nstress_penalty = 20,222–22,843`)**. Because satellite chlorophyll observations (`ci_obs`) refresh only once every 5 days (`120 hours`)—and never in `satout`—a memoryless MLP policy cannot observe whether it already applied a nitrogen dose since the last satellite overpass. Consequently, DQN learns near-optimal irrigation and solar-battery scheduling while under- or inconsistently fertilizing high-canopy sectors (notably `Pivot_19`).

---

## 2. Environment, Data & Engineering Assumptions

### 2.1 Domain & MDP Formulation (`env/farm_env.py`)
- **Spatial Unit:** One 4-sector centre pivot (`radius = 300 m`, `28.274 ha = 67.3 feddan`, `16.8 feddan` per 90° sector).
- **Horizon:** 30 days at 1-hour resolution (`720` steps/episode).
- **Observation Space (`20-D` continuous):**
  - Time of day: `sin(2πh/24)`, `cos(2πh/24)`
  - Hydraulics & soil moisture: `tank / 1500`, `theta[0..3]`
  - Satellite observables: `ndvi_obs[0..3]`, `ci_obs[0..3]`, `sat_age / 240`
  - Energy & weather: `pv_frac`, `tou_price / 2.5`, battery `soc`, `(temp - 20) / 30`
- **Action Space (`Discrete(27)`):** `pump_mode ∈ {off (0), low 150 m³/h (1), high 400 m³/h (2)} × sector_action ∈ {none, irrigate 1..4, irrigate + N-fertilize 1..4}`.
- **Energy & Pricing:** `120 kW` PV array, `200 kWh` battery (`60 kW` max charge/discharge, `92%` efficiency), `1500 m³` storage tank (`15%` minimum pressure threshold), Time-of-Use (TOU) grid tariff (`1.0 EGP/kWh` off-peak `22:00–06:00`, `1.5 EGP/kWh` daytime `06:00–18:00`, `2.5 EGP/kWh` evening peak `18:00–22:00`), and `200 EGP` per nitrogen fertigation dose (`N_DOSE = 0.30`).
- **Hourly Reward:**
  $$r_t = -\left(\text{cost}_{\text{grid}} + \text{cost}_{\text{fert}} + 600\,\text{wstress}_t + 250\,\text{nstress}_t + 150\,\text{viol}_t + 0.3\,\text{waste}_{m^3,t}\right)$$
  Stored in replay transitions scaled by `1 / 100.0`.

### 2.2 Satellite GeoJSON Data & Modeling Assumptions (`data/prep_geo.py`, `configs/config.json`)
- **Real Snapshot Input:** `data/pivot_zones.json` is derived by `data/prep_geo.py` from the Tayseer GeoJSON health-zone polygons (`1–27 Nov 2026` single snapshot, 6 Health Codes from `1: Bare soil` to `6: Very good`).
- **Role in Simulation:** The GeoJSON snapshot sets only each sector's *initial* canopy distribution (area-weighted class fractions) and defines the disjoint geographic splits:
  - **Train pivots (9):** `Pivot_01, Pivot_04, Pivot_05, Pivot_11, Pivot_12_A, Pivot_12_B, Pivot_13, Pivot_16, Pivot_22`
  - **Validation pivots (3):** `Pivot_08` (100% Class 1 bare soil), `Pivot_10` (~74% Class 2, ~25% Class 1), `Pivot_19` (~42% Class 3, ~3% Class 4 — highest initial canopy on val)
  - **Test pivots (3, held out until team freeze):** `Pivot_06, Pivot_09, Pivot_21`
- **Explicit Engineering Assumptions:** Crop parameters (`wheat`, `Kc_max = 1.15`), sandy desert soil (`TAW = 60 mm`, `3.0 mm` irrigation depth per event), FAO-56-style water/canopy/nitrogen dynamics, and the 5-day satellite overpass schedule (days `3, 8, 13, 18, 23, 28` at `11:00` with `p_clear = 0.75` normal / `0.35` cloudy / `0.0` `satout` and Gaussian noise `σ_NDVI = 0.02`, `σ_CI = 0.03`) are simulation assumptions, not field measurements.

---

## 3. DQN Implementation, Optimizations & Hyperparameter Tuning

### 3.1 Architecture & Ablation Variants (`algos/dqn/train_dqn.py`)
All variants share a 2-hidden-layer MLP (`20 → 128 → 128 → 27`, ReLU), Adam optimizer, Smooth L1 (Huber) TD loss, gradient clipping at `10.0`, replay capacity `100,000`, `batch = 64`, `update_every = 4`, `warmup = 5,000`, and `γ = 0.99`:
- **`dqn`:** Vanilla DQN with target network & uniform replay.
- **`double`:** Double DQN target selection (`tgt(s').gather(1, net(s').argmax(1))`) to reduce Q-value overestimation.
- **`dueling`:** Separate Value `V(s)` and Advantage `A(s,a)` heads with mean-centering (`V + A - mean(A)`).
- **`per`:** Proportional Prioritized Experience Replay (`α = 0.6`, `β: 0.4 → 1.0`, stratified sampling).
- **`all`:** Double + Dueling + PER combined.

### 3.2 Engineering Speedups (Verified Exact Equivalence)
Profiling showed two CPU bottlenecks in the starter code: per-step PyTorch tensor dispatch inside `greedy()` and `O(N)` `np.cumsum` sampling in PER (`~81s` per 100 episodes for `per`). We implemented:
1. **NumPy Forward Inference (`_sync_numpy_policy`):** Syncs float32 weights after each gradient step for pure-NumPy `greedy()` action selection (noting that for Dueling nets, `argmax(V + A - mean(A)) ≡ argmax(A)`).
2. **Vectorized Binary `SumTree`:** `O(log N)` batch prefix-sum lookup and vectorized `set_batch` priority updates, verified to match PyTorch/naive baselines exactly (`EQUIVALENCE TESTS PASSED!`), bringing 100-episode `all` runtime down to `~59s` (`~61–119 min` per 5,000-episode run across parallel CPU workers).

### 3.3 Two-Stage Hyperparameter Sweep
| Stage | Config | Val Reward (180 eps) | Key Finding |
|---|---|---:|---|
| Starter baseline | `dqn_all_s0` (old) | `-32,266` | High `nstress` (`3.07`); `0` greedy fertigations |
| Sweep 1 (1,500 eps) | `lr=1e-3, target=500` | `-27,530.8` | Best of 6 (`lr ∈ {1e-3,3e-4} × target ∈ {500,1000,2000}`), high `viol=4.83` |
| Sweep 1 (1,500 eps) | `lr=3e-4, target=500` | `-29,820.4` | Nearly zero violations (`0.07`), higher `pv_share=0.71` |
| Sweep 2 (1,000 eps) | `all, lr=3e-4, t=500, eps_end=0.005` | **`-27,395.4`** | Dropping `eps_end` from `0.05`→`0.005` (`eps_frac=0.6`) forces greedy fertigation learning |
| Sweep 2 (1,000 eps) | `all, lr=3e-4, t=500, γ=0.995, eps_end=0.005` | `-33,873.4` | Longer discount horizon `γ=0.995` destabilized Q-targets (`wstress=0.51`) |

**Selected Final Hyperparameters (frozen for 5-seed runs):** `lr = 3e-4`, `target_every = 500`, `eps_end = 0.005`, `eps_frac = 0.6`, `gamma = 0.99`, `episodes = 5,000`.

---

## 4. Validation Results & Statistical Analysis

### 4.1 Overall Performance (Mean over 5 Seeds × 180 Validation Episodes)

| Variant | Reward (Mean ± SD seeds) | Cost (EGP) | Grid (kWh) | PV Share | WStress | NStress | WDS | Water (m³) | Viol | Yield Index | Water Saving % |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`smart`** *(baseline)* | **`-13,998.1`** ± 0 | 7,343.3 | 3,209.2 | 0.54 | 0.00 | 0.89 | 1.00 | 33,183.5 | 0.00 | 46.97 | 53.68% |
| **`threshold`** *(baseline)* | **`-18,225.5`** ± 0 | 10,839.3 | 3,727.8 | 0.58 | 0.00 | 0.98 | 1.00 | 31,436.3 | 0.00 | 46.85 | 56.13% |
| **`dqn_dueling`** | **`-24,300.1`** ± 1,740.0 | 3,081.4 | 1,290.6 | 0.72 | 0.04 | **2.70** | **0.97** | 34,318.5 | 0.87 | **44.94** | 52.17% |
| **`dqn_dqn`** | `-24,455.4` ± 833.8 | 2,259.2 | 1,272.5 | 0.73 | **0.03** | 2.89 | **0.97** | 32,888.1 | **0.11** | 44.73 | 54.17% |
| **`dqn_double`** | `-24,877.7` ± 1,386.9 | 1,894.0 | 1,132.5 | 0.74 | 0.06 | 2.90 | 0.96 | 32,995.0 | 0.41 | 44.68 | 53.99% |
| **`dqn_all`** | `-25,934.8` ± **514.4** | 2,430.2 | 1,307.8 | 0.75 | 0.08 | 2.92 | 0.94 | **32,303.7** | 0.90 | 44.65 | **54.95%** |
| **`dqn_per`** | `-26,074.4` ± 1,238.6 | **1,843.4** | **1,107.1** | **0.77** | 0.07 | 3.05 | 0.95 | 32,380.6 | 0.16 | 44.51 | 54.84% |
| `fixed` *(baseline)* | `-129,256.8` ± 0 | 33,211.0 | 15,210.7 | 0.52 | 0.15 | 10.49 | 0.96 | 72,655.1 | 24.83 | 36.88 | 0.00% |
| `random` *(baseline)* | `-193,696.3` ± 0 | 151,508.1 | 50,344.4 | 0.23 | 0.00 | 0.01 | 1.00 | 115,911.7 | 126.04 | 47.92 | -57.79% |

### 4.2 DQN Component Ablation Insights & Criterion 3 Statistical Verdict
- **Statistical Indistinguishability (`dqn_dueling` vs `dqn_dqn` vs `dqn_double`):** Per Pre-registered Criterion 3 (ranking by cumulative reward with confidence intervals; overlapping intervals indicate inconclusive differences), **`dqn_dueling` (`-24,300.1 ± 1,740.0`) and vanilla `dqn_dqn` (`-24,455.4 ± 833.8`) are NOT statistically distinguishable**: their mean difference is only `+155.3` points—smaller than cross-seed noise—with a paired 95% bootstrap CI of **`[-319.8, +635.0]`** (crossing zero). Likewise, `dqn_dueling` vs `dqn_double` (`-24,877.7 ± 1,386.9`) is inconclusive (`+577.6`, 95% CI `[-58.4, +1,272.7]`). Only against `dqn_all` (`+1,634.8`, CI `[+785.7, +2,541.4]`) and `dqn_per` (`+1,774.3`, CI `[+1,018.0, +2,576.7]`) does `dqn_dueling` show a positive paired CI.
- **Dueling Advantage (`dqn_dueling`):** Selected as the representative DQN tie-breaker on point estimates—highest mean reward (`-24,300.1`), lowest `nstress` (`2.70`), highest `yield_index` (`44.94`), and best single-seed model (`dqn_dueling_s3 = -21,552.3`, `nstress = 2.33`, `wstress = 0.010`).
- **Vanilla DQN (`dqn_dqn`):** Statistically tied with `dqn_dueling` (`-24,455.4`), with less than half the cross-seed variance (`±833.8`), lowest `wstress` (`0.03`), and lowest tank violations (`0.11`).
- **Double DQN (`dqn_double`):** Cuts operating cost further to `1,894.0 EGP` and is the **only variant to beat `threshold` on any scenario** (`satout`: `-24,197.5` vs `-24,356.0`).
- **Prioritized Replay (`dqn_per` & `dqn_all`):** `dqn_per` pushes grid usage to the minimum (`1,107.1 kWh`, `1,843.4 EGP`, `77%` PV share), while `dqn_all` yields the **lowest cross-seed standard deviation** (`±514.4` across `s0..s4`, range `-25,036.5` to `-26,277.8`). However, prioritizing high-TD-error transitions (often large solar/grid cost spikes or rare tank violations) slightly overweights short-term energy savings over slow nitrogen depletion.

### 4.3 Paired 95% Bootstrap Confidence Intervals & Criterion 1

| Variant | Diff vs `smart` (95% CI) | Diff vs `threshold` (95% CI) | Diff vs `fixed` (95% CI) | Criterion 1 (`≥ 4/6` scenarios) |
|:---|---:|---:|---:|:---:|
| `dqn_dueling` | `-10,301.9` `[-11,522.8, -9,027.3]` *(worse)* | `-6,074.6` `[-7,178.9, -4,919.9]` *(worse)* | `+104,957` `[+100,366, +109,587]` *(better)* | `0/6` — **FAIL** |
| `dqn_dqn` | `-10,457.2` `[-11,831.0, -9,054.0]` *(worse)* | `-6,229.9` `[-7,484.0, -4,969.9]` *(worse)* | `+104,802` `[+100,160, +109,345]` *(better)* | `0/6` — **FAIL** |
| `dqn_double` | `-10,879.6` `[-12,449.6, -9,280.6]` *(worse)* | `-6,652.3` `[-8,095.8, -5,220.0]` *(worse)* | `+104,379` `[+99,622, +109,095]` *(better)* | `1/6` (`satout`) — **FAIL** |
| `dqn_all` | `-11,936.7` `[-13,651.3, -10,203.1]` *(worse)* | `-7,709.4` `[-9,235.0, -6,170.9]` *(worse)* | `+103,322` `[+98,470, +108,122]` *(better)* | `0/6` — **FAIL** |
| `dqn_per` | `-12,076.3` `[-13,825.6, -10,349.0]` *(worse)* | `-7,848.9` `[-9,390.4, -6,293.6]` *(worse)* | `+103,182` `[+98,338, +107,933]` *(better)* | `0/6` — **FAIL** |

---

## 5. Deep Diagnostic Breakdown: Why DQN Wins on Energy but Loses on N-Stress

### 5.1 Exact Season Penalty Decomposition (`results/report_assets_val/reward_decomposition.csv`)
Using the exact `FarmEnv v3` penalty weights (`600 × 30 × wstress`, `250 × 30 × nstress`, `150 × viol`):

| Variant | Cost (EGP) | W-Stress Penalty | N-Stress Penalty | Viol Penalty | Waste Residual | Total Penalty |
|:---|---:|---:|---:|---:|---:|---:|
| `smart` | 7,343.3 *(52.5%)* | 0.0 *(0%)* | 6,654.8 *(47.5%)* | 0.0 *(0%)* | 0.0 *(0%)* | 13,998.1 |
| `threshold` | 10,839.3 *(59.5%)* | 0.2 *(0%)* | 7,386.0 *(40.5%)* | 0.0 *(0%)* | 0.0 *(0%)* | 18,225.5 |
| `dqn_dueling` | **3,081.4** *(12.7%)* | 725.8 *(3.0%)* | **20,221.5** *(83.2%)* | 130.3 *(0.5%)* | 141.0 *(0.6%)* | 24,300.1 |
| `dqn_dqn` | **2,259.2** *(9.2%)* | 475.4 *(1.9%)* | **21,662.9** *(88.6%)* | 16.2 *(0.1%)* | 41.7 *(0.2%)* | 24,455.4 |
| `dqn_double` | **1,894.0** *(7.6%)* | 1,156.6 *(4.6%)* | **21,758.2** *(87.5%)* | 61.0 *(0.2%)* | 7.9 *(0.0%)* | 24,877.7 |
| `dqn_all` | **2,430.2** *(9.4%)* | 1,422.1 *(5.5%)* | **21,911.1** *(84.5%)* | 135.7 *(0.5%)* | 35.7 *(0.1%)* | 25,934.8 |
| `dqn_per` | **1,843.4** *(7.1%)* | 1,345.7 *(5.2%)* | **22,842.6** *(87.6%)* | 23.5 *(0.1%)* | 19.2 *(0.1%)* | 26,074.4 |

### 5.2 Scenario & Pivot Mechanisms
- **Why `satout` flips in DQN's favor (`dqn_double` beats `threshold`):** When satellite updates are completely disabled (`p_clear = 0`), `smart` and `threshold` both degrade sharply in N-stress (`nstress = 2.09` and `2.17`) while still paying `5,925` and `8,049 EGP` for pumping/fertilizer. `dqn_double` spends only `727.8 EGP` (`81%` PV share, `0.00` violations), outperforming `threshold` (`-24,197.5` vs `-24,356.0`).
- **Why `cloudy` is hardest for DQN (`-27,866` to `-31,136`):** Solar irradiance drops (`cloud ∈ [0.25, 0.70]`), compressing `pv_share` from `~0.80` down to `0.49–0.52` and forcing grid purchases (`cost = 5,800–6,684 EGP`, still 30%–58% below baselines).
- **Why `Pivot_19` dominates the reward gap:** On `Pivot_08` (100% Class 1 bare soil), `dqn_all` reaches `-14,154` (`nstress = 1.64`, `cost = 1,059`). On `Pivot_19` (~42% Class 3 + 3% Class 4, highest canopy), N uptake (`0.03 · canopy · sf`) is fastest, pushing `nstress` to `3.44–4.32` (`-34,558` to `-39,830` total reward).
- **Why memoryless MLP struggles with N-stress:** Soil moisture `theta[0..3]` updates at every 1-hour step, giving immediate feedback for irrigation and TOU/PV pump scheduling. By contrast, `ci_obs[0..3]` remains frozen for **120 hours** between satellite passes; without recurrence (DRQN/GRU) or an explicit "hours/doses since last fertigation" state feature, a Markov MLP cannot distinguish an unfertilized sector from an already-fertilized sector awaiting the next satellite pass.

---

## 6. Limitations, Recommendations & Next Steps

1. **Algorithmic Improvements (Future Work):**
   - **Recurrent DQN (DRQN / LSTM or Frame Stacking):** Maintain memory of past fertigation actions across the 120-hour satellite blackout window.
   - **Action-History Augmentation or Fertigation Decay Estimate:** Even adding a simple exponentially decaying nitrogen-application tracker (analogous to `theta` soil moisture tracking) would close the `~13,000–16,000` N-stress penalty gap while preserving DQN's `4,200–5,500 EGP` energy advantage.
2. **Team Integration & Test Freeze Protocol:**
   - Merge finalized 5-seed validation JSONLs from **Q-learning** (Hagar) and **REINFORCE** (Yousef) into `scripts/report_stats_and_plots.py` for unified cross-algorithm comparison.
   - Checkpoint freeze is **Wed 9/12**; the held-out test split (`Pivot_06, Pivot_09, Pivot_21`, seeds `1000–1019`) has **not** been touched and will be evaluated once on **Thu 10/12** using `bash scripts/run_dqn_test.sh` (`--split test --final`).
