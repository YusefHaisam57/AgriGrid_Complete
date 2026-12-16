# AgriGrid Statistical Summary

## 1. Overall Metrics (mean over training seeds; reward_sd_seeds = std across seeds)
| variant             |    reward |      cost |   grid_kwh |   pv_share |   wstress |   nstress |   wds |   water_m3 |   viol |   yield_index |   reward_sd_seeds |   n_seeds |   water_saving_pct |
|:--------------------|----------:|----------:|-----------:|-----------:|----------:|----------:|------:|-----------:|-------:|--------------:|------------------:|----------:|-------------------:|
| reinforce_extendedF |  -11743   |   6454.58 |    2380.23 |       0.62 |      0.04 |      0.59 |  0.98 |    34297   |   0.22 |         47.26 |           1223.24 |         5 |              52.13 |
| smart               |  -13998.1 |   7343.29 |    3209.15 |       0.54 |      0    |      0.89 |  1    |    33183.5 |   0    |         46.97 |              0    |         1 |              53.68 |
| threshold           |  -18225.5 |  10839.3  |    3727.83 |       0.58 |      0    |      0.98 |  1    |    31436.3 |   0    |         46.85 |              0    |         1 |              56.13 |
| reinforce_extended  |  -19626.6 |   9428.62 |    3530.03 |       0.57 |      0.33 |      0.43 |  0.83 |    37339.9 |   0.11 |         47.13 |           1861.83 |         5 |              47.82 |
| reinforce_lab       |  -22643.5 |   9112.67 |    3597.13 |       0.59 |      0.38 |      0.73 |  0.83 |    37771.5 |   1.03 |         46.77 |           2123.21 |         5 |              47.32 |
| reinforce_original  |  -22965   |  10908.4  |    4052.32 |       0.58 |      0.44 |      0.42 |  0.79 |    36542   |   0.16 |         47.02 |           4460.51 |         5 |              48.9  |
| dqn_dueling         |  -24300.1 |   3081.4  |    1290.57 |       0.72 |      0.04 |      2.7  |  0.97 |    34318.5 |   0.87 |         44.94 |           1740.03 |         5 |              52.17 |
| dqn_dqn             |  -24455.4 |   2259.15 |    1272.5  |       0.73 |      0.03 |      2.89 |  0.97 |    32888.1 |   0.11 |         44.73 |            833.75 |         5 |              54.17 |
| dqn_double          |  -24877.7 |   1894.03 |    1132.49 |       0.74 |      0.06 |      2.9  |  0.96 |    32995   |   0.41 |         44.68 |           1386.85 |         5 |              53.99 |
| dqn_all             |  -25934.8 |   2430.19 |    1307.8  |       0.75 |      0.08 |      2.92 |  0.94 |    32303.7 |   0.9  |         44.65 |            514.41 |         5 |              54.95 |
| dqn_per             |  -26074.4 |   1843.4  |    1107.14 |       0.77 |      0.07 |      3.05 |  0.95 |    32380.6 |   0.16 |         44.51 |           1238.58 |         5 |              54.84 |
| fixed               | -129257   |  33211    |   15210.7  |       0.52 |      0.15 |     10.49 |  0.96 |    72655.1 |  24.83 |         36.88 |              0    |         1 |               0    |
| random              | -193696   | 151508    |   50344.4  |       0.23 |      0    |      0.01 |  1    |   115912   | 126.04 |         47.92 |              0    |         1 |             -57.79 |

## 2. Mean Reward per Scenario
| variant             |    cloudy |   heatwave |    normal |   price2x |   pumpfail |    satout |
|:--------------------|----------:|-----------:|----------:|----------:|-----------:|----------:|
| dqn_all             |  -30631.8 |   -26600.3 |  -22824.7 |  -24071.3 |   -26712.2 |  -24768.7 |
| dqn_double          |  -29340.9 |   -24753.2 |  -22889.9 |  -23615.7 |   -24469.1 |  -24197.5 |
| dqn_dqn             |  -27866.3 |   -24179.6 |  -22443.6 |  -23820.4 |   -23795.6 |  -24626.7 |
| dqn_dueling         |  -28265.8 |   -24269.4 |  -21748.5 |  -22434.9 |   -22385.1 |  -26696.7 |
| dqn_per             |  -31136.1 |   -26079   |  -24573.9 |  -24300.6 |   -25900.2 |  -24456.5 |
| fixed               | -148679   |   -99248.2 | -132732   | -159483   |  -102667   | -132732   |
| random              | -196616   |  -177275   | -179869   | -261629   |  -167156   | -179633   |
| reinforce_extended  |  -28798.7 |   -22134.1 |  -15318.3 |  -20800.8 |   -15735.1 |  -14972.6 |
| reinforce_extendedF |  -17149.2 |   -11730.9 |   -9649.5 |  -10963.8 |   -10213.1 |  -10751.4 |
| reinforce_lab       |  -32092.2 |   -24267   |  -17151.9 |  -22907.5 |   -20468.5 |  -18974   |
| reinforce_original  |  -28435.9 |   -27943.5 |  -19551.7 |  -24810.9 |   -18681.8 |  -18366   |
| smart               |  -16469.2 |   -13388   |  -10230.6 |  -12969.4 |    -9363.8 |  -21567.7 |
| threshold           |  -21590   |   -17887.8 |  -13070.9 |  -18189.9 |   -14258.2 |  -24356   |

## 3. Mean Reward per Pivot
| variant             |   Pivot_08 |   Pivot_10 |   Pivot_19 |
|:--------------------|-----------:|-----------:|-----------:|
| dqn_all             |   -14154   |   -23927.5 |   -39723   |
| dqn_double          |   -13557.4 |   -23476.9 |   -37598.8 |
| dqn_dqn             |   -14815.6 |   -23426.3 |   -35124.2 |
| dqn_dueling         |   -15195.8 |   -23146.1 |   -34558.3 |
| dqn_per             |   -14260.8 |   -24132.7 |   -39829.7 |
| fixed               |  -140744   |  -129321   |  -117706   |
| random              |  -195940   |  -193940   |  -191209   |
| reinforce_extended  |   -12238.4 |   -18202.2 |   -28439.2 |
| reinforce_extendedF |    -8285.5 |   -10464.4 |   -16479.1 |
| reinforce_lab       |   -14215.6 |   -21080.9 |   -32634   |
| reinforce_original  |   -14294.2 |   -22257.2 |   -32343.6 |
| smart               |    -7333.9 |   -13013.8 |   -21646.7 |
| threshold           |   -10138.1 |   -17000.8 |   -27537.5 |

## 4. Paired Reward Difference vs `smart` (positive = better), 95% Bootstrap CI
| variant             |   mean_diff |     ci_lo |     ci_hi | verdict   |   n_episodes |
|:--------------------|------------:|----------:|----------:|:----------|-------------:|
| dqn_all             |    -11936.7 |  -13651.3 |  -10203.1 | worse     |          180 |
| dqn_double          |    -10879.6 |  -12449.6 |   -9280.6 | worse     |          180 |
| dqn_dqn             |    -10457.2 |  -11831   |   -9054   | worse     |          180 |
| dqn_dueling         |    -10301.9 |  -11522.8 |   -9027.3 | worse     |          180 |
| dqn_per             |    -12076.3 |  -13825.6 |  -10349   | worse     |          180 |
| fixed               |   -115259   | -119867   | -110630   | worse     |          180 |
| random              |   -179698   | -184836   | -174871   | worse     |          180 |
| reinforce_extended  |     -5628.5 |   -7072   |   -4139.8 | worse     |          180 |
| reinforce_extendedF |      2255.1 |    1183   |    3327   | better    |          180 |
| reinforce_lab       |     -8645.4 |  -10069.8 |   -7163.7 | worse     |          180 |
| reinforce_original  |     -8966.9 |  -10420.5 |   -7499.6 | worse     |          180 |
| threshold           |     -4227.3 |   -4582.3 |   -3873.1 | worse     |          180 |

## 4. Paired Reward Difference vs `threshold` (positive = better), 95% Bootstrap CI
| variant             |   mean_diff |     ci_lo |     ci_hi | verdict   |   n_episodes |
|:--------------------|------------:|----------:|----------:|:----------|-------------:|
| dqn_all             |     -7709.4 |   -9235   |   -6170.9 | worse     |          180 |
| dqn_double          |     -6652.3 |   -8095.8 |   -5220   | worse     |          180 |
| dqn_dqn             |     -6229.9 |   -7484   |   -4969.9 | worse     |          180 |
| dqn_dueling         |     -6074.6 |   -7178.9 |   -4919.9 | worse     |          180 |
| dqn_per             |     -7848.9 |   -9390.4 |   -6293.6 | worse     |          180 |
| fixed               |   -111031   | -115698   | -106335   | worse     |          180 |
| random              |   -175471   | -180520   | -170712   | worse     |          180 |
| reinforce_extended  |     -1401.1 |   -2730.3 |     -42.8 | worse     |          180 |
| reinforce_extendedF |      6482.5 |    5391.4 |    7580.8 | better    |          180 |
| reinforce_lab       |     -4418.1 |   -5715.7 |   -3099.9 | worse     |          180 |
| reinforce_original  |     -4739.5 |   -6065.7 |   -3386.4 | worse     |          180 |
| smart               |      4227.3 |    3873.1 |    4582.3 | better    |          180 |

## 4. Paired Reward Difference vs `fixed` (positive = better), 95% Bootstrap CI
| variant             |   mean_diff |    ci_lo |    ci_hi | verdict   |   n_episodes |
|:--------------------|------------:|---------:|---------:|:----------|-------------:|
| dqn_all             |    103322   |  98470   | 108122   | better    |          180 |
| dqn_double          |    104379   |  99622.3 | 109095   | better    |          180 |
| dqn_dqn             |    104802   | 100160   | 109345   | better    |          180 |
| dqn_dueling         |    104957   | 100366   | 109587   | better    |          180 |
| dqn_per             |    103182   |  98338.4 | 107933   | better    |          180 |
| random              |    -64439.4 | -68488.5 | -60478.7 | worse     |          180 |
| reinforce_extended  |    109630   | 104786   | 114400   | better    |          180 |
| reinforce_extendedF |    117514   | 113055   | 121970   | better    |          180 |
| reinforce_lab       |    106613   | 101718   | 111371   | better    |          180 |
| reinforce_original  |    106292   | 101259   | 111253   | better    |          180 |
| smart               |    115259   | 110630   | 119867   | better    |          180 |
| threshold           |    111031   | 106335   | 115698   | better    |          180 |

## 5. Pre-registered Criterion 1: Beat BOTH `fixed` and `threshold` in >= 4/6 scenarios
- **dqn_all**: 0/6 scenarios -> **FAIL** (none)
- **dqn_double**: 1/6 scenarios -> **FAIL** (satout)
- **dqn_dqn**: 0/6 scenarios -> **FAIL** (none)
- **dqn_dueling**: 0/6 scenarios -> **FAIL** (none)
- **dqn_per**: 0/6 scenarios -> **FAIL** (none)
- **reinforce_extended**: 1/6 scenarios -> **FAIL** (satout)
- **reinforce_extendedF**: 6/6 scenarios -> **PASS** (cloudy, heatwave, normal, price2x, pumpfail, satout)
- **reinforce_lab**: 1/6 scenarios -> **FAIL** (satout)
- **reinforce_original**: 1/6 scenarios -> **FAIL** (satout)

## 6. Pre-registered Criterion 3: DQN ablation ranking with 95% CIs (leader = `dqn_dueling`)
Ranking by mean reward across training seeds; paired bootstrap CI of `leader - variant` over episodes (CI crossing 0 = statistically indistinguishable).

| variant    |   variant_mean |   variant_sd_seeds |   mean_diff |   ci_lo |   ci_hi | verdict            |   n_episodes |
|:-----------|---------------:|-------------------:|------------:|--------:|--------:|:-------------------|-------------:|
| dqn_dqn    |       -24455.4 |              833.7 |       155.3 |  -319.8 |   635   | tie (inconclusive) |          180 |
| dqn_double |       -24877.7 |             1386.8 |       577.6 |   -58.4 |  1272.7 | tie (inconclusive) |          180 |
| dqn_all    |       -25934.8 |              514.4 |      1634.8 |   785.7 |  2541.4 | leader better      |          180 |
| dqn_per    |       -26074.4 |             1238.6 |      1774.3 |  1018   |  2576.7 | leader better      |          180 |

- **Criterion 3 verdict:** `dqn_dueling` is statistically tied with `dqn_dqn`, `dqn_double`; it is separated from the remaining variants.

## 7. DQN Ablation Summary
| variant     |   reward |    cost |   grid_kwh |   pv_share |   wstress |   nstress |   wds |   water_m3 |   viol |   yield_index |   reward_sd_seeds |   n_seeds |   water_saving_pct |
|:------------|---------:|--------:|-----------:|-----------:|----------:|----------:|------:|-----------:|-------:|--------------:|------------------:|----------:|-------------------:|
| dqn_dueling | -24300.1 | 3081.4  |    1290.57 |       0.72 |      0.04 |      2.7  |  0.97 |    34318.5 |   0.87 |         44.94 |           1740.03 |         5 |              52.17 |
| dqn_dqn     | -24455.4 | 2259.15 |    1272.5  |       0.73 |      0.03 |      2.89 |  0.97 |    32888.1 |   0.11 |         44.73 |            833.75 |         5 |              54.17 |
| dqn_double  | -24877.7 | 1894.03 |    1132.49 |       0.74 |      0.06 |      2.9  |  0.96 |    32995   |   0.41 |         44.68 |           1386.85 |         5 |              53.99 |
| dqn_all     | -25934.8 | 2430.19 |    1307.8  |       0.75 |      0.08 |      2.92 |  0.94 |    32303.7 |   0.9  |         44.65 |            514.41 |         5 |              54.95 |
| dqn_per     | -26074.4 | 1843.4  |    1107.14 |       0.77 |      0.07 |      3.05 |  0.95 |    32380.6 |   0.16 |         44.51 |           1238.58 |         5 |              54.84 |

