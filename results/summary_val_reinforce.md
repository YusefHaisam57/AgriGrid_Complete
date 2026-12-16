## Overall (mean reward over all episodes; for learned models: mean over training seeds, sd across seeds)
| variant             |    reward |      cost |   grid_kwh |   pv_share |   wstress |   nstress |   wds |   water_m3 |   viol |   yield_index |   reward_sd_seeds |   n_seeds |
|:--------------------|----------:|----------:|-----------:|-----------:|----------:|----------:|------:|-----------:|-------:|--------------:|------------------:|----------:|
| reinforce_extendedF |  -11743   |   6454.58 |    2380.23 |       0.62 |      0.04 |      0.59 |  0.98 |    34297   |   0.22 |         47.26 |           1223.24 |         5 |
| smart               |  -13998.1 |   7343.29 |    3209.15 |       0.54 |      0    |      0.89 |  1    |    33183.5 |   0    |         46.97 |              0    |         1 |
| threshold           |  -18225.5 |  10839.3  |    3727.83 |       0.58 |      0    |      0.98 |  1    |    31436.3 |   0    |         46.85 |              0    |         1 |
| reinforce_extended  |  -19626.6 |   9428.62 |    3530.03 |       0.57 |      0.33 |      0.43 |  0.83 |    37339.9 |   0.11 |         47.13 |           1861.83 |         5 |
| reinforce_lab       |  -22643.5 |   9112.67 |    3597.13 |       0.59 |      0.38 |      0.73 |  0.83 |    37771.5 |   1.03 |         46.77 |           2123.21 |         5 |
| reinforce_original  |  -22965   |  10908.4  |    4052.32 |       0.58 |      0.44 |      0.42 |  0.79 |    36542   |   0.16 |         47.02 |           4460.51 |         5 |
| fixed               | -129257   |  33211    |   15210.7  |       0.52 |      0.15 |     10.49 |  0.96 |    72655.1 |  24.83 |         36.88 |              0    |         1 |
| random              | -193696   | 151508    |   50344.4  |       0.23 |      0    |      0.01 |  1    |   115912   | 126.04 |         47.92 |              0    |         1 |

## Mean reward per scenario
| variant             |   cloudy |   heatwave |   normal |   price2x |   pumpfail |   satout |
|:--------------------|---------:|-----------:|---------:|----------:|-----------:|---------:|
| fixed               |  -148679 |     -99248 |  -132732 |   -159483 |    -102667 |  -132732 |
| random              |  -196616 |    -177275 |  -179869 |   -261629 |    -167156 |  -179633 |
| reinforce_extended  |   -28799 |     -22134 |   -15318 |    -20801 |     -15735 |   -14973 |
| reinforce_extendedF |   -17149 |     -11731 |    -9649 |    -10964 |     -10213 |   -10751 |
| reinforce_lab       |   -32092 |     -24267 |   -17152 |    -22908 |     -20468 |   -18974 |
| reinforce_original  |   -28436 |     -27944 |   -19552 |    -24811 |     -18682 |   -18366 |
| smart               |   -16469 |     -13388 |   -10231 |    -12969 |      -9364 |   -21568 |
| threshold           |   -21590 |     -17888 |   -13071 |    -18190 |     -14258 |   -24356 |

## Paired difference in reward vs smart (positive = better), bootstrap 95% CI over episodes
| variant             |   mean_diff |     ci_lo |     ci_hi | verdict   |   n_episodes |
|:--------------------|------------:|----------:|----------:|:----------|-------------:|
| fixed               |   -115259   | -119788   | -110440   | worse     |          180 |
| random              |   -179698   | -184897   | -174765   | worse     |          180 |
| reinforce_extended  |     -5628.5 |   -7137.3 |   -4137.7 | worse     |          180 |
| reinforce_extendedF |      2255.1 |    1179.5 |    3315.1 | better    |          180 |
| reinforce_lab       |     -8645.4 |  -10178.3 |   -7242.3 | worse     |          180 |
| reinforce_original  |     -8966.9 |  -10428.3 |   -7533.3 | worse     |          180 |
| threshold           |     -4227.3 |   -4583.9 |   -3879.2 | worse     |          180 |

## Water saving % vs fixed schedule (same episodes)
|                     |   water_saving_pct |
|:--------------------|-------------------:|
| random              |              -57.8 |
| reinforce_extended  |               47.8 |
| reinforce_extendedF |               52.1 |
| reinforce_lab       |               47.3 |
| reinforce_original  |               48.9 |
| smart               |               53.7 |
| threshold           |               56.1 |

## Pre-registered criterion 1: beat BOTH fixed schedule and moisture threshold in >= 4 of 6 scenarios (mean reward)
- reinforce_extended: 1/6 scenarios -> FAIL
- reinforce_extendedF: 6/6 scenarios -> PASS
- reinforce_lab: 1/6 scenarios -> FAIL
- reinforce_original: 1/6 scenarios -> FAIL
