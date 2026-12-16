## Overall (mean reward over all episodes; for learned models: mean over training seeds, sd across seeds)
| variant             |    reward |      cost |   grid_kwh |   pv_share |   wstress |   nstress |   wds |   water_m3 |   viol |   yield_index |   reward_sd_seeds |   n_seeds |
|:--------------------|----------:|----------:|-----------:|-----------:|----------:|----------:|------:|-----------:|-------:|--------------:|------------------:|----------:|
| reinforce_extendedF |  -11743   |   6454.58 |    2380.23 |       0.62 |      0.04 |      0.59 |  0.98 |    34297   |   0.22 |         47.26 |           1223.24 |         5 |
| smart               |  -13998.1 |   7343.29 |    3209.15 |       0.54 |      0    |      0.89 |  1    |    33183.5 |   0    |         46.97 |              0    |         1 |
| threshold           |  -18225.5 |  10839.3  |    3727.83 |       0.58 |      0    |      0.98 |  1    |    31436.3 |   0    |         46.85 |              0    |         1 |
| reinforce_extended  |  -19626.6 |   9428.62 |    3530.03 |       0.57 |      0.33 |      0.43 |  0.83 |    37339.9 |   0.11 |         47.13 |           1861.83 |         5 |
| reinforce_lab       |  -22643.5 |   9112.67 |    3597.13 |       0.59 |      0.38 |      0.73 |  0.83 |    37771.5 |   1.03 |         46.77 |           2123.21 |         5 |
| reinforce_original  |  -22965   |  10908.4  |    4052.32 |       0.58 |      0.44 |      0.42 |  0.79 |    36542   |   0.16 |         47.02 |           4460.51 |         5 |
| dqn_dueling         |  -24300.1 |   3081.4  |    1290.57 |       0.72 |      0.04 |      2.7  |  0.97 |    34318.5 |   0.87 |         44.94 |           1740.03 |         5 |
| dqn_dqn             |  -24455.4 |   2259.15 |    1272.5  |       0.73 |      0.03 |      2.89 |  0.97 |    32888.1 |   0.11 |         44.73 |            833.75 |         5 |
| dqn_double          |  -24877.7 |   1894.03 |    1132.49 |       0.74 |      0.06 |      2.9  |  0.96 |    32995   |   0.41 |         44.68 |           1386.85 |         5 |
| dqn_all             |  -25934.8 |   2430.19 |    1307.8  |       0.75 |      0.08 |      2.92 |  0.94 |    32303.7 |   0.9  |         44.65 |            514.41 |         5 |
| dqn_per             |  -26074.4 |   1843.4  |    1107.14 |       0.77 |      0.07 |      3.05 |  0.95 |    32380.6 |   0.16 |         44.51 |           1238.58 |         5 |
| fixed               | -129257   |  33211    |   15210.7  |       0.52 |      0.15 |     10.49 |  0.96 |    72655.1 |  24.83 |         36.88 |              0    |         1 |
| random              | -193696   | 151508    |   50344.4  |       0.23 |      0    |      0.01 |  1    |   115912   | 126.04 |         47.92 |              0    |         1 |

## Mean reward per scenario
| variant             |   cloudy |   heatwave |   normal |   price2x |   pumpfail |   satout |
|:--------------------|---------:|-----------:|---------:|----------:|-----------:|---------:|
| dqn_all             |   -30632 |     -26600 |   -22825 |    -24071 |     -26712 |   -24769 |
| dqn_double          |   -29341 |     -24753 |   -22890 |    -23616 |     -24469 |   -24198 |
| dqn_dqn             |   -27866 |     -24180 |   -22444 |    -23820 |     -23796 |   -24627 |
| dqn_dueling         |   -28266 |     -24269 |   -21749 |    -22435 |     -22385 |   -26697 |
| dqn_per             |   -31136 |     -26079 |   -24574 |    -24301 |     -25900 |   -24456 |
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
| dqn_all             |    -11936.7 |  -13656.9 |  -10209.6 | worse     |          180 |
| dqn_double          |    -10879.6 |  -12521.6 |   -9276.2 | worse     |          180 |
| dqn_dqn             |    -10457.2 |  -11904   |   -9022.3 | worse     |          180 |
| dqn_dueling         |    -10301.9 |  -11598.4 |   -9013.2 | worse     |          180 |
| dqn_per             |    -12076.3 |  -13879.2 |  -10348.9 | worse     |          180 |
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
| dqn_all             |               55   |
| dqn_double          |               54   |
| dqn_dqn             |               54.2 |
| dqn_dueling         |               52.2 |
| dqn_per             |               54.8 |
| random              |              -57.8 |
| reinforce_extended  |               47.8 |
| reinforce_extendedF |               52.1 |
| reinforce_lab       |               47.3 |
| reinforce_original  |               48.9 |
| smart               |               53.7 |
| threshold           |               56.1 |

## Pre-registered criterion 1: beat BOTH fixed schedule and moisture threshold in >= 4 of 6 scenarios (mean reward)
- dqn_all: 0/6 scenarios -> FAIL
- dqn_double: 1/6 scenarios -> FAIL
- dqn_dqn: 0/6 scenarios -> FAIL
- dqn_dueling: 0/6 scenarios -> FAIL
- dqn_per: 0/6 scenarios -> FAIL
- reinforce_extended: 1/6 scenarios -> FAIL
- reinforce_extendedF: 6/6 scenarios -> PASS
- reinforce_lab: 1/6 scenarios -> FAIL
- reinforce_original: 1/6 scenarios -> FAIL
