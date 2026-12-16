## Overall (mean reward over all episodes; for learned models: mean over training seeds, sd across seeds)
| variant    |    reward |      cost |   grid_kwh |   pv_share |   wstress |   nstress |   wds |   water_m3 |   viol |   yield_index |   reward_sd_seeds |   n_seeds |
|:-----------|----------:|----------:|-----------:|-----------:|----------:|----------:|------:|-----------:|-------:|--------------:|------------------:|----------:|
| smart      |  -13998.1 |   7343.29 |    3209.15 |       0.54 |      0    |      0.89 |  1    |    33183.5 |   0    |         46.97 |                 0 |         1 |
| threshold  |  -18225.5 |  10839.3  |    3727.83 |       0.58 |      0    |      0.98 |  1    |    31436.3 |   0    |         46.85 |                 0 |         1 |
| dqn_all    |  -32266.4 |   4595.2  |    2213.9  |       0.74 |      0.22 |      3.07 |  0.83 |    32350   |   2.96 |         44.47 |                 0 |         1 |
| fixed      | -129257   |  33211    |   15210.7  |       0.52 |      0.15 |     10.49 |  0.96 |    72655.1 |  24.83 |         36.88 |                 0 |         1 |
| random     | -193696   | 151508    |   50344.4  |       0.23 |      0    |      0.01 |  1    |   115912   | 126.04 |         47.92 |                 0 |         1 |
| q_double_B | -240512   |  22088.8  |    7696.18 |       0.36 |     10.6  |      2.79 |  0.58 |    31893.8 |  17.04 |         35.01 |                 0 |         1 |

## Mean reward per scenario
| variant    |   cloudy |   heatwave |   normal |   price2x |   pumpfail |   satout |
|:-----------|---------:|-----------:|---------:|----------:|-----------:|---------:|
| dqn_all    |   -34890 |     -43543 |   -27581 |    -32676 |     -30611 |   -24297 |
| fixed      |  -148679 |     -99248 |  -132732 |   -159483 |    -102667 |  -132732 |
| q_double_B |  -203775 |    -288158 |  -219447 |   -231849 |    -294416 |  -205427 |
| random     |  -196616 |    -177275 |  -179869 |   -261629 |    -167156 |  -179633 |
| smart      |   -16469 |     -13388 |   -10231 |    -12969 |      -9364 |   -21568 |
| threshold  |   -21590 |     -17888 |   -13071 |    -18190 |     -14258 |   -24356 |

## Paired difference in reward vs smart (positive = better), bootstrap 95% CI over episodes
| variant    |   mean_diff |     ci_lo |     ci_hi | verdict   |   n_episodes |
|:-----------|------------:|----------:|----------:|:----------|-------------:|
| dqn_all    |    -18268.3 |  -21357.7 |  -15271.4 | worse     |          180 |
| fixed      |   -115259   | -119788   | -110440   | worse     |          180 |
| q_double_B |   -226514   | -252483   | -198891   | worse     |          180 |
| random     |   -179698   | -184897   | -174765   | worse     |          180 |
| threshold  |     -4227.3 |   -4583.9 |   -3879.2 | worse     |          180 |

## Water saving % vs fixed schedule (same episodes)
|            |   water_saving_pct |
|:-----------|-------------------:|
| dqn_all    |               54.9 |
| q_double_B |               56.9 |
| random     |              -57.8 |
| smart      |               53.7 |
| threshold  |               56.1 |

## Pre-registered criterion 1: beat BOTH fixed schedule and moisture threshold in >= 4 of 6 scenarios (mean reward)
- dqn_all: 1/6 scenarios -> FAIL
- q_double_B: 0/6 scenarios -> FAIL
