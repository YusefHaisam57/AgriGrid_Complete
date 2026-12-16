## Overall (mean reward over all episodes; for learned models: mean over training seeds, sd across seeds)
| variant         |    reward |      cost |   grid_kwh |   pv_share |   wstress |   nstress |   wds |   water_m3 |   viol |   yield_index |   reward_sd_seeds |   n_seeds |
|:----------------|----------:|----------:|-----------:|-----------:|----------:|----------:|------:|-----------:|-------:|--------------:|------------------:|----------:|
| smart           |  -13998.1 |   7343.29 |    3209.15 |       0.54 |      0    |      0.89 |  1    |    33183.5 |   0    |         46.97 |              0    |         1 |
| threshold       |  -18225.5 |  10839.3  |    3727.83 |       0.58 |      0    |      0.98 |  1    |    31436.3 |   0    |         46.85 |              0    |         1 |
| q_plain_M_macro |  -20176.1 |   8724.07 |    2440.81 |       0.62 |      0.12 |      1.1  |  0.99 |    35791.6 |   4.51 |         46.63 |           1007.26 |         5 |
| dqn_all         |  -32266.4 |   4595.2  |    2213.9  |       0.74 |      0.22 |      3.07 |  0.83 |    32350   |   2.96 |         44.47 |              0    |         1 |
| q_plain_A       |  -42326.6 |  15429.4  |    4444.84 |       0.56 |      0.63 |      1.59 |  0.98 |    34259.5 |  20.74 |         45.6  |          16910.6  |         5 |
| q_plain_B       |  -43030.7 |  13351    |    4030.75 |       0.59 |      0.74 |      1.46 |  0.97 |    35339   |  30.61 |         45.72 |          22594.2  |         5 |
| q_plain_C       |  -49009.2 |  13781.8  |    4346.93 |       0.57 |      0.89 |      1.88 |  0.96 |    35110.3 |  28.31 |         45.11 |           5932.39 |         5 |
| fixed           | -129257   |  33211    |   15210.7  |       0.52 |      0.15 |     10.49 |  0.96 |    72655.1 |  24.83 |         36.88 |              0    |         1 |
| random          | -193696   | 151508    |   50344.4  |       0.23 |      0    |      0.01 |  1    |   115912   | 126.04 |         47.92 |              0    |         1 |

## Mean reward per scenario
| variant         |   cloudy |   heatwave |   normal |   price2x |   pumpfail |   satout |
|:----------------|---------:|-----------:|---------:|----------:|-----------:|---------:|
| dqn_all         |   -34890 |     -43543 |   -27581 |    -32676 |     -30611 |   -24297 |
| fixed           |  -148679 |     -99248 |  -132732 |   -159483 |    -102667 |  -132732 |
| q_plain_A       |   -45119 |     -39850 |   -31934 |    -37466 |     -57463 |   -42127 |
| q_plain_B       |   -44057 |     -32098 |   -27146 |    -89464 |     -30103 |   -35315 |
| q_plain_C       |   -43231 |     -29642 |   -28322 |    -98777 |     -52185 |   -41897 |
| q_plain_M_macro |   -21310 |     -17897 |   -13801 |    -16227 |     -28169 |   -23652 |
| random          |  -196616 |    -177275 |  -179869 |   -261629 |    -167156 |  -179633 |
| smart           |   -16469 |     -13388 |   -10231 |    -12969 |      -9364 |   -21568 |
| threshold       |   -21590 |     -17888 |   -13071 |    -18190 |     -14258 |   -24356 |

## Paired difference in reward vs smart (positive = better), bootstrap 95% CI over episodes
| variant         |   mean_diff |     ci_lo |     ci_hi | verdict   |   n_episodes |
|:----------------|------------:|----------:|----------:|:----------|-------------:|
| dqn_all         |    -18268.3 |  -21357.7 |  -15271.4 | worse     |          180 |
| fixed           |   -115259   | -119788   | -110440   | worse     |          180 |
| q_plain_A       |    -28328.5 |  -33681.5 |  -23518.7 | worse     |          180 |
| q_plain_B       |    -29032.6 |  -34235.8 |  -24311.6 | worse     |          180 |
| q_plain_C       |    -35011   |  -42590.7 |  -28525.2 | worse     |          180 |
| q_plain_M_macro |     -6178   |   -8392.4 |   -4388.1 | worse     |          180 |
| random          |   -179698   | -184897   | -174765   | worse     |          180 |
| threshold       |     -4227.3 |   -4583.9 |   -3879.2 | worse     |          180 |

## Water saving % vs fixed schedule (same episodes)
|                 |   water_saving_pct |
|:----------------|-------------------:|
| dqn_all         |               54.9 |
| q_plain_A       |               52.5 |
| q_plain_B       |               50.8 |
| q_plain_C       |               51.3 |
| q_plain_M_macro |               50.2 |
| random          |              -57.8 |
| smart           |               53.7 |
| threshold       |               56.1 |

## Pre-registered criterion 1: beat BOTH fixed schedule and moisture threshold in >= 4 of 6 scenarios (mean reward)
- dqn_all: 1/6 scenarios -> FAIL
- q_plain_A: 0/6 scenarios -> FAIL
- q_plain_B: 0/6 scenarios -> FAIL
- q_plain_C: 0/6 scenarios -> FAIL
- q_plain_M_macro: 3/6 scenarios -> FAIL
