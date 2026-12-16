## Overall (mean reward over all episodes; for learned models: mean over training seeds, sd across seeds)
| variant     |    reward |     cost |   grid_kwh |   pv_share |   wstress |   nstress |   wds |   water_m3 |   viol |   yield_index |   reward_sd_seeds |   n_seeds |
|:------------|----------:|---------:|-----------:|-----------:|----------:|----------:|------:|-----------:|-------:|--------------:|------------------:|----------:|
| smart       |  -13998.1 |  7343.29 |    3209.15 |       0.54 |      0    |      0.89 |  1    |    33183.5 |   0    |         46.97 |                 0 |         1 |
| threshold   |  -18225.5 | 10839.3  |    3727.83 |       0.58 |      0    |      0.98 |  1    |    31436.3 |   0    |         46.85 |                 0 |         1 |
| dqn_dqn     |  -24696.3 |  2573.25 |     977.73 |       0.71 |      0.04 |      2.83 |  0.96 |    34419.1 |   0.2  |         44.84 |                 0 |         1 |
| dqn_dueling |  -24696.9 |  2191.6  |    1063.67 |       0.77 |      0.13 |      2.68 |  0.93 |    32574.1 |   0.3  |         44.87 |                 0 |         1 |
| dqn_all     |  -26032.7 |  1769.49 |    1222.55 |       0.75 |      0.03 |      3.13 |  0.96 |    32341.4 |   1.56 |         44.44 |                 0 |         1 |
| dqn_double  |  -26705.9 |  1540.77 |     922.21 |       0.76 |      0.19 |      2.91 |  0.89 |    32097.3 |   0    |         44.62 |                 0 |         1 |
| dqn_per     |  -28244.8 |  1437.93 |     978.36 |       0.81 |      0.14 |      3.23 |  0.94 |    31686   |   0.02 |         44.3  |                 0 |         1 |
| fixed       | -129257   | 33211    |   15210.7  |       0.52 |      0.15 |     10.49 |  0.96 |    72655.1 |  24.83 |         36.88 |                 0 |         1 |

## Mean reward per scenario
| variant     |   cloudy |   heatwave |   normal |   price2x |   pumpfail |   satout |
|:------------|---------:|-----------:|---------:|----------:|-----------:|---------:|
| dqn_all     |   -29619 |     -26180 |   -24163 |    -25016 |     -27075 |   -24143 |
| dqn_double  |   -37185 |     -27246 |   -22464 |    -23687 |     -25807 |   -23846 |
| dqn_dqn     |   -26018 |     -23819 |   -21624 |    -28350 |     -23039 |   -25328 |
| dqn_dueling |   -31478 |     -23653 |   -21417 |    -22790 |     -26023 |   -22820 |
| dqn_per     |   -33227 |     -30823 |   -27741 |    -24755 |     -25998 |   -26925 |
| fixed       |  -148679 |     -99248 |  -132732 |   -159483 |    -102667 |  -132732 |
| smart       |   -16469 |     -13388 |   -10231 |    -12969 |      -9364 |   -21568 |
| threshold   |   -21590 |     -17888 |   -13071 |    -18190 |     -14258 |   -24356 |

## Paired difference in reward vs smart (positive = better), bootstrap 95% CI over episodes
| variant     |   mean_diff |     ci_lo |     ci_hi | verdict   |   n_episodes |
|:------------|------------:|----------:|----------:|:----------|-------------:|
| dqn_all     |    -12034.6 |  -13926.8 |  -10138.8 | worse     |          180 |
| dqn_double  |    -12707.8 |  -14785.7 |  -10680.8 | worse     |          180 |
| dqn_dqn     |    -10698.1 |  -12295.7 |   -9189.3 | worse     |          180 |
| dqn_dueling |    -10698.8 |  -12813.7 |   -8738.2 | worse     |          180 |
| dqn_per     |    -14246.7 |  -16462.1 |  -12094.2 | worse     |          180 |
| fixed       |   -115259   | -119788   | -110440   | worse     |          180 |
| threshold   |     -4227.3 |   -4583.9 |   -3879.2 | worse     |          180 |

## Water saving % vs fixed schedule (same episodes)
|             |   water_saving_pct |
|:------------|-------------------:|
| dqn_all     |               54.9 |
| dqn_double  |               55.2 |
| dqn_dqn     |               52.1 |
| dqn_dueling |               54.6 |
| dqn_per     |               55.8 |
| smart       |               53.7 |
| threshold   |               56.1 |

## Pre-registered criterion 1: beat BOTH fixed schedule and moisture threshold in >= 4 of 6 scenarios (mean reward)
- dqn_all: 1/6 scenarios -> FAIL
- dqn_double: 1/6 scenarios -> FAIL
- dqn_dqn: 0/6 scenarios -> FAIL
- dqn_dueling: 1/6 scenarios -> FAIL
- dqn_per: 0/6 scenarios -> FAIL
