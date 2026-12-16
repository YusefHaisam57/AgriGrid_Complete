## Overall (mean reward over all episodes; for learned models: mean over training seeds, sd across seeds)
| variant                  |    reward |     cost |   grid_kwh |   pv_share |   wstress |   nstress |   wds |   water_m3 |   viol |   yield_index |   reward_sd_seeds |   n_seeds |
|:-------------------------|----------:|---------:|-----------:|-----------:|----------:|----------:|------:|-----------:|-------:|--------------:|------------------:|----------:|
| smart                    |  -13998.1 |  7343.29 |    3209.15 |       0.54 |      0    |      0.89 |  1    |    33183.5 |   0    |         46.97 |                 0 |         1 |
| threshold                |  -18225.5 | 10839.3  |    3727.83 |       0.58 |      0    |      0.98 |  1    |    31436.3 |   0    |         46.85 |                 0 |         1 |
| all_lr3e4_t500_eps005    |  -27395.4 |  3694.66 |    1796.61 |       0.7  |      0.07 |      2.88 |  0.97 |    35941.7 |   2.48 |         44.71 |                 0 |         1 |
| all_lr1e3_t500_eps005    |  -28593.2 |  3001.06 |    2110.21 |       0.62 |      0.11 |      3.15 |  0.92 |    31011.6 |   0.01 |         44.4  |                 0 |         1 |
| dqn_lr3e4_t500_eps005    |  -30928.5 |  2686.69 |    1959.68 |       0.66 |      0.13 |      3.37 |  0.93 |    34758.8 |   1.22 |         44.11 |                 0 |         1 |
| all_lr3e4_t500_g995_e005 |  -33873.4 |   604.33 |     455.69 |       0.73 |      0.51 |      3.21 |  0.89 |    31715.6 |   0    |         44.07 |                 0 |         1 |
| fixed                    | -129257   | 33211    |   15210.7  |       0.52 |      0.15 |     10.49 |  0.96 |    72655.1 |  24.83 |         36.88 |                 0 |         1 |

## Mean reward per scenario
| variant                  |   cloudy |   heatwave |   normal |   price2x |   pumpfail |   satout |
|:-------------------------|---------:|-----------:|---------:|----------:|-----------:|---------:|
| all_lr1e3_t500_eps005    |   -32944 |     -27966 |   -26011 |    -30468 |     -26582 |   -27589 |
| all_lr3e4_t500_eps005    |   -34752 |     -25847 |   -26155 |    -25976 |     -22392 |   -29251 |
| all_lr3e4_t500_g995_e005 |   -46079 |     -36180 |   -28188 |    -26821 |     -37203 |   -28769 |
| dqn_lr3e4_t500_eps005    |   -40984 |     -31706 |   -27819 |    -27491 |     -30076 |   -27495 |
| fixed                    |  -148679 |     -99248 |  -132732 |   -159483 |    -102667 |  -132732 |
| smart                    |   -16469 |     -13388 |   -10231 |    -12969 |      -9364 |   -21568 |
| threshold                |   -21590 |     -17888 |   -13071 |    -18190 |     -14258 |   -24356 |

## Paired difference in reward vs smart (positive = better), bootstrap 95% CI over episodes
| variant                  |   mean_diff |     ci_lo |     ci_hi | verdict   |   n_episodes |
|:-------------------------|------------:|----------:|----------:|:----------|-------------:|
| all_lr1e3_t500_eps005    |    -14595.1 |  -16506.4 |  -12680.6 | worse     |          180 |
| all_lr3e4_t500_eps005    |    -13397.3 |  -15570.2 |  -11371.8 | worse     |          180 |
| all_lr3e4_t500_g995_e005 |    -19875.3 |  -23200.1 |  -16698.3 | worse     |          180 |
| dqn_lr3e4_t500_eps005    |    -16930.3 |  -19397.9 |  -14562.2 | worse     |          180 |
| fixed                    |   -115259   | -119788   | -110440   | worse     |          180 |
| threshold                |     -4227.3 |   -4583.9 |   -3879.2 | worse     |          180 |

## Water saving % vs fixed schedule (same episodes)
|                          |   water_saving_pct |
|:-------------------------|-------------------:|
| all_lr1e3_t500_eps005    |               56.7 |
| all_lr3e4_t500_eps005    |               49.9 |
| all_lr3e4_t500_g995_e005 |               55.8 |
| dqn_lr3e4_t500_eps005    |               51.4 |
| smart                    |               53.7 |
| threshold                |               56.1 |

## Pre-registered criterion 1: beat BOTH fixed schedule and moisture threshold in >= 4 of 6 scenarios (mean reward)
- all_lr1e3_t500_eps005: 0/6 scenarios -> FAIL
- all_lr3e4_t500_eps005: 0/6 scenarios -> FAIL
- all_lr3e4_t500_g995_e005: 0/6 scenarios -> FAIL
- dqn_lr3e4_t500_eps005: 0/6 scenarios -> FAIL
