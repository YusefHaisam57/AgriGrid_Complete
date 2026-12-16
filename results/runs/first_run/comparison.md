## Overall (mean reward over all episodes; for learned models: mean over training seeds, sd across seeds)
| variant             |   reward |     cost |   grid_kwh |   pv_share |   wstress |   nstress |   wds |   water_m3 |   viol |   yield_index |   reward_sd_seeds |   n_seeds |
|:--------------------|---------:|---------:|-----------:|-----------:|----------:|----------:|------:|-----------:|-------:|--------------:|------------------:|----------:|
| reinforce_extendedF | -11362.9 |  5229.34 |    1833.57 |       0.61 |      0.09 |      0.59 |  0.96 |    32485.3 |   0.97 |         47.2  |                 0 |         1 |
| smart               | -13998.1 |  7343.29 |    3209.15 |       0.54 |      0    |      0.89 |  1    |    33183.5 |   0    |         46.97 |                 0 |         1 |
| dqn_dueling         | -21552.3 |  3688.3  |    1309.41 |       0.72 |      0.01 |      2.33 |  0.99 |    35183.2 |   0.84 |         45.37 |                 0 |         1 |
| q_plain_A           | -32191.2 | 14858.8  |    3977.05 |       0.62 |      0.12 |      1.51 |  1    |    34853.1 |  22.91 |         46.23 |                 0 |         1 |

## Mean reward per scenario
| variant             |   cloudy |   heatwave |   normal |   price2x |   pumpfail |   satout |
|:--------------------|---------:|-----------:|---------:|----------:|-----------:|---------:|
| dqn_dueling         |   -25669 |     -21419 |   -18155 |    -20033 |     -19077 |   -24960 |
| q_plain_A           |   -39175 |     -26402 |   -27294 |    -31360 |     -35261 |   -33655 |
| reinforce_extendedF |   -16761 |     -10873 |    -8091 |    -10815 |     -11469 |   -10168 |
| smart               |   -16469 |     -13388 |   -10231 |    -12969 |      -9364 |   -21568 |

## Paired difference in reward vs smart (positive = better), bootstrap 95% CI over episodes
| variant             |   mean_diff |    ci_lo |    ci_hi | verdict   |   n_episodes |
|:--------------------|------------:|---------:|---------:|:----------|-------------:|
| dqn_dueling         |     -7554.2 |  -8727.2 |  -6427.5 | worse     |          180 |
| q_plain_A           |    -18193.1 | -23414.7 | -13739.2 | worse     |          180 |
| reinforce_extendedF |      2635.3 |   1339.6 |   3844   | better    |          180 |

