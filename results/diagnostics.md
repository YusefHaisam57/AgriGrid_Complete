## A) stochastic vs greedy deployment (extended, best checkpoints, validation mean reward)
| seed | stochastic | greedy |
|---|---:|---:|
| 0 | -20949 | -434495 |
| 1 | -21882 | -311705 |
| 2 | -17625 | -326209 |
| 3 | -17896 | -287256 |
| 4 | -19781 | -288899 |

## B) best vs final checkpoint (validation mean reward over 180 episodes)
| run | best (selected on 36 val episodes) | final (episode 5000) | best - final |
|---|---:|---:|---:|
| extended s0 | -20949 | -21291 | +342 |
| extended s1 | -21882 | -34966 | +13084 |
| extended s2 | -17625 | -26311 | +8686 |
| extended s3 | -17896 | -19513 | +1617 |
| extended s4 | -19781 | -21425 | +1644 |
| lab s0 | -21459 | -25492 | +4033 |
| lab s1 | -20962 | -30986 | +10025 |
| lab s2 | -26261 | -33616 | +7355 |
| lab s3 | -22733 | -20551 | -2181 |
| lab s4 | -21803 | -26010 | +4206 |
| original s0 | -21445 | -22357 | +912 |
| original s1 | -18357 | -25687 | +7330 |
| original s2 | -20553 | -28882 | +8329 |
| original s3 | -29857 | -503930 | +474073 |
| original s4 | -24613 | -24851 | +238 |

## C) behaviour (validation, all 180 episodes x 720 steps)
| policy | pump off | pump low | pump high | irrigate hours | fertilise hours | sector shares S1/S2/S3/S4 | mean entropy (nats, max 3.30) | distinct actions |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| extended 0 | 0.36 | 0.40 | 0.24 | 0.24 | 0.030 | 0.24/0.24/0.26/0.26 | 1.86 | 27 |
| extended 1 | 0.29 | 0.63 | 0.08 | 0.24 | 0.028 | 0.23/0.23/0.30/0.25 | 1.59 | 27 |
| extended 2 | 0.28 | 0.59 | 0.13 | 0.25 | 0.027 | 0.23/0.24/0.26/0.27 | 1.70 | 27 |
| extended 3 | 0.06 | 0.69 | 0.26 | 0.23 | 0.022 | 0.27/0.24/0.24/0.25 | 1.45 | 27 |
| extended 4 | 0.41 | 0.45 | 0.14 | 0.26 | 0.026 | 0.26/0.22/0.27/0.26 | 1.78 | 27 |
| smart rule | 0.72 | 0.17 | 0.11 | 0.22 | 0.023 | 0.26/0.25/0.24/0.26 | - | 27 |
