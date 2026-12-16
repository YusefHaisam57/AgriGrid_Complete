## D) targeting the driest sector (validation, 180 episodes)
| policy | irrigation hours aimed at the driest sector (chance 25%) | steps with a sector < 50% moisture | irrigates when stressed | aims at driest when stressed |
|---|---:|---:|---:|---:|
| extended 0 | 61% | 5722 | 31% | 17% |
| extended 1 | 47% | 834 | 34% | 17% |
| extended 2 | 51% | 4408 | 29% | 14% |
| extended 3 | 57% | 2244 | 34% | 19% |
| extended 4 | 60% | 2562 | 30% | 17% |
| smart rule | 97% | 0 | 0% | 0% |

## E) sampling noise (same checkpoint, different sampling seed; validation mean reward)
| checkpoint | seed 12345 (official) | seed 1 | seed 2 | seed 3 | spread (max-min) |
|---|---:|---:|---:|---:|---:|
| extended 0 | -11363 | -12051 | -12177 | -11851 | 814 |
| extended 1 | -12478 | -12816 | -12285 | -12621 | 531 |
| extended 2 | -10913 | -12447 | -10587 | -11198 | 1860 |
| extended 3 | -13480 | -12537 | -12998 | -13686 | 1149 |
| extended 4 | -10481 | -10719 | -10614 | -10445 | 275 |
