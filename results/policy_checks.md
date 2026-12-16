## D) targeting the driest sector (validation, 180 episodes)
| policy | irrigation hours aimed at the driest sector (chance 25%) | steps with a sector < 50% moisture | irrigates when stressed | aims at driest when stressed |
|---|---:|---:|---:|---:|
| extended 0 | 25% | 20111 | 29% | 7% |
| extended 1 | 24% | 31339 | 28% | 7% |
| extended 2 | 25% | 17023 | 28% | 7% |
| extended 3 | 26% | 24272 | 27% | 7% |
| extended 4 | 25% | 16742 | 29% | 7% |
| smart rule | 97% | 0 | 0% | 0% |

## E) sampling noise (same checkpoint, different sampling seed; validation mean reward)
| checkpoint | seed 12345 (official) | seed 1 | seed 2 | seed 3 | spread (max-min) |
|---|---:|---:|---:|---:|---:|
| extended 0 | -20949 | -21567 | -22537 | -21667 | 1587 |
| extended 1 | -21882 | -20539 | -21081 | -21796 | 1344 |
| extended 2 | -17625 | -17259 | -16436 | -18228 | 1792 |
| extended 3 | -17896 | -17605 | -19111 | -18115 | 1505 |
| extended 4 | -19781 | -18668 | -20139 | -19157 | 1472 |
