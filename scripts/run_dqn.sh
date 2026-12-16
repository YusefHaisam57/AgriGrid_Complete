#!/usr/bin/env bash
# Jana + Donya: 5 variants x 5 seeds = 25 runs (~20-30 min each on one CPU core). Split by variant/seed across your two machines:
#   VARIANTS="dqn double dueling" bash scripts/run_dqn.sh      (Jana)      VARIANTS="per all" bash scripts/run_dqn.sh   (Donya)
cd "$(dirname "$0")/.."; mkdir -p results/logs; JOBS=${JOBS:-2}; VARIANTS=${VARIANTS:-"dqn double dueling per all"}
for s in 0 1 2 3 4; do for v in $VARIANTS; do
  echo "python3 -m algos.dqn.train_dqn --variant $v --train_seed $s > results/logs/dqn_${v}_s$s.log 2>&1"
done; done | xargs -P $JOBS -I{} bash -c "{}"
