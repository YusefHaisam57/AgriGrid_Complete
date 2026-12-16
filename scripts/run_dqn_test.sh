#!/usr/bin/env bash
# Run ONCE after the Wed 9/12 checkpoint freeze to evaluate frozen DQN on the held-out TEST split.
# Evaluates representative variant (dqn_dueling) by default, or all 5 variants if ALL_ABLATION=1.
set -euo pipefail

OUT="results/dqn/results_dqn.jsonl"
rm -f "$OUT"

if [ "${ALL_ABLATION:-0}" = "1" ]; then
  VARIANTS="dqn double dueling per all"
else
  VARIANTS="dueling"
fi

for v in $VARIANTS; do
  for s in 0 1 2 3 4; do
    python eval.py \
      --algo dqn \
      --ckpt "results/dqn/dqn_${v}_s${s}_best.pt" \
      --variant "dqn_${v}" \
      --train_seed "$s" \
      --split test \
      --final \
      --out "$OUT"
  done
done

echo "Saved frozen DQN test results to $OUT"
