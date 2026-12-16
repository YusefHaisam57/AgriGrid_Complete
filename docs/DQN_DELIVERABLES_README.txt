AgriGrid — Jana & Donya Deliverables (DQN + Sweeps + Stats/Plots + Report & Slides)
====================================================================================

1. Code:
   - algos/dqn/train_dqn.py            : DQN, Double, Dueling, PER (SumTree + NumPy greedy speedup)
   - scripts/report_stats_and_plots.py : Unified stats, 95% bootstrap CIs, Criterion 1 & 3, & 6 charts
   - scripts/run_dqn_test.sh           : Ready-to-run bash script for frozen TEST evaluation
   - scripts/run_dqn_test.ps1          : Ready-to-run PowerShell script for frozen TEST evaluation

2. Trained Weights & Curves (5 variants x 5 seeds = 25 runs, 5,000 episodes each):
   - results/dqn/*_best.pt, *_final.pt (50 checkpoints)
   - results/dqn/*_curve.json          (25 training/val learning curves)
   - results/dqn/results_dqn_val.jsonl (4,500 paired validation episodes, unified schema)
   - results/dqn/eval_dqn_val_with_baselines.jsonl (5,220 episodes: 25 DQN + 4 baselines)
   - results/dqn/FREEZE_MANIFEST.json  (dqn_dueling selected on point estimate; note Criterion 3 tie with dqn_dqn)

3. Hyperparameter Sweeps (train/val only):
   - results/dqn_sweep/summary_sweep_val.md & summary_sweep2_val.md + sweep checkpoints

4. Statistical Tables & Figures (Validation):
   - results/report_assets_val/tables_summary.md
   - results/report_assets_val/dqn_ablation.csv, overall_metrics.csv, per_seed_dqn.csv
   - results/report_assets_val/reward_decomposition.csv, scenario_metrics_breakdown.csv
   - results/report_assets_val/bootstrap_vs_*.csv, criterion3_dqn_ranking.csv, fig1..fig6.png

5. Report & Presentation Slides:
   - docs/AgriGrid_DQN_Report.html  (open in browser & Print -> Save as PDF)
   - docs/AgriGrid_DQN_Report.md
   - docs/AgriGrid_Slides.html      (interactive 16:9 presentation, arrow keys / Print to PDF)
   - docs/AgriGrid_Presentation_Slides.md
   - docs/DQN_Freeze_Selection.md

6. Post-Freeze Commands (Freeze: Wed 9/12 | Test run: Thu 10/12 — DO NOT run test earlier):
   - Recommended (runs dqn_dueling s0..s4 on test -> results/dqn/results_dqn.jsonl):
       bash scripts/run_dqn_test.sh
     (or to run all 5 ablation variants x 5 seeds: ALL_ABLATION=1 bash scripts/run_dqn_test.sh)
     (or on Windows PowerShell: .\scripts\run_dqn_test.ps1)

   - Equivalent manual bash loop (if needed):
       for s in 0 1 2 3 4; do
         python eval.py --algo dqn --ckpt "results/dqn/dqn_dueling_s${s}_best.pt" --variant dqn_dueling --train_seed "$s" --split test --final --out results/dqn/results_dqn.jsonl
       done

   - Regenerate combined stats & all 6 figures once Q-learning & REINFORCE JSONLs are ready:
       python scripts/report_stats_and_plots.py results/eval_test.jsonl --curves_root results --ref smart --out_dir results/report_assets_test
