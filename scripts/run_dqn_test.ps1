# Run ONCE after the Wed 9/12 checkpoint freeze to evaluate frozen DQN on the held-out TEST split.
# Usage:
#   .\scripts\run_dqn_test.ps1                # Evaluates frozen representative variant (dqn_dueling, 5 seeds -> 1,800 eps)
#   .\scripts\run_dqn_test.ps1 -AllAblation   # Evaluates all 5 DQN ablation variants (25 checkpoints -> 9,000 eps)
param(
    [switch]$AllAblation,
    [switch]$WithBaselines
)

$ErrorActionPreference = "Stop"
$Out = "results\dqn\results_dqn.jsonl"
if (Test-Path $Out) { Remove-Item $Out -Force }

$Variants = if ($AllAblation) { @("dqn", "double", "dueling", "per", "all") } else { @("dueling") }

foreach ($v in $Variants) {
    foreach ($s in 0..4) {
        $ckpt = "results\dqn\dqn_${v}_s${s}_best.pt"
        Write-Host "Running test eval: dqn_${v} seed=${s}..."
        python eval.py --algo dqn --ckpt $ckpt --variant "dqn_${v}" --train_seed $s --split test --final --out $Out
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
}

if ($WithBaselines) {
    $OutAll = "results\dqn\eval_dqn_test_with_baselines.jsonl"
    Copy-Item $Out $OutAll -Force
    foreach ($b in @("fixed", "threshold", "smart", "random")) {
        python eval.py --algo $b --split test --final --out $OutAll
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
    python scripts\report_stats_and_plots.py $OutAll --curves_root results --ref smart --out_dir results\report_assets_test
}

Write-Host "Done! Test results written to $Out"
