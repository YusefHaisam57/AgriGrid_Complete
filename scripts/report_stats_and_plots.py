"""
AgriGrid Statistical Analysis & Visualization Suite (Donia - Report & Slides Lead).

Generates:
  1. Comprehensive Markdown + CSV tables (8+ unified metrics, mean +/- std across seeds,
     paired 95% bootstrap CIs vs smart & threshold, water saving %, Criterion 1 & 3 checks,
     per-scenario and per-pivot breakdowns, DQN ablation summary).
     Criterion 3 (DQN ablation ranking: top variant vs each other variant, paired 95% bootstrap
     CI; a CI crossing zero = statistically tied) needs >= 2 DQN variants in the input files.
  2. Publication-ready 300-DPI PNG charts for the report and presentation slides.

Usage:
  python scripts/report_stats_and_plots.py results/eval_val.jsonl --out_dir results/report_assets
"""
import argparse
import glob
import json
import os
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

METRICS = [
    "reward", "cost", "grid_kwh", "pv_share",
    "wstress", "nstress", "wds", "water_m3", "viol", "yield_index",
]
KEY = ["scenario", "pivot", "weather_seed"]
BASELINES_SET = {"fixed", "threshold", "smart", "random"}

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "font.size": 10,
})


def boot_ci(d, n=5000, seed=0):
    rng = np.random.default_rng(seed)
    m = len(d)
    bs = d[rng.integers(0, m, (n, m))].mean(axis=1)
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def load_curves(curves_root):
    rows = []
    for path in sorted(glob.glob(os.path.join(curves_root, "*", "*_curve.json"))):
        try:
            data = json.load(open(path, encoding="utf-8"))
        except Exception:
            continue
        tag = data.get("tag", os.path.basename(path).replace("_curve.json", ""))
        m = re.match(r"^(.*)_s(\d+)$", tag)
        variant = m.group(1) if m else tag
        seed = int(m.group(2)) if m else 0
        algo = os.path.basename(os.path.dirname(path))
        for pt in data.get("curve", []):
            rows.append({
                "algo": algo,
                "variant": variant,
                "train_seed": seed,
                "episode": pt["episode"],
                "train_return": pt.get("train_return", np.nan),
                "val_reward": pt.get("val_reward", np.nan),
                "sec": pt.get("sec", np.nan),
            })
    return pd.DataFrame(rows)


def generate_tables(df, ref, out_dir):
    lines = []
    def P(s=""):
        print(s)
        lines.append(s)

    seedmean = df.groupby(["variant", "train_seed"])[METRICS].mean().reset_index()
    tab = seedmean.groupby("variant")[METRICS].mean()
    tab["reward_sd_seeds"] = seedmean.groupby("variant")["reward"].std().fillna(0.0)
    tab["n_seeds"] = seedmean.groupby("variant")["train_seed"].nunique()

    ep = df.groupby(["variant"] + KEY)[METRICS].mean().reset_index()
    if (ep.variant == "fixed").any():
        fx = ep[ep.variant == "fixed"].set_index(KEY)["water_m3"]
        tab["water_saving_pct"] = [
            0.0 if v == "fixed" else float((1.0 - ep[ep.variant == v].set_index(KEY)["water_m3"] / fx).mean() * 100.0)
            for v in tab.index
        ]

    tab_sorted = tab.sort_values("reward", ascending=False)
    tab_sorted.to_csv(os.path.join(out_dir, "overall_metrics.csv"))

    P("# AgriGrid Statistical Summary\n")
    P("## 1. Overall Metrics (mean over training seeds; reward_sd_seeds = std across seeds)")
    P(tab_sorted.round(2).to_markdown())
    P()

    P("## 2. Mean Reward per Scenario")
    per_scen = df.groupby(["variant", "scenario"])["reward"].mean().unstack().round(1)
    per_scen.to_csv(os.path.join(out_dir, "per_scenario_reward.csv"))
    P(per_scen.to_markdown())
    P()

    P("## 3. Mean Reward per Pivot")
    per_piv = df.groupby(["variant", "pivot"])["reward"].mean().unstack().round(1)
    per_piv.to_csv(os.path.join(out_dir, "per_pivot_reward.csv"))
    P(per_piv.to_markdown())
    P()

    for rname in [r for r in [ref, "threshold", "fixed"] if (ep.variant == r).any()]:
        ref_df = ep[ep.variant == rname].set_index(KEY)
        P(f"## 4. Paired Reward Difference vs `{rname}` (positive = better), 95% Bootstrap CI")
        rows = []
        for v in sorted(ep.variant.unique()):
            if v == rname:
                continue
            x = ep[ep.variant == v].set_index(KEY)
            d = (x["reward"] - ref_df["reward"]).dropna().to_numpy()
            if len(d) == 0:
                continue
            lo, hi = boot_ci(d)
            verdict = "better" if lo > 0 else ("worse" if hi < 0 else "inconclusive")
            rows.append({
                "variant": v, "mean_diff": d.mean(),
                "ci_lo": lo, "ci_hi": hi, "verdict": verdict, "n_episodes": len(d),
            })
        bdf = pd.DataFrame(rows)
        if not bdf.empty:
            bdf.to_csv(os.path.join(out_dir, f"bootstrap_vs_{rname}.csv"), index=False)
            P(bdf.round(1).to_markdown(index=False))
            P()

    if all((ep.variant == b).any() for b in ["fixed", "threshold"]):
        P("## 5. Pre-registered Criterion 1: Beat BOTH `fixed` and `threshold` in >= 4/6 scenarios")
        sc = df.groupby(["variant", "scenario"])["reward"].mean().unstack()
        for v in sorted(sc.index):
            if v in BASELINES_SET:
                continue
            beat_mask = (sc.loc[v] > sc.loc["fixed"]) & (sc.loc[v] > sc.loc["threshold"])
            wins = int(beat_mask.sum())
            won_list = [c for c, ok in beat_mask.items() if ok]
            P(f"- **{v}**: {wins}/6 scenarios -> **{'PASS' if wins >= 4 else 'FAIL'}** ({', '.join(won_list) if won_list else 'none'})")
        P()

    dqn_vars = [v for v in tab_sorted.index if v.startswith("dqn")]
    if len(dqn_vars) >= 2:
        # Criterion 3: rank DQN variants by mean reward (tab_sorted is already sorted by reward);
        # the leader is compared to every other variant with a paired 95% bootstrap CI over
        # episodes (same pairing as Criterion 1 / section 4). CI crossing zero = inconclusive.
        leader = dqn_vars[0]
        lead_ep = ep[ep.variant == leader].set_index(KEY)["reward"]
        P(f"## 6. Pre-registered Criterion 3: DQN ablation ranking with 95% CIs (leader = `{leader}`)")
        P("Ranking by mean reward across training seeds; paired bootstrap CI of `leader - variant` over episodes "
          "(CI crossing 0 = statistically indistinguishable).")
        P()
        c3_rows = []
        for v in dqn_vars[1:]:
            x = ep[ep.variant == v].set_index(KEY)["reward"]
            d = (lead_ep - x).dropna().to_numpy()
            if len(d) == 0:
                continue
            lo, hi = boot_ci(d)
            verdict = "leader better" if lo > 0 else ("leader worse" if hi < 0 else "tie (inconclusive)")
            c3_rows.append({
                "leader": leader, "variant": v,
                "leader_mean": tab_sorted.loc[leader, "reward"], "variant_mean": tab_sorted.loc[v, "reward"],
                "variant_sd_seeds": tab_sorted.loc[v, "reward_sd_seeds"],
                "mean_diff": d.mean(), "ci_lo": lo, "ci_hi": hi,
                "verdict": verdict, "n_episodes": len(d),
            })
        c3 = pd.DataFrame(c3_rows)
        if not c3.empty:
            c3.to_csv(os.path.join(out_dir, "criterion3_dqn_ranking.csv"), index=False)
            P(c3[["variant", "variant_mean", "variant_sd_seeds", "mean_diff", "ci_lo", "ci_hi", "verdict", "n_episodes"]]
              .round(1).to_markdown(index=False))
            tied = c3[c3["verdict"] == "tie (inconclusive)"]["variant"].tolist()
            P()
            P(f"- **Criterion 3 verdict:** `{leader}` is statistically tied with "
              f"{', '.join('`'+t+'`' for t in tied) if tied else 'no other variant'}; "
              f"it is separated from the remaining variants.")
        P()
    elif dqn_vars:
        P("## 6. Pre-registered Criterion 3: skipped")
        P(f"Only one DQN variant (`{dqn_vars[0]}`) is present in the input; Criterion 3 compares >= 2 variants. "
          "Run with ALL_ABLATION=1 (all 5 variants) to evaluate it.")
        P()

    if dqn_vars:
        P("## 7. DQN Ablation Summary")
        dqn_tab = tab_sorted.loc[dqn_vars]
        dqn_tab.to_csv(os.path.join(out_dir, "dqn_ablation.csv"))
        P(dqn_tab.round(2).to_markdown())
        P()

    with open(os.path.join(out_dir, "tables_summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    # Per-seed DQN breakdown
    dqn_only = df[df["variant"].str.startswith("dqn")]
    if not dqn_only.empty:
        per_seed = dqn_only.groupby(["variant", "train_seed"])[METRICS].mean().reset_index()
        per_seed.to_csv(os.path.join(out_dir, "per_seed_dqn.csv"), index=False)

    # Reward penalty decomposition (exact FarmEnv v3 weights: 600*30*wstress, 250*30*nstress, 150*viol)
    decomp = tab_sorted[["reward", "cost", "wstress", "nstress", "viol"]].copy()
    decomp["wstress_penalty"] = 600.0 * 30.0 * decomp["wstress"]
    decomp["nstress_penalty"] = 250.0 * 30.0 * decomp["nstress"]
    decomp["viol_penalty"] = 150.0 * decomp["viol"]
    decomp["total_penalty"] = -decomp["reward"]
    decomp["waste_residual_penalty"] = (
        decomp["total_penalty"]
        - decomp["cost"]
        - decomp["wstress_penalty"]
        - decomp["nstress_penalty"]
        - decomp["viol_penalty"]
    ).clip(lower=0.0)
    decomp.to_csv(os.path.join(out_dir, "reward_decomposition.csv"))

    # Detailed per-scenario metrics
    scen_detail = df.groupby(["scenario", "variant"])[
        ["reward", "cost", "pv_share", "wstress", "nstress", "wds", "viol"]
    ].mean().reset_index()
    scen_detail.to_csv(os.path.join(out_dir, "scenario_metrics_breakdown.csv"), index=False)

    return tab_sorted, per_scen, decomp


def plot_learning_curves(curves_df, tab, out_dir, eval_variants=None):
    if curves_df.empty:
        return
    sub = curves_df[curves_df["variant"].isin(eval_variants)] if eval_variants else curves_df
    if sub.empty:
        sub = curves_df
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4), sharey=False)
    for ax, col, title in [
        (axes[0], "train_return", "Training Return (last 50 eps)"),
        (axes[1], "val_reward", "Validation Reward (quick_val)"),
    ]:
        for variant, grp in sub.groupby("variant"):
            stats = grp.groupby("episode")[col].agg(["mean", "std"]).reset_index()
            x = stats["episode"].to_numpy()
            y = stats["mean"].to_numpy()
            sd = stats["std"].fillna(0.0).to_numpy()
            ax.plot(x, y, label=variant, linewidth=1.9)
            if (sd > 0).any():
                ax.fill_between(x, y - sd, y + sd, alpha=0.16)
        for b, ls in [("smart", "--"), ("threshold", ":")]:
            if b in tab.index:
                ax.axhline(tab.loc[b, "reward"], linestyle=ls, color="black", alpha=0.7, linewidth=1.2, label=f"{b} ({tab.loc[b, 'reward']:,.0f})")
        ax.set_xlabel("Training Episode")
        ax.set_ylabel("Season Reward")
        ax.set_title(title)
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 4), fontsize=8.5, frameon=True, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Learning Curves Across Training Seeds (Mean +/- SD)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0.08, 1, 0.96])
    fig.savefig(os.path.join(out_dir, "fig1_learning_curves.png"), bbox_inches="tight")
    plt.close(fig)


def plot_dqn_ablation(df, out_dir):
    dqn_df = df[df["variant"].str.startswith("dqn")]
    if dqn_df.empty:
        return
    seedmean = dqn_df.groupby(["variant", "train_seed"])["reward"].mean().reset_index()
    agg = seedmean.groupby("variant")["reward"].agg(["mean", "std", "count"]).fillna(0.0)
    order = [v for v in ["dqn_dueling", "dqn_dqn", "dqn_double", "dqn_all", "dqn_per"] if v in agg.index]
    other = [v for v in agg.index if v not in order]
    agg = agg.loc[order + other]

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    x = np.arange(len(agg))
    bars = ax.bar(x, agg["mean"], yerr=agg["std"], capsize=5, color="#2b6cb0", alpha=0.88, edgecolor="#1a365d")
    for b_name, col, ls in [("smart", "#2f855a", "--"), ("threshold", "#d69e2e", ":")]:
        if (df["variant"] == b_name).any():
            val = df[df["variant"] == b_name]["reward"].mean()
            ax.axhline(val, color=col, linestyle=ls, linewidth=1.8, label=f"{b_name} ({val:,.0f})")
    ax.set_xticks(x)
    ax.set_xticklabels(agg.index, rotation=15)
    ax.set_ylabel("Mean Validation/Test Season Reward")
    ax.set_title("DQN Component Ablation Study (Mean +/- SD across 5 seeds)")
    min_y = float((agg["mean"] - agg["std"]).min())
    ax.set_ylim(min_y * 1.16, 500)
    for rect, m, sd in zip(bars, agg["mean"], agg["std"]):
        ax.text(rect.get_x() + rect.get_width() / 2, m - sd - 550, f"{m:,.0f}", ha="center", va="top", fontsize=8.5, fontweight="bold")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig2_dqn_ablation.png"))
    plt.close(fig)


def plot_scenarios(per_scen, out_dir):
    if per_scen.empty:
        return
    fig, ax = plt.subplots(figsize=(12, 5.5))
    per_scen.T.plot(kind="bar", ax=ax, width=0.82)
    ax.set_xlabel("Scenario")
    ax.set_ylabel("Mean Season Reward")
    ax.set_title("Controller Performance Across All 6 Stress Scenarios")
    ax.legend(title="Controller", bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=8)
    plt.xticks(rotation=20)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig3_scenario_comparison.png"))
    plt.close(fig)


def plot_bootstrap_ci(out_dir, ref):
    path = os.path.join(out_dir, f"bootstrap_vs_{ref}.csv")
    if not os.path.exists(path):
        return
    bdf = pd.read_csv(path).sort_values("mean_diff")
    if bdf.empty:
        return
    zoom = bdf[~bdf["variant"].isin(["fixed", "random"])]
    ncols = 2 if not zoom.empty and len(zoom) < len(bdf) else 1
    fig, axes = plt.subplots(1, ncols, figsize=(6.2 * ncols, max(4.0, 0.55 * len(bdf))))
    if ncols == 1:
        axes = [axes]
    panels = [(axes[0], bdf, f"All Controllers vs {ref}")]
    if ncols == 2:
        panels.append((axes[1], zoom, f"Zoomed: RL & Threshold vs {ref}"))
    for ax, sub, title in panels:
        y = np.arange(len(sub))
        xerr = np.vstack([sub["mean_diff"] - sub["ci_lo"], sub["ci_hi"] - sub["mean_diff"]])
        colors = ["#2f855a" if v == "better" else "#c53030" if v == "worse" else "#718096" for v in sub["verdict"]]
        ax.errorbar(sub["mean_diff"], y, xerr=xerr, fmt="o", color="#1a202c", ecolor="#4a5568", capsize=4)
        ax.scatter(sub["mean_diff"], y, c=colors, zorder=5, s=55)
        ax.axvline(0.0, color="black", linestyle="--", linewidth=1.2)
        ax.set_yticks(y)
        ax.set_yticklabels(sub["variant"])
        ax.set_xlabel(f"Reward Diff vs {ref} (95% CI)")
        ax.set_title(title)
    fig.suptitle(f"Paired Episode Comparison vs {ref} (> 0 means better)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig4_bootstrap_ci.png"))
    plt.close(fig)


def plot_tradeoffs(tab, out_dir):
    cols = [("cost", "Operating Cost (EGP)"), ("pv_share", "Solar PV Share"),
            ("wds", "Water Demand Satisfaction"), ("yield_index", "Final Yield Index")]
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8))
    for ax, (c, title) in zip(axes.ravel(), cols):
        if c not in tab.columns:
            continue
        s = tab[c].sort_values(ascending=(c == "cost"))
        s.plot(kind="barh", ax=ax, color="#3182ce", alpha=0.85)
        ax.set_title(title)
        ax.set_xlabel(c)
    fig.suptitle("Operational & Agronomic Metrics Across Controllers", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig5_tradeoffs_metrics.png"))
    plt.close(fig)


def plot_stress_cost_decomposition(decomp, df, out_dir):
    """Plot stacked reward penalty breakdown and per-pivot rewards (diagnostic Figure 6)."""
    order = [v for v in ["smart", "threshold", "dqn_dueling", "dqn_dqn", "dqn_double", "dqn_all", "dqn_per", "reinforce_extendedF", "reinforce_extended", "reinforce_lab", "reinforce_original"] if v in decomp.index]
    if not order:
        return
    sub = decomp.loc[order]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))

    # Panel A: Penalty decomposition
    ax = axes[0]
    comps = [
        ("cost", "Operating Cost (Grid + Fert)", "#2b6cb0"),
        ("nstress_penalty", "Nitrogen Stress Penalty", "#dd6b20"),
        ("wstress_penalty", "Water Stress Penalty", "#e53e3e"),
        ("viol_penalty", "Tank/Pressure Violations", "#805ad5"),
        ("waste_residual_penalty", "Water Waste Penalty", "#718096"),
    ]
    left = np.zeros(len(sub))
    y = np.arange(len(sub))
    for col, label, color in comps:
        vals = sub[col].to_numpy()
        ax.barh(y, vals, left=left, label=label, color=color, alpha=0.9)
        left += vals
    ax.set_yticks(y)
    ax.set_yticklabels(sub.index)
    ax.invert_yaxis()
    ax.set_xlabel("Total Season Penalty (EGP-equivalent; lower = better)")
    ax.set_title("A. Season Penalty Decomposition")
    ax.legend(fontsize=8, loc="lower right")

    # Panel B: Per-pivot reward
    ax2 = axes[1]
    piv = df[df["variant"].isin(order)].groupby(["pivot", "variant"])["reward"].mean().unstack()[order]
    piv.plot(kind="bar", ax=ax2, width=0.82)
    ax2.set_xlabel("Validation Pivot")
    ax2.set_ylabel("Mean Season Reward")
    ax2.set_title("B. Per-Pivot Performance (Canopy Class Effect)")
    ax2.legend(fontsize=7.5, loc="lower left", ncol=2)
    plt.setp(ax2.get_xticklabels(), rotation=0)

    fig.suptitle("Diagnostic Breakdown: Why DQN Wins on Energy Cost but Loses on N-Stress", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig6_stress_cost_decomposition.png"))
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="+", help="eval JSONL files")
    p.add_argument("--curves_root", default="results", help="root folder containing algo curve JSONs")
    p.add_argument("--ref", default="smart")
    p.add_argument("--out_dir", default="results/report_assets")
    a = p.parse_args()

    os.makedirs(a.out_dir, exist_ok=True)
    df = pd.concat([pd.read_json(f, lines=True) for f in a.files], ignore_index=True)
    tab, per_scen, decomp = generate_tables(df, a.ref, a.out_dir)
    curves_df = load_curves(a.curves_root)
    eval_variants = set(df["variant"].unique())
    plot_learning_curves(curves_df, tab, a.out_dir, eval_variants=eval_variants)
    plot_dqn_ablation(df, a.out_dir)
    plot_scenarios(per_scen, a.out_dir)
    plot_bootstrap_ci(a.out_dir, a.ref)
    plot_tradeoffs(tab, a.out_dir)
    plot_stress_cost_decomposition(decomp, df, a.out_dir)
    print(f"\nSaved tables & figures to {a.out_dir}/")


if __name__ == "__main__":
    main()
