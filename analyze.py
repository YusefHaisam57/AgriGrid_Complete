"""
Aggregate eval JSONL files -> summary tables, paired bootstrap CIs and the pre-registered success criteria.
  python analyze.py results/eval_val.jsonl [--ref smart] [--out results/summary_val.md]
Per variant: mean over training seeds (+/- sd across seeds) of the per-seed mean reward; bootstrap 95% CI of the paired
difference vs the reference controller over the SAME episodes (pivot, scenario, weather_seed); water saving vs the fixed schedule.
"""
import argparse, json, sys
import numpy as np
import pandas as pd

METRICS = ["reward", "cost", "grid_kwh", "pv_share", "wstress", "nstress", "wds", "water_m3", "viol", "yield_index"]
KEY = ["scenario", "pivot", "weather_seed"]


def boot_ci(d, n=2000, seed=0):
    rng = np.random.default_rng(seed); m = len(d)
    bs = d[rng.integers(0, m, (n, m))].mean(1)
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def main():
    p = argparse.ArgumentParser(); p.add_argument("files", nargs="+"); p.add_argument("--ref", default="smart"); p.add_argument("--out")
    a = p.parse_args()
    df = pd.concat([pd.read_json(f, lines=True) for f in a.files], ignore_index=True)
    lines = []
    def P(s=""): print(s); lines.append(s)
    P("## Overall (mean reward over all episodes; for learned models: mean over training seeds, sd across seeds)")
    seedmean = df.groupby(["variant", "train_seed"])[METRICS].mean().reset_index()
    tab = seedmean.groupby("variant")[METRICS].mean()
    tab["reward_sd_seeds"] = seedmean.groupby("variant")["reward"].std().fillna(0.0)
    tab["n_seeds"] = seedmean.groupby("variant")["train_seed"].nunique()
    P(tab.sort_values("reward", ascending=False).round(2).to_markdown()); P()
    P("## Mean reward per scenario")
    per = df.groupby(["variant", "scenario"])["reward"].mean().unstack().round(0)
    P(per.to_markdown()); P()
    # episode-level frame averaged over training seeds so every variant has one row per (scenario, pivot, weather_seed)
    ep = df.groupby(["variant"] + KEY)[METRICS].mean().reset_index()
    def ref_frame(name):
        r = ep[ep.variant == name].set_index(KEY)
        if r.empty: sys.exit(f"reference '{name}' not in the data")
        return r
    ref = ref_frame(a.ref)
    P(f"## Paired difference in reward vs {a.ref} (positive = better), bootstrap 95% CI over episodes")
    rows = []
    for v in sorted(ep.variant.unique()):
        if v == a.ref: continue
        x = ep[ep.variant == v].set_index(KEY)
        d = (x["reward"] - ref["reward"]).dropna().to_numpy()
        lo, hi = boot_ci(d); verdict = "better" if lo > 0 else "worse" if hi < 0 else "inconclusive"
        rows.append({"variant": v, "mean_diff": d.mean(), "ci_lo": lo, "ci_hi": hi, "verdict": verdict, "n_episodes": len(d)})
    P(pd.DataFrame(rows).round(1).to_markdown(index=False)); P()
    if (ep.variant == "fixed").any():
        fx = ep[ep.variant == "fixed"].set_index(KEY)["water_m3"]
        P("## Water saving % vs fixed schedule (same episodes)")
        sv = {v: float((1 - (ep[ep.variant == v].set_index(KEY)["water_m3"] / fx)).mean() * 100) for v in sorted(ep.variant.unique()) if v != "fixed"}
        P(pd.Series(sv, name="water_saving_pct").round(1).to_frame().to_markdown()); P()
    if all((ep.variant == b).any() for b in ["fixed", "threshold"]):
        P("## Pre-registered criterion 1: beat BOTH fixed schedule and moisture threshold in >= 4 of 6 scenarios (mean reward)")
        sc = df.groupby(["variant", "scenario"])["reward"].mean().unstack()
        for v in sc.index:
            if v in ("fixed", "threshold", "smart", "random"): continue
            wins = int(((sc.loc[v] > sc.loc["fixed"]) & (sc.loc[v] > sc.loc["threshold"])).sum())
            P(f"- {v}: {wins}/6 scenarios -> {'PASS' if wins >= 4 else 'FAIL'}")
    if a.out: open(a.out, "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
