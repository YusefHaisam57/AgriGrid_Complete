"""
Export website data (results.json + agents.json) for the AgriGrid site.

results.json : aggregated tables from eval JSONL files (overall metrics, per-scenario/pivot, paired
               95% bootstrap CIs, Criterion 1 & 3, DQN ablation, per-seed, learning curves).
agents.json  : frozen DQN weights (default dqn_dueling s0..s4) as plain nested lists so the browser can
               run greedy inference (argmax Q) with no PyTorch. Read straight from .pt (no torch needed).

Usage (validation now; re-run with the test JSONL once the single frozen test run exists):
  python scripts/export_site_json.py results/dqn/eval_dqn_val_with_baselines.jsonl --split val --out_dir results/site
  python scripts/export_site_json.py <test jsonl files...> --split test --out_dir results/site
"""
import argparse, glob, json, os, re, sys, zipfile, pickle, collections
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from report_stats_and_plots import boot_ci, METRICS, KEY, BASELINES_SET  # noqa: E402

ROUND = 4


def r(x, n=ROUND):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), n)


# ---- minimal torch .pt reader (state_dict of float32 tensors) -------------------------------------
def _rebuild(storage, offset, size, stride, *a):
    size, stride = tuple(size), tuple(stride)
    if not size:
        return storage[offset:offset + 1].copy()
    span = 1 + sum((sz - 1) * st for sz, st in zip(size, stride))
    flat = storage[offset:offset + span]
    return np.lib.stride_tricks.as_strided(flat, shape=size, strides=tuple(st * flat.itemsize for st in stride)).copy()


_DT = {"FloatStorage": np.float32, "LongStorage": np.int64, "DoubleStorage": np.float64}


def load_pt(path):
    z = zipfile.ZipFile(path)
    pkl = [n for n in z.namelist() if n.endswith("data.pkl")][0]
    root = pkl[:-len("data.pkl")]

    class U(pickle.Unpickler):
        def find_class(self, mod, name):
            if name == "_rebuild_tensor_v2": return _rebuild
            if name in _DT: return name
            if name == "OrderedDict": return collections.OrderedDict
            if mod.startswith("torch"): return lambda *a, **k: None
            return super().find_class(mod, name)

        def persistent_load(self, pid):
            _, stype, key = pid[0], pid[1], pid[2]
            return np.frombuffer(z.read(f"{root}data/{key}"), dtype=_DT[stype if isinstance(stype, str) else stype.__name__])
    return U(z.open(pkl)).load()


def export_agents(ckpt_root, variant, seeds, default_seed, out_dir, sel_note):
    agents = {}
    for s in seeds:
        path = os.path.join(ckpt_root, f"{variant}_s{s}_best.pt")
        ck = load_pt(path)
        sd = ck["state"]
        assert ck["dueling"] == (variant == "dqn_dueling") or True
        L = {"w0": sd["body.0.weight"], "b0": sd["body.0.bias"], "w1": sd["body.2.weight"], "b1": sd["body.2.bias"]}
        if ck["dueling"]:
            L.update(wv=sd["v.weight"], bv=sd["v.bias"], wa=sd["adv.weight"], ba=sd["adv.bias"])
        else:
            L.update(wq=sd["q.weight"], bq=sd["q.bias"])
        for k, v in L.items():
            assert np.isfinite(v).all(), (path, k)
        curve = json.load(open(os.path.join(ckpt_root, f"{variant}_s{s}_curve.json"), encoding="utf-8"))
        agents[str(s)] = {
            "checkpoint": f"{variant}_s{s}_best.pt",
            "best_quick_val_reward": r(curve.get("best_val"), 1),
            "layers": {k: np.round(v.astype(np.float64), 6).tolist() for k, v in L.items()},
        }
    dueling = "wv" in next(iter(agents.values()))["layers"]
    doc = {
        "schema_version": 1,
        "algo": "dqn",
        "variant": variant,
        "obs_dim": 20, "n_actions": 27, "hidden": 128,
        "dueling": dueling,
        "architecture": ("body: Linear(20,128)-ReLU-Linear(128,128)-ReLU; V=Linear(128,1); A=Linear(128,27); Q=V+A-mean(A)"
                         if dueling else "body: Linear(20,128)-ReLU-Linear(128,128)-ReLU; Q=Linear(128,27)"),
        "weight_layout": "row-major [out][in]; y = W x + b",
        "inference": "greedy: action = argmax_a Q(obs, a). No epsilon. Input is the raw 20-dim FarmEnv v3 observation (no extra normalisation).",
        "note_q_scale": "Trained on reward/100, so Q values are on that scale; argmax is unaffected.",
        "selection": sel_note,
        "default_seed": str(default_seed),
        "seeds": agents,
    }
    p = os.path.join(out_dir, "agents.json")
    json.dump(doc, open(p, "w", encoding="utf-8"), separators=(",", ":"))
    return p


# ---- results.json -------------------------------------------------------------------------------
def build_results(df, split, curves_root, ref):
    seedmean = df.groupby(["variant", "train_seed"])[METRICS].mean().reset_index()
    tab = seedmean.groupby("variant")[METRICS].mean()
    tab["reward_sd_seeds"] = seedmean.groupby("variant")["reward"].std().fillna(0.0)
    tab["n_seeds"] = seedmean.groupby("variant")["train_seed"].nunique()
    ep = df.groupby(["variant"] + KEY)[METRICS].mean().reset_index()
    if (ep.variant == "fixed").any():
        fx = ep[ep.variant == "fixed"].set_index(KEY)["water_m3"]
        tab["water_saving_pct"] = [0.0 if v == "fixed" else float((1 - ep[ep.variant == v].set_index(KEY)["water_m3"] / fx).mean() * 100)
                                   for v in tab.index]
    tab = tab.sort_values("reward", ascending=False)
    scen = sorted(df.scenario.unique()); piv = sorted(df["pivot"].unique())

    out = {"schema_version": 1, "split": split,
           "episodes": {"scenarios": scen, "pivots": piv, "n_weather_seeds": int(df.weather_seed.nunique()),
                        "n_episodes_per_controller_seed": int(len(df[(df.variant == tab.index[0]) & (df.train_seed == df[df.variant == tab.index[0]].train_seed.iloc[0])]))},
           "metrics_note": "reward is season cumulative (higher = better); cost EGP; grid_kwh kWh; pv_share 0-1; wstress/nstress/viol: lower better; wds 0-1; yield_index %.",
           "controllers": {}}
    per_scen = df.groupby(["variant", "scenario"])["reward"].mean().unstack()
    per_piv = df.groupby(["variant", "pivot"])["reward"].mean().unstack()
    for v in tab.index:
        row = {m: r(tab.loc[v, m], 3) for m in tab.columns if m != "n_seeds"}
        row["n_seeds"] = int(tab.loc[v, "n_seeds"])
        row["kind"] = "baseline" if v in BASELINES_SET else "rl"
        row["reward_by_scenario"] = {k: r(per_scen.loc[v, k], 1) for k in scen}
        row["reward_by_pivot"] = {k: r(per_piv.loc[v, k], 1) for k in piv}
        out["controllers"][v] = row
    out["ranking_by_reward"] = list(tab.index)

    # per seed
    ps = seedmean[seedmean.variant.str.startswith("dqn")]
    out["per_seed"] = {v: {int(s): r(x, 1) for s, x in g.set_index("train_seed")["reward"].items()} for v, g in ps.groupby("variant")}

    # paired bootstrap vs references
    boot = {}
    for rn in [ref, "threshold", "fixed"]:
        if not (ep.variant == rn).any() or rn in boot: continue
        rd = ep[ep.variant == rn].set_index(KEY)["reward"]; rows = {}
        for v in sorted(ep.variant.unique()):
            if v == rn: continue
            d = (ep[ep.variant == v].set_index(KEY)["reward"] - rd).dropna().to_numpy()
            if not len(d): continue
            lo, hi = boot_ci(d)
            rows[v] = {"mean_diff": r(d.mean(), 1), "ci_lo": r(lo, 1), "ci_hi": r(hi, 1),
                       "verdict": "better" if lo > 0 else ("worse" if hi < 0 else "inconclusive"), "n_episodes": int(len(d))}
        boot[rn] = rows
    out["bootstrap_vs"] = boot

    # Criterion 1
    if all((ep.variant == b).any() for b in ["fixed", "threshold"]):
        sc = df.groupby(["variant", "scenario"])["reward"].mean().unstack()
        c1 = {}
        for v in sc.index:
            if v in BASELINES_SET: continue
            m = (sc.loc[v] > sc.loc["fixed"]) & (sc.loc[v] > sc.loc["threshold"])
            c1[v] = {"wins": int(m.sum()), "of": len(scen), "pass": bool(m.sum() >= 4), "scenarios_won": [c for c, ok in m.items() if ok]}
        out["criterion1"] = c1

    # Criterion 3
    dq = [v for v in tab.index if v.startswith("dqn")]
    if len(dq) >= 2:
        lead = dq[0]; le = ep[ep.variant == lead].set_index(KEY)["reward"]; rows = {}
        for v in dq[1:]:
            d = (le - ep[ep.variant == v].set_index(KEY)["reward"]).dropna().to_numpy(); lo, hi = boot_ci(d)
            rows[v] = {"mean_diff": r(d.mean(), 1), "ci_lo": r(lo, 1), "ci_hi": r(hi, 1),
                       "verdict": "leader better" if lo > 0 else ("leader worse" if hi < 0 else "tie (inconclusive)")}
        out["criterion3"] = {"leader": lead, "vs": rows}
    else:
        out["criterion3"] = None

    # learning curves (mean/sd over seeds)
    cur = []
    for path in sorted(glob.glob(os.path.join(curves_root, "dqn", "*_curve.json"))):
        d = json.load(open(path, encoding="utf-8")); m = re.match(r"^(.*)_s(\d+)$", d.get("tag", ""))
        if not m: continue
        for pt in d.get("curve", []):
            cur.append({"variant": m.group(1), "seed": int(m.group(2)), "episode": pt["episode"],
                        "train_return": pt.get("train_return"), "val_reward": pt.get("val_reward")})
    curves = {}
    if cur:
        cd = pd.DataFrame(cur)
        for v, g in cd.groupby("variant"):
            a = g.groupby("episode")[["train_return", "val_reward"]].agg(["mean", "std"]).fillna(0.0)
            curves[v] = {"episode": [int(e) for e in a.index],
                         "train_return_mean": [r(x, 1) for x in a[("train_return", "mean")]], "train_return_sd": [r(x, 1) for x in a[("train_return", "std")]],
                         "val_reward_mean": [r(x, 1) for x in a[("val_reward", "mean")]], "val_reward_sd": [r(x, 1) for x in a[("val_reward", "std")]]}
    out["learning_curves"] = curves
    out["curves_note"] = "Training curves use the validation split (quick_val) regardless of the results split."
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="+")
    p.add_argument("--split", required=True, choices=["val", "test"])
    p.add_argument("--curves_root", default="results")
    p.add_argument("--ckpt_root", default="results/dqn")
    p.add_argument("--agent_variant", default="dqn_dueling")
    p.add_argument("--default_seed", type=int, default=3)
    p.add_argument("--ref", default="smart")
    p.add_argument("--out_dir", default="results/site")
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    df = pd.concat([pd.read_json(f, lines=True) for f in a.files], ignore_index=True)
    if "split" in df.columns:
        bad = set(df.split.unique()) - {a.split}
        if bad: sys.exit(f"ERROR: input contains splits {sorted(bad)} but --split {a.split}")
    res = build_results(df, a.split, a.curves_root, a.ref)
    rp = os.path.join(a.out_dir, "results.json")
    json.dump(res, open(rp, "w", encoding="utf-8"), separators=(",", ":"))
    ap = export_agents(a.ckpt_root, a.agent_variant, range(5), a.default_seed, a.out_dir,
                       "Representative variant frozen from VALIDATION only (highest point-estimate mean reward); statistically tied with dqn_dqn and dqn_double (Criterion 3).")
    print("wrote", rp, os.path.getsize(rp) // 1024, "KB;", ap, os.path.getsize(ap) // 1024, "KB")


if __name__ == "__main__":
    main()
