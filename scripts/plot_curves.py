"""Learning curves (validation reward vs episode) for the 3 REINFORCE variants, all seeds -> results/reinforce_curves.png (for the report)."""
import glob, json, os
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
col = {"original": "#c2410c", "lab": "#1d4ed8", "extended": "#15803d", "extendedF": "#7c3aed"}
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
for v in col:
    for k, f in enumerate(sorted(glob.glob(f"results/reinforce/reinforce_{v}_s*_curve.json"))):
        c = json.load(open(f))["curve"]; x = [p["episode"] for p in c]
        ax[0].plot(x, [p["val_reward"] for p in c], color=col[v], alpha=.55, lw=1.3, label=v if k == 0 else None)
        ax[1].plot(x, [p["train_return"] for p in c], color=col[v], alpha=.55, lw=1.3, label=v if k == 0 else None)
for a, t in zip(ax, ["Validation reward (higher = better)", "Training return, mean of last 50 episodes"]):
    a.set_title(t); a.set_xlabel("training episode"); a.set_ylabel("reward"); a.set_ylim(-60000, 0); a.grid(alpha=.25); a.legend()
plt.tight_layout(); plt.savefig("results/reinforce_curves.png", dpi=150); print("wrote results/reinforce_curves.png")
