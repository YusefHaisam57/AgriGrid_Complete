"""Build the standalone browser bundle from the frozen validation checkpoints.

This command only reads validation data/checkpoints. It never opens or writes the
held-out test split.

Run from the project root:
    python scripts/build_site_bundle.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
METRICS = [
    "reward", "cost", "grid_kwh", "pv_share", "wstress", "nstress",
    "wds", "water_m3", "viol", "yield_index",
]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required validation data file not found: {path}")
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}: {exc}") from exc
            if item.get("split") != "val":
                raise ValueError(f"Non-validation row found in {path}:{line_number}; refusing to publish it.")
            missing = {"variant", "pivot", "scenario", "weather_seed", "train_seed", *METRICS} - item.keys()
            if missing:
                raise ValueError(f"Missing fields in {path}:{line_number}: {sorted(missing)}")
            rows.append(item)
    return rows


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as file:
        json.dump(data, file, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    temporary.replace(path)


def export_q_agent(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Q checkpoint not found: {path}")
    with np.load(path, allow_pickle=False) as checkpoint:
        q_values = np.asarray(checkpoint["Q"], dtype=np.float64)
        design = str(checkpoint["design"].item())
        macro = bool(checkpoint["macro"].item())
    if design != "A" or macro or q_values.shape != (2560, 27):
        raise ValueError("The website Q policy must be the frozen design-A, 27-action checkpoint.")
    if not np.isfinite(q_values).all():
        raise ValueError("Q checkpoint contains non-finite values.")
    return {
        "variant": "q_plain_A",
        "design": design,
        "macro": macro,
        "seed": 2,
        "Q": q_values.tolist(),
    }


def export_dqn_agent(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"DQN checkpoint not found: {path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint.get("dueling") is not True:
        raise ValueError("The website DQN agent must use the frozen Dueling architecture.")
    state = checkpoint["state"]
    expected = [
        "body.0.weight", "body.0.bias", "body.2.weight", "body.2.bias",
        "v.weight", "v.bias", "adv.weight", "adv.bias",
    ]
    if any(key not in state for key in expected):
        raise ValueError("DQN checkpoint is missing one or more expected Dueling-network tensors.")
    result = {key: state[key].detach().cpu().numpy().astype(np.float64).tolist() for key in expected}
    if np.asarray(result["body.0.weight"]).shape != (128, 20):
        raise ValueError("Unexpected DQN input/hidden layer shape.")
    result.update(variant="dqn_dueling", seed=3)
    return result


def export_reinforce_agent(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"REINFORCE checkpoint not found: {path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    features = bool(checkpoint.get("features", False))
    if checkpoint.get("variant") != "extended" or not features:
        raise ValueError("The website REINFORCE agent must be the frozen extendedF checkpoint.")
    state = checkpoint["policy"]
    result = {key: value.detach().cpu().numpy().astype(np.float64).tolist() for key, value in state.items()}
    if np.asarray(result["0.weight"]).shape != (128, 28):
        raise ValueError("extendedF policy must accept the 28-dimension engineered observation.")
    result.update(features=True, variant="reinforce_extendedF", seed=0)
    return result


def build_results(main_rows: list[dict[str, Any]], q_rows: list[dict[str, Any]]) -> dict[str, Any]:
    # The four baseline rows in Hagar's source file are intentionally not included:
    # we checked they are byte-for-byte metric-identical to the unified main validation set.
    rows = main_rows + q_rows
    if not rows:
        raise ValueError("No validation rows were loaded.")
    variants = sorted({str(row["variant"]) for row in rows})
    expected = {
        "fixed", "threshold", "smart", "random",
        "dqn_dqn", "dqn_double", "dqn_dueling", "dqn_per", "dqn_all",
        "reinforce_original", "reinforce_lab", "reinforce_extended", "reinforce_extendedF",
        "q_plain_A", "q_plain_B", "q_plain_C", "q_plain_M_macro",
    }
    missing_variants = expected - set(variants)
    if missing_variants:
        raise ValueError(f"Unified validation dataset is missing variants: {sorted(missing_variants)}")

    fixed = {
        (row["pivot"], row["scenario"], int(row["weather_seed"])): float(row["water_m3"])
        for row in rows if row["variant"] == "fixed"
    }
    if len(fixed) != 180:
        raise ValueError(f"Expected 180 fixed-baseline validation keys; found {len(fixed)}")

    output_rows: list[dict[str, Any]] = []
    for variant in variants:
        group = [row for row in rows if row["variant"] == variant]
        by_seed: dict[int, list[dict[str, Any]]] = {}
        for row in group:
            by_seed.setdefault(int(row["train_seed"]), []).append(row)
        per_seed_rewards = [float(np.mean([r["reward"] for r in seed_rows])) for seed_rows in by_seed.values()]
        episode_count_per_seed = min(len(seed_rows) for seed_rows in by_seed.values())
        if episode_count_per_seed != 180 or any(len(seed_rows) != 180 for seed_rows in by_seed.values()):
            raise ValueError(f"Unexpected episode count for {variant}: {[len(x) for x in by_seed.values()]}")

        item: dict[str, Any] = {
            "variant": variant,
            "n_episodes": episode_count_per_seed,
            "n_seeds": len(by_seed),
            "reward_sd_seeds": float(np.std(per_seed_rewards, ddof=1)) if len(per_seed_rewards) > 1 else 0.0,
        }
        for metric in METRICS:
            item[metric] = float(np.mean([float(row[metric]) for row in group]))
        item["water_saving"] = 100.0 * float(np.mean([
            1.0 - float(row["water_m3"]) / fixed[(row["pivot"], row["scenario"], int(row["weather_seed"]))]
            for row in group
        ])) if variant != "fixed" else 0.0
        item["per_scenario"] = {
            scenario: float(np.mean([float(row["reward"]) for row in group if row["scenario"] == scenario]))
            for scenario in sorted({str(row["scenario"]) for row in group})
        }
        item["per_pivot"] = {
            pivot: float(np.mean([float(row["reward"]) for row in group if row["pivot"] == pivot]))
            for pivot in sorted({str(row["pivot"]) for row in group})
        }
        output_rows.append(item)

    output_rows.sort(key=lambda item: item["reward"], reverse=True)
    return {
        "schema_version": 2,
        "split": "validation",
        "pivots": sorted({str(row["pivot"]) for row in rows}),
        "weather_seeds": sorted({int(row["weather_seed"]) for row in rows}),
        "n_validation_rows": len(rows),
        "metrics_note": "Season metrics from the validation split only; reward is cumulative and higher is better.",
        "results_note": "Means are across 5 training seeds for learned variants and one run for fixed baselines. Test-split history is archived separately and is not included here.",
        "rows": output_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--q-checkpoint", default="results/q_learning/q_plain_A_s2_best.npz")
    parser.add_argument("--dqn-checkpoint", default="results/dqn/dqn_dueling_s3_best.pt")
    parser.add_argument("--reinforce-checkpoint", default="results/reinforce/reinforce_extendedF_s0_best.pt")
    parser.add_argument("--main-validation", default="results/eval_val_all.jsonl")
    parser.add_argument("--q-validation", default="results/q_learning/eval_val_q.jsonl")
    args = parser.parse_args()

    q_agent = export_q_agent(ROOT / args.q_checkpoint)
    dqn_agent = export_dqn_agent(ROOT / args.dqn_checkpoint)
    reinforce_agent = export_reinforce_agent(ROOT / args.reinforce_checkpoint)
    main_rows = load_jsonl(ROOT / args.main_validation)
    q_rows = load_jsonl(ROOT / args.q_validation)
    if any(not str(row["variant"]).startswith("q_") for row in q_rows):
        raise ValueError("The Q-learning validation input must contain only q_* variants.")

    agents = {"q": q_agent, "dqn": dqn_agent, "reinforce": reinforce_agent}
    results = build_results(main_rows, q_rows)
    save_json(ROOT / "web" / "agents.json", agents)
    save_json(ROOT / "web" / "results.json", results)
    save_json(ROOT / "results" / "site" / "agents_bundle.json", agents)
    save_json(ROOT / "results" / "site" / "unified_results_web.json", results)
    print(
        "Built web/agents.json and web/results.json from frozen validation checkpoints; "
        f"{len(results['rows'])} controllers / {results['n_validation_rows']} validation episodes."
    )


if __name__ == "__main__":
    main()
