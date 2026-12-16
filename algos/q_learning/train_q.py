"""Tabular Q-learning (and Double Q-learning) for the shared FarmEnv v3.

State designs:
  A: 2,560 states; 27 environment actions.
  B: 9,600 states; 27 environment actions.
  C: 38,400 states; 27 environment actions.
  M: 1,920 compact states and 15 macro actions (Q + macro ablation).

A saved checkpoint is a NumPy .npz archive with Q, design and macro fields.
The public agent interface is QAgent(path).act(observation) -> int in [0, 27).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Callable

import numpy as np

from env.farm_env import OBS_DIM, N_ACTIONS, FarmEnv
from env.baselines import (
    N_CACTIONS,
    compact_action,
    compact_state,
    hour_from_obs,
)
from env.common import CFG, TrainSampler, quick_val


def _power(obs: np.ndarray) -> int:
    hour = hour_from_obs(obs)
    pv = float(obs[16])
    if 18 <= hour < 22:
        return 4
    if hour >= 22 or hour < 6:
        return 0
    if pv > 0.60:
        return 3
    if pv > 0.35:
        return 2
    return 1


def _dry(obs: np.ndarray, bins: int = 4) -> tuple[int, int]:
    theta = obs[3:7]
    driest = int(np.argmin(theta))
    value = float(theta[driest])
    if bins == 4:
        dry_bin = 0 if value < 0.45 else 1 if value < 0.55 else 2 if value < 0.65 else 3
    elif bins == 5:
        dry_bin = 0 if value < 0.35 else 1 if value < 0.45 else 2 if value < 0.55 else 3 if value < 0.65 else 4
    else:
        raise ValueError(f"Unsupported dry-moisture bin count: {bins}")
    return driest, dry_bin


def _tank(obs: np.ndarray) -> int:
    value = float(obs[2])
    return 0 if value < 0.22 else 1 if value < 0.45 else 2 if value < 0.85 else 3


def state_M(obs: np.ndarray) -> int:
    """Compact 1,920-state representation used by the 15-action macro agent."""
    return int(compact_state(obs))


def state_A(obs: np.ndarray) -> int:
    """2,560-state design A (the deployed 27-action Q-learning policy)."""
    driest, dry_bin = _dry(obs, 4)
    ci = obs[11:15]
    two_dry = int(np.count_nonzero(obs[3:7] < 0.55) >= 2)
    state = _power(obs)
    for n, value in (
        (4, _tank(obs)),
        (4, driest),
        (4, dry_bin),
        (2, two_dry),
        (2, int(ci[driest] < 0.55)),
        (2, int(np.min(ci) < 0.45)),
    ):
        state = state * n + int(value)
    return int(state)


def state_B(obs: np.ndarray) -> int:
    """9,600-state design B with finer moisture, dry-count and tariff bins."""
    driest, dry_bin = _dry(obs, 5)
    ci = obs[11:15]
    dry_count = min(int(np.count_nonzero(obs[3:7] < 0.55)), 2)
    state = _power(obs)
    for n, value in (
        (4, _tank(obs)),
        (4, driest),
        (5, dry_bin),
        (3, dry_count),
        (2, int(ci[driest] < 0.55)),
        (2, int(np.min(ci) < 0.45)),
        (2, int(obs[17] > 0.75)),
    ):
        state = state * n + int(value)
    return int(state)


def state_C(obs: np.ndarray) -> int:
    """38,400-state design C, extending B with the lowest-chlorophyll sector."""
    weakest_ci = int(np.argmin(obs[11:15]))
    return state_B(obs) * 4 + weakest_ci


DESIGNS: dict[str, tuple[Callable[[np.ndarray], int], int]] = {
    "M": (state_M, 1920),
    "A": (state_A, 2560),
    "B": (state_B, 9600),
    "C": (state_C, 38400),
}


class QAgent:
    """Load a frozen .npz Q checkpoint and expose greedy ``act(obs) -> action``."""

    def __init__(self, path: str | os.PathLike[str]):
        checkpoint_path = Path(path)
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Q-learning checkpoint not found: {checkpoint_path}")
        try:
            with np.load(checkpoint_path, allow_pickle=False) as checkpoint:
                q_values = np.asarray(checkpoint["Q"], dtype=np.float64)
                design = str(checkpoint["design"].item())
                macro = bool(checkpoint["macro"].item())
        except (KeyError, ValueError, OSError) as exc:
            raise ValueError(f"Invalid Q-learning checkpoint: {checkpoint_path}") from exc

        if design not in DESIGNS:
            raise ValueError(f"Unknown Q-learning state design {design!r} in {checkpoint_path}")
        if macro and design != "M":
            raise ValueError("Macro checkpoints must use state design 'M'.")
        state_fn, n_states = DESIGNS[design]
        n_actions = N_CACTIONS if macro else N_ACTIONS
        if q_values.shape != (n_states, n_actions):
            raise ValueError(
                f"Wrong Q-table shape for design={design}, macro={macro}: "
                f"expected {(n_states, n_actions)}, got {q_values.shape}"
            )
        if not np.isfinite(q_values).all():
            raise ValueError(f"Q-table contains NaN or infinite values: {checkpoint_path}")

        self.Q = q_values
        self.design = design
        self.macro = macro
        self.state_fn = state_fn

    def act(self, observation: np.ndarray) -> int:
        obs = np.asarray(observation, dtype=np.float64)
        if obs.shape != (OBS_DIM,):
            raise ValueError(f"Expected observation shape {(OBS_DIM,)}, got {obs.shape}")
        state = int(self.state_fn(obs))
        if not 0 <= state < self.Q.shape[0]:
            raise ValueError(f"State encoder returned out-of-range state {state}")
        action_index = int(np.argmax(self.Q[state]))
        action = compact_action(action_index, obs) if self.macro else action_index
        if not 0 <= int(action) < N_ACTIONS:
            raise RuntimeError(f"Q-agent produced invalid environment action {action}")
        return int(action)

    def __call__(self, observation: np.ndarray, env=None) -> int:
        return self.act(observation)


def train(args: argparse.Namespace) -> str:
    if args.macro:
        args.design = "M"
    if args.design not in DESIGNS:
        raise ValueError(f"Unknown state design: {args.design}")
    if args.episodes < 1 or args.val_every < 1:
        raise ValueError("episodes and val_every must both be positive")
    if args.train_seed < 0:
        raise ValueError("train_seed must be non-negative")
    if not (0.0 <= args.gamma <= 1.0):
        raise ValueError("gamma must be in [0, 1]")
    if args.alpha0 <= 0 or args.alpha1 <= 0:
        raise ValueError("alpha0 and alpha1 must be positive")
    if not (0.0 <= args.eps_end <= 1.0) or not (0.0 < args.eps_frac <= 1.0):
        raise ValueError("eps_end must be in [0,1] and eps_frac in (0,1]")

    state_fn, n_states = DESIGNS[args.design]
    n_actions = N_CACTIONS if args.macro else N_ACTIONS
    rng = np.random.default_rng(args.train_seed)
    q1 = np.full((n_states, n_actions), args.q_init, dtype=np.float64)
    q2 = np.full((n_states, n_actions), args.q_init, dtype=np.float64) if args.double else None
    visits = np.zeros((n_states, n_actions), dtype=np.int32)
    mode = "double" if args.double else "plain"
    suffix = "_macro" if args.macro else ""
    tag = f"q_{mode}_{args.design}{suffix}_s{args.train_seed}"
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    sampler, env = TrainSampler(args.train_seed), FarmEnv()
    best_reward, curve, start_time = -1e18, [], time.time()
    eps_end_episode = int(args.eps_frac * args.episodes)

    def to_environment_action(choice: int, obs: np.ndarray) -> int:
        return int(compact_action(choice, obs)) if args.macro else int(choice)

    def greedy(obs: np.ndarray, _env=None) -> int:
        state = int(state_fn(obs))
        values = q1[state] + q2[state] if args.double else q1[state]
        choice = int(np.argmax(values))
        return to_environment_action(choice, obs)

    for episode in range(args.episodes):
        epsilon = max(
            args.eps_end,
            1.0 - (1.0 - args.eps_end) * episode / max(eps_end_episode, 1),
        )
        alpha = args.alpha0 * (args.alpha1 / args.alpha0) ** (episode / max(args.episodes - 1, 1))
        pivot, scenario, weather_seed = sampler.next()
        obs, _ = env.reset(seed=weather_seed, options={"pivot": pivot, "scenario": scenario})
        state = int(state_fn(obs))
        done, episode_return = False, 0.0

        while not done:
            if rng.random() < epsilon:
                choice = int(rng.integers(n_actions))
            else:
                values = q1[state] + q2[state] if args.double else q1[state]
                choice = int(rng.choice(np.flatnonzero(values == values.max())))

            next_obs, reward, done, _, _ = env.step(to_environment_action(choice, obs))
            next_state = int(state_fn(next_obs))
            scaled_reward = reward / CFG["reward_scale"]
            episode_return += reward
            visits[state, choice] += 1

            if args.double:
                assert q2 is not None
                if rng.random() < 0.5:
                    next_choice = int(np.argmax(q1[next_state]))
                    target = scaled_reward + (0.0 if done else args.gamma * q2[next_state, next_choice])
                    q1[state, choice] += alpha * (target - q1[state, choice])
                else:
                    next_choice = int(np.argmax(q2[next_state]))
                    target = scaled_reward + (0.0 if done else args.gamma * q1[next_state, next_choice])
                    q2[state, choice] += alpha * (target - q2[state, choice])
            else:
                target = scaled_reward + (0.0 if done else args.gamma * q1[next_state].max())
                q1[state, choice] += alpha * (target - q1[state, choice])

            obs, state = next_obs, next_state

        if (episode + 1) % args.val_every == 0 or episode + 1 == args.episodes:
            validation_reward = float(quick_val(greedy))
            curve.append({
                "episode": episode + 1,
                "train_return": float(episode_return),
                "val_reward": validation_reward,
                "eps": float(epsilon),
                "alpha": float(alpha),
                "sec": float(time.time() - start_time),
            })
            visited_states = int(np.count_nonzero(visits.sum(axis=1)))
            print(
                f"[{tag}] ep {episode + 1:5d} eps {epsilon:.2f} alpha {alpha:.3f} "
                f"val {validation_reward:10.0f} best {max(best_reward, validation_reward):10.0f} "
                f"visited {visited_states}/{n_states} {time.time() - start_time:.0f}s",
                flush=True,
            )
            if validation_reward > best_reward:
                best_reward = validation_reward
                q_save = q1 + q2 if args.double else q1
                np.savez_compressed(
                    out_dir / f"{tag}_best.npz",
                    Q=q_save,
                    design=np.asarray(args.design),
                    macro=np.asarray(args.macro),
                )
                np.save(out_dir / f"{tag}_best_Q.npy", q_save)

    q_final = q1 + q2 if args.double else q1
    np.savez_compressed(
        out_dir / f"{tag}_final.npz",
        Q=q_final,
        design=np.asarray(args.design),
        macro=np.asarray(args.macro),
    )
    np.save(out_dir / f"{tag}_final_Q.npy", q_final)
    np.save(out_dir / f"{tag}_visits.npy", visits)
    with (out_dir / f"{tag}_curve.json").open("w", encoding="utf-8") as file:
        json.dump({"tag": tag, "args": vars(args), "best_val": best_reward, "curve": curve}, file, indent=2)
    return tag


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", choices=sorted(DESIGNS), default="B")
    parser.add_argument("--double", action="store_true")
    parser.add_argument("--macro", action="store_true")
    parser.add_argument("--train_seed", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=CFG["train_episodes"])
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--alpha0", type=float, default=0.3)
    parser.add_argument("--alpha1", type=float, default=0.02)
    parser.add_argument("--eps_end", type=float, default=0.05)
    parser.add_argument("--eps_frac", type=float, default=0.6)
    parser.add_argument("--q_init", type=float, default=-40.0)
    parser.add_argument("--val_every", type=int, default=250)
    parser.add_argument("--out", default="results/q_learning")
    train(parser.parse_args())


if __name__ == "__main__":
    main()
