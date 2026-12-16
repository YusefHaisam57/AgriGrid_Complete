"""Validation tests for the tabular Q-learning agents and delivered checkpoints."""
from pathlib import Path

import numpy as np

from algos.q_learning.train_q import DESIGNS, N_ACTIONS, QAgent

ROOT = Path(__file__).resolve().parents[1]


def sample_observation(seed: int = 5) -> np.ndarray:
    rng = np.random.default_rng(seed)
    obs = np.zeros(20, dtype=np.float64)
    angle = rng.uniform(-np.pi, np.pi)
    obs[0:2] = (np.sin(angle), np.cos(angle))
    obs[2] = rng.uniform(0.0, 1.0)
    obs[3:7] = rng.uniform(0.2, 0.95, size=4)
    obs[7:11] = rng.uniform(0.1, 0.9, size=4)
    obs[11:15] = rng.uniform(0.1, 0.9, size=4)
    obs[15] = rng.uniform(0.0, 1.0)
    obs[16] = rng.uniform(0.0, 1.0)
    obs[17] = rng.uniform(0.4, 1.0)
    obs[18] = rng.uniform(0.0, 1.0)
    obs[19] = rng.uniform(-0.5, 1.0)
    return obs


def t_state_encoders_within_bounds():
    rng = np.random.default_rng(12)
    for _ in range(1000):
        obs = sample_observation(int(rng.integers(0, 100000)))
        for design, (encoder, n_states) in DESIGNS.items():
            state = int(encoder(obs))
            assert 0 <= state < n_states, (design, state, n_states)


def t_delivered_policy_checkpoints_load_and_act():
    paths = [
        ROOT / "results/q_learning/q_plain_A_s2_best.npz",
        ROOT / "results/q_learning/q_plain_B_s2_best.npz",
        ROOT / "results/q_learning/q_plain_C_s2_best.npz",
        ROOT / "results/q_learning/q_plain_M_macro_s2_best.npz",
    ]
    for path in paths:
        agent = QAgent(path)
        for seed in range(10):
            action = agent.act(sample_observation(seed))
            assert isinstance(action, int) and 0 <= action < N_ACTIONS, (path.name, action)


def t_deterministic_greedy_policy():
    agent = QAgent(ROOT / "results/q_learning/q_plain_A_s2_best.npz")
    obs = sample_observation(88)
    assert agent.act(obs) == agent.act(obs.copy())


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("t_"):
            fn()
            print("OK", name)
    print("all Q-learning tests passed")
