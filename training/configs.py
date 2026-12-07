"""Structured Experiment Configurations (Baseline + E1–E4) using PPO & SAC.

Every experiment changes ONE clear variable relative to its reference so
results map directly to the COMP6826001 Deep Learning experimental rubric.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    display_name: str
    algo: str  # "PPO" | "SAC"
    reward_mode: str  # "sparse" | "dense"
    net_arch: list[int]
    total_timesteps: int
    learning_rate: float
    difficulty: str = "random"
    # Optional curriculum: list of (start_timestep, difficulty)
    curriculum: list[tuple[int, str]] = field(default_factory=list)
    eval_freq: int = 5_000
    seed: int = 42
    description: str = ""


EXPERIMENTS: dict[str, ExperimentConfig] = {
    "baseline_ppo_sparse": ExperimentConfig(
        name="baseline_ppo_sparse",
        display_name="Baseline: PPO (Sparse Reward)",
        algo="PPO",
        reward_mode="sparse",
        net_arch=[64, 64],
        total_timesteps=80_000,
        learning_rate=3e-4,
        difficulty="random",
        eval_freq=5_000,
        seed=42,
        description="Baseline on-policy PPO with sparse reward (+10 score, 0 miss) and MLP [64, 64].",
    ),
    "e1_ppo_shaped": ExperimentConfig(
        name="e1_ppo_shaped",
        display_name="E1: PPO (Dense Shaped Reward)",
        algo="PPO",
        reward_mode="dense",
        net_arch=[64, 64],
        total_timesteps=80_000,
        learning_rate=3e-4,
        difficulty="random",
        eval_freq=5_000,
        seed=42,
        description="Variable changed: Reward Shaping (sparse -> dense proximity + swish bonus).",
    ),
    "e2_sac_shaped": ExperimentConfig(
        name="e2_sac_shaped",
        display_name="E2: SAC (Off-Policy, Dense Reward)",
        algo="SAC",
        reward_mode="dense",
        net_arch=[64, 64],
        total_timesteps=50_000,
        learning_rate=3e-4,
        difficulty="random",
        eval_freq=5_000,
        seed=42,
        description="Variable changed: Algorithm (PPO on-policy -> SAC off-policy with replay buffer).",
    ),
    "e3_sac_curriculum": ExperimentConfig(
        name="e3_sac_curriculum",
        display_name="E3: SAC + Curriculum Learning",
        algo="SAC",
        reward_mode="dense",
        net_arch=[64, 64],
        total_timesteps=50_000,
        learning_rate=3e-4,
        difficulty="easy",
        curriculum=[
            (0, "easy"),
            (12_000, "medium"),
            (26_000, "random"),
        ],
        eval_freq=5_000,
        seed=42,
        description="Variable changed: Training Strategy (direct random -> Easy -> Medium -> Random curriculum).",
    ),
    "e4_sac_large_net": ExperimentConfig(
        name="e4_sac_large_net",
        display_name="E4: SAC (Larger MLP [256, 256])",
        algo="SAC",
        reward_mode="dense",
        net_arch=[256, 256],
        total_timesteps=50_000,
        learning_rate=3e-4,
        difficulty="random",
        eval_freq=5_000,
        seed=42,
        description="Variable changed: Network Capacity (MLP [64, 64] -> MLP [256, 256]).",
    ),
    "e5_sac_best": ExperimentConfig(
        name="e5_sac_best",
        display_name="E5: SAC Tuned ([128, 128], 120k, Cloud-Rich)",
        algo="SAC",
        reward_mode="dense",
        net_arch=[128, 128],
        total_timesteps=120_000,
        learning_rate=3e-4,
        difficulty="cloud_rich",
        eval_freq=10_000,
        seed=42,
        description="Combined best setup: MLP [128, 128] + 120k steps + cloud-rich sampling (85% clouds).",
    ),
}
