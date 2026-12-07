"""Gymnasium Environment for 2D Wind & Obstacle Basketball (1-Step Continuous Control).

Shared preprocessing functions (`encode_observation`, `decode_action`) are used
identically by both RL training and Web/ONNX inference to guarantee zero drift.
"""

from __future__ import annotations

import math
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from env.physics import (
    ARENA_HEIGHT,
    ARENA_WIDTH,
    MAX_ANGLE_DEG,
    MAX_CLOUDS,
    MAX_WIND_X,
    MIN_ANGLE_DEG,
    LevelConfig,
    ShotResult,
    generate_level,
    simulate_shot,
)

TERRAIN_SAMPLES: int = 8
CLOUD_FEATURES_PER_SLOT: int = 5
OBS_DIM: int = 6 + 1 + TERRAIN_SAMPLES + MAX_CLOUDS * CLOUD_FEATURES_PER_SLOT  # 30


def encode_observation(level: LevelConfig) -> np.ndarray:
    """Convert a LevelConfig into a normalized 30-dim float32 observation vector."""
    feats: list[float] = [
        level.ball_x / ARENA_WIDTH,
        level.ball_y / ARENA_HEIGHT,
        level.hoop_x / ARENA_WIDTH,
        level.hoop_y / ARENA_HEIGHT,
        (level.hoop_x - level.ball_x) / ARENA_WIDTH,
        (level.hoop_y - level.ball_y) / ARENA_HEIGHT,
        level.wind_x / MAX_WIND_X,
    ]

    # Sample terrain elevation evenly between ball_x and hoop_x
    sample_xs = np.linspace(level.ball_x, level.hoop_x, TERRAIN_SAMPLES)
    for sx in sample_xs:
        feats.append(level.terrain.height_at(float(sx)) / ARENA_HEIGHT)

    # Fixed-slot cloud encoding (sorted left-to-right; cap at MAX_CLOUDS for OOD compatibility)
    clouds_sorted = sorted(level.clouds, key=lambda c: c.x)[:MAX_CLOUDS]
    for i in range(MAX_CLOUDS):
        if i < len(clouds_sorted):
            c = clouds_sorted[i]
            feats.extend(
                [
                    1.0,
                    (c.x - level.ball_x) / ARENA_WIDTH,
                    (c.y - level.ball_y) / ARENA_HEIGHT,
                    c.width / ARENA_WIDTH,
                    c.height / ARENA_HEIGHT,
                ]
            )
        else:
            feats.extend([0.0, 0.0, 0.0, 0.0, 0.0])

    return np.asarray(feats, dtype=np.float32)


def decode_action(action: np.ndarray | list[float]) -> tuple[float, float]:
    """Map continuous action in [-1, 1]^2 to (angle_deg, power in [0, 1])."""
    a0 = float(np.clip(action[0], -1.0, 1.0))
    a1 = float(np.clip(action[1], -1.0, 1.0))
    angle_deg = MIN_ANGLE_DEG + (a0 + 1.0) * 0.5 * (MAX_ANGLE_DEG - MIN_ANGLE_DEG)
    power = (a1 + 1.0) * 0.5
    return angle_deg, power


def compute_reward(result: ShotResult, reward_mode: str = "dense") -> float:
    """Compute scalar RL reward from a ShotResult."""
    if reward_mode == "sparse":
        return 10.0 if result.scored else 0.0

    # Dense shaped reward
    proximity = 2.0 * math.exp(-result.min_dist_to_hoop / 110.0)
    reward = proximity
    if result.scored:
        reward += 10.0
        if result.swish:
            reward += 1.0
    elif result.cloud_bounces > 0:
        # Small penalty only if cloud bounce leads to a miss (trick shots stay rewarded!)
        reward -= 0.3
    return float(reward)


class BasketballEnv(gym.Env):
    """1-Step Continuous-Control Gymnasium Environment for 2D Wind & Obstacle Basketball."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        difficulty: str = "random",
        reward_mode: str = "dense",
        levels: list[LevelConfig] | None = None,
        seed: int | None = None,
    ) -> None:
        super().__init__()
        if reward_mode not in ("sparse", "dense"):
            raise ValueError(f"Unsupported reward_mode: {reward_mode}")

        self.difficulty = difficulty
        self.reward_mode = reward_mode
        self.fixed_levels = levels
        self._level_cursor = 0
        self._rng = np.random.default_rng(seed)
        self.current_level: LevelConfig | None = None

        self.observation_space = spaces.Box(
            low=-2.0,
            high=2.0,
            shape=(OBS_DIM,),
            dtype=np.float32,
        )
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(2,),
            dtype=np.float32,
        )

    def set_difficulty(self, difficulty: str) -> None:
        """Update procedural generation difficulty (used for Curriculum Learning)."""
        self.difficulty = difficulty

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        if options and "level" in options and isinstance(options["level"], LevelConfig):
            self.current_level = options["level"]
        elif self.fixed_levels is not None and len(self.fixed_levels) > 0:
            idx = self._level_cursor % len(self.fixed_levels)
            self._level_cursor += 1
            self.current_level = self.fixed_levels[idx]
        else:
            lvl_seed = int(self._rng.integers(0, 2**31 - 1))
            self.current_level = generate_level(self._rng, difficulty=self.difficulty, seed=lvl_seed)

        obs = encode_observation(self.current_level)
        info = {"difficulty": self.current_level.difficulty, "seed": self.current_level.seed}
        return obs, info

    def step(
        self,
        action: np.ndarray,
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self.current_level is None:
            raise RuntimeError("Environment must be reset() before calling step().")

        angle_deg, power = decode_action(action)
        result = simulate_shot(self.current_level, angle_deg, power, record_trajectory=False)
        reward = compute_reward(result, reward_mode=self.reward_mode)

        obs = encode_observation(self.current_level)
        terminated = True  # 1-step continuous control episode
        truncated = False
        info = {
            "scored": result.scored,
            "swish": result.swish,
            "cloud_bounces": result.cloud_bounces,
            "rim_bounces": result.rim_bounces,
            "backboard_bounces": result.backboard_bounces,
            "min_dist_to_hoop": result.min_dist_to_hoop,
            "end_reason": result.end_reason,
            "angle_deg": result.angle_deg,
            "power": result.power,
            "difficulty": self.current_level.difficulty,
        }
        return obs, reward, terminated, truncated, info
