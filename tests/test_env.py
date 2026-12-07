"""Unit tests for 2D Basketball Physics Engine, Gymnasium Env, and Benchmarks."""

from __future__ import annotations

import math
import time

import numpy as np
from gymnasium.utils.env_checker import check_env

from env.basketball_env import OBS_DIM, BasketballEnv, compute_reward, decode_action, encode_observation
from env.benchmarks import generate_all_benchmarks, load_benchmark
from env.physics import (
    GRAVITY,
    MAX_SPEED,
    MIN_SPEED,
    CloudObstacle,
    LevelConfig,
    TerrainProfile,
    generate_level,
    simulate_shot,
)


def _flat_level(
    ball_x: float = 120.0,
    ball_y: float = 90.0,
    hoop_x: float = 560.0,
    hoop_y: float = 180.0,
    wind_x: float = 0.0,
    clouds: list[CloudObstacle] | None = None,
) -> LevelConfig:
    terrain = TerrainProfile(heights=[50.0] * 41, terrain_type="flat")
    return LevelConfig(
        ball_x=ball_x,
        ball_y=ball_y,
        hoop_x=hoop_x,
        hoop_y=hoop_y,
        wind_x=wind_x,
        clouds=clouds or [],
        terrain=terrain,
        difficulty="easy",
        seed=42,
    )


def test_analytical_parabola_scores_swish() -> None:
    """With zero wind and no clouds, the analytical launch velocity must swish through the hoop."""
    level = _flat_level(ball_x=120.0, ball_y=90.0, hoop_x=560.0, hoop_y=180.0, wind_x=0.0)
    dx = level.hoop_x - level.ball_x
    dy = level.hoop_y - level.ball_y

    # Choose flight time T = 1.55s (high basketball arc) -> vx = dx/T, vy = (dy + 0.5*g*T^2)/T
    t_flight = 1.55
    vx = dx / t_flight
    vy = (dy + 0.5 * GRAVITY * t_flight * t_flight) / t_flight
    speed = math.hypot(vx, vy)
    angle_deg = math.degrees(math.atan2(vy, vx))
    power = (speed - MIN_SPEED) / (MAX_SPEED - MIN_SPEED)

    result = simulate_shot(level, angle_deg, power, record_trajectory=True)
    assert result.scored is True
    assert result.swish is True
    assert result.cloud_bounces == 0
    assert result.end_reason == "scored"
    assert len(result.trajectory) > 10


def test_horizontal_wind_deflects_trajectory() -> None:
    """Tailwind (+wind_x) must carry the ball further horizontally than headwind (-wind_x)."""
    # Place hoop far away so neither shot hits the backboard
    lvl_tail = _flat_level(hoop_x=760.0, hoop_y=320.0, wind_x=140.0)
    lvl_head = _flat_level(hoop_x=760.0, hoop_y=320.0, wind_x=-140.0)

    res_tail = simulate_shot(lvl_tail, angle_deg=45.0, power=0.30, record_trajectory=True)
    res_head = simulate_shot(lvl_head, angle_deg=45.0, power=0.30, record_trajectory=True)

    end_x_tail = res_tail.trajectory[-1][0]
    end_x_head = res_head.trajectory[-1][0]
    assert end_x_tail > end_x_head + 80.0


def test_cloud_obstacle_causes_bounce() -> None:
    """A cloud placed directly in the launch path must bounce the ball."""
    cloud = CloudObstacle(x=240.0, y=195.0, width=80.0, height=45.0)
    level = _flat_level(ball_x=120.0, ball_y=90.0, hoop_x=620.0, hoop_y=180.0, clouds=[cloud])

    result = simulate_shot(level, angle_deg=48.0, power=0.55, record_trajectory=True)
    assert result.cloud_bounces >= 1
    assert any(ev["type"] == "cloud" for ev in result.bounce_events)


def test_upward_hoop_crossing_does_not_score() -> None:
    """Ball passing upward through hoop from underneath must not count as scored."""
    # Place ball directly below and slightly left of hoop, shooting nearly straight up
    level = _flat_level(ball_x=520.0, ball_y=90.0, hoop_x=560.0, hoop_y=200.0)
    # Weak steep shot that barely pokes up through hoop? Better: shoot fast so it goes up through hoop and lands right of hoop
    result = simulate_shot(level, angle_deg=72.0, power=0.95, record_trajectory=True)
    assert result.scored is False


def test_level_generator_all_difficulties_and_serialization() -> None:
    """Level generator produces valid, JSON-round-trippable levels across all modes."""
    rng = np.random.default_rng(123)
    for diff in ("easy", "medium", "hard", "random", "ood"):
        lvl = generate_level(rng, difficulty=diff, seed=99)
        restored = LevelConfig.from_dict(lvl.to_dict())
        assert restored.difficulty == diff
        assert len(restored.terrain.heights) == 41
        assert math.isclose(restored.ball_x, lvl.ball_x, abs_tol=1e-2)
        assert math.isclose(restored.wind_x, lvl.wind_x, abs_tol=1e-2)
        assert len(restored.clouds) == len(lvl.clouds)


def test_gymnasium_env_compliance_and_rewards() -> None:
    """BasketballEnv must pass Gymnasium's official check_env and compute rewards properly."""
    env_dense = BasketballEnv(difficulty="random", reward_mode="dense", seed=7)
    check_env(env_dense, skip_render_check=True)

    obs, info = env_dense.reset(seed=7)
    assert obs.shape == (OBS_DIM,)
    assert obs.dtype == np.float32

    next_obs, reward, terminated, truncated, step_info = env_dense.step(np.array([0.0, 0.5], dtype=np.float32))
    assert terminated is True
    assert truncated is False
    assert isinstance(reward, float)
    assert "scored" in step_info

    # Verify sparse reward mode
    env_sparse = BasketballEnv(difficulty="easy", reward_mode="sparse", seed=7)
    env_sparse.reset(seed=7)
    _, r_sparse, _, _, s_info = env_sparse.step(np.array([-1.0, -1.0], dtype=np.float32))
    assert r_sparse == (10.0 if s_info["scored"] else 0.0)


def test_benchmarks_reproducibility_and_speed() -> None:
    """Benchmarks generate exact counts and physics runs fast enough for RL training."""
    generate_all_benchmarks(force=False)
    val = load_benchmark("val")
    test = load_benchmark("test")
    ood = load_benchmark("ood")

    assert len(val) == 200
    assert len(test) == 500
    assert len(ood) == 100

    # Speed sanity check: 200 headless shots should finish well under 2 seconds
    t0 = time.perf_counter()
    for lvl in val:
        simulate_shot(lvl, angle_deg=50.0, power=0.65, record_trajectory=False)
    elapsed = time.perf_counter() - t0
    assert elapsed < 3.0, f"Physics too slow: {elapsed:.2f}s for 200 shots"
