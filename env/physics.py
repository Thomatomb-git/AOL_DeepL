"""Pure 2D Basketball Physics Engine (Headless & Web-compatible).

Coordinate system:
- Origin (0, 0) is bottom-left of the arena.
- X increases to the right: [0, ARENA_WIDTH]
- Y increases upward: [0, ARENA_HEIGHT]
- Gravity acts downward (-Y), horizontal wind acts along X (+right / -left).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

# Arena & Physics Constants
ARENA_WIDTH: float = 800.0
ARENA_HEIGHT: float = 500.0
GRAVITY: float = 500.0  # px / s^2 downward

BALL_RADIUS: float = 12.0
HOOP_RADIUS: float = 24.0  # opening diameter = 48 px (2x ball diameter)
RIM_RADIUS: float = 4.0

BACKBOARD_THICKNESS: float = 8.0
BACKBOARD_OFFSET_X: float = HOOP_RADIUS + 4.0
BACKBOARD_BOTTOM_OFFSET: float = -12.0
BACKBOARD_TOP_OFFSET: float = 58.0

MIN_ANGLE_DEG: float = 10.0
MAX_ANGLE_DEG: float = 85.0
MIN_SPEED: float = 250.0
MAX_SPEED: float = 950.0

MAX_WIND_X: float = 160.0  # px / s^2 (training range: [-160, +160])
OOD_MAX_WIND_X: float = 240.0

CLOUD_RESTITUTION: float = 0.78
RIM_RESTITUTION: float = 0.65
BACKBOARD_RESTITUTION: float = 0.75

TERRAIN_RESOLUTION: int = 41  # samples at x = 0, 20, 40, ..., 800
MAX_CLOUDS: int = 3

DT: float = 1.0 / 60.0
SUBSTEPS: int = 2
MAX_SIM_TIME: float = 5.5  # seconds


@dataclass
class CloudObstacle:
    """Static rectangular (bouncy cloud) obstacle centered at (x, y)."""

    x: float
    y: float
    width: float
    height: float

    def to_dict(self) -> dict[str, float]:
        return {
            "x": round(float(self.x), 3),
            "y": round(float(self.y), 3),
            "width": round(float(self.width), 3),
            "height": round(float(self.height), 3),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CloudObstacle":
        return cls(
            x=float(data["x"]),
            y=float(data["y"]),
            width=float(data["width"]),
            height=float(data["height"]),
        )


@dataclass
class TerrainProfile:
    """Piecewise-linear terrain heightmap across [0, ARENA_WIDTH]."""

    heights: list[float]
    terrain_type: str = "flat"

    def height_at(self, x: float) -> float:
        """Linearly interpolate terrain height at horizontal coordinate x."""
        n = len(self.heights)
        if n == 0:
            return 0.0
        if n == 1:
            return self.heights[0]

        clamped_x = max(0.0, min(ARENA_WIDTH, float(x)))
        pos = (clamped_x / ARENA_WIDTH) * (n - 1)
        idx = int(pos)
        if idx >= n - 1:
            return self.heights[-1]
        frac = pos - idx
        return self.heights[idx] * (1.0 - frac) + self.heights[idx + 1] * frac

    def to_dict(self) -> dict[str, Any]:
        return {
            "heights": [round(float(h), 3) for h in self.heights],
            "terrain_type": self.terrain_type,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TerrainProfile":
        return cls(
            heights=[float(h) for h in data["heights"]],
            terrain_type=str(data.get("terrain_type", "custom")),
        )


@dataclass
class LevelConfig:
    """Complete deterministic specification of a single game scenario."""

    ball_x: float
    ball_y: float
    hoop_x: float
    hoop_y: float
    wind_x: float
    clouds: list[CloudObstacle]
    terrain: TerrainProfile
    difficulty: str = "random"
    seed: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ball_x": round(float(self.ball_x), 3),
            "ball_y": round(float(self.ball_y), 3),
            "hoop_x": round(float(self.hoop_x), 3),
            "hoop_y": round(float(self.hoop_y), 3),
            "wind_x": round(float(self.wind_x), 3),
            "clouds": [c.to_dict() for c in self.clouds],
            "terrain": self.terrain.to_dict(),
            "difficulty": self.difficulty,
            "seed": self.seed,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LevelConfig":
        return cls(
            ball_x=float(data["ball_x"]),
            ball_y=float(data["ball_y"]),
            hoop_x=float(data["hoop_x"]),
            hoop_y=float(data["hoop_y"]),
            wind_x=float(data["wind_x"]),
            clouds=[CloudObstacle.from_dict(c) for c in data.get("clouds", [])],
            terrain=TerrainProfile.from_dict(data["terrain"]),
            difficulty=str(data.get("difficulty", "custom")),
            seed=data.get("seed"),
        )


@dataclass
class ShotResult:
    """Outcome and telemetry of a single simulated basketball shot."""

    scored: bool
    swish: bool
    cloud_bounces: int
    rim_bounces: int
    backboard_bounces: int
    min_dist_to_hoop: float
    end_reason: str
    angle_deg: float
    power: float
    flight_time: float
    trajectory: list[tuple[float, float]] = field(default_factory=list)
    bounce_events: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "scored": self.scored,
            "swish": self.swish,
            "cloud_bounces": self.cloud_bounces,
            "rim_bounces": self.rim_bounces,
            "backboard_bounces": self.backboard_bounces,
            "min_dist_to_hoop": round(float(self.min_dist_to_hoop), 3),
            "end_reason": self.end_reason,
            "angle_deg": round(float(self.angle_deg), 3),
            "power": round(float(self.power), 4),
            "flight_time": round(float(self.flight_time), 3),
            "trajectory": [[round(x, 2), round(y, 2)] for x, y in self.trajectory],
            "bounce_events": self.bounce_events,
        }


def action_to_launch_params(angle_deg: float, power: float) -> tuple[float, float, float, float]:
    """Convert angle (degrees) and normalized power [0, 1] into clamped params and (vx, vy)."""
    clamped_angle = max(MIN_ANGLE_DEG, min(MAX_ANGLE_DEG, float(angle_deg)))
    clamped_power = max(0.0, min(1.0, float(power)))
    speed = MIN_SPEED + clamped_power * (MAX_SPEED - MIN_SPEED)
    rad = math.radians(clamped_angle)
    vx = speed * math.cos(rad)
    vy = speed * math.sin(rad)
    return clamped_angle, clamped_power, vx, vy


def _resolve_circle_aabb(
    x: float,
    y: float,
    vx: float,
    vy: float,
    radius: float,
    box_x: float,
    box_y: float,
    box_w: float,
    box_h: float,
    restitution: float,
) -> tuple[float, float, float, float, bool]:
    """Resolve elastic collision between a circle and an axis-aligned box centered at (box_x, box_y)."""
    half_w = box_w * 0.5
    half_h = box_h * 0.5
    min_x = box_x - half_w
    max_x = box_x + half_w
    min_y = box_y - half_h
    max_y = box_y + half_h

    closest_x = max(min_x, min(x, max_x))
    closest_y = max(min_y, min(y, max_y))

    dx = x - closest_x
    dy = y - closest_y
    dist_sq = dx * dx + dy * dy

    if dist_sq >= radius * radius:
        return x, y, vx, vy, False

    if dist_sq > 1e-9:
        dist = math.sqrt(dist_sq)
        nx = dx / dist
        ny = dy / dist
        penetration = radius - dist
    else:
        # Ball center is inside the box; push out along the shallowest axis
        left_pen = abs(x - min_x)
        right_pen = abs(max_x - x)
        bottom_pen = abs(y - min_y)
        top_pen = abs(max_y - y)
        min_pen = min(left_pen, right_pen, bottom_pen, top_pen)
        if min_pen == left_pen:
            nx, ny, penetration = -1.0, 0.0, left_pen + radius
        elif min_pen == right_pen:
            nx, ny, penetration = 1.0, 0.0, right_pen + radius
        elif min_pen == bottom_pen:
            nx, ny, penetration = 0.0, -1.0, bottom_pen + radius
        else:
            nx, ny, penetration = 0.0, 1.0, top_pen + radius

    x += nx * penetration
    y += ny * penetration

    vn = vx * nx + vy * ny
    if vn < 0.0:
        vx -= (1.0 + restitution) * vn * nx
        vy -= (1.0 + restitution) * vn * ny
        return x, y, vx, vy, True

    return x, y, vx, vy, False


def _resolve_circle_circle(
    x: float,
    y: float,
    vx: float,
    vy: float,
    r1: float,
    cx: float,
    cy: float,
    r2: float,
    restitution: float,
) -> tuple[float, float, float, float, bool]:
    """Resolve elastic collision between the ball and a static circular rim endpoint."""
    dx = x - cx
    dy = y - cy
    min_dist = r1 + r2
    dist_sq = dx * dx + dy * dy

    if dist_sq >= min_dist * min_dist:
        return x, y, vx, vy, False

    dist = math.sqrt(dist_sq) if dist_sq > 1e-9 else 1e-4
    nx = dx / dist
    ny = dy / dist
    penetration = min_dist - dist

    x += nx * penetration
    y += ny * penetration

    vn = vx * nx + vy * ny
    if vn < 0.0:
        vx -= (1.0 + restitution) * vn * nx
        vy -= (1.0 + restitution) * vn * ny
        return x, y, vx, vy, True

    return x, y, vx, vy, False


def simulate_shot(
    level: LevelConfig,
    angle_deg: float,
    power: float,
    record_trajectory: bool = False,
) -> ShotResult:
    """Run deterministic 2D physics simulation for one basketball shot."""
    clamped_angle, clamped_power, vx, vy = action_to_launch_params(angle_deg, power)

    x = level.ball_x
    y = level.ball_y

    hoop_x = level.hoop_x
    hoop_y = level.hoop_y
    left_rim_x = hoop_x - HOOP_RADIUS
    right_rim_x = hoop_x + HOOP_RADIUS

    bb_x = hoop_x + BACKBOARD_OFFSET_X + BACKBOARD_THICKNESS * 0.5
    bb_y = hoop_y + (BACKBOARD_BOTTOM_OFFSET + BACKBOARD_TOP_OFFSET) * 0.5
    bb_w = BACKBOARD_THICKNESS
    bb_h = BACKBOARD_TOP_OFFSET - BACKBOARD_BOTTOM_OFFSET

    sub_dt = DT / SUBSTEPS
    max_frames = int(MAX_SIM_TIME / DT)

    scored = False
    cloud_bounces = 0
    rim_bounces = 0
    backboard_bounces = 0
    min_dist = math.hypot(x - hoop_x, y - hoop_y)
    end_reason = "timeout"

    trajectory: list[tuple[float, float]] = [(x, y)] if record_trajectory else []
    bounce_events: list[dict[str, Any]] = []

    post_score_frames = 0
    flight_time = 0.0

    for frame in range(1, max_frames + 1):
        for _ in range(SUBSTEPS):
            prev_x, prev_y = x, y

            # Semi-implicit Euler integration with gravity + horizontal wind
            vx += level.wind_x * sub_dt
            vy -= GRAVITY * sub_dt
            x += vx * sub_dt
            y += vy * sub_dt

            # Cloud obstacle collisions (static bouncy AABBs)
            for cloud in level.clouds:
                x, y, vx, vy, hit = _resolve_circle_aabb(
                    x, y, vx, vy, BALL_RADIUS,
                    cloud.x, cloud.y, cloud.width, cloud.height,
                    CLOUD_RESTITUTION,
                )
                if hit:
                    cloud_bounces += 1
                    if record_trajectory:
                        bounce_events.append({"type": "cloud", "x": round(x, 2), "y": round(y, 2), "frame": frame})

            # Backboard collision
            x, y, vx, vy, hit_bb = _resolve_circle_aabb(
                x, y, vx, vy, BALL_RADIUS,
                bb_x, bb_y, bb_w, bb_h,
                BACKBOARD_RESTITUTION,
            )
            if hit_bb:
                backboard_bounces += 1
                if record_trajectory:
                    bounce_events.append({"type": "backboard", "x": round(x, 2), "y": round(y, 2), "frame": frame})

            # Left & Right Rim collisions
            x, y, vx, vy, hit_lr = _resolve_circle_circle(
                x, y, vx, vy, BALL_RADIUS, left_rim_x, hoop_y, RIM_RADIUS, RIM_RESTITUTION
            )
            if hit_lr:
                rim_bounces += 1
                if record_trajectory:
                    bounce_events.append({"type": "rim", "x": round(x, 2), "y": round(y, 2), "frame": frame})

            x, y, vx, vy, hit_rr = _resolve_circle_circle(
                x, y, vx, vy, BALL_RADIUS, right_rim_x, hoop_y, RIM_RADIUS, RIM_RESTITUTION
            )
            if hit_rr:
                rim_bounces += 1
                if record_trajectory:
                    bounce_events.append({"type": "rim", "x": round(x, 2), "y": round(y, 2), "frame": frame})

            # Track closest approach to hoop center
            dist = math.hypot(x - hoop_x, y - hoop_y)
            if dist < min_dist:
                min_dist = dist

            # Score check: ball crosses hoop plane downward inside rim opening
            if not scored and prev_y >= hoop_y and y < hoop_y:
                denom = prev_y - y
                t = (prev_y - hoop_y) / denom if denom > 1e-9 else 0.5
                x_cross = prev_x + t * (x - prev_x)
                if abs(x_cross - hoop_x) <= (HOOP_RADIUS - BALL_RADIUS * 0.35):
                    scored = True
                    end_reason = "scored"
                    min_dist = 0.0
                    # Gentle net drag for visual polish
                    vx *= 0.35
                    vy *= 0.55

            # Terrain / Out-of-bounds termination
            ground_y = level.terrain.height_at(x)
            if y - BALL_RADIUS <= ground_y:
                y = ground_y + BALL_RADIUS
                if not scored:
                    end_reason = "terrain"
                if record_trajectory:
                    trajectory.append((x, y))
                flight_time = frame * DT
                swish = scored and rim_bounces == 0 and backboard_bounces == 0 and cloud_bounces == 0
                return ShotResult(
                    scored=scored,
                    swish=swish,
                    cloud_bounces=cloud_bounces,
                    rim_bounces=rim_bounces,
                    backboard_bounces=backboard_bounces,
                    min_dist_to_hoop=min_dist,
                    end_reason=end_reason,
                    angle_deg=clamped_angle,
                    power=clamped_power,
                    flight_time=flight_time,
                    trajectory=trajectory,
                    bounce_events=bounce_events,
                )

            if x < -BALL_RADIUS * 2 or x > ARENA_WIDTH + BALL_RADIUS * 2 or y < -BALL_RADIUS * 2:
                if not scored:
                    end_reason = "out_of_bounds"
                flight_time = frame * DT
                swish = scored and rim_bounces == 0 and backboard_bounces == 0 and cloud_bounces == 0
                return ShotResult(
                    scored=scored,
                    swish=swish,
                    cloud_bounces=cloud_bounces,
                    rim_bounces=rim_bounces,
                    backboard_bounces=backboard_bounces,
                    min_dist_to_hoop=min_dist,
                    end_reason=end_reason,
                    angle_deg=clamped_angle,
                    power=clamped_power,
                    flight_time=flight_time,
                    trajectory=trajectory,
                    bounce_events=bounce_events,
                )

        flight_time = frame * DT
        if record_trajectory:
            trajectory.append((x, y))

        if scored:
            if not record_trajectory:
                break
            post_score_frames += 1
            if post_score_frames >= 16:
                break

    swish = scored and rim_bounces == 0 and backboard_bounces == 0 and cloud_bounces == 0
    return ShotResult(
        scored=scored,
        swish=swish,
        cloud_bounces=cloud_bounces,
        rim_bounces=rim_bounces,
        backboard_bounces=backboard_bounces,
        min_dist_to_hoop=min_dist,
        end_reason=end_reason,
        angle_deg=clamped_angle,
        power=clamped_power,
        flight_time=flight_time,
        trajectory=trajectory,
        bounce_events=bounce_events,
    )


def generate_terrain(rng: np.random.Generator, terrain_type: str | None = None, steep_scale: float = 1.0) -> TerrainProfile:
    """Generate a smooth 1D heightmap across [0, ARENA_WIDTH]."""
    if terrain_type is None:
        terrain_type = str(rng.choice(["flat", "hill_to_valley", "valley_to_hill", "undulating"]))

    xs = np.linspace(0.0, 1.0, TERRAIN_RESOLUTION)
    base = 55.0

    if terrain_type == "flat":
        level_h = float(rng.uniform(40.0, 80.0))
        heights = np.full_like(xs, level_h)
    elif terrain_type == "hill_to_valley":
        amp = float(rng.uniform(55.0, 105.0)) * steep_scale
        # Smoothly descends from left hill to right valley
        heights = base + amp * (0.5 * (1.0 + np.cos(np.pi * xs)))
        heights += float(rng.uniform(-12.0, 12.0)) * np.sin(2.0 * np.pi * xs)
    elif terrain_type == "valley_to_hill":
        amp = float(rng.uniform(55.0, 105.0)) * steep_scale
        # Smoothly ascends from left valley to right hill
        heights = base + amp * (0.5 * (1.0 - np.cos(np.pi * xs)))
        heights += float(rng.uniform(-12.0, 12.0)) * np.sin(2.0 * np.pi * xs)
    else:  # undulating (random hills & valleys)
        a1 = float(rng.uniform(25.0, 65.0)) * steep_scale
        a2 = float(rng.uniform(12.0, 32.0)) * steep_scale
        p1 = float(rng.uniform(0.0, 2.0 * math.pi))
        p2 = float(rng.uniform(0.0, 2.0 * math.pi))
        heights = 95.0 + a1 * np.sin(1.5 * math.pi * xs + p1) + a2 * np.sin(3.0 * math.pi * xs + p2)

    heights = np.clip(heights, 25.0, 210.0)
    return TerrainProfile(heights=[float(h) for h in heights], terrain_type=terrain_type)


def generate_level(
    rng: np.random.Generator,
    difficulty: str = "random",
    seed: int | None = None,
    terrain_type: str | None = None,
    wind_x_override: float | None = None,
    num_clouds_override: int | None = None,
) -> LevelConfig:
    """Procedurally generate a solvable 2D basketball level."""
    steep_scale = 1.25 if difficulty == "ood" else 1.0

    if difficulty == "easy":
        t_type = terrain_type or "flat"
        terrain = generate_terrain(rng, terrain_type=t_type, steep_scale=1.0)
        wind_x = 0.0 if wind_x_override is None else float(wind_x_override)
        num_clouds = 0 if num_clouds_override is None else int(num_clouds_override)
    elif difficulty == "medium":
        terrain = generate_terrain(rng, terrain_type=terrain_type, steep_scale=1.0)
        wind_x = float(rng.uniform(-MAX_WIND_X, MAX_WIND_X)) if wind_x_override is None else float(wind_x_override)
        num_clouds = 0 if num_clouds_override is None else int(num_clouds_override)
    elif difficulty == "hard":
        terrain = generate_terrain(rng, terrain_type=terrain_type, steep_scale=1.0)
        wind_x = float(rng.uniform(-MAX_WIND_X, MAX_WIND_X)) if wind_x_override is None else float(wind_x_override)
        num_clouds = int(rng.integers(1, MAX_CLOUDS + 1)) if num_clouds_override is None else int(num_clouds_override)
    elif difficulty == "ood":
        terrain = generate_terrain(rng, terrain_type=terrain_type, steep_scale=steep_scale)
        if wind_x_override is None:
            sign = -1.0 if rng.random() < 0.5 else 1.0
            wind_x = float(sign * rng.uniform(MAX_WIND_X + 10.0, OOD_MAX_WIND_X))
        else:
            wind_x = float(wind_x_override)
        num_clouds = int(rng.integers(2, 5)) if num_clouds_override is None else int(num_clouds_override)
    elif difficulty == "cloud_rich":
        # Weighted mix: 15% 0-cloud (retains Easy/Medium mastery) + 85% 1-3 clouds
        terrain = generate_terrain(rng, terrain_type=terrain_type, steep_scale=1.0)
        wind_x = float(rng.uniform(-MAX_WIND_X, MAX_WIND_X)) if wind_x_override is None else float(wind_x_override)
        if num_clouds_override is None:
            num_clouds = int(rng.choice([0, 1, 2, 3], p=[0.15, 0.25, 0.30, 0.30]))
        else:
            num_clouds = int(num_clouds_override)
    else:  # "random" (full training distribution)
        terrain = generate_terrain(rng, terrain_type=terrain_type, steep_scale=1.0)
        wind_x = float(rng.uniform(-MAX_WIND_X, MAX_WIND_X)) if wind_x_override is None else float(wind_x_override)
        num_clouds = int(rng.integers(0, MAX_CLOUDS + 1)) if num_clouds_override is None else int(num_clouds_override)

    ball_x = float(rng.uniform(75.0, 185.0))
    ball_y = terrain.height_at(ball_x) + BALL_RADIUS + 20.0

    hoop_x = float(rng.uniform(520.0, 700.0))
    pole_height = float(rng.uniform(65.0, 125.0))
    hoop_y = float(np.clip(terrain.height_at(hoop_x) + pole_height, 105.0, 355.0))

    # Spawn static cloud obstacles with safe clearance from ball, hoop, terrain, and other clouds
    clouds: list[CloudObstacle] = []
    min_cx = ball_x + 95.0
    max_cx = hoop_x - 95.0

    for _ in range(num_clouds):
        for _attempt in range(30):
            cw = float(rng.uniform(52.0, 88.0))
            ch = float(rng.uniform(26.0, 42.0))
            cx = float(rng.uniform(min_cx, max_cx))
            ground_here = terrain.height_at(cx)
            min_cy = ground_here + ch * 0.5 + 48.0
            max_cy = min(ARENA_HEIGHT - 85.0, 415.0)
            if min_cy >= max_cy:
                continue
            cy = float(rng.uniform(min_cy, max_cy))

            # Safe radius from ball and hoop
            if math.hypot(cx - ball_x, cy - ball_y) < 105.0:
                continue
            if math.hypot(cx - hoop_x, cy - hoop_y) < 105.0:
                continue

            # Avoid overlapping existing clouds
            overlap = False
            for other in clouds:
                if abs(cx - other.x) < (cw + other.width) * 0.5 + 22.0 and abs(cy - other.y) < (ch + other.height) * 0.5 + 22.0:
                    overlap = True
                    break
            if not overlap:
                clouds.append(CloudObstacle(x=cx, y=cy, width=cw, height=ch))
                break

    # Sort clouds left-to-right for permutation-consistent state encoding
    clouds.sort(key=lambda c: c.x)

    return LevelConfig(
        ball_x=ball_x,
        ball_y=ball_y,
        hoop_x=hoop_x,
        hoop_y=hoop_y,
        wind_x=wind_x,
        clouds=clouds,
        terrain=terrain,
        difficulty=difficulty,
        seed=seed,
    )
