"""FastAPI Web Backend for 2D Wind & Obstacle Basketball DRL Demo.

Uses the exact same `env.physics` engine and `env.basketball_env.encode_observation`
preprocessing as RL training to guarantee zero physics mismatch.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from env.basketball_env import decode_action, encode_observation
from env.benchmarks import load_benchmark
from env.physics import (
    ARENA_HEIGHT,
    ARENA_WIDTH,
    BALL_RADIUS,
    HOOP_RADIUS,
    MAX_WIND_X,
    LevelConfig,
    generate_level,
    simulate_shot,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = Path(__file__).resolve().parent / "static"
MODELS_DIR = ROOT_DIR / "models"

app = FastAPI(title="AOL DeepL — 2D Basketball DRL Arena", version="1.0.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# Cache for loaded ONNX inference sessions (populated in Fase 3+)
_ONNX_SESSIONS: dict[str, Any] = {}
_BENCHMARK_CACHE: dict[str, list[LevelConfig]] = {}


def _discover_onnx_models() -> list[dict[str, str]]:
    """Find exported .onnx models in models/ plus a built-in random baseline."""
    models: list[dict[str, str]] = []
    if MODELS_DIR.exists():
        for path in sorted(MODELS_DIR.glob("*.onnx")):
            models.append({"id": path.stem, "label": path.stem.replace("_", " ").upper(), "type": "onnx"})
    models.append({"id": "random_agent", "label": "Random Agent (Untrained Baseline)", "type": "random"})
    return models


def _predict_onnx(model_id: str, obs: np.ndarray) -> tuple[np.ndarray, float]:
    """Run ONNX Runtime inference on a single 30-dim observation vector."""
    import onnxruntime as ort

    if model_id not in _ONNX_SESSIONS:
        model_path = MODELS_DIR / f"{model_id}.onnx"
        if not model_path.exists():
            raise HTTPException(status_code=404, detail=f"Model '{model_id}' not found.")
        _ONNX_SESSIONS[model_id] = ort.InferenceSession(
            str(model_path),
            providers=["CPUExecutionProvider"],
        )

    session = _ONNX_SESSIONS[model_id]
    input_name = session.get_inputs()[0].name
    obs_batch = obs.reshape(1, -1).astype(np.float32)

    t0 = time.perf_counter()
    outputs = session.run(None, {input_name: obs_batch})
    inference_ms = (time.perf_counter() - t0) * 1000.0
    action = np.asarray(outputs[0][0], dtype=np.float32)
    return action, inference_ms


class LevelRequest(BaseModel):
    difficulty: str = Field(default="random")
    terrain_type: str | None = Field(default=None)
    wind_x: float | None = Field(default=None)
    num_clouds: int | None = Field(default=None, ge=0, le=4)
    seed: int | None = Field(default=None)
    benchmark: str | None = Field(default=None)
    benchmark_index: int | None = Field(default=None, ge=0)


class ShootRequest(BaseModel):
    level: dict[str, Any]
    angle_deg: float
    power: float


class AIShootRequest(BaseModel):
    level: dict[str, Any]
    model_id: str = Field(default="random_agent")


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/health")
def health_check() -> dict[str, Any]:
    return {
        "status": "ok",
        "arena": {
            "width": ARENA_WIDTH,
            "height": ARENA_HEIGHT,
            "ball_radius": BALL_RADIUS,
            "hoop_radius": HOOP_RADIUS,
            "max_wind_x": MAX_WIND_X,
        },
        "models": _discover_onnx_models(),
    }


@app.get("/api/models")
def list_models() -> dict[str, Any]:
    return {"models": _discover_onnx_models()}


@app.post("/api/level")
def create_level(req: LevelRequest) -> dict[str, Any]:
    if req.benchmark in ("val", "test", "ood"):
        if req.benchmark not in _BENCHMARK_CACHE:
            _BENCHMARK_CACHE[req.benchmark] = load_benchmark(req.benchmark)
        levels = _BENCHMARK_CACHE[req.benchmark]
        idx = (req.benchmark_index or 0) % len(levels)
        lvl = levels[idx]
        return {"level": lvl.to_dict(), "benchmark": req.benchmark, "benchmark_index": idx, "benchmark_total": len(levels)}

    seed = req.seed if req.seed is not None else int(np.random.default_rng().integers(0, 2**31 - 1))
    rng = np.random.default_rng(seed)
    t_type = None if (req.terrain_type in (None, "", "random")) else req.terrain_type

    lvl = generate_level(
        rng,
        difficulty=req.difficulty,
        seed=seed,
        terrain_type=t_type,
        wind_x_override=req.wind_x,
        num_clouds_override=req.num_clouds,
    )
    return {"level": lvl.to_dict()}


@app.post("/api/shoot")
def human_shoot(req: ShootRequest) -> dict[str, Any]:
    level = LevelConfig.from_dict(req.level)
    result = simulate_shot(level, req.angle_deg, req.power, record_trajectory=True)
    return {"result": result.to_dict(), "inference_ms": None, "model_id": "human"}


@app.post("/api/ai-shoot")
def ai_shoot(req: AIShootRequest) -> dict[str, Any]:
    level = LevelConfig.from_dict(req.level)
    obs = encode_observation(level)

    if req.model_id == "random_agent":
        t0 = time.perf_counter()
        action = np.random.default_rng().uniform(-1.0, 1.0, size=(2,)).astype(np.float32)
        inference_ms = (time.perf_counter() - t0) * 1000.0
    else:
        action, inference_ms = _predict_onnx(req.model_id, obs)

    angle_deg, power = decode_action(action)
    result = simulate_shot(level, angle_deg, power, record_trajectory=True)
    return {
        "result": result.to_dict(),
        "inference_ms": round(float(inference_ms), 3),
        "model_id": req.model_id,
        "raw_action": [round(float(action[0]), 4), round(float(action[1]), 4)],
    }
