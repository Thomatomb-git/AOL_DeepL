"""Deterministic Benchmark Level Sets (Validation, Test, and OOD Stress-Test).

Provides reproducible splits analogous to Train / Validation / Test datasets
for scientific evaluation and model comparison.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from env.physics import LevelConfig, generate_level

BENCHMARK_DIR = Path(__file__).resolve().parent / "benchmarks"

BENCHMARK_SPECS: dict[str, dict] = {
    "val": {
        "filename": "val_levels.json",
        "base_seed": 10000,
        "counts": {"easy": 40, "medium": 60, "hard": 100},  # Total: 200
    },
    "test": {
        "filename": "test_levels.json",
        "base_seed": 20000,
        "counts": {"easy": 100, "medium": 150, "hard": 250},  # Total: 500
    },
    "ood": {
        "filename": "ood_levels.json",
        "base_seed": 30000,
        "counts": {"ood": 100},  # Total: 100
    },
}


def generate_benchmark_set(name: str, force: bool = False) -> Path:
    """Generate and save a fixed JSON benchmark set."""
    if name not in BENCHMARK_SPECS:
        raise ValueError(f"Unknown benchmark set '{name}'. Expected one of {list(BENCHMARK_SPECS)}.")

    BENCHMARK_DIR.mkdir(parents=True, exist_ok=True)
    spec = BENCHMARK_SPECS[name]
    out_path = BENCHMARK_DIR / spec["filename"]

    if out_path.exists() and not force:
        return out_path

    rng = np.random.default_rng(spec["base_seed"])
    levels: list[dict] = []
    idx = 0

    for diff, count in spec["counts"].items():
        for _ in range(count):
            lvl_seed = spec["base_seed"] + idx
            lvl_rng = np.random.default_rng(lvl_seed)
            level = generate_level(lvl_rng, difficulty=diff, seed=lvl_seed)
            levels.append(level.to_dict())
            idx += 1

    # Deterministic shuffle so difficulty order is mixed in JSON
    rng.shuffle(levels)

    payload = {
        "name": name,
        "base_seed": spec["base_seed"],
        "counts": spec["counts"],
        "total": len(levels),
        "levels": levels,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out_path


def generate_all_benchmarks(force: bool = False) -> dict[str, Path]:
    """Ensure all benchmark JSON files (val, test, ood) exist on disk."""
    return {name: generate_benchmark_set(name, force=force) for name in BENCHMARK_SPECS}


def load_benchmark(name: str) -> list[LevelConfig]:
    """Load a fixed benchmark set as a list of LevelConfig objects."""
    path = generate_benchmark_set(name, force=False)
    data = json.loads(path.read_text(encoding="utf-8"))
    return [LevelConfig.from_dict(item) for item in data["levels"]]


if __name__ == "__main__":
    paths = generate_all_benchmarks(force=True)
    for k, p in paths.items():
        lvls = load_benchmark(k)
        print(f"[OK] Generated '{k}' benchmark: {len(lvls)} levels -> {p}")
