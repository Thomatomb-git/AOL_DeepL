"""Comprehensive Evaluation & Error Analysis on Test and OOD Benchmark Sets.

Evaluates all trained ONNX models (plus Random Agent lower bound) on:
- Test Set (500 unseen levels, broken down by Easy / Medium / Hard / Overall)
- OOD Stress-Test Set (100 extreme wind & 2-4 cloud levels)
- Computational Cost (parameters, training time, model size, inference latency)
- Error Analysis (failure mode categorization for the best-performing model)

Usage:
    python -m training.evaluate
"""

from __future__ import annotations

import csv
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

from env.basketball_env import compute_reward, decode_action, encode_observation
from env.benchmarks import load_benchmark
from env.physics import LevelConfig, ShotResult, simulate_shot
from training.configs import EXPERIMENTS

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
RESULTS_DIR = ROOT_DIR / "results"


def categorize_error(level: LevelConfig, result: ShotResult) -> str:
    """Classify why a missed shot failed for systematic Error Analysis."""
    if result.scored:
        return "Scored"
    if result.cloud_bounces > 0:
        return "Cloud Deflection Miss"
    if result.rim_bounces > 0 or result.backboard_bounces > 0:
        return "Rim/Backboard Bounce-Out"
    if result.end_reason == "out_of_bounds":
        return "Overshoot / Out of Bounds"
    if level.wind_x < -90.0 and result.min_dist_to_hoop > 45.0:
        return "Strong Headwind Shortfall"
    if result.end_reason == "terrain" and result.min_dist_to_hoop > 120.0:
        return "Early Terrain / Hill Collision"
    return "Trajectory Miscalculation"


def evaluate_onnx_model(
    model_id: str,
    levels: list[LevelConfig],
    session: ort.InferenceSession | None,
) -> dict[str, Any]:
    """Run deterministic inference & physics simulation across a list of levels."""
    rng = np.random.default_rng(12345)
    input_name = session.get_inputs()[0].name if session is not None else ""

    per_diff: dict[str, dict[str, int]] = {}
    scored_count = 0
    swish_count = 0
    bank_shot_count = 0
    cloud_trick_count = 0

    rewards: list[float] = []
    min_dists: list[float] = []
    infer_times_ms: list[float] = []
    error_counts: Counter[str] = Counter()
    sample_errors: list[dict[str, Any]] = []

    for idx, lvl in enumerate(levels):
        obs = encode_observation(lvl)

        t0 = time.perf_counter()
        if session is not None:
            action = session.run(None, {input_name: obs.reshape(1, -1).astype(np.float32)})[0][0]
        else:
            action = rng.uniform(-1.0, 1.0, size=(2,)).astype(np.float32)
        infer_times_ms.append((time.perf_counter() - t0) * 1000.0)

        angle_deg, power = decode_action(action)
        res = simulate_shot(lvl, angle_deg, power, record_trajectory=False)
        reward = compute_reward(res, reward_mode="dense")

        rewards.append(reward)
        min_dists.append(res.min_dist_to_hoop)

        diff = lvl.difficulty
        if diff not in per_diff:
            per_diff[diff] = {"total": 0, "scored": 0}
        per_diff[diff]["total"] += 1

        if res.scored:
            scored_count += 1
            per_diff[diff]["scored"] += 1
            if res.swish:
                swish_count += 1
            elif res.cloud_bounces > 0:
                cloud_trick_count += 1
            else:
                bank_shot_count += 1
        else:
            err_cat = categorize_error(lvl, res)
            error_counts[err_cat] += 1
            if len(sample_errors) < 12:
                sample_errors.append(
                    {
                        "level_index": idx,
                        "seed": lvl.seed,
                        "difficulty": lvl.difficulty,
                        "terrain": lvl.terrain.terrain_type,
                        "wind_x": round(lvl.wind_x, 1),
                        "num_clouds": len(lvl.clouds),
                        "angle_deg": round(res.angle_deg, 1),
                        "power": round(res.power, 3),
                        "min_dist_px": round(res.min_dist_to_hoop, 1),
                        "cloud_bounces": res.cloud_bounces,
                        "rim_bounces": res.rim_bounces,
                        "category": err_cat,
                    }
                )

    n = max(1, len(levels))
    diff_rates = {
        d: round((counts["scored"] / max(1, counts["total"])) * 100.0, 2)
        for d, counts in per_diff.items()
    }

    return {
        "model_id": model_id,
        "total_levels": len(levels),
        "success_rate": round((scored_count / n) * 100.0, 2),
        "swish_rate": round((swish_count / n) * 100.0, 2),
        "bank_shot_rate": round((bank_shot_count / n) * 100.0, 2),
        "cloud_trick_rate": round((cloud_trick_count / n) * 100.0, 2),
        "mean_reward": round(float(np.mean(rewards)), 4),
        "mean_min_dist_px": round(float(np.mean(min_dists)), 2),
        "mean_inference_ms": round(float(np.mean(infer_times_ms)), 4),
        "by_difficulty": diff_rates,
        "error_breakdown": dict(error_counts.most_common()),
        "sample_errors": sample_errors,
    }


def run_full_evaluation() -> dict[str, Any]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    test_levels = load_benchmark("test")
    ood_levels = load_benchmark("ood")

    # Order models cleanly: Random baseline first, then configured experiments in order
    ordered_ids = ["random_agent"] + [name for name in EXPERIMENTS if (MODELS_DIR / f"{name}.onnx").exists()]
    # Include any extra custom .onnx models if present
    for path in sorted(MODELS_DIR.glob("*.onnx")):
        if path.stem not in ordered_ids:
            ordered_ids.append(path.stem)

    if len(ordered_ids) <= 1:
        print("[WARN] No trained .onnx models found in models/. Run training first!")

    report_models: list[dict[str, Any]] = []
    csv_rows: list[dict[str, Any]] = []

    print("=" * 98)
    print(f"Evaluating {len(ordered_ids)} models on Test Set ({len(test_levels)} levels) & OOD Set ({len(ood_levels)} levels)")
    print("=" * 98)

    for model_id in ordered_ids:
        if model_id == "random_agent":
            session = None
            display_name = "Random Agent (Untrained)"
            summary_meta: dict[str, Any] = {}
        else:
            onnx_path = MODELS_DIR / f"{model_id}.onnx"
            session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
            display_name = EXPERIMENTS[model_id].display_name if model_id in EXPERIMENTS else model_id
            summary_path = RESULTS_DIR / f"summary_{model_id}.json"
            summary_meta = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}

        test_metrics = evaluate_onnx_model(model_id, test_levels, session)
        ood_metrics = evaluate_onnx_model(model_id, ood_levels, session)

        entry = {
            "model_id": model_id,
            "display_name": display_name,
            "algo": summary_meta.get("algo", "Random"),
            "reward_mode": summary_meta.get("reward_mode", "-"),
            "net_arch": str(summary_meta.get("net_arch", "-")),
            "parameters": summary_meta.get("parameters", 0),
            "training_time_sec": summary_meta.get("training_time_sec", 0.0),
            "onnx_size_kb": summary_meta.get("onnx_size_kb", 0.0),
            "test": test_metrics,
            "ood": ood_metrics,
        }
        report_models.append(entry)

        row = {
            "model_id": model_id,
            "display_name": display_name,
            "algo": entry["algo"],
            "test_overall_%": test_metrics["success_rate"],
            "test_easy_%": test_metrics["by_difficulty"].get("easy", 0.0),
            "test_medium_%": test_metrics["by_difficulty"].get("medium", 0.0),
            "test_hard_%": test_metrics["by_difficulty"].get("hard", 0.0),
            "ood_stress_%": ood_metrics["success_rate"],
            "swish_%": test_metrics["swish_rate"],
            "bank_shot_%": test_metrics["bank_shot_rate"],
            "cloud_trick_%": test_metrics["cloud_trick_rate"],
            "mean_min_dist_px": test_metrics["mean_min_dist_px"],
            "train_time_s": entry["training_time_sec"],
            "params": entry["parameters"],
            "onnx_kb": entry["onnx_size_kb"],
            "infer_ms": test_metrics["mean_inference_ms"],
        }
        csv_rows.append(row)

        print(
            f"  {model_id:<22} | Test: {row['test_overall_%']:5.1f}% "
            f"(E:{row['test_easy_%']:5.1f}% M:{row['test_medium_%']:5.1f}% H:{row['test_hard_%']:5.1f}%) | "
            f"OOD: {row['ood_stress_%']:5.1f}% | MinDist: {row['mean_min_dist_px']:5.1f}px | "
            f"Infer: {row['infer_ms']:.3f}ms"
        )

    # Identify best model on Test Set
    best_entry = max(report_models, key=lambda m: m["test"]["success_rate"])

    # Save CSV summary table
    csv_path = RESULTS_DIR / "test_comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    # Save full JSON report
    full_report = {
        "best_model_id": best_entry["model_id"],
        "best_test_success_rate": best_entry["test"]["success_rate"],
        "models": report_models,
    }
    json_path = RESULTS_DIR / "evaluation_report.json"
    json_path.write_text(json.dumps(full_report, indent=2), encoding="utf-8")

    print("=" * 98)
    print(f"[BEST MODEL] {best_entry['display_name']} -> Test Hit Rate: {best_entry['test']['success_rate']:.1f}%")
    print(f"Error Breakdown ({best_entry['model_id']} on Test Set): {best_entry['test']['error_breakdown']}")
    print(f"Saved CSV  -> {csv_path}")
    print(f"Saved JSON -> {json_path}")
    print("=" * 98)
    return full_report


if __name__ == "__main__":
    run_full_evaluation()
