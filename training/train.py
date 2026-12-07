"""Structured Deep RL Training Pipeline (PPO & SAC) with Progress Bar & Validation.

Examples:
    python -m training.train --list
    python -m training.train --exp e2_sac_shaped
    python -m training.train --all
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

from env.basketball_env import BasketballEnv, compute_reward, decode_action, encode_observation
from env.benchmarks import generate_all_benchmarks, load_benchmark
from env.physics import LevelConfig, simulate_shot
from training.configs import EXPERIMENTS, ExperimentConfig
from training.export_onnx import export_model_to_onnx

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
RESULTS_DIR = ROOT_DIR / "results"


def evaluate_policy_on_levels(
    model: PPO | SAC,
    levels: list[LevelConfig],
    reward_mode: str = "dense",
) -> dict[str, float]:
    """Deterministically evaluate a trained policy on a fixed list of levels."""
    scored = 0
    swish = 0
    rewards: list[float] = []
    min_dists: list[float] = []
    cloud_trick_shots = 0

    for lvl in levels:
        obs = encode_observation(lvl)
        action, _ = model.predict(obs, deterministic=True)
        angle_deg, power = decode_action(action)
        res = simulate_shot(lvl, angle_deg, power, record_trajectory=False)
        r = compute_reward(res, reward_mode=reward_mode)

        rewards.append(r)
        min_dists.append(res.min_dist_to_hoop)
        if res.scored:
            scored += 1
            if res.swish:
                swish += 1
            if res.cloud_bounces > 0:
                cloud_trick_shots += 1

    n = max(1, len(levels))
    return {
        "success_rate": round((scored / n) * 100.0, 2),
        "swish_rate": round((swish / n) * 100.0, 2),
        "trick_shot_rate": round((cloud_trick_shots / n) * 100.0, 2),
        "mean_reward": round(float(np.mean(rewards)), 4),
        "mean_min_dist": round(float(np.mean(min_dists)), 2),
    }


class ValidationAndCurriculumCallback(BaseCallback):
    """Logs validation metrics, saves best checkpoint, and updates curriculum difficulty."""

    def __init__(
        self,
        exp_cfg: ExperimentConfig,
        val_levels: list[LevelConfig],
        train_env: BasketballEnv,
        best_model_path: Path,
        history_csv_path: Path,
        total_timesteps: int,
    ) -> None:
        super().__init__(verbose=0)
        self.exp_cfg = exp_cfg
        self.val_levels = val_levels
        self.train_env = train_env
        self.best_model_path = best_model_path
        self.history_csv_path = history_csv_path
        self.total_timesteps = total_timesteps

        self.start_time = time.perf_counter()
        self.last_eval_step = 0
        self.best_success_rate = -1.0
        self.best_mean_reward = -1e9
        self.history: list[dict[str, Any]] = []
        self._current_stage_diff = exp_cfg.difficulty

        # Scale curriculum thresholds proportionally if user overrides total_timesteps
        scale = total_timesteps / max(1, exp_cfg.total_timesteps)
        self.scaled_curriculum = [(int(step * scale), diff) for step, diff in exp_cfg.curriculum]

    def _update_curriculum(self) -> None:
        if not self.scaled_curriculum:
            return
        target_diff = self.scaled_curriculum[0][1]
        for threshold, diff in self.scaled_curriculum:
            if self.num_timesteps >= threshold:
                target_diff = diff
        if target_diff != self._current_stage_diff:
            self._current_stage_diff = target_diff
            self.train_env.set_difficulty(target_diff)
            print(f"\n  [Curriculum @ {self.num_timesteps:,} steps] Difficulty -> '{target_diff}'")

    def _run_validation(self) -> None:
        metrics = evaluate_policy_on_levels(self.model, self.val_levels, reward_mode="dense")
        elapsed = time.perf_counter() - self.start_time

        # Extract latest training losses from SB3 logger if available
        log_vals = self.logger.name_to_value if self.logger is not None else {}
        actor_loss = log_vals.get("train/actor_loss", log_vals.get("train/policy_gradient_loss", None))
        critic_loss = log_vals.get("train/critic_loss", log_vals.get("train/value_loss", None))

        row = {
            "timestep": self.num_timesteps,
            "elapsed_sec": round(elapsed, 2),
            "difficulty": self._current_stage_diff,
            "val_success_rate": metrics["success_rate"],
            "val_swish_rate": metrics["swish_rate"],
            "val_mean_reward": metrics["mean_reward"],
            "val_mean_min_dist": metrics["mean_min_dist"],
            "train_actor_loss": round(float(actor_loss), 5) if actor_loss is not None else "",
            "train_critic_loss": round(float(critic_loss), 5) if critic_loss is not None else "",
        }
        self.history.append(row)

        is_better = (metrics["success_rate"] > self.best_success_rate) or (
            metrics["success_rate"] == self.best_success_rate and metrics["mean_reward"] > self.best_mean_reward
        )
        tag = ""
        if is_better:
            self.best_success_rate = metrics["success_rate"]
            self.best_mean_reward = metrics["mean_reward"]
            self.model.save(str(self.best_model_path))
            tag = " ★ NEW BEST"

        print(
            f"\n  [Val @ {self.num_timesteps:>7,} / {self.total_timesteps:,}] "
            f"Hit: {metrics['success_rate']:5.1f}% | "
            f"Swish: {metrics['swish_rate']:5.1f}% | "
            f"MinDist: {metrics['mean_min_dist']:5.1f}px | "
            f"Reward: {metrics['mean_reward']:6.2f} | "
            f"Time: {elapsed:5.1f}s{tag}"
        )

    def _on_step(self) -> bool:
        self._update_curriculum()
        if self.num_timesteps - self.last_eval_step >= self.exp_cfg.eval_freq:
            self.last_eval_step = self.num_timesteps
            self._run_validation()
        return True

    def _on_training_end(self) -> None:
        if self.num_timesteps > self.last_eval_step:
            self._run_validation()

        # Save validation & training curve CSV
        self.history_csv_path.parent.mkdir(parents=True, exist_ok=True)
        if self.history:
            with self.history_csv_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(self.history[0].keys()))
                writer.writeheader()
                writer.writerows(self.history)


def count_parameters(model: PPO | SAC) -> int:
    return sum(p.numel() for p in model.policy.parameters())


def train_experiment(
    exp_name: str,
    timesteps_override: int | None = None,
    eval_freq_override: int | None = None,
    device: str = "cpu",
) -> dict[str, Any]:
    """Train a single experiment, save best checkpoint, log history, and export ONNX."""
    if exp_name not in EXPERIMENTS:
        raise ValueError(f"Unknown experiment '{exp_name}'. Available: {list(EXPERIMENTS)}")

    cfg = EXPERIMENTS[exp_name]
    total_timesteps = timesteps_override or cfg.total_timesteps
    eval_freq = eval_freq_override or min(cfg.eval_freq, max(1_000, total_timesteps // 10))

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    generate_all_benchmarks(force=False)
    val_levels = load_benchmark("val")

    raw_env = BasketballEnv(
        difficulty=cfg.difficulty,
        reward_mode=cfg.reward_mode,
        seed=cfg.seed,
    )
    monitored_env = Monitor(raw_env)

    print("=" * 76)
    print(f"Starting Experiment : {cfg.display_name} ({cfg.name})")
    print(f"Algorithm           : {cfg.algo} | Reward: {cfg.reward_mode} | MLP: {cfg.net_arch}")
    print(f"Timesteps           : {total_timesteps:,} | Eval every: {eval_freq:,} | Device: {device}")
    if cfg.curriculum:
        print(f"Curriculum          : {cfg.curriculum}")
    print(f"Description         : {cfg.description}")
    print("=" * 76)

    policy_kwargs = {"net_arch": cfg.net_arch}

    if cfg.algo == "PPO":
        model: PPO | SAC = PPO(
            policy="MlpPolicy",
            env=monitored_env,
            learning_rate=cfg.learning_rate,
            n_steps=min(1024, max(64, total_timesteps // 4)),
            batch_size=64,
            n_epochs=10,
            gamma=0.0,  # 1-step continuous control MDP
            ent_coef=0.01,
            policy_kwargs=policy_kwargs,
            seed=cfg.seed,
            device=device,
            verbose=0,
        )
    elif cfg.algo == "SAC":
        model = SAC(
            policy="MlpPolicy",
            env=monitored_env,
            learning_rate=cfg.learning_rate,
            buffer_size=max(100_000, total_timesteps),
            learning_starts=min(1_000, max(100, total_timesteps // 10)),
            batch_size=256,
            gamma=0.0,  # 1-step continuous control MDP
            train_freq=1,
            gradient_steps=1,
            policy_kwargs=policy_kwargs,
            seed=cfg.seed,
            device=device,
            verbose=0,
        )
    else:
        raise ValueError(f"Unsupported algo: {cfg.algo}")

    best_zip_path = MODELS_DIR / f"{cfg.name}.zip"
    history_csv_path = RESULTS_DIR / f"history_{cfg.name}.csv"

    # Override eval_freq inside a lightweight copy if needed
    effective_cfg = ExperimentConfig(
        name=cfg.name,
        display_name=cfg.display_name,
        algo=cfg.algo,
        reward_mode=cfg.reward_mode,
        net_arch=cfg.net_arch,
        total_timesteps=cfg.total_timesteps,
        learning_rate=cfg.learning_rate,
        difficulty=cfg.difficulty,
        curriculum=cfg.curriculum,
        eval_freq=eval_freq,
        seed=cfg.seed,
        description=cfg.description,
    )

    callback = ValidationAndCurriculumCallback(
        exp_cfg=effective_cfg,
        val_levels=val_levels,
        train_env=raw_env,
        best_model_path=best_zip_path,
        history_csv_path=history_csv_path,
        total_timesteps=total_timesteps,
    )

    t0 = time.perf_counter()
    model.learn(total_timesteps=total_timesteps, callback=callback, progress_bar=True)
    train_seconds = time.perf_counter() - t0

    # Ensure checkpoint exists even for very short smoke runs
    if not best_zip_path.exists():
        model.save(str(best_zip_path))

    # Export best model to ONNX for Web & Cloud Deployment
    onnx_info = export_model_to_onnx(best_zip_path, cfg.algo)

    summary = {
        "name": cfg.name,
        "display_name": cfg.display_name,
        "algo": cfg.algo,
        "reward_mode": cfg.reward_mode,
        "net_arch": cfg.net_arch,
        "curriculum": cfg.curriculum,
        "total_timesteps": total_timesteps,
        "learning_rate": cfg.learning_rate,
        "seed": cfg.seed,
        "device": device,
        "parameters": count_parameters(model),
        "training_time_sec": round(train_seconds, 2),
        "best_val_success_rate": callback.best_success_rate,
        "best_val_mean_reward": callback.best_mean_reward,
        "zip_size_kb": round(best_zip_path.stat().st_size / 1024.0, 2),
        "onnx_size_kb": onnx_info["onnx_size_kb"],
        "onnx_max_abs_diff": onnx_info["max_abs_diff"],
        "history_csv": str(history_csv_path),
    }

    summary_path = RESULTS_DIR / f"summary_{cfg.name}.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(
        f"\n[DONE] {cfg.name} | Best Val Hit Rate: {summary['best_val_success_rate']:.1f}% | "
        f"Time: {train_seconds:.1f}s | ONNX: {onnx_info['onnx_size_kb']} KB "
        f"(diff={onnx_info['max_abs_diff']:.2e})\n"
    )
    return summary


def print_experiment_list() -> None:
    print("\nAvailable Experiments (PPO & SAC):")
    print("-" * 92)
    print(f"{'Name':<22} {'Algo':<6} {'Reward':<8} {'MLP':<10} {'Steps':>9}  Description")
    print("-" * 92)
    for cfg in EXPERIMENTS.values():
        print(
            f"{cfg.name:<22} {cfg.algo:<6} {cfg.reward_mode:<8} "
            f"{str(cfg.net_arch):<10} {cfg.total_timesteps:>9,}  {cfg.description}"
        )
    print("-" * 92)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train 2D Basketball DRL Models (PPO & SAC).")
    parser.add_argument("--list", action="store_true", help="List all configured experiments.")
    parser.add_argument("--exp", type=str, help="Run a single experiment by name.")
    parser.add_argument("--all", action="store_true", help="Run all 5 experiments sequentially.")
    parser.add_argument("--timesteps", type=int, default=None, help="Override total_timesteps.")
    parser.add_argument("--eval-freq", type=int, default=None, help="Override validation frequency.")
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda", "auto"], help="PyTorch device (cpu is fastest for small MLP).")
    args = parser.parse_args()

    if args.list or (not args.exp and not args.all):
        print_experiment_list()
        return

    torch.set_num_threads(4)

    if args.all:
        all_summaries = []
        t_total = time.perf_counter()
        for name in EXPERIMENTS:
            all_summaries.append(
                train_experiment(
                    name,
                    timesteps_override=args.timesteps,
                    eval_freq_override=args.eval_freq,
                    device=args.device,
                )
            )
        total_min = (time.perf_counter() - t_total) / 60.0
        print("=" * 76)
        print(f"ALL 5 EXPERIMENTS COMPLETE in {total_min:.1f} minutes!")
        for s in all_summaries:
            print(f"  - {s['name']:<22} -> Best Val Hit: {s['best_val_success_rate']:5.1f}% ({s['training_time_sec']}s)")
        print("=" * 76)
    elif args.exp:
        train_experiment(
            args.exp,
            timesteps_override=args.timesteps,
            eval_freq_override=args.eval_freq,
            device=args.device,
        )


if __name__ == "__main__":
    main()
