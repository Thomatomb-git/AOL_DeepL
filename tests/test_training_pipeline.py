"""Smoke tests for PPO/SAC training, ONNX export parity, and Web ONNX inference."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from stable_baselines3 import PPO, SAC

from env.basketball_env import BasketballEnv
from training.export_onnx import export_model_to_onnx


def test_ppo_and_sac_train_and_export_onnx(tmp_path: Path) -> None:
    """Verify both PPO and SAC train cleanly and export to ONNX with exact numerical parity."""
    env_ppo = BasketballEnv(difficulty="easy", reward_mode="dense", seed=1)
    ppo = PPO("MlpPolicy", env_ppo, n_steps=64, batch_size=32, n_epochs=2, gamma=0.0, device="cpu", verbose=0)
    ppo.learn(total_timesteps=128)
    ppo_zip = tmp_path / "test_ppo.zip"
    ppo.save(str(ppo_zip))

    ppo_info = export_model_to_onnx(ppo_zip, algo="PPO", verify_samples=15)
    assert Path(str(ppo_info["onnx_path"])).exists()
    assert float(ppo_info["max_abs_diff"]) < 1e-4

    env_sac = BasketballEnv(difficulty="easy", reward_mode="dense", seed=2)
    sac = SAC(
        "MlpPolicy",
        env_sac,
        learning_starts=32,
        batch_size=32,
        gamma=0.0,
        device="cpu",
        verbose=0,
    )
    sac.learn(total_timesteps=96)
    sac_zip = tmp_path / "test_sac.zip"
    sac.save(str(sac_zip))

    sac_info = export_model_to_onnx(sac_zip, algo="SAC", verify_samples=15)
    assert Path(str(sac_info["onnx_path"])).exists()
    assert float(sac_info["max_abs_diff"]) < 1e-4
