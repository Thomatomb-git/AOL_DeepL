"""Export trained Stable-Baselines3 (PyTorch) PPO/SAC actor networks to ONNX.

Also verifies numerical equivalence between PyTorch and ONNX Runtime across
validation observations so cloud deployment matches training exactly.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
from stable_baselines3 import PPO, SAC

from env.basketball_env import OBS_DIM, encode_observation
from env.benchmarks import load_benchmark

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"


class PPOActorWrapper(nn.Module):
    """Deterministic policy actor extracted from SB3 PPO."""

    def __init__(self, policy: nn.Module) -> None:
        super().__init__()
        self.features_extractor = policy.features_extractor
        self.policy_net = policy.mlp_extractor.policy_net
        self.action_net = policy.action_net

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        features = self.features_extractor(obs)
        latent_pi = self.policy_net(features)
        mean_action = self.action_net(latent_pi)
        return torch.clamp(mean_action, -1.0, 1.0)


class SACActorWrapper(nn.Module):
    """Deterministic policy actor extracted from SB3 SAC (mu -> tanh)."""

    def __init__(self, actor: nn.Module) -> None:
        super().__init__()
        self.features_extractor = actor.features_extractor
        self.latent_pi = actor.latent_pi
        self.mu = actor.mu

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        features = self.features_extractor(obs)
        latent = self.latent_pi(features)
        return torch.tanh(self.mu(latent))


def export_model_to_onnx(
    zip_path: Path,
    algo: str,
    onnx_path: Path | None = None,
    verify_samples: int = 50,
) -> dict[str, float | str]:
    """Export an SB3 PPO or SAC .zip checkpoint to .onnx and verify parity."""
    algo_upper = algo.upper()
    if algo_upper == "PPO":
        model = PPO.load(str(zip_path), device="cpu")
        wrapper: nn.Module = PPOActorWrapper(model.policy)
    elif algo_upper == "SAC":
        model = SAC.load(str(zip_path), device="cpu")
        wrapper = SACActorWrapper(model.actor)
    else:
        raise ValueError(f"Unsupported algo '{algo}'. Expected 'PPO' or 'SAC'.")

    wrapper.eval()
    out_path = onnx_path or zip_path.with_suffix(".onnx")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    dummy_obs = torch.zeros((1, OBS_DIM), dtype=torch.float32)

    export_kwargs = {
        "input_names": ["obs"],
        "output_names": ["action"],
        "dynamic_axes": {"obs": {0: "batch_size"}, "action": {0: "batch_size"}},
        "opset_version": 17,
    }
    try:
        torch.onnx.export(wrapper, dummy_obs, str(out_path), dynamo=False, **export_kwargs)
    except TypeError:
        # Older PyTorch versions do not have the `dynamo` keyword argument
        torch.onnx.export(wrapper, dummy_obs, str(out_path), **export_kwargs)

    # Verify numerical parity against SB3 PyTorch predict()
    val_levels = load_benchmark("val")[:verify_samples]
    session = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    max_diff = 0.0
    for lvl in val_levels:
        obs = encode_observation(lvl)
        pt_action, _ = model.predict(obs, deterministic=True)
        ort_action = session.run(None, {input_name: obs.reshape(1, -1).astype(np.float32)})[0][0]
        diff = float(np.max(np.abs(pt_action - ort_action)))
        if diff > max_diff:
            max_diff = diff

    if max_diff > 1e-4:
        raise RuntimeError(f"ONNX parity check failed for {zip_path.name}: max_diff={max_diff:.6f}")

    size_kb = out_path.stat().st_size / 1024.0
    return {
        "onnx_path": str(out_path),
        "onnx_size_kb": round(size_kb, 2),
        "max_abs_diff": float(max_diff),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export trained SB3 PPO/SAC model to ONNX.")
    parser.add_argument("--model", type=str, required=True, help="Path to .zip checkpoint (or model name in models/)")
    parser.add_argument("--algo", type=str, required=True, choices=["PPO", "SAC", "ppo", "sac"])
    args = parser.parse_args()

    zip_path = Path(args.model)
    if not zip_path.exists():
        zip_path = MODELS_DIR / f"{args.model}.zip"
    if not zip_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {zip_path}")

    info = export_model_to_onnx(zip_path, args.algo)
    print(
        f"[OK] Exported {info['onnx_path']} "
        f"({info['onnx_size_kb']} KB, max PyTorch-vs-ONNX diff = {info['max_abs_diff']:.2e})"
    )


if __name__ == "__main__":
    main()
