"""Optional rsl_rl (rsl-rl-lib==3.1.2, the version Isaac Lab v2.3.2 pins) path: train-config
dicts for ``OnPolicyRunner`` (PPO teacher) and ``DistillationRunner`` (student), to be used with
``cove.skills.rl.env.RslRlVecEnv``. Our own ``ppo``/``distill`` modules are the default trainer
(they add the competence head, DAgger beta-mixing and the GPU ledger); this is an A/B option.

Gotchas (rsl_rl 3.1.2): the runner pops ``class_name`` and rewrites ``obs_groups`` -> pass a fresh
dict per runner; it never calls reset (our env auto-resets); ``extras["time_outs"]`` bootstraps
truncations; checkpoints are ``{"model_state_dict", "optimizer_state_dict", "iter", "infos"}``.
"""
from __future__ import annotations

from typing import Any, Sequence


def ppo_train_cfg(hidden: Sequence[int] = (256, 256, 128), num_steps_per_env: int = 32,
                  save_interval: int = 100) -> dict[str, Any]:
    return {
        "num_steps_per_env": num_steps_per_env,
        "save_interval": save_interval,
        "obs_groups": {"policy": ["teacher"], "critic": ["critic"]},
        "logger": "tensorboard",
        "policy": {"class_name": "ActorCritic", "activation": "elu", "init_noise_std": 0.6,
                   "actor_obs_normalization": True, "critic_obs_normalization": True,
                   "actor_hidden_dims": list(hidden), "critic_hidden_dims": list(hidden), "noise_std_type": "scalar"},
        "algorithm": {"class_name": "PPO", "num_learning_epochs": 5, "num_mini_batches": 4, "clip_param": 0.2,
                      "gamma": 0.99, "lam": 0.95, "value_loss_coef": 1.0, "entropy_coef": 0.003,
                      "learning_rate": 3e-4, "max_grad_norm": 1.0, "use_clipped_value_loss": True,
                      "schedule": "adaptive", "desired_kl": 0.01},
    }


def distill_train_cfg(hidden: Sequence[int] = (256, 256, 128), num_steps_per_env: int = 32,
                      save_interval: int = 100) -> dict[str, Any]:
    """Student/teacher hidden dims and normalization must match the PPO actor (strict load)."""
    return {
        "num_steps_per_env": num_steps_per_env,
        "save_interval": save_interval,
        "obs_groups": {"policy": ["student"], "teacher": ["teacher"]},
        "logger": "tensorboard",
        "policy": {"class_name": "StudentTeacher", "activation": "elu", "init_noise_std": 0.1,
                   "student_obs_normalization": True, "teacher_obs_normalization": True,
                   "student_hidden_dims": list(hidden), "teacher_hidden_dims": list(hidden)},
        "algorithm": {"class_name": "Distillation", "num_learning_epochs": 1, "gradient_length": 15,
                      "learning_rate": 1e-3, "loss_type": "mse"},
    }
