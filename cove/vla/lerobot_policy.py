"""LeRobot policy (ACT / SmolVLA / any LeRobot policy with ``predict_action_chunk``) behind cove.vla.server.

Observation -> LeRobot batch exactly as lerobot_eval's ``preprocess_observation`` builds it (images channel-first
float32 in [0, 1], ``observation.state``, ``observation.environment_state`` = task one-hot, ``task`` = instruction),
then the checkpoint's own saved pre-processor (normalisation, tokenizer, device), ``predict_action_chunk`` and the
saved post-processor (un-normalisation). Returns the whole chunk (n, H, 7)."""
from __future__ import annotations

import argparse
import time
from typing import Any, Sequence

import numpy as np

from . import features as F


class LeRobotChunkPolicy:
    def __init__(self, path: str, device: str = "cuda", state_mode: str = "full", amp: bool = False):
        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors

        self.torch = torch
        cfg = PreTrainedConfig.from_pretrained(path)
        cfg.device = device
        cls = get_policy_class(cfg.type)
        self.policy = cls.from_pretrained(path, config=cfg)
        self.policy.to(device).eval()
        self.pre, self.post = make_pre_post_processors(
            policy_cfg=cfg, pretrained_path=path, preprocessor_overrides={"device_processor": {"device": device}})
        self.cfg, self.path, self.device, self.state_mode, self.amp = cfg, path, device, state_mode, amp
        self.input_keys = set(cfg.input_features)

    @classmethod
    def from_args(cls, path: str, device: str, rest: Sequence[str]) -> "LeRobotChunkPolicy":
        ap = argparse.ArgumentParser()
        ap.add_argument("--state-mode", default="full", choices=("full", "ee", "zero"))
        ap.add_argument("--amp", action="store_true")
        a = ap.parse_args(list(rest))
        return cls(path, device, a.state_mode, a.amp)

    def info(self) -> dict[str, Any]:
        return {"policy": self.cfg.type, "path": self.path, "chunk_size": getattr(self.cfg, "chunk_size", None),
                "inputs": sorted(self.input_keys), "state_mode": self.state_mode}

    def batch(self, obs: list[dict]) -> dict[str, Any]:
        torch = self.torch
        b: dict[str, Any] = {}
        for cam in F.CAMERAS:
            k = f"observation.images.{cam}"  # always sent: SmolVLA's saved pre-processor renames them to camera1/2
            if True:
                im = np.stack([o["images"][cam] for o in obs])
                b[k] = torch.from_numpy(im).permute(0, 3, 1, 2).contiguous().float() / 255.0
        st = np.stack([o["state"] for o in obs]).astype(np.float32)
        if self.state_mode == "zero":
            st = np.zeros_like(st)
        elif self.state_mode == "ee":  # ee_pos + gripper only (the Arbiter's State-line quantities)
            keep = np.zeros(F.STATE_DIM, bool)
            keep[[0, 1, 2, 7]] = True
            st = np.where(keep, st, 0.0).astype(np.float32)
        if "observation.state" in self.input_keys:
            b["observation.state"] = torch.from_numpy(st)
        if "observation.environment_state" in self.input_keys:
            oh = np.zeros((len(obs), len(F.TASKS)), np.float32)
            for i, o in enumerate(obs):
                oh[i, F.TASKS.index(o["task"])] = 1.0
            b["observation.environment_state"] = torch.from_numpy(oh)
        b["task"] = [o["instruction"] for o in obs]
        return b

    def act(self, obs: list[dict]) -> tuple[np.ndarray, float]:
        torch = self.torch
        t0 = time.perf_counter()
        b = self.pre(self.batch(obs))
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp):
            ch = self.policy.predict_action_chunk(b)
        ch = self.post(ch)
        out = ch.float().cpu().numpy()
        if out.ndim == 2:
            out = out[:, None]
        return out, (time.perf_counter() - t0) * 1e3
