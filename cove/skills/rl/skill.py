"""``RLSkill``: a trained micro-policy checkpoint wrapped as a ``Skill``.

``use="student"`` (default, the only thing that is evaluated) consumes ``NoisyState``;
``use="teacher"`` consumes privileged ``SimState`` and is flagged ``privileged=True``.
A goal-conditioned checkpoint covers several skills; ``skill`` selects the one-hot.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from cove.core.types import ACTION_DIM, NoisyState, ParamSpec, SceneInfo, SimState, SkillCard
from cove.skills.rl.distill import StudentPolicy
from cove.skills.rl.env import slot_indices
from cove.skills.rl.features import ObsSpec, SlotCtx, build_features, state_to_torch
from cove.skills.rl.ppo import ActorCritic

CKPT_FORMAT = "cove-rl-v1"


def card_from_dict(d: dict[str, Any]) -> SkillCard:
    d = dict(d)
    d["params"] = tuple(ParamSpec(**{**p, "choices": tuple(p.get("choices", ()))}) for p in d["params"])
    d["kinds"] = tuple(d["kinds"])
    return SkillCard(**d)


def load_checkpoint(path: str | Path | dict, device: str = "cpu") -> dict[str, Any]:
    ck = path if isinstance(path, dict) else torch.load(path, map_location=device, weights_only=False)
    if ck.get("format") != CKPT_FORMAT:
        raise ValueError(f"not a {CKPT_FORMAT} checkpoint")
    return ck


class RLSkill:
    def __init__(self, ckpt: str | Path | dict, skill: str, use: str = "student", device: str = "cpu",
                 card: SkillCard | None = None):
        ck = load_checkpoint(ckpt, device)
        self.spec = ObsSpec(**{**ck["spec"], "skills": tuple(ck["spec"]["skills"]),
                               "obj_names": tuple(ck["spec"].get("obj_names", ()))})
        if skill not in self.spec.skills:
            raise KeyError(f"{skill} not in checkpoint skills {self.spec.skills}")
        base = card or card_from_dict(ck["cards"][skill])
        self.card = replace(base, source="rl", version=int(ck.get("version", base.version)))
        self.use, self.device, self.skill_i = use, device, self.spec.skills.index(skill)
        self.privileged = use == "teacher"
        if self.privileged:
            dims = ck["teacher_dims"]
            self.net = ActorCritic(dims["obs_dim"], dims["critic_dim"], dims["hidden"]).to(device)
            self.net.load_state_dict(ck["teacher"])
        else:
            if "student" not in ck:
                raise ValueError("checkpoint has no student (run the student stage)")
            dims = ck["student_dims"]
            self.net = StudentPolicy(dims["frame_dim"], dims["history"], dims["hidden"], dims["gru"],
                                     dims["gru_hidden"]).to(device)
            self.net.load_state_dict(ck["student"])
        self.net.eval()
        self.H = int(ck.get("student_dims", {}).get("history", 1))
        self._n = 0
        self._alloc(8)
        self.scene: SceneInfo | None = None
        self.sizes_t = torch.tensor(self.spec.sizes, dtype=torch.float32, device=device)

    def _alloc(self, n: int) -> None:
        D = self.spec.dim
        old = getattr(self, "_s", None)
        s = {"obj": np.zeros(n, np.int64), "dest": np.full(n, -1, np.int64), "param": np.zeros(n),
             "t": np.zeros(n, np.int64), "prev_a": np.zeros((n, ACTION_DIM)), "comp": np.ones(n),
             "hist": np.zeros((n, self.H, D), np.float32), "fresh": np.ones(n, bool),
             "h": np.zeros((n, getattr(self.net, "rnn", None).hidden_size if getattr(self.net, "rnn", None) else 1),
                           np.float32)}
        if old is not None:
            for k in s:
                s[k][: self._n] = old[k][: self._n]
        self._s, self._n = s, n

    # ------------------------------------------------------------ protocol
    def begin(self, env_ids: Sequence[int], params: Sequence[dict[str, Any]], scene: SceneInfo) -> None:
        ids = np.asarray(list(env_ids), np.int64)
        if isinstance(params, dict):
            params = [params] * len(ids)
        if list(scene.names) != list(self.spec.obj_names or scene.names):
            raise ValueError("scene objects differ from the checkpoint's")
        self.scene = scene
        if len(ids) and ids.max() >= self._n:
            self._alloc(int(max(ids.max() + 1, 2 * self._n)))
        for e, p in zip(ids, params):
            o, d, f = slot_indices(self.card, p, list(scene.names))
            self._s["obj"][e], self._s["dest"][e], self._s["param"][e] = o, d, f
        for k, v in (("t", 0), ("prev_a", 0.0), ("comp", 1.0), ("hist", 0.0), ("fresh", True), ("h", 0.0)):
            self._s[k][ids] = v

    @torch.no_grad()
    def act(self, env_ids: Sequence[int], obs: NoisyState | SimState) -> np.ndarray:
        ids = np.asarray(list(env_ids), np.int64)
        s, dev = self._s, self.device
        stt = state_to_torch(obs, dev)
        ctx = SlotCtx(torch.full((len(ids),), self.skill_i, device=dev), torch.as_tensor(s["obj"][ids], device=dev),
                      torch.as_tensor(s["dest"][ids], device=dev),
                      torch.as_tensor(s["param"][ids], dtype=torch.float32, device=dev),
                      torch.as_tensor(s["t"][ids] / self.card.max_steps, dtype=torch.float32, device=dev),
                      torch.as_tensor(s["prev_a"][ids], dtype=torch.float32, device=dev))
        f = build_features(stt, ctx, self.spec, self.sizes_t)
        if self.privileged:
            a = self.net.act_inference(f)
            logit = self.net.comp_logit(f)
        elif self.net.gru_on:
            h = torch.as_tensor(s["h"][ids], device=dev)[None]
            mu, logit, h = self.net(f[None], h)
            a, logit = mu[0].clamp(-1, 1), logit[0]
            s["h"][ids] = h[0].cpu().numpy()
        else:
            fn = f.cpu().numpy()
            hist = s["hist"][ids]
            fr = s["fresh"][ids]
            hist = np.roll(hist, -1, axis=1)
            hist[:, -1] = fn
            hist[fr] = fn[fr][:, None]
            s["hist"][ids], s["fresh"][ids] = hist, False
            mu, logit, _ = self.net(torch.as_tensor(hist.reshape(len(ids), -1), device=dev))
            a = mu.clamp(-1, 1)
        a = a.cpu().numpy().astype(np.float64)
        s["prev_a"][ids] = a
        s["t"][ids] += 1
        s["comp"][ids] = torch.sigmoid(logit).cpu().numpy()
        return a

    def competence(self, env_ids: Sequence[int], obs: NoisyState | SimState) -> np.ndarray:
        return self._s["comp"][np.asarray(list(env_ids), np.int64)].copy()


def rl_factory(ckpt: str | Path, skill: str, use: str = "student", device: str = "cpu"):
    """Factory for ``SkillLibrary.admit(card, factory)``; loads the checkpoint once."""
    ck = load_checkpoint(ckpt, device)
    return lambda: RLSkill(ck, skill, use, device)
