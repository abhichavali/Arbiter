"""Teacher (privileged) -> student (noisy state) distillation with DAgger.

The student sees only ``student`` observations (history stack of noisy feature frames) or,
with ``gru=True``, single noisy frames through a GRU. Rollouts execute a beta-mixture of teacher
and student actions (beta decays to 0, so late data is fully on the student's own state
distribution); every visited state is labeled with the teacher's mean action. The dataset is
aggregated over the last ``replay_chunks`` rollout chunks. The student also learns a competence
head (TD(lambda) on the success indicator, as the teacher's). Only the student is evaluated.
"""
from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from cove.skills.rl.ppo import ActorCritic, RunningNorm, mlp, td_lambda


class StudentPolicy(nn.Module):
    def __init__(self, frame_dim: int, history: int, hidden: Sequence[int] = (256, 256, 128), gru: bool = False,
                 gru_hidden: int = 256):
        super().__init__()
        self.frame_dim, self.history, self.gru_on = frame_dim, history, gru
        if gru:
            self.norm = RunningNorm(frame_dim)
            self.rnn = nn.GRU(frame_dim, gru_hidden)
            trunk_in = gru_hidden
        else:
            self.norm = RunningNorm(frame_dim * history)
            trunk_in = frame_dim * history
        self.actor = mlp(trunk_in, hidden, 7)
        self.competence = mlp(trunk_in, hidden[-1:], 1)
        self.dims = {"frame_dim": frame_dim, "history": history, "hidden": list(hidden), "gru": gru,
                     "gru_hidden": gru_hidden}

    def forward(self, x: torch.Tensor, h: torch.Tensor | None = None, dones: torch.Tensor | None = None):
        """MLP: x (N, H*D) -> (mu, comp_logit, None). GRU: x (T, B, D), h (1, B, Hd), dones (T, B)
        (hidden reset *before* step t where dones[t-1]) -> (mu (T,B,7), logit (T,B), h)."""
        if not self.gru_on:
            z = self.norm(x)
            return self.actor(z).clamp(-1.5, 1.5), self.competence(z).squeeze(-1), None
        T, B, _ = x.shape
        z = self.norm(x)
        h = torch.zeros(1, B, self.rnn.hidden_size, device=x.device) if h is None else h
        outs = []
        for t in range(T):
            if dones is not None and t > 0:
                h = h * (1.0 - dones[t - 1].float())[None, :, None]
            o, h = self.rnn(z[t:t + 1], h)
            outs.append(o[0])
        y = torch.stack(outs)
        return self.actor(y).clamp(-1.5, 1.5), self.competence(y).squeeze(-1), h


@dataclass
class DAggerConfig:
    rollout_steps: int = 32
    epochs: int = 4
    minibatches: int = 4
    lr: float = 5e-4
    beta0: float = 1.0
    beta_decay_iters: int = 100  # linear beta 1 -> 0
    replay_chunks: int = 16
    comp_lam: float = 0.95
    comp_coef: float = 0.5
    action_noise: float = 0.05  # exploration noise on executed student actions

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class DAgger:
    def __init__(self, teacher: ActorCritic, student: StudentPolicy, cfg: DAggerConfig, device: str = "cpu"):
        self.teacher, self.student, self.cfg, self.device = teacher.to(device), student.to(device), cfg, device
        self.teacher.eval()
        self.opt = torch.optim.Adam(student.parameters(), lr=cfg.lr)
        self.replay: deque = deque(maxlen=cfg.replay_chunks)
        self.it = 0
        self.h = None

    def beta(self) -> float:
        return max(0.0, self.cfg.beta0 * (1.0 - self.it / max(self.cfg.beta_decay_iters, 1)))

    def _sobs(self, obs):
        return obs["student_frame"] if self.student.gru_on else obs["student"]

    def collect(self, env, obs: dict[str, torch.Tensor]):
        c, B = self.cfg, env.num_envs
        xs, ta, dn, to, sc, cp = [], [], [], [], [], []
        h0 = self.h.detach() if self.h is not None else None
        h = h0
        beta = self.beta()
        for _ in range(c.rollout_steps):
            x = self._sobs(obs)
            self.student.norm.update(x)
            with torch.no_grad():
                t_act = self.teacher.act_inference(obs["teacher"])
                if self.student.gru_on:
                    mu, logit, h = self.student(x[None], h)
                    mu, logit = mu[0], logit[0]
                else:
                    mu, logit, _ = self.student(x)
            use_t = torch.rand(B, device=self.device) < beta
            a = torch.where(use_t[:, None], t_act, mu + c.action_noise * torch.randn_like(mu)).clamp(-1, 1)
            obs, r, done, ex = env.step(a)
            if self.student.gru_on and h is not None:
                h = h * (1.0 - done.float())[None, :, None]
            xs.append(x), ta.append(t_act), dn.append(done), to.append(ex["time_outs"]), sc.append(ex["success"])
            cp.append(torch.sigmoid(logit))
        self.h = h
        with torch.no_grad():
            if self.student.gru_on:
                _, last, _ = self.student(self._sobs(obs)[None], h)
                last = torch.sigmoid(last[0])
            else:
                last = torch.sigmoid(self.student(self._sobs(obs))[1])
        D = {"x": torch.stack(xs), "a": torch.stack(ta), "done": torch.stack(dn), "to": torch.stack(to),
             "succ": torch.stack(sc), "comp": torch.stack(cp), "h0": h0}
        _, ctgt = td_lambda(last, D["succ"].float(), D["done"], D["to"], D["comp"], 1.0, c.comp_lam, False)
        D["ctgt"] = ctgt.clamp(0, 1)
        self.replay.append(D)
        return obs, D

    def update(self) -> dict[str, float]:
        c = self.cfg
        la = lc = 0.0
        k = 0
        for _ in range(c.epochs):
            for D in list(self.replay):
                if self.student.gru_on:
                    mu, logit, _ = self.student(D["x"], D["h0"], D["done"])
                    l_a = F.mse_loss(mu, D["a"])
                    l_c = F.binary_cross_entropy_with_logits(logit, D["ctgt"])
                    loss = l_a + c.comp_coef * l_c
                    self.opt.zero_grad(), loss.backward()
                    nn.utils.clip_grad_norm_(self.student.parameters(), 1.0)
                    self.opt.step()
                    la, lc, k = la + float(l_a.detach()), lc + float(l_c.detach()), k + 1
                    continue
                T, N = D["a"].shape[:2]
                x, a, ct = D["x"].reshape(T * N, -1), D["a"].reshape(T * N, -1), D["ctgt"].reshape(-1)
                perm = torch.randperm(T * N, device=x.device)
                mb = max(T * N // c.minibatches, 1)
                for i in range(0, T * N, mb):
                    idx = perm[i:i + mb]
                    mu, logit, _ = self.student(x[idx])
                    l_a = F.mse_loss(mu, a[idx])
                    l_c = F.binary_cross_entropy_with_logits(logit, ct[idx])
                    loss = l_a + c.comp_coef * l_c
                    self.opt.zero_grad(), loss.backward()
                    nn.utils.clip_grad_norm_(self.student.parameters(), 1.0)
                    self.opt.step()
                    la, lc, k = la + float(l_a.detach()), lc + float(l_c.detach()), k + 1
        self.it += 1
        return {"loss_bc": la / max(k, 1), "loss_comp": lc / max(k, 1), "beta": self.beta()}

    def state_dict(self) -> dict[str, Any]:
        return {"student": self.student.state_dict(), "opt": self.opt.state_dict(), "it": self.it}

    def load_state_dict(self, d: dict[str, Any]) -> None:
        self.student.load_state_dict(d["student"])
        self.opt.load_state_dict(d["opt"])
        self.it = d["it"]
