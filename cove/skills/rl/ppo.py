"""Minimal PPO (clipped surrogate, GAE, time-out bootstrapping, adaptive LR on KL) for the
privileged teacher, plus a learned competence head that predicts P(chunk succeeds) from the
current observation (TD(lambda) on the success indicator, BCE loss).

Self-contained so that it runs (and is unit-tested) on CPU without rsl_rl; on the remote the same
``SkillRLEnv`` can instead be driven by rsl_rl's OnPolicyRunner through ``env.RslRlVecEnv``.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def mlp(i: int, hidden: Sequence[int], o: int, act=nn.ELU) -> nn.Sequential:
    layers: list[nn.Module] = []
    for h in hidden:
        layers += [nn.Linear(i, h), act()]
        i = h
    layers.append(nn.Linear(i, o))
    return nn.Sequential(*layers)


class RunningNorm(nn.Module):
    def __init__(self, dim: int, clip: float = 10.0):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.tensor(1e-4))
        self.clip = clip
        self.frozen = False

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        if self.frozen:
            return
        x = x.reshape(-1, x.shape[-1])
        bm, bv, n = x.mean(0), x.var(0, unbiased=False), x.shape[0]
        tot = self.count + n
        d = bm - self.mean
        self.mean += d * n / tot
        self.var = (self.var * self.count + bv * n + d * d * self.count * n / tot) / tot
        self.count = tot

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return ((x - self.mean) / torch.sqrt(self.var + 1e-8)).clamp(-self.clip, self.clip)


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, critic_dim: int, hidden: Sequence[int] = (256, 256, 128),
                 init_std: float = 0.6):
        super().__init__()
        self.obs_norm, self.critic_norm = RunningNorm(obs_dim), RunningNorm(critic_dim)
        self.actor = mlp(obs_dim, hidden, 7)
        self.critic = mlp(critic_dim, hidden, 1)
        self.competence = mlp(obs_dim, hidden[-1:], 1)
        self.log_std = nn.Parameter(torch.full((7,), float(torch.log(torch.tensor(init_std)))))
        self.dims = {"obs_dim": obs_dim, "critic_dim": critic_dim, "hidden": list(hidden)}

    def dist(self, obs: torch.Tensor) -> torch.distributions.Normal:
        mu = self.actor(self.obs_norm(obs))
        return torch.distributions.Normal(mu, self.log_std.exp().expand_as(mu))

    def value(self, cobs: torch.Tensor) -> torch.Tensor:
        return self.critic(self.critic_norm(cobs)).squeeze(-1)

    def comp_logit(self, obs: torch.Tensor) -> torch.Tensor:
        return self.competence(self.obs_norm(obs).detach()).squeeze(-1)

    @torch.no_grad()
    def act_inference(self, obs: torch.Tensor) -> torch.Tensor:
        return self.actor(self.obs_norm(obs)).clamp(-1, 1)


@dataclass
class PPOConfig:
    rollout_steps: int = 32
    epochs: int = 5
    minibatches: int = 4
    clip: float = 0.2
    gamma: float = 0.99
    lam: float = 0.95
    lr: float = 3e-4
    desired_kl: float = 0.01
    entropy: float = 0.003
    value_coef: float = 1.0
    max_grad_norm: float = 1.0
    comp_lam: float = 0.95
    comp_coef: float = 0.5
    hidden: list[int] = field(default_factory=lambda: [256, 256, 128])

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def td_lambda(x_next_pred: torch.Tensor, rew: torch.Tensor, done: torch.Tensor, timeout: torch.Tensor,
              pred: torch.Tensor, gamma: float, lam: float, bootstrap_timeout: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """GAE over (T, B). Returns (advantages, returns). ``pred`` (T, B) values, ``x_next_pred`` (B,)
    value after the last step. Time-outs: bootstrap with the value of the pre-reset state
    (approximated by pred[t], as in rsl_rl) if ``bootstrap_timeout`` else treat as terminal 0."""
    T = rew.shape[0]
    adv = torch.zeros_like(rew)
    last = torch.zeros_like(x_next_pred)
    r = rew + (gamma * pred * timeout.float() if bootstrap_timeout else 0.0)
    for t in reversed(range(T)):
        nv = x_next_pred if t == T - 1 else pred[t + 1]
        nd = 1.0 - done[t].float()
        delta = r[t] + gamma * nv * nd - pred[t]
        last = delta + gamma * lam * nd * last
        adv[t] = last
    return adv, adv + pred


class PPO:
    def __init__(self, ac: ActorCritic, cfg: PPOConfig, device: str = "cpu"):
        self.ac, self.cfg, self.device = ac.to(device), cfg, device
        self.opt = torch.optim.Adam(ac.parameters(), lr=cfg.lr)
        self.lr = cfg.lr

    def collect(self, env, obs: dict[str, torch.Tensor], obs_key: str = "teacher"):
        c = self.cfg
        buf: dict[str, list[torch.Tensor]] = {k: [] for k in
                                              ("obs", "cobs", "act", "logp", "val", "rew", "done", "to", "succ", "comp")}
        for _ in range(c.rollout_steps):
            o, co = obs[obs_key], obs["critic"]
            self.ac.obs_norm.update(o)
            self.ac.critic_norm.update(co)
            with torch.no_grad():
                d = self.ac.dist(o)
                a = d.sample()
                lp = d.log_prob(a).sum(-1)
                v = self.ac.value(co)
                cp = torch.sigmoid(self.ac.comp_logit(o))
            obs, r, done, ex = env.step(a)
            for k, x in (("obs", o), ("cobs", co), ("act", a), ("logp", lp), ("val", v), ("rew", r), ("done", done),
                         ("to", ex["time_outs"]), ("succ", ex["success"]), ("comp", cp)):
                buf[k].append(x)
        B = {k: torch.stack(v) for k, v in buf.items()}
        with torch.no_grad():
            B["last_val"] = self.ac.value(obs["critic"])
            B["last_comp"] = torch.sigmoid(self.ac.comp_logit(obs[obs_key]))
        return obs, B

    def update(self, B: dict[str, torch.Tensor]) -> dict[str, float]:
        c = self.cfg
        adv, ret = td_lambda(B["last_val"], B["rew"], B["done"], B["to"], B["val"], c.gamma, c.lam, True)
        # competence target: TD(lambda) on the success indicator, no discount, time-out = failure
        _, ctgt = td_lambda(B["last_comp"], B["succ"].float(), B["done"], B["to"], B["comp"], 1.0, c.comp_lam, False)
        ctgt = ctgt.clamp(0, 1)
        T, N = B["rew"].shape
        flat = lambda x: x.reshape(T * N, *x.shape[2:])  # noqa: E731
        obs, cobs, act, logp0 = flat(B["obs"]), flat(B["cobs"]), flat(B["act"]), flat(B["logp"])
        adv, ret, ctgt = flat(adv), flat(ret), flat(ctgt)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        n = T * N
        mb = max(n // c.minibatches, 1)
        stats = {"loss_pi": 0.0, "loss_v": 0.0, "loss_comp": 0.0, "kl": 0.0}
        k = 0
        for _ in range(c.epochs):
            perm = torch.randperm(n, device=obs.device)
            for i in range(0, n, mb):
                idx = perm[i:i + mb]
                d = self.ac.dist(obs[idx])
                lp = d.log_prob(act[idx]).sum(-1)
                ratio = torch.exp(lp - logp0[idx])
                s1, s2 = ratio * adv[idx], ratio.clamp(1 - c.clip, 1 + c.clip) * adv[idx]
                l_pi = -torch.min(s1, s2).mean() - c.entropy * d.entropy().sum(-1).mean()
                l_v = F.mse_loss(self.ac.value(cobs[idx]), ret[idx])
                l_c = F.binary_cross_entropy_with_logits(self.ac.comp_logit(obs[idx]), ctgt[idx])
                loss = l_pi + c.value_coef * l_v + c.comp_coef * l_c
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.ac.parameters(), c.max_grad_norm)
                self.opt.step()
                with torch.no_grad():
                    kl = (logp0[idx] - lp).mean().item()
                if c.desired_kl:  # adaptive LR (as rsl_rl's "adaptive" schedule)
                    if kl > 2 * c.desired_kl:
                        self.lr = max(self.lr / 1.5, 1e-5)
                    elif 0 < kl < c.desired_kl / 2:
                        self.lr = min(self.lr * 1.5, 1e-2)
                    for g in self.opt.param_groups:
                        g["lr"] = self.lr
                for key, v in (("loss_pi", l_pi), ("loss_v", l_v), ("loss_comp", l_c)):
                    stats[key] += float(v.detach())
                stats["kl"] += kl
                k += 1
        out = {key: v / max(k, 1) for key, v in stats.items()}
        out.update({"reward": float(B["rew"].mean()), "lr": self.lr, "std": float(self.ac.log_std.detach().exp().mean())})
        return out

    def state_dict(self) -> dict[str, Any]:
        return {"model": self.ac.state_dict(), "opt": self.opt.state_dict(), "lr": self.lr}

    def load_state_dict(self, d: dict[str, Any]) -> None:
        self.ac.load_state_dict(d["model"])
        self.opt.load_state_dict(d["opt"])
        self.lr = d.get("lr", self.lr)
