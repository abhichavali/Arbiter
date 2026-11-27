"""RL plumbing on MockSim (CPU, tiny networks): env wrapper, PPO teacher, DAgger student (stack + GRU),
competence head, resumable training CLI, RLSkill as a Skill. Proves plumbing, not learning."""
from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from cove.core.types import Skill
from cove.envs.mock import MockSim, RenderConfig
from cove.envs.perception import PerceptionConfig, PerceptionModel
from cove.skills.defaults import default_library
from cove.skills.rl.bank import RL_CASES, build_bank
from cove.skills.rl.distill import DAgger, DAggerConfig, StudentPolicy
from cove.skills.rl.env import SkillRLEnv
from cove.skills.rl.features import BASE_DIM, ObsSpec
from cove.skills.rl.noise import TorchPerception
from cove.skills.rl.ppo import PPO, ActorCritic, PPOConfig
from cove.skills.rl.skill import RLSkill
from cove.skills.runner import run_skill

N = 6
TEACHER = default_library(True)
CARDS = {c.name: c for c in TEACHER.cards()}


@pytest.fixture(scope="module")
def env_parts():
    sim = MockSim(N, render_cfg=RenderConfig(32, 32, randomize=False), seeds=range(N))
    skills = ("grasp", "place_in")
    bank = build_bank(sim, TEACHER, [c for s in skills for c in RL_CASES[s]][:5], per_case=3, seed0=77)
    spec = ObsSpec.from_scene(sim.scene_info(), skills)
    return sim, bank, spec


def test_bank_snapshots_satisfy_preconditions(env_parts):
    sim, bank, spec = env_parts
    assert sum(len(s) for s in bank.snaps) >= 8
    from cove.core.predicates import check, format_template
    for case, snaps in zip(bank.cases, bank.snaps):
        for snap in snaps[:2]:
            sim.restore(snap, [0])
            assert check(format_template(CARDS[case.skill].precondition, case.params), sim.state(), sim.scene_info(), 0)


def test_env_and_ppo_iterations(env_parts):
    sim, bank, spec = env_parts
    torch.manual_seed(0)
    env = SkillRLEnv(sim, CARDS, bank, spec, history=3, seed=1, max_restores_per_step=2)
    obs = env.get_observations()
    assert spec.dim == BASE_DIM + 2
    assert obs["teacher"].shape == (N, spec.dim) and obs["student"].shape == (N, 3 * spec.dim)
    ppo = PPO(ActorCritic(spec.dim, spec.dim, (16, 16)), PPOConfig(rollout_steps=10, epochs=2, minibatches=2))
    for _ in range(3):
        obs, buf = ppo.collect(env, obs)
        assert torch.isfinite(buf["rew"]).all() and buf["done"].dtype == torch.bool
        st = ppo.update(buf)
        assert all(np.isfinite(v) for v in st.values())
    with torch.no_grad():
        c = torch.sigmoid(ppo.ac.comp_logit(obs["teacher"]))
    assert ((c >= 0) & (c <= 1)).all()
    stats = env.pop_stats()
    assert "time/sim_step" in stats and "time/obs" in stats


def test_episodes_terminate_and_reset(env_parts):
    sim, bank, spec = env_parts
    env = SkillRLEnv(sim, CARDS, bank, spec, history=2, seed=3)
    env.T[:] = 5  # force time-outs
    obs = env.get_observations()
    saw_to = False
    for _ in range(7):
        obs, r, d, ex = env.step(torch.zeros(N, 7))
        saw_to |= bool(ex["time_outs"].any())
    assert saw_to and (env.episode_length_buf < 5).all()


@pytest.mark.parametrize("gru", [False, True])
def test_dagger_student(env_parts, gru):
    sim, bank, spec = env_parts
    env = SkillRLEnv(sim, CARDS, bank, spec, history=3, seed=2)
    teacher = ActorCritic(spec.dim, spec.dim, (16, 16))
    st = StudentPolicy(spec.dim, 3, (16, 16), gru=gru, gru_hidden=16)
    dag = DAgger(teacher, st, DAggerConfig(rollout_steps=6, epochs=2, beta_decay_iters=2, replay_chunks=3))
    obs = env.get_observations()
    losses = []
    for _ in range(3):
        obs, _ = dag.collect(env, obs)
        losses.append(dag.update()["loss_bc"])
    assert all(np.isfinite(losses)) and dag.beta() == 0.0


def test_torch_perception_matches_config_scale():
    cfg = PerceptionConfig()
    tp = TorchPerception(256, 3, cfg, seed=0)
    st = {"ee_pos": torch.zeros(256, 3), "ee_quat": torch.tensor([[0, 1.0, 0, 0]]).repeat(256, 1),
          "gripper_width": torch.zeros(256), "obj_pos": torch.zeros(256, 3, 3),
          "obj_quat": torch.tensor([1.0, 0, 0, 0]).repeat(256, 3, 1)}
    tp.reset(torch.arange(256))
    errs, valid = [], []
    for _ in range(50):
        o = tp.observe(st)
        errs.append(o["obj_pos"]), valid.append(o["obj_valid"].float().mean())
    e = torch.stack(errs)
    std = e.std().item()
    assert 0.5 * cfg.bias_std < std < 3 * (cfg.bias_std + cfg.pos_noise_std)
    assert 0.8 < float(torch.stack(valid).mean()) < 1.0


def test_train_cli_resume_and_rlskill(tmp_path):
    from cove.skills.rl.train import main
    budget = tmp_path / "budget.yaml"
    budget.write_text(f"gpu:\n  max_hours_per_run: 12\n  ledger_path: {tmp_path}/ledger.jsonl\n  checkpoint_minutes: 30\n")
    out = tmp_path / "run"
    args = ["--skills", "reach_above", "--backend", "mock", "--smoke", "--device", "cpu", "--out", str(out),
            "--budget", str(budget), "--num_envs", "4"]
    r1 = main(args + ["--teacher_iters", "2", "--student_iters", "1"])
    assert r1["status"] == "done" and (out / "policy.pt").exists() and (out / "ckpt_latest.pt").exists()
    r2 = main(args + ["--teacher_iters", "3", "--student_iters", "2"])  # resumes: only the missing iterations
    assert r2["progress"]["teacher_it"] == 3 and r2["progress"]["student_it"] == 2
    lines = [json.loads(x) for x in open(tmp_path / "ledger.jsonl")]
    assert lines and all("gpu_hours" in x for x in lines)
    # RLSkill: student on noisy state, teacher privileged
    sim = MockSim(3, seeds=range(3))
    sk = RLSkill(out / "policy.pt", "reach_above")
    assert isinstance(sk, Skill) and not sk.privileged and sk.card.source == "rl"
    per = PerceptionModel(3, sim.M, seeds=range(3))
    res = run_skill(sim, sk, [0, 2], {"obj": "mug_0"}, perception=per, max_steps=10)
    assert res.steps.max() <= 10 and ((res.competence_last >= 0) & (res.competence_last <= 1)).all()
    tk = RLSkill(out / "policy.pt", "reach_above", use="teacher")
    assert tk.privileged
    run_skill(sim, tk, [1], {"obj": "block_1"}, max_steps=5)


def test_rsl_rl_adapter_if_available(env_parts):
    pytest.importorskip("rsl_rl")
    pytest.importorskip("tensordict")
    from cove.skills.rl.env import RslRlVecEnv
    sim, bank, spec = env_parts
    v = RslRlVecEnv(SkillRLEnv(sim, CARDS, bank, spec, history=2))
    td = v.get_observations()
    assert td["teacher"].shape[0] == N
    td, r, d, ex = v.step(torch.zeros(N, 7))
    assert "time_outs" in ex


def test_rsl_rl_on_policy_runner_if_available(env_parts, tmp_path):
    pytest.importorskip("rsl_rl")
    pytest.importorskip("tensordict")
    from rsl_rl.runners import OnPolicyRunner
    from cove.skills.rl.env import RslRlVecEnv
    from cove.skills.rl.rsl import ppo_train_cfg
    import sys, types
    try:
        import tensorboard  # noqa: F401
    except ImportError:  # local CPU box: stub the writer (the Isaac image ships tensorboard)
        class _W:
            def __init__(self, *a, **k): pass
            def __getattr__(self, n): return lambda *a, **k: None
        sys.modules["torch.utils.tensorboard"] = types.SimpleNamespace(SummaryWriter=_W)
    sim, bank, spec = env_parts
    v = RslRlVecEnv(SkillRLEnv(sim, CARDS, bank, spec, history=2))
    cfg = ppo_train_cfg(hidden=(16, 16), num_steps_per_env=4)
    cfg["logger"] = "tensorboard"
    runner = OnPolicyRunner(v, cfg, log_dir=str(tmp_path), device="cpu")
    runner.learn(2)
    pol = runner.get_inference_policy("cpu")
    a = pol(v.get_observations())
    assert a.shape == (N, 7)


class _FastMock(MockSim):
    """MockSim + the optional IsaacSim fast-path methods (to exercise env.py's torch path)."""
    calls = {"state_torch": 0, "step_torch": 0, "restore_many": 0}

    def state_torch(self):
        self.calls["state_torch"] += 1
        st = self.state()
        d = {k: torch.as_tensor(getattr(st, k), dtype=torch.float32) for k in st.__dataclass_fields__ if k != "step"}
        d["step"] = torch.as_tensor(st.step)
        d["obj_valid"] = torch.ones(st.obj_pos.shape[:2], dtype=torch.bool)
        return d

    def step_torch(self, actions):
        self.calls["step_torch"] += 1
        self.step(actions.cpu().numpy())

    def restore_many(self, snaps, env_ids):
        self.calls["restore_many"] += 1
        for s, g in zip(snaps, env_ids):
            self.restore(s, g)


def test_env_uses_backend_fast_paths(env_parts):
    sim0, bank, spec = env_parts
    sim = _FastMock(N, render_cfg=RenderConfig(32, 32, randomize=False), seeds=range(N))
    env = SkillRLEnv(sim, CARDS, bank, spec, history=2, seed=4, reset_prob=0.0)
    env.T[:] = 3
    obs = env.get_observations()
    for _ in range(4):
        obs, r, d, ex = env.step(torch.zeros(N, 7))
    assert all(v > 0 for v in sim.calls.values()), sim.calls
    assert obs["teacher"].shape == (N, spec.dim) and torch.isfinite(r).all()
