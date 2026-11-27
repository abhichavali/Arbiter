"""PPO micro-policies without cameras (remote 5090 only for real runs; MockSim for CPU plumbing tests).

Modules: ``features`` (state -> obs), ``noise`` (vectorized torch perception model),
``rewards`` (shaped rewards from done_when + distance potentials), ``bank`` (start-state
snapshots incl. other skills' terminal / disturbed states), ``env`` (vectorized env over a
``SimBackend`` + rsl_rl 3.1.2 adapter), ``ppo`` (teacher PPO + competence head), ``distill``
(DAgger teacher -> noisy-state student), ``skill`` (``RLSkill`` implementing ``Skill``),
``train`` (resumable CLI with checkpoints and GPU-hour ledger).
"""
