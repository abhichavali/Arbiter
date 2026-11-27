# COVE-Arbiter-4B

A three-layer robot manipulation stack, built to test one claim: a small fine-tuned decision
model sitting between a slow VLM planner and fast RL skills recovers from errors better than
the alternatives.

| Layer | Rate | What it does |
|---|---|---|
| 1. VLM planner (Claude Sonnet 5.5) | 0.5–1 Hz | Proposes ~30 grounded progress and recovery options per window |
| 2. COVE-Arbiter-4B (LoRA of `vllm-sr/d3-mini`) | 5–8 Hz | Picks continue / interrupt / escalate from egocentric frames |
| 3. Micro-policies (PPO, scripted fallback) | ~50 Hz | Short, interruptible contact-state skills |

Simulation is Isaac Lab (Franka Panda at a counter) on a remote RTX 5090; a numpy mock simulator
backs the local tests.

- `AGENTS_GUIDE.org`: the full build spec and working rules
- `AGENTS.md`: standing instructions for coding agents
- `DECISIONS.md`: every choice and measurement, in order
- `RESULTS.md`: experiment and gate tables (filled only from real Isaac runs)
- `docs/`: remote setup, d3-mini notes, how the skill library is built

```bash
uv venv .venv && uv pip install --python .venv/bin/python -e ".[planner,dev]" torch
.venv/bin/python -m pytest          # CPU-only tests on the mock simulator
```

Status: work in progress. See `RESULTS.md` for what has actually been measured.
