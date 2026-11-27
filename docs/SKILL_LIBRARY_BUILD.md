# How the skill library gets built

User-provided design note, recorded 2026-11-26. This is the reference for Layer 3 skill
building and the co-evolution loop. See also DECISIONS.md #17 (abstraction levels) and #23.

## Rule 1: language models write specs; RL turns specs into policies
A skill is a **spec** (code) plus a **policy trained from that spec**, never a network a
language model invents.

```python
@dataclass
class SkillSpec:
    name: str                 # "pull_along"
    params: dict              # {"target": obj, "axis": "joint", "dist": float}
    init_sampler: Callable    # initiation set: wide start states (the seam condition)
    success: Callable         # postcondition predicate on privileged sim state
    reward: Callable          # dense shaping reward
    terminate: Callable       # failure / timeout conditions
    card: str                 # text Arbiter reads: "Pull drawer_1 open ~25 cm by its handle"
    duration_s: tuple         # expected range, e.g. (0.4, 2.0)
```

Every spec plugs into **one fixed training recipe**: goal-conditioned PPO with state noise and
dynamics randomization, then teacher -> student distillation. Language models never touch the
trainer, only the specs. That keeps the library uniform and debuggable.

## Rule 2: the author and the verifier are different models
`success` is the predicate admission checks. If the model that wrote the reward also writes the
success check, it can grade its own homework. So:
- **Author** writes `reward`, `init_sampler`, `terminate`, `card`.
- **Verifier** writes `success` from the skill's description alone, without seeing the reward.

Two *different* models make the independence real. Natural place for Muse Ember.

## Rule 3: build it in stages
1. **Seed.** Hand-write or Sonnet-write about 8-12 contact-state families (approach, grasp,
   release, lift, place, pull_along, push, regrasp, upright, retreat).
2. **Make each skill train.** Eureka-style loop: generate many candidate rewards, train briefly,
   keep the best, read the training curves, revise.
3. **Admit.** Only if it succeeds under randomization, is clearly better than its neighbours on
   some states (margin delta), and satisfies the seam condition with its likely predecessors.
4. **Grow.** Diagnose failures, propose new specs or split/merge edits, repeat.

## Where Muse Ember fits (`meta/muse-ember` on OpenRouter)
Cheap ($0.10 / 1M input, $0.50 / 1M output, about 1/20 of Sonnet 5.5); a compact model meant
for high-volume supporting subtasks while a larger model plans.

Good jobs for Ember (high volume, verifiable):
- **Reward populations:** 16-32 reward and init-distribution variants per skill per iteration.
  Training picks the winner, so a weak generator is fine.
- **The independent verifier:** writes `success` predicates from descriptions (short, checkable
  code; a different model gives independence).
- **Failure triage from video:** cluster failed rollouts ("slipped during lift", "missed
  handle"); feeds the split triggers.
- **Card paraphrases:** many rewordings per card so the Arbiter doesn't latch onto phrasing.
- **Scene and disturbance variations:** placements, distractors, push timing.
- **Planner ablation:** try Ember as the Layer 1 planner; if close to Sonnet, in-loop API cost
  drops about 20x.

Keep on Sonnet or the boss agent:
- Final spec authoring for new skill families, and split/merge decisions.
- Diagnosing why a skill won't train after the population step fails.
- Anything that sets what counts as success for the project.

## Caution
Ember is cheap, not brilliant. The architecture is **generate-and-verify**: weak generator +
strong verifier + training as the filter. Never let Ember's output skip verification, and
spot-check its predicates against hand-labeled rollouts early on.

## Role assignment (user decision, 2026-11-26)
This supersedes Rule 2's "natural place for Muse Ember" and the Ember job list above where they conflict.
Sonnet is the smarter model, so the roles are swapped:
- **Author = Muse Ember** (`meta/muse-ember`, OpenRouter): card, params, reward terms, init sampler,
  terminate. Never `success`. Ember also generates the fallback reward-population variants (author role).
- **Verifier = Claude Sonnet 5.5**, a fresh context per skill: writes `success` from the card/description +
  params + the predicate DSL reference only (never sees reward, terminate, init sampler or author notes).
- **No OpenRouter key:** Sonnet authors in one context and a separate fresh Sonnet context verifies. The
  identity check then compares writer identities (model + context id), not model ids; such specs are flagged
  `same_model_verification` ("same model, separate context") in verify/admit reports.
- Ember is the weaker model, so its output is schema-validated + statically validated with bounded retries;
  nothing it writes skips verification. Sonnet/boss keeps split/merge decisions and diagnosis of skills that
  fail after the population step.

## Status against the code (updated 2026-11-26, after the SkillSpec / verifier / fallback work)
Matches the note now:
- **One `SkillSpec` for every skill** (`cove/skills/spec.py`): name, params, `init_sampler` (condition = the
  initiation set + a declarative mix of reset / predecessor-terminal / interrupted / disturbed start states,
  matching `cove/skills/rl/bank.py`), `success` (predicate DSL), `reward` (weighted terms from the fixed
  vocabulary `cove/skills/rl/rewards.py:TERMS`, optional DSL gates; no code), `terminate` (DSL failure
  predicates + timeout), `card`, `duration_s`, plus field-level `provenance`. Plain JSON, nothing executable.
  `SkillCard` is derived (`spec.to_card()`); every scripted skill at every level (coarse/mid/fine) has a seed
  spec that reproduces its card exactly (`lib.spec(name)`, `cove.skills.levels.specs_for(level)`), and the
  legacy hand-written shaping is expressed in the term vocabulary with numerically identical potentials (test).
- **One fixed recipe consumes the spec** (`cove/skills/rl/env.py`, `train.py --spec`): success, reward terms,
  terminate, init mix come only from the spec; language models never touch the trainer. After training the
  student is scored on a fresh start bank with the spec's success predicate (`eval.json`).
- **Validation before GPU time** (`validate_spec`): unknown predicate / term / object names, params not used,
  reward terms referencing missing params, durations out of range, success vacuous on typical init states,
  unsatisfiable on reference end states, success/terminate overlap.
- **Rule 2 enforced in code** (`cove/coevolve/verifier.py`): the verifier request is built from an explicit
  whitelist (tested: reward/terminate/notes text never appears); author and verifier identities are checked
  and recorded per field (writer, role, model, context, timestamp); `admission_test(spec=...)` refuses a spec
  whose success provenance is the author's; the verifier's predicate is validated with a bounded retry.
  `spot_check` scores a predicate against hand-labeled rollout states.
- **Seed skills:** provenance says honestly "hand-written seed, same author". `python -m
  cove.coevolve.verify_seeds` has Sonnet write independent success predicates for every seed from its card
  and reports agreement with the existing done_when on scripted rollouts (MockSim locally, `--backend isaac`
  on the GPU box); disagreements are listed for the boss, nothing is replaced. Not yet run live.
- **Reward populations only as a fallback** (`cove/coevolve/population.py`, `rl.fallback` in
  configs/skills.yaml): triggered when a skill's first run scores below the threshold (verifier-written
  success under randomization); 4-8 variants (default 6) of reward weights / init mix (Ember, else a
  deterministic perturbation generator), short runs, best by the verifier metric (never reward), winner trained
  to the full budget, else flagged for Sonnet/boss diagnosis (no loop). Caps on variants, iterations and
  GPU-hours per skill; every variant and score is written to the round directory and the GPU ledger.

Deferred by the user's decision (do not build yet): Ember failure triage from video, card paraphrases, Ember as
the Layer-1 planner ablation, Ember scene/disturbance variations, a full Eureka loop for every skill.

Still differs / open:
- Admission has no seam-condition check against likely predecessors (the init sampler records the
  predecessors; the check itself is not written).
- For an RL-only authored skill (no scripted reference controller) satisfiability of the verifier's predicate
  is checked only by admission's success-rate test after training, not before.
- The admission test's third check (independent verifier) now re-executes the verifier-written success
  predicate on rollout end states, so it agrees with `done_when` by construction; the optional Muse rollout
  judge is not independent when Ember is the author and must stay off.
