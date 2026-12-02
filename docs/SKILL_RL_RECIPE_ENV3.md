# Fixed RL recipe for the environment-3 (kitchen, Galbot) skill library

Written 2026-11-30, BEFORE any skill was authored, so that it cannot be tuned per skill. Applies to every skill spec
that Muse Ember authors for env 3 (docs/SKILL_LIBRARY_BUILD.md: Ember = author, Sonnet 5.5 = verifier, one fixed
recipe trains every spec). Changing anything here after the pilot is a recorded decision (DECISIONS.md), applied to
every skill and re-run for every skill already trained.

## Division of labour (boss / user, 2026-11-30)
- Ember writes **structured data only**: card, params, reward terms chosen and weighted from the fixed vocabulary
  `cove/skills/rl/rewards.py:TERMS`, start-state distribution (init sampler mix), termination predicates, duration,
  reward-population variants. Its output is parsed and schema-validated (`cove/skills/spec.py`,
  `cove/coevolve/author.py`); anything outside the schema is rejected and logged. **No Ember-written code runs.**
  A reward term missing from the vocabulary may be *requested* in the spec; I (or Sonnet) decide whether to
  implement it.
- Sonnet 5.5 (fresh context per skill) writes the **success predicate** from the card / params / predicate DSL only
  (`cove/coevolve/verifier.py`; never sees reward, terminate, init sampler or author notes).
- I write all training code: this recipe, env wrappers, reward-term implementations, randomisation, evaluation.

## Robot and action interface
Robot-setup facts (fixed before authoring; measured on box 1, 2026-11-30):
- base pinned at (-0.15, -0.20, -0.345) m relative to the counter-top origin: left shoulder ~0.35 m above the
  counter, ~0.05 m behind its edge, over y = 0;
- IK over the 4 torso ("waist") joints + 7 left-arm joints with a null-space posture term (batched DLS, own code;
  Pink IK was not used: it needs a URDF the Galbot asset does not ship and solves per env on the CPU);
- left gripper drive overridden to stiffness 2000, damping 100, effort 40 N per finger, latched squeeze 2 cm
  (the asset gains closed on a 6.5 cm cup but let it slip on lift: grasp-and-hold 0/16 -> 16/16);
- reach (gripper down, 1 cm / 5 deg): 29/36 cells at counter +3 cm, 36/36 at +15 cm over x 0.15-0.65,
  y -0.30..0.45; grasp-and-hold (2 s shake): cup 16/16, glass 16/16, bottle 15/16, lunchbox_0 16/16, lunchbox_1 16/16.

- Robot: Galbot One Charlie, base pinned (no locomotion, no balance control), left arm + parallel jaw
  (`cove/envs/robots.py: GALBOT`). IK over the 4 torso ("waist") joints + 7 left-arm joints with a null-space posture
  term (option A). The right arm, head and wheels stay at the asset's defaults.
- **Action interface: the same 7-D end-effector delta as every other skill** (TCP delta 1 cm / 0.05 rad per 50 Hz
  step, absolute gripper-opening target in Franka-equivalent metres). Chosen over a joint-space (waist + arm deltas)
  interface because (a) the Arbiter, planner cards, scripted fallbacks and branching all assume one skill ABI, and a
  joint-space policy would be robot-specific (11-D here, different on every robot); (b) the IK is one batched torch
  solve per physics substep, small next to PhysX stepping (measured cost reported in the pilot); (c) the waist+arm
  IK reached 29/36 counter-level and 36/36 cells 15 cm above the counter on box 1 where arm-only IK reached 0-8/49.
  Cost of the choice: the policy cannot exploit null-space motion; recorded as an open question.

## PPO teacher -> DAgger student (code: `cove/skills/rl/train.py`, `ppo.py`, `distill.py`)
Identical for every skill:
| item | value |
|---|---|
| parallel envs | 512 (GPU is shared on box 1; was 2048 in configs/skills.yaml) |
| rollout steps | 32 |
| teacher PPO iterations | 600 (= 9.8 M env steps per skill) |
| student DAgger iterations | 150 |
| PPO | `PPOConfig` defaults: 5 epochs, 4 minibatches, clip 0.2, gamma 0.99, lambda 0.95, lr 3e-4 (adaptive, KL 0.01), entropy 0.003, MLP 256-256-128 |
| student input | last 8 noisy-perception feature frames (history 8) |
| fallback | reward population only if the first run fails the bar: 6 Ember variants x 200 teacher / 50 student iterations, winner chosen by the verifier predicate (never by reward), finished to the full budget; cap 6 GPU-h per skill; still failing -> flagged for Sonnet / boss diagnosis (no loop) |

## Robustness (same for every skill; train AND eval)
Training-time randomisation:
- object pose: scene layout sampling (`sample_layout`: positions with jitter, full yaw range), fixtures +-2 cm;
- object size: NOT randomised (Isaac Lab can only rescale prims before the simulation starts; per-episode size
  randomisation is not available in this backend; stated as a limitation);
- mass x U(0.7, 1.3), friction U(0.5, 1.2) (backend dynamics randomisation);
- start states wider than nominal: the start bank mixes fresh resets, predecessor-terminal states, interrupted
  chunks and 30 % disturbed states (object pushed, tipped, slipped, ee bumped) as each spec's init sampler requests;
- observation noise: `TorchPerception` with the evaluation perception settings (noise, drifting bias, latency,
  dropped readings, outliers) - the same model the Arbiter stack's noisy-state skills see;
- action delay jitter: per episode, actions delayed by 0, 1 or 2 control steps (uniform) **(new)**.
Training-time perturbations mid-skill **(new)**: each step, with probability 1/150 per env, either a push of the
skill's object (2-5 cm, random horizontal direction, `push` disturbance at magnitude 0.35-0.8) or an end-effector
bump (1-2 cm, `ee_bump` at magnitude 0.35-0.65), chosen 50/50.

## Evaluation and pass bar (fixed)
- Held-out start bank (fresh seeds, never used in training), 256 episodes nominal (no mid-skill perturbation, no
  action delay) and 256 episodes perturbed (the training perturbation process + delay jitter), student policy,
  deterministic actions, noisy perception in both.
- Success = the **Sonnet-written predicate** at the end of the chunk (never the reward).
- **Pass: perturbed success >= 0.60.** Nominal success is reported alongside.
- **Second fixed tier "robust": perturbed >= 0.80 AND nominal >= 0.90**, recorded on each skill card and in the
  ledger (boss, 2026-11-30). Neither threshold changes after the pilot. A skill that fails is reported as
  failed with both rates, not dropped or hand-fixed.
- Each skill card records: measured precondition region (fraction of held-out start states where the precondition
  holds, and the start-case mix), nominal and perturbed success rates, mean duration.

## Implementation status (to be completed before the pilot)
- existing and reused: spec schema + validation, Ember author with bounded retries, Sonnet verifier with
  whitelisted request, PPO/DAgger, perception noise, dynamics randomisation, start bank, fallback populations.
- added (recipe-wide, not per skill): action delay jitter and mid-skill perturbations
  (`cove/skills/rl/env.py: RobustConfig.recipe_env3()`; off by default so env 1 is unchanged).
- to add: scene/robot selection in `train.py` (it hard-codes the env-1 counter), perturbed evaluation pass, card
  annotation.

## Post-pilot change (boss decision 2026-11-30, BEFORE any mass-production authoring is trained)
Stated change, applied uniformly to every skill trained after the pilot; the 3 pilot skills
(hover_aligned_for_grasp, grasp_and_lift, place_at_destination) stay as trained under the ORIGINAL budget
(600 teacher / 150 student iterations) and are marked so on their cards and in the ledger.
- Teacher stops at the first iteration where the 20-iteration rolling teacher success reaches **0.85**, or at
  **450** iterations, whichever comes first (`train.py --early_stop 0.85 --teacher_iters 450`).
- Student: **100** DAgger iterations.
- Evaluation (256 nominal + 256 perturbed held-out episodes, Sonnet predicate) and both tiers (pass: perturbed
  >= 0.60; robust: perturbed >= 0.80 and nominal >= 0.90) are unchanged.
Pilot evidence: rolling-20 teacher success first reached 0.85 at iteration 20 (hover), 302 (grasp), 497 (place;
max 0.874); all three students reached the robust tier (perturbed 1.00 / 0.923 / 1.00) under the original budget.
Cost: alone ~85 GPU-min per skill under the original budget; estimated ~45 with this rule. Throughput: one skill
alone 2764 env-steps/s, three in parallel 3230 combined (1.17x): skills are trained one or two at a time.
Start banks (boss 2026-11-30): scripted privileged prefixes only where no passed RL predecessor exists; otherwise
the bank is built from RL rollouts (plus the disturbed / interrupted mix); the bank source is recorded per skill.

## Correction to the evaluation (boss decision 2026-11-30, after the seam check; uniform for every skill)
The pilot's perturbed evaluation could leave short skills unperturbed (perturbations only at 1/150 per step) and
counted a predicate that was true for one step. Corrected evaluation (`RobustConfig.eval_nominal_env3()` /
`eval_perturbed_env3()`, `train.py` eval and `--rescore`):
- every PERTURBED eval episode receives at least one perturbation while the skill is active: one is scheduled at a
  random step in [3, min(timeout, 50 x duration_s[1])) on top of the 1/150 process (never during the settle window);
  an episode that reaches its end state before any perturbation is perturbed at that moment and must re-achieve it
  (added after the first re-score showed 0 perturbations in some episodes: mean 0.12-0.28, minimum 0);
  the eval reports perturbations per episode (mean, total, minimum);
- a push that releases a held object is a perturbation the skill may legitimately fail; episodes that fail after a
  perturbation hit while the skill's object was held are reported separately as `fail_released`;
- success (nominal AND perturbed) counts only if the success predicate still holds after a 25-step idle settle window
  (no motion, gripper opening held) - the same 25 idle steps the task scoring uses.
Thresholds unchanged (pass: perturbed >= 0.60; robust: perturbed >= 0.80 and nominal >= 0.90). The pilot's original
perturbed numbers and tiers (eval.json) are SUPERSEDED by the re-scored eval_v2.json and marked so in the ledger.

## Training settle window (boss decision 2026-12-01, before any further training; uniform)
Evidence (re-scored pilot students, eval_v2 with a 25-step idle settle window): nominal success fell from
1.00 / 0.966 / 1.00 to 0.444 / 0.737 / 0.548 (hover / grasp / place) - the policies had learned to touch the
predicate boundary because training ended the episode at the first step the predicate held.
Change, identical in training and evaluation (`RobustConfig.recipe_env3()` / `eval_*_env3()`, `SkillRLEnv._settle_logic`):
- when the success predicate first holds, a 25-step window starts; the episode succeeds (success bonus paid,
  episode terminated) only if the predicate still holds at the end of the window; otherwise it ends as a failure;
- **what acts during the window: the skill's own policy keeps acting.** This matches the Arbiter loop, where a
  finished skill keeps running until the Switcher selects another one (`switching.done_keeps_current = true` in every
  env-1 round-two and env-3 evaluation); there is no separate hold controller between skills. The eval_v2 numbers
  above used an idle hold instead and are superseded for all skills trained after this change;
- the window may run past the skill's timeout by at most 25 steps; episodes that fail or time out before any
  perturbation count as failures (they are in the denominators; that is why grasp's minimum perturbation count was 0).

## Task change (boss decision 2026-12-01)
bottle_to_shelf -> **jar_to_shelf** (squat jar 6 cm x 8 cm, same shelf). Evidence: RL seam chain, nominal, 64 episodes,
camera on the shelf: 2 bottles stayed on the shelf, 33 fell to the floor, 29 lay tipped on the counter after release.
The bottle is removed from the scene (no other task used it). Policies trained before the change observe the old
object set and are not reused.

## Pipeline PREFLIGHT (boss decision 2026-12-01; a pipeline check, not a recipe change; never edits a spec)
Before any spec trains (`train.py --preflight`, run by `scripts/envs/skill_pipeline.py`): 64 envs, start states built
exactly as for training (same start-bank rules, substitutions and RL predecessors), no learning:
(i) fraction of start states where the success predicate or a failure predicate already holds at step 0;
(ii) fraction hitting a failure predicate within 10 steps under zero action;
(iii) for the closest scripted sequence (by skill-name keyword, `train.py: SCRIPTED_EQUIV`), the fraction of start
states from which it satisfies the Sonnet success predicate through the 25-step settle window;
(iv) all predecessors / template params resolve and a start bank can be built.
Fails if (i) >= 0.5 for success or for failure, (ii) >= 0.5, (iii) == 0 where a scripted sequence exists, or (iv).
A spec that fails preflight is not trained; the factual preflight output goes back to Ember as the failure summary
(its single re-author); a re-authored spec that fails preflight is recorded failed-at-preflight.

## drive_to_station: NOT ATTEMPTED (user decision 2026-12-01: option (c), drop for now)
Requested: drive the Galbot base from 0.5-1.5 m away to the pinned station pose. Asset facts (robot_probe, box 1):
the Galbot One Charlie USD has 23 joints (leg_joint1-4, head 2, left arm 7, left gripper 2, right arm 7, right
suction 1), **no actuated wheel / chassis joints**, and its articulation root is **fixed in the USD** (fixed_base
True without fix_root_link). Only a kinematic planar base (teleporting the fixed root from a velocity command) would
be possible; SimState and the predicate DSL carry no base pose. Estimated 3-4 h of work; not built, not trained.

## Dead end + fix: ambiguous near() in the verifier reference (boss ruling 2026-12-02)
The verifier DSL reference (unchanged since Phase 0) described `near(a,b,d)` as "centre distance < d" without saying
it is the 3-D centre-to-centre distance, and the verifier request gave scene objects without sizes or positions.
Verifiers (Sonnet, then Ember) combined `near(obj,dest,0.03)` with `on/in/above/lifted` on the same pair, which is
geometrically impossible (e.g. a jar resting on the shelf has centres >= 0.035 m apart). `scripts/envs/near_audit.py`
found 7 specs whose recorded failure is fully explained by such a term (lower_held_onto_dest,
recover_tipped_and_place_on_high_dest, recenter_held_obj_over_dest_after_ee_bump, carry_high_above_dest,
pick_and_place_on_high_dest, lift_clear_of_placed_obj, retreat_up_after_release_r1) and partial cases. Pipeline
defect, same class as the preflight-keyword bug: affected specs were never fairly tested, so re-verifying them does not
use their one re-author.
Fix (existing predicates untouched, old predicates/results kept as superseded):
- reference: near(a,b,d) = 3-D centre-to-centre distance INCLUDING the vertical gap; new term near_xy(a,b,d) =
  horizontal centre distance (cove/core/predicates.py, unit-tested in tests/test_predicates.py);
- the verifier request now carries each scene object's half extents and resting top height above the counter (still
  no reward / start-state / termination text);
- preflight check (0), static, before the simulator starts (cove/skills/static_check.py, train.py --preflight): a
  predicate whose near() term is impossible for any init binding fails with the numbers; marginal (< 1 cm slack) is
  reported, not failed;
- the 7 original specs are re-verified by Ember as <skill>_v2pred (fresh description-only context, corrected
  reference), signed off by the boss before any sim preflight or training.

## Dead end + fix: wrong scripted reference in preflight check (iii) (boss ruling 2026-12-02)
Check (iii) picks the scripted reference by skill-name keyword. For three cards the reference cannot reach the card's
end state whatever the predicate: "lower_held" -> place_in RELEASES the object while lower_held_onto_dest ends "still
held"; pick_and_place / recover_tipped_and_place -> [..., place_in] has no retreat while the cards require the hand
clear above the placed object. Preflight defect, same class as the keyword-mapping bug: the three _v2pred specs get a
corrected reference and one more preflight, predicates exactly as signed off.
Fix: train.py --preflight_ref (explicit reference, recorded in preflight.json with the keyword default); fine
primitives such as lower_into (lower without letting go) are usable as references; skills missing from the library
are now reported (iii_skipped_unknown_skills) instead of silently skipped; preflight.json reports the truth of every
top-level predicate term at the end of the reference (fraction over start states + the first start state) so the
cause of a (iii) failure is checked, not assumed. References used: lower_held_onto_dest_v2pred -> [lower_into];
pick_and_place_on_high_dest_v2pred and recover_tipped_and_place_on_high_dest_v2pred -> keyword sequence + a scripted
retreat (retreat_and_hold and back_off both tried; the one that reaches the card's clearance is kept).

## Secondary eval variant eval_v3_noslip (boss 2026-12-02; NOT the official score)
Code reading showed that a "push" on a HELD object is a scripted release: isaac.py disturb() starts a slip
(object friction 0.05, fingers forced 1.2 cm open for ~10 steps) on top of the kinematic displacement, and an EE bump
on a held object starts the same slip with probability 0.4 x magnitude. Official tiers and eval_v2 stay untouched until
the user rules. Variant (defined before any result): same 256 episodes per condition, >= 1 perturbation per perturbed
episode, same settle window, magnitudes, perception noise and action delay as eval_v2; fresh seeds (bank 40000+seed,
envs seed+11/+12), the same for every skill; only change: no scripted slip - a push drawn while the skill's object is
held is replaced by an EE bump (magnitude from the bump range), EE bumps never start the slip, pushes on a non-held
object are unchanged. RobustConfig.noslip / eval_perturbed_noslip(), backend flag no_bump_slip (default False),
train.py --rescore --eval_variant noslip; writes eval_v3_noslip.json + episodes_v3_noslip.json (with counts of each
perturbation type), never eval.json / eval_v2.json. New training runs write it alongside the official eval; ledger
outcomes, the stop counter and the recipe are unchanged.
