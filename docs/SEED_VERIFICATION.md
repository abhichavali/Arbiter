# Independent re-check of the hand-written seed skills

Run 2026-11-27, MockSim, Sonnet 5.5 as verifier (writes `success` from the card and params
alone), compared with the seed `done_when` on scripted rollout states. Raw output:
`docs/data/verify_seeds_mock_2026-11-27.json`. Cost about $0.22. MockSim agreement checks the
predicate logic only; the Isaac run is still to do. Nothing was replaced automatically.

Result over 34 seed skills (3 levels): 16 agree, 11 disagree, 7 verifier attempts rejected by
validation.

## Boss adjudication
| Skill (level) | Seed | Verifier | Reading |
|---|---|---|---|
| pick (coarse), regrasp (mid) | lifted 0.08 / 0.05 | lifted 0.02 / 0.03 | Threshold only; the seed is the stricter one. Keep seed. |
| reach_above (mid) | above + open + not holding | same + near 0.25 | Agreement 0.99. Keep seed. |
| retreat_and_hold (all) | `lifted(ee,0.18)` | `lifted(ee,0.15) & ~holding(any)` | Real ambiguity in the card: the seed deliberately keeps a held object while retreating; the card does not say so. Fix the card text at the next library version. Keep seed predicate. |
| lift (mid) | `holding & lifted(obj,0.08)` | `holding & lifted(obj,{height})` | Seed ignores its own `height` param in the check (done at 8 cm whatever height is asked). Seed is the more lenient one here. Align predicate and param at the next library version. |
| clear_to (coarse) | every object in dest or absent, not holding | every object in dest | Verifier did not know objects can be absent. Keep seed. |
| descend_to, lower_into (fine) | tight distance / on-or-in | looser distance, still holding | Different reading of where the primitive ends. Keep seed. |
| re_pick, lower_onto | - | adds `holding` / `upright` terms that never hold at the end states | Verifier over-constrained. Keep seed. |
| raise_to | `lifted(ee,{height})` | arithmetic on params, which the DSL does not have | DSL limit. Keep seed. |
| move_toward, nudge_x/y/z, yaw_nudge (fine) | `false` or a bare position check | `true`, `~tipped(any)`, or a holding check | **Finding for the abstraction experiment:** neither the seed author nor an independent verifier can write a meaningful postcondition for raw movements. These skills end by timeout, not by a checkable effect. |

## What this does and does not show
- No case where the seed check is self-serving in a way that would inflate success for the
  kill test's mid-level skills, except `lift`'s fixed 8 cm threshold, which is lenient relative
  to its card. `lift` success feeds branching labels, so this is noted as a limitation.
- The seed skills remain "hand-written, same author" in provenance. This check is a review, not
  a replacement of that provenance.
