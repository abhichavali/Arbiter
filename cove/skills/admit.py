"""Skill admission test (co-evolution loop step 4).

A candidate ``(card, factory)`` is admitted into a ``SkillLibrary`` only if

1. **success under randomization**: from a shared set of start snapshots (each restored
   into ``rollouts_per_start`` envs; the backend's own per-env dynamics randomization is
   part of the snapshot) the card's grounded ``done_when`` is reached in at least
   ``min_success`` of the rollouts whose precondition held (and the precondition held on
   at least ``min_precondition`` of the starts, otherwise the skill is untestable);
2. **distinguishability**: its effect distribution differs from every admitted skill's
   (best grounding) by at least ``delta`` - paired by start state, energy distance between
   effect vectors (object/hand displacement, final gripper width, uprightness change);
3. **independent verification**: a ``Verifier`` whose ``author`` differs from the skill's
   author receives the card and per-rollout ``OutcomeSummary`` records (start/final
   privileged state, steps, the author's own success flag) and returns its own
   success judgement. The verifier's success rate must clear ``min_success`` and agree with
   the author's done_when on at least ``verifier_min_agreement`` of the rollouts (a vacuous
   or wrong done_when therefore fails admission).

Everything here uses privileged state for *labeling/evaluation*; skills themselves see
whatever their ``privileged`` flag says.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol, Sequence, runtime_checkable

import numpy as np

from cove.core.geometry import up_alignment
from cove.core.predicates import check_batch, format_template
from cove.core.types import SceneInfo, SimBackend, SimState, Skill, SkillCard, Snapshot
from cove.skills.library import SkillLibrary
from cove.skills.runner import run_skill

EFFECT_POS_SCALE = 0.05  # m -> effect units (5 cm = 1)


@dataclass
class AdmissionConfig:
    min_success: float = 0.8
    min_precondition: float = 0.5
    delta: float = 0.5  # in effect units (see EFFECT_POS_SCALE); tune on the remote with real skills
    rollouts_per_start: int = 1
    verifier_min_agreement: float = 0.9
    max_groundings: int = 6  # per admitted skill when matching params
    skip_distance_to: tuple[str, ...] = ("escalate_replan",)


@dataclass
class OutcomeSummary:
    """What a verifier sees about one rollout. No access to the skill's code or internals."""

    start_index: int
    params: dict[str, Any]
    start: SimState  # B = 1, privileged
    final: SimState  # B = 1, privileged
    steps: int
    terminated_reason: str
    author_success: bool  # the card's own done_when


@dataclass
class VerifierReport:
    verifier: str
    success: np.ndarray  # (n,) verifier's own judgement per rollout
    passed: bool = True
    notes: str = ""


@runtime_checkable
class Verifier(Protocol):
    """Independent check of a candidate skill. ``author`` must differ from the skill's author."""

    name: str
    author: str

    def verify(self, card: SkillCard, scene: SceneInfo, outcomes: Sequence[OutcomeSummary]) -> VerifierReport: ...


class PredicateVerifier:
    """Verifier from a table ``skill name -> predicate template over (start, final)``.

    A template is evaluated on the final state; the special forms ``rose({obj},dz)`` /
    ``moved({obj},d)`` compare final vs start positions (computed here, not in the DSL).
    The table must be written by someone other than the skill author (e.g. another agent
    from the card text alone); this class only executes it.
    """

    def __init__(self, checks: dict[str, str], author: str, name: str = "predicate_verifier"):
        self.checks, self.author, self.name = dict(checks), author, name

    def verify(self, card: SkillCard, scene: SceneInfo, outcomes: Sequence[OutcomeSummary]) -> VerifierReport:
        if card.name not in self.checks:
            return VerifierReport(self.name, np.zeros(len(outcomes), bool), False, f"no check for {card.name}")
        out = np.zeros(len(outcomes), bool)
        for k, o in enumerate(outcomes):
            out[k] = _eval_check(self.checks[card.name], o, scene)
        return VerifierReport(self.name, out, True)


def _eval_check(template: str, o: OutcomeSummary, scene: SceneInfo) -> bool:
    ok = True
    parts = [p.strip() for p in template.split("&&")]
    for p in parts:
        expr = format_template(p, o.params)
        if expr.startswith("rose(") or expr.startswith("moved("):
            name, arg = expr[expr.index("(") + 1:-1].split(",")
            j = scene.index(name.strip())
            d = o.final.obj_pos[0, j] - o.start.obj_pos[0, j]
            val = d[2] if expr.startswith("rose(") else np.linalg.norm(d[:2])
            ok &= bool(val >= float(arg))
        else:
            ok &= bool(check_batch(expr, o.final, scene)[0])
    return ok


@dataclass
class AdmissionReport:
    skill: str
    admitted: bool
    reasons: list[str]
    precondition_rate: float
    success_rate: float
    distances: dict[str, float] = field(default_factory=dict)  # admitted skill -> min distance over groundings
    nearest: str | None = None
    min_distance: float = float("inf")
    verifier: VerifierReport | None = None
    verifier_success_rate: float = float("nan")
    verifier_agreement: float = float("nan")


# ------------------------------------------------------------------ rollouts
@dataclass
class _Rollouts:
    start_idx: np.ndarray  # (n,)
    pre: np.ndarray  # (n,) precondition held at start
    success: np.ndarray
    steps: np.ndarray
    reasons: list[str]
    start: SimState
    final: SimState


def _rollout(sim: SimBackend, skill: Skill, starts: Sequence[Snapshot], params: dict[str, Any], reps: int,
             perception_factory: Callable[[SimBackend], Any] | None) -> _Rollouts:
    B = sim.num_envs
    jobs = [(s, r) for s in range(len(starts)) for r in range(reps)]
    scene = sim.scene_info()
    pre_t = format_template(skill.card.precondition, params)
    parts: list[tuple] = []
    for c0 in range(0, len(jobs), B):
        chunk = jobs[c0:c0 + B]
        ids = list(range(len(chunk)))
        for e, (s, _) in zip(ids, chunk):
            sim.restore(starts[s], [e])
        st0 = sim.state().select(ids)
        pre = check_batch(pre_t, st0, scene)
        per = None if skill.privileged else (perception_factory(sim) if perception_factory else _default_perception(sim))
        r = run_skill(sim, skill, ids, params, perception=per)
        parts.append((np.array([s for s, _ in chunk]), pre, r.success, r.steps, r.terminated_reason, st0,
                      sim.state().select(ids)))

    def cat_state(xs: list[SimState]) -> SimState:
        return SimState(**{k: np.concatenate([getattr(x, k) for x in xs]) for k in SimState.__dataclass_fields__})

    return _Rollouts(np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts]),
                     np.concatenate([p[2] for p in parts]), np.concatenate([p[3] for p in parts]),
                     sum((p[4] for p in parts), []), cat_state([p[5] for p in parts]), cat_state([p[6] for p in parts]))


def _default_perception(sim: SimBackend):
    from cove.envs.perception import PerceptionModel
    return PerceptionModel(sim.num_envs, len(sim.scene_info().objects), seeds=range(sim.num_envs))


def effect_vectors(start: SimState, final: SimState, scene: SceneInfo) -> np.ndarray:
    """(n, D) effect features: movable-object and hand displacement (5 cm units), final gripper
    width (fraction of 8 cm), change in object uprightness."""
    mov = [j for j, o in enumerate(scene.objects) if not o.static]
    dobj = (final.obj_pos[:, mov] - start.obj_pos[:, mov]).reshape(len(start.ee_pos), -1) / EFFECT_POS_SCALE
    dee = (final.ee_pos - start.ee_pos) / EFFECT_POS_SCALE
    w = final.gripper_width[:, None] / 0.08
    dup = up_alignment(final.obj_quat[:, mov]) - up_alignment(start.obj_quat[:, mov])
    return np.concatenate([dobj, dee, w, dup], axis=1)


def paired_energy_distance(ex: np.ndarray, sx: np.ndarray, ey: np.ndarray, sy: np.ndarray) -> float:
    """Mean over shared starts of the energy distance between the two skills' effect samples."""
    ds = []
    for s in np.intersect1d(sx, sy):
        X, Y = ex[sx == s], ey[sy == s]
        xy = np.linalg.norm(X[:, None] - Y[None], axis=-1).mean()
        xx = np.linalg.norm(X[:, None] - X[None], axis=-1).mean()
        yy = np.linalg.norm(Y[:, None] - Y[None], axis=-1).mean()
        ds.append(max(xy - 0.5 * xx - 0.5 * yy, 0.0))
    return float(np.mean(ds)) if ds else float("inf")


def groundings(card: SkillCard, params: dict[str, Any], scene: SceneInfo, limit: int) -> list[dict[str, Any]]:
    """Ground ``card``'s params from a candidate's param values: object slots draw from the
    candidate's object values first (by name, then any), then from same-kind scene objects."""
    objs = [v for v in params.values() if isinstance(v, str) and v in scene.names]
    slots = [p for p in card.params if p.type == "object"]
    pools = []
    for p in slots:
        pool = [params[p.name]] if p.name in params and params[p.name] in scene.names else []
        pool += [o for o in objs if o not in pool]
        want_container = p.name in ("dest", "container", "target") or "container" in p.doc
        pool += [o.name for o in scene.objects if o.name not in pool and (o.container if want_container else
                                                                            (o.graspable and not o.static))]
        pools.append(pool[:4])
    out = []
    for combo in itertools.product(*pools):
        if len(set(combo)) != len(combo):
            continue
        g = {p.name: v for p, v in zip(slots, combo)}
        for p in card.params:
            if p.type != "object" and p.name in params:
                g[p.name] = params[p.name]
        out.append(g)
        if len(out) >= limit:
            break
    return out or [{}]


# ------------------------------------------------------------------ admission
def admission_test(library: SkillLibrary, card: SkillCard, factory: Callable[[], Skill], sim: SimBackend,
                   starts: Sequence[Snapshot], params: dict[str, Any], verifier: Verifier, author: str,
                   cfg: AdmissionConfig | None = None, commit: bool = True,
                   perception_factory: Callable[[SimBackend], Any] | None = None,
                   reference_params: dict[str, list[dict[str, Any]]] | None = None,
                   spec: Any = None) -> AdmissionReport:
    """Run the three admission checks; if all pass and ``commit``, ``library.admit(card, factory)``.

    ``spec`` (``cove.skills.spec.SkillSpec``, optional): admission is REFUSED (no rollouts) unless the spec's
    success predicate was written by an independent verifier (``spec.success_independent()``: provenance role
    "verifier" and a writer identity different from every author field's writer) and ``card`` is
    ``spec.to_card()``. On commit the spec is stored with the card (``library.admit_spec``).

    ``reference_params`` optionally fixes the groundings used for an admitted skill
    (skill name -> list of param dicts) instead of the automatic ``groundings``.
    """
    cfg = cfg or AdmissionConfig()
    scene = sim.scene_info()
    reasons: list[str] = []
    if verifier.author == author:
        raise ValueError(f"verifier {verifier.name!r} has the same author as the skill ({author!r})")
    if spec is not None:
        bad = list(spec.provenance_issues())
        if spec.to_card() != card:
            bad.append("card is not spec.to_card()")
        if bad:
            return AdmissionReport(card.name, False, [f"refused (provenance): {b}" for b in bad], 0.0, 0.0)

    cand = _rollout(sim, factory(), starts, params, cfg.rollouts_per_start, perception_factory)
    pre_rate = float(cand.pre.mean())
    succ = float(cand.success[cand.pre].mean()) if cand.pre.any() else 0.0
    if pre_rate < cfg.min_precondition:
        reasons.append(f"precondition held on {pre_rate:.2f} < {cfg.min_precondition} of starts (untestable)")
    if succ < cfg.min_success:
        reasons.append(f"success {succ:.2f} < {cfg.min_success}")

    # distinguishability
    ec = effect_vectors(cand.start, cand.final, scene)
    dists: dict[str, float] = {}
    for other in library.cards():
        if other.name == card.name or other.name in cfg.skip_distance_to:
            continue
        gs = (reference_params or {}).get(other.name) or groundings(other, params, scene, cfg.max_groundings)
        best = float("inf")
        for g in gs:
            ro = _rollout(sim, library.make(other.name), starts, g, cfg.rollouts_per_start, perception_factory)
            eo = effect_vectors(ro.start, ro.final, scene)
            best = min(best, paired_energy_distance(ec, cand.start_idx, eo, ro.start_idx))
        dists[other.name] = best
    nearest = min(dists, key=dists.get) if dists else None
    dmin = dists[nearest] if nearest else float("inf")
    if dmin < cfg.delta:
        reasons.append(f"not distinguishable from {nearest!r}: distance {dmin:.3f} < delta {cfg.delta}")

    # independent verification
    outcomes = [OutcomeSummary(int(cand.start_idx[k]), dict(params), cand.start.select([k]), cand.final.select([k]),
                               int(cand.steps[k]), cand.reasons[k], bool(cand.success[k]))
                for k in range(len(cand.success)) if cand.pre[k]]
    vr = verifier.verify(card, scene, outcomes)
    v_rate = float(vr.success.mean()) if len(outcomes) else 0.0
    agree = float((vr.success == np.array([o.author_success for o in outcomes])).mean()) if outcomes else 0.0
    if not vr.passed:
        reasons.append(f"verifier {vr.name if hasattr(vr, 'name') else verifier.name} failed: {vr.notes}")
    if v_rate < cfg.min_success:
        reasons.append(f"verifier success {v_rate:.2f} < {cfg.min_success}")
    if agree < cfg.verifier_min_agreement:
        reasons.append(f"verifier agrees with done_when on {agree:.2f} < {cfg.verifier_min_agreement}")

    ok = not reasons
    if ok and commit:
        if spec is not None:
            library.admit_spec(spec, factory)
        else:
            library.admit(card, factory)
    return AdmissionReport(card.name, ok, reasons, pre_rate, succ, dists, nearest, dmin, vr, v_rate, agree)


def snapshot_starts(sim: SimBackend, seeds: Sequence[int],
                    prepare: Callable[[SimBackend, list[int]], None] | None = None) -> list[Snapshot]:
    """Shared start states: reset envs with ``seeds`` (randomized starts + dynamics), optionally
    drive them with ``prepare(sim, env_ids)``, and snapshot each."""
    out: list[Snapshot] = []
    B = sim.num_envs
    seeds = list(seeds)
    for c0 in range(0, len(seeds), B):
        chunk = seeds[c0:c0 + B]
        ids = list(range(len(chunk)))
        sim.reset(chunk, env_ids=ids)
        if prepare is not None:
            prepare(sim, ids)
        out += [sim.snapshot(e) for e in ids]
    return out
