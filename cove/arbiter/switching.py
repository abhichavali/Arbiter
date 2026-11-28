"""Switching rule: ArbiterOutput -> Decision, with hysteresis and default "continue".

Priority each tick (first match wins):

1. ``goal_reached >= goal_threshold`` for ``goal_patience`` ticks  -> ``done``.
2. ``no_option >= no_option_threshold`` for ``no_option_patience`` ticks -> ``escalate``.
   The CALLER then runs ``retreat_and_hold`` (SAFE_SKILL) and requests an early
   planner refresh (``Decision.reason`` says so).
3. Nothing running (or the running option vanished from a refreshed option set)
   -> ``interrupt`` to the argmax option (a start, not a flap).
4. The argmax option is ``escalate_replan`` and beats the current by the margin
   (same streak rule as 6) -> ``escalate``.
5. ``on_track < on_track_threshold`` for ``off_track_patience`` ticks -> ``interrupt``
   to the best alternative (fast events: slips/tips). If no alternative reaches
   ``min_alt_q`` -> ``escalate``.
6. Best alternative beats the current option by ``margin`` for ``patience``
   consecutive ticks, and the current option has run >= ``min_dwell`` ticks
   -> ``interrupt``.
7. Otherwise ``continue``.

Pure function :func:`switch_step` (state in, state out) plus a thin stateful
:class:`Switcher`. Streaks count *consecutive* ticks, so independent noise must
persist to cause a switch -> no flapping.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Iterable

import numpy as np

from cove.core.types import ESCALATE_SKILL, SAFE_SKILL, ArbiterOutput, Decision, Option


@dataclass(frozen=True)
class SwitchConfig:
    margin: float = 0.15  # q_alt - q_cur needed to count a tick toward a switch
    patience: int = 3  # m consecutive ticks (~0.36 s at 8.3 Hz)
    min_dwell: int = 2  # ticks after a switch before a margin-based switch is allowed
    on_track_threshold: float = 0.25
    off_track_patience: int = 2
    goal_threshold: float = 0.8
    goal_patience: int = 2
    no_option_threshold: float = 0.7
    no_option_patience: int = 2
    min_alt_q: float = 0.2  # below this, "off track" escalates instead of switching
    # False: escalate_replan never wins by argmax (start / margin); escalation only via the no_option rule or
    # off-track-without-alternative. (Isaac kill test v1: 606 of 800 escalations were "start; best option is
    # escalate_replan" loops.)
    escalate_on_argmax: bool = True
    # True: goal_reached -> "done" only requests a planner refresh; the running chunk and current_id are kept
    # (False = v1: current_id cleared, the next tick re-starts the argmax).
    done_keeps_current: bool = False


@dataclass(frozen=True)
class SwitchState:
    current_id: str | None = None
    dwell: int = 0  # ticks since current started
    beat_streak: int = 0
    off_streak: int = 0
    goal_streak: int = 0
    noopt_streak: int = 0


def _escalate_ids(options: Iterable[Option] | None) -> set[str]:
    return {o.id for o in (options or []) if o.skill == ESCALATE_SKILL or o.kind == "escalate"}


def switch_step(out: ArbiterOutput, state: SwitchState, cfg: SwitchConfig = SwitchConfig(),
                options: Iterable[Option] | None = None) -> tuple[Decision, SwitchState]:
    q = np.asarray(out.q, dtype=float)
    ids = list(out.option_ids)
    esc = _escalate_ids(options)
    goal_s = state.goal_streak + 1 if out.goal_reached >= cfg.goal_threshold else 0
    noopt_s = state.noopt_streak + 1 if out.no_option >= cfg.no_option_threshold else 0
    st = replace(state, goal_streak=goal_s, noopt_streak=noopt_s, dwell=state.dwell + 1)

    def start(new_id: str, reason: str, action: str = "interrupt"):
        return (Decision(action, new_id, reason),
                replace(st, current_id=new_id, dwell=0, beat_streak=0, off_streak=0))

    def escalate(reason: str):
        return (Decision("escalate", None, f"{reason}; caller: run {SAFE_SKILL} and request planner refresh"),
                replace(st, current_id=None, dwell=0, beat_streak=0, off_streak=0))

    if goal_s >= cfg.goal_patience:
        if cfg.done_keeps_current:
            return Decision("done", state.current_id, f"goal_reached={out.goal_reached:.2f} (keep current)"), replace(
                st, goal_streak=0)
        return Decision("done", None, f"goal_reached={out.goal_reached:.2f}"), replace(
            st, current_id=None, dwell=0, beat_streak=0, off_streak=0, goal_streak=0)
    if noopt_s >= cfg.no_option_patience:
        return escalate(f"no_option={out.no_option:.2f} for {noopt_s} ticks")
    if len(ids) == 0:
        return escalate("empty option set")

    if not cfg.escalate_on_argmax and esc and len(esc) < len(ids):
        q = q.copy()
        q[[i for i, x in enumerate(ids) if x in esc]] = -np.inf
    order = np.argsort(-q, kind="stable")
    best = int(order[0])
    if state.current_id is None or state.current_id not in ids:
        why = "start" if state.current_id is None else f"current {state.current_id} not in refreshed option set"
        if ids[best] in esc:
            return escalate(f"{why}; best option is {ESCALATE_SKILL}")
        return start(ids[best], why)

    cur = ids.index(state.current_id)
    alt = next((int(i) for i in order if int(i) != cur), None)
    q_cur = float(q[cur])
    q_alt = float(q[alt]) if alt is not None else -np.inf

    off_s = state.off_streak + 1 if out.on_track < cfg.on_track_threshold else 0
    beat = alt is not None and (q_alt - q_cur) > cfg.margin
    beat_s = state.beat_streak + 1 if beat else 0
    st = replace(st, off_streak=off_s, beat_streak=beat_s)

    if off_s >= cfg.off_track_patience:
        if alt is None or q_alt < cfg.min_alt_q or ids[alt] in esc:
            return escalate(f"off track (on_track={out.on_track:.2f}) and no good alternative")
        return start(ids[alt], f"off track (on_track={out.on_track:.2f}); best alternative q={q_alt:.2f}")

    if beat_s >= cfg.patience and st.dwell >= cfg.min_dwell:
        if ids[alt] in esc:
            return escalate(f"{ESCALATE_SKILL} beats current by {q_alt - q_cur:.2f}")
        return start(ids[alt], f"alternative beats current by {q_alt - q_cur:.2f} for {beat_s} ticks")

    return Decision("continue", state.current_id, ""), st


class Switcher:
    """Stateful wrapper around :func:`switch_step`."""

    def __init__(self, cfg: SwitchConfig = SwitchConfig()):
        self.cfg = cfg
        self.state = SwitchState()

    def reset(self, current_id: str | None = None) -> None:
        self.state = SwitchState(current_id=current_id)

    def step(self, out: ArbiterOutput, options: Iterable[Option] | None = None) -> Decision:
        d, self.state = switch_step(out, self.state, self.cfg, options)
        return d

    def notify_chunk_finished(self) -> None:
        """Caller: the running chunk terminated on its own; next tick picks a new option."""
        self.state = replace(self.state, current_id=None, dwell=0, beat_streak=0, off_streak=0)
