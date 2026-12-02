from __future__ import annotations

import numpy as np
import pytest

from cove.core.geometry import quat_from_axis_angle
from cove.core.predicates import (PredicateError, check, check_batch, compile_predicate, format_template,
                                  object_names, parse, task_progress, validate)
from cove.core.types import ObjectInfo, SceneInfo, SimState

SCENE = SceneInfo("toy", (
    ObjectInfo("bin_0", "bin", (0.2, 0.2, 0.1), static=True, graspable=False, container=True),
    ObjectInfo("plate_0", "plate", (0.16, 0.16, 0.02), static=True, graspable=False, container=True),
    ObjectInfo("a", "block", (0.05, 0.05, 0.05)),
    ObjectInfo("b", "block", (0.05, 0.05, 0.05)),
    ObjectInfo("mug", "mug", (0.07, 0.07, 0.10)),
), (0.2, -0.5, 0.0), (0.9, 0.5, 0.5), 0.0)


def make_state(B=1, **over) -> SimState:
    M = len(SCENE.objects)
    pos = np.zeros((B, M, 3))
    pos[:, 0] = (0.6, -0.3, 0.05)  # bin
    pos[:, 1] = (0.4, 0.3, 0.01)  # plate
    pos[:, 2] = (0.5, 0.0, 0.025)  # a on table
    pos[:, 3] = (0.5, 0.1, 0.025)  # b on table
    pos[:, 4] = (0.4, 0.3, 0.07)  # mug on plate
    st = SimState(ee_pos=np.tile([0.5, 0.0, 0.3], (B, 1)), ee_quat=np.tile([0, 1.0, 0, 0], (B, 1)),
                  gripper_width=np.full(B, 0.08), joint_pos=np.zeros((B, 9)), obj_pos=pos,
                  obj_quat=np.tile([1.0, 0, 0, 0], (B, M, 1)), obj_lin_vel=np.zeros((B, M, 3)),
                  obj_ang_vel=np.zeros((B, M, 3)), step=np.zeros(B, dtype=int))
    for k, v in over.items():
        setattr(st, k, v)
    return st


def test_parse_precedence_and_errors():
    ast = parse("holding(a) | on(a,b) & ~upright(mug)")
    assert ast[0] == "or" and ast[2][0] == "and" and ast[2][2][0] == "not"
    assert parse("(true)") == ("const", True)
    for bad in ["holding(a", "holding(a,b)", "foo(a)", "near(a,b)", "near(a,b,c)", "on(a,0.1)",
                "holding(a) &", "holding(a) b", "import os", "__import__('os')", "holding(a); x"]:
        with pytest.raises(PredicateError):
            parse(bad)


def test_basic_predicates():
    st = make_state()
    T = lambda e: check(e, st, SCENE)  # noqa: E731
    assert T("on(mug,plate_0)") and T("in(mug,plate_0)") and not T("on(a,b)")
    assert T("upright(mug) & ~tipped(mug)") and T("open_gripper()") and not T("holding(any)")
    assert T("near(a,b,0.11)") and not T("near(a,b,0.09)")
    assert T("above(ee,a,0.2)") and not T("above(ee,a,0.3)") and not T("above(ee,b,0.0)")
    assert T("present(a) & true") and not T("false | ~present(bin_0)")
    assert T("near(ee, a, 0.3)")  # whitespace allowed


def test_stack_in_container_and_tipped():
    st = make_state()
    st.obj_pos[0, 2] = (0.5, 0.1, 0.075)  # a on b
    st.obj_pos[0, 4] = (0.6, -0.3, 0.06)  # mug in bin (on 1 cm floor)
    assert check("on(a,b) & ~on(b,a) & in(mug,bin_0) & ~in(a,bin_0)", st, SCENE)
    st.obj_quat[0, 4] = quat_from_axis_angle(np.array([1.0, 0, 0]), np.pi / 2)
    assert check("tipped(mug) & ~upright(mug)", st, SCENE)
    st.obj_pos[0, 4] = (0.5, 0.0, -1.0)  # parked => absent
    assert check("~present(mug) & ~in(mug,bin_0)", st, SCENE)


def test_holding():
    st = make_state(B=3)
    st.ee_pos[:] = (0.5, 0.0, 0.025)  # TCP at block a's centre
    st.gripper_width[:] = (0.05, 0.08, 0.0)  # closed on it / open / fully closed (missed)
    assert check_batch("holding(a)", st, SCENE).tolist() == [True, False, False]
    assert check_batch("holding(any)", st, SCENE).tolist() == [True, False, False]
    assert check_batch("~holding(b) & ~holding(mug)", st, SCENE).all()
    st.ee_pos[0] = (0.5, 0.0, 0.2)  # fingers closed at 5 cm, but far above the block
    assert not check("holding(a)", st, SCENE, env_id=0)


def test_batched_and_compiled():
    st = make_state(B=4)
    st.obj_pos[1:3, 2] = (0.5, 0.1, 0.075)
    f = compile_predicate("on(a,b)")
    assert f(st, SCENE).tolist() == [False, True, True, False]
    assert check_batch("on(a,b)", st, SCENE).dtype == bool


def test_task_progress():
    st = make_state(B=2)
    st.obj_pos[1, 2] = (0.5, 0.1, 0.075)
    prog = task_progress(st, ["on(a,b)", "on(mug,plate_0)", "holding(a)", "in(a,bin_0)"], SCENE)
    np.testing.assert_allclose(prog, [0.25, 0.5])
    assert task_progress(st, [], SCENE).tolist() == [0.0, 0.0]


def test_template_and_validation():
    tpl = "near(ee,{obj},{d}) & ~holding(any) & in({obj},{dest})"
    s = format_template(tpl, {"obj": "a", "d": 0.15, "dest": "bin_0"})
    assert s == "near(ee,a,0.15) & ~holding(any) & in(a,bin_0)"
    assert object_names(s) == {"a", "bin_0"}
    validate(s, SCENE)
    with pytest.raises(KeyError):
        format_template(tpl, {"obj": "a"})
    with pytest.raises(PredicateError):
        validate("holding(cup_9)", SCENE)
    with pytest.raises(PredicateError):
        check("holding(cup_9)", make_state(), SCENE)


def test_near_xy_horizontal_only():  # added 2026-12-02 (near() audit): near stays 3-D, near_xy ignores height
    st = make_state()
    st.obj_pos[0, 2] = (0.5, 0.1, 0.075)  # a stacked on b: centres 5 cm apart vertically, 0 horizontally
    T = lambda e: check(e, st, SCENE)  # noqa: E731
    assert T("on(a,b)") and T("near_xy(a,b,0.01)") and not T("near(a,b,0.04)") and T("near(a,b,0.06)")
    assert T("near_xy(ee,a,0.2)") and not T("near_xy(ee,b,0.05)")  # ee at (0.5,0,0.3); b at (0.5,0.1)
    with pytest.raises(PredicateError):
        parse("near_xy(a,b)")


def test_static_check_near_satisfiability():
    from cove.skills.static_check import Geo, check_binding

    geo = {"cup": Geo((0.06, 0.06, 0.09), (0.5, 0.0, 0.045), False, False),
           "shelf": Geo((0.14, 0.3, 0.02), (0.8, 0.2, 0.25), True, False),
           "sink": Geo((0.22, 0.26, 0.12), (0.6, -0.3, 0.06), True, True)}
    v, slack, _ = check_binding("on(cup,shelf) & near(cup,shelf,0.03)", geo, 0.0)
    assert v == "UNSAT" and slack < 0  # 0.045 + 0.01 - 0.015 = 0.04 >= 0.03
    assert check_binding("on(cup,shelf) & near_xy(cup,shelf,0.03)", geo, 0.0) is None  # no near() term
    assert check_binding("(on(cup,sink) | in(cup,sink)) & near(cup,sink,0.03)", geo, 0.0)[0] == "SAT"  # in-branch
    assert check_binding("above(ee,cup,0.03) & near(ee,cup,0.05)", geo, 0.0)[0] == "UNSAT"  # 0.02+0.045+0.03
    assert check_binding("holding(cup) & lifted(cup,0.15) & near(cup,shelf,0.05)", geo, 0.0)[0] == "SAT"
