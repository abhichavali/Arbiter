from cove.core.types import ESCALATE_SKILL, SAFE_SKILL, ObjectInfo, SceneInfo
from cove.planner import enumerate_candidates, vocab_from_scene
from cove.planner.candidates import ESCALATE_ID, SAFE_ID, assemble_option_set, mandatory_candidates
from planner_fixtures import SKILLS, VOCAB


def test_deterministic_and_typed_slots():
    a = enumerate_candidates(SKILLS, VOCAB)
    b = enumerate_candidates(list(reversed(SKILLS)), tuple(reversed(VOCAB)))
    assert [c.prompt_line() for c in a.candidates] == [c.prompt_line() for c in b.candidates]
    assert a.candidates[0].id == ESCALATE_ID and a.candidates[0].skill == ESCALATE_SKILL
    assert a.candidates[1].id == SAFE_ID and a.candidates[1].skill == SAFE_SKILL
    ids = [c.id for c in a.candidates]
    assert len(set(ids)) == len(ids)
    places = [c for c in a.candidates if c.skill == "place"]
    # 3 movable objects x 2 containers; never a static object as obj
    assert len(places) == 6
    assert all(p.params["dest"] in ("bin_0", "zone_0") for p in places)
    assert all(p.params["obj"] not in ("bin_0", "zone_0") for p in places)
    grasp_mug = a.by_key[("grasp", "obj=mug_0")]
    assert grasp_mug.done_when == "holding(mug_0)"
    lift = [c for c in a.candidates if c.skill == "lift"][0]
    assert lift.params["height"] == 0.15  # midpoint of bounded float
    assert len([c for c in a.candidates if c.skill == "push"]) == 6  # 3 objs x 2 enum values


def test_cap_keeps_every_skill():
    cs = enumerate_candidates(SKILLS, VOCAB, max_candidates=10)
    assert len(cs) == 10
    assert cs.truncated > 0
    skills = {c.skill for c in cs.candidates}
    assert {"grasp", "place", "lift", "regrasp", "upright", "push", "reach_above"} <= skills


def test_vocab_has_no_privileged_fields():
    scene = SceneInfo("counter", (ObjectInfo("mug_0", "mug", (0.1, 0.1, 0.1)),), (0, 0, 0), (1, 1, 1), 0.0)
    v = vocab_from_scene(scene)
    assert set(v[0].__dataclass_fields__) == {"name", "category", "graspable", "container", "static"}


def test_assemble_always_has_mandatory_and_caps():
    cs = enumerate_candidates(SKILLS, VOCAB)
    chosen = [(c, "progress") for c in cs.candidates[2:] if "progress" in c.kinds]
    os_ = assemble_option_set("g", "s", chosen * 2, mandatory_candidates(SKILLS), max_options=12)
    assert len(os_.options) == 12
    skills = [o.skill for o in os_.options]
    assert skills[-2:] == [SAFE_SKILL, ESCALATE_SKILL]
    assert os_.options[-1].kind == "escalate"
    assert len({o.id for o in os_.options}) == 12
    assert len({(o.skill, str(o.params)) for o in os_.options}) == 12  # deduped
