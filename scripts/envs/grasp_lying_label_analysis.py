"""Label analysis for grasp_lying_obj_and_lift (boss 2026-12-02, VALIDATION, CPU). Object state from snapshots:
tipped = body z > 60 deg from world z; held = TCP within 7 cm of the object centre and gripper width < 7 cm (approx.)."""
import json, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0, "/workspace/cove_envs")
from cove.core.io import load_snapshot
R = Path("/workspace/data/env3_rl_half"); L = R / "labels/v13_k1_proprio2"
OBJ = {"cup_in_sink": "cup_0", "glass_on_rack": "glass_0", "jar_to_shelf": "jar_0", "stack_lunchboxes": "lunchbox_0"}
from cove.envs.scenes import get_scene
NAMES = [o.name for o in get_scene("kitchen").objects]
states = {}
for sp in ["train", "val"]:
    for f in sorted((R / "states" / sp).glob("*.jsonl")):
        for l in f.read_text().splitlines():
            s = json.loads(l); states[s["state_id"]] = s
cache = {}
def ostate(sid):
    sid = sid.split("#")[0]
    if sid in cache: return cache[sid]
    s = states[sid]; P = load_snapshot(R / s["snapshot_path"]).payload
    j = NAMES.index(OBJ[s["meta"]["task"]]); pose = P["obj_root_pose"][j]
    w, x, y, z = pose[3:7]; upz = 1 - 2 * (x * x + y * y)
    d = float(np.linalg.norm(pose[:3] - P["tcp_pos"])); gw = float(P["grip_width"])
    st = "tipped" if upz < 0.5 else ("held" if (d < 0.07 and gw < 0.07) else "upright_not_held")
    cache[sid] = (st, d, gw); return cache[sid]
PLAN = ["hover_aligned_for_grasp", "close_on_obj_from_hover_r1", "lift", "carry_above", "place_at_destination_r1", "place_held_on_shelf_r1", "retreat_empty_gripper_to_safe_height_r1"]
GL = "grasp_lying_obj_and_lift"
for split in ["train", "val"]:
    rows = [json.loads(l) for l in open(L / f"{split}.jsonl")]
    q = defaultdict(list); arg = Counter(); n = Counter(); top = Counter(); dchk = defaultdict(list)
    for r in rows:
        sk = [o["skill"] for o in r["options"]]; qs = r["q_hat"]; a = sk[int(np.argmax(qs))]
        top[a] += 1
        if GL not in sk: continue
        st, d, gw = ostate(r["state_id"]); n[st] += 1; dchk[st].append(d)
        q[(st, "grasp_lying")].append(qs[sk.index(GL)])
        best_prog = max((qs[i] for i, s in enumerate(sk) if s in PLAN), default=0.0)
        q[(st, "best_plan_step")].append(best_prog)
        arg[(st, a == GL)] += 1
    print(f"== {split}: {len(rows)} rows; top-label share by skill:", {k: round(v / len(rows), 3) for k, v in top.most_common(10)})
    for st in ["tipped", "upright_not_held", "held"]:
        if n[st]:
            print(f"   {st}: n={n[st]} mean q(grasp_lying)={np.mean(q[(st,'grasp_lying')]):.3f} mean best plan-step q={np.mean(q[(st,'best_plan_step')]):.3f} grasp_lying is argmax {arg[(st,True)]}/{n[st]}  (tcp-obj dist median {np.median(dchk[st]):.3f})")

print("== q by skill in HELD (approx.) train rows")
rows = [json.loads(l) for l in open(L / "train.jsonl")]
acc = defaultdict(list)
for r in rows:
    st, d, gw = ostate(r["state_id"])
    if st != "held": continue
    for o, qv in zip(r["options"], r["q_hat"]):
        acc[o["skill"]].append(qv)
for k, v in sorted(acc.items(), key=lambda kv: -np.mean(kv[1])):
    print(f"   {k}: n={len(v)} mean q={np.mean(v):.3f} max={np.max(v):.3f}")
