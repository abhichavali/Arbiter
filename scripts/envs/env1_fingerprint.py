"""Environment-1 regression fingerprint (envs branch): prove the 'counter' scene is unchanged by the new scenes.

Writes one JSON with sha1 digests (and raw arrays in an .npz next to it) of, for a fixed list of seeds:
  - the Isaac scene spec built from scenes.COUNTER (repr) and its sampled start layouts (sample_layout),
  - the round-two data/eval configs as loaded (DataConfig repr, task contexts, episode lists' seeds/tasks/kinds),
  - backend=mock: MockSim reset state + rendered frames, and 30 steps of a fixed action sequence,
  - backend=isaac (remote only): IsaacSim reset state + 256 px head frames + 30 steps of the same actions.

Run it from two trees (the round-two tree and the envs tree) and compare with ``--compare a.json b.json``.

    python scripts/envs/env1_fingerprint.py --backend mock --out /tmp/fp_mock.json
    python scripts/envs/env1_fingerprint.py --compare a.json b.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

SEEDS = [0, 1, 7, 1000000, 1000013, 2000400, 2000417, 2000599]


def h(x) -> str:
    if isinstance(x, np.ndarray):
        return hashlib.sha1(np.ascontiguousarray(x).tobytes() + str(x.dtype).encode() + str(x.shape).encode()).hexdigest()
    return hashlib.sha1(repr(x).encode()).hexdigest()


def state_arrays(st) -> dict[str, np.ndarray]:
    return {k: np.asarray(getattr(st, k)) for k in ("ee_pos", "ee_quat", "gripper_width", "joint_pos", "obj_pos",
                                                    "obj_quat", "obj_lin_vel", "obj_ang_vel", "step")}


def actions(n: int, B: int) -> np.ndarray:
    g = np.random.default_rng(12345)
    return np.clip(g.normal(0.0, 0.5, (n, B, 7)), -1, 1)


def static_part(out: dict, arrays: dict) -> None:
    from cove.envs.isaac_scene import sample_layout, spec_from_config
    from cove.envs.scenes import get_scene

    sc = get_scene("counter")
    out["scene_config_repr"] = h(sc)
    spec = spec_from_config(sc)
    out["isaac_spec_repr"] = h(spec)
    for s in SEEDS:
        lay = sample_layout(spec, np.random.default_rng([int(s), 0]))
        for k in ("pos", "quat", "present", "color_idx"):
            arrays[f"layout_{s}_{k}"] = getattr(lay, k)
    out["layouts"] = h(b"".join(np.ascontiguousarray(v).tobytes() for k, v in sorted(arrays.items())
                                if k.startswith("layout_")))
    try:
        from cove.data.config import load_config
        from cove.data.tasks import task_context

        cfgs = {}
        for p in ("configs/round2/data.yaml", "configs/round2/data_upright_trained.yaml",
                  "configs/round2/data_baseline_scoring.yaml"):
            dc = load_config(p)
            cfgs[p] = h(dc)
            for t in dc.collect.tasks:
                ctx = task_context(dc, t)  # canonical form: frozenset repr order depends on PYTHONHASHSEED
                cfgs[f"{p}:{t}"] = h((repr(ctx.task), repr(ctx.plan), repr(ctx.recovery), ctx.upright_policy,
                                      sorted(ctx.orientable_objects)))
        out["data_configs"] = cfgs
    except Exception as e:  # noqa: BLE001
        out["data_configs_error"] = repr(e)


def episodes_part(out: dict, backend: str) -> None:
    """Episode lists of the round-two eval config (val and test), mock env (no sim is built)."""
    from cove.eval.experiments import load_eval_config, make_episodes, make_env

    eps = {}
    for split, n in (("val", 60), ("test", 200)):
        cfg = load_eval_config("configs/round2/eval_upright_trained.yaml", False,
                               {"eval_split": split, "episodes": {"test": n}})
        env = make_env(cfg, "mock", Path("/tmp/fp_env1_unused"))
        ep = make_episodes(env, "test", n)
        if split == "test":
            env.cfg["episode_offset"] = 400
            ep = make_episodes(env, "test", 200)
        eps[split] = h([(e.episode_id, e.seed, e.task, repr(e.disturbances)) for e in ep])
    out["episodes"] = eps


def sim_part(out: dict, arrays: dict, backend: str) -> None:
    from cove.data.backends import make_sim

    B = len(SEEDS)
    sim = make_sim(backend, B + (1 if backend == "isaac" else 0), "counter", render_hw=(256, 256))
    seeds = SEEDS + ([SEEDS[0]] if backend == "isaac" else [])  # isaac: slot 0 idle duplicate, compare slots 1..B
    sim.reset(seeds)
    sl = slice(1, None) if backend == "isaac" else slice(None)
    st = state_arrays(sim.state())
    for k, v in st.items():
        arrays[f"reset_{k}"] = v[sl]
    fr = sim.render()
    arrays["reset_left"], arrays["reset_right"] = fr.head_left[sl], fr.head_right[sl]
    if hasattr(sim, "descriptions"):
        out["descriptions"] = h([sim.descriptions(i) for i in range(sim.num_envs)][sl])
    A = actions(30, sim.num_envs)
    for t in range(30):
        sim.step(A[t])
    st = state_arrays(sim.state())
    for k, v in st.items():
        arrays[f"step30_{k}"] = v[sl]
    fr = sim.render()
    arrays["step30_left"] = fr.head_left[sl]
    out["sim"] = {k: h(v) for k, v in sorted(arrays.items()) if k.startswith(("reset_", "step30_"))}


def compare(a: str, b: str) -> int:
    A, B = json.loads(Path(a).read_text()), json.loads(Path(b).read_text())
    bad = 0

    def walk(x, y, path=""):
        nonlocal bad
        if isinstance(x, dict) and isinstance(y, dict):
            for k in sorted(set(x) | set(y)):
                if k in ("tree", "provenance"):
                    continue
                walk(x.get(k), y.get(k), f"{path}.{k}")
        elif x != y:
            bad += 1
            print(f"DIFF {path}: {x} != {y}")
    walk(A, B)
    za, zb = Path(a).with_suffix(".npz"), Path(b).with_suffix(".npz")
    if za.exists() and zb.exists():
        na, nb = np.load(za), np.load(zb)
        for k in sorted(set(na.files) | set(nb.files)):
            if k not in na.files or k not in nb.files:
                print(f"MISSING {k}")
                continue
            d = np.abs(na[k].astype(np.float64) - nb[k].astype(np.float64))
            extra = ""
            if na[k].dtype == np.uint8 and d.size:
                extra = f" mean|diff| {d.mean():.4f} frac>10 {(d.max(-1) > 10).mean():.5f}"
            print(f"  {k:28s} shape {na[k].shape} max|diff| {d.max() if d.size else 0:.3g}{extra}")
    print("IDENTICAL" if bad == 0 else f"{bad} DIFFERENCES")
    return 0 if bad == 0 else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=("mock", "isaac", "none"), default="mock")
    ap.add_argument("--out", default=None)
    ap.add_argument("--compare", nargs=2, default=None)
    a = ap.parse_args(argv)
    if a.compare:
        return compare(*a.compare)
    out: dict = {"backend": a.backend, "seeds": SEEDS}
    arrays: dict = {}
    try:
        from cove.eval.provenance import provenance

        out["provenance"] = provenance()
    except Exception:  # noqa: BLE001
        pass
    out["tree"] = str(Path(__file__).resolve().parents[2])
    static_part(out, arrays)
    episodes_part(out, a.backend)
    if a.backend != "none":
        sim_part(out, arrays, a.backend)
    p = Path(a.out or f"/tmp/env1_fp_{a.backend}.json")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1, sort_keys=True))
    np.savez_compressed(p.with_suffix(".npz"), **arrays)
    print(f"wrote {p}")
    if a.backend == "isaac":
        from cove.envs.isaac import hard_exit

        hard_exit(0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
