"""Data engine end to end on MockSim: collect -> branch -> label, cache, relabel, splits,
fidelity, io round trip, Arbiter loader, stats, augmentation, CLI smoke."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from data_fixtures import admit_hover, make_library, small_cfg
from cove.core.io import from_dict
from cove.core.types import ESCALATE_SKILL, SAFE_SKILL, LabeledExample
from cove.data.backends import make_sim
from cove.data.branch import Brancher, branch_key, fidelity_check
from cove.data.collect import Collector, episode_specs
from cove.data.label import Labeler
from cove.data.relabel import missing_branches, relabel
from cove.data.stats import dataset_report
from cove.data.storage import Layout, done_episodes, iter_states, load_state_frames, read_jsonl

N_BRANCH = 5  # states branched in these tests (keeps the suite fast)


@pytest.fixture(scope="module")
def ds(tmp_path_factory):
    root = str(tmp_path_factory.mktemp("ds"))
    cfg = small_cfg()
    lib = make_library()
    sim = make_sim("mock", cfg.collect.num_envs, render_hw=cfg.collect.render_hw)
    out = Collector(sim, lib, cfg, root, log=lambda s: None).run()
    items = sorted(iter_states(root), key=lambda x: x[0].state_id)
    rng = np.random.default_rng(0)
    pick = [items[i] for i in sorted(rng.permutation(len(items))[:N_BRANCH])]
    bsim = make_sim("mock", 12, render_hw=cfg.collect.render_hw)
    b = Brancher(bsim, lib, cfg, root, log=lambda s: None)
    bout = b.branch(pick)
    lab = Labeler(lib, cfg, root).run(pick)
    return {"root": root, "cfg": cfg, "lib": lib, "collect": out, "items": items, "pick": pick, "branch": bout,
            "labels": lab, "bsim": bsim}


def test_collect_writes_states_and_files(ds):
    root, cfg = Path(ds["root"]), ds["cfg"]
    assert ds["collect"]["episodes"] == 5 and len(ds["items"]) == ds["collect"]["states"] > 0
    rec, meta = ds["items"][0]
    assert (root / rec.snapshot_path).exists() and (root / meta["perception_path"]).exists()
    fr = np.load(root / rec.frames_path)
    H, W = cfg.collect.render_hw
    assert fr["head_left"].shape == (cfg.collect.n_frames, H, W, 3) and fr["head_left"].dtype == np.uint8
    assert len(load_state_frames(root / rec.frames_path)) == cfg.collect.n_frames
    assert all(r.goal and r.subgoal for r, _ in ds["items"])
    assert {r.source for r, _ in ds["items"]} <= {"scripted", "disturbed"}
    assert any(r.current_skill for r, _ in ds["items"])
    assert (root / "manifest.json").exists() and (root / "logs/throughput.jsonl").exists()


def test_split_by_episode_no_leakage(ds):
    eps = done_episodes(ds["root"])
    specs = episode_specs(ds["cfg"])
    assert set(eps) == {s.episode_id for s in specs}
    seeds_by_split: dict[str, set[int]] = {}
    for e in eps.values():
        seeds_by_split.setdefault(e["split"], set()).add(e["seed"])
    splits = list(seeds_by_split)
    for i, a in enumerate(splits):
        for b in splits[i + 1:]:
            assert not seeds_by_split[a] & seeds_by_split[b]
    ep_split: dict[str, set[str]] = {}
    for r, m in ds["items"]:
        ep_split.setdefault(r.episode_id, set()).add(r.split)
        assert r.split == eps[r.episode_id]["split"]
    assert all(len(v) == 1 for v in ep_split.values())
    assert any(e["eval_set"] == "test_heldout_layout" and e["split"] == "test" for e in eps.values())


def test_collect_resume_skips_done_episodes(ds):
    sim = make_sim("mock", 4, render_hw=ds["cfg"].collect.render_hw)
    out = Collector(sim, ds["lib"], ds["cfg"], ds["root"], log=lambda s: None).run()
    assert out["episodes"] == 0
    assert len(list(iter_states(ds["root"]))) == len(ds["items"])


def test_branch_results_and_cache_hit(ds):
    assert ds["branch"]["branched"] > 0
    b = Brancher(ds["bsim"], ds["lib"], ds["cfg"], ds["root"], log=lambda s: None)
    again = b.branch(ds["pick"])
    assert again["branched"] == 0 and again["cached"] == ds["branch"]["branched"] + ds["branch"]["cached"]
    rec, meta = ds["pick"][0]
    res = b.cache.results(rec)
    assert len(res) == len(b.pool(rec, meta))
    for k, r in res.items():
        assert k == branch_key(r.skill, r.skill_version, r.params)
        assert r.n_rollouts == ds["cfg"].branch.rollouts == len(r.success) == len(r.failure)
        assert np.all((-1 <= r.progress) & (r.progress <= 1)) and np.all(r.steps >= 1)
        assert set(r.failure) <= {"", "timeout", "dropped", "tipped", "wrong_object", "precondition_unmet",
                                  "collision", "out_of_workspace"}
        assert "chunk_progress" in r.effects and "t_end" in r.effects


def test_rollouts_differ_with_noise(ds):
    """Per-rollout noise: the same option from the same state yields different trajectories."""
    b = Brancher(ds["bsim"], ds["lib"], ds["cfg"], ds["root"], log=lambda s: None)
    t_ends = [tuple(r.effects["t_end"]) + tuple(r.steps) for rec, _ in ds["pick"]
              for r in b.cache.results(rec).values() if r.skill == "reach_above"]
    assert any(len(set(t[:len(t) // 2])) > 1 or len(set(t[len(t) // 2:])) > 1 for t in t_ends)


def test_labels_roundtrip_and_arbiter_loader(ds):
    from cove.arbiter.dataset import LabeledDataset, example_from_json

    lay = Layout(ds["root"])
    v = ds["lib"].version
    files = [lay.labels_file(v, s) for s in ("train", "val", "test") if lay.labels_file(v, s).exists()]
    assert files and sum(ds["labels"]["counts"].values()) > 0
    n_cur = 0
    for f in files:
        for line in f.read_text().splitlines():
            row = json.loads(line)
            ex = from_dict(LabeledExample, row)  # cove.core.io round trip
            assert isinstance(ex.q_hat, np.ndarray) and len(ex.q_hat) == len(ex.options)
            assert np.all((ex.q_hat >= 0) & (ex.q_hat <= 1))
            skills = [o.skill for o in ex.options]
            assert ESCALATE_SKILL in skills and SAFE_SKILL in skills
            assert len({o.id for o in ex.options}) == len(ex.options)
            assert 0 <= ex.no_option <= 1 and ex.goal_reached in (0.0, 1.0)
            if ex.current_option_id is not None:
                n_cur += 1
                assert ex.current_option_id in {o.id for o in ex.options} and 0 <= ex.on_track <= 1
            else:
                assert row["on_track"] is None
            ex2, cur = example_from_json(line)  # Arbiter loader
            assert cur == ex.current_option_id and np.allclose(ex2.q_hat, ex.q_hat)
            # no privileged state: only frames path + text
            assert set(row) == {"state_id", "goal", "subgoal", "frames_path", "options", "q_hat", "on_track",
                                "goal_reached", "no_option", "library_version", "split", "current_option_id"}
            for o in row["options"]:
                assert all(isinstance(x, str) for x in o["params"].values())
            assert (f.parent / row["frames_path"]).exists()
        dset = LabeledDataset(f)
        prompt, tgt = dset.get(0)
        assert len(tgt.q) > 0
    assert n_cur > 0


def test_label_splits_match_states(ds):
    lay = Layout(ds["root"])
    split_of = {r.state_id: r.split for r, _ in ds["items"]}
    for s in ("train", "val", "test"):
        for row in read_jsonl(lay.labels_file(ds["lib"].version, s)):
            assert split_of[row["state_id"].split("#")[0]] == s == row["split"]


def test_fidelity_zero_divergence_on_mock(ds):
    out = fidelity_check(make_sim("mock", 3, render_hw=(32, 48)), ds["root"], n_states=3, horizon=40)
    assert out["pass"] and out["max_divergence"] == 0.0 and len(out["per_state"]) == 3


def test_relabel_after_admit_branches_only_new_skill(ds, tmp_path):
    lib = make_library()
    admit_hover(lib)
    sub = ds["pick"][:3]
    miss = missing_branches(ds["bsim"], lib, ds["cfg"], ds["root"])
    branched = {r.state_id for r, _ in ds["pick"]}
    assert all(s == "hover" for sid in branched for s, _ in miss[sid])  # everything else is cached
    assert all(miss[sid] for sid in branched)
    out = relabel(ds["bsim"], lib, ds["cfg"], ds["root"], log=lambda s: None, items=sub)
    assert out["branched_skills"] == ["hover"] and out["branched"] > 0
    assert out["library_version"] == ds["lib"].version + 1
    again = relabel(ds["bsim"], lib, ds["cfg"], ds["root"], log=lambda s: None, items=sub)
    assert again["branched"] == 0
    rows = read_jsonl(Layout(ds["root"]).labels_file(lib.version, sub[0][0].split))
    assert any(any(o["skill"] == "hover" for o in r["options"]) for r in rows)


def test_stats_report(ds):
    rep = dataset_report(ds["lib"], ds["cfg"], ds["root"])
    assert rep["n_states"] == N_BRANCH
    assert set(rep["skills"]) == {c.name for c in ds["lib"].cards()}
    assert abs(sum(s["argmax_frac"] for s in rep["skills"].values()) - 1.0) < 1e-9
    assert 0 <= rep["vocab_gap"]["frac"] <= 1 and sum(rep["best_q"]["hist"]) == N_BRANCH
    assert "disturbance" in rep["vocab_gap"]["by"] and rep["summary"]
    json.dumps(rep)


def test_corruption_eval_set(ds, tmp_path):
    from cove.arbiter.dataset import LabeledDataset
    from cove.data.augment import AugmentConfig, augment_images, build_corruption_eval_set

    lay = Layout(ds["root"])
    src = next(lay.labels_file(ds["lib"].version, s) for s in ("train", "val", "test")
               if lay.labels_file(ds["lib"].version, s).exists() and lay.labels_file(ds["lib"].version, s).read_text())
    out = build_corruption_eval_set(src, tmp_path / "ev", kinds=("noise", "jpeg"), severities=(3,))
    assert set(out["files"]) == {"clean", "noise_s3", "jpeg_s3"}
    clean, noisy = LabeledDataset(out["files"]["clean"]), LabeledDataset(out["files"]["noise_s3"])
    assert len(clean) == len(noisy) == out["n_examples"]
    a, b = clean.images(clean.items[0][0]), noisy.images(noisy.items[0][0])
    assert a[0].shape == b[0].shape and not np.array_equal(a[0], b[0])
    ims = [np.full((16, 16, 3), 100, np.uint8)] * 4
    aug, c = augment_images(ims, np.random.default_rng(1), AugmentConfig(prob=1.0, kinds=("noise",)))
    assert c is not None and all(np.array_equal(aug[0], x) for x in aug)  # one shared corruption


def test_cli_smoke(tmp_path):
    from cove.data import branch, collect, label, stats

    root = str(tmp_path / "cli")
    common = ["--root", root, "--smoke", "--library", "data_fixtures:make_library"]
    out = collect.main(common + ["--backend", "mock", "--max-episodes", "1"])
    assert out["episodes"] == 1 and out["states_per_s"] > 0
    b = branch.main(common + ["--backend", "mock", "--max-states", "1"])
    assert b["branched"] > 0 and b["branches_per_s"] > 0
    assert branch.main(common + ["--backend", "mock", "--fidelity"])["pass"]
    lab = label.main(common)
    assert sum(lab["counts"].values()) >= 1
    rep = stats.main(common)
    assert rep["n_states"] == 1
