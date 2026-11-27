"""On-disk dataset layout (all paths inside files are relative to the dataset root
unless noted).

    <root>/
      manifest.json                         config + backend + scene, written by collect
      episodes/<split>.jsonl                one line per FINISHED episode (resume marker + summary)
      states/<split>/shard_<k>.jsonl        StateRecord JSON + {"meta": {...}} per line
      snapshots/<episode_id>/<state_id>.npz         cove.core.io.save_snapshot
      snapshots/<episode_id>/<state_id>.perception.npz   PerceptionModel.get_state arrays
      frames/<episode_id>/<state_id>.npz    uint8 head_left/head_right (N,H,W,3), step (N,), oldest first
      traces/<episode_id>.npz               actions (T,7), ee_pos (T,3), obj_pos (T,M,3), grip (T,),
                                            disturbance events (step, json)  [fidelity replays]
      branches/<episode_id>/<state_id>.jsonl  one cached BranchResult per line, keyed
                                            (state_id, skill, skill_version, params hash)
      branches/<episode_id>/<state_id>.eval.json  privileged state summary at t0 (present objects, checkpoints)
      labels/v<library_version>/<split>.jsonl  LabeledExample JSONL (cove/arbiter/dataset.py format;
                                            frames_path relative to that JSONL's directory)
      logs/throughput.jsonl, reports/stats_v<k>.json
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np

from cove.core.io import dumps, from_dict, to_jsonable
from cove.core.types import Frames, StateRecord

SPLITS = ("train", "val", "test")


class Layout:
    def __init__(self, root: str | Path):
        self.root = Path(root)

    def p(self, rel: str | Path) -> Path:
        return self.root / rel

    def rel(self, path: str | Path) -> str:
        return os.path.relpath(Path(path), self.root)

    # relative paths
    @staticmethod
    def snapshot_rel(ep: str, sid: str) -> str:
        return f"snapshots/{ep}/{sid}.npz"

    @staticmethod
    def perception_rel(ep: str, sid: str) -> str:
        return f"snapshots/{ep}/{sid}.perception.npz"

    @staticmethod
    def frames_rel(ep: str, sid: str) -> str:
        return f"frames/{ep}/{sid}.npz"

    def trace_path(self, ep: str) -> Path:
        return self.p(f"traces/{ep}.npz")

    def states_shard(self, split: str, shard: int) -> Path:
        return self.p(f"states/{split}/shard_{shard:05d}.jsonl")

    def episodes_file(self, split: str) -> Path:
        return self.p(f"episodes/{split}.jsonl")

    def branch_file(self, ep: str, sid: str) -> Path:
        return self.p(f"branches/{ep}/{sid}.jsonl")

    def eval_file(self, ep: str, sid: str) -> Path:
        return self.p(f"branches/{ep}/{sid}.eval.json")

    def labels_dir(self, version: int) -> Path:
        return self.p(f"labels/v{version}")

    def labels_file(self, version: int, split: str) -> Path:
        return self.labels_dir(version) / f"{split}.jsonl"


# ------------------------------------------------------------------ jsonl
def append_jsonl(path: Path, rows: Sequence[Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        for r in rows:
            f.write((r if isinstance(r, str) else json.dumps(to_jsonable(r))) + "\n")
        f.flush()
        os.fsync(f.fileno())


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:  # torn last line after a crash
                continue
    return out


# ----------------------------------------------------------------- frames
def save_state_frames(path: Path, seq: Sequence[Frames]) -> None:
    """Last-N instants of ONE env -> (N,H,W,3) uint8 npz (the Arbiter loader's layout)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    sq = lambda x: x[0] if x.ndim == 4 else x  # noqa: E731  (B=1 -> drop batch dim)
    out = {"head_left": np.stack([sq(f.head_left) for f in seq]).astype(np.uint8),
           "head_right": np.stack([sq(f.head_right) for f in seq]).astype(np.uint8)}
    if all(f.wrist is not None for f in seq):
        out["wrist"] = np.stack([sq(f.wrist) for f in seq]).astype(np.uint8)
    if all(f.step is not None for f in seq):
        out["step"] = np.array([int(np.asarray(f.step).reshape(-1)[0]) for f in seq])
    # Uncompressed: zlib on (N,256,256,3) x 2 cams cost ~85 ms/state and was 42 % of Isaac collect time
    # (profiled on the 5090); disk is cheap (~1.5 MB/state at N=4 stereo 256 px).
    np.savez(path, **out)


def load_state_frames(path: str | Path) -> list[Frames]:
    """(N,H,W,3) npz -> list of N ``Frames`` with B=1."""
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    n = len(d["head_left"])
    return [Frames(d["head_left"][t][None], d["head_right"][t][None],
                   d["wrist"][t][None] if "wrist" in d else None,
                   np.array([d["step"][t]]) if "step" in d else None) for t in range(n)]


def save_arrays(path: Path, arrays: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{k: np.asarray(v) for k, v in arrays.items()})


def load_arrays(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


# ----------------------------------------------------------------- states
def state_line(rec: StateRecord, meta: dict[str, Any]) -> str:
    d = to_jsonable(rec)
    d["meta"] = to_jsonable(meta)
    return json.dumps(d)


def iter_states(root: str | Path, splits: Sequence[str] = SPLITS) -> Iterator[tuple[StateRecord, dict[str, Any]]]:
    """Yield (StateRecord, meta) of FINISHED episodes only, deduplicated by state_id (last wins),
    so partial writes from a crashed run are ignored."""
    lay = Layout(root)
    finished = set(done_episodes(root))
    for split in splits:
        d = lay.p(f"states/{split}")
        if not d.exists():
            continue
        rows: dict[str, dict[str, Any]] = {}
        for shard in sorted(d.glob("shard_*.jsonl")):
            for row in read_jsonl(shard):
                if row.get("episode_id") in finished:
                    rows[row["state_id"]] = row
        for row in rows.values():
            meta = row.pop("meta", {})
            yield from_dict(StateRecord, row), meta


def done_episodes(root: str | Path) -> dict[str, dict[str, Any]]:
    lay = Layout(root)
    out = {}
    for split in SPLITS:
        for row in read_jsonl(lay.episodes_file(split)):
            out[row["episode_id"]] = row
    return out


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(dumps(obj, indent=1))
    tmp.replace(path)
