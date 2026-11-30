"""Per-step demonstration recorder around any SimBackend (no loop changes).

``DemoSim`` forwards everything to the wrapped sim. On every ``step(actions)`` it records, for every env slot and
BEFORE the action is applied: the robot state vector (cove.vla.features.state_vector), the clipped 7-D action the
loop actually sends to the sim, and (every ``img_every`` steps) both head cameras rendered at the eval render size
and resized to 256 px exactly like the Arbiter's inputs, JPEG-encoded in a thread pool. A full ``reset`` starts a
new batch. ``write(results, bind)`` writes one ``<episode_id>.npz`` + ``.json`` per episode, truncated at the
episode's ``end_step`` (outcome ``steps``)."""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from . import features as F


class DemoSim:
    def __init__(self, sim: Any, img_every: int = 1, image_hw=F.IMAGE_HW, jpeg_quality: int = 95, threads: int = 8):
        self._sim = sim
        self.img_every = int(img_every)
        self.image_hw = tuple(image_hw)
        self.q = int(jpeg_quality)
        self.pool = ThreadPoolExecutor(threads)
        self.t = 0
        self._cache = None
        self._new_batch()

    def __getattr__(self, k):
        if k.startswith("__") or k == "_sim":
            raise AttributeError(k)
        return getattr(self._sim, k)

    def _new_batch(self):
        B = self._sim.num_envs
        self.states: list[np.ndarray] = []  # per step (B, 17)
        self.actions: list[np.ndarray] = []  # per step (B, 7)
        self.img_steps: list[int] = []
        self.imgs: list[list[Any]] = []  # per image step: B futures -> (left_jpeg, right_jpeg)
        self.B = B

    def reset(self, seeds, env_ids=None):
        self._sim.reset(seeds, env_ids)
        self._cache = None
        if env_ids is None:
            self.t = 0
            self._new_batch()

    def disturb(self, d, env_ids):
        self._cache = None
        return self._sim.disturb(d, env_ids)

    def render(self, env_ids=None):
        """Renders every env once per step (Isaac tiled rendering renders all tiles anyway) and caches it."""
        from cove.core.types import Frames

        if self._cache is None or self._cache[0] != self.t:
            self._cache = (self.t, self._sim.render(None))
        f = self._cache[1]
        if env_ids is None:
            return f
        ids = np.asarray([int(e) for e in env_ids], np.int64)
        return Frames(f.head_left[ids], f.head_right[ids], None if f.wrist is None else f.wrist[ids],
                      None if f.step is None else np.asarray(f.step)[ids])

    def _enc(self, l, r):
        return (F.jpeg_bytes(F.resize(l, self.image_hw), self.q), F.jpeg_bytes(F.resize(r, self.image_hw), self.q))

    def step(self, actions):
        a = np.asarray(actions, np.float32).copy()
        st = self._sim.state()
        self.states.append(F.state_vector(st))
        self.actions.append(a)
        if self.t % self.img_every == 0:
            fr = self.render(None)
            self.img_steps.append(self.t)
            self.imgs.append([self.pool.submit(self._enc, np.array(fr.head_left[e]), np.array(fr.head_right[e]))
                              for e in range(self.B)])
        self._sim.step(actions)
        self.t += 1
        self._cache = None

    def write(self, out: str | Path, results: Sequence[Any], meta: dict[str, dict], images_for_failures: bool = False
              ) -> list[Path]:
        """``results`` = EpisodeResults of this batch (outcome has env_slot); ``meta`` episode_id -> extra json."""
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        S, A = np.stack(self.states, 1), np.stack(self.actions, 1)  # (B, T, .)
        steps = np.asarray(self.img_steps, np.int64)
        paths = []
        for r in results:
            o = r.outcome
            e, T = int(o["env_slot"]), int(o["steps"])
            T = min(T, S.shape[1])
            arr = {"state": S[e, :T], "action": A[e, :T], "step": np.arange(T, dtype=np.int64)}
            if o["success"] or images_for_failures:
                k = steps < T
                pairs = [self.imgs[i][e].result() for i in np.nonzero(k)[0]]
                arr["img_step"] = steps[k]
                for c, cam in enumerate(F.CAMERAS):
                    arr[f"{cam}_jpeg"], arr[f"{cam}_off"] = F.pack([p[c] for p in pairs])
            eid = o["episode_id"]
            np.savez(out / f"{eid}.npz", **arr)
            m = {"episode_id": eid, "seed": o["seed"], "task": o["task"], "success": bool(o["success"]),
                 "success_step": o["success_step"], "steps": T, "disturbances": o["disturbances"],
                 "kind": (o["disturbances"][0]["kind"] if o["disturbances"] else eid.rsplit("-", 1)[-1]),
                 "img_every": self.img_every, "image_hw": list(self.image_hw), "jpeg_quality": self.q,
                 "state_names": F.STATE_NAMES, "action_names": F.ACTION_NAMES, **meta.get(eid, {})}
            (out / f"{eid}.json").write_text(json.dumps(m, default=str))
            paths.append(out / f"{eid}.npz")
        return paths


def load_demo(path: str | Path, decode: bool = True) -> dict[str, Any]:
    """npz + json -> dict with state (T,17), action (T,7), img_step (K,), head_left/right (K,H,W,3) if decode."""
    p = Path(path)
    z = np.load(p)
    d: dict[str, Any] = {k: z[k] for k in ("state", "action", "step")}
    d["meta"] = json.loads(p.with_suffix(".json").read_text())
    if "img_step" in z.files:
        d["img_step"] = z["img_step"]
        if decode:
            for cam in F.CAMERAS:
                buf, off = z[f"{cam}_jpeg"], z[f"{cam}_off"]
                d[cam] = np.stack([F.jpeg_decode(F.unpack(buf, off, i)) for i in range(len(off) - 1)])
    return d
