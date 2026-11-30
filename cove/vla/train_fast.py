"""ACT (LeRobot ACTPolicy, from scratch) trained straight from the JPEG demo files held in RAM. Runs in venv_vla.

Why: lerobot-train on the AV1 LeRobotDataset is data-bound on this box (about 90 samples/s with 8 workers, about 200
with 32; ``scripts/vla`` logs). This loop keeps everything that defines the model and its optimisation identical to
lerobot-train for ACT: ``ACTPolicy`` + ``make_pre_post_processors(cfg, dataset_stats)`` (MEAN_STD), ACT's
``get_optim_params`` + its AdamW preset (lr 1e-5, backbone lr 1e-5, wd 1e-4), grad-clip 10, no scheduler, no image
augmentation, action chunk = a[t : t + chunk] with ``action_is_pad`` past the episode end (LeRobot's
delta_timestamps padding). Data differences: images are the stored JPEG q95 frames (the same pixels the policy sees
at run time with jpeg_quality 95) instead of AV1 re-encodes; state/action stats over all training frames, image
stats per channel over 2000 random frames x 4096 random pixels. Saved with save_pretrained, so cove.vla.server loads it unchanged.

    python -m cove.vla.train_fast --demos DIR[,DIR] --out RUN --chunk 50 --steps 60000 --batch 32
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from . import features as F
from .to_lerobot import episode_list


def trim_mask(a: np.ndarray, lead_thresh: float = 0.05, min_lead: int = 10) -> np.ndarray:
    """Frames to KEEP when trimming the demonstrator's pauses (variant ``--trim``): (1) the leading wait for the first
    plan (hold-controller jitter until the first step >= ``min_lead`` with max|a_xyz,rot| > ``lead_thresh``),
    (2) exact zero-motion frames (max|a[:6]| < 1e-3: Arbiter action delay / chunk switches). These pauses come from
    the stack's internal timers (planner latency, action delay), which the images cannot show; kept, they alias
    identical observations to both 'wait' and 'go'."""
    mag = np.abs(a[:, :6]).max(1)
    keep = mag >= 1e-3
    big = np.nonzero((mag > lead_thresh) & (np.arange(len(a)) >= min_lead))[0]
    if len(big):
        keep[: big[0]] = False
    keep[-1] = True
    return keep


def load_all(demos: str, split: str, max_per_cell: int = 0, trim: bool = False, seed_range=None):
    eps = []
    seen: dict = {}
    for p in episode_list(demos, split):
        m = json.loads(p.with_suffix(".json").read_text())
        if seed_range is not None and not (seed_range[0] <= int(m["seed"]) <= seed_range[1]):
            continue
        c = (m["task"], m["kind"])
        if max_per_cell and seen.get(c, 0) >= max_per_cell:
            continue
        seen[c] = seen.get(c, 0) + 1
        z = np.load(p)
        assert (z["img_step"] == np.arange(len(z["action"]))).all()
        A = z["action"].astype(np.float32)
        idx = np.nonzero(trim_mask(A))[0] if trim else np.arange(len(A))
        eps.append({"state": z["state"].astype(np.float32)[idx], "action": A[idx], "frame": idx,
                    "task": m["task"], "instruction": m["instruction"], "id": m["episode_id"],
                    **{f"{c}_{k}": z[f"{c}_{k}"] for c in F.CAMERAS for k in ("jpeg", "off")}})
    return eps


class DemoDataset:
    def __init__(self, eps, chunk: int, state_mode: str = "full"):
        import torch

        self.torch = torch
        self.eps, self.H, self.state_mode = eps, chunk, state_mode
        self.index = np.array([(i, t) for i, e in enumerate(eps) for t in range(len(e["action"]))], np.int64)

    def __len__(self):
        return len(self.index)

    def __getitem__(self, k):
        torch = self.torch
        i, t = self.index[k]
        e = self.eps[i]
        T = len(e["action"])
        idx = np.minimum(np.arange(t, t + self.H), T - 1)
        out = {}
        for c in F.CAMERAS:
            im = F.jpeg_decode(F.unpack(e[f"{c}_jpeg"], e[f"{c}_off"], int(e["frame"][t])))
            out[f"observation.images.{c}"] = torch.from_numpy(im).permute(2, 0, 1).float() / 255.0
        st = e["state"][t]
        if self.state_mode == "zero":
            st = np.zeros_like(st)
        out["observation.state"] = torch.from_numpy(st.copy())
        oh = np.zeros(len(F.TASKS), np.float32)
        oh[F.TASKS.index(e["task"])] = 1.0
        out["observation.environment_state"] = torch.from_numpy(oh)
        out["action"] = torch.from_numpy(e["action"][idx].copy())
        out["action_is_pad"] = torch.from_numpy(np.arange(t, t + self.H) >= T)
        return out


def stats(eps, rng: np.random.Generator):
    import torch

    S = np.concatenate([e["state"] for e in eps])
    A = np.concatenate([e["action"] for e in eps])
    oh = np.concatenate([np.tile(np.eye(len(F.TASKS), dtype=np.float32)[F.TASKS.index(e["task"])], (len(e["action"]), 1))
                         for e in eps])

    def st(x):
        return {"mean": torch.tensor(x.mean(0)), "std": torch.tensor(x.std(0)), "min": torch.tensor(x.min(0)),
                "max": torch.tensor(x.max(0))}

    out = {"observation.state": st(S), "action": st(A), "observation.environment_state": st(oh)}
    for c in F.CAMERAS:  # per-channel stats over 2000 random frames, 4096 random pixels each
        px = []
        for _ in range(2000):
            e = eps[int(rng.integers(len(eps)))]
            t = int(e["frame"][int(rng.integers(len(e["frame"])))])
            im = F.jpeg_decode(F.unpack(e[f"{c}_jpeg"], e[f"{c}_off"], t)).reshape(-1, 3)
            px.append(im[rng.integers(len(im), size=4096)].astype(np.float32) / 255.0)
        px = np.concatenate(px)
        out[f"observation.images.{c}"] = {k: torch.tensor(getattr(px, k)(0).reshape(3, 1, 1)) for k in
                                          ("mean", "std", "min", "max")}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--demos", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--chunk", type=int, default=50)
    ap.add_argument("--steps", type=int, default=60000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--save-every", type=int, default=20000)
    ap.add_argument("--state-mode", default="full", choices=("full", "zero"))
    ap.add_argument("--max-per-cell", type=int, default=0)
    ap.add_argument("--kl-weight", type=float, default=10.0)
    ap.add_argument("--use-vae", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--trim", action="store_true", help="drop the demonstrator's pauses (see trim_mask)")
    ap.add_argument("--seed-range", default=None, help="lo,hi: only demos with these seeds (overfit sanity check)")
    ap.add_argument("--all-splits", action="store_true", help="include the held-out 5%% too (overfit sanity check only)")
    a = ap.parse_args(argv)
    import torch
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.factory import make_pre_post_processors

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    sr = tuple(int(x) for x in a.seed_range.split(",")) if a.seed_range else None
    eps = load_all(a.demos, "train", a.max_per_cell, a.trim, sr)
    if a.all_splits:
        eps += load_all(a.demos, "heldout", a.max_per_cell, a.trim, sr)
    ds = DemoDataset(eps, a.chunk, a.state_mode)
    print(f"[train_fast] {len(eps)} episodes {len(ds)} frames loaded in {time.time() - t0:.0f}s", flush=True)
    hw = F.IMAGE_HW
    cfg = ACTConfig(
        input_features={f"observation.images.{c}": PolicyFeature(FeatureType.VISUAL, (3, hw[0], hw[1])) for c in F.CAMERAS}
        | {"observation.state": PolicyFeature(FeatureType.STATE, (F.STATE_DIM,)),
           "observation.environment_state": PolicyFeature(FeatureType.ENV, (len(F.TASKS),))},
        output_features={"action": PolicyFeature(FeatureType.ACTION, (7,))},
        chunk_size=a.chunk, n_action_steps=a.chunk, kl_weight=a.kl_weight, use_vae=bool(a.use_vae),
        optimizer_lr=a.lr, optimizer_lr_backbone=a.lr, device="cuda")
    st = stats(eps, rng)
    pre, post = make_pre_post_processors(cfg, dataset_stats=st)
    policy = ACTPolicy(cfg).to("cuda").train()
    opt_cfg = cfg.get_optimizer_preset()
    opt = opt_cfg.build(policy.get_optim_params())
    dl = torch.utils.data.DataLoader(ds, batch_size=a.batch, shuffle=True, num_workers=a.workers, drop_last=True,
                                     persistent_workers=True, prefetch_factor=4, pin_memory=True)
    meta = {"argv": sys.argv, "args": vars(a), "episodes": len(eps), "frames": len(ds),
            "trainer": "cove.vla.train_fast (LeRobot ACTPolicy + processors + AdamW preset, own data loader)"}
    (out / "train_meta.json").write_text(json.dumps(meta, indent=1))
    step, t1, logs = 0, time.time(), []
    while step < a.steps:
        for b in dl:
            b = pre(b)
            loss, info = policy.forward(b)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(policy.parameters(), opt_cfg.grad_clip_norm)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 500 == 0:
                r = {"step": step, "loss": float(loss), "grad_norm": float(gn),
                     **{k: float(v) for k, v in info.items() if np.isscalar(v) or hasattr(v, "item")},
                     "smp_s": round(500 * a.batch / (time.time() - t1), 1), "elapsed_h": round((time.time() - t0) / 3600, 3)}
                t1 = time.time()
                logs.append(r)
                print(json.dumps(r), flush=True)
            if step % a.save_every == 0 or step == a.steps:
                d = out / ("last" if step == a.steps else f"step{step:06d}") / "pretrained_model"
                policy.save_pretrained(d)
                pre.save_pretrained(d)
                post.save_pretrained(d)
                policy.train()
            if step >= a.steps:
                break
    (out / "train_log.json").write_text(json.dumps(logs))
    print(f"[train_fast] DONE {step} steps {(time.time() - t0) / 3600:.3f} h", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
