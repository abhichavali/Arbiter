"""Offline evaluation of one Arbiter model on a labeled VAL file, and paired comparison of several.

The published round-two numbers (r2a val top-1 .381, r2b .448) are ``train_lora``'s end-of-run ``evaluate``: every
row of ``r2/labels/v13_k1_proprio/val.jsonl`` (1,232 rows; r2b's r2m_b val file is the same rows with absolute frame
paths), deterministic presentation (all options, input order), batch size 2, no autocast, temperatures refit on that
same val set (top-1 and regret do not depend on them). ``run`` repeats exactly that collection for any model
(d3-mini zero-shot, r2a, r2b, d1 zero-shot, d1 fine-tuned) and reports several calibration variants:

- ``raw``              temperature 1 on the model's logits;
- ``shipped``          zero-shot only: the checkpoint's own calibration (d1: calibration.json temperature + the
                       multiple-choice table, i.e. ``system_one``'s answers; d3: decision_config ``temperature``);
- ``saved``            the adapter's ``temperatures.json`` (fitted by train_lora on this val set: the published numbers);
- ``refit_insample``   per-question temperatures fitted on all rows here (in-sample, optimistic for ECE);
- ``refit_crossfit``   2-fold by episode: fitted on the other half's episodes (honest calibration estimate).

Metrics: choice top-1 (ties count), mean regret, choice Brier and ECE (all presented options), and Brier / ECE /
acc@0.5 of on_track, goal_reached, no_option, each with a 95% bootstrap CI over EPISODES (rows of one episode are
correlated). Per-row arrays go to ``<out>.npz`` for ``compare`` (paired, same rows, episode bootstrap).

    # d1 venv (LiquidAI d1-2B)
    python -m cove.arbiter.offline_eval run --config configs/d1/arbiter_d1_zeroshot.yaml --val VAL --zero-shot \\
        --name d1_zeroshot --out $COVE_RUNS/d1/offline/d1_zeroshot.json
    python -m cove.arbiter.offline_eval run --config configs/d1/arbiter_d1_b1.yaml --val VAL \\
        --adapter $COVE_RUNS/arbiter/d1_lora_r16_b1/final --name d1_b1 --out .../d1_b1.json
    # d3 venv (transformers 5.17, fla)
    python -m cove.arbiter.offline_eval run --config configs/arbiter_v4b.yaml --val VAL \\
        --adapter $COVE_RUNS/arbiter/lora_r16_r2a/final --name r2a --out .../r2a.json
    python -m cove.arbiter.offline_eval run --config configs/arbiter_v4b.yaml --val VAL --zero-shot --name d3_zeroshot ...
    # any venv
    python -m cove.arbiter.offline_eval compare --ref d1_b1 --out .../compare.json .../*.json
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

YN = ("on_track", "goal_reached", "no_option")


def _md5(path: str | Path | None) -> str | None:
    if not path or not Path(path).is_file():
        return None
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def episode_of(state_id: str) -> str:
    return state_id.rsplit("_t", 1)[0]


# --------------------------------------------------------------------------- metrics with episode bootstrap
def metric_table(q, qh, mask, yn, yy, yv) -> dict:
    """name -> fn(row indices) -> float, over one set of probabilities."""
    from cove.eval import metrics as M

    fns = {
        "top1": lambda i: M.top1_accuracy(q[i], qh[i], mask[i]),
        "regret": lambda i: float(np.mean(M.regret(q[i], qh[i], mask[i]))),
        "choice_brier": lambda i: M.brier(q[i], qh[i], mask[i]),
        "choice_ece": lambda i: M.ece(q[i], qh[i], mask[i]),
    }
    for j, k in enumerate(YN):
        fns[f"{k}_brier"] = (lambda j: lambda i: M.brier(yn[i, j], yy[i, j], yv[i, j]))(j)
        fns[f"{k}_ece"] = (lambda j: lambda i: M.ece(yn[i, j], yy[i, j], yv[i, j]))(j)
        fns[f"{k}_acc"] = (lambda j: lambda i: (float(np.mean((yn[i, j][yv[i, j]] > 0.5) == (yy[i, j][yv[i, j]] > 0.5)))
                                                if yv[i, j].any() else float("nan")))(j)
    return fns


def cluster_bootstrap(fns: dict, groups: np.ndarray, n_boot: int = 1000, seed: int = 0) -> dict:
    """Point value and 95% percentile CI of every fn, resampling whole groups (episodes) with replacement."""
    uniq = np.unique(groups)
    members = [np.flatnonzero(groups == g) for g in uniq]
    full = np.arange(len(groups))
    out = {k: {"value": float(f(full))} for k, f in fns.items()}
    rng = np.random.default_rng(seed)
    reps = {k: [] for k in fns}
    for _ in range(n_boot):
        idx = np.concatenate([members[g] for g in rng.integers(0, len(uniq), len(uniq))])
        for k, f in fns.items():
            reps[k].append(f(idx))
    for k, v in reps.items():
        a = np.asarray(v, float)
        a = a[np.isfinite(a)]
        out[k]["ci95"] = [float(np.quantile(a, 0.025)), float(np.quantile(a, 0.975))] if a.size else [float("nan")] * 2
    return out


def paired_bootstrap(fa: dict, fb: dict, groups: np.ndarray, n_boot: int = 1000, seed: int = 0) -> dict:
    """a - b for every shared metric, same resampled episodes for both."""
    uniq = np.unique(groups)
    members = [np.flatnonzero(groups == g) for g in uniq]
    full = np.arange(len(groups))
    keys = [k for k in fa if k in fb]
    out = {k: {"diff": float(fa[k](full) - fb[k](full))} for k in keys}
    rng = np.random.default_rng(seed)
    reps = {k: [] for k in keys}
    for _ in range(n_boot):
        idx = np.concatenate([members[g] for g in rng.integers(0, len(uniq), len(uniq))])
        for k in keys:
            reps[k].append(fa[k](idx) - fb[k](idx))
    for k in keys:
        a = np.asarray(reps[k], float)
        a = a[np.isfinite(a)]
        out[k]["ci95"] = [float(np.quantile(a, 0.025)), float(np.quantile(a, 0.975))] if a.size else [float("nan")] * 2
    return out


# --------------------------------------------------------------------------- calibration variants
def _softmax_rows(s: np.ndarray, mask: np.ndarray) -> np.ndarray:
    s = np.where(mask, s, -np.inf)
    s = s - s.max(-1, keepdims=True)
    e = np.exp(s)
    return np.where(mask, e / e.sum(-1, keepdims=True), 0.0)


def crossfit(ls, groups: np.ndarray, objective: str, folds: int = 2, seed: int = 0):
    """Per-question temperatures fitted on the other folds' episodes, applied to each fold."""
    from .calibration import LogitSet, apply_temperatures, fit_temperatures

    uniq = np.unique(groups)
    rng = np.random.default_rng(seed)
    fold_of = dict(zip(uniq, rng.permutation(len(uniq)) % folds))
    f = np.array([fold_of[g] for g in groups])
    q = np.zeros_like(ls.choice, dtype=np.float64)
    yn = np.zeros_like(ls.yesno, dtype=np.float64)
    temps = []

    def sub(rows):
        return LogitSet(choice=ls.choice[rows], mask=ls.mask[rows], q=ls.q[rows], yesno=ls.yesno[rows],
                        yesno_y=ls.yesno_y[rows], yesno_valid=ls.yesno_valid[rows], q_mode=ls.q_mode)

    for k in range(folds):
        test, train = f == k, f != k
        t = fit_temperatures(sub(train), objective)
        temps.append(t)
        qk, ynk = apply_temperatures(sub(test), t)
        q[test], yn[test] = qk, ynk
    return q, yn, temps


def variants(ls, groups: np.ndarray, *, saved: dict | None, shipped, objective: str = "nll") -> dict:
    """name -> (q, yesno probs, temperatures or description)."""
    from .calibration import apply_temperatures, fit_temperatures

    out = {"raw": (*apply_temperatures(ls, {}), {})}
    if shipped is not None:
        out["shipped"] = shipped
    if saved:
        out["saved"] = (*apply_temperatures(ls, saved), saved)
    t = fit_temperatures(ls, objective)
    out["refit_insample"] = (*apply_temperatures(ls, t), t)
    q, yn, ts = crossfit(ls, groups, objective)
    out["refit_crossfit"] = (q, yn, {"folds": ts})
    return out


# --------------------------------------------------------------------------- run
def build(kind: str, cfg: dict, args):
    """(model, q_mode, shipped_fn | None, info)."""
    m = cfg.get("model", {})
    if kind == "d1":
        from .model_d1 import d1_from_config, tiny_d1_adapter

        readout = args.readout or m.get("readout", "multiple")
        q_mode = "softmax" if readout == "softmax" else "sigmoid"
        if getattr(args, "tiny_d1", None):  # CPU tests: random tiny LFM3 text model over the d1 source files
            model = tiny_d1_adapter(*args.tiny_d1, readout=readout, q_mode=q_mode)
            model.repo, model.revision = "tiny", None
            if args.adapter:
                model.load_lora(args.adapter)
        else:
            model = d1_from_config(cfg, lora_dir=args.adapter, calibration="raw", readout=readout, q_mode=q_mode,
                                   compile=False)
        if getattr(args, "choice_permutations", None):  # N1: in-pass permutation ensemble (inference only)
            model.set_choice_permutations(args.choice_permutations, args.permutation_mean)
        info = {"repo": model.repo, "revision": model.revision, **model.meta,
                "shipped_temperature": model.shipped.temperature}
        shipped = None
        if not args.adapter:
            sc = model.shipped

            def shipped(ls):
                if readout == "multiple":
                    q = np.where(ls.mask, sc.multiple_probs(ls.choice), 0.0)
                else:
                    q = _softmax_rows(ls.choice / sc.temperature, ls.mask)
                return q, sc.yesno_probs(ls.yesno), {"temperature": sc.temperature,
                                                    "multiple_table": readout == "multiple"}
        return model, model.q_mode, shipped, info
    if kind == "glide":  # fastino GLiDE-2B (cove/arbiter/model_glide.py, docs/GLIDE_NOTES.md)
        from .model_glide import glide_from_config, tiny_glide_adapter

        zero = not args.adapter
        q_mode = m.get("q_mode") or ("softmax" if zero else "sigmoid")
        if getattr(args, "tiny_glide", None):  # CPU tests: random tiny Qwen3.5 over the GLiDE source files
            model = tiny_glide_adapter(args.tiny_glide, q_mode=q_mode, vision=bool(m.get("vision", True)))
            model.repo, model.revision = "tiny", None
            if args.adapter:
                model.load_lora(args.adapter)
        else:
            model = glide_from_config(cfg, lora_dir=args.adapter, calibration="raw", q_mode=q_mode)
        info = {"repo": model.repo, "revision": model.revision, "model_dir": getattr(model, "model_dir", None),
                **model.meta}
        shipped = None
        if zero:
            t = model.temperature

            def shipped(ls):
                if q_mode == "softmax":
                    q = _softmax_rows(ls.choice / t, ls.mask)
                else:
                    q = np.where(ls.mask, 1.0 / (1.0 + np.exp(-ls.choice / t)), 0.0)
                return q, 1.0 / (1.0 + np.exp(-ls.yesno / t)), {"temperature": t}
        return model, model.q_mode, shipped, info
    if kind == "d3":
        from .model import D3MiniAdapter

        zero = not args.adapter
        model = D3MiniAdapter.from_pretrained(m.get("repo", "vllm-sr/d3-mini"), revision=m.get("revision"),
                                              lora_dir=args.adapter, device=m.get("device", "cuda:0"),
                                              readout_mode="per_question" if zero else m.get("readout_mode", "packed"),
                                              q_mode="softmax" if zero else None, cache_dir=m.get("cache_dir"))
        info = {"repo": m.get("repo"), "revision": m.get("revision"), "readout_mode": model.encoder.readout_mode,
                "temperature0": getattr(model, "temperature0", 1.0)}
        shipped = None
        if zero:
            from .calibration import apply_temperatures

            t0 = float(getattr(model, "temperature0", 1.0))

            def shipped(ls):
                return (*apply_temperatures(ls, {k: t0 for k in ("choice",) + YN}), {"temperature0": t0})
        return model, model.q_mode, shipped, info
    raise ValueError(f"kind must be d1, d3 or glide, not {kind!r}")


def run(args) -> dict:
    import yaml

    from .calibration import collect_logits, load_temperatures
    from .dataset import LabeledDataset
    from .train_lora import prompt_config

    if "test" in Path(args.val).name.lower():
        raise SystemExit("[offline_eval] refusing: this script is for the validation split only")
    cfg = yaml.safe_load(Path(args.config).read_text()) or {}
    kind = args.kind or cfg.get("model", {}).get("kind", "d3")
    pcfg = prompt_config(cfg)
    ds = LabeledDataset(args.val, pcfg)
    if any(ex.split != "val" for ex, _ in ds.items):
        raise SystemExit("[offline_eval] refusing: rows outside the val split in " + str(args.val))
    if args.limit:
        ds.items = ds.items[: args.limit]
    present_perm = None
    if getattr(args, "present_shuffle", None):  # N1 two-pass variant: every row's options in a fixed shuffled order
        from .model_d1 import choice_permutation

        orig_get = ds.get
        Kx = max(len(ex.options) for ex, _ in ds.items)
        present_perm = np.full((len(ds.items), Kx), -1, np.int64)
        for i, (ex, _) in enumerate(ds.items):
            if len(ex.options) > pcfg.max_options:
                raise SystemExit("--present-shuffle needs every row to show all its options (K <= max_options)")
            present_perm[i, :len(ex.options)] = choice_permutation(len(ex.options), args.present_shuffle)

        def shuffled_get(i, rng=None):
            ex, cur = ds.items[i]
            pi = [int(j) for j in present_perm[i] if j >= 0]
            ds.items[i] = (replace(ex, options=[ex.options[j] for j in pi], q_hat=np.asarray(ex.q_hat)[pi]), cur)
            try:
                return orig_get(i, rng)
            finally:
                ds.items[i] = (ex, cur)

        ds.get = shuffled_get
    if args.images != "normal":  # diagnostic only: does the model use the frames? (text, options, labels unchanged)
        real = ds.images

        def grey(ex, *a):
            return [np.full_like(im, 128) for im in real(ex, *a)]

        ds.images = grey
    t0 = time.time()
    model, q_mode, shipped_fn, info = build(kind, cfg, args)
    load_s = time.time() - t0
    t1 = time.time()
    n_tok = []
    enc = getattr(model, "encode", None)
    if kind == "d1" and enc is not None:  # tokens per packed state (N1 / LFM3 options change it)
        def counting(prompts, _enc=enc):
            b = _enc(prompts)
            n_tok.extend(len(s[2]) for s in b.seqs)
            return b
        model.encode = counting
    ls = collect_logits(model, ds.batches(args.bs, None, shuffle=False, augment=False), q_mode)
    collect_s = time.time() - t1
    ids = [ex.state_id for ex, _ in ds.items]
    groups = np.array([episode_of(s) for s in ids])
    saved = None
    if args.adapter and (Path(args.adapter) / "temperatures.json").exists():
        saved = load_temperatures(Path(args.adapter) / "temperatures.json")
    if args.temps:
        saved = load_temperatures(args.temps)
    shipped = shipped_fn(ls) if shipped_fn else None
    var = variants(ls, groups, saved=saved, shipped=shipped, objective=args.objective)
    primary = "saved" if saved else ("shipped" if shipped is not None else "raw")
    res = {"name": args.name, "kind": kind, "images": args.images, "zero_shot": not args.adapter, "adapter": args.adapter,
           "adapter_md5": _md5(Path(args.adapter) / "adapter.safetensors") if args.adapter else None,
           "config": args.config, "val": str(args.val), "val_md5": _md5(args.val), "n_rows": len(ids),
           "n_episodes": int(len(np.unique(groups))), "q_mode": q_mode, "model": info, "primary": primary,
           "prompt": {k: (list(v) if isinstance(v, tuple) else v) for k, v in pcfg.__dict__.items()},
           "batch_size": args.bs, "n_boot": args.n_boot, "seconds": {"load": load_s, "collect": collect_s},
           "variants": {}}
    if n_tok:
        res["tokens_per_state"] = {"mean": float(np.mean(n_tok)), "p50": float(np.median(n_tok)),
                                   "max": int(np.max(n_tok)), "n": len(n_tok)}
    arrays = {"state_ids": np.array(ids), "choice_logits": ls.choice, "mask": ls.mask, "q_hat": ls.q,
              "yesno_logits": ls.yesno, "yesno_y": ls.yesno_y, "yesno_valid": ls.yesno_valid}
    if present_perm is not None:  # presented position j = original option present_perm[row, j]
        arrays["present_perm"] = present_perm
        res["present_shuffle"] = int(args.present_shuffle)
    members = getattr(model, "last_members", None)
    if members:  # N1: the other mean of the same M reads (post-affine scores), scored with the same temperatures
        alt = "logit" if getattr(model, "permutation_mean", "prob") == "prob" else "prob"
        Kx = ls.choice.shape[1]
        s = np.concatenate([np.pad(x, ((0, 0), (0, 0), (0, Kx - x.shape[2]))) for x in members], axis=1)
        if alt == "logit":
            sc = s.mean(0)
        else:
            p = np.clip((1 / (1 + np.exp(-s))).mean(0), 1e-7, 1 - 1e-7)
            sc = np.log(p) - np.log1p(-p)
        from .calibration import apply_temperatures

        ls_alt = replace(ls, choice=np.where(ls.mask, sc, 0.0))
        q_alt, yn_alt = apply_temperatures(ls_alt, saved or {})
        var[f"{'saved' if saved else 'raw'}_{alt}mean"] = (q_alt, yn_alt, saved or {})
        arrays["choice_members"] = s
    for name, (q, yn, temps) in var.items():
        fns = metric_table(q, ls.q, ls.mask, yn, ls.yesno_y, ls.yesno_valid)
        res["variants"][name] = {"temperatures": temps,
                                 "metrics": cluster_bootstrap(fns, groups, args.n_boot, args.seed)}
        arrays[f"q_{name}"], arrays[f"yn_{name}"] = q, yn
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out.with_suffix(".npz"), **arrays)
    res["npz"] = str(out.with_suffix(".npz"))
    out.write_text(json.dumps(res, indent=2, default=float))
    p = res["variants"][primary]["metrics"]
    print(f"[offline_eval] {args.name}: n={len(ids)} primary={primary} top1 {p['top1']['value']:.3f} "
          f"{p['top1']['ci95']} regret {p['regret']['value']:.3f} choice brier {p['choice_brier']['value']:.4f} "
          f"ece {p['choice_ece']['value']:.3f} -> {out}", flush=True)
    return res


# --------------------------------------------------------------------------- compare
def _load(path: str) -> tuple[dict, dict]:
    res = json.loads(Path(path).read_text())
    z = np.load(res["npz"], allow_pickle=False)
    return res, {k: z[k] for k in z.files}


def compare(args) -> dict:
    runs = [_load(p) for p in args.results]
    names = [r["name"] for r, _ in runs]
    ref = args.ref or names[0]
    if ref not in names:
        raise SystemExit(f"--ref {ref!r} not among {names}")
    common = set(runs[0][1]["state_ids"].tolist())
    for _, a in runs[1:]:
        common &= set(a["state_ids"].tolist())
    common = sorted(common)
    out = {"ref": ref, "n_common_rows": len(common), "runs": {}, "paired_vs_ref": {}}
    fns = {}
    for (r, a) in runs:
        pos = {s: i for i, s in enumerate(a["state_ids"].tolist())}
        idx = np.array([pos[s] for s in common])
        v = args.variant or r["primary"]
        if f"q_{v}" not in a:
            v = r["primary"]
        q, yn = a[f"q_{v}"][idx], a[f"yn_{v}"][idx]
        fns[r["name"]] = metric_table(q, a["q_hat"][idx], a["mask"][idx], yn, a["yesno_y"][idx],
                                      a["yesno_valid"][idx])
        out["runs"][r["name"]] = {"variant": v, "n_rows_own": int(len(a["state_ids"])), "zero_shot": r["zero_shot"],
                                  "kind": r["kind"], "adapter_md5": r.get("adapter_md5"),
                                  "val_md5": r.get("val_md5")}
    groups = np.array([episode_of(s) for s in common])
    # same labels on the common rows (guards against mixing val files)
    base = runs[0][1]
    pos0 = {s: i for i, s in enumerate(base["state_ids"].tolist())}
    i0 = np.array([pos0[s] for s in common])
    for (r, a) in runs[1:]:
        pos = {s: i for i, s in enumerate(a["state_ids"].tolist())}
        i1 = np.array([pos[s] for s in common])
        if not np.allclose(np.where(base["mask"][i0], base["q_hat"][i0], 0),
                           np.where(a["mask"][i1], a["q_hat"][i1], 0)):
            raise SystemExit(f"labels differ between {names[0]} and {r['name']} on common rows")
    for name in names:
        if name == ref:
            continue
        out["paired_vs_ref"][f"{name} - {ref}"] = paired_bootstrap(fns[name], fns[ref], groups, args.n_boot, args.seed)
    full = np.arange(len(common))
    out["table"] = {n: {k: float(f(full)) for k, f in fns[n].items()} for n in names}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2, default=float))
    cols = ("top1", "regret", "choice_brier", "choice_ece", "on_track_brier", "goal_reached_brier", "no_option_brier")
    print("model".ljust(24) + "".join(c[:14].rjust(15) for c in cols))
    for n in names:
        print(n.ljust(24) + "".join(f"{out['table'][n][c]:15.4f}" for c in cols))
    for k, v in out["paired_vs_ref"].items():
        print(f"{k}: top1 {v['top1']['diff']:+.3f} {v['top1']['ci95']}  regret {v['regret']['diff']:+.4f} "
              f"{v['regret']['ci95']}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--config", required=True)
    r.add_argument("--val", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--name", required=True)
    r.add_argument("--kind", default=None, choices=["d1", "d3", "glide"], help="default: the config's model.kind (else d3)")
    r.add_argument("--adapter", default=None, help="LoRA dir (final/ or best/); none = zero-shot")
    r.add_argument("--zero-shot", action="store_true", help="explicit: no adapter")
    r.add_argument("--readout", default=None, choices=["multiple", "softmax", "oaq"], help="d1 only")
    r.add_argument("--temps", default=None, help="temperatures.json to use as 'saved' (default: the adapter's)")
    r.add_argument("--objective", default="nll", choices=["nll", "brier"])
    r.add_argument("--bs", type=int, default=2)
    r.add_argument("--limit", type=int, default=None)
    r.add_argument("--n-boot", type=int, default=1000)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--choice-permutations", type=int, default=None, help="d1 only, N1: M copies of the choice question")
    r.add_argument("--permutation-mean", default="prob", choices=["prob", "logit"], help="d1 only, N1")
    r.add_argument("--present-shuffle", type=int, default=None,
                   help="N1 two-pass: present every row's options in the fixed shuffle m (choice_permutation(K, m))")
    r.add_argument("--images", default="normal", choices=["normal", "grey"], help="diagnostic: grey = frames -> 128")
    r.add_argument("--tiny-d1", nargs=2, metavar=("SRC_DIR", "TOKENIZER_DIR"), default=None, help=argparse.SUPPRESS)
    r.add_argument("--tiny-glide", default=None, metavar="SRC_DIR", help=argparse.SUPPRESS)
    c = sub.add_parser("compare")
    c.add_argument("results", nargs="+")
    c.add_argument("--out", required=True)
    c.add_argument("--ref", default=None)
    c.add_argument("--variant", default=None, help="calibration variant for every run (default: each run's primary)")
    c.add_argument("--n-boot", type=int, default=1000)
    c.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    if args.cmd == "run":
        if args.zero_shot and args.adapter:
            ap.error("--zero-shot and --adapter are exclusive")
        run(args)
    else:
        compare(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
