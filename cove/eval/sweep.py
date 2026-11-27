"""Gate-tuning sweeps (DECISIONS.md #18): a failed gate is a tuning problem first.

    python -m cove.eval.run --exp disturbance_recovery --sweep configs/sweeps/kill_test.yaml --backend isaac ...

Every variant runs the experiment on the VALIDATION split only (``eval_split: val``: val seed range,
labels/v*/val.jsonl) and writes ``<out>/<exp>__<variant>.json``; ``<out>/sweep_<gate>.json`` ranks them.
Then the chosen variant (best on validation) is run ONCE on the test split -> ``<out>/<exp>.json``
(``variant`` + ``chosen_on: val`` recorded). The gate table reads ``sweep_<gate>.json``:
fail + no completed sweep -> ``fail_pending_sweep``; fail after a completed sweep -> ``fail_after_sweep``
(stop and ask). A sweep that would exceed its GPU-hour / API-dollar budget stops early with
``stopped: "budget"`` (also stop and ask).

Variant knobs (``set:`` dotted keys):
- eval config paths, e.g. ``loop.n_frames``, ``loop.target_options`` (option-set size K)
- ``arbiter.<path>`` -> configs/arbiter.yaml, e.g. ``arbiter.prompt.n_frames``, ``arbiter.prompt.image_hw``,
  ``arbiter.prompt.stereo``, ``arbiter.model.readout_mode``, ``arbiter.switching.margin``,
  ``arbiter.lora.r``, ``arbiter.train.lr``, ``arbiter.train.max_steps``
- ``label.<field>`` -> q-hat label formula (cove/data LabelConfig, e.g. ``label.w_success``); relabels the
  data root into a per-variant label dir (states / branches are shared via symlinks)
Any ``arbiter.*`` knob other than ``arbiter.switching.*``, or a ``label.*`` knob, retrains the Arbiter through
the train hook (``cove.coevolve.trainers.LoraArbiterTrainer``; TinyArbiter on backend=mock).
If the method is SERVED (``methods.<m>.remote``, d3-mini in the Arbiter venv), such variants retrain through
``$COVE_ARB_PY -m cove.arbiter.train_lora --config <variant arbiter.yaml>`` and get their own
``cove.eval.arbiter_server`` on ``port_base + i`` for the variant's run (also for the final test run), so a
variant is never evaluated with the base server's model / prompt settings.
"""
from __future__ import annotations

import copy
import json
import os
import time
from pathlib import Path
from typing import Any, Callable

import yaml

GATE_DEFAULTS: dict[str, dict[str, Any]] = {
    "kill_test": {"experiment": "disturbance_recovery",
                  "metric": ["paired", "cove_arbiter - greedy_foresight", "success", "mean"], "maximize": True},
    "lora_beats_zero_shot": {"experiment": "calibration",
                             "metric": ["summary", "paired_top1", "cove_arbiter - zero_shot_d3", "mean"],
                             "maximize": True},
    "ece": {"experiment": "calibration", "metric": ["summary", "ece", "cove_arbiter", "choice"], "maximize": False},
    "corrupted_frames": {"experiment": "generalization",
                         "metric": ["summary", "corruption", "cove_arbiter", "worst_drop"], "maximize": False},
    "arbiter_latency": {"experiment": "latency", "metric": ["summary", "arbiter_p95_ms", "cove_arbiter"],
                        "maximize": False},
}
RETRAIN_PREFIXES = ("arbiter.prompt", "arbiter.model", "arbiter.lora", "arbiter.train", "label.")


def _get(d: Any, path: list) -> Any:
    for k in path:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def _nest(flat: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in flat.items():
        cur = out
        ps = k.split(".")
        for p in ps[:-1]:
            cur = cur.setdefault(p, {})
        cur[ps[-1]] = v
    return out


def variant_overrides(sets: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """Dotted knob dict -> eval-config overrides; also whether the Arbiter must be retrained."""
    ev, arb, lab = {}, {}, {}
    for k, v in (sets or {}).items():
        if k.startswith("arbiter."):
            arb[k[len("arbiter."):]] = v
        elif k.startswith("label."):
            lab[k[len("label."):]] = v
        else:
            ev[k] = v
    over = _nest(ev)
    if arb:
        over["arbiter_overrides"] = _nest(arb)
    if lab:
        over["label_overrides"] = lab
    retrain = any(k.startswith(RETRAIN_PREFIXES) for k in (sets or {}))
    return over, retrain


def _variant_data_root(src: Path, dst: Path) -> Path:
    """Shares states/branches of ``src`` (symlinks) with a private labels/ dir for relabeling."""
    dst.mkdir(parents=True, exist_ok=True)
    for p in src.iterdir():
        if p.name != "labels" and not (dst / p.name).exists():
            os.symlink(p.resolve(), dst / p.name)
    return dst


def _relabel(env: Any, root: Path) -> None:
    from cove.data.label import Labeler

    Labeler(env.library, env.data_cfg, str(root)).run()


def _retrain(env: Any, root: Path, out: Path, smoke: bool, method: str) -> dict[str, Any]:
    from cove.coevolve.trainers import LoraArbiterTrainer

    from .data_utils import labels_file

    tr, va = labels_file(root, "train"), labels_file(root, "val")
    if tr is None or not tr.read_text().strip():
        return {"skipped": "no train labels"}
    tiny = env.backend == "mock" or env.cfg["methods"].get(method, {}).get("model") == "tiny"
    t = LoraArbiterTrainer(arbiter_cfg=env.arbiter_cfg, tiny=tiny,
                           max_steps=3 if smoke else None,
                           overrides={"prompt": {"image_hw": [64, 64]}} if tiny else None)
    return t.train(tr, va if va is not None and va.read_text().strip() else None, out)


class _RemoteVariant:
    """Sweep variant of a SERVED Arbiter (``methods.<m>.remote``; d3-mini lives in the Arbiter venv, DECISIONS #14).

    Retrains (if needed) with ``$COVE_ARB_PY -m cove.arbiter.train_lora --config <variant arbiter.yaml>`` and
    serves the variant's checkpoint + prompt/model settings on its own port for the duration of the variant.
    Without this, a retrain/prompt variant would silently be evaluated with the base server's model.
    """

    def __init__(self, env: Any, method: str, vdir: Path, port: int):
        self.env, self.method, self.vdir, self.port = env, method, vdir, port
        self.proc = None
        self.py = os.environ.get("COVE_ARB_PY")
        if not self.py:
            raise RuntimeError("sweep variant of a served Arbiter needs $COVE_ARB_PY (the Arbiter venv python)")
        vdir.mkdir(parents=True, exist_ok=True)
        self.cfg_path = vdir / "arbiter.yaml"
        self.cfg_path.write_text(yaml.safe_dump(env.arbiter_cfg))

    def train(self, root: Path, out: Path, smoke: bool) -> dict[str, Any]:
        import subprocess

        from .data_utils import labels_file

        tr, va = labels_file(root, "train"), labels_file(root, "val")
        if tr is None or not tr.read_text().strip():
            return {"skipped": "no train labels"}
        cmd = [self.py, "-m", "cove.arbiter.train_lora", "--config", str(self.cfg_path), "--train", str(tr),
               "--out", str(out)] + (["--val", str(va)] if va is not None and va.read_text().strip() else []) + \
              (["--max-steps", "3"] if smoke else [])
        with open(self.vdir / "train.log", "a") as f:
            rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode
        if rc != 0:
            return {"error": f"train_lora exit {rc} (see {self.vdir / 'train.log'})"}
        return {"final_dir": str(out / "final"), "remote_train": True}

    def serve(self, checkpoint: str | None) -> str:
        from .arbiter_server import ServerProcess

        spec = self.env.cfg["methods"][self.method]
        host = str(spec["remote"]).rsplit(":", 1)[0]
        self.proc = ServerProcess(self.py, spec.get("model", "d3_lora"), self.port, checkpoint, str(self.cfg_path),
                                  self.env.backend, str(self.vdir / "server.log"), host).start()
        spec["remote"] = self.proc.address
        spec.setdefault("remote_timeout_s", 600.0)  # model load
        return self.proc.address

    def close(self) -> None:
        if self.proc is not None:
            self.proc.close()
        self.proc = None


def _needs_server(sets: dict[str, Any]) -> bool:
    """Knobs evaluated inside the Arbiter process (everything under arbiter.* except switching) or a retrain."""
    return any(k.startswith(RETRAIN_PREFIXES) for k in (sets or {}))


def run_sweep(sweep_path: str | Path, base_cfg: dict, backend: str, out: str | Path,
              make_env: Callable[..., Any], runners: dict[str, Callable], log: Callable[[str], None] = print
              ) -> Path:
    from .experiments import deep_merge, git_info

    sw = yaml.safe_load(Path(sweep_path).read_text()) or {}
    gate = sw.get("gate", "kill_test")
    d = {**GATE_DEFAULTS.get(gate, {}), **{k: v for k, v in sw.items() if k in ("experiment", "metric", "maximize")}}
    exp, metric, maximize = d["experiment"], list(d["metric"]), bool(d.get("maximize", True))
    budget = sw.get("budget", {})
    max_gpu_h, max_usd = float(budget.get("max_gpu_hours", 12)), float(budget.get("max_api_usd", 5))
    method = sw.get("method", base_cfg.get("gates", {}).get("method", "cove_arbiter"))
    out = Path(out)
    smoke = bool(base_cfg.get("smoke"))
    rows, spent_h, spent_usd, stopped = [], 0.0, 0.0, None
    from cove.planner import BudgetLedger

    ledger = BudgetLedger()  # shared API ledger: planner / author spend of each variant
    variants = sw.get("variants", [{"name": "base", "set": {}}])[: int(budget.get("max_variants", 50))]
    for v in variants:
        name = str(v["name"])
        over, retrain = variant_overrides(v.get("set", {}))
        cfg = deep_merge(base_cfg, deep_merge(over, {"eval_split": "val", "variant": name}))
        t0, usd0 = time.time(), ledger.spent
        env = make_env(cfg, backend, out, log=log)
        train = None
        rv = None
        if env.cfg["methods"].get(method, {}).get("remote") and _needs_server(v.get("set", {})):
            rv = _RemoteVariant(env, method, out / "variants" / name, int(sw.get("port_base", 6100)) + len(rows))
        if retrain and cfg.get("data_root"):
            root = Path(cfg["data_root"])
            if "label_overrides" in over:
                root = _variant_data_root(root, out / "variants" / name / "data")
                _relabel(env, root)
                env.cfg["data_root"] = str(root)
            adir = out / "variants" / name / "arbiter"
            train = rv.train(root, adir, smoke) if rv is not None else _retrain(env, root, adir, smoke, method)
            if train.get("final_dir"):
                env.cfg["methods"][method]["checkpoint"] = train["final_dir"]
        if rv is not None:
            rv.serve(env.cfg["methods"][method].get("checkpoint"))
        try:
            p = runners[exp](env)
        finally:
            if rv is not None:
                rv.close()
        res = json.loads(Path(p).read_text())
        hours = (time.time() - t0) / 3600.0
        usd = ledger.spent - usd0
        spent_h += hours
        spent_usd += usd
        rows.append({"variant": name, "set": v.get("set", {}), "metric": _get(res, metric), "result": str(p),
                     "api_usd": usd, "retrained": bool(train and train.get("final_dir")), "train": train,
                     "hours": hours, "checkpoint": env.cfg["methods"].get(method, {}).get("checkpoint"),
                     "served_variant": rv is not None, "arbiter_cfg": str(rv.cfg_path) if rv is not None else None})
        log(f"[sweep] {gate} {name}: {'/'.join(map(str, metric))} = {rows[-1]['metric']}")
        if spent_h > max_gpu_h or spent_usd > max_usd:
            stopped = "budget"
            break
    scored = [r for r in rows if isinstance(r["metric"], (int, float)) and r["metric"] == r["metric"]]
    best = (max if maximize else min)(scored, key=lambda r: r["metric"]) if scored else None
    final = None
    if best is not None and sw.get("final", True) and stopped is None:
        over, _ = variant_overrides(best["set"])
        cfg = deep_merge(base_cfg, deep_merge(over, {"eval_split": "test", "variant": None}))
        env = make_env(cfg, backend, out, log=log)
        if best.get("checkpoint"):
            env.cfg["methods"][method]["checkpoint"] = best["checkpoint"]
        rv = None
        if env.cfg["methods"].get(method, {}).get("remote") and _needs_server(best["set"]):
            rv = _RemoteVariant(env, method, out / "variants" / f"{best['variant']}__test",
                                int(sw.get("port_base", 6100)) + 99)
            rv.serve(env.cfg["methods"][method].get("checkpoint"))
        try:
            p = runners[exp](env)  # the ONE test-split run, with the variant chosen on validation
        finally:
            if rv is not None:
                rv.close()
        r = json.loads(Path(p).read_text())
        r.update(chosen_variant=best["variant"], chosen_on="val", sweep=str(out / f"sweep_{gate}.json"))
        Path(p).write_text(json.dumps(r, indent=1, default=str))
        final = {"variant": best["variant"], "result": str(p), "metric_test": _get(r, metric)}
    summary = {"schema": "cove.eval.sweep/v1", "gate": gate, "experiment": exp, "metric": metric,
               "maximize": maximize, "backend": backend, "smoke": smoke, "split": "val",
               "completed": stopped is None and len(rows) == len(variants), "stopped": stopped,
               "ranked": sorted(scored, key=lambda r: r["metric"], reverse=maximize) +
               [r for r in rows if r not in scored], "chosen": best["variant"] if best else None, "final": final,
               "cost": {"hours": spent_h, "api_usd": spent_usd, "max_gpu_hours": max_gpu_h, "max_api_usd": max_usd,
                        "note": "hours = wall time of the sweep (GPU-hours on the remote); API from the ledger"},
               "git": git_info(), "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "sweep_file": str(sweep_path)}
    path = out / f"sweep_{gate}.json"
    path.write_text(json.dumps(summary, indent=1, default=str))
    log(f"[sweep] wrote {path} (chosen {summary['chosen']}, completed={summary['completed']})")
    return path


def load_sweeps(results: Any) -> dict[str, dict]:
    """gate -> sweep summary from result dirs/files."""
    paths: list[Path] = []
    for r in ([results] if isinstance(results, (str, Path)) else list(results)):
        p = Path(r)
        paths += sorted(p.glob("sweep_*.json")) if p.is_dir() else ([p] if p.name.startswith("sweep_") else [])
    out = {}
    for p in paths:
        try:
            d = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        if d.get("schema", "").startswith("cove.eval.sweep"):
            d["_path"] = str(p)
            out[d["gate"]] = d
    return out
