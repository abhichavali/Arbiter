"""LiquidAI d1-2B as the Arbiter: zero-shot (its own System One readout) and LoRA fine-tuning.

Same head interface as :class:`cove.arbiter.model.D3MiniAdapter` (``encode`` -> batch, ``forward`` -> HeadOutput,
``add_lora`` / ``save_lora`` / ``load_lora`` / ``merge_lora`` / ``enable_gradient_checkpointing``), so ``train_lora``,
``calibration``, ``VLMArbiter``, ``bench_latency`` and the eval harness take it unchanged. See docs/D1_NOTES.md.

How d1 answers (verified from the repo source at revision ``D1_REVISION``: runner.py, prompt.py, attention.py, slots.py)
--------------------------------------------------------------------------------------------------------------------
- ChatML prompt: ``<bos><|im_start|>user\\n<media markup><state>\\n\\n\\nQUESTION:\\n<question block><|im_end|>\\n
  <|im_start|>assistant\\n<think></think>`` and the answer is read at "answer slots" (no token is generated).
- ``d1_attention: set`` (config.json): one state, then up to ``d1_set_size`` (16) questions packed after it, each
  ending at its own slot(s). Full-attention layers: the state reads everything, a question reads the state and itself;
  conv and sliding-window layers stay causal over the packed row (``attention.pack_set`` / ``Sees``).
- A slot's answer = softmax over the max log-prob of each option's token forms (``prompt.readout``).
  ``noul``: forms yes/Yes/YES vs no/No/NO -> P(yes), through the shipped temperature (calibration.json ``default``
  1.337; no per-bucket temperatures). ``choice`` with ``multiple: true``: one ``"name":`` marker slot per option
  after the assistant header, each a yes/no read, UNtempered (a "typed" answer), then the ``multiple`` table of
  calibration.json (``api.answer``). Plain ``choice``: one slot over option codes A, B, ... (tempered).

Mapping (ours)
--------------
ONE packed sequence per state: the state, then ``[choice (multiple: true, K options), on_track, goal_reached,
no_option]`` (4 questions <= set_size 16, so one forward). The K per-option P(yes) of the native multiple-choice
question are exactly the independent per-option probabilities of the d3 recipe's ``sigmoid`` q mode, so zero-shot
and fine-tuned use the same native layout. Logits handed to the rest of the code are ``max log p(yes forms) -
max log p(no forms)`` at each slot (the log-sum-exp cancels), i.e. sigmoid(logit) == the runtime's untempered P(yes).

The runtime code is the checkpoint's own (``trust_remote_code``): sequence building (``SystemOne._sequences``),
masks (``attention.state_attention``) and media (``media.Reader``) are called, not copied, so the layout cannot drift.
We re-implement only the readout (differentiable, fp32 by default, the LM head applied to the read tokens only).
"""
from __future__ import annotations

import importlib
import importlib.util
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from cove.core.types import Option

from .heads import YESNO, HeadOutput, QMode
from .model import LRU, image_key
from .prompt import HAPPENING_CLASSES, HAPPENING_INSTRUCTIONS, YESNO_QUESTIONS, ArbiterPrompt, option_text

D1_REPO = "LiquidAI/d1-2B"
# main at 2026-12-03, the revision whose source docs/D1_NOTES.md describes (pinned so the prompt cannot change).
D1_REVISION = "8d1a2371d74692795ed438fef5c425f2978c80f0"
# Every linear of the LFM3 text backbone: attention q/k/v/o (6 full + 5 sliding layers), the gated short
# convolutions' in_proj (B, C, x) and out_proj (13 conv layers), and the SwiGLU MLP w1/w3/w2 (all 24 layers).
# Not: the per-head output gate gate_proj (2048 -> 16, smaller than the rank), the depthwise conv kernel (7 taps),
# norms, embeddings / tied LM head, the vision tower and the projector (as d3: language model only).
D1_LORA_TARGETS = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|in_proj|out_proj|w1|w2|w3)$"

D1_CHOICE_INSTRUCTIONS = (
    "The pictures are the robot's head-camera frames, oldest first. For each option: if the robot ran it now, "
    "would it succeed and make progress toward the subgoal?"
)
D1_CHOICE_SINGLE_INSTRUCTIONS = (
    "The pictures are the robot's head-camera frames, oldest first. Which option should the robot run now to make "
    "progress toward the subgoal? Pick the option most likely to succeed from the current state."
)
READOUTS = ("multiple", "softmax", "oaq")  # oaq = N2, option-as-question: one yes/no question per option
D1_OAQ_INSTRUCTIONS = ("The pictures are the robot's head-camera frames, oldest first. If the robot started this option "
                       "now, would it succeed and make progress toward the subgoal? Option {name}: {text}")
D1_OAQ_CRITERIA = {"true": "it would succeed and make progress", "false": "it would fail or not help"}
VARIANT_DEFAULTS = {"yesno_context": "none", "question_order": "choice_first",  # adapters saved before the sweep
                    "happening_question": False}
CALIBRATIONS = ("raw", "shipped")


def _torch():
    import torch

    return torch


# ==========================================================================
# Prompt mapping (pure python: unit-tested without the model)
# ==========================================================================
def option_name(o: Option) -> str:
    """Short call-like name of an option, e.g. ``grasp(obj=mug_0)``: the key of the multiple-choice criteria and the
    text of its answer marker (``"grasp(obj=mug_0)":``)."""
    args = ", ".join(f"{k}={v}" for k, v in (o.params or {}).items())
    return f"{o.skill}({args})".replace("\n", " ")


def option_names(options: Sequence[Option]) -> list[str]:
    """Distinct names (d1 needs distinct single-line markers); duplicates get ``#2``, ``#3`` ..."""
    out, seen = [], {}
    for o in options:
        n = option_name(o)
        seen[n] = seen.get(n, 0) + 1
        out.append(n if seen[n] == 1 else f"{n} #{seen[n]}")
    return out


def _strip_yes_no(text: str) -> str:
    for head in ("Yes: ", "No: "):
        if text.startswith(head):
            return text[len(head):]
    return text


def d1_state(p: ArbiterPrompt, names: Sequence[str], option_list: str = "names") -> str:
    """The d1 state: the prompt's State block (goal, subgoal, currently running, frames line, optional Robot line),
    the running option tagged with its name, and the available options by name (``option_list``: names | full | none).
    """
    state = p.question("choice").state
    if p.current_option_id is not None and p.current_option_id in p.option_ids:
        cur = names[p.option_ids.index(p.current_option_id)]
        state = state.replace("Currently running: ", f"Currently running: {cur}: ", 1)
    if option_list == "names":
        state += "\nAvailable options:\n" + "\n".join(f"- {n}" for n in names)
    elif option_list == "full":
        state += "\nAvailable options:\n" + "\n".join(f"- {n}: {option_text(o)}" for n, o in zip(names, p.options))
    elif option_list != "none":
        raise ValueError(f"option_list must be names | full | none, not {option_list!r}")
    return state


YESNO_CONTEXTS = ("none", "done_when")
QUESTION_ORDERS = ("choice_first", "yesno_first")


def _yesno_context(p: ArbiterPrompt, names: Sequence[str]) -> str:
    """variant ``done_when``: the subgoal and the running option's done-when, repeated inside the on_track and
    goal_reached questions (they are also in the state)."""
    cur = next((o for o in p.options if o.id == p.current_option_id), None)
    run = (f"The running option is {names[p.option_ids.index(cur.id)]}, done when: {cur.done_when}. "
           if cur is not None and cur.done_when else "No option is running. ")
    return f"Subgoal: {p.subgoal} {run}"


PERMUTATION_MEANS = ("prob", "logit")


def choice_permutation(K: int, m: int) -> list[int]:
    """N1: presented position -> original option index for ensemble member ``m`` (0 = identity; else a fixed
    seeded shuffle of K, the same for every prompt with K options)."""
    if m == 0:
        return list(range(K))
    return [int(i) for i in np.random.default_rng(7919 * m + K).permutation(K)]


def happening_question() -> dict:
    """LFM3 option: the "what is happening" plain choice (codes A.., one slot, softmax over the classes)."""
    return {"type": "choice", "instructions": HAPPENING_INSTRUCTIONS, "criteria": dict(HAPPENING_CLASSES)}


def d1_questions(p: ArbiterPrompt, readout: str = "multiple", include_done_when: bool = True,
                 yesno_context: str = "none", question_order: str = "choice_first",
                 happening: bool = False, choice_permutations: int = 1) -> dict[str, dict]:
    """Our four questions in d1's API JSON (the same dicts ``model.system_one`` takes), in packing order.
    Defaults = the baseline layout; ``yesno_context`` / ``question_order`` are validation-sweep variants."""
    if yesno_context not in YESNO_CONTEXTS or question_order not in QUESTION_ORDERS:
        raise ValueError(f"yesno_context in {YESNO_CONTEXTS}, question_order in {QUESTION_ORDERS}")
    names = option_names(p.options)
    texts = [option_text(o, include_done_when) for o in p.options]
    if readout == "multiple":
        choice = {"type": "choice", "multiple": True, "instructions": D1_CHOICE_INSTRUCTIONS,
                  "criteria": dict(zip(names, texts))}
    elif readout == "softmax":
        choice = {"type": "choice", "instructions": D1_CHOICE_SINGLE_INSTRUCTIONS, "criteria": dict(zip(names, texts))}
    elif readout == "oaq":
        choice = None
        if choice_permutations > 1:
            raise ValueError("choice_permutations needs the multiple-choice readout")
    else:
        raise ValueError(f"readout must be one of {READOUTS}, not {readout!r}")
    if choice is None:  # N2: K yes/no questions, each carrying its option's full card (presented order)
        qs = {f"opt{k}": {"type": "noul", "instructions": D1_OAQ_INSTRUCTIONS.format(name=n, text=t),
                          "criteria": dict(D1_OAQ_CRITERIA)} for k, (n, t) in enumerate(zip(names, texts))}
    else:
        qs = {"choice": choice}
    for key in YESNO:
        instr, false_text, true_text = YESNO_QUESTIONS[key]
        if yesno_context == "done_when" and key in ("on_track", "goal_reached"):
            instr = _yesno_context(p, names) + instr
        qs[key] = {"type": "noul", "instructions": instr,
                   "criteria": {"true": _strip_yes_no(true_text), "false": _strip_yes_no(false_text)}}
    if question_order == "yesno_first":
        qs = {k: qs[k] for k in (*YESNO, *[k for k in qs if k not in YESNO])}
    for m in range(1, int(choice_permutations)):  # N1: the same choice question, options in another fixed order
        perm = choice_permutation(len(names), m)
        qs[f"choice_p{m}"] = dict(choice, criteria={names[i]: texts[i] for i in perm})
    if happening:  # always last, so the four Switcher questions keep their order
        qs["happening"] = happening_question()
    return qs


def d1_request(p: ArbiterPrompt, readout: str = "multiple", option_list: str = "names",
               include_done_when: bool = True, yesno_context: str = "none",
               question_order: str = "choice_first", happening: bool = False,
               choice_permutations: int = 1) -> tuple[str, dict[str, dict], list[Any]]:
    """(state, questions, media) for one prompt; media are PIL images tagged with a content key (pixel cache)."""
    names = option_names(p.options)
    media = []
    if p.images:
        from PIL import Image

        for im in p.images:
            pil = Image.fromarray(np.ascontiguousarray(im.astype(np.uint8)))
            pil.info["cove_key"] = image_key(im)
            media.append(pil)
    return (d1_state(p, names, option_list),
            d1_questions(p, readout, include_done_when, yesno_context, question_order, happening,
                         choice_permutations), media)


# ==========================================================================
# Shipped calibration (calibration.json), as maps on probabilities / logits
# ==========================================================================
def through(p: np.ndarray, knots: Sequence[Sequence[float]] | None) -> np.ndarray:
    """calibration.through, vectorised: linear between increasing (raw, calibrated) knots, flat past the ends."""
    p = np.asarray(p, dtype=np.float64)
    if not knots:
        return p
    xs = np.array([k[0] for k in knots], np.float64)
    ys = np.array([k[1] for k in knots], np.float64)
    return np.interp(p, xs, ys)


def logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p = np.clip(np.asarray(p, np.float64), eps, 1 - eps)
    return np.log(p) - np.log1p(-p)


@dataclass
class ShippedCalibration:
    """What ``model.system_one`` applies on top of the slot reads: one temperature for every option answer (noul,
    plain choice), none for a multiple-choice option, whose P(yes) then goes through the ``multiple`` table."""

    temperature: float = 1.0
    multiple_table: list | None = None

    @classmethod
    def from_runtime(cls, cal) -> "ShippedCalibration":
        if cal is None:
            return cls()
        if getattr(cal, "temperatures", None):
            # d1-2B's calibration.json has none; a release with per-bucket temperatures would need them here
            raise NotImplementedError(f"per-bucket temperatures {sorted(cal.temperatures)} are not mapped")
        return cls(float(cal.default), (cal.tables or {}).get("multiple"))

    def yesno_probs(self, z: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(z, np.float64) / self.temperature, -60, 60)))

    def multiple_probs(self, z: np.ndarray) -> np.ndarray:
        raw = 1.0 / (1.0 + np.exp(-np.clip(np.asarray(z, np.float64), -60, 60)))
        return through(raw, self.multiple_table)


# ==========================================================================
# The checkpoint's runtime modules
# ==========================================================================
class D1Runtime:
    """The checkpoint's own python modules (trust_remote_code), found next to the model's class."""

    MODULES = ("prompt", "attention", "slots", "runner", "media", "api", "calibration")

    def __init__(self, package: str):
        self.package = package
        for name in self.MODULES:
            setattr(self, name, importlib.import_module(f"{package}.{name}"))

    @classmethod
    def of_model(cls, model) -> "D1Runtime":
        for c in type(model).__mro__:
            pkg = c.__module__.rpartition(".")[0]
            if pkg and importlib.util.find_spec(f"{pkg}.runner") is not None:
                return cls(pkg)
        raise RuntimeError(f"{type(model).__name__}: no d1 runtime (runner.py) next to its class")


def make_engine(rt: D1Runtime, model, tokenizer, calibration=None, set_size: int | None = None,
                revision: str | None = None):
    """The checkpoint's ``SystemOne`` over ``model`` WITHOUT ``fuse_projections``: fusing replaces q/k/v/gate and
    w1/w3 by views of one stacked weight (inference only), which LoRA cannot wrap. Numerically the same matmuls."""
    had = "fuse_projections" in model.__dict__
    old = model.__dict__.get("fuse_projections")
    model.__dict__["fuse_projections"] = lambda: None  # instance attribute shadows the class method
    try:
        eng = rt.runner.SystemOne(model=model, tokenizer=tokenizer, calibration=calibration, set_size=set_size,
                                  revision=revision)  # the processor loads at the same revision
    finally:
        if had:
            model.__dict__["fuse_projections"] = old
        else:
            del model.__dict__["fuse_projections"]
    return eng


def _cached_reader(rt: D1Runtime):
    """``media.Reader`` with an exact per-image cache of the processor output (key: the image's content hash)."""
    base = rt.media.Reader

    class CachedReader(base):
        cache: LRU | None = None

        def _encode(self, item):
            info = getattr(item.value, "info", None)
            key = info.get("cove_key") if isinstance(info, dict) else None
            if self.cache is None or key is None:
                return super()._encode(item)
            hit = self.cache.get(key)
            if hit is None:
                hit = super()._encode(item)
                self.cache.put(key, hit)
            return hit

    return CachedReader


# ==========================================================================
# Encoder / batch
# ==========================================================================
@dataclass
class D1Batch:
    seqs: list  # SystemOne._sequences tuples (request, first question, ids, state length, question ids, slots, media)
    slots: list[tuple[int, int, int, str, int]]  # (row, position, prompt, question key, option index)
    K: list[int]
    tokens: list[int]  # vocabulary ids read at the slots (the LM head is applied to these only)
    yes_cols: list[int]
    no_cols: list[int]
    choice_cols: dict[int, Any] = field(default_factory=dict)  # K -> (K, forms) columns of a plain-choice slot
    readout: str = "multiple"
    n_tokens: int = 0

    @property
    def n_prompts(self) -> int:
        return len(self.K)


class D1Encoder:
    """ArbiterPrompt -> d1 requests -> packed sequences (the runtime's own ``_sequences``)."""

    readout_mode = "packed"  # one sequence per state (bench_latency labels rows with it)

    def __init__(self, rt: D1Runtime, engine, readout: str = "multiple", option_list: str = "names",
                 include_done_when: bool = True, yesno_context: str = "none", question_order: str = "choice_first",
                 happening: bool = False):
        if readout not in READOUTS:
            raise ValueError(f"readout must be one of {READOUTS}")
        self.happening = bool(happening)
        self.choice_permutations = 1  # N1 (inference only): D1Adapter.set_choice_permutations
        self.rt, self.engine, self.readout, self.option_list = rt, engine, readout, option_list
        self.include_done_when = include_done_when
        self.yesno_context, self.question_order = yesno_context, question_order
        self.use_cache = False
        self.pixel_cache = LRU(64)
        tok = engine.tokenizer
        yes, no = rt.prompt.readout_ids(tok, rt.prompt.Noul("x"))
        self.yes_ids, self.no_ids = list(yes), list(no)

    def request(self, p: ArbiterPrompt):
        state, qs, media = d1_request(p, self.readout, self.option_list, self.include_done_when, self.yesno_context,
                                      self.question_order, self.happening, self.choice_permutations)
        return state, qs, media

    def questions(self, qs: dict[str, dict]) -> list:
        return [self.rt.prompt.as_question(q) for q in qs.values()]

    def _reader(self):
        eng = self.engine
        if eng.processor is None:
            eng.processor = eng._load_processor()
        cls = getattr(self, "_reader_cls", None) or _cached_reader(self.rt)
        self._reader_cls = cls
        r = getattr(eng, "_reader", None)
        if not isinstance(r, cls) or r.processor is not eng.processor:
            r = cls(eng.processor, eng.max_pixels)
            eng._reader = r
        r.cache = self.pixel_cache if self.use_cache else None

    def encode(self, prompts: Sequence[ArbiterPrompt]) -> D1Batch:
        rt, eng = self.rt, self.engine
        if any(p.images for p in prompts):
            self._reader()
        requests, keys = [], []
        for p in prompts:
            state, qs, media = self.request(p)
            requests.append((state, self.questions(qs), rt.media.media_list(media)))
            keys.append(list(qs))
        seqs = eng._sequences(requests)
        tokens = list(dict.fromkeys(self.yes_ids + self.no_ids))
        col = {t: i for i, t in enumerate(tokens)}
        choice_cols: dict[int, Any] = {}
        slots = []
        for r, (i, first, ids, _state_len, _question, ends, _inputs) in enumerate(seqs):
            for k, ends_k in enumerate(ends):
                q = requests[i][1][first + k]
                key = keys[i][first + k]
                reads = rt.prompt.question_slots(q, eng.tokenizer)
                if len(reads) != len(ends_k):
                    raise RuntimeError(f"{key}: {len(reads)} reads for {len(ends_k)} slots")
                for j, (read, end) in enumerate(zip(reads, ends_k)):
                    if isinstance(read, rt.prompt.Choice) and not read.multiple:
                        toks, forms, _ = rt.prompt.readout_table(eng.tokenizer, read)
                        for t in toks:
                            if t not in col:
                                col[t] = len(tokens)
                                tokens.append(t)
                        choice_cols[len(read.criteria)] = np.array([[col[toks[f]] for f in row] for row in forms])
                    elif not isinstance(read, rt.prompt.Noul):
                        raise RuntimeError(f"{key}: unexpected slot {type(read).__name__}")
                    slots.append((r, int(end), i, key, j))
        return D1Batch(seqs=seqs, slots=slots, K=[p.K for p in prompts], tokens=tokens,
                       yes_cols=[col[t] for t in self.yes_ids], no_cols=[col[t] for t in self.no_ids],
                       choice_cols=choice_cols, readout=self.readout, n_tokens=sum(len(s[2]) for s in seqs))


# ==========================================================================
# The adapter
# ==========================================================================
def _module_base():
    return _torch().nn.Module


class D1Adapter(_module_base()):
    """d1-2B with a differentiable slot readout (HeadOutput), LoRA, gradient checkpointing."""

    stage_ms: dict | None = None

    def __init__(self, backbone, tokenizer, rt: D1Runtime | None = None, calibration=None, q_mode: QMode = "sigmoid",
                 readout: str = "multiple", calibration_mode: str = "raw", readout_dtype: str = "float32",
                 option_list: str = "names", include_done_when: bool = True, set_size: int | None = None,
                 flash: str = "auto", revision: str | None = None, fuse_projections: bool = False,
                 yesno_context: str = "none", question_order: str = "choice_first", happening_question: bool = False):
        super().__init__()
        torch = _torch()
        if calibration_mode not in CALIBRATIONS:
            raise ValueError(f"calibration_mode must be one of {CALIBRATIONS}")
        if readout == "softmax" and q_mode != "softmax":
            raise ValueError("the plain-choice readout is a softmax: q_mode must be 'softmax'")
        if readout in ("multiple", "oaq") and q_mode == "softmax":
            raise ValueError("the multiple-choice readout is independent per option: q_mode must be a sigmoid mode")
        self.backbone = backbone  # the checkpoint's D1Model (Lfm3VlForConditionalGeneration + System One)
        self.rt = rt or D1Runtime.of_model(backbone)
        if flash == "off":  # escape hatch: masked SDPA instead of flash varlen (same math, slower)
            self.rt.attention._fused = lambda q: False
        self.runtime_calibration = calibration
        self.shipped = ShippedCalibration.from_runtime(calibration)
        self.engine = make_engine(self.rt, backbone, tokenizer, calibration, set_size, revision)
        # zero-shot: the runtime's fused projections, exactly as `system_one` serves (no LoRA possible afterwards).
        # Unfused bf16 differs from fused bf16 by up to ~0.02 in P(yes) (rounding of the different GEMMs; 2.6e-6 in
        # fp32): see docs/D1_NOTES.md, parity.
        self.fused = bool(fuse_projections)
        if self.fused:
            backbone.fuse_projections()
        self.encoder = D1Encoder(self.rt, self.engine, readout, option_list, include_done_when, yesno_context,
                                 question_order, happening_question)
        self.q_mode: QMode = q_mode
        self.calibration_mode = calibration_mode
        self.readout_dtype = readout_dtype
        self.attention_mode = self.engine.attention
        self.choice_affine = torch.nn.Parameter(torch.tensor([1.0, 0.0]))
        self.choice_affine.requires_grad_(q_mode != "softmax")
        self.meta: dict[str, Any] = {"readout": readout, "option_list": option_list, "readout_dtype": readout_dtype,
                                     "include_done_when": include_done_when, "set_size": self.engine.set_size,
                                     "attention": self.engine.attention, "fused_projections": self.fused}
        for k, v in (("yesno_context", yesno_context), ("question_order", question_order),
                     ("happening_question", bool(happening_question))):
            if v != VARIANT_DEFAULTS[k]:
                self.meta[k] = v

    # ---- head interface ----
    def encode(self, prompts: Sequence[ArbiterPrompt]) -> D1Batch:
        return self.encoder.encode(prompts)

    @property
    def device(self):
        return self.choice_affine.device

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def enable_feature_cache(self, maxsize: int = 64) -> None:
        """Exact inference cache of the processor output per image (the vision tower still runs every call)."""
        self.encoder.pixel_cache = LRU(maxsize)
        self.encoder.use_cache = True
        self.feature_cache = self.encoder.pixel_cache  # bench_latency toggles this attribute

    def _mark(self, name: str, t0: float) -> float:
        if self.stage_ms is None:
            return t0
        torch = _torch()
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t = time.perf_counter()
        self.stage_ms[name] = self.stage_ms.get(name, 0.0) + (t - t0) * 1000.0
        return t

    def slot_hidden(self, batch: D1Batch):
        """Final hidden states at every slot [S, D]: ``slots.slot_logits`` minus its LM-head projection."""
        torch = _torch()
        eng, rt = self.engine, self.rt
        order = list(range(len(batch.seqs)))
        ids, lengths, media = eng._rows(batch.seqs, order)
        width = ids.shape[1]
        dev = ids.device
        mask = (torch.arange(width, device=dev) < torch.tensor(lengths, device=dev)[:, None]).long()
        state = None if eng.attention == "causal" else torch.tensor([batch.seqs[b][3] for b in order])
        question = None if eng.attention != "set" else torch.tensor(
            [batch.seqs[b][4] + [-1] * (width - len(batch.seqs[b][4])) for b in order])
        with rt.attention.state_attention(self.backbone, state, question):
            out = rt.attention.text_backbone(self.backbone)(input_ids=ids, attention_mask=mask, use_cache=False,
                                                            **eng._on_device(media))
        hidden = getattr(out, "last_hidden_state", None)
        if hidden is None:
            hidden = out[0]
        rows = torch.tensor([s[0] for s in batch.slots], device=hidden.device)
        pos = torch.tensor([s[1] for s in batch.slots], device=hidden.device)
        return hidden[rows, pos]

    def slot_codes(self, batch: D1Batch):
        """LM-head logits of the read tokens at every slot, [S, len(batch.tokens)], float32."""
        torch = _torch()
        h = self.slot_hidden(batch)
        head = self.rt.slots.output_head(self.backbone)
        toks = torch.tensor(batch.tokens, device=head.weight.device)
        with torch.autocast(device_type=h.device.type, enabled=False):
            if self.readout_dtype == "float32":
                return h.float() @ head.weight[toks].float().T
            # exactly the shipped path (slots.split): the full LM head in the model dtype, then the read tokens.
            # bf16 logits of magnitude ~20 are quantised at 0.125; a row-subset GEMM rounds differently (~0.01 in P)
            return head(h).float()[:, toks]

    def forward(self, batch: D1Batch) -> HeadOutput:
        torch = _torch()
        t0 = time.perf_counter()
        codes = self.slot_codes(batch)
        t0 = self._mark("forward", t0)
        dev = codes.device
        yes = codes[:, batch.yes_cols].max(-1).values
        no = codes[:, batch.no_cols].max(-1).values
        odds = yes - no  # sigmoid(odds) == the runtime's untempered P(yes)
        B, Kmax = batch.n_prompts, max(batch.K)
        c_idx, c_opt, c_slot, y_idx, y_q, y_slot = [], [], [], [], [], []
        native: list[tuple[int, int]] = []  # (prompt, slot) of a plain-choice slot
        hap: list[tuple[int, int]] = []  # (prompt, slot) of the "what is happening" slot (LFM3 option)
        perm_reads: list[tuple[int, int, int, int]] = []  # N1: (member m, prompt, original option index, slot)
        for s, (_, _, i, key, j) in enumerate(batch.slots):
            if key == "happening":
                hap.append((i, s))
            elif key.startswith("opt"):  # N2: option-as-question, key opt<k> = presented option k
                c_idx.append(i)
                c_opt.append(int(key[3:]))
                c_slot.append(s)
            elif key.startswith("choice_p"):
                if batch.readout != "multiple":
                    raise ValueError("choice_permutations needs the multiple-choice readout")
                m = int(key[len("choice_p"):])
                perm_reads.append((m, i, choice_permutation(batch.K[i], m)[j], s))
            elif key == "choice":
                if batch.readout == "multiple":
                    c_idx.append(i)
                    c_opt.append(j)
                    c_slot.append(s)
                else:
                    native.append((i, s))
            else:
                y_idx.append(i)
                y_q.append(YESNO.index(key))
                y_slot.append(s)
        L = lambda x: torch.tensor(x, dtype=torch.long, device=dev)  # noqa: E731
        choice = torch.zeros(B, Kmax, device=dev)
        if c_slot:
            choice = choice.index_put((L(c_idx), L(c_opt)), odds[L(c_slot)])
        for i, s in native:
            K = batch.K[i]
            cols = torch.as_tensor(batch.choice_cols[K], device=dev)
            scores = codes[s][cols].max(-1).values  # each option's best token form
            choice = choice.index_put((L([i] * K), L(list(range(K)))), scores)
        yesno = torch.zeros(B, len(YESNO), device=dev).index_put((L(y_idx), L(y_q)), odds[L(y_slot)])
        if perm_reads:
            choice = self._permutation_mean(choice, odds, perm_reads, B, Kmax, L)
        happening = None
        if hap:
            C = len(HAPPENING_CLASSES)
            hcols = torch.as_tensor(batch.choice_cols[C], device=dev)
            happening = torch.zeros(B, C, device=dev)
            for i, s in hap:
                happening = happening.index_put((L([i] * C), L(list(range(C)))), codes[s][hcols].max(-1).values)
        if self.calibration_mode == "shipped":
            choice, yesno = self._shipped(choice, yesno, batch)
        mask = torch.arange(Kmax, device=dev)[None] < L(batch.K)[:, None]
        self._mark("readout", t0)
        return HeadOutput(choice_logits=choice, choice_mask=mask, yesno_logits=yesno,
                          choice_affine=self.choice_affine if self.q_mode != "softmax" else None,
                          happening_logits=happening)

    def set_choice_permutations(self, M: int = 1, mean: str = "prob") -> None:
        """N1 (inference only): ask the choice question M times in the same packed pass, options in M fixed orders
        (identity + M-1 seeded shuffles), and combine the M reads per option. ``mean``: ``prob`` = the mean of the
        post-affine P(yes) (mapped back to a raw logit, so ``choice_scores`` reproduces it), ``logit`` = the mean of
        the raw logits. M + 3 (+ happening) questions must fit the set size (16)."""
        if M < 1 or mean not in PERMUTATION_MEANS:
            raise ValueError(f"choice_permutations >= 1 and mean in {PERMUTATION_MEANS}")
        if M + 4 > (self.engine.set_size or 16):
            raise ValueError(f"{M} choice copies + 4 questions exceed the set size {self.engine.set_size}")
        self.encoder.choice_permutations = int(M)
        self.permutation_mean = mean
        self.last_members = []  # per batch: (M, B, Kmax) post-affine member scores (offline_eval reads them)
        if M > 1:
            self.meta["choice_permutations"], self.meta["permutation_mean"] = int(M), mean
        else:
            self.meta.pop("choice_permutations", None)
            self.meta.pop("permutation_mean", None)

    def _permutation_mean(self, choice, odds, perm_reads, B: int, Kmax: int, L):
        torch = _torch()
        Mn = 1 + max(m for m, *_ in perm_reads)
        mem = torch.zeros(Mn, B, Kmax, device=choice.device)
        mem[0] = choice
        mem = mem.index_put((L([r[0] for r in perm_reads]), L([r[1] for r in perm_reads]),
                             L([r[2] for r in perm_reads])), odds[L([r[3] for r in perm_reads])])
        a, b = (self.choice_affine[0], self.choice_affine[1]) if self.q_mode != "softmax" else (1.0, 0.0)
        s = a * mem + b
        if getattr(self, "last_members", None) is not None and not torch.is_grad_enabled():
            self.last_members.append(s.detach().float().cpu().numpy())
        if getattr(self, "permutation_mean", "prob") == "logit":
            return mem.mean(0)
        p = torch.sigmoid(s).mean(0).clamp(1e-7, 1 - 1e-7)
        return (torch.log(p) - torch.log1p(-p) - b) / a

    def _shipped(self, choice, yesno, batch: D1Batch):
        """Logits whose sigmoid / softmax at temperature 1 are ``system_one``'s answers (inference only)."""
        torch = _torch()
        sc = self.shipped
        yn = torch.as_tensor(logit(sc.yesno_probs(yesno.detach().cpu().numpy())), dtype=torch.float32)
        if batch.readout == "multiple":
            ch = torch.as_tensor(logit(sc.multiple_probs(choice.detach().cpu().numpy())), dtype=torch.float32)
        else:
            ch = choice.detach().cpu() / sc.temperature
        return ch.to(choice.device), yn.to(yesno.device)

    # ---- LoRA ----
    def add_lora(self, r: int = 16, alpha: int = 32, dropout: float = 0.05,
                 target_modules: str | Sequence[str] = D1_LORA_TARGETS):
        from peft import LoraConfig, inject_adapter_in_model

        if self.fused:
            raise RuntimeError("fused projections (zero-shot) cannot take LoRA: load with fuse_projections=False")
        cfg = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout, target_modules=target_modules, bias="none")
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        inject_adapter_in_model(cfg, self.backbone)
        n = sum(1 for name, _ in self.backbone.named_parameters() if "lora_A" in name)
        if n == 0:
            raise RuntimeError(f"LoRA target_modules {target_modules!r} matched no module")
        self._lora_cfg = dict(r=r, alpha=alpha, dropout=dropout, target_modules=target_modules)
        self.n_lora_modules = n
        return self

    def lora_state_dict(self) -> dict[str, Any]:
        from peft import get_peft_model_state_dict

        sd = {k: v.detach().cpu() for k, v in get_peft_model_state_dict(self.backbone).items()}
        sd["__choice_affine__"] = self.choice_affine.detach().cpu()
        return sd

    def save_lora(self, out_dir: str | Path) -> None:
        from safetensors.torch import save_file

        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        save_file(self.lora_state_dict(), str(out / "adapter.safetensors"))
        (out / "adapter_config.json").write_text(json.dumps(
            {"kind": "d1", **getattr(self, "_lora_cfg", {}), "q_mode": self.q_mode, "readout_mode": "packed",
             "attention_mode": self.attention_mode, "repo": getattr(self, "repo", None),
             "revision": getattr(self, "revision", None), **self.meta}, indent=2))

    def load_lora(self, in_dir: str | Path) -> None:
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file

        d = Path(in_dir)
        meta = json.loads((d / "adapter_config.json").read_text())
        if meta.get("kind") != "d1":
            raise ValueError(f"{d}: not a d1 adapter (kind={meta.get('kind')!r})")
        if self.calibration_mode != "raw":
            raise ValueError("a fine-tuned d1 reads raw logits (its own temperatures.json): calibration_mode='raw'")
        for k in ("readout", "option_list", "include_done_when", "yesno_context", "question_order", "happening_question"):
            if meta.get(k, VARIANT_DEFAULTS.get(k)) != self.meta.get(k, VARIANT_DEFAULTS.get(k)):
                raise ValueError(f"{d}: trained with {k}={meta[k]!r}, this model uses {self.meta.get(k)!r}")
        if not hasattr(self, "_lora_cfg"):
            self.add_lora(r=meta["r"], alpha=meta["alpha"], dropout=meta["dropout"],
                          target_modules=meta["target_modules"])
        sd = load_file(str(d / "adapter.safetensors"))
        aff = sd.pop("__choice_affine__", None)
        res = set_peft_model_state_dict(self.backbone, sd)
        unexpected = getattr(res, "unexpected_keys", None)
        if unexpected:
            raise RuntimeError(f"{d}: unexpected adapter keys {unexpected[:5]}")
        if aff is not None:
            with _torch().no_grad():
                self.choice_affine.copy_(aff)
        self.q_mode = meta.get("q_mode", self.q_mode)
        self.choice_affine.requires_grad_(self.q_mode != "softmax")

    def enable_gradient_checkpointing(self) -> None:
        self.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    def merge_lora(self) -> int:
        """Inference only: fold the LoRA deltas into the base weights. Irreversible for this instance."""
        from peft.tuners.lora import LoraLayer

        n = 0
        for mod in self.backbone.modules():
            if isinstance(mod, LoraLayer) and not getattr(mod, "merged", False):
                mod.merge()
                n += 1
        return n

    def compile(self) -> None:
        """Inference only: the runtime's own ``SystemOne.compile`` (torch.compile of the language model, vision tower
        and projector, inductor freezing). Merge LoRA first."""
        self.engine.compile()

    # ---- loading ----
    @classmethod
    def from_pretrained(cls, repo: str = D1_REPO, *, revision: str | None = D1_REVISION, lora_dir: str | None = None,
                        device: str = "cuda:0", q_mode: QMode | None = None, readout: str = "multiple",
                        calibration_mode: str = "raw", cache_dir: str | None = None, readout_dtype: str = "float32",
                        option_list: str = "names", include_done_when: bool = True, set_size: int | None = None,
                        flash: str = "auto", compile: bool = False, fuse_projections: bool = False,
                        yesno_context: str = "none", question_order: str = "choice_first",
                        happening_question: bool = False) -> "D1Adapter":
        """REMOTE ONLY (RTX 5090): downloads the checkpoint (code + weights) at ``revision``."""
        torch = _torch()
        from transformers import AutoModel, AutoTokenizer

        backbone = AutoModel.from_pretrained(repo, revision=revision, trust_remote_code=True, dtype=torch.bfloat16,
                                             cache_dir=cache_dir)
        backbone.to(device).eval().requires_grad_(False)
        tok = AutoTokenizer.from_pretrained(repo, revision=revision, cache_dir=cache_dir)
        rt = D1Runtime.of_model(backbone)
        found = backbone.d1_file("calibration.json", required=False)
        cal = rt.calibration.Calibration.load(found) if found else None
        if q_mode is None:
            q_mode = "softmax" if readout == "softmax" else "sigmoid"
        m = cls(backbone, tok, rt, calibration=cal, q_mode=q_mode, readout=readout,
                calibration_mode=calibration_mode, readout_dtype=readout_dtype, option_list=option_list,
                include_done_when=include_done_when, set_size=set_size, flash=flash, revision=revision,
                fuse_projections=fuse_projections and lora_dir is None, yesno_context=yesno_context,
                question_order=question_order, happening_question=happening_question)
        m.repo, m.revision = repo, revision
        if lora_dir is not None:
            m.load_lora(lora_dir)
        m = m.to(device)
        if compile:
            if lora_dir is not None:
                m.merge_lora()
            m.compile()
        return m


def d1_from_config(cfg: dict, lora_dir: str | None = None, **over) -> D1Adapter:
    """D1Adapter from an arbiter yaml's ``model`` / ``prompt`` sections (``model.kind: d1``)."""
    m = dict(cfg.get("model", {}))
    m.update(over)
    readout = m.get("readout", "multiple")
    model = D1Adapter.from_pretrained(
        m.get("repo", D1_REPO), revision=m.get("revision", D1_REVISION), lora_dir=lora_dir,
        device=m.get("device", "cuda:0"), q_mode=m.get("q_mode") or ("softmax" if readout == "softmax" else "sigmoid"),
        readout=readout, calibration_mode=m.get("calibration", "raw"), cache_dir=m.get("cache_dir"),
        readout_dtype=m.get("readout_dtype", "float32"), option_list=m.get("option_list", "names"),
        include_done_when=bool(cfg.get("prompt", {}).get("include_done_when", True)), set_size=m.get("set_size"),
        flash=m.get("flash", "auto"), compile=bool(m.get("compile", False)),
        fuse_projections=bool(m.get("fuse_projections", False)) and lora_dir is None,
        yesno_context=m.get("yesno_context", "none"), question_order=m.get("question_order", "choice_first"),
        happening_question=bool(m.get("happening_question", False)))
    if int(m.get("choice_permutations", 1) or 1) > 1:  # N1, inference only
        model.set_choice_permutations(int(m["choice_permutations"]), m.get("permutation_mean", "prob"))
    return model


# ==========================================================================
# Tiny random LFM3 stand-in (CPU tests; needs the d1 SOURCE files + tokenizer, never weights)
# ==========================================================================
def load_runtime_package(src_dir: str | Path, name: str = "d1src") -> str:
    """Register a directory holding the checkpoint's python files as package ``name`` (no __init__ needed)."""
    import sys
    import types

    if name not in sys.modules:
        pkg = types.ModuleType(name)
        pkg.__path__ = [str(src_dir)]
        sys.modules[name] = pkg
    return name


def tiny_d1_adapter(src_dir: str | Path, tokenizer_dir: str | Path, seed: int = 0, q_mode: QMode = "sigmoid",
                    readout: str = "multiple", calibration_mode: str = "raw", hidden: int = 32,
                    layer_types: Sequence[str] = ("conv", "full_attention", "conv", "sliding_attention"),
                    option_list: str = "names", fuse_projections: bool = False,
                    happening_question: bool = False, set_size: int | None = None) -> D1Adapter:
    """A randomly initialised 4-layer LFM3 TEXT model wrapped by the checkpoint's own System One classes, for CPU
    tests of the prompt layout, the readout, parity with ``system_one`` and gradient flow. Text-only (no vision
    tower): prompts must carry no images."""
    torch = _torch()
    import transformers
    from transformers import AutoTokenizer

    pkg = load_runtime_package(src_dir)
    lfm3 = importlib.import_module(f"{pkg}.lfm3")
    modeling = importlib.import_module(f"{pkg}.modeling_lfm3")
    conf = importlib.import_module(f"{pkg}.configuration_lfm3")
    from packaging.version import Version

    if Version(transformers.__version__) < Version("5.19"):
        # transformers < 5.19 validates nested per-layer RoPE dicts as one flat dict: skip that validator (tests only)
        conf.Lfm3Config.__class_validators__ = [v for v in conf.Lfm3Config.__class_validators__
                                                if v.__name__ != "validate_rope"]
    tok = AutoTokenizer.from_pretrained(str(tokenizer_dir))

    class TinyD1(lfm3.Lfm3SystemOne, modeling.Lfm3ForCausalLM):
        pass

    rope = {"full_attention": {"rope_type": "default", "rope_theta": 1e6, "partial_rotary_factor": 0.5},
            "sliding_attention": {"rope_type": "default", "rope_theta": 1e4}, "conv": None}
    cfg = conf.Lfm3Config(vocab_size=max(128000, len(tok)), hidden_size=hidden, intermediate_size=2 * hidden,
                          num_hidden_layers=len(layer_types), num_attention_heads=2, num_key_value_heads=1,
                          head_dim=hidden // 2, layer_types=list(layer_types), sliding_window=8,
                          pad_token_id=tok.pad_token_id, bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id,
                          tie_word_embeddings=True, rope_parameters=rope)
    cfg.d1_attention, cfg.d1_set_size, cfg.d1_codes = "set", 16, 2
    torch.manual_seed(seed)
    backbone = TinyD1._from_config(cfg, attn_implementation="d1").float().eval().requires_grad_(False)
    rt = D1Runtime(pkg)
    calp = Path(src_dir) / "calibration.json"
    cal = rt.calibration.Calibration.load(calp) if calp.exists() else None
    return D1Adapter(backbone, tok, rt, calibration=cal, q_mode=q_mode, readout=readout,
                     calibration_mode=calibration_mode, option_list=option_list, fuse_projections=fuse_projections,
                     happening_question=happening_question, set_size=set_size)
