"""Layer 2: COVE-Arbiter-4B (d3-mini + LoRA; LiquidAI d1-2B in model_d1.py) and its baselines.

Light imports only; torch/transformers load lazily on first use of a model class.
"""
from __future__ import annotations

import importlib

from .prompt import ArbiterPrompt, PromptConfig, build_prompt
from .switching import SwitchConfig, Switcher, SwitchState, switch_step

_LAZY = {
    "D3MiniAdapter": ".model", "ReadoutVLM": ".model", "TinyArbiter": ".model", "VLMArbiter": ".model",
    "tiny_qwen_adapter": ".model",
    "D1Adapter": ".model_d1", "tiny_d1_adapter": ".model_d1",
    "brier_loss": ".losses", "LossWeights": ".losses",
    "fit_temperatures": ".calibration", "save_temperatures": ".calibration", "load_temperatures": ".calibration",
    "LabeledDataset": ".dataset", "make_synthetic": ".dataset",
    "cnn_arbiter": ".baselines", "zero_shot_d3_mini": ".baselines",
}


def __getattr__(name):
    if name in _LAZY:
        return getattr(importlib.import_module(_LAZY[name], __name__), name)
    raise AttributeError(name)


__all__ = ["ArbiterPrompt", "PromptConfig", "build_prompt", "SwitchConfig", "Switcher", "SwitchState",
           "switch_step", *_LAZY]
