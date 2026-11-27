"""COVE co-evolution loop: diagnose -> propose (author) -> verify (success predicate) -> train skills -> admit
-> relabel -> train Arbiter -> evaluate."""
from cove.skills.spec import (FieldProvenance, InitCase, InitSampler, RewardTerm, SkillSpec, Terminate,
                              validate_spec)

from .author import EmberAuthor, MockAuthor, MockVerifierAuthor, SonnetAuthor, make_author
from .loop import STEPS, CoevolveConfig, CoevolveRun, data_cfg_mismatch, dataset_config, default_evaluate_fn
from .muse import (AllOfVerifier, MuseConfig, MuseTrainingMonitor, MuseVerifier, OpenRouterClient,
                   muse_verifier_from_config)
from .population import (EmberVariantGenerator, FallbackConfig, PerturbationGenerator, RunResult, apply_variant,
                         run_with_fallback)
from .spec import verifier_view
from .trainers import (CompositeTrainer, LoraArbiterTrainer, RLSkillTrainer, RLSpecTrainer, ScriptedSynthesisTrainer,
                       TrainResult)
from .verifier import (MockSuccessWriter, SonnetVerifier, build_verifier_request, check_success, spot_check,
                       write_success)

__all__ = ["FieldProvenance", "InitCase", "InitSampler", "RewardTerm", "SkillSpec", "Terminate", "validate_spec",
           "EmberAuthor", "MockAuthor", "MockVerifierAuthor", "SonnetAuthor", "make_author", "STEPS",
           "CoevolveConfig", "CoevolveRun", "data_cfg_mismatch", "dataset_config", "default_evaluate_fn",
           "AllOfVerifier", "MuseConfig", "MuseTrainingMonitor", "MuseVerifier", "OpenRouterClient",
           "muse_verifier_from_config", "EmberVariantGenerator", "FallbackConfig", "PerturbationGenerator",
           "RunResult", "apply_variant", "run_with_fallback", "verifier_view", "CompositeTrainer",
           "LoraArbiterTrainer", "RLSkillTrainer", "RLSpecTrainer", "ScriptedSynthesisTrainer", "TrainResult",
           "MockSuccessWriter", "SonnetVerifier", "build_verifier_request", "check_success", "spot_check",
           "write_success"]
