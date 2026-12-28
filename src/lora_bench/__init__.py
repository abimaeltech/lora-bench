"""lora-bench: CPU PEFT profiling, adapter merging, and regression checks."""

from lora_bench.data import make_classification_data, make_token_batch
from lora_bench.inject import (
    apply_deltas_to_base,
    extract_adapter_deltas,
    inject_peft,
    merge_peft_model,
)
from lora_bench.layers import DoRALinear, LoRALinear, RSLoRALinear
from lora_bench.merge import linear_merge, merge_adapter_deltas, ties_merge
from lora_bench.models import TinyClassifier, TinyTokenModel
from lora_bench.pipeline import run_merge_workflow
from lora_bench.profiler import profile_methods
from lora_bench.regression import RegressionTolerances, check_regression

__version__ = "0.1.0"

__all__ = [
    "DoRALinear",
    "LoRALinear",
    "RSLoRALinear",
    "RegressionTolerances",
    "TinyClassifier",
    "TinyTokenModel",
    "__version__",
    "apply_deltas_to_base",
    "check_regression",
    "extract_adapter_deltas",
    "inject_peft",
    "linear_merge",
    "make_classification_data",
    "make_token_batch",
    "merge_adapter_deltas",
    "merge_peft_model",
    "profile_methods",
    "run_merge_workflow",
    "ties_merge",
]
