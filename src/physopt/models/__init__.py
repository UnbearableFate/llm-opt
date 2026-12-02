"""Models and parameter specifications (H00 section 3.2)."""

from physopt.models.dense import DENSE_SPECS, DenseSpec, build_dense, dense_spec, llama_config
from physopt.models.spec import (
    ModelAdapter,
    ModelMode,
    ParameterSpec,
    ParamGroupSpec,
    current_mode,
    decay_groups,
    model_mode,
)

__all__ = [
    "DENSE_SPECS",
    "DenseSpec",
    "ModelAdapter",
    "ModelMode",
    "ParamGroupSpec",
    "ParameterSpec",
    "build_dense",
    "current_mode",
    "decay_groups",
    "dense_spec",
    "llama_config",
    "model_mode",
]
