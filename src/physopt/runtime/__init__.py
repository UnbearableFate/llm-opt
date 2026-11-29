"""Training runtime: Runner, distributed setup, checkpoints (H00 sections 6 and 7)."""

from physopt.runtime.checkpoint import (
    CheckpointError,
    CheckpointMismatchError,
    find_latest,
    is_complete,
    load_checkpoint,
    read_manifest,
    save_checkpoint,
)
from physopt.runtime.clock import Clock, CosineSchedule, CostCounters
from physopt.runtime.data import MicroBatch, Sample, SequenceSource, SyntheticSource, collate
from physopt.runtime.dist import DistEnv, RankZeroError, decide_on_rank0, init_dist
from physopt.runtime.runner import (
    NonFiniteStepError,
    NullResearchModule,
    ResearchModule,
    Runner,
    RunnerConfig,
    StepContext,
    StepResult,
    StepStats,
)

__all__ = [
    "CheckpointError",
    "CheckpointMismatchError",
    "Clock",
    "CosineSchedule",
    "CostCounters",
    "DistEnv",
    "MicroBatch",
    "NonFiniteStepError",
    "NullResearchModule",
    "RankZeroError",
    "ResearchModule",
    "Runner",
    "RunnerConfig",
    "Sample",
    "SequenceSource",
    "StepContext",
    "StepResult",
    "StepStats",
    "SyntheticSource",
    "collate",
    "decide_on_rank0",
    "find_latest",
    "init_dist",
    "is_complete",
    "load_checkpoint",
    "read_manifest",
    "save_checkpoint",
]
