"""Optimizer layer: registry (EO stock + AdamW), unique grouping, composite optimizer, owner updates
with broadcast, rank-private state, rank-0 decisions (H00 sections 5.2, 6.1 step 5, 6.3).

Only :mod:`physopt.optim.eo_adapter` imports ``emerging_optimizers``; importing this package does
not.
"""

from physopt.optim.build import OptimizerPlan, build_optimizer, plan_from_spec
from physopt.optim.composite import (
    CompositeOptimizer,
    NonFiniteUpdateError,
    OptimizerStepError,
    SubOptimizer,
)
from physopt.optim.decisions import RefreshGate, decide_flag_on_rank0, decide_int_on_rank0
from physopt.optim.grouping import GroupingError, assign_kinds, partition
from physopt.optim.owners import OwnerTable, assign_owners, build_owner_table
from physopt.optim.registry import ADAMW, OptimizerConfigError, names

__all__ = [
    "ADAMW",
    "CompositeOptimizer",
    "GroupingError",
    "NonFiniteUpdateError",
    "OptimizerConfigError",
    "OptimizerPlan",
    "OptimizerStepError",
    "OwnerTable",
    "RefreshGate",
    "SubOptimizer",
    "assign_kinds",
    "assign_owners",
    "build_optimizer",
    "build_owner_table",
    "decide_flag_on_rank0",
    "decide_int_on_rank0",
    "names",
    "partition",
    "plan_from_spec",
]
