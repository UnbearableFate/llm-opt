"""H02-P1: refresh-scheduled Shampoo (``shampoo_refresh``), its event schedules, diagnostics and
fork helpers. See ``research/work/T-0045/interfaces.md`` for the API and how to run it.

Importing this package pulls in ``torch`` and (through ``physopt.optim.eo_adapter``)
``emerging_optimizers``; ``physopt.optim.registry`` imports it lazily.
"""

from physopt.methods.h02_refresh.schedules import (
    ARMS,
    EventSchedule,
    ScheduleError,
    ScheduleSpec,
    WindowStats,
)
from physopt.methods.h02_refresh.shampoo import (
    REPAIRS,
    RefreshError,
    ScheduledShampoo,
    block_grid,
    config_keys,
)

__all__ = [
    "ARMS",
    "REPAIRS",
    "EventSchedule",
    "RefreshError",
    "ScheduleError",
    "ScheduleSpec",
    "ScheduledShampoo",
    "WindowStats",
    "block_grid",
    "config_keys",
]
