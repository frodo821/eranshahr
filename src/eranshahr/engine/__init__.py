"""The engine: systems ordered by what they read and write, run with their own time
steps and random streams; the causal event log; runtime interventions; outputs.

See ``docs/p4-engine.md``.
"""

from eranshahr.engine.events import Cause, Event, EventLog
from eranshahr.engine.interventions import (
    BorderIntervention,
    Intervention,
    LayerIntervention,
    StateIntervention,
    scale_state,
)
from eranshahr.engine.output import TableRecorder, read_snapshots, write_snapshots
from eranshahr.engine.scheduler import Scheduler, SchedulerError, SystemOrder, system_order
from eranshahr.engine.simulation import RunInfo, Simulation
from eranshahr.engine.system import (
    StateView,
    System,
    SystemContext,
    Update,
    load_systems,
    realize_params,
)

__all__ = [
    "BorderIntervention",
    "Cause",
    "Event",
    "EventLog",
    "Intervention",
    "LayerIntervention",
    "RunInfo",
    "Scheduler",
    "SchedulerError",
    "Simulation",
    "StateIntervention",
    "StateView",
    "System",
    "SystemContext",
    "SystemOrder",
    "TableRecorder",
    "Update",
    "load_systems",
    "read_snapshots",
    "realize_params",
    "scale_state",
    "system_order",
    "write_snapshots",
]
