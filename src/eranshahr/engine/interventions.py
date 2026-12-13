"""Runtime interventions: assumptions inserted at a time during a run (F3).

The resolution order of every value is *historical data -> scenario overrides -> runtime
interventions*. Scenario overrides are part of the scenario's layers from the start; an
intervention is inserted at a time ``t`` (before the run reaches it, or while a run is
paused at or before ``t``) and acts from ``t`` on:

- :class:`LayerIntervention`: an :class:`~eranshahr.layers.override.Override` stacked on
  a layer, with kind ``INTERVENTION`` and active only from ``t`` on (``when`` is clipped
  to start at ``t``). Every value it changes carries ``intervention:<name>`` in its
  provenance; values at earlier times are untouched.
- :class:`StateIntervention`: a function replacing a state variable's value at ``t``
  (e.g. "half the population of these nodes flees"); the elements ``where`` it acts get
  ``intervention:<name>`` appended to their provenance.

- :class:`BorderIntervention` (P6): a border change (``state.borders.BorderChange``,
  re-sourced as ``INTERVENTION:<name>``) applied at ``t`` by the run's border system,
  and/or scheduled border changes suppressed from ``t`` on (names, or
  ``state.borders.Suppression`` such as ``suppress_actor``; a counterfactual: "Jovian's
  cession does not happen"). Unknown names are a ``ValueError`` when the border system
  receives it; a run without a border system rejects it.

All are logged as ``"intervention"`` events whose cause is the intervention itself.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from eranshahr.core.provenance import Source, SourceKind
from eranshahr.core.time import Interval
from eranshahr.layers.override import Override
from eranshahr.state.borders import BorderChange, Suppression

__all__ = [
    "BorderIntervention",
    "Intervention",
    "LayerIntervention",
    "StateIntervention",
    "scale_state",
]


def _active_from(t: float, when: Interval | None) -> Interval:
    if when is None:
        return Interval(t, math.inf)
    start = max(t, when.start)
    return Interval(start, max(start, when.end))


@dataclass(frozen=True)
class LayerIntervention:
    """Stack ``override`` on the layer ``layer`` from time ``t`` on (see the module
    docstring). The stored override has kind ``INTERVENTION`` and ``when`` starting at
    ``t`` (intersected with the given ``when``)."""

    t: float
    layer: str
    override: Override

    def __post_init__(self) -> None:
        if not math.isfinite(self.t):
            raise ValueError(f"intervention time must be finite, got {self.t}")
        ov = dataclasses.replace(
            self.override,
            kind=SourceKind.INTERVENTION,
            when=_active_from(float(self.t), self.override.when),
        )
        object.__setattr__(self, "override", ov)

    @property
    def name(self) -> str:
        return self.override.name

    @property
    def source(self) -> Source:
        return self.override.source

    def describe(self) -> str:
        return f"override of layer {self.layer!r}: {self.override.detail or self.name}"


type StateFn = Callable[[Any], Any]
"""``old value -> new value``."""


@dataclass(frozen=True)
class StateIntervention:
    """Replace the state variable ``variable`` by ``fn(old value)`` at time ``t``;
    ``where`` lists the element indices it changes (for provenance; ``None``: all)."""

    t: float
    name: str
    variable: str
    fn: StateFn
    where: ArrayLike | None = None
    detail: str = ""

    def __post_init__(self) -> None:
        if not math.isfinite(self.t):
            raise ValueError(f"intervention time must be finite, got {self.t}")
        if not self.name:
            raise ValueError("an intervention needs a name")

    @property
    def source(self) -> Source:
        return Source(SourceKind.INTERVENTION, self.name, self.detail)

    def describe(self) -> str:
        return f"change of state {self.variable!r}" + (f": {self.detail}" if self.detail else "")


def _label(item: str | Suppression) -> str:
    if isinstance(item, str):
        return item
    if item.name is not None:
        return item.name
    return "transfers to " + ", ".join(str(p) for p in sorted(item.actors))


@dataclass(frozen=True)
class BorderIntervention:
    """At ``t``, apply ``change`` (if any; its time becomes ``t``, its source
    ``INTERVENTION:<name>``) and suppress the border changes named in ``suppress`` that
    are scheduled from ``t`` on (see the module docstring)."""

    t: float
    name: str
    change: BorderChange | None = None
    suppress: tuple[str | Suppression, ...] = ()
    detail: str = ""

    def __post_init__(self) -> None:
        if not math.isfinite(self.t):
            raise ValueError(f"intervention time must be finite, got {self.t}")
        if not self.name:
            raise ValueError("an intervention needs a name")
        if self.change is None and not self.suppress:
            raise ValueError(f"border intervention {self.name!r} changes and suppresses nothing")
        object.__setattr__(self, "suppress", tuple(self.suppress))
        if self.change is not None:
            object.__setattr__(
                self,
                "change",
                dataclasses.replace(
                    self.change,
                    t=float(self.t),
                    source=self.source,
                    name=self.change.name or self.name,
                ),
            )

    @property
    def source(self) -> Source:
        return Source(SourceKind.INTERVENTION, self.name, self.detail)

    def describe(self) -> str:
        parts = []
        if self.change is not None:
            parts.append(f"border change {self.change.operation!r}")
        if self.suppress:
            parts.append(f"suppresses {', '.join(_label(x) for x in self.suppress)}")
        return "; ".join(parts) + (f": {self.detail}" if self.detail else "")


type Intervention = LayerIntervention | StateIntervention | BorderIntervention


def scale_state(
    t: float, name: str, variable: str, factor: float, where: ArrayLike
) -> StateIntervention:
    """Multiply the elements ``where`` (indices) of a nodal state variable by
    ``factor`` at ``t`` (e.g. a massacre, a deportation, a flight)."""
    idx = np.asarray(where, dtype=np.intp).reshape(-1)

    def fn(old: Any) -> Any:
        new = np.array(old, dtype=np.float64)
        new[idx] *= factor
        return new

    return StateIntervention(t, name, variable, fn, idx, f"x{factor:g} at {len(idx)} nodes")
