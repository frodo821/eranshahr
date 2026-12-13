"""Why events happened, in one run or across an ensemble.

In one run the event log answers (:class:`~eranshahr.engine.events.EventLog`):
``log.query(kind=..., t0=..., t1=..., region=..., nodes=..., because=...)`` finds
events, ``log.explain(event)`` gives the causal chain as data (each cause's value and the
provenance of its inputs, the events it followed from; ``.assumptions()`` the scenario
assumptions and interventions behind it) and ``log.why(event)`` prints it.

Across an ensemble, :func:`attribution` asks the same question of every member: of the
events matching the filters, how many were caused by an assumption ``what`` (directly or
through earlier events, ``EventLog.because_of``), with their magnitudes; e.g. how often
the famines of the Sawad in 500-530 are attributed to the drought override.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from eranshahr.analysis.ensemble import Ensemble
from eranshahr.core.provenance import Source, SourceKind
from eranshahr.engine.events import Event

__all__ = ["Attribution", "MemberAttribution", "attribution"]


@dataclass(frozen=True)
class MemberAttribution:
    """One member: the matching ``events``, those ``attributed`` to the assumption, and
    the summed magnitudes of both (e.g. famine deaths)."""

    seed: int
    events: int
    attributed: int
    magnitude: float
    attributed_magnitude: float


@dataclass(frozen=True)
class Attribution:
    """:func:`attribution` over the members (in seed order)."""

    what: str
    members: tuple[MemberAttribution, ...]

    @property
    def events(self) -> int:
        return sum(m.events for m in self.members)

    @property
    def attributed(self) -> int:
        return sum(m.attributed for m in self.members)

    @property
    def share(self) -> float:
        """Attributed events over matching events, all members pooled (NaN if none)."""
        return self.attributed / self.events if self.events else float("nan")

    @property
    def magnitude_share(self) -> float:
        """Attributed magnitude over the matching events' magnitude, pooled."""
        tot = sum(m.magnitude for m in self.members)
        return sum(m.attributed_magnitude for m in self.members) / tot if tot > 0 else float("nan")

    @property
    def member_share(self) -> float:
        """The share of the members with at least one attributed event."""
        return sum(m.attributed > 0 for m in self.members) / len(self.members)

    def rows(self) -> list[dict[str, float]]:
        return [
            {
                "seed": float(m.seed),
                "events": float(m.events),
                "attributed": float(m.attributed),
                "magnitude": m.magnitude,
                "attributed_magnitude": m.attributed_magnitude,
            }
            for m in self.members
        ]


def _magnitude(events: Sequence[Event]) -> float:
    """Summed magnitudes (NaN ones left out)."""
    return float(np.nansum([e.magnitude for e in events])) if events else 0.0


def attribution(
    ensemble: Ensemble,
    what: str | SourceKind | Source,
    *,
    kind: str | None = None,
    t0: float | None = None,
    t1: float | None = None,
    region: str | None = None,
    nodes: ArrayLike | None = None,
) -> Attribution:
    """For each member, the events matching ``kind``, ``t0 <= t < t1``, ``region`` and
    ``nodes`` (any shared node) and those among them caused by ``what``
    (see the module docstring)."""
    members = []
    for seed in ensemble.seeds:
        log = ensemble.events(seed)
        found = log.query(kind=kind, t0=t0, t1=t1, region=region, nodes=nodes)
        cited = {e.id for e in log.because_of(what)}
        hit = [e for e in found if e.id in cited]

        members.append(
            MemberAttribution(seed, len(found), len(hit), _magnitude(found), _magnitude(hit))
        )
    return Attribution(str(what), tuple(members))
