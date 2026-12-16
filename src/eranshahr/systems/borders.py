"""The border system: the run's border state, its scheduled changes and the ``borders``
table (P6, ``docs/p6-borders.md`` §3.5, §6.1).

:class:`BorderSystem` (plugin ``borders``) owns the state variable
``state.borders.POLITY_STATE``:

- **initial state**: the one the scenario put into the initial state
  (``Scenario.polities``), else every face of the feature layer ``params.layer``
  (``"polities"``) as a unit owned by the polity of the same id
  (``PolityState.from_faces``; then every result equals the P4 run's);
- **changes**: ``params.changes`` (:class:`~eranshahr.state.borders.BorderChange`), each
  applied at the first step at or after its time, with
  :func:`~eranshahr.state.borders.apply_change`. The changes due at a step (from
  ``params.changes`` and from :meth:`BorderSystem.changes_due` of subclasses) are applied
  in the order of their nominal times (stable: equal times keep their order); a change
  whose time falls between steps is applied at the next step. A change before the run's
  start, or one ``changes_due`` hands in before its time, is a ``ValueError`` naming it.
  The history records the step a change was applied at (``BorderHistory.times``), the
  change keeps its nominal time. ``params.until`` drops the changes at or after it (a
  branch point: another system, e.g. the border model, takes over); ``params.suppress``
  drops changes by name (a counterfactual);
- **interventions**: a ``engine.interventions.BorderIntervention`` reaches the system
  (:meth:`BorderSystem.accept_border_intervention`): its change is applied at the step it
  is due, its ``suppress`` names drop the scheduled changes of those names from then on.
  A change that cannot be applied is an error of the scenario (raised with the change's
  name). Each applied change is a
  ``border_change`` event whose causes carry the change's source (HISTORICAL, MODEL,
  INTERVENTION, OVERRIDE) and its own causes; the state's provenance gains the source.
  The historical timeline (P6c) and the border model (P6d) are subclasses that make
  changes: scheduled ones (:meth:`BorderSystem.changes_due`) applied with the
  interventions in the order of their times, then a model's
  (:meth:`BorderSystem.model_changes`), computed from the state after those;
- **shares**: after a change that edits the units' geometry, the new units' node shares
  are derived incrementally from the old ones (``UnitShares.updated``) and registered
  for the new layer (``systems.common.seed_unit_shares``), so the systems'
  ``membership`` does not cut every unit afresh;
- **table** ``borders``: per step and unit, its ``owner`` and ``controller`` (keys
  ``t``, ``unit``), for ensembles to count ownership;
- **table** ``border_versions``: the units' geometry versions: every unit at the first
  step, then at each change the units it added or reshaped (``wkb``: the polygon at the
  layer's ``tol``, WKB) and those it removed (``wkb`` empty), with the state's
  ``version``, the change's ``operation``, ``name`` and ``source``. Ownership changes
  write no rows here (they are in ``borders``).

The system runs first in each year (``before`` the systems that read the polities) so
that they see the year's borders. :attr:`BorderSystem.history` is the run's
:class:`~eranshahr.state.borders.BorderHistory` (reset by ``initialize``).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Protocol

import shapely

from eranshahr.core.provenance import Provenance, Source, SourceKind
from eranshahr.engine.events import Cause
from eranshahr.engine.interventions import BorderIntervention
from eranshahr.engine.output import TableSpec
from eranshahr.engine.scheduler import TIME_TOL
from eranshahr.engine.system import System, SystemContext, Update
from eranshahr.features.ids import FeatureId
from eranshahr.state.borders import (
    POLITY_STATE,
    BorderChange,
    BorderHistory,
    PolityState,
    Suppression,
    apply_change,
    as_suppression,
    state_diff,
)
from eranshahr.systems.common import POLITIES, seed_unit_shares, unit_shares

__all__ = ["BorderParams", "BorderSystem", "ChangePlan", "HistoricalBorders"]


@dataclass(frozen=True)
class BorderParams:
    layer: str = POLITIES
    """Feature layer whose faces make the initial state when the scenario gives none."""
    changes: tuple[BorderChange, ...] = ()
    """Changes to apply at their times."""
    table: bool = True
    """Record the ``borders`` table."""
    until: float | None = None
    """Drop the changes at or after this time (``None``: keep all)."""
    suppress: tuple[str, ...] = ()
    """Drop the changes with these names."""


class BorderSystem(System):
    """The border state and its scheduled changes (see the module docstring)."""

    tables = MappingProxyType(
        {
            "borders": TableSpec(("t", "unit")),
            "border_versions": TableSpec(("t", "version", "unit"), values=()),
        }
    )

    def __init__(
        self,
        params: BorderParams | None = None,
        *,
        name: str = "borders",
        before: tuple[str, ...] = (
            "production",
            "demography",
            "local_exchange",
            "migration",
            "trade",
            "polity",
            "war",
        ),
    ):
        self.params = params or BorderParams()
        self.name = name
        self.outputs = (POLITY_STATE,)
        self.before = before
        self.step = 1.0
        self.history: BorderHistory | None = None
        self._pending: list[BorderChange] = []
        self._versions_started = False
        self._t0 = 0.0
        self._suppressed: set[str] = set()
        self._interventions: list[BorderChange] = []

    def _kept(self, change: BorderChange) -> bool:
        """Whether a scheduled change survives ``params.until`` and the suppressions."""
        until = self.params.until
        return (until is None or change.t < until) and change.name not in self._suppressed

    def initialize(self, ctx: SystemContext) -> Mapping[str, Any]:
        return self._initialize(ctx, self.params.changes)

    def _initialize(
        self,
        ctx: SystemContext,
        changes: Sequence[BorderChange],
        state: PolityState | None = None,
        source: Source | None = None,
    ) -> Mapping[str, Any]:
        """Schedule ``changes`` and start the history from ``state`` (given: it replaces
        the initial one, with ``source``; ``None``: the initial state, or the faces)."""
        self._t0 = ctx.t
        for change in changes:
            self._check_time(change, None)
        self._suppressed = set(self.params.suppress)
        self._interventions = []
        self._pending = sorted((c for c in changes if self._kept(c)), key=lambda c: c.t)
        self._versions_started = False
        if state is not None:
            self.history = BorderHistory.start(ctx.t, state, mesh=ctx.mesh)
            return {
                POLITY_STATE: Update(
                    state, Provenance.of(source or Source(SourceKind.MODEL, self.name))
                )
            }
        if POLITY_STATE in ctx.state:
            initial: PolityState = ctx.state[POLITY_STATE]
            self.history = BorderHistory.start(ctx.t, initial, mesh=ctx.mesh)
            return {}
        layer = ctx.world.features.get(self.params.layer)
        if layer is None:
            raise KeyError(
                f"the border system needs an initial border state or the feature layer "
                f"{self.params.layer!r}"
            )
        faces = PolityState.from_faces(layer, name=self.params.layer)  # type: ignore[arg-type]
        self.history = BorderHistory.start(ctx.t, faces, mesh=ctx.mesh)
        src = Source(SourceKind.OVERRIDE, self.params.layer, "units are the polity faces")
        return {POLITY_STATE: Update(faces, Provenance.of(src))}

    def _check_time(self, change: BorderChange, t: float | None) -> None:
        """``ValueError`` if ``change`` is before the run's start or after the step ``t``
        (``None``: no upper bound)."""
        what = f"border change {change.name or change.operation!r} at {change.t:g}"
        if change.t < self._t0 - TIME_TOL * max(1.0, abs(self._t0)):
            raise ValueError(f"{what} is before the run's start {self._t0:g}")
        if t is not None and change.t > t + TIME_TOL * max(1.0, abs(t)):
            raise ValueError(f"{what} is due later than the step {t:g} it was handed in at")

    def _known_names(self) -> set[str]:
        return {c.name for c in self.params.changes if c.name}

    def _check_names(self, names: Iterable[str]) -> None:
        unknown = sorted(set(names) - self._known_names())
        if unknown:
            raise ValueError(f"no border change named {unknown}")

    def accept_border_intervention(self, iv: BorderIntervention) -> None:
        """Take a border intervention (the simulation calls this at ``iv.t``). Without a
        plan (:class:`HistoricalBorders`), ``suppress`` drops scheduled changes by name
        (unknown names, and actor suppressions, are a ``ValueError``); changes that
        depend on a dropped one are the scenario's concern."""
        if iv.suppress:
            names = []
            for item in iv.suppress:
                sup = as_suppression(item)
                if sup.name is None:
                    raise ValueError(
                        f"intervention {iv.name!r}: an actor suppression needs a historical plan"
                    )
                names.append(sup.name)
            self._check_names(names)
            self._suppressed |= set(names)
            self._pending = [c for c in self._pending if c.name not in self._suppressed]
        if iv.change is not None:
            self._interventions.append(iv.change)

    def model_changes(self, ctx: SystemContext, state: PolityState) -> list[BorderChange]:
        """Changes a model makes at ``ctx.t`` from ``state``, the state after the step's
        scheduled changes and interventions (none here; the border model's, P6d)."""
        return []

    def changes_due(self, ctx: SystemContext, state: PolityState) -> list[BorderChange]:
        """The scheduled changes to apply at ``ctx.t`` (subclasses add theirs)."""
        due = []
        while self._pending and self._pending[0].t <= ctx.t + TIME_TOL:
            due.append(self._pending.pop(0))
        return due

    def run(self, ctx: SystemContext) -> Mapping[str, Any]:
        var = ctx.state.var(POLITY_STATE)
        state: PolityState = var.value
        prov = var.provenance if isinstance(var.provenance, Provenance) else None
        changed = False
        if self.params.table and not self._versions_started:
            self._versions_started = True
            self._record_versions(ctx, state, state.units.ids, (), "initial", "", str(prov or ""))
        due = [c for c in self.changes_due(ctx, state) if c.name not in self._suppressed]
        due += [c for c in self._interventions if c.t <= ctx.t + TIME_TOL]
        self._interventions = [c for c in self._interventions if c.t > ctx.t + TIME_TOL]
        for change in due:
            self._check_time(change, ctx.t)
        state, prov, changed = self._apply(ctx, state, sorted(due, key=lambda c: c.t), prov)
        # a model sees the year's scheduled changes and interventions
        state, prov, more = self._apply(ctx, state, self.model_changes(ctx, state), prov)
        changed = changed or more
        if self.params.table:
            for unit in state.units.ids:
                ctx.record(
                    "borders",
                    unit=str(unit),
                    owner=str(state.owner[unit]),
                    controller=str(state.controller[unit]),
                )
        return {POLITY_STATE: Update(state, prov)} if changed else {}

    def _apply(
        self,
        ctx: SystemContext,
        state: PolityState,
        changes: Sequence[BorderChange],
        prov: Provenance | None,
    ) -> tuple[PolityState, Provenance | None, bool]:
        """Apply ``changes`` in order (logging and recording each)."""
        changed = False
        for change in changes:
            try:
                new = apply_change(state, change, mesh=ctx.mesh)
            except (ValueError, KeyError) as exc:
                raise type(exc)(
                    f"border change {change.name or change.operation!r} at {change.t:g}: {exc}"
                ) from exc
            if new.units is not state.units:
                seed_unit_shares(unit_shares(state.units, ctx.mesh).updated(new.units))
                if self.params.table:
                    old_ids, new_ids = set(state.units.ids), set(new.units.ids)
                    reshaped = [
                        u
                        for u in new.units.ids
                        if u not in old_ids or new.units.geometry(u) is not state.units.geometry(u)
                    ]
                    self._record_versions(
                        ctx,
                        new,
                        reshaped,
                        sorted(old_ids - new_ids),
                        change.operation,
                        change.name,
                        str(change.source),
                    )
            touched = sorted(state_diff(state, new))
            ctx.log.event(
                "border_change",
                f"{change.operation}: {change.name or change.detail or 'border change'} "
                f"({len(touched)} units or polities)",
                magnitude=float(len(touched)),
                unit="features",
                region="|".join(str(f) for f in touched[:20]),
                causes=(
                    Cause(
                        change.name or change.operation,
                        None,
                        detail=change.detail or f"{change.operation} at {change.t:g}",
                        provenance=(Provenance.of(change.source),),
                    ),
                    *change.causes,
                ),
            )
            assert self.history is not None
            self.history = self.history.record(new, change, t=ctx.t)
            prov = Provenance.of(change.source) if prov is None else prov.then(change.source)
            state, changed = new, True
        return state, prov, changed

    @staticmethod
    def _record_versions(
        ctx: SystemContext,
        state: PolityState,
        units: Iterable[FeatureId],
        removed: Iterable[FeatureId],
        operation: str,
        name: str,
        source: str,
    ) -> None:
        common = {"version": state.version, "operation": operation, "name": name, "source": source}
        for u in units:
            wkb = shapely.to_wkb(state.units.geometry(u))
            ctx.record("border_versions", unit=str(u), wkb=bytes(wkb), **common)
        for u in removed:
            ctx.record("border_versions", unit=str(u), wkb=b"", **common)


class ChangePlan(Protocol):
    """What makes the changes of a historical timeline for a counterfactual
    (``data.borders.HistoricalPlan``): suppression acts on the timeline, and the changes
    are derived from the result, so they always replay consistently."""

    def names(self) -> frozenset[str]: ...

    def changes(self, suppress: Sequence[str | Suppression] = ()) -> tuple[BorderChange, ...]: ...


class HistoricalBorders(BorderSystem):
    """Historical mode (``docs/p6-borders.md`` §3.5): the border system replaying a
    timeline's changes at their times. Give either ``changes`` (fixed; ``suppress`` then
    drops changes by name, which must exist; changes depending on a dropped one are the
    caller's concern) or ``plan`` (a :class:`ChangePlan`; ``suppress``: names or
    ``state.borders.Suppression``, e.g. ``suppress_actor``, applied to the timeline before
    the changes are made, so every suppression replays consistently). ``until``: the
    branch point of a branch run (changes from then on are dropped; the border model takes
    over, P6d). A ``BorderIntervention`` that suppresses something at ``t`` replans from
    ``t`` on (with a plan), so the changes still to come stay consistent with the state."""

    def __init__(
        self,
        changes: Iterable[BorderChange] = (),
        *,
        plan: ChangePlan | None = None,
        until: float | None = None,
        suppress: Iterable[str | Suppression] = (),
        layer: str = POLITIES,
        table: bool = True,
        name: str = "borders",
    ) -> None:
        sups = tuple(as_suppression(x) for x in suppress)
        fixed = tuple(changes)
        dropped: tuple[str, ...] = ()
        if plan is not None:
            if fixed:
                raise ValueError("give changes or a plan, not both")
            fixed = plan.changes(sups)  # unknown names raise here
        else:
            if any(x.name is None or x.start != -math.inf for x in sups):
                raise ValueError("actor and timed suppressions need a plan")
            dropped = tuple(str(x.name) for x in sups)
        super().__init__(
            BorderParams(layer=layer, changes=fixed, table=table, until=until, suppress=dropped),
            name=name,
        )
        self.plan = plan
        self.suppressions = sups
        self._check_names(dropped)

    def accept_border_intervention(self, iv: BorderIntervention) -> None:
        if self.plan is None or not iv.suppress:
            super().accept_border_intervention(iv)
            return
        new = tuple(as_suppression(x).from_(iv.t) for x in iv.suppress)
        tol = TIME_TOL * max(1.0, abs(iv.t))
        replanned = [
            c
            for c in self.plan.changes((*self.suppressions, *new))  # unknown names raise
            if c.t >= iv.t - tol and self._kept(c)
        ]
        self.suppressions = (*self.suppressions, *new)
        self._pending = sorted(
            [c for c in self._pending if c.t < iv.t - tol] + replanned, key=lambda c: c.t
        )
        if iv.change is not None:
            self._interventions.append(iv.change)

    def initialize(self, ctx: SystemContext) -> Mapping[str, Any]:
        """As :class:`BorderSystem`, but a run starting inside the timeline catches up:
        the (kept) changes before its start are applied to the initial state (the
        timeline's start) at once, and the history starts from the result. Border
        interventions due at the start come after this (the engine hands them in at the
        first step, not before initialising, which resets them)."""
        t0 = ctx.t
        tol = TIME_TOL * max(1.0, abs(t0))
        early = [c for c in self.params.changes if c.t < t0 - tol]
        if not early:
            return super().initialize(ctx)
        if POLITY_STATE not in ctx.state:
            raise KeyError("a historical run starting inside its timeline needs the initial state")
        self._suppressed = set(self.params.suppress)
        state: PolityState = ctx.state[POLITY_STATE]
        applied = 0
        for change in sorted((c for c in early if self._kept(c)), key=lambda c: c.t):
            try:
                state = apply_change(state, change, mesh=ctx.mesh)
            except (KeyError, ValueError) as exc:
                raise ValueError(f"border change {change.name!r} at {change.t:g}: {exc}") from exc
            applied += 1
        source = Source(
            SourceKind.HISTORICAL,
            self.name,
            f"{applied} changes before {t0:g} applied at the start",
        )
        late = [c for c in self.params.changes if c.t >= t0 - tol]
        return self._initialize(ctx, late, state, source)

    def suppressed(self, *items: str | Suppression) -> HistoricalBorders:
        """The same system with more suppressions (unknown names are a ``ValueError``)."""
        p = self.params
        if self.plan is not None:
            return HistoricalBorders(
                plan=self.plan,
                until=p.until,
                suppress=(*self.suppressions, *items),
                layer=p.layer,
                table=p.table,
                name=self.name,
            )
        return HistoricalBorders(
            p.changes,
            until=p.until,
            suppress=(*p.suppress, *items),
            layer=p.layer,
            table=p.table,
            name=self.name,
        )
