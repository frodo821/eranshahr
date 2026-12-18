"""Polities: taxation, military strength and war hooks (fixed borders in P4).

Polities are the faces of a :class:`~eranshahr.features.partition.PartitionLayer`
(default feature name ``"polities"``) with the properties of
:mod:`eranshahr.state.polity` (``tax_rate``, ``trade_tax_rate``, ``mobilization``,
``soldier_cost``, ``military_quality``). Each step, for each polity ``p`` (nodal
quantities summed with the exact node shares, :class:`~eranshahr.state.polity.Membership`)::

    grain_p    = tax_rate * surplus_p
    soldiers_p = min(grain_p / soldier_cost, mobilization * population_p)
    strength_p = military_quality * soldiers_p
    exported_p = surplus_p - soldier_cost * soldiers_p

with ``surplus_p`` the state's grain handed over by production (the rent left after
feeding the non-farm people, the cities and the granaries; with ``collection_slope``
set, each node's share is weighted by the collection efficiency ``e_i = 1 / (1 + s_i /
s_c)``, ``s_i`` the node slope: rugged mountain country, like Daylam under the
Sasanians, yields its rulers less). Soldiers are paid in grain: ``soldier_cost`` is
what a soldier costs beyond his own food (fed with the non-farm people where he lives:
horses, remounts, arms, pay in kind), so the soldiers are people of the population and
their grain is eaten. What the soldiers do not take (and what the polity does not
command, ``1 - tax_rate``, or does not collect) is **exported**: sold out of the
region, so the food balance closes. Trade dues ``trade_tax_rate * trade_p`` (``trade_p``
the trade volume of the cities whose area lies mostly in ``p``) are revenue in coin: they
buy no soldiers, since the grain to feed them is the binding limit. A ``polity`` table
row per polity and step records population, food, the grain, the dues, soldiers, their
grain, the exported grain and strength; with a border state in which some polity is
``external`` (its main body lies outside the study area, P6) also ``external_strength``:
the property of that name, an assumption of the scenario (0 for the others). It is not
added to ``military_strength`` (the campaign model of P6d uses it). The surplus of a unit
occupied by another polity than its owner goes to the occupier, at the efficiency
``occupation_efficiency`` (``e_occ``, default 0.5): the occupier's taxable surplus loses
``(1 - e_occ)`` of the unit's (``Σ_i s_ui surplus_i``, ``s_ui`` the unit's node shares).
That grain is neither taxed nor exported: the table has the column
``grain_occupation_loss`` (it stays in the occupied country, a separate sink), so
``military_grain + grain_exported + grain_occupation_loss = surplus``. The column is
written from the start when the border state is not one unit per polity (P6 runs), else
from the first occupation on (so a run whose units are the P4 faces stays identical to
P4). Without occupied units nothing changes.

**Herder mobilisation** (``herder_mobilization`` ``μ_h``, off by default; G6 fix 2,
``docs/g6-expansion-diagnosis.md`` §14): a herding people's soldiers are its men who can
ride and shoot, mounted on their own horses and fed by their own herds (Shiji 110: "every
man strong enough to draw a bow is an armoured horseman"; "they eat the meat of their
herds and drink their milk"): they cost the state no grain. The herders ``H_p`` are the
herding labour (the livelihoods ``herders``, ``pastoral`` and ``transhumant``: whole households) of
the nodes where herding is at least ``herder_threshold`` of the farm labour (a herding
community, not the villagers of a farming node who keep some livestock; Khazanov's
predominance of pastoralism)::

    soldiers_p = min(grain_p / soldier_cost, mobilization * (population_p - H_p))
                 + μ_h * H_p
    military_grain_p = soldier_cost * (the first term)

The table gets the columns ``herders`` and ``herder_soldiers``, and the system writes
``military_grain`` (by polity) for the border model's fiscal weariness (the pay is no longer
``soldier_cost`` times the soldiers). Without the livelihoods in the state ``H_p`` = 0.
Off (``None``): the formula above with ``H_p`` = 0, nothing written.

**``grain_exported`` under ``state_grain = "elite"``** (the global runs, ``docs/global.md``
§4.4, G5 decision 2026-12-17): nothing leaves the mesh there; the column is the polity's
surplus not spent on soldiers or lost to occupation, and production feeds that grain to
the ruling households in the cities it reaches (``ProductionSystem.elite_grain``). The name
is kept (the regional tables, where it does leave the study area, stay identical); read it
as "surplus left to the elite".

**War hooks** (:class:`WarSystem`, :class:`~eranshahr.state.polity.War`, a scenario
assumption): while a war ``[start, end)`` is active, nodes of either side get the war
pressure ``intensity * exp(-d / width)`` (``d``: distance to the frontier the sides
share, by controller; on node-set units, G6, to the midpoints of the mesh edges between
the two sides' nodes; the maximum over active wars), which demography turns into deaths
and migration into flight **in the same year** (the war system runs before them: ``before=
("demography", "migration")``). A war the border model ended early (state ``wars_ended``,
P6d.2) brings no pressure from then on; a war the border model starts itself (state
``model_wars``, a renewed truce) brings pressure like a hook (its ``war`` event is the
border model's). A ``war`` event is logged at the first instant of the war
(with both sides' last military strengths as causes). The polity system writes
``military_strength`` (by polity) for it.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np
from numpy.typing import NDArray

from eranshahr.core.provenance import Provenance, Source, SourceKind
from eranshahr.core.uncertain import Param
from eranshahr.engine.events import Cause
from eranshahr.engine.output import TableSpec
from eranshahr.engine.system import System, SystemContext, param
from eranshahr.features.border_ops import distance_to_edges
from eranshahr.features.ids import FeatureId
from eranshahr.state.borders import UNOWNED, frontier_edges
from eranshahr.state.polity import War, frontier_distance
from eranshahr.systems.common import (
    FOOD,
    GARRISON,
    LIVELIHOODS,
    MILITARY_GRAIN,
    MILITARY_STRENGTH,
    MOBILIZABLE,
    MOBILIZATION_WEIGHT,
    MODEL_WARS,
    POLITIES,
    POLITY_STATE,
    POPULATION,
    SURPLUS,
    TRADE_INCOME,
    WAR_PRESSURE,
    WARS_ENDED,
    cached,
    membership,
    polity_state,
    unit_shares,
)

__all__ = ["PolityParams", "PolitySystem", "WarParams", "WarSystem"]


@dataclass(frozen=True)
class PolityParams:
    layer: str = POLITIES
    cities: str = "cities"
    collection_slope: float | None = None
    """``s_c`` (m/m): node slope at which half the surplus escapes the tax collector
    (``None``: everywhere collected alike). A first step toward semi-autonomous
    mountain peoples; remoteness and dynamic control belong to P6."""
    occupation_efficiency: Param = 0.5
    """``e_occ`` (P6d): the share of an occupied unit's surplus its occupier collects
    (``docs/p6-borders.md`` §6.4; an assumption: the occupier holds the towns and roads,
    not the whole countryside). Only units whose controller is not their owner."""
    herder_mobilization: Param | None = None
    """``μ_h`` (G6 fix 2): the share of the herding persons that are soldiers fed by their
    herds, not by the state's grain (module docstring). ``None``: off (every soldier is paid
    in grain, the P4-G6 fix 1 rule). The global model mode's 0.1 (【仮置】: the order of the
    one steppe muster with a credible count, Chinggis Khan's 95 thousands of 1206 out of a
    people of 0.7-1 million, 要確認; the Shiji's "every man who can draw a bow" is the upper
    bound, about a quarter; ``docs/g6-expansion-diagnosis.md`` §14.1)."""
    herders: tuple[str, ...] = ("pastoral", "transhumant")
    """The herding livelihoods (``herder_mobilization``)."""
    herder_threshold: float = 0.5
    """The share of a node's farm labour in the herding livelihoods from which its herders
    count as a herding community (``herder_mobilization``; 0.5: herding predominates,
    Khazanov 1984's criterion of pastoral nomadism, the cut itself 【仮置】). 0: every herder."""

    mobilizable: bool = False
    """Write the state ``mobilizable`` (each node's herders at ``herder_threshold`` and
    ``μ_h``; zeros and 0 without herder mobilisation) for the border model's potential
    resistance (``BorderModelParams.holding_resistance``). The run is the same either way
    unless that reads it."""
    integrated_mobilization: bool = False
    """Raise new land only as far as it is integrated (``BorderModelParams.
    holding_mobilization``, condition B4 of ``docs/g6-expansion-diagnosis.md`` §18): with
    the state ``mobilization_weight`` ``w`` (per node, ``κ_u`` on new land, 1 elsewhere),
    ``soldiers_p = min(grain_p / soldier_cost, mobilization * Σ w (P - H)) + μ_h Σ w H``:
    the people and herders of new land count at ``κ_u`` toward the soldiers (the grain, the
    tax, stays whole: candidate 4's tax efficiency would weigh it by the same ``w``).
    Without the state (before the border model's first year), ``w`` = 1."""

    integrated_taxation: bool = False
    """New land yields its surplus to the tax as far as it is integrated (candidate 4,
    second half, ``docs/g6-expansion-diagnosis.md`` §20; ``BorderModelParams.
    holding_taxation``): with the state ``mobilization_weight`` ``w`` (``κ_u`` on new land,
    1 elsewhere), each node's taxable surplus is weighted by ``e_occ + (1 - e_occ) w``
    (``e_occ`` = ``occupation_efficiency``: an occupier's share when the land is ceded, the
    whole when it is integrated; Kiser 1994, Stasavage 2010 on the cost of collecting from
    land the ruler does not control). The grain not collected stays in the country, as the
    occupation's (column ``grain_integration_loss``, so ``military_grain + grain_exported
    + grain_occupation_loss + grain_integration_loss = surplus``). The weight is on the
    grain, ``integrated_mobilization``'s on the people: each term of the soldiers' ``min``
    is weighed once. Without the state, ``w`` = 1."""
    garrison_drain: bool = False
    """The garrison of new land does not fight elsewhere (candidate 4, second half, §20;
    ``BorderModelParams.holding_garrison``): ``military_strength = max(0, quality x
    soldiers - G)`` with ``G`` the state ``garrison`` of the polity (strength units). The
    table's ``soldiers`` stay the soldiers raised; the column ``garrison`` is ``G``."""

    herding_record: float | None = None
    """Diagnostic (G-6, ``docs/evaluation-criteria.md`` §3): the ``polity`` table gets the
    column ``herding`` every year (the herding labour of the nodes where it is at least
    ``herding_record_share`` of the farm labour, capped at the population: the criteria's
    herders, the same whatever ``herder_mobilization``), and in this year the table
    ``herding_nodes`` (per node with herding labour: ``herding`` and ``farm`` labour). The
    livelihoods are those the system reads (lagged). ``None``: off, nothing recorded; the
    run is the same either way."""
    herding_record_share: float = 0.5
    """The criteria's herding node (``herding_record``): herding labour at least this share
    of the farm labour (``docs/evaluation-criteria.md`` G-6)."""

    def __post_init__(self) -> None:
        if not 0.0 <= self.herder_threshold <= 1.0:
            raise ValueError(f"herder_threshold must be in [0, 1], got {self.herder_threshold}")
        if not 0.0 <= self.herding_record_share <= 1.0:
            raise ValueError(
                f"herding_record_share must be in [0, 1], got {self.herding_record_share}"
            )


@dataclass(frozen=True)
class WarParams:
    wars: tuple[War, ...] = ()
    layer: str = POLITIES
    loss_table: bool = False
    """Diagnostic (§13.21): a ``war_losses`` row per active war and year, its
    ``exposure`` ``Σ_i P_i w_i`` (persons x pressure over the nodes where this war's
    pressure is the largest, the one demography counts; ``P`` the population before the
    year's deaths): demography's war deaths are about ``war_mortality x exposure``. Off:
    no table (the run is the same either way)."""


class PolitySystem(System):
    """Taxes, armies and war pressure (see the module docstring)."""

    tables = MappingProxyType(
        {"polity": TableSpec(("t", "polity")), "herding_nodes": TableSpec(("t", "node"))}
    )

    def __init__(self, params: PolityParams | None = None, *, name: str = "polity"):
        self.params = params or PolityParams()
        self.name = name
        self.inputs = (POPULATION, FOOD, SURPLUS)
        self.optional = (TRADE_INCOME, WAR_PRESSURE, POLITY_STATE)
        self.outputs = (MILITARY_STRENGTH,)
        if self.params.herder_mobilization is not None:
            self.optional = (*self.optional, LIVELIHOODS)
            self.outputs = (*self.outputs, MILITARY_GRAIN)
        elif self.params.herding_record is not None:
            self.optional = (*self.optional, LIVELIHOODS)
        if self.params.mobilizable:
            if LIVELIHOODS not in self.optional:
                self.optional = (*self.optional, LIVELIHOODS)
            self.outputs = (*self.outputs, MOBILIZABLE)
        if self.params.integrated_mobilization or self.params.integrated_taxation:
            self.optional = (*self.optional, MOBILIZATION_WEIGHT)
        if self.params.garrison_drain:
            self.optional = (*self.optional, GARRISON)
        self.after = ("war",)
        self.step = 1.0
        self._loss_column = False

    def initialize(self, ctx: SystemContext) -> Mapping[str, Any]:
        self._loss_column = False
        return {}

    def _city_polity(self, ctx: SystemContext) -> dict[FeatureId, FeatureId | None]:
        """The polity holding most of each city's area: with a border state, the
        controller of the city's main unit (the units are cut once per units layer);
        otherwise the city's main face."""
        cities = ctx.world.features.get(self.params.cities)
        if cities is None:
            return {}
        state = polity_state(ctx)
        layer = state.units if state is not None else ctx.world.features[self.params.layer]
        faces: dict[FeatureId, FeatureId | None] = cached(
            cities,
            ("primary_face",),
            lambda: {f: cities.primary_face(f, layer) for f in cities.ids},  # type: ignore[attr-defined]
            deps=(layer,),
        )
        if state is None:
            return faces
        return {c: (None if u is None else state.controller[u]) for c, u in faces.items()}

    def _slopes(self, ctx: SystemContext) -> NDArray[np.float64]:
        """Node slopes (m/m) of the elevation at the start, cached per mesh."""
        from eranshahr.layers.names import ELEVATION
        from eranshahr.mesh.fields import MeshField
        from eranshahr.space.cost import node_slopes

        if not ctx.has_layer(ELEVATION.name):
            return np.zeros(ctx.mesh.n_nodes)
        layer = ctx.world.layers.get(ELEVATION.name)
        return cached(  # type: ignore[no-any-return]
            ctx.mesh,
            ("slopes", ctx.t0),
            lambda: np.asarray(
                node_slopes(MeshField(ctx.mesh, ctx.values(ELEVATION.name, ctx.t0))),
                dtype=np.float64,
            ),
            deps=(layer,),
        )

    @staticmethod
    def _occupied(
        ctx: SystemContext,
    ) -> Callable[[NDArray[np.float64]], dict[FeatureId, float]] | None:
        """A function from nodal values to their totals over the occupied units (whose
        controller is not their owner) by occupier; ``None`` without a border state or
        without such units (then nothing changes)."""
        state = polity_state(ctx)
        if state is None:
            return None
        rows = [
            (k, state.controller[u])
            for k, u in enumerate(state.units.ids)
            if state.controller[u] != state.owner[u]
        ]
        if not rows:
            return None
        shares = unit_shares(state.units, ctx.mesh).shares

        def totals(values: NDArray[np.float64]) -> dict[FeatureId, float]:
            out: dict[FeatureId, float] = {}
            for k, by in rows:
                out[by] = out.get(by, 0.0) + float((shares[k] @ values).sum())
            return out

        return totals

    def _herding(self, ctx: SystemContext) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Each node's herding labour (the ``herders`` livelihoods) and farm labour
        (persons); zeros without the livelihoods."""
        if LIVELIHOODS not in ctx.state:
            z = np.zeros(ctx.mesh.n_nodes)
            return z, z
        lv = ctx.state[LIVELIHOODS]
        rows = [lv.names.index(n) for n in self.params.herders if n in lv.names]
        labour = np.asarray(lv.labour, dtype=np.float64)
        farm = labour.sum(axis=0)
        if not rows:
            return np.zeros(labour.shape[1]), farm
        return labour[rows].sum(axis=0), farm

    def _herders(self, ctx: SystemContext, threshold: float | None = None) -> NDArray[np.float64]:
        """The herders of each node (``herder_mobilization``): the herding labour of the
        nodes where it is at least ``threshold`` (default ``herder_threshold``) of the farm
        labour, persons."""
        herd, farm = self._herding(ctx)
        cut = self.params.herder_threshold if threshold is None else threshold
        share = np.divide(herd, farm, out=np.zeros_like(herd), where=farm > 0)
        out: NDArray[np.float64] = np.where((herd > 0) & (share >= cut), herd, 0.0)
        return out

    def run(self, ctx: SystemContext) -> Mapping[str, Any]:
        m = membership(ctx, self.params.layer)
        if m is None:
            raise KeyError(f"the polity system needs the feature layer {self.params.layer!r}")
        pop = m.totals(ctx.state[POPULATION])
        food = m.totals(ctx.state[FOOD])
        surplus = m.totals(ctx.state[SURPLUS])
        taxable = surplus
        s_c = self.params.collection_slope
        if s_c is not None:
            eff = 1.0 / (1.0 + self._slopes(ctx) / s_c)
            taxable = m.totals(eff * np.asarray(ctx.state[SURPLUS], dtype=np.float64))
        integration: dict[FeatureId, float] | None = None
        if self.params.integrated_taxation and MOBILIZATION_WEIGHT in ctx.state:
            e_occ = param(self.params.occupation_efficiency)
            w_tax = e_occ + (1.0 - e_occ) * np.asarray(
                ctx.state[MOBILIZATION_WEIGHT], dtype=np.float64
            )
            values = np.asarray(ctx.state[SURPLUS], dtype=np.float64)
            if s_c is not None:
                values = eff * values
            integration = dict(m.totals((1.0 - w_tax) * values))
            taxable = {f: taxable[f] - integration[f] for f in m.ids}
        occupied = self._occupied(ctx)
        loss: dict[FeatureId, float] = dict.fromkeys(m.ids, 0.0)
        if occupied:
            values = np.asarray(ctx.state[SURPLUS], dtype=np.float64)
            if s_c is not None:
                values = eff * values
            lost = 1.0 - param(self.params.occupation_efficiency)
            taxable = dict(taxable)
            for occupier, total in occupied(values).items():
                taxable[occupier] -= lost * total
                loss[occupier] = loss.get(occupier, 0.0) + lost * total
        trade: dict[FeatureId, float] = dict.fromkeys(m.ids, 0.0)
        if TRADE_INCOME in ctx.state:
            owner = self._city_polity(ctx)
            for city, volume in ctx.state[TRADE_INCOME].items():
                face = owner.get(city)
                if face in trade:  # not None, nor a city of no polity
                    trade[face] += float(volume)
        war = (
            np.asarray(ctx.state[WAR_PRESSURE], dtype=np.float64)
            if WAR_PRESSURE in ctx.state
            else np.zeros(ctx.mesh.n_nodes)
        )
        at_war = {f: bool(np.any(war[m.nodes_of(f)] > 0)) for f in m.ids}
        state = polity_state(ctx)
        external: dict[FeatureId, float] | None = None
        if state is not None and any(state.polities[f].external for f in m.ids):
            external = {
                f: float(state.polities[f].properties.get("external_strength", 0.0)) for f in m.ids
            }
        if state is not None and not self._loss_column:
            self._loss_column = bool(occupied) or any(
                len(state.units_of(p)) != 1 for p in state.active
            )
        herders: Mapping[FeatureId, float] | None = None
        mu_h = 0.0
        node_herders: NDArray[np.float64] | None = None
        if self.params.herder_mobilization is not None:
            node_herders = self._herders(ctx)
            herders = m.totals(node_herders)
            mu_h = param(self.params.herder_mobilization)
        raised_pop: Mapping[FeatureId, float] = pop
        raised_herders = herders
        if self.params.integrated_mobilization and MOBILIZATION_WEIGHT in ctx.state:
            w = np.asarray(ctx.state[MOBILIZATION_WEIGHT], dtype=np.float64)
            raised_pop = m.totals(w * np.asarray(ctx.state[POPULATION], dtype=np.float64))
            if node_herders is not None:
                raised_herders = m.totals(w * node_herders)
        herding: Mapping[FeatureId, float] | None = None
        rec = self.params.herding_record
        if rec is not None:
            herding = m.totals(self._herders(ctx, self.params.herding_record_share))
            if abs(ctx.t - rec) < 1e-9:
                herd, farm = self._herding(ctx)
                for k in np.flatnonzero(herd > 0).tolist():
                    ctx.record("herding_nodes", node=k, herding=herd[k], farm=farm[k])
        garrison: Mapping[FeatureId, float] | None = None
        if self.params.garrison_drain:
            garrison = ctx.state.get(GARRISON) or {}
        strength: dict[FeatureId, float] = {}
        pay: dict[FeatureId, float] = {}
        for f in m.ids:
            grain = m.property(f, "tax_rate") * taxable[f]
            dues = m.property(f, "trade_tax_rate") * trade[f]
            cost = m.property(f, "soldier_cost")
            h = 0.0 if herders is None else min(float(herders[f]), float(pop[f]))
            if raised_pop is pop:
                h_r, pop_r = h, pop[f]
            else:  # integrated_mobilization: new land raised at κ
                pop_r = float(raised_pop[f])
                h_r = 0.0 if raised_herders is None else min(float(raised_herders[f]), pop_r)
            soldiers = min(
                grain / cost if cost > 0 else 0.0,
                m.property(f, "mobilization") * (pop_r - h_r),  # pop - 0.0 is pop exactly
            )
            military_grain = soldiers * cost
            pay[f] = military_grain
            herder_soldiers = 0.0
            if herders is not None:  # fed by their herds: no grain (module docstring)
                herder_soldiers = mu_h * h_r
                soldiers += herder_soldiers
            strength[f] = m.property(f, "military_quality") * soldiers
            kept = 0.0
            if garrison is not None:
                kept = float(garrison.get(f, 0.0))
                strength[f] = max(0.0, strength[f] - kept)
            lost_new = 0.0 if integration is None else integration[f]
            ctx.record(
                "polity",
                polity=str(f),
                population=pop[f],
                food=food[f],
                surplus=surplus[f],
                trade=trade[f],
                tax=grain,
                tax_trade=dues,
                soldiers=soldiers,
                military_grain=military_grain,
                grain_exported=surplus[f] - military_grain - loss[f] - lost_new,
                military_strength=strength[f],
                at_war=at_war[f],
                **({} if external is None else {"external_strength": external[f]}),
                **({"grain_occupation_loss": loss[f]} if self._loss_column else {}),
                **({} if integration is None else {"grain_integration_loss": lost_new}),
                **({} if garrison is None else {"garrison": kept}),
                **({} if herders is None else {"herders": h, "herder_soldiers": herder_soldiers}),
                **({} if herding is None else {"herding": min(float(herding[f]), float(pop[f]))}),
            )
        out: dict[str, Any] = {MILITARY_STRENGTH: MappingProxyType(strength)}
        if herders is not None:
            out[MILITARY_GRAIN] = MappingProxyType(pay)
        if self.params.mobilizable:
            out[MOBILIZABLE] = MappingProxyType(
                {
                    "herders": node_herders
                    if node_herders is not None
                    else np.zeros(ctx.mesh.n_nodes),
                    "mu_h": mu_h,
                }
            )
        return out


class WarSystem(System):
    """War pressure from the war hooks (see the module docstring)."""

    def __init__(
        self,
        params: WarParams | None = None,
        *,
        name: str = "war",
        before: tuple[str, ...] = ("demography", "migration"),
    ):
        self.params = params or WarParams()
        self.name = name
        self.optional = (MILITARY_STRENGTH, POLITY_STATE, WARS_ENDED, MODEL_WARS)
        self.outputs = (WAR_PRESSURE,)
        self.before = before
        self.step = 1.0
        self._stopped: set[str] = set()
        if self.params.loss_table:  # population last written (no ordering edge)
            self.optional = (*self.optional, POPULATION)
            self.tables = MappingProxyType({"war_losses": TableSpec(("t", "war"))})

    def initialize(self, ctx: SystemContext) -> Mapping[str, Any]:
        self._stopped = set()
        return {}

    def _stop_if_side_gone(self, ctx: SystemContext, war: War, ids: Sequence[FeatureId]) -> bool:
        """Whether ``war`` has a side that is not (or no longer) a polity of the run (it
        ended, ``EndPolity``, or is ``polity:none``): such a war stops, with a
        ``war_stopped`` event the first time."""
        gone = [s for s in war.sides if s not in ids]
        if not gone:
            return False
        if war.name not in self._stopped:
            self._stopped.add(war.name)
            ctx.log.event(
                "war_stopped",
                f"{war.name} stops: {', '.join(map(str, gone))} is no polity of the run",
                unit="",
                region="|".join(map(str, war.sides)),
                causes=(Cause(f"{gone[0]} gone", None, detail="the side has ended or never was"),),
            )
        return True

    def _pressure(self, ctx: SystemContext, war: War) -> NDArray[np.float64]:
        """``exp(-d / width)`` on both sides' nodes (``d``: distance to their frontier),
        cached on the border state (or, without one, on the polity layer)."""
        state = polity_state(ctx)
        owner: Any = state if state is not None else ctx.world.features[self.params.layer]
        m = membership(ctx, self.params.layer)
        assert m is not None

        def distance(a: FeatureId, b: FeatureId) -> NDArray[np.float64]:
            if state is None:
                return frontier_distance(owner, a, b, ctx.mesh.xy)
            if hasattr(state.units, "frontier_distance"):  # node-set units (G6, the globe)
                ids = state.units.ids
                ca = np.array([a != UNOWNED and state.controller[u] == a for u in ids])
                cb = np.array([b != UNOWNED and state.controller[u] == b for u in ids])
                out: NDArray[np.float64] = state.units.frontier_distance(ca, cb)
                return out
            nodes = ctx.mesh.xy
            chart = ctx.world.charts.chart_for(nodes)
            return distance_to_edges(state.units, frontier_edges(state, a, b), nodes, chart)

        def make() -> NDArray[np.float64]:
            a, b = war.sides
            d = distance(a, b)
            sides = np.zeros(ctx.mesh.n_nodes, dtype=bool)
            sides[m.nodes_of(a)] = True
            sides[m.nodes_of(b)] = True
            out = np.where(sides & np.isfinite(d), np.exp(-d / war.width), 0.0)
            out.setflags(write=False)
            return out

        return war.intensity * cached(owner, ("war", war.sides, war.width), make, deps=(ctx.mesh,))  # type: ignore[no-any-return]

    def run(self, ctx: SystemContext) -> Mapping[str, Any]:
        ended: Mapping[str, float] = (
            ctx.state.get(WARS_ENDED, {}) if WARS_ENDED in ctx.state else {}
        )
        started: Mapping[str, War] = (
            ctx.state.get(MODEL_WARS, {}) if MODEL_WARS in ctx.state else {}
        )
        active = [
            w
            for w in (*self.params.wars, *started.values())
            if w.active(ctx.t) and w.name not in ended
        ]
        if active:
            m = membership(ctx, self.params.layer)
            if m is not None:
                active = [w for w in active if not self._stop_if_side_gone(ctx, w, m.ids)]
        strength: Mapping[FeatureId, float] = ctx.state.get(MILITARY_STRENGTH, {})
        pressure = np.zeros(ctx.mesh.n_nodes)
        which = np.full(ctx.mesh.n_nodes, -1, dtype=np.intp)
        for k, war in enumerate(active):
            w = self._pressure(ctx, war)
            if self.params.loss_table:
                which = np.where(w > pressure, k, which)
            pressure = np.maximum(pressure, w)
            if war.start <= ctx.t < war.start + ctx.dt and war.name not in started:
                a, b = war.sides
                ctx.log.event(
                    "war",
                    f"{war.name}: {a} against {b} until {war.end:g}",
                    magnitude=war.intensity,
                    unit="intensity",
                    region=f"{a}|{b}",
                    nodes=np.flatnonzero(self._pressure(ctx, war) > 0.05 * war.intensity),
                    causes=(
                        Cause(
                            war.name,
                            None,
                            detail=f"war hook {war.start:g}-{war.end:g}",
                            provenance=(
                                Provenance.of(Source(SourceKind.OVERRIDE, war.name, "war hook")),
                            ),
                        ),
                        Cause(f"strength of {a}", strength.get(a, math.nan), "soldiers"),
                        Cause(f"strength of {b}", strength.get(b, math.nan), "soldiers"),
                    ),
                )
        if self.params.loss_table and POPULATION in ctx.state:
            pop = np.asarray(ctx.state[POPULATION], dtype=np.float64)
            civil = {w.name for w in started.values() if w.name.startswith("civil war ")}
            for k, war in enumerate(active):
                here = which == k
                ctx.record(
                    "war_losses",
                    war=war.name,
                    exposure=float((pop[here] * np.clip(pressure[here], 0.0, 1.0)).sum()),
                    civil=war.name in civil,
                )
        return {WAR_PRESSURE: pressure}
