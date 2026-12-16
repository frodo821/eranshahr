"""Trade between cities: a gravity model on the directed routing graph.

Cities are the areas of an :class:`~eranshahr.features.area.AreaLayer` (default feature
name ``"cities"``) with the properties ``population`` (estimated inhabitants at the
start), and optionally ``founded`` and ``abandoned`` (years; a city trades in
``[founded, abandoned)``). A city sits at the mesh node nearest to its area's
representative point.

**Mass.** A city's mass follows its hinterland: ``M_c(t) = pop_c * H_c(t) / H_c(t0)``,
``H_c`` the population of the mesh nodes within route cost ``hinterland`` of the city
node (``H_c(t0)`` is stored as the state ``city_reference`` at the start).

**Flows.** From city ``a`` to city ``b`` (both active, ``a != b``), in grain-equivalent
kilograms per year::

    T_ab = κ * M_a * M_b / M_ref * exp(-c_ab / λ)

``c_ab`` the cheapest route cost from ``a`` to ``b`` on the routing graph (directed:
``c_ab != c_ba`` along rivers), ``λ`` the distance scale and ``κ`` the trade intensity
(kg/yr exchanged per person of the partner's mass ``M_ref``). Closer or bigger cities
trade more; a road, a navigable river or the sea lowers ``c`` and raises the flow.

**Routes.** Each flow follows its cheapest route; the flow over every arc (``routes``
table: arc, its ends, their coordinates ``x0, y0, x1, y1`` and ``length`` (m), label,
flow) shows which roads, rivers and sea lanes carry trade. Arc indices are those of the
graph of that year (the graph is rebuilt when its inputs change, and boat arcs come and
go with the river flow), so compare arcs across years by their coordinates. Routes and
costs are computed once per routing graph.

**Borders** (P6d, ``docs/p6-borders.md`` §6.5; off by default). With a border state,
``border_cost > 0`` adds a toll on each border crossed: ``c'_ab = c_ab + n_ab *
border_cost``, ``n_ab`` the arcs of the cheapest route whose two ends lie in units of two
different polities (by controller; ends in units of no polity are not counted). The route
itself is not changed (the graph knows no borders); only its cost, so the flow. With
``war_closure > 0``, the flows between cities of two polities at war (``wars``, the war
hooks, and the border model's own wars, state ``model_wars``) are scaled by ``1 -
war_closure``. With both at 0 nothing changes; either set without a border state is an
error (it could not act). The flows move no grain: the frictions change the trade
volumes (``trade_income``, the polities' trade dues in coin) and nothing else.

Outputs: ``trade_income`` (per city: exports + imports, kg/yr; a polity taxes its
cities' trade), ``urban_pull`` (``M_c`` at each city node, pulling migrants) and tables
``trade`` (per pair), ``routes`` (per arc) and ``cities`` (mass and volume per city).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np
import scipy.sparse
import scipy.sparse.csgraph
import shapely
from numpy.typing import NDArray

from eranshahr.core.uncertain import Param
from eranshahr.engine.output import TableSpec
from eranshahr.engine.system import System, SystemContext, param
from eranshahr.features.ids import FeatureId
from eranshahr.space.routing import RoutingGraph
from eranshahr.state.borders import UNOWNED, PolityState
from eranshahr.state.polity import War
from eranshahr.systems.common import (
    CITY_REFERENCE,
    MODEL_WARS,
    POLITY_STATE,
    POPULATION,
    TRADE_INCOME,
    URBAN_PULL,
    WARS_ENDED,
    cached,
    polity_state,
)

__all__ = [
    "CityNetwork",
    "TradeParams",
    "TradeSystem",
    "city_network",
    "graph_node_polities",
    "gravity_flows",
]


@dataclass(frozen=True)
class TradeParams:
    intensity: Param = 10.0
    """``κ`` (kg/yr per person of partner mass ``M_ref``): with the defaults, trade taxes
    are a few per cent of the land tax, as in agrarian empires."""
    reference_mass: float = 100_000.0
    """``M_ref`` (persons)."""
    distance_scale: Param = 400_000.0
    """``λ`` (route cost, metre-equivalents)."""
    hinterland: Param = 50_000.0
    """Route cost radius of a city's hinterland."""
    cities: str = "cities"
    """The city feature layer."""
    record_routes: bool = True
    border_cost: Param = 0.0
    """Toll per border crossed on a route (route cost, metre-equivalents; 0: none). An
    assumption of the order of 1e5 (要確認), like a 100 km detour per customs post."""
    war_closure: Param = 0.0
    """Share of the trade between two polities at war that stops (0: none)."""
    wars: tuple[War, ...] = ()
    """The war hooks ``war_closure`` reads."""


@dataclass(frozen=True, eq=False)
class CityNetwork:
    """Cities on a routing graph: ``ids``, their ``nodes`` (mesh node of each city),
    ``costs`` (``(C, C)``, route cost from row city to column city, ``inf`` if
    unreachable; 0 on the diagonal), the ``paths`` (sparse ``(C*C, A)``: row ``a*C + b``
    has a 1 for every arc on the route from ``a`` to ``b``) and each city's
    ``hinterland`` (mesh nodes within the hinterland cost)."""

    ids: tuple[FeatureId, ...]
    nodes: NDArray[np.intp]
    costs: NDArray[np.float64]
    paths: scipy.sparse.csr_matrix
    hinterland: tuple[NDArray[np.intp], ...]


def _arc_lookup(graph: RoutingGraph) -> scipy.sparse.csr_matrix:
    """``(V, V)`` sparse: 1 + the index of the cheapest arc from row to column."""
    rows, cols, w = graph.arcs[:, 0], graph.arcs[:, 1], graph.weights
    order = np.lexsort((np.arange(len(w)), w, cols, rows))
    rows, cols = rows[order], cols[order]
    first = np.ones(len(rows), dtype=bool)
    first[1:] = (rows[1:] != rows[:-1]) | (cols[1:] != cols[:-1])
    n = graph.n_nodes
    return scipy.sparse.csr_matrix(
        (order[first] + 1, (rows[first], cols[first])), shape=(n, n), dtype=np.int64
    )


def city_network(graph: RoutingGraph, cities: Any, hinterland: float) -> CityNetwork:
    """The cities of the area layer ``cities`` on ``graph`` (cached per graph, layer and
    hinterland). Each city sits at the graph node nearest its representative point; two
    cities at the same node are given the straight distance between their points (at
    the node's cost per metre) as their route cost, not 0. Their route uses no arcs."""

    def make() -> CityNetwork:
        ids = tuple(cities.ids)
        pts = np.array(
            [shapely.get_coordinates(cities.geometry(f).representative_point())[0] for f in ids]
        ).reshape(-1, 2)
        nodes = graph.nearest_nodes(pts) if len(ids) else np.zeros(0, dtype=np.intp)
        c = len(ids)
        csg = graph.to_csgraph()
        if c == 0:
            empty = scipy.sparse.csr_matrix((0, graph.n_arcs))
            return CityNetwork(ids, nodes, np.zeros((0, 0)), empty, ())
        dist, pred = scipy.sparse.csgraph.dijkstra(
            csg, directed=True, indices=nodes, return_predecessors=True
        )
        costs = np.asarray(dist[:, nodes], dtype=np.float64)
        # two cities snapped to the same graph node would trade at cost 0 (the largest
        # flow possible): give them the straight distance between their points at that
        # node's terrain cost instead
        same = (nodes[:, None] == nodes[None, :]) & ~np.eye(c, dtype=bool)
        if same.any():
            if graph.is_sphere:
                gap = graph.segment_lengths(pts[:, None, :], pts[None, :, :])
            else:
                gap = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
            floor = gap * graph.node_costs[nodes][:, None]
            costs = np.where(same, np.maximum(costs, floor), costs)
        np.fill_diagonal(costs, 0.0)
        lookup = _arc_lookup(graph)
        rows: list[NDArray[np.int64]] = []
        cols: list[NDArray[np.int64]] = []
        for a in range(c):
            targets = np.array([b for b in range(c) if b != a and np.isfinite(costs[a, b])])
            if not len(targets):
                continue
            cur = nodes[targets].astype(np.int64)
            pair = (a * c + targets).astype(np.int64)
            src = int(nodes[a])
            live = cur != src
            while live.any():
                head = cur[live]
                tail = pred[a, head].astype(np.int64)
                arc = np.asarray(lookup[tail, head]).reshape(-1) - 1
                rows.append(pair[live])
                cols.append(arc)
                cur[live] = tail
                live = cur != src
        data = np.ones(sum(len(r) for r in rows))
        paths = scipy.sparse.csr_matrix(
            (
                data,
                (
                    np.concatenate(rows) if rows else np.zeros(0, np.int64),
                    np.concatenate(cols) if cols else np.zeros(0, np.int64),
                ),
            ),
            shape=(c * c, graph.n_arcs),
        )
        near = scipy.sparse.csgraph.dijkstra(csg, directed=True, indices=nodes, limit=hinterland)
        nm = graph.n_mesh_nodes
        hint = tuple(
            np.flatnonzero(np.isfinite(np.asarray(near[k])[:nm])).astype(np.intp) for k in range(c)
        )
        return CityNetwork(ids, nodes.astype(np.intp), costs, paths, hint)

    return cached(graph, ("cities", float(hinterland)), make, deps=(cities,))  # type: ignore[no-any-return]


def gravity_flows(
    masses: NDArray[np.float64],
    costs: NDArray[np.float64],
    *,
    intensity: float,
    reference_mass: float,
    distance_scale: float,
    active: NDArray[np.bool_] | None = None,
) -> NDArray[np.float64]:
    """``T[a, b] = κ M_a M_b / M_ref exp(-c_ab / λ)`` for active ``a != b`` (0 elsewhere
    and where unreachable)."""
    m = np.asarray(masses, dtype=np.float64)
    act = np.ones(len(m), dtype=bool) if active is None else np.asarray(active, dtype=bool)
    m = np.where(act, m, 0.0)
    with np.errstate(over="ignore"):
        decay = np.where(np.isfinite(costs), np.exp(-costs / distance_scale), 0.0)
    t = intensity * np.outer(m, m) / reference_mass * decay
    np.fill_diagonal(t, 0.0)
    out: NDArray[np.float64] = t
    return out


def _set(value: Param) -> bool:
    """Whether a parameter may be nonzero (an uncertain one may)."""
    return not isinstance(value, (int, float)) or value != 0


def graph_node_polities(graph: RoutingGraph, state: PolityState) -> NDArray[np.intp]:
    """Per routing graph node, the index into ``state.active`` of the controller of the
    unit it lies in (``-1``: outside every unit, or in a unit of no polity). The units
    are located once per graph and units layer."""
    units = state.units
    where: NDArray[np.intp] = cached(
        graph, ("unit_of_node",), lambda: units.locate(graph.coords), deps=(units,)
    )
    ids = state.active
    index = {f: k for k, f in enumerate(ids)}
    per_unit = np.array(
        [
            index.get(state.controller[u], -1) if state.controller[u] != UNOWNED else -1
            for u in units.ids
        ]
        + [-1],
        dtype=np.intp,
    )
    return np.asarray(per_unit[np.where(where >= 0, where, len(units.ids))], dtype=np.intp)


def _prop(layer: Any, fid: FeatureId, name: str, default: float) -> float:
    props = layer.properties(fid)
    return float(props[name]) if name in props else default


class TradeSystem(System):
    """Gravity-model trade between cities (see the module docstring)."""

    tables = MappingProxyType(
        {
            # written only for positive flows: a missing origin-destination pair (or route
            # segment) is no flow; routes are keyed by their segment's geometry, as arc
            # indices change when the routing graph is rebuilt
            "trade": TableSpec(
                ("t", "origin", "destination"), values=("flow", "cost"), zero=("flow",)
            ),
            "cities": TableSpec(("t", "city"), values=("mass", "volume")),
            "routes": TableSpec(
                ("t", "x0", "y0", "x1", "y1", "label"), values=("flow", "length"), zero=("flow",)
            ),
        }
    )

    def __init__(
        self, params: TradeParams | None = None, *, name: str = "trade", step: float = 5.0
    ):
        self.params = params or TradeParams()
        self.name = name
        self.inputs = (POPULATION,)
        self.lagged = (CITY_REFERENCE,)
        self.outputs = (TRADE_INCOME, URBAN_PULL, CITY_REFERENCE)
        # war_closure reads the border model's own wars (state ``model_wars``) besides the
        # hooks ``wars``: it needs no hook to act (§13.21)
        if _set(self.params.border_cost) or _set(self.params.war_closure):
            self.optional = (POLITY_STATE, WARS_ENDED, MODEL_WARS)
        self.step = step

    def _friction(
        self, ctx: SystemContext, net: CityNetwork, costs: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64] | None]:
        """The route costs with the border tolls, and the factor on the flows from the
        closure in war (``None``: 1), from the border state (unchanged without one)."""
        p = self.params
        state = polity_state(ctx) if POLITY_STATE in self.optional else None
        if state is None:
            if POLITY_STATE in self.optional:  # a friction set that cannot act (§13.21)
                raise ValueError(
                    "trade: border_cost and war_closure need a border state (polity_state)"
                )
            return costs, None
        graph = ctx.graph
        node_polity = graph_node_polities(graph, state)
        toll = param(p.border_cost)
        if toll > 0 and len(net.ids):
            tail, head = graph.arcs[:, 0], graph.arcs[:, 1]
            a, b = node_polity[tail], node_polity[head]
            crossing = ((a >= 0) & (b >= 0) & (a != b)).astype(np.float64)
            c = len(net.ids)
            n = np.asarray(net.paths @ crossing, dtype=np.float64).reshape(c, c)
            costs = costs + toll * n
        closure = param(p.war_closure)
        factor: NDArray[np.float64] | None = None
        if closure > 0 and len(net.ids):
            ids = state.active
            city = node_polity[net.nodes]
            ended = ctx.state.get(WARS_ENDED, {}) if WARS_ENDED in ctx.state else {}
            started = ctx.state.get(MODEL_WARS, {}) if MODEL_WARS in ctx.state else {}
            pairs = {
                frozenset(w.sides)
                for w in (*p.wars, *started.values())
                if w.active(ctx.t) and w.name not in ended and set(w.sides) <= set(ids)
            }
            at_war = np.zeros((len(net.ids),) * 2, dtype=bool)
            for k, j in np.ndindex(at_war.shape):
                if city[k] >= 0 and city[j] >= 0 and city[k] != city[j]:
                    at_war[k, j] = frozenset((ids[city[k]], ids[city[j]])) in pairs
            factor = np.where(at_war, 1.0 - closure, 1.0)
        return costs, factor

    def _network(self, ctx: SystemContext) -> tuple[Any, CityNetwork]:
        cities = ctx.world.features.get(self.params.cities)
        if cities is None:
            raise KeyError(f"trade needs the city feature layer {self.params.cities!r}")
        return cities, city_network(ctx.graph, cities, param(self.params.hinterland))

    def _hinterland_population(
        self, net: CityNetwork, pop: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        return np.array([float(pop[h].sum()) for h in net.hinterland])

    def initialize(self, ctx: SystemContext) -> Mapping[str, Any]:
        _, net = self._network(ctx)
        pop = np.asarray(ctx.state[POPULATION], dtype=np.float64)
        ref = self._hinterland_population(net, pop)
        n = ctx.mesh.n_nodes
        return {
            CITY_REFERENCE: MappingProxyType(dict(zip(net.ids, ref.tolist(), strict=True))),
            TRADE_INCOME: MappingProxyType(dict.fromkeys(net.ids, 0.0)),
            URBAN_PULL: np.zeros(n),
        }

    def run(self, ctx: SystemContext) -> Mapping[str, Any]:
        p = self.params
        cities, net = self._network(ctx)
        pop = np.asarray(ctx.state[POPULATION], dtype=np.float64)
        ref = ctx.state[CITY_REFERENCE]
        h = self._hinterland_population(net, pop)
        est = np.array([_prop(cities, f, "population", 0.0) for f in net.ids])
        h0 = np.array([float(ref.get(f, 0.0)) for f in net.ids])
        masses = np.where(h0 > 0, est * h / np.maximum(h0, 1e-300), est)
        active = np.array(
            [
                _prop(cities, f, "founded", -math.inf)
                <= ctx.t
                < _prop(cities, f, "abandoned", math.inf)
                for f in net.ids
            ],
            dtype=bool,
        )
        costs, factor = self._friction(ctx, net, net.costs)
        flows = gravity_flows(
            masses,
            costs,
            intensity=param(p.intensity),
            reference_mass=p.reference_mass,
            distance_scale=param(p.distance_scale),
            active=active,
        )
        if factor is not None:
            flows = flows * factor
        volume = flows.sum(axis=0) + flows.sum(axis=1)
        pull = np.zeros(ctx.mesh.n_nodes)
        np.add.at(pull, net.nodes, np.where(active, masses, 0.0))
        c = len(net.ids)
        for a in range(c):
            for b in range(c):
                if flows[a, b] > 0:
                    ctx.record(
                        "trade",
                        origin=str(net.ids[a]),
                        destination=str(net.ids[b]),
                        flow=float(flows[a, b]),
                        cost=float(costs[a, b]),
                    )
        for k, f in enumerate(net.ids):
            ctx.record(
                "cities",
                city=str(f),
                active=bool(active[k]),
                mass=float(masses[k] if active[k] else 0.0),
                volume=float(volume[k]),
            )
        if p.record_routes and c:
            usage = net.paths.T @ flows.reshape(-1)
            graph = ctx.graph
            used = np.flatnonzero(usage > 0)
            if graph.is_sphere:  # great-circle lengths, all at once
                ends = graph.arcs[used]
                sphere_length = dict(
                    zip(
                        used.tolist(),
                        graph.segment_lengths(
                            graph.coords[ends[:, 0]], graph.coords[ends[:, 1]]
                        ).tolist(),
                        strict=True,
                    )
                )
            for arc in used.tolist():
                tail, head = graph.arcs[arc]
                (x0, y0), (x1, y1) = graph.coords[tail], graph.coords[head]
                ctx.record(
                    "routes",
                    arc=int(arc),
                    tail=int(tail),
                    head=int(head),
                    x0=float(x0),
                    y0=float(y0),
                    x1=float(x1),
                    y1=float(y1),
                    length=float(
                        sphere_length[arc] if graph.is_sphere else np.hypot(x1 - x0, y1 - y0)
                    ),
                    label=graph.label_of(arc),
                    flow=float(usage[arc]),
                )
        return {
            TRADE_INCOME: MappingProxyType(dict(zip(net.ids, volume.tolist(), strict=True))),
            URBAN_PULL: pull,
        }
