"""The era coast in a run (P7-2, ``docs/p7-land.md``): layers, the routing effect, the
rebuild trigger and the drowned population. Off by default: a scenario opts in by adding
the layers of :func:`coast_layers`, the :class:`SeaCrossings` effect, the
:class:`SeaLevelSystem` and ``TerrainCost(sea_passable=False)``.

**The coast of year t** (:class:`EraCoast`). The sea level ``sea_level(t)`` (any callable,
e.g. :class:`~eranshahr.sealevel.curve.SeaLevelCurve`) is read at the 1 m table step
``k(t)`` (:func:`~eranshahr.sealevel.curve.level_step`, ``floor``); every quantity of the
coast is the table's row of that step: the land fraction (ocean and detached seas are
water: isolated seas keep their own level as water, owner's decision 5 of S0), the land
components, the mean ocean depth, the fishing belt (:mod:`eranshahr.sealevel.fishing`)
and the crossing arcs (:mod:`eranshahr.sealevel.crossings`). Nothing is interpolated
between steps, so the coast changes only when the step does (S0 §4).

**Habitable land** = ``land_fraction(k) * (1 - ice)``, with ``ice`` an optional
``ice_fraction`` layer (P7-1 provides it; any :class:`~eranshahr.layers.base.Layer` with
values in [0, 1]). It is the ``land_fraction`` the systems see (production's land area).

**Routing** (:class:`SeaCrossings`, an effect): every arc between mesh nodes is removed
when one end has no land at ``k`` or its ends lie in different land components (the sea
is not walked: ``docs/p7-design.md`` §5.3 1); the crossing arcs of step ``k`` for the
chosen ``ell`` and boat speed are added, labelled :data:`CROSSING_LABEL`, weighing
``land * (c_i + c_j) / 2 + r_sea * v_walk * T`` (the land on the line walked at the mean
of its end nodes' costs, the sailing time ``T`` turned into flat-walking metres at
``v_walk`` and made dearer by the risk factor ``r_sea``; S0 §6 #2 (a)). The remaining
arcs keep the terrain weights; with ``TerrainCost(sea_passable=False)`` a node's cost is
its land cost (the water part of a coastal node is not walked), with the ice penalty
when an ice layer is given. The effect's :meth:`SeaCrossings.routing_key` is the step:
the simulation rebuilds the routing graph whenever the step changes (owner's decision
8 of S0), and with it the migration reach (cached per graph). Long arcs within one land
component are kept even where their chord crosses a bay (a recorded approximation).

**The year's coast change** (:class:`SeaLevelSystem`, before every other writer of the
population): people on nodes without habitable land (drowned by a rising sea; covered
by ice) move to the **nearest** nodes with habitable land: the first ring of mesh
neighbours (breadth first over mesh edges) that holds any, shared in proportion to
their habitable area (owner's decision 7 of S0: moved, not lost; ``Σ P`` is kept to
round-off). At a step change it records an event and calls the ``on_coast_change``
hooks (``(t, step_from, step_to, ctx)``: e.g. the Φ factorisation of P7-5, which this
stage does not build).
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Final

import numpy as np
import scipy.sparse
from numpy.typing import ArrayLike, NDArray

from eranshahr.core.provenance import Provenance, Source, SourceKind
from eranshahr.engine.output import TableSpec
from eranshahr.engine.system import System, SystemContext
from eranshahr.features.base import Effect, EffectContext
from eranshahr.layers.base import Layer, Sample
from eranshahr.layers.names import LAND_FRACTION, WATER_DEPTH
from eranshahr.mesh.fields import MeshField
from eranshahr.mesh.spec import Mesh
from eranshahr.sealevel.crossings import FLAG_BITS, CrossingTable, LineWater
from eranshahr.sealevel.curve import level_step
from eranshahr.sealevel.tables import SeaLevelTable
from eranshahr.sealevel.walk import WalkTable
from eranshahr.space.routing import RoutingGraph
from eranshahr.space.sphere import arc_length
from eranshahr.systems.common import POPULATION

__all__ = [
    "CROSSING_LABEL",
    "ICE_FRACTION",
    "TABLE_LAND_FRACTION",
    "CoastChange",
    "CoastLayer",
    "CrossingChoice",
    "EraCoast",
    "SeaCrossings",
    "SeaLevelSystem",
    "coast_layers",
    "crossings_without_arcs",
    "land_components",
    "people_off_land",
    "relocate",
    "walked_edges",
]

CROSSING_LABEL: Final = "sea.crossing"
"""Label of the crossing arcs in the routing graph."""
ICE_FRACTION: Final = "ice_fraction"
"""Layer name of the ice share of a node's land (P7-1)."""
TABLE_LAND_FRACTION: Final = "table_land_fraction"
"""Layer: the table's land fraction at the step (without ice)."""
FISH_SHELF_AREA: Final = "fish_shelf_area"
FISH_DEEP_AREA: Final = "fish_deep_area"


@dataclass(frozen=True, eq=False)
class EraCoast:
    """The coast of every step (module docstring). ``sea_level``: ``t -> metres``;
    ``fishing``: ``(levels, area (levels, nodes))``; ``ice``: the ice-fraction hook."""

    mesh: Mesh
    table: SeaLevelTable
    sea_level: Callable[[float], float]
    crossings: CrossingTable | None = None
    fishing: tuple[NDArray[np.int64], NDArray[np.float64]] | None = None
    ice: Layer | None = None
    provenance: str = "sea-level tables (S0)"
    walk: WalkTable | None = None
    """The 15" walk table (:mod:`eranshahr.sealevel.walk`): its walk components replace
    the table's land components, its wet arcs are not walked and its strait arcs are
    added (``None``: the S0 components, as before)."""
    line_water: LineWater | None = None
    """Which walk pairs' 60" lines see water per level (``docs/p7-sea.md``): given, a
    strait arc is added only for a wet pair whose 60" line sees **no** water at the step
    (the walk table's design: a channel narrower than the 60" grid); a pair whose line
    sees water was judged by the crossing table. ``None`` (legacy): every wet pair the
    crossing table holds no row for at the step gets one (``docs/p7-integ.md`` #1)."""

    def step(self, t: float) -> int:
        lo, hi = int(self.table.levels[0]), int(self.table.levels[-1])
        return int(level_step(float(self.sea_level(float(t))), lo, hi))

    def land_fraction(self, step: int) -> NDArray[np.float64]:
        return self.table.land_fraction(step)

    def components(self, step: int) -> NDArray[np.int32]:
        if self.walk is not None:
            walked: NDArray[np.int32] = self.walk.component[self.walk.index(step)]
            return walked
        out: NDArray[np.int32] = self.table.component[self.table.index(step)]
        return out

    def water_depth(self, step: int) -> NDArray[np.float64]:
        out: NDArray[np.float64] = self.table.depth[self.table.index(step)].astype(np.float64)
        return out

    def fish(self, step: int) -> NDArray[np.float64]:
        if self.fishing is None:
            return np.zeros(self.table.n_nodes)
        levels, area = self.fishing
        k = int(np.searchsorted(levels, step))
        if not (0 <= k < len(levels) and int(levels[k]) == step):
            raise KeyError(f"no fishing belt for step {step}")
        out: NDArray[np.float64] = np.asarray(area[k], dtype=np.float64)
        return out

    def ice_at(self, t: float) -> NDArray[np.float64]:
        if self.ice is None:
            return np.zeros(self.table.n_nodes)
        v = np.asarray(self.ice.values(t, self.mesh.sample_points), dtype=np.float64)
        out: NDArray[np.float64] = np.clip(np.nan_to_num(v), 0.0, 1.0)
        return out

    def habitable(self, t: float) -> NDArray[np.float64]:
        """``land_fraction(k(t)) * (1 - ice(t))``."""
        out: NDArray[np.float64] = self.land_fraction(self.step(t)) * (1.0 - self.ice_at(t))
        return out

    # -- the one definition of what is walked and what is sailed (docs/p7-integ.md) ------

    def walkable(
        self, step: int, tail: NDArray[np.integer], head: NDArray[np.integer]
    ) -> NDArray[np.bool_]:
        """Whether each node pair ``tail``-``head`` is walked at ``step``: both ends have
        table land, they lie in one land component (:meth:`components`) and, with a walk
        table, the pair is not wet. The routing (:class:`SeaCrossings`), the groups' ``Φ``
        and adjacency (:func:`walked_edges`) and the post-hoc tools read this."""
        t = np.asarray(tail, dtype=np.int64)
        h = np.asarray(head, dtype=np.int64)
        land = self.land_fraction(step) > 0
        comp = self.components(step)
        out: NDArray[np.bool_] = land[t] & land[h] & (comp[t] == comp[h])
        if self.walk is not None and len(t):
            out &= ~self.walk.wet_lookup(step, t, h)
        return out

    def crossing_arcs(self, step: int, choice: CrossingChoice) -> dict[str, NDArray[Any]]:
        """The passable directed crossing arcs at ``step`` for ``choice`` (``src``,
        ``dst``, ``time`` (s), ``gap``, ``land`` (m), ``flags``, ``month``): the crossing
        table's arcs within the voyage-time cap, plus with a walk table its strait arcs
        (:func:`_with_strait_arcs`: only for wet pairs the table does not hold at the
        step, whatever their time), without the undetermined ones if ``choice`` closes
        them; none if ``choice.arcs`` is false. The routing (:class:`SeaCrossings`), the
        voyages (:class:`~eranshahr.sealevel.voyages.ArcOutcomes`) and the post-hoc
        tools read this."""
        ct = self.crossings
        if ct is None:
            return _no_arcs()
        c = choice
        arcs = ct.at(step, c.ell_m, c.speed, c.time_max_s)
        if not c.arcs:
            return {name: v[:0] for name, v in arcs.items()}
        if self.walk is not None:
            land = self.land_fraction(step) > 0
            arcs = _with_strait_arcs(arcs, self.walk, step, land, self, c)
        if c.undetermined == "closed":
            keep = (arcs["flags"] & FLAG_BITS["undetermined"]) == 0
            arcs = {name: v[keep] for name, v in arcs.items()}
        return arcs


class CoastLayer(Layer):
    """A layer of the coast at the step of ``t`` (``kind``: ``"habitable"``,
    ``"land"``, ``"depth"``, ``"fish"``, ``"zero"``). Fast path at the mesh's own nodes;
    other points get the step's P1 field."""

    KINDS: Final = ("habitable", "land", "depth", "fish", "zero")

    def __init__(self, name: str, coast: EraCoast, kind: str) -> None:
        super().__init__(name)
        if kind not in self.KINDS:
            raise ValueError(f"kind must be one of {self.KINDS}, got {kind!r}")
        self.coast = coast
        self.kind = kind
        self._provenance = Provenance.of(
            Source(SourceKind.HISTORICAL, f"sealevel.{kind}", coast.provenance)
        )

    @property
    def mesh(self) -> Mesh:
        return self.coast.mesh

    def nodal(self, t: float) -> NDArray[np.float64]:
        c = self.coast
        if self.kind == "habitable":
            return c.habitable(t)
        k = c.step(t)
        if self.kind == "land":
            return c.land_fraction(k)
        if self.kind == "depth":
            return c.water_depth(k)
        if self.kind == "fish":
            return c.fish(k)
        return np.zeros(c.table.n_nodes)

    def sample(self, t: float, points: ArrayLike) -> Sample:
        vals = self.nodal(t)
        m = self.coast.mesh
        if points is m.nodes or points is m.sample_points:
            return Sample.uniform(np.array(vals, dtype=np.float64), self._provenance)
        return Sample.uniform(MeshField(m, vals).evaluate(points), self._provenance)


def coast_layers(coast: EraCoast) -> tuple[Layer, ...]:
    """The layers a P7 scenario adds: ``land_fraction`` (habitable), the table's land,
    ``water_depth`` and the fishing belt (``fish_shelf_area``; ``fish_deep_area`` 0, as
    G4)."""
    return (
        CoastLayer(LAND_FRACTION.name, coast, "habitable"),
        CoastLayer(TABLE_LAND_FRACTION, coast, "land"),
        CoastLayer(WATER_DEPTH.name, coast, "depth"),
        CoastLayer(FISH_SHELF_AREA, coast, "fish"),
        CoastLayer(FISH_DEEP_AREA, coast, "zero"),
    )


@dataclass(frozen=True)
class CrossingChoice:
    """Which precomputed arcs a run uses and how their time becomes a cost (S0 §6;
    【仮置】 except as noted)."""

    ell_m: float = 200_000.0
    """Main ``ell`` (owner's decision 9 of S0; 50 and 500 km are the sensitivity band)."""
    speed: float = 1.0
    """Boat speed through the water (m/s; main, 0.5 and 1.5 the band)."""
    walk_speed: float = 1.4
    """``v_walk`` (m/s): Tobler's (1993) hiking speed on flat ground, 6 exp(-3.5 * 0.05)
    = 5.04 km/h: the speed of the cost unit (a metre of flat walking)."""
    sea_risk: float = 3.0
    """``r_sea`` (``docs/p7-design.md`` §5.3 4)."""
    arcs: bool = True
    """``False``: no crossing arcs (the sea cannot be crossed at all)."""
    undetermined: str = "still"
    """The arcs flagged undetermined (未判定, :data:`~eranshahr.sealevel.crossings.FLAG_BITS`):
    ``"still"`` (the owner's decision: the still-water time, as the table holds them) or
    ``"closed"`` (not passable; the one sensitivity variant of ``docs/p7-land.md`` §8 4)."""

    time_max_s: float | None = None
    """Voyage-time cap (s; ``docs/p7-land.md`` §9): ``None`` is the table's own (its
    main cap ``T_max`` = 48 h for a ``"time"`` table, none for a ``G_max`` table)."""

    def __post_init__(self) -> None:
        if self.undetermined not in ("still", "closed"):
            raise ValueError(f"undetermined must be 'still' or 'closed', got {self.undetermined!r}")


class SeaCrossings(Effect):
    """The routing of the era coast (module docstring)."""

    name = "sea_crossings"
    feature_inputs: tuple[str, ...] | None = ()

    def __init__(self, coast: EraCoast, choice: CrossingChoice | None = None) -> None:
        self.coast = coast
        self.choice = choice or CrossingChoice()
        if self.choice.arcs and coast.crossings is None:
            raise ValueError("crossing arcs requested but the coast has no crossing table")

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, SeaCrossings)
            and other.coast is self.coast
            and other.choice == self.choice
        )

    def __hash__(self) -> int:
        return hash((id(self.coast), self.choice))

    def routing_key(self, t: float) -> Hashable:
        """The step: the graph is rebuilt when it changes."""
        return self.coast.step(t)

    def checkpoint_key(self) -> dict[str, Any]:
        """What a checkpoint records of this effect (the arcs it adds and how they cost;
        :mod:`eranshahr.engine.checkpoint`)."""
        out: dict[str, Any] = {
            "choice": dataclasses.asdict(self.choice),
            "walk": self.coast.walk is not None,
        }
        if self.coast.line_water is not None:  # only when used: the old keys stay
            out["line_water"] = True
        return out

    def routing(self, graph: RoutingGraph, ctx: EffectContext) -> RoutingGraph:
        k = self.coast.step(ctx.t)
        n = self.coast.table.n_nodes
        a = graph.arcs
        mesh_arc = (a[:, 0] < n) & (a[:, 1] < n)
        tail = np.where(mesh_arc, a[:, 0], 0)
        head = np.where(mesh_arc, a[:, 1], 0)
        bad = mesh_arc & ~self.coast.walkable(k, tail, head)
        out = graph.without_arcs(np.flatnonzero(bad)) if bad.any() else graph
        c = self.choice
        if c.arcs and self.coast.crossings is not None:
            arcs = self.coast.crossing_arcs(k, c)
            src, dst = arcs["src"], arcs["dst"]
            if len(src):
                cost = out.node_costs
                w = arcs["land"] * 0.5 * (cost[src] + cost[dst]) + (
                    c.sea_risk * c.walk_speed * arcs["time"]
                )
                w = np.maximum(w, 1e-9 * float(np.median(graph.weights)))
                out = out.with_arcs(np.stack([src, dst], 1), w, label=CROSSING_LABEL)
        return out


def _with_strait_arcs(
    arcs: dict[str, NDArray[Any]],
    walk: WalkTable,
    k: int,
    land: NDArray[np.bool_],
    coast: EraCoast,
    c: CrossingChoice,
) -> dict[str, NDArray[Any]]:
    """``arcs`` plus the walk table's strait arcs at ``k`` (both directions): wet pairs
    with land ends that the crossing table does not hold at ``k`` in either direction
    (its 60" samples saw no water there; with :attr:`EraCoast.line_water`, also not a
    pair whose 60" line sees water at ``k``), the still-water time ``gap / v``, flagged
    undetermined, within the table's voyage-time cap and its ``land_max_m`` if any. A
    pair the table holds was judged with the currents (at every ``ell`` and speed): if
    that arc is slower than the cap or impassable, the pair has no arc, it is not given
    the still-water time (``docs/p7-integ.md`` #1; before, the cap was applied first)."""
    assert coast.crossings is not None
    judged = coast.crossings.pairs_at(k)
    if coast.line_water is not None:
        judged = np.concatenate([judged, coast.line_water.seen(k)])
    pairs, gap = walk.strait_arcs(k, land, judged)
    if len(pairs) == 0:
        return arcs
    nodes = np.asarray(coast.mesh.nodes, dtype=np.float64)
    a, b = nodes[pairs[:, 0]], nodes[pairs[:, 1]]
    if coast.mesh.is_sphere:
        length = arc_length(a, b, coast.mesh.radius)
    else:
        length = np.linalg.norm(b - a, axis=1)
    on_land = np.maximum(length - gap, 0.0)
    time_s = gap / c.speed
    keep = time_s <= coast.crossings.time_cap(c.time_max_s)
    prm = coast.crossings.spec.get("params", {})
    land_max = float(prm.get("land_max_m", math.inf)) if isinstance(prm, dict) else math.inf
    keep &= on_land <= land_max * (1 + 1e-12)
    pairs, gap, on_land, time_s = pairs[keep], gap[keep], on_land[keep], time_s[keep]
    m = len(pairs)
    flag = np.full(2 * m, FLAG_BITS["undetermined"], dtype=arcs["flags"].dtype)
    extra = {
        "src": np.r_[pairs[:, 0], pairs[:, 1]].astype(np.int64),
        "dst": np.r_[pairs[:, 1], pairs[:, 0]].astype(np.int64),
        "time": np.r_[time_s, time_s],
        "gap": np.r_[gap, gap],
        "land": np.r_[on_land, on_land],
        "flags": flag,
        "month": np.full(2 * m, -1, dtype=arcs["month"].dtype),
    }
    return {name: np.concatenate([arcs[name], extra[name]]) for name in arcs}


def _no_arcs() -> dict[str, NDArray[Any]]:
    return {
        "src": np.zeros(0, np.int64),
        "dst": np.zeros(0, np.int64),
        "time": np.zeros(0),
        "gap": np.zeros(0),
        "land": np.zeros(0),
        "flags": np.zeros(0, np.uint8),
        "month": np.zeros(0, np.int8),
    }


def walked_edges(coast: EraCoast) -> Callable[[Any], NDArray[np.bool_]]:
    """A hook ``ctx -> (E,)`` bool over ``ctx.mesh.edges``: the edges walked at the
    coast's step of ``ctx.t`` (:meth:`EraCoast.walkable`; e.g.
    ``GroupsSystem(edges=...)``)."""

    def hook(ctx: Any) -> NDArray[np.bool_]:
        e = np.asarray(ctx.mesh.edges, dtype=np.int64)
        return coast.walkable(coast.step(ctx.t), e[:, 0], e[:, 1])

    return hook


def land_components(coast: EraCoast) -> Callable[[Any], NDArray[np.int32]]:
    """A hook ``ctx -> (N,)``: the land components at the coast's step of ``ctx.t``
    (:meth:`EraCoast.components`; e.g. ``GroupsSystem(components=...)``)."""

    def hook(ctx: Any) -> NDArray[np.int32]:
        return coast.components(coast.step(ctx.t))

    return hook


# ---------------------------------------------------------------------- the population


def _adjacency(mesh: Mesh) -> scipy.sparse.csr_matrix:
    e = np.asarray(mesh.edges, dtype=np.int64)
    n = mesh.n_nodes
    m = scipy.sparse.coo_matrix(
        (np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)
    ).tocsr()
    m.sum_duplicates()
    return m


def relocate(
    population: NDArray[np.float64],
    habitable_area: NDArray[np.float64],
    adjacency: scipy.sparse.csr_matrix,
) -> tuple[NDArray[np.float64], list[tuple[int, int, float]]]:
    """``population`` with the people of nodes without habitable area moved to the
    nearest ring of mesh neighbours with some, in proportion to that area (module
    docstring). Returns the new population and the moves ``(from, ring, persons)``.
    Nodes are handled in index order; nobody moves if there is no habitable area at
    all."""
    pop = np.asarray(population, dtype=np.float64).copy()
    area = np.asarray(habitable_area, dtype=np.float64)
    ok = area > 0
    src = np.flatnonzero(~ok & (pop > 0))
    moves: list[tuple[int, int, float]] = []
    if len(src) == 0 or not ok.any():
        return pop, moves
    indptr, indices = adjacency.indptr, adjacency.indices
    n = len(pop)
    for s in src.tolist():
        seen = np.zeros(n, dtype=bool)
        seen[s] = True
        ring = np.array([s])
        r = 0
        while True:
            r += 1
            nb = np.unique(np.concatenate([indices[indptr[i] : indptr[i + 1]] for i in ring]))
            nb = nb[~seen[nb]]
            if len(nb) == 0:
                break
            seen[nb] = True
            dest = nb[ok[nb]]
            if len(dest):
                w = area[dest]
                p = pop[s]
                share = p * (w / w.sum())
                pop[dest] += share
                pop[s] = 0.0
                moves.append((s, r, p))
                break
            ring = nb
    return pop, moves


def people_off_land(population: ArrayLike, habitable: ArrayLike) -> float:
    """The people on nodes with no habitable land (water, and ice when the coast has an
    ice layer); must be 0 (P7-Z1 of criteria v1.3 is the water part: the P7 scenario gives
    the coast no ice, ``docs/p7-forage.md`` §2)."""
    p = np.asarray(population, dtype=np.float64)
    h = np.asarray(habitable, dtype=np.float64)
    return float(p[h <= 0].sum())


def crossings_without_arcs(graph: RoutingGraph, components: ArrayLike) -> NDArray[np.intp]:
    """P7-Z2 (structure): the arcs between mesh nodes of different land components (or
    touching a node without land, ``-1``) that are not crossing arcs; must be empty."""
    comp = np.asarray(components)
    n = len(comp)
    a = graph.arcs
    mesh_arc = (a[:, 0] < n) & (a[:, 1] < n)
    tail = np.where(mesh_arc, a[:, 0], 0)
    head = np.where(mesh_arc, a[:, 1], 0)
    across = mesh_arc & ((comp[tail] != comp[head]) | (comp[tail] < 0) | (comp[head] < 0))
    crossing = graph.arcs_labelled(CROSSING_LABEL)
    is_c = np.zeros(graph.n_arcs, dtype=bool)
    is_c[crossing] = True
    out: NDArray[np.intp] = np.flatnonzero(across & ~is_c).astype(np.intp)
    return out


@dataclass(frozen=True)
class CoastChange:
    """What the hooks receive at a step change."""

    t: float
    step_from: int
    step_to: int


class SeaLevelSystem(System):
    """The coast each year (module docstring): moves people off land that is no longer
    habitable, records the step, calls the hooks at step changes."""

    tables = MappingProxyType({"sea_level": TableSpec(("t",))})

    def __init__(
        self,
        coast: EraCoast,
        *,
        name: str = "sea_level",
        before: tuple[str, ...] = ("demography", "local_exchange", "migration"),
        on_coast_change: Sequence[Callable[[CoastChange, SystemContext], None]] = (),
    ) -> None:
        self.coast = coast
        self.name = name
        self.inputs = (POPULATION,)
        self.outputs = (POPULATION,)
        self.before = before
        self.step = 1.0
        self.on_coast_change = tuple(on_coast_change)
        self._step: int | None = None
        self._adj: scipy.sparse.csr_matrix | None = None
        self.changes: list[CoastChange] = []

    def checkpoint_static(self) -> dict[str, object]:
        """Static parts a checkpoint refers to by name (:mod:`eranshahr.engine.checkpoint`)."""
        return {"coast": self.coast, "hooks": self.on_coast_change}

    def initialize(self, ctx: SystemContext) -> Mapping[str, Any]:
        self._step = self.coast.step(ctx.t)
        self.changes = []
        return {}

    def run(self, ctx: SystemContext) -> Mapping[str, Any]:
        t = ctx.t
        k = self.coast.step(t)
        prev = self._step if self._step is not None else k
        if k != prev:
            change = CoastChange(t, prev, k)
            self.changes.append(change)
            ctx.log.event(
                "coast_change",
                f"sea level step {prev:+d} m -> {k:+d} m",
                magnitude=float(k - prev),
                unit="m",
            )
            for hook in self.on_coast_change:
                hook(change, ctx)
        self._step = k
        if self._adj is None:
            self._adj = _adjacency(ctx.mesh)
        pop = np.asarray(ctx.state[POPULATION], dtype=np.float64)
        hab = self.coast.land_fraction(k) * (1.0 - self.coast.ice_at(t))
        area = hab * np.asarray(ctx.mass, dtype=np.float64)
        new, moves = relocate(pop, area, self._adj)
        moved = float(sum(p for _s, _r, p in moves))
        if moves:
            ctx.log.event(
                "relocated",
                f"{moved:.0f} persons moved off {len(moves)} nodes without habitable land",
                magnitude=moved,
                unit="persons",
                nodes=np.array([s for s, _r, _p in moves], dtype=np.intp),
            )
        ctx.record(
            "sea_level",
            sea_level=float(self.coast.sea_level(t)),
            step=float(k),
            moved=moved,
            moved_nodes=float(len(moves)),
            max_ring=float(max((r for _s, r, _p in moves), default=0)),
            off_land=people_off_land(new, hab),
        )
        return {POPULATION: new} if moves else {}
