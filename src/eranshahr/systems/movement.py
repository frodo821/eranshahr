"""Population movement on the directed routing graph (and, optionally, FEM diffusion).

**Local exchange** (:class:`LocalExchange`, :func:`exchange_step`). Between the two ends
of every mesh edge ``{i, j}``, people flow from higher to lower *population pressure*
``u = P / K`` (persons over the food capacity ``K``, production's ``food_capacity``: the
persons the node's food would feed at the need, so ``u > 1`` where food per person falls
short of it)::

    F_{i->j} = g_ij (u_i - u_j),   g_ij = D * Kh_ij / c_ij^2

``Kh_ij = 2 K_i K_j / (K_i + K_j)`` (harmonic mean: no exchange with a node that
supports nobody, such as the open sea), ``D`` a mobility (m²/yr; with uniform cost and
capacity this is diffusion of persons with diffusivity ≈ ``1.5 D`` on an equilateral
mesh) and ``c_ij`` the **route cost** from ``i`` to ``j``: the cheapest path on the
routing graph (mesh arcs with river crossings, boats, roads, walls removed, ...) no
dearer than the direct arc. So mountains, deserts and sea (the terrain cost),
rivers (crossing costs; cheap boats downstream, dear upstream) and roads (cheap
shortcuts between neighbours) shape the exchange, and a cost that depends on the
direction makes it asymmetric: ``c_ij`` is used when people move from ``i`` to ``j``
(``u_i > u_j`` at the start of the step), ``c_ji`` the other way.

Time stepping is backward Euler on the persons ``P`` with the direction (hence the
conductance) of each edge frozen at the start of the step::

    (I + dt A) P_new = P,    A = L diag(1/K)

with ``L`` the weighted graph Laplacian of ``g``. Every column of ``A`` sums to zero, so
``Σ P_new = Σ P`` (persons are moved, never created: mass is conserved to round-off),
and ``I + dt A`` is a column diagonally dominant M-matrix, so ``P_new >= 0`` for any
``dt`` (unconditionally stable and non-negative). It is solved in the pressures ``y =
P_new / K``: ``(diag(K) + dt L) y = P`` is symmetric positive definite, by conjugate
gradients (Jacobi preconditioner, relative residual ``1e-10``; a sparse LU if they fail);
the small error of the total is then spread over the nodes in proportion
(:func:`exchange_step`), so mass is conserved to round-off and nothing is negative.

**Long-range migration** (:class:`Migration`). Each node sends away ``M_i = P_i (1 -
exp(-(m_f d_i + m_w w_i) dt))`` people, ``d`` the famine shortfall (as in demography)
and ``w`` the war pressure, to destinations ``j`` with probability::

    s_ij ∝ A_j exp(-c_ij / λ),   A_j = K_j max(0, 1 - P_j / K_j) + β U_j

over the mesh nodes reachable within route cost ``cutoff * λ`` (a truncated Dijkstra
from each source, so it scales to ~20k nodes), ``A`` being room to settle plus urban
pull (``U``: city masses at the city nodes, from trade). Sources sending fewer than
``min_migrants`` (and beyond the ``max_sources`` largest) keep their people this step.
Migrants are moved exactly: ``Σ P`` is unchanged and nothing goes negative.

**Flows** (P7-4, ``docs/p7-agri.md``; off by default). With ``record_flows`` local
exchange writes the year's conductances and new pressures (:class:`ExchangeFlows`,
state ``exchange_flows``): the **net** flow along every mesh edge ``F_{i->j} = dt g_ij
(y_i - y_j)`` (``y = P_new / K``: the backward-Euler flux, which moves exactly ``P_new -
P``) and, read as random dispersal, the **one-way** flows ``dt g_ij y_i`` from ``i`` to
``j`` and ``dt g_ij y_j`` back, whose difference is the net flow (each person at ``i``
moves to ``j`` at the rate ``g_ij / K_i``; an interpretation, ``docs/p7-agri.md`` §2).
Migration writes the persons it sent from each source to each destination
(:class:`Flows`, state ``migration_flows``). For the crop knowledge of
:mod:`eranshahr.systems.agriculture`. Flight on cession is not counted.

**Flight on cession** (P6d, ``docs/p6-borders.md`` §6.5; off by default:
``cession_flight = 0``). With a border state, when a unit's owner changes from a polity
``p`` to another (a treaty's cession, a conquest), the share ``cession_flight`` of the
unit's people (``f * s_ui * P_i`` at its nodes, ``s_ui`` the unit's node share) leaves for
the nodes that ``p`` still owns (by owner, the node's main polity), with the weights
``A_j exp(-c_j / λ)`` from the unit's node with the most leavers, within ``cutoff * λ``.
When ``p`` has no such node within reach, nobody leaves. Applied before the migration of
the step; a ``cession_flight`` event per polity left (caused by the step's border
changes). Owner changes of units that were split or merged are not counted.

**Diffusion** (:class:`Diffusion`): the P1 finite-element alternative (backward Euler on
the density ``P / mass`` with the lumped mass, ``eranshahr.mesh.assembly.diffusion_step``),
ignoring routes. On meshes with obtuse angles (graded or constrained meshes) the P1
stiffness has positive off-diagonals and the step can undershoot below zero; negative
persons are then set to 0 and the rest scaled to keep the total (:func:`clip_conserving`;
the amount clipped is recorded in the ``diffusion`` table).
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Final

import numpy as np
import scipy.sparse
import scipy.sparse.csgraph
import scipy.sparse.linalg
from numpy.typing import NDArray

from eranshahr.core.uncertain import Param
from eranshahr.engine.events import Cause, cause_of
from eranshahr.engine.output import TableSpec
from eranshahr.engine.system import System, SystemContext, param
from eranshahr.mesh.spec import Mesh
from eranshahr.space.routing import RoutingGraph
from eranshahr.systems.common import (
    FAMINE_THRESHOLD,
    FOOD_CAPACITY,
    FOOD_RATIO,
    POLITIES,
    POLITY_STATE,
    POPULATION,
    URBAN_PULL,
    WAR_PRESSURE,
    cached,
    membership,
    polity_state,
    unit_shares,
)

__all__ = [
    "EXCHANGE_FLOWS",
    "MIGRATION_FLOWS",
    "Diffusion",
    "DiffusionParams",
    "EdgeCosts",
    "ExchangeFlows",
    "ExchangeSolve",
    "Flows",
    "LocalExchange",
    "LocalExchangeParams",
    "Migration",
    "MigrationParams",
    "clip_conserving",
    "exchange_step",
    "mesh_edge_costs",
    "reachable_costs",
]

EXCHANGE_FLOWS: Final = "exchange_flows"
"""State: the net flows of the year's local exchange (:class:`Flows`; ``record_flows``)."""
MIGRATION_FLOWS: Final = "migration_flows"
"""State: the persons the year's migration sent (:class:`Flows`; ``record_flows``)."""
ROW_CACHE_ELEMENTS: Final = 20_000_000
"""Cached migration destinations (node, cost) per routing graph, at most (~160 MB)."""
_CHUNK: Final = 256
"""Sources per truncated Dijkstra call (bounds the dense ``(chunk, V)`` result)."""


@dataclass(frozen=True, eq=False)
class Flows:
    """Persons moved in one step: ``persons[e]`` (> 0) from node ``src[e]`` to node
    ``dst[e]`` (``src != dst``; a pair may repeat, the persons add up)."""

    src: NDArray[np.intp]
    dst: NDArray[np.intp]
    persons: NDArray[np.float64]

    @classmethod
    def empty(cls) -> Flows:
        return cls(np.zeros(0, np.intp), np.zeros(0, np.intp), np.zeros(0))

    def inflow(self, n: int, sources: NDArray[np.bool_] | None = None) -> NDArray[np.float64]:
        """Persons arriving at each of ``n`` nodes (from the ``sources`` only, if given)."""
        w = self.persons if sources is None else np.where(sources[self.src], self.persons, 0.0)
        out: NDArray[np.float64] = np.bincount(self.dst, weights=w, minlength=n).astype(np.float64)
        return out


@dataclass(frozen=True, eq=False)
class ExchangeFlows:
    """One step of local exchange along the edges ``(i, j)`` with a conductance:
    ``conductance = dt g_ij`` (persons per unit of pressure) and the new pressures
    ``pressure`` ``(N,)`` (module docstring)."""

    i: NDArray[np.intp]
    j: NDArray[np.intp]
    conductance: NDArray[np.float64]
    pressure: NDArray[np.float64]

    def net(self) -> Flows:
        """The net flow of each edge, from the higher pressure to the lower."""
        f = self.conductance * (self.pressure[self.i] - self.pressure[self.j])
        fwd = f > 0
        moving = f != 0
        return Flows(
            np.where(fwd, self.i, self.j)[moving].astype(np.intp),
            np.where(fwd, self.j, self.i)[moving].astype(np.intp),
            np.abs(f[moving]),
        )

    def one_way(self) -> Flows:
        """The two one-way flows of each edge (random dispersal; their difference is
        :meth:`net`)."""
        a = self.conductance * self.pressure[self.i]
        b = self.conductance * self.pressure[self.j]
        src = np.concatenate([self.i, self.j]).astype(np.intp)
        dst = np.concatenate([self.j, self.i]).astype(np.intp)
        w = np.concatenate([a, b])
        keep = w > 0
        return Flows(src[keep], dst[keep], w[keep])


@dataclass(frozen=True, eq=False)
class EdgeCosts:
    """Route costs along the mesh edges: ``edges`` ``(E, 2)`` (``i < j``, as
    ``mesh.edges``), ``forward[e]`` the cost from ``i`` to ``j`` and ``backward[e]`` from
    ``j`` to ``i`` (``inf`` if unreachable within the direct arc's cost)."""

    edges: NDArray[np.intp]
    forward: NDArray[np.float64]
    backward: NDArray[np.float64]


def _direct(
    csg: scipy.sparse.csr_matrix, i: NDArray[np.intp], j: NDArray[np.intp]
) -> NDArray[np.float64]:
    w = np.asarray(csg[i, j]).reshape(-1)
    out: NDArray[np.float64] = np.where(w > 0, w, np.inf)
    return out


def mesh_edge_costs(graph: RoutingGraph, mesh: Mesh) -> EdgeCosts:
    """Route costs along every mesh edge, both ways: the cheapest path on ``graph``
    without its long arcs (``to_csgraph(long_arcs=False)``; exchange is a
    nearest-neighbour process), through any nodes and other arcs (roads, boats, other
    mesh nodes), that is no dearer than
    the direct arc; where there is no direct arc (a wall), the cheapest path no dearer
    than the edge's terrain cost (length times the mean node cost), else ``inf``. The
    same with or without extra graph nodes, and independent of how the sources are
    batched. Cached per graph."""

    def make() -> EdgeCosts:
        csg = graph.to_csgraph(long_arcs=False)  # nearest-neighbour: no long arcs
        e = np.asarray(mesh.edges, dtype=np.intp)
        i, j = e[:, 0], e[:, 1]
        fwd, bwd = _direct(csg, i, j), _direct(csg, j, i)
        # a detour (through roads, boats, canals or other mesh nodes) may beat the direct
        # arc; where the direct arc is gone (a wall), a detour counts only if it is no
        # dearer than the edge's terrain cost. Each edge end is checked against its own
        # limit, so the result does not depend on how sources are chunked.
        terrain = mesh.edge_lengths * 0.5 * (graph.node_costs[i] + graph.node_costs[j])
        lim_f = np.where(np.isfinite(fwd), fwd, terrain)
        lim_b = np.where(np.isfinite(bwd), bwd, terrain)
        limit = np.zeros(mesh.n_nodes)
        np.maximum.at(limit, i, lim_f)
        np.maximum.at(limit, j, lim_b)
        # adjacency of the mesh nodes, sorted by source node
        n_e = len(e)
        a_src = np.concatenate([i, j])
        a_dst = np.concatenate([j, i])
        a_edge = np.concatenate([np.arange(n_e), np.arange(n_e)])
        a_fwd = np.concatenate([np.ones(n_e, bool), np.zeros(n_e, bool)])
        a_lim = np.concatenate([lim_f, lim_b])
        perm = np.argsort(a_src, kind="stable")
        a_src, a_dst, a_edge, a_fwd, a_lim = (
            a_src[perm],
            a_dst[perm],
            a_edge[perm],
            a_fwd[perm],
            a_lim[perm],
        )
        indptr = np.searchsorted(a_src, np.arange(mesh.n_nodes + 1))
        new_f, new_b = fwd.copy(), bwd.copy()
        order = np.argsort(limit, kind="stable")
        for start in range(0, len(order), _CHUNK):
            src = order[start : start + _CHUNK]
            lim = float(limit[src].max())
            if not lim > 0:
                continue
            dist = scipy.sparse.csgraph.dijkstra(
                csg, directed=True, indices=src, limit=lim * (1 + 1e-12)
            )
            counts = indptr[src + 1] - indptr[src]
            rows = np.repeat(np.arange(len(src)), counts)
            offsets = np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)
            pos = np.repeat(indptr[src], counts) + offsets
            d = dist[rows, a_dst[pos]]
            d = np.where(d <= a_lim[pos] * (1 + 1e-12), d, np.inf)
            k, f = a_edge[pos], a_fwd[pos]
            np.minimum.at(new_f, k[f], d[f])
            np.minimum.at(new_b, k[~f], d[~f])
        fwd, bwd = new_f, new_b
        for arr in (e, fwd, bwd):
            arr.setflags(write=False)
        return EdgeCosts(e, fwd, bwd)

    return cached(graph, ("mesh_edge_costs",), make, deps=(mesh,))  # type: ignore[no-any-return]


EXCHANGE_SOLVERS: Final = ("cg", "direct")


@dataclass(frozen=True)
class ExchangeSolve:
    """How :func:`exchange_step` solved its system: the method used (``"cg"``,
    ``"direct"``, or ``"direct"`` after CG failed: ``fallback``), the CG iterations, and
    the relative mass corrected after the solve (``|Σ P_new - Σ P| / Σ P`` before the
    correction: the solver's error in the total)."""

    method: str
    iterations: int
    fallback: bool
    mass_correction: float


def exchange_step(
    population: NDArray[np.float64],
    capacity: NDArray[np.float64],
    costs: EdgeCosts,
    mobility: float,
    dt: float,
    *,
    min_capacity: float = 1.0,
    solver: str = "cg",
    tol: float = 1e-10,
    max_iterations: int = 2_000,
    info: list[ExchangeSolve] | None = None,
    flows: list[ExchangeFlows] | None = None,
) -> NDArray[np.float64]:
    """One backward-Euler step of local exchange (see the module docstring).

    ``(I + dt L diag(1/K)) P_new = P`` is solved for the pressures ``y = P_new / K``:
    ``(diag(K) + dt L) y = P``, symmetric positive definite (``L`` is the symmetric
    Laplacian of the conductances, ``K > 0``), by conjugate gradients with a Jacobi
    preconditioner from ``y = P / K`` to the relative residual ``tol`` (``solver="cg"``)
    or by a sparse LU in symmetric mode (``"direct"``; also when CG does not converge in
    ``max_iterations``). The exact solution conserves ``Σ P`` and is non-negative (an
    M-matrix); the computed one is made so: negative round-off is set to 0 and ``P_new``
    is scaled by ``Σ P / Σ P_new`` (the error of the total spread in proportion, so
    nothing turns negative). ``info`` (a list) receives an :class:`ExchangeSolve`;
    ``flows`` (a list) the :class:`ExchangeFlows` of the step (the module docstring)."""
    if solver not in EXCHANGE_SOLVERS:
        raise ValueError(f"solver must be one of {EXCHANGE_SOLVERS}, got {solver!r}")
    p = np.asarray(population, dtype=np.float64)
    k = np.asarray(capacity, dtype=np.float64)
    n = len(p)
    i, j = costs.edges[:, 0], costs.edges[:, 1]
    ok = (k[i] >= min_capacity) & (k[j] >= min_capacity)
    ki, kj = k[i], k[j]
    kh = np.where(ok, 2.0 * ki * kj / np.maximum(ki + kj, 1e-300), 0.0)
    safe_k = np.where(k >= min_capacity, k, 1.0)
    u = p / safe_k
    c = np.where(u[i] >= u[j], costs.forward, costs.backward)
    g = np.where(ok & np.isfinite(c), mobility * kh / np.maximum(c, 1e-300) ** 2, 0.0)
    keep = g > 0
    if not keep.any():
        if info is not None:
            info.append(ExchangeSolve("none", 0, False, 0.0))
        if flows is not None:
            none = np.zeros(0, np.intp)
            flows.append(ExchangeFlows(none, none, np.zeros(0), u))
        return p.copy()
    i, j, g = i[keep], j[keep], g[keep]
    # diag(K) + dt L: L[a, a] = Σ g, L[a, b] = -g
    diag = safe_k + dt * (
        np.bincount(i, weights=g, minlength=n) + np.bincount(j, weights=g, minlength=n)
    )
    rows = np.concatenate([i, j, np.arange(n)])
    cols = np.concatenate([j, i, np.arange(n)])
    vals = np.concatenate([-dt * g, -dt * g, diag])
    m = scipy.sparse.csr_matrix((vals, (rows, cols)), shape=(n, n))
    y: NDArray[np.float64] | None = None
    its = 0
    if solver == "cg":
        count = [0]

        def tick(_: Any) -> None:
            count[0] += 1

        pre = scipy.sparse.linalg.LinearOperator((n, n), matvec=lambda v: v / diag, dtype=float)
        sol, status = scipy.sparse.linalg.cg(
            m, p, x0=u, rtol=tol, atol=0.0, M=pre, maxiter=max_iterations, callback=tick
        )
        its = count[0]
        if status == 0 and np.all(np.isfinite(sol)):
            y = np.asarray(sol, dtype=np.float64)
    fallback = solver == "cg" and y is None
    if y is None:
        lu = scipy.sparse.linalg.splu(
            m.tocsc(),
            permc_spec="MMD_AT_PLUS_A",
            diag_pivot_thresh=0.0,
            options={"SymmetricMode": True},
        )
        y = np.asarray(lu.solve(p), dtype=np.float64)
    out = np.maximum(safe_k * y, 0.0)
    total, got = float(p.sum()), float(out.sum())
    if got > 0:
        out *= total / got
    if flows is not None:
        flows.append(ExchangeFlows(i, j, dt * g, out / safe_k))
    if info is not None:
        info.append(
            ExchangeSolve(
                "direct" if fallback or solver == "direct" else "cg",
                its,
                fallback,
                abs(got - total) / max(total, 1e-300),
            )
        )
    return out


@dataclass(frozen=True)
class LocalExchangeParams:
    mobility: Param = 1.0e7
    """``D`` (m²/yr): 10 km²/yr."""
    min_capacity: float = 1.0
    """Nodes supporting fewer persons take no part (open sea)."""
    solver: str = "cg"
    """``"cg"`` (conjugate gradients, the direct solve if they fail) or ``"direct"``
    (:func:`exchange_step`)."""
    tol: float = 1e-10
    """Relative residual of the conjugate gradients."""
    record_flows: bool = False
    """Write the year's edge flows (state ``exchange_flows``, P7-4; off by default)."""


class LocalExchange(System):
    """Local exchange between neighbouring nodes (see the module docstring)."""

    tables = MappingProxyType({"local_exchange": TableSpec(("t",))})

    def __init__(
        self,
        params: LocalExchangeParams | None = None,
        *,
        name: str = "local_exchange",
        after: tuple[str, ...] = ("demography",),
    ):
        self.params = params or LocalExchangeParams()
        self.name = name
        self.inputs = (POPULATION, FOOD_CAPACITY)
        self.outputs = (POPULATION, EXCHANGE_FLOWS) if self.params.record_flows else (POPULATION,)
        self.after = after
        self.step = 1.0

    def run(self, ctx: SystemContext) -> Mapping[str, Any]:
        costs = mesh_edge_costs(ctx.graph, ctx.mesh)
        flows: list[ExchangeFlows] | None = [] if self.params.record_flows else None
        pop = np.asarray(ctx.state[POPULATION], dtype=np.float64)
        k = np.asarray(ctx.state[FOOD_CAPACITY], dtype=np.float64)
        solved: list[ExchangeSolve] = []
        new = exchange_step(
            pop,
            k,
            costs,
            param(self.params.mobility),
            ctx.dt,
            min_capacity=self.params.min_capacity,
            solver=self.params.solver,
            tol=self.params.tol,
            info=solved,
            flows=flows,
        )
        moved = 0.5 * float(np.abs(new - pop).sum())
        how = solved[-1]
        ctx.record(
            "local_exchange",
            net_moved=moved,
            total=float(new.sum()),
            iterations=float(how.iterations),
            fallback=float(how.fallback),
            mass_correction=how.mass_correction,
        )
        if flows is not None:
            return {POPULATION: new, EXCHANGE_FLOWS: flows[-1]}
        return {POPULATION: new}


def _nonzero(value: Param) -> bool:
    return not isinstance(value, (int, float)) or value != 0


def reachable_costs(
    graph: RoutingGraph, sources: NDArray[np.intp], limit: float
) -> list[tuple[NDArray[np.intp], NDArray[np.float64]]]:
    """For each source, the mesh nodes reachable within ``limit`` (route cost) and their
    costs (the source itself excluded), by truncated Dijkstra in chunks. Rows are cached
    per graph and limit (up to :data:`ROW_CACHE_ELEMENTS` entries in all, least recently
    used dropped first)."""
    cache: OrderedDict[int, tuple[NDArray[np.intp], NDArray[np.float64]]] = cached(
        graph, ("reachable", float(limit)), OrderedDict
    )
    todo = np.array([s for s in sources.tolist() if s not in cache], dtype=np.intp)
    if len(todo):
        csg = graph.to_csgraph()
        nm = graph.n_mesh_nodes
        for start in range(0, len(todo), _CHUNK):
            src = todo[start : start + _CHUNK]
            dist = scipy.sparse.csgraph.dijkstra(csg, directed=True, indices=src, limit=limit)
            dist = np.asarray(dist, dtype=np.float64).reshape(len(src), -1)[:, :nm]
            for row, s in enumerate(src.tolist()):
                d = dist[row]
                idx = np.flatnonzero(np.isfinite(d))
                idx = idx[idx != s]
                cache[s] = (idx.astype(np.int32), d[idx].astype(np.float32))
    out: list[tuple[NDArray[np.intp], NDArray[np.float64]]] = []
    for s in sources.tolist():
        idx, d = cache[s]
        cache.move_to_end(s)
        out.append((idx.astype(np.intp), d.astype(np.float64)))
    total = sum(len(v[0]) for v in cache.values())
    while total > ROW_CACHE_ELEMENTS and len(cache) > len(sources):
        _, (idx, _) = cache.popitem(last=False)
        total -= len(idx)
    return out


@dataclass(frozen=True)
class MigrationParams:
    famine_emigration: Param = 0.5
    """``m_f`` (per year at a total famine shortfall)."""
    war_emigration: Param = 0.05
    """``m_w`` (per year at war pressure 1)."""
    famine_threshold: Param = FAMINE_THRESHOLD
    """``φ_c``, as in demography."""
    distance_scale: Param = 150_000.0
    """``λ`` (route cost, metre-equivalents)."""
    cutoff: Param = 3.0
    """Destinations within ``cutoff * λ``."""
    urban_pull: Param = 1.0
    """``β``."""
    min_migrants: float = 50.0
    max_sources: int = 4000
    event_min: float = 5_000.0
    """Migrants from one polity in one step that make an event."""
    polities: str = POLITIES
    cession_flight: Param = 0.0
    """Share of a ceded unit's people who leave for the land of its former owner
    (P6d; 0: none). An assumption: e.g. Nisibis in 363 (Ammianus 25.9, 要確認)."""
    record_flows: bool = False
    """Write the persons sent from each source to each destination (state
    ``migration_flows``, P7-4; off by default; flight on cession not counted)."""


class Migration(System):
    """Long-range migration driven by famine, war and urban pull (see the module
    docstring)."""

    tables = MappingProxyType({"migration": TableSpec(("t",))})

    def __init__(
        self,
        params: MigrationParams | None = None,
        *,
        name: str = "migration",
        after: tuple[str, ...] = ("local_exchange", "demography"),
    ):
        self.params = params or MigrationParams()
        self.name = name
        self.inputs = (POPULATION, FOOD_CAPACITY, FOOD_RATIO)
        self.optional = (WAR_PRESSURE, URBAN_PULL, POLITY_STATE)
        self.outputs = (POPULATION, MIGRATION_FLOWS) if self.params.record_flows else (POPULATION,)
        self.after = after
        self.step = 1.0
        self._owners: dict[Any, Any] | None = None

    def initialize(self, ctx: SystemContext) -> Mapping[str, Any]:
        self._owners = None
        return {}

    def _flight(
        self, ctx: SystemContext, pop: NDArray[np.float64], attract: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """``pop`` after the flight from the units ceded since the last step (see the
        module docstring; ``pop`` itself without a border state or ceded units)."""
        from eranshahr.state.borders import UNOWNED, GroupedMembership

        p = self.params
        state = polity_state(ctx)
        if state is None:
            return pop
        before, self._owners = self._owners, dict(state.owner)
        if before is None:
            return pop
        active = set(state.active)
        ceded = [
            (u, before[u])
            for u in state.units.ids
            if u in before
            and before[u] != state.owner[u]
            and before[u] != UNOWNED
            and before[u] in active
        ]
        f = param(p.cession_flight)
        if not ceded or f <= 0:
            return pop
        shares = unit_shares(state.units, ctx.mesh)
        owners: GroupedMembership = cached(
            state,
            ("membership", "owner"),
            lambda: GroupedMembership(state, shares, by="owner"),
            deps=(ctx.mesh,),
        )
        main = owners.main
        index = {u: k for k, u in enumerate(state.units.ids)}
        lam = param(p.distance_scale)
        n = len(pop)
        new = pop.copy()
        left: dict[Any, float] = {}
        for u, old in ceded:
            row = shares.shares[index[u]]
            nodes = np.asarray(row.indices, dtype=np.intp)
            leave = f * np.asarray(row.data, dtype=np.float64) * pop[nodes]
            if not len(nodes) or not leave.sum() > 0:
                continue
            src = nodes[int(np.argmax(leave))]
            ((idx, d),) = reachable_costs(
                ctx.graph, np.array([src], dtype=np.intp), param(p.cutoff) * lam
            )
            home = main[idx] == owners.ids.index(old)
            idx, d = idx[home], d[home]
            w = attract[idx] * np.exp(-d / lam)
            total = float(w.sum())
            if not total > 0:
                continue
            m = float(leave.sum())
            np.subtract.at(new, nodes, leave)
            new += np.bincount(idx, weights=m * w / total, minlength=n)
            left[old] = left.get(old, 0.0) + m
        new = np.maximum(new, 0.0)
        parents = [e.id for e in ctx.log.find(kind="border_change")]
        for old, m in sorted(left.items(), key=lambda kv: str(kv[0])):
            ctx.log.event(
                "cession_flight",
                f"{m:,.0f} leave ceded units for the land of {old}",
                magnitude=m,
                unit="persons",
                region=str(old),
                causes=(Cause("cession_flight", f, detail="share of a ceded unit's people"),),
                caused_by=parents,
            )
        return new

    def run(self, ctx: SystemContext) -> Mapping[str, Any]:
        p = self.params
        pop = np.asarray(ctx.state[POPULATION], dtype=np.float64)
        k = np.asarray(ctx.state[FOOD_CAPACITY], dtype=np.float64)
        phi = np.asarray(ctx.state[FOOD_RATIO], dtype=np.float64)
        n = len(pop)
        if _nonzero(p.cession_flight):
            pull0 = (
                np.asarray(ctx.state[URBAN_PULL], dtype=np.float64)
                if URBAN_PULL in ctx.state
                else np.zeros(n)
            )
            room0 = np.where(k > 0, k * np.maximum(0.0, 1.0 - pop / np.maximum(k, 1e-300)), 0.0)
            pop = self._flight(ctx, pop, room0 + param(p.urban_pull) * pull0)
        war = (
            np.asarray(ctx.state[WAR_PRESSURE], dtype=np.float64)
            if WAR_PRESSURE in ctx.state
            else np.zeros(n)
        )
        pull = (
            np.asarray(ctx.state[URBAN_PULL], dtype=np.float64)
            if URBAN_PULL in ctx.state
            else np.zeros(n)
        )
        deficit = np.maximum(0.0, 1.0 - phi / param(p.famine_threshold))
        rate = param(p.famine_emigration) * deficit + param(p.war_emigration) * np.clip(war, 0, 1)
        leave = pop * (1.0 - np.exp(-rate * ctx.dt))
        cand = np.flatnonzero(leave >= p.min_migrants)
        if len(cand) > p.max_sources:
            cand = cand[np.argsort(-leave[cand], kind="stable")[: p.max_sources]]
            cand.sort()
        new = pop.copy()
        if not len(cand):
            ctx.record("migration", migrants=0.0, sources=0)
            if p.record_flows:
                return {POPULATION: new, MIGRATION_FLOWS: Flows.empty()}
            return {POPULATION: new}
        lam = param(p.distance_scale)
        room = np.where(k > 0, k * np.maximum(0.0, 1.0 - pop / np.maximum(k, 1e-300)), 0.0)
        attract = room + param(p.urban_pull) * pull
        reach = reachable_costs(ctx.graph, cand.astype(np.intp), param(p.cutoff) * lam)
        moved = np.zeros(n)
        arrivals = np.zeros(n)
        sent: list[tuple[int, NDArray[np.intp], NDArray[np.float64]]] = []
        for s, (idx, d) in zip(cand.tolist(), reach, strict=True):
            w = attract[idx] * np.exp(-d / lam)
            total = w.sum()
            if not total > 0:
                continue
            m = leave[s]
            share = m * w / total
            arrivals += np.bincount(idx, weights=share, minlength=n)
            moved[s] = m
            if p.record_flows:
                sent.append((s, idx, share))
        new = pop - moved + arrivals
        new = np.maximum(new, 0.0)
        total_moved = float(moved.sum())
        ctx.record("migration", migrants=total_moved, sources=int((moved > 0).sum()))
        m = membership(ctx, p.polities)
        if m is not None and total_moved > 0:
            for f in m.ids:
                nodes = m.nodes_of(f)
                out = float(moved[nodes].sum())
                if out < p.event_min:
                    continue
                src = nodes[moved[nodes] > 0]
                famine = ctx.log.find(kind="famine", region=str(f))
                ctx.log.event(
                    "migration",
                    f"{out:,.0f} emigrants from {len(src)} nodes",
                    magnitude=out,
                    unit="persons",
                    region=str(f),
                    nodes=src,
                    causes=(
                        cause_of("famine_shortfall", deficit[src], pop[src]),
                        cause_of("war_pressure", war[src], pop[src]),
                    ),
                    caused_by=[e.id for e in famine],
                )
        if p.record_flows:
            return {POPULATION: new, MIGRATION_FLOWS: _migration_flows(sent)}
        return {POPULATION: new}


def _migration_flows(sent: list[tuple[int, NDArray[np.intp], NDArray[np.float64]]]) -> Flows:
    """The :class:`Flows` of the migrants sent (``(source, destinations, persons)``),
    without those a source sent to itself or nobody."""
    if not sent:
        return Flows.empty()
    src = np.concatenate([np.full(len(idx), s, dtype=np.intp) for s, idx, _ in sent])
    dst = np.concatenate([np.asarray(idx, dtype=np.intp) for _, idx, _ in sent])
    persons = np.concatenate([np.asarray(w, dtype=np.float64) for _, _, w in sent])
    keep = (src != dst) & (persons > 0)
    return Flows(src[keep], dst[keep], persons[keep])


@dataclass(frozen=True)
class DiffusionParams:
    diffusivity: Param = 1.0e7
    """m²/yr."""


class Diffusion(System):
    """FEM diffusion of the population density (an alternative to local exchange that
    ignores routes; see the module docstring)."""

    tables = MappingProxyType({"diffusion": TableSpec(("t",))})

    def __init__(
        self,
        params: DiffusionParams | None = None,
        *,
        name: str = "diffusion",
        after: tuple[str, ...] = ("demography",),
    ):
        self.params = params or DiffusionParams()
        self.name = name
        self.inputs = (POPULATION,)
        self.outputs = (POPULATION,)
        self.after = after
        self.step = 1.0

    def run(self, ctx: SystemContext) -> Mapping[str, Any]:
        from eranshahr.mesh.assembly import diffusion_step
        from eranshahr.mesh.fields import MeshField

        pop = np.asarray(ctx.state[POPULATION], dtype=np.float64)
        rho = MeshField(ctx.mesh, pop / ctx.mass)
        step = diffusion_step(rho, ctx.dt, param(self.params.diffusivity), lumped=True)
        new = np.asarray(step.values, dtype=np.float64) * ctx.mass
        out = clip_conserving(new, float(pop.sum()))
        ctx.record("diffusion", clipped=float(np.maximum(0.0, -new).sum()))
        return {POPULATION: out}


def clip_conserving(values: NDArray[np.float64], total: float) -> NDArray[np.float64]:
    """``values`` with negative entries set to 0 and the positive ones scaled so the sum
    is ``total`` again (unchanged if nothing is negative)."""
    if values.min() >= 0.0:
        return values
    pos = np.maximum(values, 0.0)
    s = float(pos.sum())
    out: NDArray[np.float64] = pos * (total / s) if s > 0 else pos
    return out
