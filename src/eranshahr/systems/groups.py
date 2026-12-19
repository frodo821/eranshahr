"""Population groups and their organisation degree ``O`` (P7-5, ``docs/p7-groups.md``,
``docs/p7-design.md`` §8). Observation only: the system records groups, ``O`` and the
would-be births of polities; it creates no polity and writes nothing another system
reads. Off by default (no scenario lists it).

**Groups** (the owner's definition). The smoothed density ``Φ`` solves
``Φ - div(D grad Φ) = n`` on the land, discretised on the mesh's land nodes as::

    (M + L_D) Φ = M n = P

``M = diag(A_i)``, ``A_i`` the node's land area (lumped mass times ``land_fraction``),
``n_i = P_i / A_i`` (persons/m²) and ``L_D`` the graph Laplacian of the land edges
``(i, j)`` (both ends land) with the weights ``w_ij = D ℓ*_ij / d_ij`` (``D = L²``
isotropic, ``ℓ*`` the length of the dual Voronoi edge, :func:`dual_edge_lengths`, ``d``
the edge's length). Sea nodes and sea edges are left out: the coast has zero flux, and
every land component (continent, island) is its own block. On an era coast (P7) the
usable edges are the routing's walked edges (``edges`` hook,
:func:`~eranshahr.sealevel.runtime.walked_edges`): no edge across a strait or between two
land components, and the mass check is per coast component (``components`` hook;
``docs/p7-integ.md`` #2). The matrix is symmetric
positive definite; :class:`PhiOperator` factorises it once (sparse LU) and is rebuilt
only when the land set changes (:meth:`GroupsSystem.invalidate`, or automatically when
the sampled land mask differs). Each component keeps its persons: ``Σ A_i Φ_i = Σ P_i``.

**Basins** (:func:`basins`). Nodes with ``Φ >= Φ_min`` are inhabited. Each points to its
inhabited neighbour of highest ``Φ`` (ties: the lower index) if that is higher than
itself in the order ``(Φ, -index)``; nodes pointing nowhere are maxima, and steepest
ascent gives each node its maximum's basin. Small maxima are merged by persistence
(0-dimensional, on the basin adjacency graph): pairs of basins meet at their highest
saddle (the higher of the lower ends of the edges between them); visiting saddles from
the highest, when two components meet the one with the lower peak ``m`` is merged into
the other if ``Φ(m) - Φ(s) < p Φ(m)`` or its population is below ``N_min``.

**Tracking** (:class:`GroupTracker`). ``O`` is a node field ``o``. At each step a group's
``O`` is the mean of ``o`` over its nodes weighted by the *previous* step's population,
so a split copies the parent's ``O`` and a merger takes the population-weighted mean; a
newly settled node brings ``O = 0``. The advanced ``O`` is written back to the group's
nodes. Group ids pass on by mutual maximal overlap of the previous population; splits,
mergers, new and ended groups are rows of the table ``group_events``.

**O** (the owner's equation)::

    N dO/dt = (1 - O)(gamma (S + T) + φ W) - δ O max(Ṅ_in, 0) - λ O

with the coefficients frozen over the step: ``A = gamma (S+T) + φW``, ``B = δ max(Ṅ_in, 0) + λ``,
``O* = A/(A+B)``, ``O(t+Δt) = O* + (O - O*) exp(-(A+B)Δt/N)`` (exact, unconditionally
stable, stays in [0, 1]); the hazard integral ``∫ max(O,0)/τ dt`` from the same solution
(:func:`advance_organisation`). ``S`` is the extractable surplus (persons fed a year:
``Σ_k a_k θ_ref Y_k / need`` over the group's nodes, Mayshar, Moav & Pascali 2022), ``T =
0`` (no trade on the globe), ``W`` the mean population of the groups sharing a land edge
with it (0 without one; no sea contact), ``Ṅ_in`` births plus net immigration over the
year that ended (``ΔN + deaths`` on the group's nodes, from the demography's ``vital``
state, :attr:`~eranshahr.systems.demography.DemographyParams.vital_state`).

**Would-be births**: ``P = 1 - exp(-∫ max(O,0)/τ dt)`` per group-year, drawn with
``ctx.substream("p7.birth", group, t)`` (adding a group shifts no other draw); also with
the hazard times the group's population share in unowned land (``u_g``, the form P7-6 is
to use). Recorded only.

The system runs at the start of each year (before production and the population
writers): it reads the population the previous year left, that year's births and deaths
and its livelihood output (``lagged``), and advances ``O`` over the coming year.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Final

import numpy as np
import scipy.sparse as sp
import scipy.sparse.csgraph as csgraph
import scipy.sparse.linalg as spla
from numpy.typing import NDArray

from eranshahr.core.uncertain import Param
from eranshahr.engine.output import TableSpec
from eranshahr.engine.system import System, SystemContext, param
from eranshahr.layers.names import LAND_FRACTION
from eranshahr.mesh.spec import Mesh
from eranshahr.state.borders import GroupedMembership
from eranshahr.systems.common import (
    LIVELIHOODS,
    POLITIES,
    POLITY_STATE,
    POPULATION,
    VITAL,
    membership,
)

__all__ = [
    "EXTRACTABILITY",
    "GROUPS",
    "LIVELIHOOD_CLASSES",
    "ORGANISATION",
    "Basins",
    "GroupTracker",
    "GroupsParams",
    "GroupsSystem",
    "PhiOperator",
    "advance_organisation",
    "basins",
    "dual_edge_lengths",
    "isotropic_weights",
    "polity_neighbour_mean",
]

type FloatArray = NDArray[np.float64]
type IntArray = NDArray[np.intp]

ORGANISATION: Final = "organisation"
"""The node field ``o`` of the organisation degree (``(N,)``, the value of each node's
group after the step; 0 outside every group)."""
GROUPS: Final = "population_groups"
"""The groups of the step: a mapping with ``"labels"`` (``(N,)`` the index of each node's
group, -1 outside every group) and ``"ids"`` (the groups' ids, by index)."""

EXTRACTABILITY: Final[Mapping[str, float]] = MappingProxyType(
    {
        # grains (stored, measured, taxed: Mayshar, Moav & Pascali 2022): 1
        "rain": 1.0,
        "canal": 1.0,
        "stream": 1.0,
        "qanat": 1.0,
        "summer": 1.0,
        "paddy": 1.0,
        "millet": 1.0,
        "milpa": 1.0,
        "andean": 1.0,
        # roots, tubers and tree crops (harvested over the year, perishable): 0.3
        "roots": 0.3,
        "dates": 0.3,
        # herds (mobile, partly taxable): 0.5
        "pastoral": 0.5,
        "transhumant": 0.5,
        # hunting, gathering and fishing: nothing to extract
        "hunter": 0.0,
        "fish": 0.0,
    }
)
"""``a_k`` (【仮置】, ``docs/p7-design.md`` §8.3 (b), §8.11): the extractable share of each
livelihood's output. ``dates`` (not in the design's list) is put with the tree crops of
``roots`` (【仮置】, a decision for the owner); ``stream`` and ``qanat`` are winter cereals and
``summer`` (the regional table's rice and summer crops) is grain."""

LIVELIHOOD_CLASSES: Final[Mapping[str, str]] = MappingProxyType(
    {
        "pastoral": "herding",
        "transhumant": "herding",
        "hunter": "hunting",
        "fish": "fishing",
    }
)
"""Reporting classes of the livelihoods (any other is ``"farming"``)."""

CLASSES: Final = ("farming", "herding", "hunting", "fishing")


@dataclass(frozen=True)
class GroupsParams:
    """Parameters (all 【仮置】, ``docs/p7-design.md`` §8.11; never chosen from results)."""

    length: Param = 150_000.0
    """``L = √D`` (m): the reach of social contact (hunter-gatherer ethnolinguistic areas
    of 10⁴-10⁵ km²; at least 1.5 land mesh spacings)."""
    gamma: Param = 0.1
    """``gamma`` (1/yr): organisation pressure of the surplus."""
    phi: Param = 0.004
    """``φ`` (1/yr): organisation pressure of the security hazard between groups."""
    delta: Param = 1.0
    """``δ`` (dimensionless): disorganisation by inflow (newcomers are unorganised)."""
    lam: Param = 6.0
    """``λ`` (persons/yr): decay (150 persons lose it in a generation)."""
    tau: Param = 1_000.0
    """``τ`` (yr): a group with ``O = 1`` founds a polity in ``τ`` years on average."""
    phi_min: Param = 1e-9
    """``Φ_min`` (persons/m²; 0.001 per km²): below it a node belongs to no group."""
    persistence: Param = 0.1
    """``p``: a maximum less than this share of its height above the saddle is merged."""
    n_min: Param = 25.0
    """``N_min`` (persons): a basin smaller than this is merged at its highest saddle."""
    rent_share_ref: Param = 0.25
    """``θ_ref``: the reference rent share (the production system's ``rent_share``)."""
    need: Param = 250.0
    """kg of grain a person a year (the production system's ``need``)."""
    trade: Param = 0.0
    """``T`` (persons): the trade gain, 0 (no trade on the globe)."""
    extractability: Mapping[str, float] = field(default_factory=lambda: dict(EXTRACTABILITY))
    """``a_k`` by livelihood name (a livelihood missing here is an error)."""
    event_share: Param = 0.1
    """A link between a group of the previous step and one of this step counts for the
    split and merge events when it carries at least this share of the earlier group's
    population (【仮置】: the persistence's tenth)."""
    polity_neighbours: bool = False
    """Off by default (``docs/p7-groups.md`` §14, the owner's remark of 2026-12-18): in
    ``W`` a neighbouring group whose people are mostly (at least half) in a polity other
    than the group's own counts as that polity, sized by the polity's population, and
    each such polity counts once (:func:`polity_neighbour_mean`). ``W`` stays a mean of
    persons over the actors sharing a land edge with the group."""
    polities: str = POLITIES


@dataclass(frozen=True, eq=False)
class Basins:
    """The groups of one step: ``labels`` ``(N,)`` (group index, -1: none), ``peaks``
    ``(G,)`` the maximum node of each group (groups ordered by their peak, highest
    first), ``population`` ``(G,)``, ``pairs`` ``(Q, 2)`` the groups sharing an inhabited
    land edge (``a < b``), ``raw`` the number of steepest-ascent basins before merging."""

    labels: IntArray
    peaks: IntArray
    population: FloatArray
    pairs: IntArray
    raw: int

    @property
    def n(self) -> int:
        return len(self.peaks)

    def neighbour_mean(self) -> tuple[FloatArray, IntArray]:
        """``W`` (the mean population of each group's neighbours; 0 without one) and the
        number of neighbours."""
        g = self.n
        if len(self.pairs) == 0:
            return np.zeros(g), np.zeros(g, dtype=np.intp)
        a, b = self.pairs[:, 0], self.pairs[:, 1]
        pop = self.population
        tot = np.bincount(a, weights=pop[b], minlength=g) + np.bincount(
            b, weights=pop[a], minlength=g
        )
        cnt = np.bincount(a, minlength=g) + np.bincount(b, minlength=g)
        w = np.where(cnt > 0, tot / np.maximum(cnt, 1), 0.0)
        return w, cnt.astype(np.intp)


# -- geometry and the operator -------------------------------------------------------


def dual_edge_lengths(mesh: Mesh) -> FloatArray:
    """The signed length (m) of the Voronoi edge dual to each mesh edge (aligned with
    ``mesh.edges``): the sum over the edge's one or two triangles of the signed distance
    from the edge to the triangle's circumcentre, positive on the side of the triangle's
    third vertex (on the sphere: the arc along the edge's bisector). In the plane
    ``ℓ*/d = (cot alpha + cot beta)/2``; it is non-negative exactly when the edge is locally
    Delaunay. A boundary edge has one triangle."""
    edges = mesh.edges
    et = mesh.edge_triangles
    tris = mesh.triangles
    out = np.zeros(len(edges))
    p = mesh.nodes
    for side in (0, 1):
        sel = np.flatnonzero(et[:, side] >= 0)
        if not len(sel):
            continue
        t = tris[et[sel, side]]
        i, j = edges[sel, 0], edges[sel, 1]
        # the third vertex of each triangle
        third = np.where((t != i[:, None]) & (t != j[:, None]), t, -1).max(axis=1)
        a, b, c = p[t[:, 0]], p[t[:, 1]], p[t[:, 2]]
        if mesh.is_sphere:
            cc = np.cross(b - a, c - a)
            cc = cc / np.linalg.norm(cc, axis=1)[:, None]
            cc = np.where(((cc * (a + b + c)).sum(axis=1) < 0)[:, None], -cc, cc)
            ne = np.cross(p[i], p[j])
            ne = ne / np.linalg.norm(ne, axis=1)[:, None]
            sgn = np.sign((p[third] * ne).sum(axis=1))
            off = np.arcsin(np.clip((cc * ne).sum(axis=1), -1.0, 1.0)) * sgn * mesh.radius
        else:
            cc = _circumcentres_2d(a, b, c)
            d = p[j] - p[i]
            nrm = np.stack([-d[:, 1], d[:, 0]], axis=1)
            nrm = nrm / np.linalg.norm(nrm, axis=1)[:, None]
            sgn = np.sign(((p[third] - p[i]) * nrm).sum(axis=1))
            mid = 0.5 * (p[i] + p[j])
            off = ((cc - mid) * nrm).sum(axis=1) * sgn
        out[sel] += off
    return out


def _circumcentres_2d(a: FloatArray, b: FloatArray, c: FloatArray) -> FloatArray:
    bx, by = b[:, 0] - a[:, 0], b[:, 1] - a[:, 1]
    cx, cy = c[:, 0] - a[:, 0], c[:, 1] - a[:, 1]
    d = 2.0 * (bx * cy - by * cx)
    b2, c2 = bx * bx + by * by, cx * cx + cy * cy
    ux = (cy * b2 - by * c2) / d
    uy = (bx * c2 - cx * b2) / d
    out: FloatArray = np.stack([a[:, 0] + ux, a[:, 1] + uy], axis=1)
    return out


def isotropic_weights(mesh: Mesh, length: float) -> FloatArray:
    """``w_ij = D ℓ*_ij / d_ij`` with ``D = length²`` (m²) for every mesh edge; a negative
    dual length (an edge that is not locally Delaunay) gives weight 0 (counted by
    :class:`PhiOperator`)."""
    dual = dual_edge_lengths(mesh)
    out: FloatArray = length**2 * np.maximum(dual, 0.0) / mesh.edge_lengths
    return out


class PhiOperator:
    """``(M + L_D)`` on the land nodes, factorised once (module docstring).

    ``land``: ``(N,)`` bool; ``area``: ``(N,)`` the land area of each node (m², positive
    on land); ``weights``: ``(E,)`` the edge weights ``w_ij`` (m², aligned with
    ``mesh.edges``; only edges with both ends on land are used); ``edges``: ``(E,)``
    bool, the edges that may be used at all (``None``: every edge; with an era coast the
    walked edges, :func:`~eranshahr.sealevel.runtime.walked_edges`: no strait, no edge
    between two land components). The same edges join the groups and make them
    neighbours (:func:`basins`)."""

    def __init__(
        self,
        mesh: Mesh,
        land: NDArray[np.bool_],
        area: FloatArray,
        weights: FloatArray,
        edges: NDArray[np.bool_] | None = None,
    ) -> None:
        land = np.asarray(land, dtype=bool)
        if land.shape != (mesh.n_nodes,):
            raise ValueError("land must have one value per node")
        if np.any(area[land] <= 0):
            raise ValueError("every land node needs a positive land area")
        self.mesh = mesh
        self.land = land.copy()
        self.land.setflags(write=False)
        self.nodes: IntArray = np.flatnonzero(land).astype(np.intp)
        index = np.full(mesh.n_nodes, -1, dtype=np.intp)
        index[self.nodes] = np.arange(len(self.nodes))
        e = mesh.edges
        on = land[e[:, 0]] & land[e[:, 1]]
        self.edges: NDArray[np.bool_] | None = None
        if edges is not None:
            ok = np.asarray(edges, dtype=bool)
            if ok.shape != (len(e),):
                raise ValueError("edges must have one value per mesh edge")
            on &= ok
            self.edges = ok.copy()
            self.edges.setflags(write=False)
        self.edge_ids: IntArray = np.flatnonzero(on).astype(np.intp)
        """The land edges (indices into ``mesh.edges``)."""
        w = np.asarray(weights, dtype=np.float64)[self.edge_ids]
        self.negative_weights = int(np.sum(w < 0))
        w = np.maximum(w, 0.0)
        i, j = index[e[self.edge_ids, 0]], index[e[self.edge_ids, 1]]
        n = len(self.nodes)
        a = np.asarray(area, dtype=np.float64)[self.nodes]
        self.area = a
        diag = a + np.bincount(i, weights=w, minlength=n) + np.bincount(j, weights=w, minlength=n)
        rows = np.concatenate([np.arange(n), i, j])
        cols = np.concatenate([np.arange(n), j, i])
        vals = np.concatenate([diag, -w, -w])
        self.matrix: sp.csc_matrix = sp.csc_matrix((vals, (rows, cols)), shape=(n, n))
        self._lu = spla.splu(self.matrix) if n else None
        self.components: IntArray = (
            csgraph.connected_components(self.matrix, directed=False)[1].astype(np.intp)
            if n
            else np.zeros(0, dtype=np.intp)
        )
        """The land component of each land node (in ``nodes``' order)."""

    def solve(self, population: FloatArray) -> FloatArray:
        """``Φ`` (persons/m², ``(N,)``; 0 off land) for the persons ``population`` per node
        (persons off land are not in the right side)."""
        out = np.zeros(self.mesh.n_nodes)
        if self._lu is None:
            return out
        rhs = np.asarray(population, dtype=np.float64)[self.nodes]
        out[self.nodes] = self._lu.solve(rhs)
        return out

    def mass_error(
        self,
        phi: FloatArray,
        population: FloatArray,
        components: NDArray[np.integer] | None = None,
    ) -> float:
        """``max over components |Σ A Φ - Σ P| / max(Σ P, 1)``: the operator's own
        components, or ``components`` ``(N,)`` (e.g. the era coast's land components:
        then a leak across them shows, which the operator's own cannot)."""
        if not len(self.nodes):
            return 0.0
        if components is None:
            c = self.components
        else:
            raw = np.asarray(components, dtype=np.int64)[self.nodes]
            _u, c = np.unique(raw, return_inverse=True)
        k = int(c.max()) + 1
        lhs = np.bincount(c, weights=self.area * phi[self.nodes], minlength=k)
        rhs = np.bincount(c, weights=np.asarray(population)[self.nodes], minlength=k)
        return float(np.max(np.abs(lhs - rhs)) / max(float(rhs.sum()), 1.0))


# -- basins --------------------------------------------------------------------------


def basins(
    mesh: Mesh,
    phi: FloatArray,
    population: FloatArray,
    inhabited: NDArray[np.bool_],
    edge_ids: IntArray,
    *,
    persistence: float,
    n_min: float,
) -> Basins:
    """The groups (module docstring) of the inhabited nodes, joined by the edges
    ``mesh.edges[edge_ids]`` (the land edges; those with an uninhabited end are skipped)."""
    n = mesh.n_nodes
    phi = np.asarray(phi, dtype=np.float64)
    pop = np.asarray(population, dtype=np.float64)
    nodes = np.flatnonzero(inhabited).astype(np.intp)
    labels = np.full(n, -1, dtype=np.intp)
    if not len(nodes):
        z = np.zeros(0, dtype=np.intp)
        return Basins(labels, z, np.zeros(0), np.zeros((0, 2), dtype=np.intp), 0)
    # the order (Φ, -index), highest first: rank 0 is the highest
    order = nodes[np.lexsort((nodes, -phi[nodes]))]
    rank = np.full(n, n, dtype=np.intp)
    rank[order] = np.arange(len(order))
    e = mesh.edges[edge_ids]
    e = e[inhabited[e[:, 0]] & inhabited[e[:, 1]]]
    i, j = e[:, 0], e[:, 1]
    best = rank.copy()
    np.minimum.at(best, i, rank[j])
    np.minimum.at(best, j, rank[i])
    parent = np.arange(n, dtype=np.intp)
    up = nodes[best[nodes] < rank[nodes]]
    parent[up] = order[best[up]]
    while True:  # pointer jumping to the maxima
        nxt = parent[parent]
        if np.array_equal(nxt, parent):
            break
        parent = nxt
    root = parent
    roots = np.unique(root[nodes])
    raw = len(roots)
    rpop = np.bincount(root[nodes], weights=pop[nodes], minlength=n)
    # saddles between raw basins: the highest of the lower ends of their edges
    ra, rb = root[i], root[j]
    cross = ra != rb
    lo = np.minimum(ra[cross], rb[cross])
    hi = np.maximum(ra[cross], rb[cross])
    srank = np.maximum(rank[i[cross]], rank[j[cross]])
    uf = {int(r): int(r) for r in roots}
    comp_pop = {int(r): float(rpop[r]) for r in roots}

    def find(x: int) -> int:
        while uf[x] != x:
            uf[x] = uf[uf[x]]
            x = uf[x]
        return x

    if len(lo):
        key = lo.astype(np.int64) * n + hi
        ukey, first = np.unique(key, return_inverse=True)
        sad = np.full(len(ukey), np.iinfo(np.intp).max, dtype=np.intp)
        np.minimum.at(sad, first, srank)
        pa, pb = ukey // n, ukey % n
        for k in np.argsort(sad, kind="stable"):
            a, b = find(int(pa[k])), find(int(pb[k]))
            if a == b:
                continue
            # a component's representative is its peak (the root of highest rank)
            h, low = (a, b) if rank[a] < rank[b] else (b, a)
            s = order[sad[k]]
            peak = float(phi[low])
            if peak - float(phi[s]) < persistence * peak or comp_pop[low] < n_min:
                uf[low] = h
                comp_pop[h] += comp_pop[low]
    final = np.array([find(int(r)) for r in roots], dtype=np.intp)
    peaks = np.unique(final)
    peaks = peaks[np.argsort(rank[peaks], kind="stable")]
    gid = np.full(n, -1, dtype=np.intp)
    gid[peaks] = np.arange(len(peaks))
    root_group = np.full(n, -1, dtype=np.intp)
    root_group[roots] = gid[final]
    labels[nodes] = root_group[root[nodes]]
    g = len(peaks)
    gpop = np.bincount(labels[nodes], weights=pop[nodes], minlength=g)
    la, lb = labels[i], labels[j]
    diff = la != lb
    if diff.any():
        pk = np.unique(
            np.minimum(la[diff], lb[diff]).astype(np.int64) * g + np.maximum(la[diff], lb[diff])
        )
        pairs = np.stack([pk // g, pk % g], axis=1).astype(np.intp)
    else:
        pairs = np.zeros((0, 2), dtype=np.intp)
    return Basins(labels, peaks.astype(np.intp), gpop, pairs, raw)


def polity_neighbour_mean(
    bs: Basins, polity: IntArray, share: FloatArray, polity_population: FloatArray
) -> tuple[FloatArray, IntArray]:
    """``W`` with neighbouring polities (``GroupsParams.polity_neighbours``): the actors
    of group ``a`` are its land neighbours ``b``, where a neighbour whose people are at
    least half in a polity ``p`` (``polity[b]``, ``share[b] >= 0.5``) other than ``a``'s own
    (``a``'s majority polity, if any) is the polity ``p`` itself, of size
    ``polity_population[p]`` (persons), each polity once; other neighbours are
    themselves (``N_b``). ``W_a`` is the mean size of the actors (0 without one); also
    returns the number of actors."""
    g = bs.n
    major = np.where(np.nan_to_num(share, nan=0.0) >= 0.5, polity, -1)
    actors: list[dict[tuple[str, int], float]] = [{} for _ in range(g)]
    for a, b in bs.pairs.tolist():
        for x, y in ((a, b), (b, a)):
            py = int(major[y])
            if py >= 0 and py != int(major[x]):
                actors[x][("p", py)] = float(polity_population[py])
            else:
                actors[x][("g", y)] = float(bs.population[y])
    w = np.array([sum(d.values()) / len(d) if d else 0.0 for d in actors])
    cnt = np.array([len(d) for d in actors], dtype=np.intp)
    return w, cnt


# -- organisation ----------------------------------------------------------------------


def advance_organisation(
    o: FloatArray, a: FloatArray, b: FloatArray, n: FloatArray, dt: float
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """The exact solution of ``N dO/dt = (1 - O) A - O B`` over ``dt`` with ``A, B, N``
    fixed (``A >= 0``, ``B > 0``, persons/yr; ``N`` persons): ``(O(t + dt), ∫ O dt, O*)``.
    ``N = 0``: ``O`` jumps to ``O*``."""
    o = np.asarray(o, dtype=np.float64)
    s = a + b
    star = np.where(s > 0, a / np.where(s > 0, s, 1.0), 0.0)
    pos = n > 0
    k = np.where(pos, s / np.where(pos, n, 1.0), np.inf)
    decay = np.where(pos, np.exp(-k * dt), 0.0)
    new = star + (o - star) * decay
    # ∫ (O - O*) dt = (O - O*)(1 - e^{-k dt}) / k  (→ (O - O*) dt as k → 0)
    kd = k * dt
    frac = np.where(
        pos & (kd > 1e-12), -np.expm1(-np.where(pos, kd, 0.0)) / np.where(kd > 0, k, 1.0), 0.0
    )
    frac = np.where(pos & (kd <= 1e-12), dt, frac)
    integral = star * dt + (o - star) * frac
    return new, integral, star


# -- tracking --------------------------------------------------------------------------


@dataclass
class GroupTracker:
    """Group ids over the steps (mutual maximal overlap of the previous population) and
    the split/merge/new/end events (module docstring)."""

    event_share: float = 0.1
    next_id: int = 0
    labels: IntArray | None = None
    ids: IntArray | None = None
    population: FloatArray | None = None
    """The previous step's node population."""

    def assign(
        self, labels: IntArray, n_groups: int
    ) -> tuple[IntArray, list[tuple[str, int, tuple[int, ...], float]]]:
        """Ids of this step's groups (by index) and the events ``(kind, group, others,
        share)``. The previous step's labels and population must be set (else every
        group is new)."""
        events: list[tuple[str, int, tuple[int, ...], float]] = []
        ids = np.full(n_groups, -1, dtype=np.intp)
        if self.labels is None or self.ids is None or self.population is None:
            for g in range(n_groups):
                ids[g] = self._new()
            return ids, events
        pl, pp = self.labels, self.population
        g_prev = len(self.ids)
        both = (pl >= 0) & (labels >= 0)
        key = pl[both].astype(np.int64) * max(n_groups, 1) + labels[both]
        ukey, inv = np.unique(key, return_inverse=True)
        m = np.bincount(inv, weights=pp[both], minlength=len(ukey))
        a = (ukey // max(n_groups, 1)).astype(np.intp)
        b = (ukey % max(n_groups, 1)).astype(np.intp)
        prev_pop = np.bincount(pl[pl >= 0], weights=pp[pl >= 0], minlength=g_prev)
        # best partner each way: the largest overlap, ties to the lower index
        best_b = np.full(g_prev, -1, dtype=np.intp)
        best_a = np.full(n_groups, -1, dtype=np.intp)
        for k in np.lexsort((b, -m)):
            if m[k] > 0 and best_b[a[k]] < 0:
                best_b[a[k]] = b[k]
        for k in np.lexsort((a, -m)):
            if m[k] > 0 and best_a[b[k]] < 0:
                best_a[b[k]] = a[k]
        for g in range(n_groups):
            p = best_a[g]
            if p >= 0 and best_b[p] == g:
                ids[g] = self.ids[p]
        for g in range(n_groups):
            if ids[g] < 0:
                ids[g] = self._new()
        share = m / np.where(prev_pop[a] > 0, prev_pop[a], 1.0)
        sig = (share >= self.event_share) & (m > 0)
        cur_pop_in = np.bincount(b, weights=m, minlength=n_groups)
        for p in range(g_prev):
            kids = np.flatnonzero(sig & (a == p))
            pid = int(self.ids[p])
            if len(kids) >= 2:
                children = tuple(int(ids[b[k]]) for k in kids[np.argsort(-m[kids], kind="stable")])
                events.append(("split", pid, children, float(share[kids].sum())))
            elif len(kids) == 0:
                events.append(("end", pid, (), 0.0))
        for g in range(n_groups):
            pars = np.flatnonzero(sig & (b == g))
            if len(pars) >= 2:
                parents = tuple(
                    int(self.ids[a[k]]) for k in pars[np.argsort(-m[pars], kind="stable")]
                )
                events.append(("merge", int(ids[g]), parents, float(len(pars))))
            elif len(pars) == 0:
                events.append(("new", int(ids[g]), (), float(cur_pop_in[g])))
        return ids, events

    def _new(self) -> np.intp:
        out = np.intp(self.next_id)
        self.next_id += 1
        return out


# -- the system ------------------------------------------------------------------------

type Conductance = Callable[[SystemContext], FloatArray]
"""A hook giving ``w_ij`` (m², aligned with ``mesh.edges``) for a run (the route-cost
``D`` of ``docs/p7-design.md`` §8.5 stage 2); ``None``: :func:`isotropic_weights`."""


class GroupsSystem(System):
    """Population groups and ``O`` (module docstring). ``conductance``: the edge weights
    hook; ``land``: a hook giving the land mask ``(N,)`` (default: ``land_fraction > 0``);
    ``edges``: a hook giving the usable mesh edges ``(E,)`` (default: all; with an era
    coast :func:`~eranshahr.sealevel.runtime.walked_edges`, the routing's own walked
    edges); ``components``: a hook giving the land components ``(N,)`` the mass check
    ``mass_error`` uses (default: the operator's own; with an era coast
    :func:`~eranshahr.sealevel.runtime.land_components`). The operator is factorised
    again whenever the land mask or the usable edges change (with an era coast: at a
    sea-level step that changes them)."""

    tables = MappingProxyType(
        {
            "groups": TableSpec(("t", "group")),
            "groups_year": TableSpec(("t",)),
            "group_events": TableSpec(("t", "kind", "group")),
        }
    )

    def __init__(
        self,
        params: GroupsParams | None = None,
        *,
        name: str = "groups",
        conductance: Conductance | None = None,
        land: Callable[[SystemContext], NDArray[np.bool_]] | None = None,
        edges: Callable[[SystemContext], NDArray[np.bool_]] | None = None,
        components: Callable[[SystemContext], NDArray[np.integer]] | None = None,
    ) -> None:
        self.params = params or GroupsParams()
        self.name = name
        self.lagged = (POPULATION,)
        self.optional = (VITAL, LIVELIHOODS, POLITY_STATE)
        self.outputs = (ORGANISATION, GROUPS)
        self.before = ("production", "demography", "local_exchange", "migration")
        self.step = 1.0
        self.conductance = conductance
        self.land_hook = land
        self.edges_hook = edges
        self.components_hook = components
        self._op: PhiOperator | None = None
        self.builds: list[float] = []
        """Times the operator was factorised."""
        self._tracker = GroupTracker(float(param(self.params.event_share)))
        self._o: FloatArray | None = None

    def invalidate(self) -> None:
        """Drop the factorised operator (the sea-level rebuild trigger calls this when
        the land changes); the next step factorises it again."""
        self._op = None

    def _land(self, ctx: SystemContext) -> tuple[NDArray[np.bool_], FloatArray]:
        mass = np.asarray(ctx.mass, dtype=np.float64)
        if ctx.has_layer(LAND_FRACTION.name):
            lf = np.clip(np.asarray(ctx.values(LAND_FRACTION.name), dtype=np.float64), 0.0, 1.0)
        else:
            lf = np.ones_like(mass)
        land = np.asarray(self.land_hook(ctx), dtype=bool) if self.land_hook is not None else lf > 0
        area = mass * np.where(land, lf, 0.0)
        land = land & (area > 0)
        return land, area

    def _operator(self, ctx: SystemContext) -> tuple[PhiOperator, bool]:
        land, area = self._land(ctx)
        edges = (
            np.asarray(self.edges_hook(ctx), dtype=bool) if self.edges_hook is not None else None
        )
        op = self._op
        if (
            op is not None
            and op.mesh is ctx.mesh
            and np.array_equal(op.land, land)
            and (
                (edges is None and op.edges is None)
                or (edges is not None and op.edges is not None and np.array_equal(op.edges, edges))
            )
        ):
            return op, False
        weights = (
            self.conductance(ctx)
            if self.conductance is not None
            else isotropic_weights(ctx.mesh, float(param(self.params.length)))
        )
        self._op = PhiOperator(ctx.mesh, land, area, weights, edges)
        self.builds.append(ctx.t)
        return self._op, True

    def run(self, ctx: SystemContext) -> Mapping[str, Any]:
        p = self.params
        dt = ctx.dt
        pop = np.asarray(ctx.state[POPULATION], dtype=np.float64)
        n = len(pop)
        op, built = self._operator(ctx)
        phi = op.solve(pop)
        inhabited = op.land & (phi >= float(param(p.phi_min)))
        bs = basins(
            ctx.mesh,
            phi,
            pop,
            inhabited,
            op.edge_ids,
            persistence=float(param(p.persistence)),
            n_min=float(param(p.n_min)),
        )
        g = bs.n
        lab = bs.labels
        inside = lab >= 0
        tr = self._tracker
        prev = tr.population
        first = prev is None
        ids, events = tr.assign(lab, g)

        # O at the start: the previous population's mean of o over each group's nodes
        o_field = self._o if self._o is not None else np.zeros(n)
        if first:
            o0 = np.zeros(g)
            inherited = np.zeros(g)
        else:
            assert prev is not None
            inherited = np.bincount(lab[inside], weights=prev[inside], minlength=g)
            wsum = np.bincount(lab[inside], weights=(prev * o_field)[inside], minlength=g)
            o0 = np.where(inherited > 0, wsum / np.where(inherited > 0, inherited, 1.0), 0.0)

        # S: extractable surplus (persons fed a year) from last year's output
        s_node = np.zeros(n)
        shares = {c: np.zeros(n) for c in CLASSES}
        if LIVELIHOODS in ctx.state:
            lv = ctx.state[LIVELIHOODS]
            coef = float(param(p.rent_share_ref)) / float(param(p.need))
            for k, name in enumerate(lv.names):
                if name not in p.extractability:
                    raise KeyError(f"no extractability a_k for the livelihood {name!r}")
                ak = float(p.extractability[name])
                if ak:
                    s_node += ak * coef * np.asarray(lv.output[k], dtype=np.float64)
                shares[LIVELIHOOD_CLASSES.get(name, "farming")] += np.asarray(lv.labour[k])
        s_g = np.bincount(lab[inside], weights=s_node[inside], minlength=g)
        labour = {
            c: np.bincount(lab[inside], weights=v[inside], minlength=g) for c, v in shares.items()
        }
        labour_tot = sum(labour.values(), np.zeros(g))

        w_groups, n_nb = bs.neighbour_mean()
        unowned, main, pol_ids = self._polities(ctx, n)
        pol, pol_share, n_pol, pol_idx = self._plurality(lab, pop, main, pol_ids, bs.population)
        if p.polity_neighbours and main is not None and pol_ids:
            held = main >= 0
            pol_pop = np.bincount(main[held], weights=pop[held], minlength=len(pol_ids))
            w_g, n_nb = polity_neighbour_mean(bs, pol_idx, pol_share, pol_pop)
        else:
            w_g = w_groups

        # Ṅ_in over the year that ended: ΔN + deaths on the group's nodes
        births_g = np.zeros(g)
        deaths_g = np.zeros(g)
        dn_g = np.zeros(g)
        advanced = not first and VITAL in ctx.state
        if not first and VITAL not in ctx.state:
            raise KeyError(
                "the groups system needs the demography's births and deaths "
                "(DemographyParams.vital_state=True)"
            )
        if advanced:
            assert prev is not None
            vital = ctx.state[VITAL]
            births_g = np.bincount(
                lab[inside], weights=np.asarray(vital["births"])[inside], minlength=g
            )
            deaths_g = np.bincount(
                lab[inside], weights=np.asarray(vital["deaths"])[inside], minlength=g
            )
            dn_g = bs.population - inherited
        inflow = dn_g + deaths_g

        gamma, phi_c = float(param(p.gamma)), float(param(p.phi))
        delta, lam, tau = float(param(p.delta)), float(param(p.lam)), float(param(p.tau))
        a_coef = gamma * (s_g + float(param(p.trade))) + phi_c * w_g
        b_coef = delta * np.maximum(inflow, 0.0) + lam
        if advanced:
            o1, integral, star = advance_organisation(o0, a_coef, b_coef, bs.population, dt)
        else:
            o1, integral = o0.copy(), np.zeros(g)
            star = np.where(a_coef + b_coef > 0, a_coef / (a_coef + b_coef), 0.0)
        hazard = np.maximum(integral, 0.0) / tau
        prob = -np.expm1(-hazard)

        # unowned share
        u_g = (
            np.bincount(lab[inside], weights=(pop * unowned)[inside], minlength=g)
            / np.where(bs.population > 0, bs.population, 1.0)
            if unowned is not None
            else np.full(g, np.nan)
        )
        prob_u = -np.expm1(-hazard * np.nan_to_num(u_g, nan=0.0))

        new_o = np.zeros(n)
        new_o[inside] = o1[lab[inside]]
        self._o = new_o
        tr.labels, tr.ids, tr.population = lab.copy(), ids.copy(), pop.copy()

        t = ctx.t
        would = 0
        for k in range(g):
            gid = int(ids[k])
            u = float(ctx.substream("p7.birth", gid, f"{t:g}").random()) if advanced else math.nan
            would += bool(u < prob[k])
            tl = float(labour_tot[k])
            ctx.record(
                "groups",
                group=gid,
                peak=int(bs.peaks[k]),
                N=float(bs.population[k]),
                O=float(o0[k]),
                O_end=float(o1[k]),
                O_star=float(star[k]),
                S=float(s_g[k]),
                W=float(w_g[k]),
                W_groups=float(w_groups[k]),
                neighbours=int(n_nb[k]),
                births=float(births_g[k]),
                deaths=float(deaths_g[k]),
                inflow=float(inflow[k]),
                hazard=float(hazard[k]),
                prob=float(prob[k]),
                draw=u,
                would_birth=bool(u < prob[k]),
                unowned_share=float(u_g[k]),
                prob_unowned=float(prob_u[k]),
                would_birth_unowned=bool(u < prob_u[k]),
                farming=float(labour["farming"][k] / tl) if tl > 0 else math.nan,
                herding=float(labour["herding"][k] / tl) if tl > 0 else math.nan,
                hunting=float(labour["hunting"][k] / tl) if tl > 0 else math.nan,
                fishing=float(labour["fishing"][k] / tl) if tl > 0 else math.nan,
                polity=pol[k],
                polity_share=float(pol_share[k]),
                n_polities=int(n_pol[k]),
            )
        counts = {"split": 0, "merge": 0, "new": 0, "end": 0}
        for kind, gid, others, share in events:
            counts[kind] += 1
            ctx.record(
                "group_events",
                kind=kind,
                group=gid,
                others=",".join(str(x) for x in others),
                value=share,
            )
        total = float(pop.sum())
        ctx.record(
            "groups_year",
            groups=g,
            raw_basins=bs.raw,
            population=total,
            in_groups=float(bs.population.sum()),
            uninhabited=float(pop[op.land & ~inhabited].sum()),
            off_land=float(pop[~op.land].sum()),
            mass_error=op.mass_error(
                phi,
                pop,
                None if self.components_hook is None else self.components_hook(ctx),
            ),
            operator_built=built,
            land_nodes=len(op.nodes),
            negative_weights=op.negative_weights,
            would_births=would,
            **{f"{k}s": v for k, v in counts.items()},
        )
        return {
            ORGANISATION: new_o,
            GROUPS: {"labels": lab, "ids": ids},
        }

    def _polities(
        self, ctx: SystemContext, n: int
    ) -> tuple[FloatArray | None, IntArray | None, tuple[Any, ...]]:
        """Each node's share in unowned units, its main polity (index, -1: none) and the
        polity ids; ``(None, None, ())`` without polities."""
        try:
            m = membership(ctx, self.params.polities)
        except ValueError:
            m = None
        if m is None:
            return None, None, ()
        main = np.asarray(m.main, dtype=np.intp)
        if isinstance(m, GroupedMembership):
            unowned = np.asarray(m.unowned, dtype=np.float64)
        else:
            covered = np.asarray(m.shares.sum(axis=0), dtype=np.float64).reshape(-1)
            unowned = 1.0 - np.minimum(covered, 1.0)
        return unowned, main, tuple(m.ids)

    @staticmethod
    def _plurality(
        labels: IntArray,
        pop: FloatArray,
        main: IntArray | None,
        ids: tuple[Any, ...],
        total: FloatArray,
    ) -> tuple[list[str], FloatArray, IntArray, IntArray]:
        """Per group: the polity holding most of its people (``""``: none), that share,
        the number of polities holding any of them, and the polity's index (-1: none)."""
        g = len(total)
        if main is None or not ids:
            nan = np.full(g, np.nan if main is None else 0.0)
            return [""] * g, nan, np.zeros(g, dtype=np.intp), np.full(g, -1, dtype=np.intp)
        sel = (labels >= 0) & (main >= 0)
        npol = len(ids)
        sums = np.bincount(
            labels[sel].astype(np.int64) * npol + main[sel],
            weights=pop[sel],
            minlength=g * npol,
        ).reshape(g, npol)
        best = np.argmax(sums, axis=1)
        top = sums[np.arange(g), best]
        names = [str(ids[b]) if top[k] > 0 else "" for k, b in enumerate(best)]
        share = np.where(total > 0, top / np.where(total > 0, total, 1.0), np.nan)
        idx = np.where(top > 0, best, -1).astype(np.intp)
        return names, share, (sums > 0).sum(axis=1).astype(np.intp), idx
