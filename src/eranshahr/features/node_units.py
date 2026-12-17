"""Administrative units as sets of mesh nodes, for any mesh (G5, ``docs/global.md`` §4.5).

On the closed global sphere there is no plane for a
:class:`~eranshahr.features.partition.PartitionLayer` (its vertices, edges and topology
checks are planar; ``Mesh.xy`` does not exist without a chart). The historical mode never
moves a unit's geometry (only ``Transfer``: ownership changes), so the units can be the
**median-dual cells of their nodes**: a node belongs to exactly one unit. Then

- a unit's area is the sum of its nodes' lumped masses (``∫ φ_i``: the median-dual cell
  of a node on the chord triangles has exactly that area);
- its node shares are 0/1 (:meth:`NodeUnits.node_shares`): the lumped-mass quadrature of
  the cut integral ``∫_{unit} φ_i / m_i``, exact for the node totals the systems read
  (``Σ_i s_ui v_i``), not the P1 cut of the dual polygons (which splits a node at a
  boundary among its neighbours' units);
- a unit's "geometry" is the multipoint of its nodes (longitude/latitude on a sphere,
  the plane coordinates otherwise): enough for the run's identity and the
  ``border_versions`` table, not a polygon. The border model's frontier geometry (G6)
  needs curve edges: :meth:`NodeUnits.edge_polyline` raises.

:class:`NodeUnits` duck-types the read-only part of ``PartitionLayer`` that the border
state, the polity system and the historical timeline use (``ids``, ``properties``,
``geometry``, ``edges``, ``edge_faces``, ``adjacency``, ``area``, ``locate``,
``boundary_edges``). ``edges`` are the unit adjacencies (one per pair of units sharing a mesh
edge), numbered from 1. For the border model on the globe (G6) it adds what a node set has
instead of curves: :meth:`NodeUnits.central_node` (a unit's representative node),
:meth:`NodeUnits.shared_lengths` (the median-dual boundary between two units) and
:meth:`NodeUnits.frontier_distance` (the distance to the frontier of two sets of units).

:func:`node_units` makes the units from seeds like
:func:`~eranshahr.features.units.units_from_seeds` (cost-distance Voronoi over the
routing graph's mesh edges, one unit per water body), and splits a unit whose nodes form
several pieces into several units (``<key>.1``, ... as ``units_from_seeds``).
:func:`weighted_farthest_seeds` picks the seed nodes on a globe (§4.5: priority seeds
first, then the farthest node relative to a local spacing that shrinks with the
population density).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from types import MappingProxyType
from typing import Any, ClassVar, Final

import numpy as np
import scipy.sparse
import scipy.sparse.csgraph
import shapely
from numpy.typing import ArrayLike, NDArray

from eranshahr.features.base import Properties, freeze_properties
from eranshahr.features.ids import FeatureId, feature_id, key_of, namespace_of, parse_id
from eranshahr.features.units import unit_labels
from eranshahr.mesh.assembly import lumped_mass_vector
from eranshahr.mesh.spec import Mesh
from eranshahr.space.routing import RoutingGraph

__all__ = ["NODE_UNITS", "NodeUnits", "SeedSpacing", "node_units", "weighted_farthest_seeds"]

NODE_UNITS: Final = "node_units"
"""The feature kind of :class:`NodeUnits`."""

_EMPTY: Final[Properties] = MappingProxyType({})


@dataclass(frozen=True, eq=False)
class NodeUnits:
    """Units as node sets of ``mesh`` (module docstring). ``labels[i]`` is the index into
    ``unit_ids`` of node ``i``'s unit (every node has one); ``props`` the units'
    properties (e.g. ``water``). Equality is identity (caches are keyed on the layer)."""

    mesh: Mesh
    labels: NDArray[np.intp]
    unit_ids: tuple[FeatureId, ...]
    props: Mapping[FeatureId, Properties] = field(default_factory=dict)
    tol: float = 1.0

    kind: ClassVar[str] = NODE_UNITS

    def __post_init__(self) -> None:
        lab = np.asarray(self.labels, dtype=np.intp).reshape(-1)
        if lab.shape != (self.mesh.n_nodes,):
            raise ValueError(f"labels must have one entry per node ({self.mesh.n_nodes})")
        ids = tuple(parse_id(u) for u in self.unit_ids)
        if len(set(ids)) != len(ids):
            raise ValueError("unit ids must be distinct")
        if len(lab) and (lab.min() < 0 or lab.max() >= len(ids)):
            raise ValueError("every node needs a unit (labels in [0, len(unit_ids)))")
        counts = np.bincount(lab, minlength=len(ids))
        if (counts == 0).any():
            empty = [ids[k] for k in np.flatnonzero(counts == 0)][:5]
            raise ValueError(f"units without nodes: {empty}")
        lab = lab.copy()
        lab.setflags(write=False)
        object.__setattr__(self, "labels", lab)
        object.__setattr__(self, "unit_ids", ids)
        unknown = set(self.props) - set(ids)
        if unknown:
            raise KeyError(f"properties of unknown units {sorted(unknown)[:5]}")
        frozen = {u: freeze_properties(p) for u, p in self.props.items()}
        object.__setattr__(self, "props", MappingProxyType(frozen))

    # -- the read-only PartitionLayer API ------------------------------------------------

    @property
    def ids(self) -> tuple[FeatureId, ...]:
        return self.unit_ids

    def properties(self, fid: FeatureId) -> Properties:
        if fid not in self._index:
            raise KeyError(fid)
        return self.props.get(fid, _EMPTY)

    def geometry(self, fid: FeatureId) -> Any:
        """The multipoint of the unit's nodes (longitude/latitude in degrees on a sphere
        mesh, the plane coordinates otherwise): node-set units have no polygon. Made once
        per unit (the same object each call, as ``PartitionLayer.geometry``: a state diff
        compares the geometries by identity)."""
        k = self._index[fid]
        cache = self._geometries
        g = cache[k]
        if g is None:
            g = cache[k] = shapely.multipoints(self._coords[self._members[k]])
        return g

    @cached_property
    def _geometries(self) -> list[Any]:
        return [None] * len(self.unit_ids)

    @cached_property
    def _coords(self) -> NDArray[np.float64]:
        if self.mesh.is_sphere:
            from eranshahr.space.sphere import unit_to_lonlat

            return unit_to_lonlat(self.mesh.nodes)
        return np.asarray(self.mesh.nodes, dtype=np.float64)

    @cached_property
    def _index(self) -> Mapping[FeatureId, int]:
        return MappingProxyType({u: k for k, u in enumerate(self.unit_ids)})

    @cached_property
    def _members(self) -> tuple[NDArray[np.intp], ...]:
        order = np.argsort(self.labels, kind="stable")
        bounds = np.searchsorted(self.labels[order], np.arange(len(self.unit_ids) + 1))
        out = []
        for k in range(len(self.unit_ids)):
            m = np.sort(order[bounds[k] : bounds[k + 1]]).astype(np.intp)
            m.setflags(write=False)
            out.append(m)
        return tuple(out)

    def nodes_of(self, fid: FeatureId) -> NDArray[np.intp]:
        """The nodes of unit ``fid`` (ascending)."""
        return self._members[self._index[fid]]

    @cached_property
    def _pairs(self) -> tuple[tuple[int, int], ...]:
        e = np.asarray(self.mesh.edges)
        a, b = self.labels[e[:, 0]], self.labels[e[:, 1]]
        diff = a != b
        lo, hi = np.minimum(a[diff], b[diff]), np.maximum(a[diff], b[diff])
        if not len(lo):
            return ()
        key = np.unique(lo.astype(np.int64) * len(self.unit_ids) + hi)
        n = len(self.unit_ids)
        return tuple((int(k // n), int(k % n)) for k in key)

    @property
    def edges(self) -> Mapping[int, tuple[FeatureId, FeatureId]]:
        """Unit adjacencies (pairs of units sharing a mesh edge), numbered from 1 in the
        order of the units' indices."""
        return MappingProxyType(
            {k + 1: (self.unit_ids[a], self.unit_ids[b]) for k, (a, b) in enumerate(self._pairs)}
        )

    def edge_faces(self, edge_id: int) -> tuple[FeatureId | None, FeatureId | None]:
        a, b = self._pairs[edge_id - 1]
        return self.unit_ids[a], self.unit_ids[b]

    def edge_polyline(self, edge_id: int) -> Any:
        raise NotImplementedError(
            "node-set units have no curve edges (the border model's frontier geometry "
            "needs a PartitionLayer; docs/global.md §6 G5)"
        )

    def adjacency(self) -> Mapping[FeatureId, frozenset[FeatureId]]:
        """Each unit's neighbours (units sharing a mesh edge with it), as
        ``PartitionLayer.adjacency``."""
        return self._adjacency

    @cached_property
    def _adjacency(self) -> Mapping[FeatureId, frozenset[FeatureId]]:
        out: dict[FeatureId, set[FeatureId]] = {u: set() for u in self.unit_ids}
        for a, b in self._pairs:
            out[self.unit_ids[a]].add(self.unit_ids[b])
            out[self.unit_ids[b]].add(self.unit_ids[a])
        return MappingProxyType({u: frozenset(v) for u, v in out.items()})

    def boundary_edges(self) -> tuple[int, ...]:
        """``()``: node-set units have no edges on a domain boundary (the closed sphere has
        none; on a plane mesh the outer edge is not tracked). The border model's external
        armies enter there; the globe has no external polity (``docs/global.md`` §4.6 4)."""
        return ()

    @cached_property
    def _tree(self) -> Any:
        from scipy.spatial import cKDTree

        return cKDTree(self._metric)

    @cached_property
    def _metric(self) -> NDArray[np.float64]:
        """Node coordinates whose Euclidean distances rank like true distances (unit
        vectors on a sphere, the plane coordinates otherwise)."""
        return np.asarray(self.mesh.nodes, dtype=np.float64)

    def _to_metric(self, points: ArrayLike) -> NDArray[np.float64]:
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        if self.mesh.is_sphere:
            from eranshahr.space.sphere import lonlat_to_unit

            out: NDArray[np.float64] = lonlat_to_unit(pts)
            return out
        return pts

    def nearest_nodes(self, points: ArrayLike) -> NDArray[np.intp]:
        """The mesh node nearest each point (longitude/latitude in degrees on a sphere
        mesh, as :meth:`geometry`; the plane coordinates otherwise)."""
        pts = self._to_metric(points)
        if not len(pts):
            return np.zeros(0, dtype=np.intp)
        _, idx = self._tree.query(pts)
        return np.asarray(idx, dtype=np.intp).reshape(-1)

    def locate(self, points: ArrayLike) -> NDArray[np.intp]:
        """The index (in :attr:`ids`) of the unit of the node nearest each point (as
        ``PartitionLayer.locate``; never ``-1``: every point has a nearest node)."""
        nodes = self.nearest_nodes(points)
        out: NDArray[np.intp] = self.labels[nodes].astype(np.intp)
        return out

    @cached_property
    def _central(self) -> NDArray[np.intp]:
        """Per unit, its node nearest the unit's mass-weighted centroid (on a sphere: the
        centroid of the unit vectors; ties: the lowest node)."""
        pos = self._metric
        out = np.empty(len(self.unit_ids), dtype=np.intp)
        for k, nodes in enumerate(self._members):
            w = self._mass[nodes]
            c = (pos[nodes] * w[:, None]).sum(axis=0) / max(float(w.sum()), 1e-300)
            d = np.einsum("ij,ij->i", pos[nodes] - c, pos[nodes] - c)
            out[k] = nodes[int(np.argmin(d))]
        out.setflags(write=False)
        return out

    def central_node(self, fid: FeatureId) -> int:
        """The unit's node nearest its centroid (the node set's representative point)."""
        return int(self._central[self._index[fid]])

    @cached_property
    def _dual_segments(self) -> tuple[NDArray[np.intp], NDArray[np.intp], NDArray[np.float64]]:
        """``(i, j, length)`` per triangle side: the median-dual boundary segment between
        nodes ``i`` and ``j`` in that triangle (from the side's midpoint to the triangle's
        centroid; metres: times the radius on a sphere, on the chord triangle)."""
        tri = np.asarray(self.mesh.triangles, dtype=np.intp)
        pos = np.asarray(self.mesh.nodes, dtype=np.float64)
        scale = float(self.mesh.radius) if self.mesh.is_sphere else 1.0
        c = pos[tri].mean(axis=1)
        ii, jj, ll = [], [], []
        for a, b in ((0, 1), (1, 2), (2, 0)):
            i, j = tri[:, a], tri[:, b]
            m = 0.5 * (pos[i] + pos[j])
            ii.append(i)
            jj.append(j)
            ll.append(scale * np.linalg.norm(m - c, axis=1))
        return np.concatenate(ii), np.concatenate(jj), np.concatenate(ll)

    def shared_lengths(
        self,
    ) -> tuple[dict[tuple[FeatureId, FeatureId], float], dict[FeatureId, float]]:
        """The length (m) of the boundary each two neighbouring units share (keyed both
        ways: the median-dual segments between their nodes) and each unit's perimeter (the
        sum of its shared lengths: the closed sphere has no outer boundary; on a plane mesh
        the domain's edge is not counted)."""
        i, j, length = self._dual_segments
        a, b = self.labels[i], self.labels[j]
        diff = a != b
        n = len(self.unit_ids)
        lo, hi = np.minimum(a[diff], b[diff]), np.maximum(a[diff], b[diff])
        key = lo.astype(np.int64) * n + hi
        uniq, inv = np.unique(key, return_inverse=True)
        total = np.bincount(inv, weights=length[diff], minlength=len(uniq))
        shared: dict[tuple[FeatureId, FeatureId], float] = {}
        perimeter = dict.fromkeys(self.unit_ids, 0.0)
        for k, v in zip(uniq.tolist(), total.tolist(), strict=True):
            u, w = self.unit_ids[k // n], self.unit_ids[k % n]
            shared[(u, w)] = shared[(w, u)] = float(v)
            perimeter[u] += float(v)
            perimeter[w] += float(v)
        return shared, perimeter

    def frontier_distance(self, a: ArrayLike, b: ArrayLike) -> NDArray[np.float64]:
        """Distance (m; great-circle on a sphere) from each node to the nearest midpoint
        of a mesh edge between a node of units ``a`` and a node of units ``b`` (``(U,)``
        booleans in :attr:`ids` order): the frontier of two node sets. ``inf`` everywhere
        if they do not touch."""
        ua = np.asarray(a, dtype=bool).reshape(-1)
        ub = np.asarray(b, dtype=bool).reshape(-1)
        e = np.asarray(self.mesh.edges, dtype=np.intp)
        la, lb = self.labels[e[:, 0]], self.labels[e[:, 1]]
        cross = (ua[la] & ub[lb]) | (ub[la] & ua[lb])
        n = self.mesh.n_nodes
        if not cross.any():
            return np.full(n, np.inf)
        pos = np.asarray(self.mesh.nodes, dtype=np.float64)
        mid = 0.5 * (pos[e[cross, 0]] + pos[e[cross, 1]])
        from scipy.spatial import cKDTree

        if self.mesh.is_sphere:
            mid = mid / np.linalg.norm(mid, axis=1)[:, None]
            chord, _ = cKDTree(mid).query(pos)
            out: NDArray[np.float64] = (
                2.0 * self.mesh.radius * np.arcsin(np.clip(np.asarray(chord) / 2.0, 0.0, 1.0))
            )
            return out
        d, _ = cKDTree(mid).query(pos)
        return np.asarray(d, dtype=np.float64)

    def area(self, fid: FeatureId) -> float:
        """The unit's area (m²): the lumped mass of its nodes."""
        return float(self._mass[self.nodes_of(fid)].sum())

    @cached_property
    def _mass(self) -> NDArray[np.float64]:
        return np.asarray(lumped_mass_vector(self.mesh), dtype=np.float64)

    # -- shares --------------------------------------------------------------------------

    def node_shares(self, mesh: Mesh) -> tuple[scipy.sparse.csr_matrix, scipy.sparse.csr_matrix]:
        """``(weights, shares)``, both ``(U, N)``: ``shares[u, i] = 1`` if node ``i`` is
        in unit ``u`` (exactly 1.0), ``weights = shares * m_i`` (the lumped-mass cut;
        ``state.polity.UnitShares.of`` uses these instead of cutting polygons)."""
        if mesh is not self.mesh:
            raise ValueError("the node units are of another mesh")
        n = mesh.n_nodes
        rows = self.labels
        cols = np.arange(n, dtype=np.intp)
        shape = (len(self.unit_ids), n)
        shares = scipy.sparse.csr_matrix((np.ones(n), (rows, cols)), shape=shape)
        weights = scipy.sparse.csr_matrix((self._mass.copy(), (rows, cols)), shape=shape)
        return weights, shares

    def __repr__(self) -> str:
        return f"NodeUnits({len(self.unit_ids)} units on {self.mesh.n_nodes} nodes)"


# ----------------------------------------------------------------------------- building


def _split_pieces(
    mesh: Mesh, lab: NDArray[np.intp], names: list[FeatureId], seed_nodes: NDArray[np.intp]
) -> tuple[NDArray[np.intp], list[FeatureId], list[int]]:
    """Units whose nodes form several mesh-connected pieces become several units: the
    piece holding the seed (or the lowest node) keeps the id, the others (ordered by their
    lowest node) are ``<key>.1``, ``<key>.2``, ... Returns the new labels, ids and, per
    new unit, the index of the unit it came from."""
    e = np.asarray(mesh.edges)
    n = mesh.n_nodes
    same = lab[e[:, 0]] == lab[e[:, 1]]
    adj = scipy.sparse.csr_matrix(
        (np.ones(int(same.sum())), (e[same, 0], e[same, 1])), shape=(n, n)
    )
    _, comp = scipy.sparse.csgraph.connected_components(adj, directed=False)
    seed_of = {k: int(s) for k, s in enumerate(seed_nodes)}
    pieces: dict[int, list[int]] = {}
    first: dict[int, int] = {}
    for i in range(n):  # ascending node: pieces in the order of their lowest node
        c = int(comp[i])
        if c not in first:
            first[c] = i
            pieces.setdefault(int(lab[i]), []).append(c)
    new_lab = np.empty(n, dtype=np.intp)
    ids: list[FeatureId] = []
    parent: list[int] = []
    comp_to_new: dict[int, int] = {}
    for k in range(len(names)):
        cs = pieces.get(k, [])
        if not cs:
            continue
        s = seed_of.get(k)
        if s is not None:
            home = int(comp[s])

            def rank_of(c: int, home: int = home) -> tuple[int, int]:
                return (0 if c == home else 1, first[c])

            cs = sorted(cs, key=rank_of)
        base = names[k]
        for rank, c in enumerate(cs):
            comp_to_new[c] = len(ids)
            ids.append(
                base if rank == 0 else feature_id(namespace_of(base), f"{key_of(base)}.{rank}")
            )
            parent.append(k)
    new_lab[:] = [comp_to_new[int(c)] for c in comp]
    return new_lab, ids, parent


def node_units(
    mesh: Mesh,
    graph: RoutingGraph,
    seed_nodes: ArrayLike,
    *,
    water: ArrayLike | None = None,
    ids: Sequence[FeatureId] | None = None,
    namespace: str = "unit",
) -> NodeUnits:
    """Node-set units of ``mesh`` from ``seed_nodes`` (mesh node indices, distinct, on
    land): each land node goes to the seed cheapest to reach over the routing graph's
    mesh-edge arcs (``features.units.unit_labels``), each water body (``water``: ``(N,)``
    booleans) is a unit with ``water = 1``, and a unit in several pieces is several units
    (module docstring)."""
    seeds = np.asarray(seed_nodes, dtype=np.intp).reshape(-1)
    if len(seeds) == 0:
        raise ValueError("need at least one seed")
    if len(np.unique(seeds)) != len(seeds):
        raise ValueError("seed nodes must be distinct")
    if graph.n_mesh_nodes != mesh.n_nodes:
        raise ValueError("the routing graph is not of this mesh")
    wet = (
        np.zeros(mesh.n_nodes, dtype=bool)
        if water is None
        else np.asarray(water, dtype=bool).reshape(-1)
    )
    if wet.shape != (mesh.n_nodes,):
        raise ValueError(f"water must have one value per node ({mesh.n_nodes})")
    if wet[seeds].any():
        raise ValueError(f"seeds {np.flatnonzero(wet[seeds]).tolist()[:5]} lie on water")
    unit_ids = (
        [feature_id(namespace, str(k)) for k in range(len(seeds))]
        if ids is None
        else [parse_id(i) for i in ids]
    )
    if len(unit_ids) != len(seeds) or len(set(unit_ids)) != len(unit_ids):
        raise ValueError("need one distinct id per seed")
    lab, n_water = unit_labels(mesh, graph, seeds, wet)
    names = unit_ids + [feature_id(namespace, f"water{k}") for k in range(n_water)]
    new_lab, new_ids, parent = _split_pieces(mesh, lab, names, seeds)
    props = {u: {"water": 1.0} for u, k in zip(new_ids, parent, strict=True) if k >= len(seeds)}
    return NodeUnits(mesh, new_lab, tuple(new_ids), props)


@dataclass(frozen=True)
class SeedSpacing:
    """The local seed spacing of :func:`weighted_farthest_seeds` (metres):
    ``s(ρ) = s_max - (s_max - s_min) q``, ``q = clip(log(ρ/ρ_lo) / log(ρ_hi/ρ_lo), 0, 1)``
    with ``ρ`` the population density (persons/km²). Defaults: ``docs/global.md`` §4.5
    (150-250 km between neighbouring seeds); ``ρ_lo``, ``ρ_hi`` are 【仮置】 placeholders
    (sparse herders and hunters below 1/km², dense farmland above 30/km²).

    ``stop``: the farthest-point selection stops when no candidate is ``stop * s`` from
    every seed. A seed's nearest neighbour then lies between ``stop * s`` and about twice
    that; 【仮置】 0.85 makes the median nearest-seed distance about ``s`` on the 1 CE
    globe (measured: 1.0 gives a median of 1.17 s and 1,619 land units, 0.85 gives
    about 1.0 s; a property of the farthest-point rule, not fitted to any outcome)."""

    s_min: float = 150_000.0
    s_max: float = 250_000.0
    rho_lo: float = 1.0
    rho_hi: float = 30.0
    stop: float = 0.85

    def __post_init__(self) -> None:
        if not 0 < self.s_min <= self.s_max:
            raise ValueError("need 0 < s_min <= s_max")
        if not 0 < self.rho_lo < self.rho_hi:
            raise ValueError("need 0 < rho_lo < rho_hi")
        if not self.stop > 0:
            raise ValueError("need stop > 0")

    def of(self, density: ArrayLike) -> NDArray[np.float64]:
        rho = np.maximum(np.asarray(density, dtype=np.float64), 1e-12)
        q = np.clip(np.log(rho / self.rho_lo) / np.log(self.rho_hi / self.rho_lo), 0.0, 1.0)
        out: NDArray[np.float64] = self.s_max - (self.s_max - self.s_min) * q
        return out


def weighted_farthest_seeds(
    mesh: Mesh,
    candidates: ArrayLike,
    density: ArrayLike,
    *,
    priority: ArrayLike = (),
    spacing: SeedSpacing | None = None,
) -> NDArray[np.intp]:
    """Seed nodes (``docs/global.md`` §4.5): first the ``priority`` nodes (e.g. the
    cities', in their order) each kept if no kept seed lies closer than the mean of the
    two local spacings (times ``spacing.stop``); then, repeatedly, the candidate node
    farthest from every seed relative to its own spacing (``d_i / (stop s_i)``,
    great-circle ``d`` on a sphere; ties: the lowest node) while that ratio is at least 1.
    ``candidates``: ``(N,)`` booleans (e.g. land); ``density``: ``(N,)`` persons/km² for
    :class:`SeedSpacing`. Deterministic. Returns the seed nodes in the order chosen."""
    sp = spacing or SeedSpacing()
    n = mesh.n_nodes
    cand = np.asarray(candidates, dtype=bool).reshape(-1)
    if cand.shape != (n,):
        raise ValueError(f"candidates must have one value per node ({n})")
    s = sp.stop * sp.of(np.asarray(density, dtype=np.float64).reshape(-1))
    if s.shape != (n,):
        raise ValueError(f"density must have one value per node ({n})")
    pos = np.asarray(mesh.nodes, dtype=np.float64)  # unit vectors on a sphere
    radius = mesh.radius if mesh.is_sphere else 1.0

    def dist(i: int) -> NDArray[np.float64]:
        if mesh.is_sphere:  # great-circle distance from the chord of unit vectors
            chord = np.linalg.norm(pos - pos[i], axis=1)
            out: NDArray[np.float64] = 2.0 * radius * np.arcsin(np.clip(chord / 2.0, 0.0, 1.0))
            return out
        return np.asarray(np.linalg.norm(pos - pos[i], axis=1), dtype=np.float64)

    d = np.full(n, np.inf)
    kept: list[int] = []
    for i in np.asarray(priority, dtype=np.intp).reshape(-1).tolist():
        if not cand[i] or i in kept:
            continue
        di = dist(i)
        if kept:
            kk = np.asarray(kept)
            if bool((di[kk] < 0.5 * (s[i] + s[kk])).any()):
                continue
        kept.append(i)
        d = np.minimum(d, di)
    score = np.where(cand, d / s, -np.inf)
    while True:
        i = int(np.argmax(score))
        if not score[i] >= 1.0:
            break
        kept.append(i)
        d = np.minimum(d, dist(i))
        score = np.where(cand, d / s, -np.inf)
    return np.asarray(kept, dtype=np.intp)
