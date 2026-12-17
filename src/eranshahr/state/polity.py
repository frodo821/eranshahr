"""Polities as faces of a partition layer, seen from the mesh.

Polity attributes are the partition faces' properties (floats; P4 borders are fixed):

=====================  ============================================================  =======
property               meaning                                                       default
=====================  ============================================================  =======
``tech``               technology level, multiplies crop yields                       1.0
``tax_rate``           share of the state's grain the polity commands (taxes, levies)  0.0
``trade_tax_rate``     share of its cities' trade volume taken as tolls and dues      0.0
``mobilization``       largest share of the population under arms                     0.0
``soldier_cost``       grain (kg/yr) a soldier costs beyond his food (horse, kit)     1500
``military_quality``   multiplies soldiers into military strength                     1.0
=====================  ============================================================  =======

:class:`Membership` gives every node's share in each face (exact: the cut-integration
weights ``∫_face φ_i`` divided by the node's lumped mass ``∫ φ_i``), so polity totals of
a nodal quantity add up to the domain total exactly and a node on a border is split.
:func:`frontier_distance` measures the distance to the border two polities share (for
war hooks).
"""

from __future__ import annotations

import math
import weakref
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cached_property
from types import MappingProxyType
from typing import Any, Final, Protocol

import numpy as np
import scipy.sparse
import shapely
from numpy.typing import ArrayLike, NDArray

from eranshahr.features.base import FeatureLayer
from eranshahr.features.cut import cut_matrix, cut_matrix_on
from eranshahr.features.ids import FeatureId
from eranshahr.mesh.spec import Mesh

__all__ = [
    "POLITY_DEFAULTS",
    "Membership",
    "PolityMembership",
    "UnitShares",
    "War",
    "frontier_distance",
    "polity_property",
]

POLITY_DEFAULTS: Final = MappingProxyType(
    {
        "tech": 1.0,
        "tax_rate": 0.0,
        "trade_tax_rate": 0.0,
        "mobilization": 0.0,
        "soldier_cost": 1500.0,
        "military_quality": 1.0,
    }
)
"""Defaults of the polity properties (see the module docstring)."""


def polity_property(layer: FeatureLayer, fid: FeatureId, name: str) -> float:
    """The face property ``name`` or its default (``KeyError`` if it has none)."""
    props = layer.properties(fid)
    if name in props:
        return float(props[name])
    return float(POLITY_DEFAULTS[name])


@dataclass(frozen=True, eq=False)
class Membership:
    """Node shares of the faces of ``layer`` on ``mesh``: ``shares`` is ``(F, N)``
    sparse with ``shares[f, i] = ∫_{face f} φ_i / ∫ φ_i`` (columns sum to 1 inside the
    partition's domain); ``ids[f]`` is the face id."""

    layer: FeatureLayer
    mesh: Mesh

    @cached_property
    def ids(self) -> tuple[FeatureId, ...]:
        return tuple(self.layer.ids)

    @cached_property
    def weights(self) -> scipy.sparse.csr_matrix:
        """``(F, N)``: ``∫_face φ_i`` (m²)."""
        return cut_matrix(self.mesh, [self.layer.geometry(f) for f in self.ids])

    @cached_property
    def shares(self) -> scipy.sparse.csr_matrix:
        from eranshahr.mesh.assembly import lumped_mass_vector

        mass = np.asarray(lumped_mass_vector(self.mesh), dtype=np.float64)
        inv = scipy.sparse.diags(1.0 / np.maximum(mass, 1e-300))
        out: scipy.sparse.csr_matrix = scipy.sparse.csr_matrix(self.weights @ inv)
        return out

    @cached_property
    def main(self) -> NDArray[np.intp]:
        """Per node, the index (into ``ids``) of the face holding the largest share
        (ties: the first face), or ``-1`` outside every face."""
        dense = self.shares.T.toarray() if len(self.ids) else np.zeros((self.mesh.n_nodes, 0))
        out = np.full(self.mesh.n_nodes, -1, dtype=np.intp)
        if dense.shape[1]:
            best = np.argmax(dense, axis=1)
            has = dense[np.arange(len(best)), best] > 0
            out[has] = best[has]
        out.setflags(write=False)
        return out

    def totals(self, values: ArrayLike) -> Mapping[FeatureId, float]:
        """Per face, the share-weighted sum of a nodal quantity (persons, kg/yr)."""
        v = np.asarray(values, dtype=np.float64)
        sums = self.shares @ v
        return MappingProxyType({f: float(x) for f, x in zip(self.ids, sums, strict=True)})

    def nodes_of(self, fid: FeatureId) -> NDArray[np.intp]:
        """Nodes whose largest share is in face ``fid``."""
        return np.flatnonzero(self.main == self.ids.index(fid)).astype(np.intp)

    def property(self, fid: FeatureId, name: str) -> float:
        """The property ``name`` of face ``fid`` (or its default)."""
        return polity_property(self.layer, fid, name)

    def node_property(self, name: str) -> NDArray[np.float64]:
        """The share-weighted face property ``name`` at every node (the default where a
        node is outside every face)."""
        vals = np.array([polity_property(self.layer, f, name) for f in self.ids])
        covered = np.asarray(self.shares.sum(axis=0)).reshape(-1)
        out: NDArray[np.float64] = self.shares.T @ vals + (1.0 - np.minimum(covered, 1.0)) * float(
            POLITY_DEFAULTS[name]
        )
        return out


class PolityMembership(Protocol):
    """What systems read of the polities on the mesh: :class:`Membership` (faces are
    polities) and ``state.borders.GroupedMembership`` (polities own units, P6) both
    provide it."""

    @property
    def mesh(self) -> Mesh: ...
    @property
    def ids(self) -> tuple[FeatureId, ...]: ...
    @property
    def shares(self) -> scipy.sparse.csr_matrix: ...
    @property
    def main(self) -> NDArray[np.intp]: ...
    def totals(self, values: ArrayLike) -> Mapping[FeatureId, float]: ...
    def nodes_of(self, fid: FeatureId) -> NDArray[np.intp]: ...
    def property(self, fid: FeatureId, name: str) -> float: ...
    def node_property(self, name: str) -> NDArray[np.float64]: ...


REFRESH_EVERY: Final = 64
"""Incremental updates of :class:`UnitShares` before the weights are cut afresh."""
REFRESH_TOL: Final = 1e-10
"""Relative drift of the weights' column sums (against the last full cut) that forces a
fresh cut."""

_incidence: weakref.WeakKeyDictionary[Mesh, scipy.sparse.csr_matrix] = weakref.WeakKeyDictionary()


def _node_triangles(mesh: Mesh) -> scipy.sparse.csr_matrix:
    """``(N, T)`` node-triangle incidence (cached per mesh)."""
    hit = _incidence.get(mesh)
    if hit is None:
        tris = np.asarray(mesh.triangles)
        t = np.repeat(np.arange(len(tris)), 3)
        hit = scipy.sparse.csr_matrix(
            (np.ones(len(t), dtype=np.int8), (tris.ravel(), t)),
            shape=(mesh.n_nodes, len(tris)),
        )
        _incidence[mesh] = hit
    return hit


@dataclass(frozen=True, eq=False)
class UnitShares:
    """Node shares of the faces of a partition (P6: the administrative units), kept up to
    date incrementally as the partition's geometry changes.

    ``weights[f, i] = ∫_{face f} φ_i`` (m², :func:`~eranshahr.features.cut.cut_matrix`),
    ``shares = weights / mass`` (exactly as :class:`Membership`, so a full
    :class:`UnitShares` and a :class:`Membership` of the same layer agree bit for bit).
    :meth:`updated` re-cuts only what a geometry edit can have changed: faces whose
    polygon is the same object as before keep their row; a changed face's row is
    recomputed at the nodes of the triangles touching the region between its old and new
    polygons (every triangle of those nodes is clipped afresh, so those entries equal a
    full cut up to the summation order); new faces are cut in full. After
    :data:`REFRESH_EVERY` increments, or when the column sums drift from those of the last
    full cut by more than :data:`REFRESH_TOL` (relative), everything is cut afresh."""

    layer: Any
    mesh: Mesh
    weights: scipy.sparse.csr_matrix
    increments: int = 0
    reference: NDArray[np.float64] = field(repr=False, default_factory=lambda: np.zeros(0))
    """Column sums of the last full cut (for the drift check)."""

    @classmethod
    def of(cls, layer: Any, mesh: Mesh) -> UnitShares:
        """A full cut of every face of ``layer`` (a ``PartitionLayer``). A layer that
        gives its own node shares (``node_shares(mesh) -> (weights, shares)``: the
        node-set units of ``features.node_units``, G5) is not cut: its weights and shares
        are taken as they are."""
        own = getattr(layer, "node_shares", None)
        if own is not None:
            weights, shares = own(mesh)
            ref = np.asarray(weights.sum(axis=0)).reshape(-1)
            ref.setflags(write=False)
            out = cls(layer, mesh, weights, 0, ref)
            out.__dict__["shares"] = shares  # exactly 0/1, not weights / mass
            return out
        weights = cut_matrix(mesh, [layer.geometry(f) for f in layer.ids])
        ref = np.asarray(weights.sum(axis=0)).reshape(-1)
        ref.setflags(write=False)
        return cls(layer, mesh, weights, 0, ref)

    @property
    def ids(self) -> tuple[FeatureId, ...]:
        return tuple(self.layer.ids)

    @cached_property
    def shares(self) -> scipy.sparse.csr_matrix:
        """``(U, N)``: ``weights / mass`` (columns sum to 1 inside the partition)."""
        from eranshahr.mesh.assembly import lumped_mass_vector

        mass = np.asarray(lumped_mass_vector(self.mesh), dtype=np.float64)
        inv = scipy.sparse.diags(1.0 / np.maximum(mass, 1e-300))
        out: scipy.sparse.csr_matrix = scipy.sparse.csr_matrix(self.weights @ inv)
        return out

    def updated(self, layer: Any) -> UnitShares:
        """The shares of ``layer``, an edited version of :attr:`layer` on the same mesh
        (see the class docstring). ``layer is self.layer`` returns ``self``."""
        if layer is self.layer:
            return self
        if self.increments + 1 >= REFRESH_EVERY:
            return UnitShares.of(layer, self.mesh)
        old = self.layer
        index = {f: k for k, f in enumerate(old.ids)}
        w = self.weights.tocsr()
        rows: list[scipy.sparse.csr_matrix] = []
        for f in layer.ids:
            k = index.get(f)
            new_poly = layer.geometry(f)
            if k is None:
                rows.append(cut_matrix(self.mesh, [new_poly]))
                continue
            old_poly = old.geometry(f)
            if old_poly is new_poly:
                rows.append(w[k])
                continue
            row = self._recut(w[k], old_poly, new_poly)
            rows.append(row if row is not None else cut_matrix(self.mesh, [new_poly]))
        weights = (
            scipy.sparse.vstack(rows, format="csr")
            if rows
            else scipy.sparse.csr_matrix((0, self.mesh.n_nodes))
        )
        sums = np.asarray(weights.sum(axis=0)).reshape(-1)
        scale = max(float(np.max(np.abs(self.reference))) if len(self.reference) else 0.0, 1e-300)
        if len(self.reference) != len(sums) or (
            float(np.max(np.abs(sums - self.reference))) > REFRESH_TOL * scale
        ):
            return UnitShares.of(layer, self.mesh)
        return UnitShares(layer, self.mesh, weights, self.increments + 1, self.reference)

    def _recut(
        self, row: scipy.sparse.csr_matrix, old_poly: Any, new_poly: Any
    ) -> scipy.sparse.csr_matrix | None:
        """``row`` (the old face's weights) re-cut at the nodes the change can reach;
        ``None`` if the changed region cannot be found (the caller cuts in full)."""
        tree = self.mesh.triangle_tree
        try:
            strip = shapely.symmetric_difference(old_poly, new_poly)
            lines = shapely.symmetric_difference(old_poly.boundary, new_poly.boundary)
        except shapely.errors.GEOSException:
            return None
        touched = np.union1d(
            tree.query(strip, predicate="intersects"), tree.query(lines, predicate="intersects")
        ).astype(np.intp)
        if len(touched) == 0:
            return row
        tris = np.asarray(self.mesh.triangles)
        nodes = np.unique(tris[touched].ravel())
        ring = np.unique(_node_triangles(self.mesh)[nodes].indices).astype(np.intp)
        part = cut_matrix_on(self.mesh, [new_poly], ring).toarray()[0]
        dense = row.toarray()[0]
        dense[nodes] = part[nodes]
        out: scipy.sparse.csr_matrix = scipy.sparse.csr_matrix(dense.reshape(1, -1))
        return out


def frontier_distance(
    layer: Any, a: FeatureId, b: FeatureId, points: ArrayLike
) -> NDArray[np.float64]:
    """Distance (m) from each point to the border shared by faces ``a`` and ``b`` of a
    ``PartitionLayer`` (``inf`` if they share none)."""
    pts = np.asarray(points, dtype=np.float64)
    edges = layer.shared_edges(a, b)
    if not edges:
        return np.full(len(pts), math.inf)
    lines = shapely.multilinestrings([shapely.linestrings(layer.edge_polyline(e)) for e in edges])
    out: NDArray[np.float64] = shapely.distance(shapely.points(pts), lines)
    return out


@dataclass(frozen=True)
class War:
    """A war hook: from ``start`` to ``end`` (years, ``[start, end)``) the polities
    ``sides`` fight along their shared frontier. Nodes of either side within reach get
    a war pressure ``intensity * exp(-d / width)`` (``d``: distance to the frontier, m),
    which raises mortality and emigration (see the demography and migration systems).
    ``name`` labels the events. ``outcome`` (P6d, optional): who won, ``"a"`` (``sides[0]``),
    ``"b"`` (``sides[1]``) or ``"status_quo"``; the border model's treaty follows it when
    asked to (``BorderModelParams.outcomes``: the historical outcome, the model's units)."""

    name: str
    start: float
    end: float
    sides: tuple[FeatureId, FeatureId]
    intensity: float = 1.0
    width: float = 150_000.0
    outcome: str | None = None

    def __post_init__(self) -> None:
        if not self.start < self.end:
            raise ValueError(f"war {self.name!r}: start {self.start} is not before end {self.end}")
        if self.sides[0] == self.sides[1]:
            raise ValueError(f"war {self.name!r}: a polity cannot fight itself")
        if not (0 <= self.intensity <= 1 and self.width > 0):
            raise ValueError(f"war {self.name!r}: need 0 <= intensity <= 1 and width > 0")
        if self.outcome not in (None, "a", "b", "status_quo"):
            raise ValueError(f"war {self.name!r}: outcome must be 'a', 'b' or 'status_quo'")

    def active(self, t: float) -> bool:
        return self.start <= t < self.end
