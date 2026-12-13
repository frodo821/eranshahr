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
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property
from types import MappingProxyType
from typing import Any, Final

import numpy as np
import scipy.sparse
import shapely
from numpy.typing import ArrayLike, NDArray

from eranshahr.features.base import FeatureLayer
from eranshahr.features.cut import cut_matrix
from eranshahr.features.ids import FeatureId
from eranshahr.mesh.spec import Mesh

__all__ = [
    "POLITY_DEFAULTS",
    "Membership",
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

    def node_property(self, name: str) -> NDArray[np.float64]:
        """The share-weighted face property ``name`` at every node (the default where a
        node is outside every face)."""
        vals = np.array([polity_property(self.layer, f, name) for f in self.ids])
        covered = np.asarray(self.shares.sum(axis=0)).reshape(-1)
        out: NDArray[np.float64] = self.shares.T @ vals + (1.0 - np.minimum(covered, 1.0)) * float(
            POLITY_DEFAULTS[name]
        )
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
    ``name`` labels the events."""

    name: str
    start: float
    end: float
    sides: tuple[FeatureId, FeatureId]
    intensity: float = 1.0
    width: float = 150_000.0

    def __post_init__(self) -> None:
        if not self.start < self.end:
            raise ValueError(f"war {self.name!r}: start {self.start} is not before end {self.end}")
        if self.sides[0] == self.sides[1]:
            raise ValueError(f"war {self.name!r}: a polity cannot fight itself")
        if not (0 <= self.intensity <= 1 and self.width > 0):
            raise ValueError(f"war {self.name!r}: need 0 <= intensity <= 1 and width > 0")

    def active(self, t: float) -> bool:
        return self.start <= t < self.end
