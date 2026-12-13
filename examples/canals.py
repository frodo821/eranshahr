"""Canals: a network-like feature kind (``"canal"``) and an effect (``"canals"``) that adds
cheap water transport to routing and irrigates the land along the canals.

Written against eranshahr's public API only, as a third-party package would be. Such a
package (say ``eranshahr-canals`` with this file as ``eranshahr_canals/__init__.py``)
ships both plugins through entry points in its ``pyproject.toml``::

    [project.entry-points."eranshahr.features"]
    canal = "eranshahr_canals:canal_kind"

    [project.entry-points."eranshahr.effects"]
    canals = "eranshahr_canals:CanalEffect"

and the core then finds them by name (``feature_kind("canal")``,
``apply_routing_effects(["roads", "canals", "walls"], ...)``, ``apply_effects(["canals"],
ctx)``). :data:`ENTRY_POINTS` is the same table for this repository's ``examples``
package.

Model
-----
A :class:`CanalLayer` (kind ``"canal"``) is a planar network of canal edges. It *wraps*
a core :class:`~eranshahr.features.network.NetworkLayer` (planarity, crossing nodes,
stable piece ids and ``origin``/``pieces`` all come from the core) and re-exposes its
edits so they return canal layers. Edge properties:

- ``cost_factor`` (required by the routing hook): cost per metre of travel by boat, in
  the units of the routing cost field;
- ``irrigation_reach`` (metres) and ``yield_factor``: the strip on either side of the
  canal that it irrigates, and the factor applied to the yield layer there. Absent: the
  effect's defaults.

:class:`CanalEffect`:

- ``routing``: ``graph.with_network(network, label="canals", access="nodes")``: every
  canal vertex (polygonised at the layer's ``tol``) becomes a graph node and consecutive
  vertices are joined by two arcs (one per direction; a canal edge with the ``one_way``
  property gets only the arc from its start to its end) labelled ``"canals"`` weighing
  ``length * cost_factor``. Unlike roads, boats board only at *landings*: the canal
  network's nodes (ends, junctions, and any node added with
  :meth:`CanalLayer.add_node`), each joined to its nearest mesh node both ways by arcs
  labelled ``"canals.access"`` (``max(distance, 1e-9 * L) * node_cost``, ``L`` the
  mesh's median edge length);
- ``overrides``: one override ``"irrigation"`` of the crop yield layer
  (``eranshahr.layers.names.CROP_YIELD``, ``"crop_yield"``), true within
  ``irrigation_reach`` of a canal, multiplying the yield by the largest ``yield_factor``
  of the canals reaching the point (overlapping strips do not compound).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any, Final

import numpy as np
import shapely
from numpy.typing import ArrayLike, NDArray

from eranshahr import plugins
from eranshahr.features.base import (
    Effect,
    EffectContext,
    FeatureKind,
    Properties,
)
from eranshahr.features.ids import FeatureId
from eranshahr.features.network import NetworkEdge, NetworkLayer
from eranshahr.layers.base import Points
from eranshahr.layers.names import CROP_YIELD
from eranshahr.layers.override import Override
from eranshahr.space.routing import RoutingGraph

__all__ = [
    "CANAL",
    "ENTRY_POINTS",
    "IRRIGATION_REACH",
    "YIELD_FACTOR",
    "CanalEffect",
    "CanalLayer",
    "canal_kind",
]

CANAL: Final = "canal"
"""The feature kind's name (``CanalLayer.kind``)."""

IRRIGATION_REACH: Final = "irrigation_reach"
"""Canal property (metres >= 0): width of the irrigated strip on either side."""
YIELD_FACTOR: Final = "yield_factor"
"""Canal property (>= 0): factor applied to the yield layer within the strip."""

ENTRY_POINTS: Final[Mapping[str, Mapping[str, str]]] = MappingProxyType(
    {
        plugins.FEATURES: MappingProxyType({CANAL: "examples.canals:canal_kind"}),
        plugins.EFFECTS: MappingProxyType({"canals": "examples.canals:CanalEffect"}),
    }
)
"""Entry points of this module, ``{group: {name: "module:attribute"}}``."""


class CanalLayer:
    """An immutable canal network: a :class:`NetworkLayer` reporting kind ``"canal"``.

    Construct it like a ``NetworkLayer`` (same arguments, same errors), or wrap one with
    :meth:`of`. Queries delegate to :attr:`network`; the edits below return canal layers.
    """

    kind: Final = CANAL

    def __init__(
        self,
        nodes: Mapping[FeatureId, ArrayLike] | None = None,
        edges: Mapping[FeatureId, NetworkEdge] | None = None,
        *,
        tol: float,
        properties: Mapping[FeatureId, Properties] | None = None,
        origins: Mapping[FeatureId, FeatureId] | None = None,
    ) -> None:
        self._network = NetworkLayer(nodes, edges, tol=tol, properties=properties, origins=origins)

    @classmethod
    def of(cls, network: NetworkLayer) -> CanalLayer:
        """A canal layer over an existing (already validated) network."""
        layer = cls.__new__(cls)
        layer._network = network
        return layer

    def __repr__(self) -> str:
        return f"CanalLayer({self._network!r})"

    @property
    def network(self) -> NetworkLayer:
        """The underlying network (nodes, edges, ``origin``/``pieces``, lengths)."""
        return self._network

    # -- FeatureLayer protocol ----------------------------------------------------------

    @property
    def ids(self) -> tuple[FeatureId, ...]:
        return self._network.ids

    def geometry(self, fid: FeatureId) -> Any:
        return self._network.geometry(fid)

    def properties(self, fid: FeatureId) -> Properties:
        return self._network.properties(fid)

    @property
    def tol(self) -> float:
        return self._network.tol

    # -- edits --------------------------------------------------------------------------

    def add_node(self, nid: FeatureId, xy: ArrayLike) -> CanalLayer:
        """Add a node, e.g. a landing on an existing canal (which is split there)."""
        return CanalLayer.of(self._network.add_node(nid, xy))

    def add_edge(
        self,
        eid: FeatureId,
        start: FeatureId,
        end: FeatureId,
        via: ArrayLike = (),
        properties: Properties | None = None,
    ) -> CanalLayer:
        return CanalLayer.of(self._network.add_edge(eid, start, end, via, properties))

    def remove_edge(self, fid: FeatureId) -> CanalLayer:
        return CanalLayer.of(self._network.remove_edge(fid))

    def with_properties(self, fid: FeatureId, properties: Properties) -> CanalLayer:
        return CanalLayer.of(self._network.with_properties(fid, properties))


def canal_kind() -> FeatureKind:
    """Plugin factory of the ``"canal"`` feature kind (group ``eranshahr.features``)."""
    return FeatureKind(CANAL, CanalLayer, "canal networks: water transport and irrigation")


class CanalEffect(Effect):
    """Canals as cheap transport (``routing``) and as irrigation (``overrides``).

    ``layer``: the :class:`CanalLayer` in ``ctx.features`` (a bare ``NetworkLayer`` is
    accepted too); ``yield_layer``: the layer in ``ctx.layers`` that irrigation raises.
    ``irrigation_reach`` and ``yield_factor`` are the defaults for canals without the
    property. Registered as the effect ``"canals"``. It declares ``before=("rivers",)``
    (soft): the built-in ``"rivers"`` effect charges the crossing costs of every arc
    present when it runs, so canal arcs (and their landings) crossing a river pay them.
    Walls run after canals by default (:data:`examples.walls.CUT_AFTER`; a water gate is
    ``gate_labels=("canals",)``).
    """

    name = "canals"
    before: tuple[str, ...] = ("rivers",)

    def __init__(
        self,
        layer: str = "canals",
        *,
        yield_layer: str = CROP_YIELD.name,
        irrigation_reach: float = 2_000.0,
        yield_factor: float = 1.5,
    ) -> None:
        if not (math.isfinite(irrigation_reach) and irrigation_reach >= 0):
            raise ValueError(f"irrigation_reach must be finite and >= 0, got {irrigation_reach}")
        if not (math.isfinite(yield_factor) and yield_factor >= 0):
            raise ValueError(f"yield_factor must be finite and >= 0, got {yield_factor}")
        self.layer = layer
        self.feature_inputs = (layer,)
        self.yield_layer = yield_layer
        self.irrigation_reach = float(irrigation_reach)
        self.yield_factor = float(yield_factor)

    # -- routing --------------------------------------------------------------------------

    def routing(self, graph: RoutingGraph, ctx: EffectContext) -> RoutingGraph:
        """``KeyError`` if the layer is missing, ``TypeError`` if it is not a canal
        network, ``ValueError`` if a canal lacks a positive ``cost_factor``."""
        network = self._network(ctx)
        if not network.nodes:
            return graph
        return graph.with_network(network, label=self.name, access="nodes")

    # -- irrigation -----------------------------------------------------------------------

    def overrides(self, ctx: EffectContext) -> Mapping[str, Sequence[Override]]:
        strips = self.irrigated(ctx)
        if not strips:
            return {}
        polys = [poly for poly, _ in strips]
        factors = np.array([f for _, f in strips], dtype=np.float64)
        for poly in polys:
            shapely.prepare(poly)
        union = shapely.union_all(polys)
        shapely.prepare(union)

        def where(_t: float, points: Points) -> Any:
            pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
            return shapely.intersects_xy(union, pts[:, 0], pts[:, 1])

        def fn(_t: float, points: Points, values: NDArray[np.float64]) -> Any:
            pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
            best = np.full(len(pts), -np.inf)
            for poly, f in zip(polys, factors, strict=True):
                inside = shapely.intersects_xy(poly, pts[:, 0], pts[:, 1])
                best = np.where(inside, np.maximum(best, f), best)
            return np.where(np.isfinite(best), values * best, values)

        detail = f"{len(polys)} canal strip(s), factors {sorted(set(factors.tolist()))}"
        return {self.yield_layer: [Override("irrigation", fn, where=where, detail=detail)]}

    def irrigated(self, ctx: EffectContext) -> list[tuple[Any, float]]:
        """``(strip polygon, yield factor)`` per canal edge with a positive reach, in id
        order."""
        network = self._network(ctx)
        out: list[tuple[Any, float]] = []
        for fid in network.ids:
            props = network.properties(fid)
            reach = props.get(IRRIGATION_REACH, self.irrigation_reach)
            if reach > 0:
                strip = shapely.buffer(network.geometry(fid), reach)
                out.append((strip, props.get(YIELD_FACTOR, self.yield_factor)))
        return out

    def _network(self, ctx: EffectContext) -> NetworkLayer:
        layer = ctx.features[self.layer]
        if isinstance(layer, CanalLayer):
            return layer.network
        if isinstance(layer, NetworkLayer):
            return layer
        raise TypeError(
            f"feature layer {self.layer!r} is a {type(layer).__name__}, not a canal network"
        )
