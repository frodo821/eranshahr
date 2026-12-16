"""Point sites on the sphere (G4): cities of the global run.

A node of the 100 km global mesh is far larger than a city's extent (radius 0.5-2.5 km,
``docs/p6-borders.md`` §7), so the global run does not cut city polygons onto the mesh
(the regional rule): a site lies at the **node whose cell contains it** (the nearest
node; the centre rule of ``docs/global.md`` §3.2), its whole extent in that node.

:class:`SiteLayer` holds ids, lon/lat points and numeric properties (``population``,
optional ``founded`` and ``abandoned`` years). It satisfies the parts of the feature-layer
protocol the production system reads (``ids``, ``geometry``, ``properties``) and adds
:meth:`SiteLayer.node_shares` and :meth:`SiteLayer.nodes`, which the production system
uses instead of cutting the extents when a layer has them.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np
import shapely
from numpy.typing import ArrayLike, NDArray
from scipy.spatial import cKDTree

from eranshahr.features.ids import FeatureId, feature_id
from eranshahr.space.sphere import lonlat_to_unit

__all__ = ["SiteLayer"]


@dataclass(frozen=True, eq=False)
class SiteLayer:
    """Point sites (module docstring): ``lonlat`` ``(C, 2)`` degrees, aligned with
    ``ids`` (sorted on construction), ``props`` per id."""

    ids: tuple[FeatureId, ...]
    lonlat: NDArray[np.float64]
    props: Mapping[FeatureId, Mapping[str, float]] = field(default_factory=dict)
    names: Mapping[FeatureId, str] = field(default_factory=dict)

    kind = "sites"

    @classmethod
    def of(
        cls,
        keys: Sequence[str],
        lonlat: ArrayLike,
        properties: Sequence[Mapping[str, float]],
        *,
        names: Sequence[str] | None = None,
        prefix: str = "city",
    ) -> SiteLayer:
        """Sites ``<prefix>:<key>`` at ``lonlat`` with ``properties`` (aligned)."""
        pts = np.asarray(lonlat, dtype=np.float64).reshape(-1, 2)
        if not len(keys) == len(pts) == len(properties):
            raise ValueError("keys, points and properties must be aligned")
        ids = [feature_id(prefix, str(k)) for k in keys]
        if len(set(ids)) != len(ids):
            raise ValueError("site keys must be distinct")
        order = sorted(range(len(ids)), key=lambda i: ids[i])
        nm = names or [""] * len(ids)
        return cls(
            tuple(ids[i] for i in order),
            pts[order],
            MappingProxyType({ids[i]: MappingProxyType(dict(properties[i])) for i in order}),
            MappingProxyType({ids[i]: nm[i] for i in order}),
        )

    def geometry(self, fid: FeatureId) -> Any:
        """The site as a shapely ``Point`` in lon/lat degrees (not a planar geometry)."""
        k = self.ids.index(fid)
        return shapely.Point(*self.lonlat[k])

    def properties(self, fid: FeatureId) -> Mapping[str, float]:
        return self.props.get(fid, MappingProxyType({}))

    def nodes(self, mesh: Any) -> NDArray[np.intp]:
        """The node of each site (nearest node of a global sphere mesh)."""
        if not getattr(mesh, "is_sphere", False):
            raise ValueError("sites are placed on sphere meshes only")
        if not len(self.ids):
            return np.zeros(0, np.intp)
        _, k = cKDTree(mesh.nodes).query(lonlat_to_unit(self.lonlat))
        return np.asarray(k, dtype=np.intp)

    def node_shares(self, mesh: Any) -> NDArray[np.float64]:
        """``(C, N)``: each site's extent by node (1 at its node)."""
        out = np.zeros((len(self.ids), mesh.n_nodes))
        out[np.arange(len(self.ids)), self.nodes(mesh)] = 1.0
        return out
