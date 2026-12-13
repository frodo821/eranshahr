"""A terrain cost model: the movement cost field of the base routing graph.

Cost unit: **metres of walking on flat, dry, low land** ("metre-equivalents"; 1 cost per
metre there), so a route's cost reads as an equivalent distance. The field (cost per
metre, :data:`~eranshahr.layers.names.MOVEMENT_COST`) at a mesh node is

    c = f_land * c_land + (1 - f_land) * c_sea

    c_land = exp(k_s * |s|)                                     slope (Tobler 1993)
           * (1 + a_alt * max(0, z - z_alt) / 1000 m)            altitude
           * (1 + a_arid * clip((P_arid - P) / P_arid, 0, 1))    aridity

with ``f_land`` the land fraction, ``s`` the node's slope (area-weighted mean of the
gradient magnitude of the P1 elevation field over the triangles around it), ``z`` the
elevation, ``P`` the precipitation (mm/yr). ``k_s = 3.5`` is the exponent of Tobler's
hiking function (walking speed ``∝ exp(-3.5 |s + 0.05|)``; we drop the 0.05 downhill
offset because arcs use the mean cost of their ends in both directions, see
:meth:`~eranshahr.space.routing.RoutingGraph.from_mesh`). Mesh-scale slopes understate
local ruggedness, so high ground also pays an altitude term (snow, passes, thin air) and
deserts an aridity term (water and fodder must be carried). The sea costs ``c_sea``
(sailing is cheaper than walking per metre; ports and boats are not modelled
separately). All constants are fields of :class:`TerrainCost` (scenario parameters).
Rivers, roads and walls change the graph through effects, not this field.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from eranshahr.layers.layerset import LayerSet
from eranshahr.layers.names import ELEVATION, LAND_FRACTION, PRECIPITATION
from eranshahr.mesh.fields import MeshField
from eranshahr.mesh.spec import Mesh

__all__ = ["TerrainCost", "node_slopes"]


def node_slopes(elevation: MeshField) -> NDArray[np.float64]:
    """Per node: the area-weighted mean over its triangles of ``|∇z|`` (m/m)."""
    mesh = elevation.mesh
    g = np.hypot(*elevation.gradient().T)
    area = mesh.triangle_areas
    num = np.zeros(mesh.n_nodes)
    den = np.zeros(mesh.n_nodes)
    for k in range(3):
        np.add.at(num, mesh.triangles[:, k], g * area)
        np.add.at(den, mesh.triangles[:, k], area)
    out: NDArray[np.float64] = num / np.maximum(den, 1e-300)
    return out


@dataclass(frozen=True)
class TerrainCost:
    """Parameters of the terrain cost (see the module docstring)."""

    slope_exponent: float = 3.5
    altitude_start: float = 1000.0
    """``z_alt`` (m)."""
    altitude_penalty: float = 0.25
    """``a_alt``: extra cost per km above ``altitude_start``."""
    arid_threshold: float = 150.0
    """``P_arid`` (mm/yr)."""
    arid_penalty: float = 0.5
    """``a_arid``: extra cost at zero precipitation."""
    sea_cost: float = 0.25
    """``c_sea`` (cost per metre at sea)."""

    def __post_init__(self) -> None:
        for name in ("slope_exponent", "altitude_penalty", "arid_penalty", "arid_threshold"):
            v = getattr(self, name)
            if not (math.isfinite(v) and v >= 0):
                raise ValueError(f"{name} must be finite and >= 0, got {v}")
        if not (math.isfinite(self.sea_cost) and self.sea_cost > 0):
            raise ValueError(f"sea_cost must be positive, got {self.sea_cost}")

    def values(
        self,
        mesh: Mesh,
        *,
        elevation: NDArray[np.float64] | None = None,
        land_fraction: NDArray[np.float64] | None = None,
        precipitation: NDArray[np.float64] | None = None,
    ) -> NDArray[np.float64]:
        """The cost per metre at the nodes from nodal values (each optional: a missing
        elevation means flat low land, a missing land fraction all land, a missing
        precipitation no aridity)."""
        n = mesh.n_nodes
        c_land = np.ones(n)
        if elevation is not None:
            z = np.asarray(elevation, dtype=np.float64)
            s = node_slopes(MeshField(mesh, z))
            c_land *= np.exp(self.slope_exponent * s)
            c_land *= 1.0 + self.altitude_penalty * np.maximum(0.0, z - self.altitude_start) / 1e3
        if precipitation is not None and self.arid_threshold > 0:
            p = np.asarray(precipitation, dtype=np.float64)
            dry = np.clip((self.arid_threshold - p) / self.arid_threshold, 0.0, 1.0)
            c_land *= 1.0 + self.arid_penalty * dry
        if land_fraction is None:
            return c_land
        f = np.clip(np.asarray(land_fraction, dtype=np.float64), 0.0, 1.0)
        out: NDArray[np.float64] = f * c_land + (1.0 - f) * self.sea_cost
        return out

    def field(self, mesh: Mesh, layers: LayerSet, t: float) -> MeshField:
        """The cost field from the standard layers present in ``layers`` at time ``t``
        (elevation, land fraction, precipitation; each optional)."""

        def nodal(name: str) -> NDArray[np.float64] | None:
            if name not in layers:
                return None
            return np.asarray(layers[name].values(t, mesh.nodes), dtype=np.float64)

        return MeshField(
            mesh,
            self.values(
                mesh,
                elevation=nodal(ELEVATION.name),
                land_fraction=nodal(LAND_FRACTION.name),
                precipitation=nodal(PRECIPITATION.name),
            ),
        )
