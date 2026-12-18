"""A terrain cost model: the movement cost field of the base routing graph.

Cost unit: **metres of walking on flat, dry, low land** ("metre-equivalents"; 1 cost per
metre there), so a route's cost reads as an equivalent distance. The field (cost per
metre, :data:`~eranshahr.layers.names.MOVEMENT_COST`) at a mesh node is

    c = f_land * c_land + (1 - f_land) * c_water(d)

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
deserts an aridity term (water and fodder must be carried).

Open water (sea, lakes) costs by its depth ``d`` (:data:`~eranshahr.layers.names.WATER_DEPTH`,
the mean depth of the node's water part)::

    c_water(d) = c_shallow                                        d <  d_draft
               = c_sea + (c_shoal - c_sea)
                 * clip((d_open - d) / (d_open - d_draft), 0, 1)  d >= d_draft

Deep water (``d >= d_open``, 10 m) is open sailing, ``c_sea`` = 0.25 per metre (sailing
is cheaper than walking per metre, as in Diocletian's Price Edict sea freight is far
cheaper than land; ports are not modelled separately); between the boats' draft
(``d_draft`` 1 m) and ``d_open`` the cost rises linearly to ``c_shoal`` = 0.5 (shoals,
channels to be sounded, tides); below the draft no boat floats: ``c_shallow`` = 3.0,
wading through mud flats, reed marsh and salt pans, dearer than any dry plain. Without
a ``water_depth`` layer all water costs ``c_sea``. Water bodies are separate in the
graph only by the land between them: a route from the Gulf to the Caspian pays for
the land in between (long arcs integrate the cost field along their chords). All
constants are fields of :class:`TerrainCost` (scenario parameters). Rivers, roads and
walls change the graph through effects, not this field.

P7 (``docs/p7-land.md``; both off by default, the values above unchanged):
``sea_passable=False`` makes every node cost its land cost ``c_land`` (the water part of
a coastal node is not walked; the sea is crossed only by the crossing arcs of
:class:`~eranshahr.sealevel.runtime.SeaCrossings`, which also removes the arcs that touch
water nodes or join two land components). ``ice_penalty`` ``a_ice`` multiplies the land
cost by ``1 + a_ice * ice`` with ``ice`` the ``ice_fraction`` layer (when present):
moving over an ice sheet is possible but dear (``docs/p7-design.md`` §3.4, ``c_ice`` = 10
times dry flat land, 【仮置】).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from eranshahr.layers.layerset import LayerSet
from eranshahr.layers.names import ELEVATION, LAND_FRACTION, PRECIPITATION, WATER_DEPTH
from eranshahr.mesh.fields import MeshField
from eranshahr.mesh.spec import Mesh

ICE_FRACTION = "ice_fraction"
"""The ice layer read when ``ice_penalty > 0`` (``eranshahr.sealevel.runtime.ICE_FRACTION``)."""

__all__ = ["TerrainCost", "node_slopes"]


def node_slopes(elevation: MeshField) -> NDArray[np.float64]:
    """Per node: the area-weighted mean over its triangles of ``|∇z|`` (m/m)."""
    mesh = elevation.mesh
    grad = elevation.gradient()
    g = np.linalg.norm(grad, axis=1) if mesh.is_sphere else np.hypot(*grad.T)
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
    """``c_sea`` (cost per metre on deep open water)."""
    water_draft: float = 1.0
    """``d_draft`` (m): shallowest water boats cross."""
    open_depth: float = 10.0
    """``d_open`` (m): water this deep is open sailing."""
    shoal_cost: float = 0.5
    """``c_shoal``: cost per metre on water just deep enough for boats."""
    shallow_cost: float = 3.0
    """``c_shallow``: cost per metre on water too shallow for boats (wading)."""
    sea_passable: bool = True
    """``False`` (P7): nodes cost their land cost only (module docstring)."""
    ice_penalty: float = 0.0
    """``a_ice`` (P7): extra land cost at full ice cover (0: none)."""

    def __post_init__(self) -> None:
        for name in (
            "slope_exponent",
            "altitude_penalty",
            "arid_penalty",
            "arid_threshold",
            "ice_penalty",
        ):
            v = getattr(self, name)
            if not (math.isfinite(v) and v >= 0):
                raise ValueError(f"{name} must be finite and >= 0, got {v}")
        for name in ("sea_cost", "shoal_cost", "shallow_cost", "open_depth"):
            v = getattr(self, name)
            if not (math.isfinite(v) and v > 0):
                raise ValueError(f"{name} must be positive, got {v}")
        if not (math.isfinite(self.water_draft) and 0 <= self.water_draft < self.open_depth):
            raise ValueError("need 0 <= water_draft < open_depth")

    def water_cost(self, depth: NDArray[np.float64]) -> NDArray[np.float64]:
        """``c_water(d)`` per metre of water ``depth`` metres deep (module docstring)."""
        d = np.asarray(depth, dtype=np.float64)
        span = self.open_depth - self.water_draft
        shoal = self.sea_cost + (self.shoal_cost - self.sea_cost) * np.clip(
            (self.open_depth - d) / span, 0.0, 1.0
        )
        out: NDArray[np.float64] = np.where(d < self.water_draft, self.shallow_cost, shoal)
        return out

    def values(
        self,
        mesh: Mesh,
        *,
        elevation: NDArray[np.float64] | None = None,
        land_fraction: NDArray[np.float64] | None = None,
        precipitation: NDArray[np.float64] | None = None,
        water_depth: NDArray[np.float64] | None = None,
        ice_fraction: NDArray[np.float64] | None = None,
    ) -> NDArray[np.float64]:
        """The cost per metre at the nodes from nodal values (each optional: a missing
        elevation means flat low land, a missing land fraction all land, a missing
        precipitation no aridity, a missing water depth deep water, a missing ice
        fraction no ice)."""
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
        if ice_fraction is not None and self.ice_penalty > 0:
            ice = np.clip(np.nan_to_num(np.asarray(ice_fraction, dtype=np.float64)), 0.0, 1.0)
            c_land *= 1.0 + self.ice_penalty * ice
        if land_fraction is None or not self.sea_passable:
            return c_land
        f = np.clip(np.asarray(land_fraction, dtype=np.float64), 0.0, 1.0)
        c_water = (
            np.full(n, self.sea_cost)
            if water_depth is None
            else self.water_cost(np.asarray(water_depth, dtype=np.float64))
        )
        out: NDArray[np.float64] = f * c_land + (1.0 - f) * c_water
        return out

    def field(self, mesh: Mesh, layers: LayerSet, t: float) -> MeshField:
        """The cost field from the standard layers present in ``layers`` at time ``t``
        (elevation, land fraction, precipitation, water depth; each optional)."""

        def nodal(name: str) -> NDArray[np.float64] | None:
            if name not in layers:
                return None
            return np.asarray(layers[name].values(t, mesh.sample_points), dtype=np.float64)

        return MeshField(
            mesh,
            self.values(
                mesh,
                elevation=nodal(ELEVATION.name),
                land_fraction=nodal(LAND_FRACTION.name),
                precipitation=nodal(PRECIPITATION.name),
                water_depth=nodal(WATER_DEPTH.name),
                ice_fraction=nodal(ICE_FRACTION) if self.ice_penalty > 0 else None,
            ),
        )
