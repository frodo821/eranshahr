"""The built-in ``irrigation`` effect: rivers make the cropland near them irrigable.

Gravity irrigation from a river reaches the flat land beside it. For every point at
distance ``d`` from the edge of the nearest river's band (distance to the centreline
minus half its width), the effect raises the irrigated fraction (layer
``irrigated_fraction``, :data:`~eranshahr.layers.names.IRRIGATED_FRACTION`) to at least::

    share * cropland_fraction * clip(1 - d / reach, 0, 1)

where the river is at least ``min_width`` wide there (smaller streams feed only local
works, which HYDE's irrigated fraction already counts) and the ground is no more than
``max_rise`` above the river (elevation at the point minus elevation at the nearest
centreline point; canals cannot lift water). Elsewhere the layer is unchanged, so the
result is ``max(HYDE, river potential)``. Constants are constructor arguments. The
effect reads the feature layer ``layer`` (a :class:`~eranshahr.features.river.RiverLayer`)
and, from the layers before effects, ``cropland_fraction`` and ``elevation``; without
rivers or cropland it does nothing.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from eranshahr.features.base import Effect, EffectContext
from eranshahr.layers.base import Points, Values
from eranshahr.layers.names import CROPLAND_FRACTION, ELEVATION, IRRIGATED_FRACTION
from eranshahr.layers.override import Override

__all__ = ["IrrigationEffect"]


class IrrigationEffect(Effect):
    """See the module docstring. Built-in effect name ``"irrigation"``."""

    name = "irrigation"

    def __init__(
        self,
        layer: str = "rivers",
        *,
        reach: float = 20_000.0,
        min_width: float = 50.0,
        max_rise: float = 30.0,
        share: float = 0.8,
    ) -> None:
        if not (reach > 0 and min_width >= 0 and max_rise >= 0 and 0 <= share <= 1):
            raise ValueError("need reach > 0, min_width >= 0, max_rise >= 0, 0 <= share <= 1")
        self.layer = layer
        self.feature_inputs = (layer,)
        self.reach = float(reach)
        self.min_width = float(min_width)
        self.max_rise = float(max_rise)
        self.share = float(share)

    def potential(
        self, rivers: Any, points: Points, elevation: Any, t: float
    ) -> NDArray[np.float64]:
        """``clip(1 - d / reach, 0, 1)`` where the river is wide enough and the rise
        small enough, else 0, at ``points``."""
        pos = rivers.nearest(points)
        width = rivers.width_at(points)
        d = np.maximum(0.0, np.asarray(pos.distance) - 0.5 * width)
        g = np.clip(1.0 - d / self.reach, 0.0, 1.0) * (width >= self.min_width)
        if elevation is not None:
            z = np.asarray(elevation.values(t, points), dtype=np.float64)
            zr = np.asarray(elevation.values(t, np.asarray(pos.xy)), dtype=np.float64)
            rise = np.where(np.isfinite(z) & np.isfinite(zr), z - zr, 0.0)
            g = g * (rise <= self.max_rise)
        out: NDArray[np.float64] = g
        return out

    def overrides(self, ctx: EffectContext) -> Mapping[str, Sequence[Override]]:
        rivers = ctx.features.get(self.layer)
        if rivers is None or not rivers.ids or CROPLAND_FRACTION.name not in ctx.layers:
            return {}
        if IRRIGATED_FRACTION.name not in ctx.layers:
            return {}
        cropland = ctx.layers[CROPLAND_FRACTION.name]
        elevation = ctx.layers.get(ELEVATION.name)
        static_t = ctx.t
        nodes = ctx.mesh.sample_points
        at_nodes: list[NDArray[np.float64]] = []  # the potential at the mesh nodes, once

        def fn(t: float, points: Points, values: Values) -> Values:
            if points is nodes:
                if not at_nodes:
                    at_nodes.append(self.potential(rivers, points, elevation, static_t))
                pot = at_nodes[0]
            else:
                pot = self.potential(rivers, points, elevation, static_t)
            crop = np.asarray(cropland.values(t, points), dtype=np.float64)
            out: Values = np.maximum(values, self.share * pot * np.clip(crop, 0.0, 1.0))
            return out

        detail = (
            f"rivers >= {self.min_width:g} m irrigate {self.share:g} of cropland within "
            f"{self.reach / 1e3:g} km, <= {self.max_rise:g} m above the river"
        )
        return {IRRIGATED_FRACTION.name: [Override("river_proximity", fn, detail=detail)]}
