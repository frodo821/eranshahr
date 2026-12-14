"""The static context of a run: the mesh, the layers, the feature layers and effects.

A :class:`World` is immutable. A run replaces it (``dataclasses.replace``) when an
intervention changes a layer or when features change; derived data (layers with effects
applied, the routing graph) are recomputed for the new world by the engine. The state
that systems evolve (population, ...) lives in :mod:`eranshahr.state.variables`, not here.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cached_property
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from eranshahr.features.base import Effect, FeatureLayer
from eranshahr.layers.layerset import LayerSet
from eranshahr.mesh.spec import Mesh
from eranshahr.space.chart import ChartAtlas, IdentityAtlas, PlaneAtlas

if TYPE_CHECKING:
    from eranshahr.space.cost import TerrainCost
    from eranshahr.space.projection import Projection

__all__ = ["World"]


@dataclass(frozen=True, eq=False)
class World:
    """Everything a run reads but does not evolve.

    - ``mesh``: the run's mesh (state arrays have one value per node, in node order);
    - ``layers``: the scenario's layers (historical data with scenario overrides and,
      during a run, runtime interventions);
    - ``features``: feature layers by name (``"rivers"``, ``"roads"``, ``"polities"``,
      ``"cities"``, ...), seen by effects and systems;
    - ``effects``: the effects applied to the layers and the routing graph (instances or
      plugin names), ordered by their declarations (``order_effects``);
    - ``cost``: the terrain cost model of the base routing graph (``None``: the
      ``movement_cost`` layer if present, else a uniform cost of 1 per metre);
    - ``projection``: the planar projection (for lon/lat input and output), if known;
    - ``data``: static, scenario-specific data for systems (read-only mapping);
    - ``atlas``: the local charts border geometry is computed on (P6,
      ``space.chart``); default :class:`~eranshahr.space.chart.IdentityAtlas` of the
      mesh's ``crs`` (a planar run), or a sphere patch's
      :class:`~eranshahr.space.chart.PlaneAtlas` (its features live in its chart's plane).
    """

    mesh: Mesh
    layers: LayerSet = field(default_factory=LayerSet)
    features: Mapping[str, FeatureLayer] = field(default_factory=dict)
    effects: tuple[Effect | str, ...] = ()
    cost: TerrainCost | None = None
    projection: Projection | None = None
    data: Mapping[str, Any] = field(default_factory=dict)
    atlas: ChartAtlas | None = None

    def __post_init__(self) -> None:
        if self.atlas is None:
            if self.mesh.is_sphere and self.mesh.chart is not None:
                object.__setattr__(self, "atlas", PlaneAtlas(self.mesh.chart))
            else:
                object.__setattr__(self, "atlas", IdentityAtlas(self.mesh.crs))
        object.__setattr__(self, "features", MappingProxyType(dict(self.features)))
        object.__setattr__(self, "data", MappingProxyType(dict(self.data)))
        object.__setattr__(self, "effects", tuple(self.effects))

    @cached_property
    def mass(self) -> NDArray[np.float64]:
        """Lumped mass of each node (``∫ φ_i``, m²; sums to the mesh area). A nodal
        quantity ``q_i`` (persons) and its density field ``ρ_i = q_i / mass_i`` describe
        the same thing: ``Σ q_i = ∫ ρ`` exactly for the P1 field ``ρ``."""
        from eranshahr.mesh.assembly import lumped_mass_vector

        out = np.array(lumped_mass_vector(self.mesh), dtype=np.float64)
        out.setflags(write=False)
        return out

    @property
    def charts(self) -> ChartAtlas:
        """:attr:`atlas` (never ``None`` after construction)."""
        assert self.atlas is not None
        return self.atlas

    @property
    def n_nodes(self) -> int:
        return self.mesh.n_nodes
