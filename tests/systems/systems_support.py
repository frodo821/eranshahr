"""Worlds and one-step runners for system tests."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from eranshahr.engine import Simulation, System
from eranshahr.features.base import FeatureLayer
from eranshahr.layers import ConstantLayer, Layer, LayerSet
from eranshahr.mesh.spec import Mesh, rectangle_mesh
from eranshahr.state.world import World

MESH = rectangle_mesh((0.0, 0.0, 100_000.0, 50_000.0), 20, 10)

CLIMATE = {
    "temperature": 18.0,
    "precipitation": 550.0,
    "cropland_fraction": 0.5,
    "irrigated_fraction": 0.0,
    "land_fraction": 1.0,
}


def make_world(
    mesh: Mesh = MESH,
    *,
    layers: Sequence[Layer] = (),
    features: Mapping[str, FeatureLayer] | None = None,
    effects: Sequence[Any] = (),
    **values: float,
) -> World:
    base = {**CLIMATE, **values}
    ls = LayerSet.of(*(ConstantLayer(k, v) for k, v in base.items()))
    for layer in layers:
        ls = ls.with_layer(layer)
    return World(mesh, ls, features or {}, tuple(effects))


def run(
    world: World,
    systems: Sequence[System],
    initial: Mapping[str, Any],
    *,
    years: float = 1.0,
    seed: int = 0,
    t0: float = 0.0,
    **kw: Any,
) -> Simulation:
    return Simulation(world, systems, t0=t0, t1=t0 + years, seed=seed, initial=initial, **kw).run()


def uniform_population(world: World, density: float) -> np.ndarray:
    """Persons per node for a uniform density (persons/m²)."""
    return density * np.asarray(world.mass)
