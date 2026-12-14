"""From a scenario to a ready-to-run :class:`~eranshahr.engine.simulation.Simulation`.

:func:`simulation` realises the scenario (parameters, layers, features, effects), builds
the :class:`~eranshahr.state.world.World`, asks the scenario for its systems,
interventions and initial state, and returns the simulation, its
:class:`~eranshahr.engine.simulation.RunInfo` naming the scenario, its fingerprint, the
seed and the realised parameters. :func:`initial_population` is the usual initial state:
persons per node from a population density layer at ``t0``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np

from eranshahr.core.provenance import Provenance, Source, SourceKind
from eranshahr.engine.simulation import POLITIES_FEATURE as POLITIES
from eranshahr.engine.simulation import RunInfo, Simulation
from eranshahr.engine.system import Update
from eranshahr.features.base import FeatureLayer
from eranshahr.layers.layerset import LayerSet
from eranshahr.layers.names import POPULATION_DENSITY
from eranshahr.mesh.spec import Mesh
from eranshahr.scenario.dsl import Scenario
from eranshahr.state.borders import POLITY_STATE
from eranshahr.state.variables import NodalProvenance
from eranshahr.state.world import World

__all__ = ["initial_population", "simulation"]


def initial_population(
    layers: LayerSet, world: World, t: float, layer: str = POPULATION_DENSITY.name
) -> Update:
    """Persons per node at ``t``: the density layer (persons/m²) at the nodes times the
    nodes' lumped mass (so ``Σ`` equals the integral of the P1 density field), with the
    layer's provenance per node. Negative or non-finite densities count as 0."""
    sample = layers[layer].sample(t, world.mesh.sample_points)
    rho = np.where(np.isfinite(sample.values), np.maximum(sample.values, 0.0), 0.0)
    return Update(rho * world.mass, NodalProvenance.of_sample(sample))


def simulation(
    scenario: Scenario,
    *,
    mesh: Mesh,
    layers: LayerSet,
    seed: int,
    t0: float,
    t1: float,
    features: Mapping[str, FeatureLayer] | None = None,
    cost: Any = None,
    projection: Any = None,
    data: Mapping[str, Any] | None = None,
    snapshot_times: Iterable[float] = (),
    snapshot_variables: Sequence[str] = (),
    graph_rings: int = 2,
) -> Simulation:
    """A simulation of ``scenario`` on ``mesh`` with the base ``layers`` and ``features``
    (see the module docstring)."""
    r = scenario.realize(layers, seed, features)
    world = World(
        mesh,
        r.layers,
        r.features,
        r.effects,
        cost=cost,
        projection=projection,
        data=data or {},
    )
    initial = dict(scenario.initial(r.layers, world, r.params, t0))
    borders = scenario.polities(r.features.get(POLITIES), r.params)
    if borders is not None:
        if POLITY_STATE in initial:
            raise ValueError(f"the scenario sets {POLITY_STATE!r} twice (initial and polities)")
        initial[POLITY_STATE] = Update(
            borders, Provenance.of(Source(SourceKind.OVERRIDE, r.scenario, "initial borders"))
        )
    return Simulation(
        world,
        scenario.systems(r.params),
        t0=t0,
        t1=t1,
        seed=seed,
        initial=initial,
        interventions=scenario.interventions(r.params),
        params=r.params,
        snapshot_times=snapshot_times,
        snapshot_variables=snapshot_variables,
        graph_rings=graph_rings,
        info=RunInfo(r.scenario, r.fingerprint, seed, r.params),
    )
