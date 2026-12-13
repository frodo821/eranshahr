"""A small stochastic scenario for ensemble tests: picklable member factories (worker
processes import this module by name; ``tests/engine`` is on the path)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np

from eranshahr.core.uncertain import Param, Uniform
from eranshahr.engine.build import simulation
from eranshahr.engine.events import cause_of
from eranshahr.engine.output import TableSpec
from eranshahr.engine.simulation import Simulation
from eranshahr.engine.system import System, SystemContext, Update, param
from eranshahr.layers import ConstantLayer, LayerSet, Override
from eranshahr.mesh.spec import rectangle_mesh
from eranshahr.scenario import Params, Scenario
from eranshahr.state.variables import NodalProvenance
from eranshahr.state.world import World

MESH = rectangle_mesh((0.0, 0.0, 40_000.0, 20_000.0), 8, 4)
BASE = LayerSet.of(ConstantLayer("rain", 500.0))
WEST = MESH.nodes[:, 0] < 20_000.0 - 1.0


NOISE = Uniform(0.01, 0.05)


@dataclass(frozen=True)
class GrowthParams:
    growth: float = 0.02
    noise: Param = NOISE
    """An uncertain system parameter (drawn per member, ``growth.noise``)."""


class Growth(System):
    """``P *= 1 + growth * rain / 500 + noise * N(0, 1)`` per node; a table per half; a
    ``famine`` event (citing the rain and its provenance) where rain < 400 in odd
    years."""

    def __init__(self, params: GrowthParams) -> None:
        self.params = params
        self.name = "growth"
        self.inputs = ("population",)
        self.outputs = ("population",)
        self.step = 1.0
        self.tables = {"toy": TableSpec(("t", "region"), values=("population",))}

    def run(self, ctx: SystemContext) -> Mapping[str, Any]:
        rain = ctx.sample("rain")
        pop = np.asarray(ctx.state["population"], dtype=np.float64)
        z = ctx.rng.standard_normal(len(pop))
        rate = self.params.growth * rain.values / 500.0 + param(self.params.noise) * z
        new = pop * np.exp(rate)
        for half, sel in (("west", WEST), ("east", ~WEST)):
            ctx.record("toy", region=half, population=float(new[sel].sum()))
        dry = np.flatnonzero(rain.values < 400.0)
        if len(dry) and int(ctx.t) % 2 == 1:
            ctx.log.event(
                "famine",
                f"dry at {len(dry)} nodes",
                magnitude=float((pop - new)[dry].clip(0).sum()) + 1.0,
                unit="persons",
                region="west",
                nodes=dry,
                causes=(
                    cause_of(
                        "rain",
                        rain.values[dry],
                        unit="mm/yr",
                        provenance=NodalProvenance.of_sample(rain).distinct(dry),
                    ),
                ),
            )
        return {"population": Update(new, NodalProvenance.uniform(len(new), rain.provenances[0]))}


class Toy(Scenario):
    params: ClassVar[dict[str, Param]] = {"growth": Uniform(0.0, 0.04)}

    def systems(self, p: Params) -> Sequence[System | str]:
        return (Growth(GrowthParams(growth=float(p["growth"]))),)

    def initial(self, layers: LayerSet, world: World, p: Params, t0: float) -> Mapping[str, Any]:
        return {"population": np.full(MESH.n_nodes, 100.0)}


class DrySpell(Toy):
    """Rain x 0.6 in the west half (assumption ``dry_spell``)."""

    def layers(self, base: LayerSet, p: Params) -> LayerSet:
        def west(_t: float, points: Any) -> Any:
            return np.asarray(points)[:, 0] < 20_000.0 - 1.0

        return (
            super().layers(base, p).override("rain", Override.scale("dry_spell", 0.6, where=west))
        )


@dataclass(frozen=True)
class ToyRuns:
    """The member factory: ``scenario`` over ``[0, t1)`` with population snapshots."""

    scenario: type[Toy] = Toy
    t1: float = 6.0

    def __call__(self, seed: int) -> Simulation:
        return simulation(
            self.scenario(),
            mesh=MESH,
            layers=BASE,
            seed=seed,
            t0=0.0,
            t1=self.t1,
            snapshot_times=(3.0, self.t1),
            snapshot_variables=("population",),
        )

    def describe(self) -> Mapping[str, Any]:
        cls = self.scenario
        return {
            "scenario": f"{cls.__module__}.{cls.__qualname__}",
            "fingerprint": cls.fingerprint(),
            "t1": self.t1,
        }


@dataclass(frozen=True)
class Failing(ToyRuns):
    """Fails for seed 2 (a worker error)."""

    def __call__(self, seed: int) -> Simulation:
        if seed == 2:
            raise RuntimeError("boom")
        return super().__call__(seed)


@dataclass(frozen=True)
class WithInputs(ToyRuns):
    """Reads "data" identified by ``stamp`` (``inputs()``, not in the description)."""

    stamp: str = "a"

    def inputs(self) -> Mapping[str, Any]:
        return {"stamp": self.stamp}


@dataclass(frozen=True)
class ThreadCheck(ToyRuns):
    """Fails unless the worker's BLAS/OpenMP thread variables are set."""

    def __call__(self, seed: int) -> Simulation:
        import os

        from eranshahr.analysis.ensemble import THREAD_VARIABLES

        missing = [v for v in THREAD_VARIABLES if not os.environ.get(v)]
        if missing:
            raise RuntimeError(f"thread variables not set: {missing}")
        return super().__call__(seed)
