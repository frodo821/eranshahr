"""Small systems and worlds for engine tests."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from eranshahr.engine.system import System, SystemContext
from eranshahr.layers import ConstantLayer, LayerSet
from eranshahr.mesh.spec import rectangle_mesh
from eranshahr.state.world import World

MESH = rectangle_mesh((0.0, 0.0, 40_000.0, 20_000.0), 8, 4)


def world(**layers: float) -> World:
    return World(MESH, LayerSet.of(*(ConstantLayer(k, v) for k, v in layers.items())))


class Probe(System):
    """A configurable system: writes ``outputs`` (each its input sum + 1, or a random
    draw with ``noise``) and logs the times it ran in ``ran``."""

    def __init__(
        self,
        name: str,
        *,
        inputs: tuple[str, ...] = (),
        lagged: tuple[str, ...] = (),
        outputs: tuple[str, ...] = (),
        after: tuple[str, ...] = (),
        before: tuple[str, ...] = (),
        step: float = 1.0,
        offset: float = 0.0,
        noise: bool = False,
        journal: list[tuple[float, str]] | None = None,
    ) -> None:
        self.name = name
        self.inputs, self.lagged, self.outputs = inputs, lagged, outputs
        self.after, self.before = after, before
        self.step, self.offset = step, offset
        self.noise = noise
        self.ran: list[float] = []
        self.journal = journal if journal is not None else []

    def run(self, ctx: SystemContext) -> Mapping[str, Any]:
        self.ran.append(ctx.t)
        self.journal.append((ctx.t, self.name))
        if self.noise:
            return {o: ctx.rng.random(3) for o in self.outputs}
        total = sum(float(np.sum(ctx.state[i])) for i in (*self.inputs, *self.lagged))
        return {o: np.full(ctx.mesh.n_nodes, total + 1.0) for o in self.outputs}
