"""Scenarios: a set of assumptions, written as a Python class.

A scenario declares parameters (fixed or uncertain) and how it changes the base layers.
A variant inherits from another scenario and states only what differs::

    class Baseline(Scenario):
        params = {"drought_factor": 1.0}

    class Drought(Baseline):
        params = {"drought_factor": Uniform(0.6, 0.9)}

        def layers(self, base, p):
            return super().layers(base, p).override(
                "precipitation",
                Override.scale("drought", p["drought_factor"], when=Interval(bce(600), bce(500))),
            )

``realize`` turns a scenario into one concrete run: it draws every uncertain parameter
from its own random stream and builds the layers.

Since P4 a scenario also states what the engine runs (each hook gets the realised
parameters and defaults to "nothing", so P2/P3 scenarios are unchanged):

- ``features(base, p)``: the feature layers (polities, cities, roads, ...) from the
  study area's (``base``: rivers);
- ``effects(p)``: the effects (instances or plugin names) applied to layers and graph;
- ``systems(p)``: the systems (instances or plugin names);
- ``interventions(p)``: runtime interventions
  (:mod:`eranshahr.engine.interventions`);
- ``initial(layers, world, p, t0)``: the initial state (by name) at the run's start
  ``t0`` from the realised layers and the world (see ``eranshahr.engine.build``).
"""

from __future__ import annotations

import hashlib
import inspect
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, ClassVar

from eranshahr.core.rng import RngStreams
from eranshahr.core.uncertain import Param, realize
from eranshahr.layers.layerset import LayerSet

if TYPE_CHECKING:
    from eranshahr.engine.interventions import Intervention
    from eranshahr.engine.system import System
    from eranshahr.features.base import Effect, FeatureLayer
    from eranshahr.state.borders import PolityState
    from eranshahr.state.world import World

type Params = Mapping[str, float]
"""Parameters after realization: every value concrete."""


class Scenario:
    params: ClassVar[Mapping[str, Param]] = {}
    """Parameters this class adds or changes; merged along the inheritance chain."""

    def layers(self, base: LayerSet, p: Params) -> LayerSet:
        """The layers for a run, built from ``base``. Overrides call ``super().layers``."""
        return base

    def features(self, base: Mapping[str, FeatureLayer], p: Params) -> Mapping[str, FeatureLayer]:
        """The feature layers for a run, built from ``base``."""
        return base

    def effects(self, p: Params) -> Sequence[Effect | str]:
        """The effects of a run (instances or plugin names)."""
        return ()

    def systems(self, p: Params) -> Sequence[System | str]:
        """The systems the engine runs (instances or plugin names)."""
        return ()

    def interventions(self, p: Params) -> Sequence[Intervention]:
        """Runtime interventions (applied at their times during the run)."""
        return ()

    def initial(self, layers: LayerSet, world: World, p: Params, t0: float) -> Mapping[str, Any]:
        """The initial state of a run starting at ``t0`` (by state variable name)."""
        return {}

    def polities(self, units: FeatureLayer | None, p: Params) -> PolityState | None:
        """The initial borders (P6): units and their ownership, from the run's feature
        ``"polities"`` (``units``; ``None`` if absent). ``None`` (the default): no border
        state, polities are the faces of the ``"polities"`` layer as in P4, unless a
        border system (``systems.borders.BorderSystem``) makes one from those faces.
        Put into the initial state as ``state.borders.POLITY_STATE``."""
        return None

    @classmethod
    def all_params(cls) -> dict[str, Param]:
        """Parameters with every subclass's changes applied, the most derived winning."""
        merged: dict[str, Param] = {}
        for klass in reversed(cls.__mro__):
            merged.update(klass.__dict__.get("params", {}))
        return merged

    @classmethod
    def fingerprint(cls) -> str:
        """A hash of this scenario's definition: the source of every class it inherits from.

        Two runs with the same fingerprint, seed and data ran the same assumptions.
        """
        h = hashlib.sha256()
        for klass in cls.__mro__:
            if klass is Scenario or not issubclass(klass, Scenario):
                continue
            h.update(f"{_qualified(klass)}\0".encode())
            try:
                h.update(inspect.getsource(klass).encode())
            except (OSError, TypeError):
                # Defined somewhere without source (an interactive session): fall back on the
                # parameters, so at least their changes still change the fingerprint.
                h.update(repr(sorted(klass.__dict__.get("params", {}).items())).encode())
            h.update(b"\0")
        return h.hexdigest()[:16]

    def realize(
        self,
        base: LayerSet,
        seed: int,
        features: Mapping[str, FeatureLayer] | None = None,
    ) -> Realization:
        streams = RngStreams(seed)
        params = MappingProxyType(
            {
                name: realize(value, streams.stream("param", name))
                for name, value in sorted(self.all_params().items())
            }
        )
        cls = type(self)
        return Realization(
            scenario=_qualified(cls),
            fingerprint=cls.fingerprint(),
            seed=seed,
            params=params,
            layers=self.layers(base, params),
            features=MappingProxyType(dict(self.features(features or {}, params))),
            effects=tuple(self.effects(params)),
        )


def _qualified(cls: type) -> str:
    """``module.qualname``; a class of a script's ``__main__`` reads the same in the
    script and in ``multiprocessing`` workers (which import it as ``__mp_main__``)."""
    module = "__main__" if cls.__module__ == "__mp_main__" else cls.__module__
    return f"{module}.{cls.__qualname__}"


@dataclass(frozen=True, slots=True)
class Realization:
    """One concrete instance of a scenario: what a single run executes."""

    scenario: str
    fingerprint: str
    seed: int
    params: Params
    layers: LayerSet
    features: Mapping[str, FeatureLayer] = field(default_factory=dict)
    effects: tuple[Effect | str, ...] = ()
