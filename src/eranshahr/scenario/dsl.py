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
"""

from __future__ import annotations

import hashlib
import inspect
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import ClassVar

from eranshahr.core.rng import RngStreams
from eranshahr.core.uncertain import Param, realize
from eranshahr.layers.layerset import LayerSet

type Params = Mapping[str, float]
"""Parameters after realization: every value concrete."""


class Scenario:
    params: ClassVar[Mapping[str, Param]] = {}
    """Parameters this class adds or changes; merged along the inheritance chain."""

    def layers(self, base: LayerSet, p: Params) -> LayerSet:
        """The layers for a run, built from ``base``. Overrides call ``super().layers``."""
        return base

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
            h.update(f"{klass.__module__}.{klass.__qualname__}\0".encode())
            try:
                h.update(inspect.getsource(klass).encode())
            except (OSError, TypeError):
                # Defined somewhere without source (an interactive session): fall back on the
                # parameters, so at least their changes still change the fingerprint.
                h.update(repr(sorted(klass.__dict__.get("params", {}).items())).encode())
            h.update(b"\0")
        return h.hexdigest()[:16]

    def realize(self, base: LayerSet, seed: int) -> Realization:
        streams = RngStreams(seed)
        params = MappingProxyType(
            {
                name: realize(value, streams.stream("param", name))
                for name, value in sorted(self.all_params().items())
            }
        )
        cls = type(self)
        return Realization(
            scenario=f"{cls.__module__}.{cls.__qualname__}",
            fingerprint=cls.fingerprint(),
            seed=seed,
            params=params,
            layers=self.layers(base, params),
        )


@dataclass(frozen=True, slots=True)
class Realization:
    """One concrete instance of a scenario: what a single run executes."""

    scenario: str
    fingerprint: str
    seed: int
    params: Params
    layers: LayerSet
