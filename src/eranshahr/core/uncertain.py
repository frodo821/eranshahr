"""Values known only as probability distributions (epistemic uncertainty).

An uncertain value is never propagated analytically: each run of an ensemble draws one
concrete value from it with a random stream, and the ensemble as a whole expresses the
uncertainty (Monte Carlo).
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


class Uncertain(ABC):
    """A distribution over a real value."""

    @abstractmethod
    def draw(self, rng: np.random.Generator) -> float:
        """Draw one concrete value."""


type Param = float | int | Uncertain
"""A parameter: either fixed, or uncertain and drawn once per run."""


def realize(value: Param, rng: np.random.Generator) -> float:
    """The concrete value of ``value`` for one run."""
    if isinstance(value, Uncertain):
        return value.draw(rng)
    return float(value)


@dataclass(frozen=True, slots=True)
class Uniform(Uncertain):
    low: float
    high: float

    def __post_init__(self) -> None:
        if not self.low <= self.high:
            raise ValueError(f"Uniform needs low <= high, got {self.low}, {self.high}")

    def draw(self, rng: np.random.Generator) -> float:
        return float(rng.uniform(self.low, self.high))


@dataclass(frozen=True, slots=True)
class Normal(Uncertain):
    mean: float
    sd: float

    def __post_init__(self) -> None:
        if self.sd < 0:
            raise ValueError(f"Normal needs sd >= 0, got {self.sd}")

    def draw(self, rng: np.random.Generator) -> float:
        return float(rng.normal(self.mean, self.sd))


@dataclass(frozen=True, slots=True)
class LogNormal(Uncertain):
    """Positive quantity whose logarithm is normal: ``median`` and log-space ``sigma``.

    Suits historical estimates such as "around 50,000 people, give or take a factor".
    """

    median: float
    sigma: float

    def __post_init__(self) -> None:
        if self.median <= 0:
            raise ValueError(f"LogNormal needs median > 0, got {self.median}")
        if self.sigma < 0:
            raise ValueError(f"LogNormal needs sigma >= 0, got {self.sigma}")

    def draw(self, rng: np.random.Generator) -> float:
        return float(rng.lognormal(math.log(self.median), self.sigma))


@dataclass(frozen=True, slots=True)
class Triangular(Uncertain):
    """Minimum, most likely and maximum: a common way to state an expert estimate."""

    low: float
    mode: float
    high: float

    def __post_init__(self) -> None:
        if not self.low <= self.mode <= self.high or self.low == self.high:
            raise ValueError(
                f"Triangular needs low <= mode <= high and low < high, "
                f"got {self.low}, {self.mode}, {self.high}"
            )

    def draw(self, rng: np.random.Generator) -> float:
        return float(rng.triangular(self.low, self.mode, self.high))


@dataclass(frozen=True, slots=True)
class Choice(Uncertain):
    """One of several discrete alternatives, optionally weighted."""

    values: tuple[float, ...]
    weights: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        if not self.values:
            raise ValueError("Choice needs at least one value")
        if self.weights is not None:
            if len(self.weights) != len(self.values):
                raise ValueError("Choice needs one weight per value")
            if any(w < 0 for w in self.weights) or sum(self.weights) <= 0:
                raise ValueError("Choice weights must be non-negative and not all zero")

    def draw(self, rng: np.random.Generator) -> float:
        p = None
        if self.weights is not None:
            total = sum(self.weights)
            p = [w / total for w in self.weights]
        return float(self.values[int(rng.choice(len(self.values), p=p))])
