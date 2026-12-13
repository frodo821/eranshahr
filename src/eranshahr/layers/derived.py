"""Derived layers: fields computed from other layers of the same :class:`LayerSet`.

A :class:`DerivedLayer` names its ``inputs`` (layer names). A ``LayerSet`` **binds**
every derived layer it holds to itself when it is built, so the derived layer reads its
inputs from the set it belongs to: ``layers.override("sea_level", ...)`` returns a new
set in which ``land_fraction`` (derived from the sea level) sees the overridden sea
level, with nothing else to do. Contract:

- ``sample(t, points)`` is ``compute(t, points, bound_set)``; an unbound derived layer
  (not in any ``LayerSet``) raises ``ValueError``, a missing input ``KeyError``;
- binding never changes the derived layer it is called on (it returns a copy), so a
  derived layer can be shared by several sets;
- overriding a derived layer itself (``layer.override(...)``) wraps the layer **bound
  to the set it was taken from**: the wrapper is a plain layer and is not re-bound. To
  combine both, override the inputs, or the derived layer last.
"""

from __future__ import annotations

import copy
from abc import abstractmethod
from collections.abc import Mapping

from numpy.typing import ArrayLike

from eranshahr.layers.base import Layer, Sample

__all__ = ["DerivedLayer"]


class DerivedLayer(Layer):
    """A layer computed from the layers named in ``inputs`` (see the module docstring)."""

    def __init__(self, name: str, inputs: tuple[str, ...]) -> None:
        super().__init__(name)
        self.inputs = tuple(inputs)
        self._bound: Mapping[str, Layer] | None = None

    def bind(self, layers: Mapping[str, Layer]) -> DerivedLayer:
        """A copy of this layer reading its inputs from ``layers``."""
        out = copy.copy(self)
        out._bound = layers
        return out

    @property
    def bound(self) -> Mapping[str, Layer] | None:
        """The layers this one reads its inputs from (``None`` if unbound)."""
        return self._bound

    def sample(self, t: float, points: ArrayLike) -> Sample:
        if self._bound is None:
            raise ValueError(f"derived layer {self.name!r} is not in a LayerSet")
        missing = [n for n in self.inputs if n not in self._bound]
        if missing:
            raise KeyError(f"derived layer {self.name!r} needs layers {missing}")
        return self.compute(t, points, self._bound)

    @abstractmethod
    def compute(self, t: float, points: ArrayLike, layers: Mapping[str, Layer]) -> Sample:
        """Values at ``points`` at time ``t`` from the input ``layers``."""
