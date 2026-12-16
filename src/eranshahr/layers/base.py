"""Layers: fields readable at any time and place, each value carrying its provenance.

``where`` is an array of points of shape ``(n, 2)`` in the run's projected coordinates
(metres; see ``eranshahr.space.projection``). Layers backed by a mesh (``mesh`` is not
``None``) can also integrate over a region (``integrate``); others raise
``NotImplementedError``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike, NDArray

from eranshahr.core.provenance import Provenance, Source, SourceKind

if TYPE_CHECKING:
    from eranshahr.features.base import Region
    from eranshahr.layers.override import Override
    from eranshahr.mesh.spec import Mesh

type Points = NDArray[np.float64]
"""Point coordinates, shape ``(n, 2)``."""
type Values = NDArray[np.float64]
"""One value per point, shape ``(n,)``."""


def as_points(points: ArrayLike) -> Points:
    """Validate and convert ``points`` to a float array of shape ``(n, 2)``."""
    arr = np.asarray(points, dtype=np.float64)
    if arr.ndim == 1 and arr.shape == (2,):
        arr = arr.reshape(1, 2)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"points must have shape (n, 2), got {arr.shape}")
    return arr


@dataclass(frozen=True, slots=True)
class Sample:
    """Values at points, and per point an index into a table of provenances.

    The table keeps memory proportional to the number of distinct histories,
    not the number of points.
    """

    values: Values
    provenance_index: NDArray[np.intp]
    provenances: tuple[Provenance, ...]

    @classmethod
    def uniform(cls, values: Values, provenance: Provenance) -> Sample:
        """Every point shares one provenance."""
        return cls(values, np.zeros(len(values), dtype=np.intp), (provenance,))

    def provenance_at(self, i: int) -> Provenance:
        return self.provenances[int(self.provenance_index[i])]


class Layer(ABC):
    """A named field over time and space."""

    def __init__(self, name: str) -> None:
        self.name = name

    @abstractmethod
    def sample(self, t: float, points: ArrayLike) -> Sample:
        """Values at ``points`` at time ``t``, with provenance."""

    def values(self, t: float, points: ArrayLike) -> Values:
        """Values only, when provenance is not needed."""
        return self.sample(t, points).values

    @property
    def mesh(self) -> Mesh | None:
        """The mesh the layer lives on, or ``None`` (the default) if it is not mesh-based.
        Layers derived from a mesh layer (e.g. with overrides) report their base's mesh."""
        return None

    def integrate(
        self, t: float, region: Region | None = None, *, tol: float | None = None
    ) -> float:
        """Integral of the field at time ``t`` over ``region`` (the whole mesh if ``None``).

        Units: the layer's unit times square metres. ``tol`` (metres) is passed to
        ``region.polygon(tol)`` (``None``: the region chooses; see
        ``eranshahr.features.base.Region``).

        Default: if :attr:`mesh` is set, interpolate the layer at the mesh nodes
        (``MeshField.from_layer``) and integrate that P1 field, exactly for the polygon;
        a P1 approximation of the layer, exact when the layer is itself P1 on the mesh
        (mesh layers override this to integrate their own field). Without a mesh,
        ``NotImplementedError``.
        """
        mesh = self.mesh
        if mesh is None:
            raise NotImplementedError(
                f"layer {self.name!r} ({type(self).__name__}) cannot integrate: no mesh"
            )
        from eranshahr.mesh.fields import MeshField

        return MeshField.from_layer(self, mesh, t).integrate(region, tol=tol)

    def override(self, override: Override) -> Layer:
        """This layer with ``override`` applied on top."""
        from eranshahr.layers.override import OverriddenLayer

        return OverriddenLayer(self, override)


class ConstantLayer(Layer):
    """The same value everywhere and always."""

    def __init__(
        self,
        name: str,
        value: float,
        *,
        kind: SourceKind = SourceKind.SYNTHETIC,
        source: str | None = None,
    ) -> None:
        super().__init__(name)
        self.value = float(value)
        self._provenance = Provenance.of(Source(kind, source or name, f"constant {value:g}"))

    def sample(self, t: float, points: ArrayLike) -> Sample:
        arr = np.asarray(points, dtype=np.float64)
        # a constant needs no coordinates: the (n, 3) nodes of a sphere mesh are fine too
        pts = arr if arr.ndim == 2 and arr.shape[1] == 3 else as_points(arr)
        return Sample.uniform(np.full(len(pts), self.value), self._provenance)


type FieldFn = Callable[[float, Points], ArrayLike]
"""``(t, points) -> values``."""


class FunctionLayer(Layer):
    """A field defined by a function of time and position."""

    def __init__(
        self,
        name: str,
        fn: FieldFn,
        *,
        kind: SourceKind = SourceKind.SYNTHETIC,
        source: str | None = None,
        detail: str = "",
    ) -> None:
        super().__init__(name)
        self.fn = fn
        self._provenance = Provenance.of(Source(kind, source or name, detail))

    def sample(self, t: float, points: ArrayLike) -> Sample:
        pts = as_points(points)
        return Sample.uniform(_values_for(self.fn(t, pts), len(pts), self.name), self._provenance)


def _values_for(raw: ArrayLike, n: int, what: str) -> Values:
    """Broadcast a function's result to one float per point."""
    arr = np.asarray(raw, dtype=np.float64)
    try:
        return np.array(np.broadcast_to(arr, (n,)))
    except ValueError:
        raise ValueError(
            f"{what}: expected {n} values or a scalar, got shape {arr.shape}"
        ) from None
