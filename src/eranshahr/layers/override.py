"""Assumptions written as code, applied on top of a layer.

An override is a pure function of the time, the points and the values beneath it, so it
can express "80% of the historical rainfall", not only "this value". It may be limited
in time (``when``) and in space (``where``). Only the points it changes gain its source
in their provenance.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike, NDArray

from eranshahr.core.provenance import Source, SourceKind
from eranshahr.core.time import Interval
from eranshahr.layers.base import Layer, Points, Sample, Values, _values_for, as_points

if TYPE_CHECKING:
    from eranshahr.mesh.spec import Mesh

type ValueFn = Callable[[float, Points, Values], ArrayLike]
"""``(t, points, values beneath) -> new values``."""
type MaskFn = Callable[[float, Points], ArrayLike]
"""``(t, points) -> bool per point``: where an override applies."""


def _points(points: ArrayLike) -> Points:
    """``as_points``, or the ``(n, 3)`` unit vectors of a global sphere mesh unchanged
    (the base layer checks them)."""
    arr = np.asarray(points, dtype=np.float64)
    if arr.ndim == 2 and arr.shape[1] == 3:
        return arr
    return as_points(arr)


@dataclass(frozen=True, slots=True)
class Override:
    name: str
    fn: ValueFn
    where: MaskFn | None = None
    when: Interval | None = None
    kind: SourceKind = SourceKind.OVERRIDE
    detail: str = ""

    def __post_init__(self) -> None:
        if self.kind not in (SourceKind.OVERRIDE, SourceKind.INTERVENTION):
            raise ValueError(
                f"an override's kind must be override or intervention, not {self.kind}"
            )

    @property
    def source(self) -> Source:
        return Source(self.kind, self.name, self.detail)

    @classmethod
    def scale(
        cls,
        name: str,
        factor: float,
        *,
        where: MaskFn | None = None,
        when: Interval | None = None,
        kind: SourceKind = SourceKind.OVERRIDE,
    ) -> Override:
        """Multiply the values beneath by ``factor``."""
        return cls(name, lambda _t, _p, v: v * factor, where, when, kind, f"x{factor:g}")

    @classmethod
    def shift(
        cls,
        name: str,
        delta: float,
        *,
        where: MaskFn | None = None,
        when: Interval | None = None,
        kind: SourceKind = SourceKind.OVERRIDE,
    ) -> Override:
        """Add ``delta`` to the values beneath."""
        return cls(name, lambda _t, _p, v: v + delta, where, when, kind, f"{delta:+g}")

    @classmethod
    def set(
        cls,
        name: str,
        value: float,
        *,
        where: MaskFn | None = None,
        when: Interval | None = None,
        kind: SourceKind = SourceKind.OVERRIDE,
    ) -> Override:
        """Replace the values beneath with ``value``."""
        return cls(name, lambda _t, _p, _v: value, where, when, kind, f"={value:g}")


class OverriddenLayer(Layer):
    """A layer with one override applied on top; chain these to stack assumptions."""

    def __init__(self, base: Layer, override: Override) -> None:
        super().__init__(base.name)
        self.base = base
        self.applied = override

    @property
    def mesh(self) -> Mesh | None:
        """The base layer's mesh, so an overridden mesh layer can still ``integrate``."""
        return self.base.mesh

    def sample(self, t: float, points: ArrayLike) -> Sample:
        pts = _points(points)
        below = self.base.sample(t, pts)
        ov = self.applied
        if ov.when is not None and t not in ov.when:
            return below

        mask = self._mask(t, pts)
        if not mask.any():
            return below

        new = _values_for(ov.fn(t, pts, below.values), len(pts), f"override {ov.name!r}")
        values = np.where(mask, new, below.values)

        provenances = list(below.provenances)
        index = below.provenance_index.copy()
        for old in np.unique(below.provenance_index[mask]):
            provenances.append(provenances[old].then(ov.source))
            index[mask & (below.provenance_index == old)] = len(provenances) - 1
        return Sample(values, index, tuple(provenances))

    def _mask(self, t: float, pts: Points) -> NDArray[np.bool_]:
        if self.applied.where is None:
            return np.ones(len(pts), dtype=np.bool_)
        mask = np.asarray(self.applied.where(t, pts), dtype=np.bool_)
        try:
            return np.array(np.broadcast_to(mask, (len(pts),)))
        except ValueError:
            raise ValueError(
                f"override {self.applied.name!r}: where() must give {len(pts)} booleans "
                f"or a scalar, got shape {mask.shape}"
            ) from None
