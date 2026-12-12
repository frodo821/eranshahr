"""Mesh layers built from data: provenance and licences attached.

A :class:`HistoricalLayer` is a :class:`~eranshahr.mesh.fields.MeshFieldLayer` of kind
``historical`` whose provenance ``Source.detail`` names the dataset, the processing and
the licence(s), and which carries the :class:`~eranshahr.data.licence.Licence` objects
(it is :class:`~eranshahr.data.licence.Licensed`). :func:`raster_layer` projects a
:class:`~eranshahr.data.grid.GeoRaster` onto a mesh into one; :func:`blend_layers` makes
the layer between an uncertainty envelope's lower and upper bounds at a parameter ``q``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from eranshahr.core.provenance import SourceKind
from eranshahr.data.grid import GeoRaster, GridProjector
from eranshahr.data.licence import Licence, licences_of
from eranshahr.mesh.fields import MeshFieldLayer
from eranshahr.mesh.spec import Mesh

__all__ = ["HistoricalLayer", "blend_layers", "raster_layer"]


class HistoricalLayer(MeshFieldLayer):
    """A mesh-field layer from historical data, with licences.

    The provenance is ``Source(HISTORICAL, source, detail + "; licence ...")``: every
    sampled value states the dataset, what was done to it and under which licence.
    """

    def __init__(
        self,
        name: str,
        mesh: Mesh,
        times: Sequence[float] | ArrayLike,
        snapshots: ArrayLike,
        *,
        source: str,
        detail: str,
        licences: Sequence[Licence],
        extrapolate: Literal["clamp", "error"] = "error",
        outside: float = np.nan,
        unit: str = "",
    ) -> None:
        lics = licences_of(tuple(licences))
        if not lics:
            raise ValueError(f"historical layer {name!r} needs at least one licence")
        text = "; ".join([detail, *(lic.detail() for lic in lics)])
        super().__init__(
            name,
            mesh,
            times,
            snapshots,
            kind=SourceKind.HISTORICAL,
            source=source,
            detail=text,
            extrapolate=extrapolate,
            outside=outside,
        )
        self._licences = lics
        self.unit = unit
        """The values' unit string (the standard layer's unit, see ``layers.names``)."""

    @property
    def licences(self) -> tuple[Licence, ...]:
        return self._licences


def raster_layer(
    name: str,
    raster: GeoRaster,
    projector: GridProjector,
    *,
    density: bool,
    source: str,
    detail: str,
    licences: Sequence[Licence],
    fill: float | None = None,
    extrapolate: Literal["clamp", "error"] = "error",
) -> HistoricalLayer:
    """Project every slice of ``raster`` with ``projector`` (``density``: conserve
    totals; else area-weighted means) into a :class:`HistoricalLayer` with the raster's
    times (a static raster gives a single snapshot, constant in time)."""
    if raster.grid != projector.grid:
        raise ValueError(f"raster grid {raster.grid} differs from the projector's {projector.grid}")
    snaps = np.stack(
        [
            projector.project(raster.values[k], density=density, fill=fill).values
            for k in range(raster.values.shape[0])
        ]
    )
    times = [0.0] if raster.times is None else list(raster.times)
    method = f"{'conservative' if density else 'area-weighted mean'} {projector.method} projection"
    return HistoricalLayer(
        name,
        projector.mesh,
        times,
        snaps,
        source=source,
        detail=f"{detail}; {method}",
        licences=licences,
        extrapolate=extrapolate,
        unit=raster.units,
    )


def blend_layers(
    name: str, lower: MeshFieldLayer, upper: MeshFieldLayer, q: float
) -> HistoricalLayer:
    """The layer ``(1 - q) * lower + q * upper`` (snapshot by snapshot), for ``q`` in
    ``[0, 1]``: ``q = 0`` is the lower bound, ``1`` the upper bound.

    Use it to let a scenario treat an envelope (HYDE's lower/upper estimates) as an
    uncertain parameter: declare ``q`` as ``Uniform(0, 1)`` and replace the layer with
    ``blend_layers(...)`` in ``Scenario.layers``. Both layers must share the mesh and
    times. ``q = 0.5`` is the envelope's midpoint, which in general is not the base
    estimate. Provenance: ``Source(HISTORICAL, "<lower source>", "blend q=... of ...")``.
    """
    q = float(q)
    if not 0.0 <= q <= 1.0:
        raise ValueError(f"q must be in [0, 1], got {q}")
    if lower.mesh is not upper.mesh:
        raise ValueError("lower and upper layers must be on the same mesh")
    if not np.array_equal(lower.times, upper.times):
        raise ValueError("lower and upper layers must have the same times")
    lo = np.stack([f.values for f in lower.snapshots])
    hi = np.stack([f.values for f in upper.snapshots])
    lics = licences_of((lower, upper))
    origin = lower.provenance.origin
    return HistoricalLayer(
        name,
        lower.mesh,
        lower.times,
        (1.0 - q) * lo + q * hi,
        source=origin.name,
        detail=f"blend q={q:.6g} between {lower.name!r} (q=0) and {upper.name!r} (q=1)",
        licences=lics or (),
        extrapolate=lower.extrapolate,
        outside=lower.outside,
        unit=getattr(lower, "unit", ""),
    )
