"""Cities: curated specifications located with Pleiades, and their extents.

A :class:`CitySpec` names a city, its Pleiades place id (or fallback coordinates), its
estimated population at the start of a run (a scenario assumption; :data:`SIZE_CLASSES`
gives the default per class) and the years it was founded and abandoned. :func:`locate`
resolves the positions from a Pleiades ``places`` extract (``eranshahr.data.sources.
pleiades``), falling back to the spec's coordinates; :func:`auto_cities` proposes further
towns from Pleiades by a rule (settlements with a precise location attested in late
antiquity) away from the curated ones.

**Extent rule.** A city is a disc of radius ``r = sqrt(P / (π ρ))`` around its position,
``P`` its estimated population and ``ρ`` the urban density (default 15,000 persons per km²
inside the walls, typical of walled pre-modern Near-Eastern cities: Ctesiphon's ~300,000
give ``r ≈ 2.5 km``), at least ``min_radius``; discs that would overlap are shrunk to
``0.45 ×`` the distance to the nearest other city (the area layer needs disjoint areas).
The result (:func:`city_layer`) is an :class:`~eranshahr.features.area.AreaLayer` with ids
``city:<key>`` and float properties ``population``, ``founded`` and ``abandoned`` (left
out when unknown), ``pleiades`` (the id, 0 if none) and ``lon``/``lat``.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

import numpy as np

from eranshahr.data.sources.pleiades import arrays_of, place_meta
from eranshahr.data.vector import VectorTable
from eranshahr.features.area import AreaLayer
from eranshahr.features.ids import feature_id
from eranshahr.features.spline import Polyline
from eranshahr.space.projection import Projection

__all__ = [
    "AUTO_PERIODS",
    "AUTO_TYPES",
    "SIZE_CLASSES",
    "CityPosition",
    "CitySpec",
    "auto_cities",
    "city_layer",
    "city_radius",
    "locate",
]

SIZE_CLASSES: Final = {
    "capital": 300_000.0,
    "major": 40_000.0,
    "regional": 15_000.0,
    "town": 8_000.0,
}
"""Default population estimate per size class (scenario assumptions, order of magnitude)."""

AUTO_TYPES: Final = frozenset({"settlement", "urban", "fortified-settlement"})
AUTO_PERIODS: Final = frozenset({"late-antique-sasanian-middle-east", "proto-byzantine"})


@dataclass(frozen=True)
class CitySpec:
    """One city: ``key`` (feature id name), display ``name``, ``pleiades`` id (or
    ``None``), ``size`` class or explicit ``population``, ``founded``/``abandoned`` years
    (``None``: before/after the run), fallback ``lonlat`` and a ``note`` (sources)."""

    key: str
    name: str
    pleiades: int | None = None
    size: str = "town"
    population: float | None = None
    founded: float | None = None
    abandoned: float | None = None
    lonlat: tuple[float, float] | None = None
    note: str = ""

    def __post_init__(self) -> None:
        if self.population is None and self.size not in SIZE_CLASSES:
            raise ValueError(f"city {self.key!r}: unknown size class {self.size!r}")
        if self.pleiades is None and self.lonlat is None:
            raise ValueError(f"city {self.key!r} needs a Pleiades id or coordinates")

    @property
    def estimate(self) -> float:
        return float(self.population if self.population is not None else SIZE_CLASSES[self.size])


@dataclass(frozen=True)
class CityPosition:
    """Where a city was put: ``lonlat`` and ``source`` (``"pleiades:<id>"`` or
    ``"curated"``)."""

    spec: CitySpec
    lonlat: tuple[float, float]
    source: str


def _places(product: Any) -> tuple[VectorTable, list[dict[str, Any]]]:
    arrays = arrays_of(product)
    return VectorTable.from_arrays(arrays), place_meta(arrays)


def locate(specs: Iterable[CitySpec], places: Any | None) -> list[CityPosition]:
    """The positions of ``specs``: the Pleiades representative point where the id is in
    ``places`` (a ``places`` product or its arrays; ``None``: none), else ``lonlat``
    (``KeyError`` if neither)."""
    index: dict[int, tuple[float, float]] = {}
    if places is not None:
        table, _ = _places(places)
        for pid, g in zip(table["id"].tolist(), table.geometries, strict=True):
            index[int(pid)] = (float(g.x), float(g.y))
    out = []
    for s in specs:
        if s.pleiades is not None and s.pleiades in index:
            out.append(CityPosition(s, index[s.pleiades], f"pleiades:{s.pleiades}"))
        elif s.lonlat is not None:
            out.append(CityPosition(s, s.lonlat, "curated"))
        else:
            raise KeyError(f"city {s.key!r}: Pleiades place {s.pleiades} not in the extract")
    return out


def auto_cities(
    places: Any,
    projection: Projection,
    *,
    exclude_near: Sequence[CityPosition] = (),
    min_distance: float = 25_000.0,
    types: frozenset[str] = AUTO_TYPES,
    periods: frozenset[str] = AUTO_PERIODS,
    size: str = "town",
) -> list[CityPosition]:
    """Towns proposed by Pleiades: places with a feature type in ``types``, a precise
    location and a period in ``periods``, at least ``min_distance`` (planar metres) from
    ``exclude_near`` and from each other (id order wins). Keys ``p<id>``."""
    table, meta = _places(places)
    taken = [projection.forward([c.lonlat])[0] for c in exclude_near]
    out: list[CityPosition] = []
    for k in range(len(table)):
        m = meta[k]
        if table["precise"][k] < 1 or not (set(m["feature_types"]) & types):
            continue
        if not set(m["periods"]) & periods:
            continue
        g = table.geometries[k]
        lonlat = (float(g.x), float(g.y))
        xy = projection.forward([lonlat])[0]
        if any(math.dist(xy, t) < min_distance for t in taken):
            continue
        pid = int(table["id"][k])
        name = str(m["title"]).split("/")[0].strip() or f"Pleiades {pid}"
        spec = CitySpec(f"p{pid}", name, pid, size, note="Pleiades auto-selection")
        out.append(CityPosition(spec, lonlat, f"pleiades:{pid}"))
        taken.append(xy)
    return out


def city_radius(population: float, density: float = 15_000e-6, min_radius: float = 500.0) -> float:
    """``max(min_radius, sqrt(population / (π density)))`` in metres (``density`` in
    persons per m²)."""
    return max(min_radius, math.sqrt(max(population, 0.0) / (math.pi * density)))


def city_layer(
    cities: Sequence[CityPosition],
    projection: Projection,
    *,
    density: float = 15_000e-6,
    min_radius: float = 500.0,
    vertices: int = 24,
    scale: float = 1.0,
) -> AreaLayer:
    """The area layer of ``cities`` (see the module docstring; ``scale`` multiplies every
    population estimate)."""
    if not cities:
        return AreaLayer(tol=10.0)
    xy = projection.forward([c.lonlat for c in cities])
    pops = np.array([c.spec.estimate * scale for c in cities])
    radii = np.array([city_radius(p, density, min_radius) for p in pops])
    if len(cities) > 1:
        d = np.hypot(*(xy[:, None, :] - xy[None, :, :]).transpose(2, 0, 1))
        np.fill_diagonal(d, np.inf)
        radii = np.minimum(radii, 0.45 * d.min(axis=1))
    if (radii <= 0).any():
        bad = [cities[int(k)].spec.key for k in np.flatnonzero(radii <= 0)]
        raise ValueError(f"cities at the same position: {bad}")
    ang = np.linspace(0.0, 2 * math.pi, vertices, endpoint=False)
    areas: dict[Any, Polyline] = {}
    props: dict[Any, Mapping[str, float]] = {}
    keys: set[str] = set()
    for c, (x, y), r, p in zip(cities, xy.tolist(), radii.tolist(), pops.tolist(), strict=True):
        if c.spec.key in keys:
            raise ValueError(f"duplicate city key {c.spec.key!r}")
        keys.add(c.spec.key)
        fid = feature_id("city", c.spec.key)
        areas[fid] = Polyline(
            np.column_stack([x + r * np.cos(ang), y + r * np.sin(ang)]), closed=True
        )
        prop = {
            "population": p,
            "pleiades": float(c.spec.pleiades or 0),
            "lon": c.lonlat[0],
            "lat": c.lonlat[1],
        }
        if c.spec.founded is not None:
            prop["founded"] = float(c.spec.founded)
        if c.spec.abandoned is not None:
            prop["abandoned"] = float(c.spec.abandoned)
        props[fid] = prop
    return AreaLayer(areas, tol=min(float(radii.min()) / 20.0, 50.0), properties=props)
