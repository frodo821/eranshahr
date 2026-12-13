"""Metrics of historical borders (P6c, ``docs/p6-borders.md`` §8.1).

- :func:`ownership_iou`: per polity, the intersection over union of the area its units
  cover and the area the dataset's polygons give it (both inside the study domain). In
  historical mode this is the **representation error floor**: units are assigned by
  majority, so they cannot follow the polygons exactly; it is reported, not tuned;
- :func:`iou_series`: :func:`ownership_iou` at several years;
- :func:`area_by_polity` and :func:`series_by_polity`: area and population per polity
  through time from a run's ``borders`` and ``polity`` tables;
- :func:`first_holding_time`, :func:`first_losing_time` and :func:`event_timing_errors`:
  when a set of units passed to (or left) a polity, in a timeline or a run's history,
  against a reference date.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import shapely

from eranshahr.features.ids import FeatureId, parse_id
from eranshahr.state.borders import UNOWNED

__all__ = [
    "area_by_polity",
    "event_timing_errors",
    "first_holding_time",
    "first_losing_time",
    "iou_series",
    "ownership_iou",
    "series_by_polity",
]


def ownership_iou(
    units: Any,
    owners: Mapping[FeatureId, FeatureId],
    rows: Sequence[Any],
    year: float,
    domain: Any,
) -> dict[FeatureId, float]:
    """IoU per polity at ``year`` (see the module docstring). ``units``: the units layer;
    ``owners``: unit -> polity; ``rows``: ``data.borders.TimelineRow`` (planar);
    ``domain``: the study domain's polygon. Polities in either side; ``UNOWNED`` is left
    out. A polity with neither area has no entry."""
    model: dict[FeatureId, list[Any]] = {}
    for u, p in owners.items():
        if p != UNOWNED:
            model.setdefault(p, []).append(units.geometry(u))
    data: dict[FeatureId, list[Any]] = {}
    for r in rows:
        if r.valid_in(year):
            data.setdefault(r.polity, []).append(r.geometry)
    out: dict[FeatureId, float] = {}
    for p in sorted(set(model) | set(data)):
        a = shapely.union_all(model.get(p, [])) if p in model else shapely.Polygon()
        b = (
            shapely.intersection(shapely.union_all(data[p]), domain)
            if p in data
            else shapely.Polygon()
        )
        union = shapely.union(a, b).area
        if union > 0:
            out[p] = float(shapely.intersection(a, b).area / union)
    return out


def iou_series(
    units: Any,
    owners_at: Any,
    rows: Sequence[Any],
    years: Iterable[float],
    domain: Any,
) -> dict[float, dict[FeatureId, float]]:
    """:func:`ownership_iou` at each of ``years``; ``owners_at(t)`` gives the owners in
    force at ``t`` (e.g. ``Timeline.owner_at`` or ``lambda t: history.at(t).owner``)."""
    return {float(y): ownership_iou(units, owners_at(y), rows, y, domain) for y in sorted(years)}


def area_by_polity(
    borders_rows: Iterable[Mapping[str, Any]],
    unit_area: Mapping[str, float],
    *,
    by: str = "controller",
) -> dict[tuple[float, str], float]:
    """``(t, polity) -> area`` summed over the units each polity holds (``by``:
    ``owner`` or ``controller``) in a run's ``borders`` table rows; ``unit_area`` by unit
    id (str)."""
    out: dict[tuple[float, str], float] = {}
    for r in borders_rows:
        key = (float(r["t"]), str(r[by]))
        out[key] = out.get(key, 0.0) + float(unit_area[str(r["unit"])])
    return out


def series_by_polity(
    borders_rows: Iterable[Mapping[str, Any]],
    polity_rows: Iterable[Mapping[str, Any]],
    unit_area: Mapping[str, float],
) -> dict[str, dict[str, list[float]]]:
    """Per polity, the time series ``{"t", "area", "population"}`` (area by controlled
    units, population from the ``polity`` table; 0 where a polity has no row)."""
    area = area_by_polity(borders_rows, unit_area)
    pop: dict[tuple[float, str], float] = {}
    for r in polity_rows:
        pop[(float(r["t"]), str(r["polity"]))] = float(r["population"])
    times = sorted({t for t, _ in area} | {t for t, _ in pop})
    polities = sorted({p for _, p in area} | {p for _, p in pop})
    return {
        p: {
            "t": list(times),
            "area": [area.get((t, p), 0.0) for t in times],
            "population": [pop.get((t, p), 0.0) for t in times],
        }
        for p in polities
    }


def first_holding_time(
    times: Sequence[float],
    owners: Sequence[Mapping[FeatureId, FeatureId]],
    units: Iterable[FeatureId],
    polity: FeatureId,
    *,
    after: float = -math.inf,
    fraction: float = 0.5,
) -> float | None:
    """The first of ``times`` (``>= after``) at which ``polity`` holds at least
    ``fraction`` of ``units`` (by count) in ``owners`` (aligned with ``times``), or
    ``None``."""
    us = [parse_id(u) for u in units]
    if not us:
        raise ValueError("no units")
    p = parse_id(polity)
    for t, own in zip(times, owners, strict=True):
        if t < after:
            continue
        if sum(own[u] == p for u in us) >= fraction * len(us):
            return float(t)
    return None


def first_losing_time(
    times: Sequence[float],
    owners: Sequence[Mapping[FeatureId, FeatureId]],
    units: Iterable[FeatureId],
    polity: FeatureId,
    *,
    after: float = -math.inf,
    fraction: float = 0.5,
) -> float | None:
    """The first of ``times`` (``>= after``) at which ``polity`` holds less than
    ``fraction`` of ``units`` (by count), or ``None``."""
    us = [parse_id(u) for u in units]
    if not us:
        raise ValueError("no units")
    p = parse_id(polity)
    for t, own in zip(times, owners, strict=True):
        if t < after:
            continue
        if sum(own[u] == p for u in us) < fraction * len(us):
            return float(t)
    return None


def event_timing_errors(
    observed: Mapping[str, float | None], reference: Mapping[str, float]
) -> dict[str, float]:
    """``observed - reference`` per event named in both (NaN where not observed)."""
    return {
        name: (math.nan if observed[name] is None else float(observed[name]) - ref)  # type: ignore[arg-type]
        for name, ref in sorted(reference.items())
        if name in observed
    }
