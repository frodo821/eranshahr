"""Historical polities on the globe, 0-200 CE (G5, ``docs/global.md`` §4.5, §6 G5): the
regional historical mode (P6c, ``docs/p6-borders.md`` §12.7) on the global mesh, on top of
the global production and population of G4 (:mod:`scenarios.world`).

    from scenarios.world import WorldMembers
    from scenarios.world_borders import WorldHistorical
    sim = WorldMembers(WorldHistorical)(seed=0)   # 0 -> 200 CE
    sim.run()

- **units** (:func:`world_units`): node-set units (``features.node_units``: the global
  sphere has no plane for a ``PartitionLayer``; the historical mode never moves a unit's
  geometry). Seeds (§4.5): the Reba et al. (2016) cities of the period first (NC-SA,
  local use only), then the land node farthest from every seed relative to a spacing of
  150-250 km that shrinks with HYDE's population density at the start
  (``features.node_units.SeedSpacing``, :class:`UnitParams`); land nodes go to the seed
  cheapest to reach over the terrain routing graph, water (land fraction below 0.5) is one
  unit per water body;
- **timeline** (:func:`world_history`): every Cliopatria v0.2.2 (CC BY 4.0) row of the
  period, each name its own polity (:func:`crosswalk`: an ASCII slug of the name; one id
  through a name, as the dataset's "Han Dynasty" for the Western and the Eastern Han),
  assigned to the units by majority of land-weighted node mass (the nodes' longitude and
  latitude in the rows' polygons), ``polity:none`` where no polity covers half a unit;
  the relations of the dataset (the Han-Xiongnu alliance); corrected by the cited events
  :data:`CURATED` only where the dataset's dates are off by more than its own break
  spacing;
- **polities** (:func:`records`): every polity with the same placeholder properties
  (:data:`POLITY_PROPERTIES`, the P4 empire's; not fitted). No polity is ``external``
  (``docs/global.md`` §4.6 4: on the globe every polity is whole);
- **client relations** (:data:`CURATED_RELATIONS`, cited): the Protectorate of the
  Western Regions, a separate polity in Cliopatria from 117, is a client of the Han;
- **scenario** (:class:`WorldHistorical`): :class:`~scenarios.world.WorldBaseline` with
  ``HistoricalBorders`` replaying the timeline and the polity system (taxes and soldiers,
  a diagnostic here: no war; trade stays off on the globe, owner's decision 2026-12-17).
  The polities' ``tech`` is 1, as the economy's default, and ``cession_flight`` is 0: the
  polities sit on top of G4's economy without changing it. One epidemic: the **Antonine
  plague** (:func:`antonine_plague`, 165-180, in the Roman Empire's units of each year;
  cumulative mortality drawn per member from :data:`ANTONINE_MORTALITY`), through the
  regional mechanism (``systems.demography.MortalityShock``).

Dates marked 要確認 are not verified against the cited sources.
"""

from __future__ import annotations

import dataclasses
import re
import unicodedata
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar, Final, cast

import numpy as np
import shapely

from eranshahr.core.provenance import Source, SourceKind
from eranshahr.core.uncertain import Param, Uniform
from eranshahr.data import DataPaths
from eranshahr.data.borders import (
    CuratedEvent,
    HistoricalPlan,
    Timeline,
    TimelineRow,
    ownership_timeline,
    timeline_relations,
    timeline_rows,
)
from eranshahr.data.sources.cliopatria import Cliopatria, CliopatriaRow, cliopatria_rows
from eranshahr.data.world_area import world_routing_graph
from eranshahr.engine.system import System
from eranshahr.features.base import FeatureLayer
from eranshahr.features.ids import FeatureId, feature_id
from eranshahr.features.node_units import (
    NodeUnits,
    SeedSpacing,
    node_units,
    weighted_farthest_seeds,
)
from eranshahr.features.partition import PartitionLayer
from eranshahr.layers.names import LAND_FRACTION, POPULATION_DENSITY
from eranshahr.mesh.assembly import lumped_mass_vector
from eranshahr.scenario.dsl import Params
from eranshahr.space.sphere import unit_to_lonlat
from eranshahr.state.borders import PolityRecord, PolityState, Relation, Suppression
from eranshahr.systems import HistoricalBorders, MortalityShock, PolityParams, PolitySystem
from scenarios.world import PERIOD, WorldBaseline, WorldInputs, data_key

__all__ = [
    "CROSSWALK_OVERRIDES",
    "CURATED",
    "HAN",
    "POLITY_PROPERTIES",
    "TIMELINE_PERIOD",
    "TRUNG",
    "XIN",
    "UnitParams",
    "WorldHistorical",
    "WorldHistory",
    "crosswalk",
    "curated_events",
    "polity_slug",
    "records",
    "world_history",
    "world_units",
]

TIMELINE_PERIOD: Final = (PERIOD[0], PERIOD[1] + 1.0)
"""The timeline's span (the end exclusive: the run's last year, 200, is inside)."""

_HIST = SourceKind.HISTORICAL


def polity_slug(name: str) -> FeatureId:
    """``polity:<slug>``: the name without accents, lower case, runs of other characters
    as ``_`` (``"Trưng sisters"`` -> ``polity:trung_sisters``)."""
    ascii_ = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    slug = re.sub(r"[^a-z0-9]+", "_", ascii_.lower()).strip("_")
    if not slug:
        raise ValueError(f"no slug for polity name {name!r}")
    return feature_id("polity", slug)


HAN: Final = polity_slug("Han Dynasty")
XIN: Final = polity_slug("Xin Dynasty")
TRUNG: Final = polity_slug("Trưng sisters")
ROME: Final = polity_slug("Roman Empire")
WESTERN_REGIONS: Final = polity_slug("Protectorate of the Western Regions")

CROSSWALK_OVERRIDES: Final[Mapping[str, FeatureId | None]] = {}
"""Cliopatria names mapped by hand (``None`` drops a name); every other name is its own
polity (:func:`polity_slug`). Empty in G5: the dataset's names of 0-200 CE are distinct
states (Xin is Wang Mang's dynasty, not the Han; the Kushan empire is not the Yuezhi;
the Southern Xiongnu split from the Xiongnu in 48), so nothing is merged."""


def crosswalk(
    rows: Sequence[CliopatriaRow], overrides: Mapping[str, FeatureId | None] = CROSSWALK_OVERRIDES
) -> dict[str, FeatureId | None]:
    """Every polity name of ``rows`` -> its id (``overrides`` first, else
    :func:`polity_slug`); ``ValueError`` if two names fall on one slug."""
    out: dict[str, FeatureId | None] = {}
    seen: dict[FeatureId, str] = {}
    for r in rows:
        if r.type == "RELATION" or r.name in out:
            continue
        pid = overrides[r.name] if r.name in overrides else polity_slug(r.name)
        if pid is not None and r.name not in overrides:
            other = seen.get(pid)
            if other is not None and other != r.name:
                raise ValueError(f"{r.name!r} and {other!r} share the id {pid}")
            seen[pid] = r.name
        out[r.name] = pid
    return out


POLITY_PROPERTIES: Final[Mapping[str, float]] = {
    "tech": 1.0,
    "tax_rate": 1.0,
    "trade_tax_rate": 0.05,
    "mobilization": 0.01,
    "soldier_cost": 1500.0,
    "military_quality": 1.0,
}
"""【仮置】 The properties of every polity: the P4 empire's (``scenarios.sasanian``
``POLITY_PROPERTIES``, as P6c gives every polity), not fitted. ``tech`` 1 leaves the
economy as in G4. Override per polity with ``WorldHistorical(properties=...)``."""


def records(
    polities: Sequence[FeatureId],
    properties: Mapping[FeatureId, Mapping[str, float]] | None = None,
) -> dict[FeatureId, PolityRecord]:
    """A record per polity: :data:`POLITY_PROPERTIES` updated by ``properties[polity]``.
    A record ``external`` or with ``external_strength`` is refused with a warning (on the
    globe every polity is whole, ``docs/global.md`` §4.6 4)."""
    out: dict[FeatureId, PolityRecord] = {}
    for pid in sorted(set(polities)):
        props = {**POLITY_PROPERTIES, **dict((properties or {}).get(pid, {}))}
        if "external_strength" in props:
            warnings.warn(
                f"{pid}: external_strength is not used on the globe (docs/global.md §4.6 4)",
                stacklevel=2,
            )
            props.pop("external_strength")
        out[pid] = PolityRecord(pid, props)
    return out


# ----------------------------------------------------------------------------- curated


@dataclass(frozen=True)
class _Event:
    """A curated event (``data.borders.CuratedEvent``) with its region as a lon/lat ring."""

    name: str
    year: float
    until: float
    ring: tuple[tuple[float, float], ...]
    to: FeatureId | None
    from_: tuple[FeatureId, ...]
    citation: str
    detail: str
    operation: str = "treaty"
    kind: str = "cession"


_CHINA: Final = ((70.0, 15.0), (135.0, 15.0), (135.0, 50.0), (70.0, 50.0))
"""Coarse ring of all the Han and Xin lands, the Western Regions (Tarim) and Lelang
(Korea) included (the ``from_`` filter picks the units)."""
_JIAOZHI: Final = ((102.0, 15.0), (110.0, 15.0), (110.0, 24.0), (102.0, 24.0))
"""Jiaozhi, Jiuzhen and Rinan (northern Vietnam and the Guangxi coast)."""

CURATED: Final[tuple[_Event, ...]] = (
    _Event(
        "Xin proclaimed 9",
        6.0,
        9.0,
        _CHINA,
        None,
        (XIN,),
        "Hanshu 99A (Wang Mang zhuan); Bielenstein 1986, in Twitchett & Loewe (eds.), "
        "The Cambridge History of China 1, 223-232 (要確認)",
        "Wang Mang was regent (acting emperor from 6) and proclaimed the Xin dynasty in "
        "January 9; Cliopatria starts Xin in 6 (its break year): the Han owners are kept "
        "until 9",
        operation="correction",
    ),
    _Event(
        "Han restored 23",
        23.0,
        30.0,
        _CHINA,
        HAN,
        (XIN,),
        "Hou Hanshu 1 (Guangwu di ji); Bielenstein 1986, in Twitchett & Loewe (eds.), "
        "The Cambridge History of China 1, 243-256 (要確認)",
        "Wang Mang was killed in Chang'an in October 23; the Gengshi emperor of the restored "
        "Han (23-25) and Guangwu (Eastern Han, from 25) followed, the last rival regime (Gongsun "
        "Shu in Sichuan) fell in 36. Cliopatria keeps a shrinking Xin until 29: its units go to "
        "the Han in 23 (the rival regimes of 23-36 are not represented, an approximation)",
        operation="restoration",
        kind="conquest",
    ),
    _Event(
        "Trung sisters' rising suppressed 43",
        43.0,
        51.0,
        _JIAOZHI,
        None,
        (TRUNG,),
        "Hou Hanshu 24 (Ma Yuan zhuan) and 86 (Nan Man zhuan); Taylor 1983, The Birth of "
        "Vietnam, 37-41 (要確認)",
        "the Trung sisters' rising in Jiaozhi lasted from 40 until Ma Yuan crushed it in 43; "
        "Cliopatria draws their polity 43-50 (after its end): the Han owners of 42 are kept",
        operation="correction",
    ),
)
"""Cited events replacing the dataset where its dates are off by more than its break
spacing (``data.borders.CuratedEvent``; ``to=None``: the owners before the event are
kept). The regions are coarse lon/lat rings; the ``from_`` filter picks the units. Kept as
the dataset has them (within its break spacing of the literature): the Kushan empire from
30 (Kujula Kadphises, c. 30-50, 要確認), the Xiongnu split of 48 (Cliopatria: 51), the Roman
conquest of Britain from 43, the annexations of Judea (6), Cappadocia (17), Mauretania
(40-44) and Nabataea (106). Every event can be suppressed by its name."""


CURATED_RELATIONS: Final[tuple[tuple[Relation, str], ...]] = (
    (
        Relation("client", WESTERN_REGIONS, HAN, 123.0, 221.0),
        "Hou Hanshu 47 (Ban Yong zhuan) and 88 (Xiyu zhuan); Yü Ying-shih 1986, Han foreign "
        "relations, in Twitchett & Loewe (eds.), The Cambridge History of China 1, 377-462 "
        "(pages of the passage 要確認): after the Protectorate was abandoned in 107, Ban Yong "
        "was sent as Chief Clerk of the Western Regions (Xiyu zhangshi) in 123 and restored "
        "Han overlordship in the Tarim, held, loosening, until the end of the Han (220). "
        "Cliopatria draws the Protectorate as its own polity from 117: a client of the Han "
        "from 123 (owner's decision 2026-12-17), ownership unchanged",
    ),
)
"""Client relations added to the dataset's (``(relation, citation)``)."""

ANTONINE_SPAN: Final = (165.0, 180.0)
"""The Antonine plague's window: brought back by the army from Seleucia in 165, in Rome
from 166, recurrent until Marcus Aurelius' death in 180 (Duncan-Jones 1996; Harper 2017
ch. 3). The recurrence of 189 (Cassius Dio 73.14) is not included."""

ANTONINE_MORTALITY: Final = Uniform(0.07, 0.20)
"""Cumulative mortality of the Antonine plague over :data:`ANTONINE_SPAN` in the Roman
Empire, drawn once per member (uniform prior over the range where the estimates gather;
not fitted): Littman & Littman 1973 (7-10 %, pp. 253-254), Harper 2017 ("10 percent in
some regions, possibly 20 in others"); Duncan-Jones 1996 documents the disruption without
an empire-wide figure, Scheidel 2002 models Egypt after a heavy death toll (the figure
要確認). Published estimates span about 1-33 % (minimalist to maximalist); override the
class's ``params`` for a sensitivity run."""


def antonine_plague(mortality: float) -> MortalityShock:
    """The Antonine plague as a regional mortality shock: the annual rate that kills
    ``mortality`` of the population over :data:`ANTONINE_SPAN`, in the nodes of the Roman
    Empire's units of each year (the estimates are for the empire; its spread into Parthia
    and beyond is not quantified and is left out)."""
    start, end = ANTONINE_SPAN
    rate = 1.0 - (1.0 - float(mortality)) ** (1.0 / (end - start))
    return MortalityShock(
        "Antonine plague",
        start,
        end,
        rate,
        polities=(ROME,),
        detail=f"cumulative {mortality:.3f} over {start:g}-{end:g} in the Roman Empire "
        "(ANTONINE_MORTALITY: Littman & Littman 1973; Harper 2017; Duncan-Jones 1996; "
        "Scheidel 2002)",
    )


def curated_events() -> tuple[CuratedEvent, ...]:
    """:data:`CURATED` as ``CuratedEvent`` (regions in longitude/latitude)."""
    return tuple(
        CuratedEvent(
            e.name,
            e.year,
            e.until,
            shapely.Polygon(e.ring),
            e.to,
            Source(_HIST, e.citation, e.detail),
            from_=e.from_,
            detail=e.detail,
            operation=e.operation,
            kind=e.kind,
        )
        for e in CURATED
    )


# ----------------------------------------------------------------------------- units


@dataclass(frozen=True)
class UnitParams:
    """How the global units are made (:func:`world_units`)."""

    spacing: SeedSpacing = dataclasses.field(default_factory=SeedSpacing)
    """The local seed spacing (``docs/global.md`` §4.5: 150-250 km)."""
    water_below: float = 0.5
    """A node whose land fraction is below this is water (P6c: 0.5)."""
    cities: bool = True
    """The Reba et al. cities seed first (by population, largest first)."""


_UNITS: dict[tuple[int, UnitParams], NodeUnits] = {}


def _density_km2(inputs: WorldInputs, t: float) -> np.ndarray:
    area = inputs.area
    rho = np.asarray(area.layers[POPULATION_DENSITY.name].values(t, area.mesh.nodes))
    return np.clip(np.nan_to_num(rho), 0.0, None) * 1e6  # persons / m² -> / km²


def _land(inputs: WorldInputs, t: float) -> np.ndarray:
    area = inputs.area
    land = np.asarray(area.layers[LAND_FRACTION.name].values(t, area.mesh.nodes))
    return np.clip(np.nan_to_num(land), 0.0, 1.0)


def world_units(inputs: WorldInputs, params: UnitParams | None = None) -> NodeUnits:
    """The global units (module docstring), built once per process and mesh."""
    p = params or UnitParams()
    key = (id(inputs.area.mesh), p)
    if key in _UNITS and _UNITS[key].mesh is inputs.area.mesh:
        return _UNITS[key]
    area = inputs.area
    mesh = area.mesh
    t0 = PERIOD[0]
    water = _land(inputs, t0) < p.water_below
    priority = np.zeros(0, dtype=np.intp)
    if p.cities and len(inputs.cities.ids):
        nodes = inputs.cities.nodes(mesh)
        pop = np.array(
            [inputs.cities.properties(c).get("population", 0.0) for c in inputs.cities.ids]
        )
        priority = nodes[np.lexsort((np.arange(len(pop)), -pop))]
    seeds = weighted_farthest_seeds(
        mesh, ~water, _density_km2(inputs, t0), priority=priority, spacing=p.spacing
    )
    graph = world_routing_graph(area, t0)
    out = node_units(mesh, graph, seeds, water=water)
    _UNITS[key] = out
    return out


# ----------------------------------------------------------------------------- timeline


@dataclass(frozen=True, eq=False)
class WorldHistory:
    """Everything the global historical mode needs (:func:`world_history`)."""

    units: NodeUnits
    cliopatria: tuple[CliopatriaRow, ...]
    crosswalk: Mapping[str, FeatureId | None]
    rows: tuple[TimelineRow, ...]
    raw: Timeline
    plan_base: HistoricalPlan
    weight: np.ndarray
    lonlat: np.ndarray
    key: str = ""
    """The cache key of the Cliopatria product read (an ensemble's ``inputs``)."""

    @property
    def timeline(self) -> Timeline:
        """The corrected timeline (no counterfactual)."""
        return self.plan_base.timeline()

    @property
    def relations(self) -> tuple[Relation, ...]:
        return self.plan_base.relations

    def plan(
        self, properties: Mapping[FeatureId, Mapping[str, float]] | None = None
    ) -> HistoricalPlan:
        """The plan with the records of ``properties`` (default: the placeholders)."""
        if not properties:
            return self.plan_base
        return dataclasses.replace(self.plan_base, records=records(self._polities(), properties))

    def _polities(self) -> list[FeatureId]:
        return [v for v in set(self.crosswalk.values()) if v is not None]


_HISTORY: dict[tuple[int, UnitParams, str, str], WorldHistory] = {}


def world_history(
    inputs: WorldInputs,
    params: UnitParams | None = None,
    paths: DataPaths | None = None,
) -> WorldHistory:
    """Units, the Cliopatria rows of the period (lon/lat), the raw and corrected
    timelines over :data:`TIMELINE_PERIOD` and the dataset's relations. Built once per
    process, mesh and data directories (``paths``, else the ones ``inputs`` were read
    from, else the default). ``FileNotFoundError`` if Cliopatria is not downloaded."""
    p = params or UnitParams()
    paths = paths or inputs.paths or DataPaths.default()
    key = (id(inputs.area.mesh), p, *data_key(paths))
    if key in _HISTORY and _HISTORY[key].units.mesh is inputs.area.mesh:
        return _HISTORY[key]
    source = Cliopatria()
    product = source.extract(paths, "polities", (-180.0, -90.0, 180.0, 90.0), TIMELINE_PERIOD)
    raw_rows = cliopatria_rows(product)
    cw = crosswalk(raw_rows)
    units = world_units(inputs, p)
    mesh = inputs.area.mesh
    rows = timeline_rows(raw_rows, cw, lambda a: a, period=TIMELINE_PERIOD)
    lonlat = unit_to_lonlat(mesh.nodes)
    weight = np.asarray(lumped_mass_vector(mesh)) * _land(inputs, PERIOD[0])
    layer = cast(PartitionLayer, units)  # node-set units: the read-only API (module docstring)
    raw = ownership_timeline(
        layer,
        mesh,
        rows,
        period=TIMELINE_PERIOD,
        weight=weight,
        nodes=lonlat,
        source=Source(_HIST, f"cliopatria {source.version}", "unit ownership by majority"),
    )
    polities = [v for v in set(cw.values()) if v is not None]
    plan = HistoricalPlan(
        raw,
        curated_events(),
        layer,
        mesh,
        weight,
        records(polities),
        (*timeline_relations(raw_rows, cw), *(r for r, _ in CURATED_RELATIONS)),
        nodes=lonlat,
    )
    out = WorldHistory(units, raw_rows, cw, rows, raw, plan, weight, lonlat, product.key)
    _HISTORY[key] = out
    return out


# ----------------------------------------------------------------------------- scenario


class WorldHistorical(WorldBaseline):
    """The global historical mode (module docstring). ``until``: a branch point (the
    changes from then on are dropped, for G6); ``suppress``: curated event or dataset
    break names, or ``state.borders.Suppression``; ``properties``: per-polity overrides of
    :data:`POLITY_PROPERTIES`; ``units``: :class:`UnitParams`."""

    params: ClassVar[dict[str, Param]] = {"antonine_mortality": ANTONINE_MORTALITY}
    unit_params: ClassVar[UnitParams] = UnitParams()

    def __init__(
        self,
        inputs: WorldInputs | None = None,
        *,
        units: UnitParams | None = None,
        until: float | None = None,
        suppress: Sequence[str | Suppression] = (),
        properties: Mapping[FeatureId, Mapping[str, float]] | None = None,
        paths: DataPaths | None = None,
    ) -> None:
        super().__init__(inputs)
        self.units = units or type(self).unit_params
        self.until = until
        self.suppress = tuple(suppress)
        self.properties = properties
        self.paths = paths

    @classmethod
    def input_keys(cls, inputs: WorldInputs) -> dict[str, Any]:
        """The Cliopatria product's cache key (the timeline the mode replays)."""
        return {"timeline": world_history(inputs, cls.unit_params).key}

    def history(self) -> WorldHistory:
        if self.inputs is None:
            raise ValueError("the historical mode needs the world inputs")
        return world_history(self.inputs, self.units, self.paths)

    def features(self, base: Mapping[str, FeatureLayer], p: Params) -> Mapping[str, FeatureLayer]:
        out = dict(super().features(base, p))
        if self.inputs is not None:
            out["polities"] = cast(FeatureLayer, self.history().units)
        return out

    def system_params(self, p: Params) -> dict[str, Any]:
        sp = super().system_params(p)
        sp["polity"] = PolityParams()
        m = float(p["antonine_mortality"]) if "antonine_mortality" in p else 0.0
        if m > 0:
            d = sp["demography"]
            sp["demography"] = dataclasses.replace(d, shocks=(*d.shocks, antonine_plague(m)))
        return sp

    def systems(self, p: Params) -> Sequence[System | str]:
        base = super().systems(p)
        if self.inputs is None:
            return base
        sp = self.system_params(p)
        borders = HistoricalBorders(
            plan=self.history().plan(self.properties), until=self.until, suppress=self.suppress
        )
        return (borders, *base, PolitySystem(sp["polity"]))

    def polities(self, units: FeatureLayer | None, p: Params) -> PolityState | None:
        if self.inputs is None:
            return None
        return self.history().plan(self.properties).initial()
