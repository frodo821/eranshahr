"""Historical borders of the Sasanian study area, 200-700 CE (P6c, ``docs/p6-borders.md``
§3.4, §3.5).

- **units** (:func:`units`): administrative units made by the region-neutral generator
  (``features.units``) from settlements: the curated cities first, then the Pleiades
  places attested in the period, at least :data:`D_SEED` apart; travel cost from the
  run's routing graph at the start (terrain, rivers, roads); water where the land
  fraction is below 0.5;
- **timeline** (:func:`history_data`): Cliopatria v0.2.2 (CC BY 4.0) mapped by
  :data:`CROSSWALK` and assigned to the units by majority (weight: area x land
  fraction), corrected by the cited events :data:`CURATED` where the dataset's dates are
  known to be off;
- **polities** (:func:`records`): one record per polity id with the P4 empire properties
  (:data:`~scenarios.sasanian.POLITY_PROPERTIES`), client kingdoms as separate polities
  with their :data:`CLIENTS` relations to their overlord; Rome and the Rashidun
  caliphate are ``external`` (their main body lies outside the study area) with an
  assumed ``external_strength`` (scenario parameters :data:`EXTERNAL_PARAMS`);
- **scenario** (:class:`Historical`): the P4 baseline with ``HistoricalBorders`` replaying
  the timeline, the border state from the ``polities`` hook;
- **model** (P6d, :class:`Modelled`, :class:`ModelledOutcomes`): the timeline until a
  branch point (300), then the border model (``systems.border_model``) fights the wars of
  :func:`model_wars` (the Roman-Persian wars of the P4 baseline and the Arab conquest, all
  assumptions; the Rashidun enter through the units the timeline first gives them),
  with the frontier fortresses :data:`FORTRESSES`; ``ModelledOutcomes`` makes the
  treaties follow the historical outcomes (:data:`WAR_OUTCOMES`), the units still chosen
  by the model. All model parameters at their defaults (not fitted).

Dates and extents marked 要確認 are not verified against the cited sources.
"""

from __future__ import annotations

import weakref
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, ClassVar, Final

import numpy as np
import shapely

from eranshahr.core.provenance import Source, SourceKind
from eranshahr.core.time import ce
from eranshahr.core.uncertain import Param, Uniform
from eranshahr.data import DataPaths, StudyArea
from eranshahr.data.borders import (
    CuratedEvent,
    HistoricalPlan,
    Timeline,
    TimelineRow,
    ownership_timeline,
    timeline_relations,
    timeline_rows,
)
from eranshahr.data.cities import locate
from eranshahr.data.sources.cliopatria import Cliopatria, cliopatria_rows
from eranshahr.data.sources.pleiades import arrays_of, place_meta
from eranshahr.data.vector import VectorTable
from eranshahr.engine.system import System
from eranshahr.features.base import FeatureLayer
from eranshahr.features.ids import FeatureId, feature_id
from eranshahr.features.partition import PartitionLayer
from eranshahr.features.units import thin_seeds, units_from_seeds
from eranshahr.layers.names import LAND_FRACTION
from eranshahr.mesh.assembly import lumped_mass_vector
from eranshahr.scenario.dsl import Params
from eranshahr.space.projection import SASANIAN_LONLAT_BOUNDS, Projection
from eranshahr.state.borders import (
    BorderChange,
    PolityRecord,
    PolityState,
    Relation,
    Suppression,
    suppress_actor,
)
from eranshahr.state.polity import War
from eranshahr.systems import (
    ONSET_TERMS,
    BorderModel,
    BorderModelParams,
    HistoricalBorders,
    MortalityShock,
)
from scenarios.sasanian import (
    PERIOD,
    POLITY_PROPERTIES,
    ROME,
    SASANIANS,
    WARS,
    Baseline,
    simulate,
)
from scenarios.sasanian_cities import CITIES

__all__ = [
    "ARAB_CONQUEST",
    "CAPITALS",
    "CLIENTS",
    "CROSSWALK",
    "CURATED",
    "D_SEED",
    "EXTERNAL_PARAMS",
    "FORTRESSES",
    "MATERIAL_RECOVERY_YEARS",
    "NO_ARAB_CONQUEST",
    "ONSET_PARAMS",
    "PRE_MODERN_FIELD_SHARE",
    "ROME_PERSIA_BEFORE",
    "TRADE_BORDER_COST",
    "TRADE_WAR_CLOSURE",
    "WAR_OUTCOMES",
    "Historical",
    "HistoryData",
    "Modelled",
    "ModelledOnset",
    "ModelledOnsetNoClaims",
    "ModelledOnsetNoFitness",
    "ModelledOnsetNoFood",
    "ModelledOnsetNoLength",
    "ModelledOnsetNoParity",
    "ModelledOnsetNoRivalry",
    "ModelledOnsetNoShift",
    "ModelledOnsetNoSteppe",
    "ModelledOnsetNoWeakness",
    "ModelledOnsetProduct",
    "ModelledOnsetWearyFull",
    "ModelledOnsetWearyStake",
    "ModelledOnsetWearyTerms",
    "ModelledOutcomes",
    "entry_units",
    "history_data",
    "model_wars",
    "records",
    "units",
    "units_at",
]


def _p(key: str) -> FeatureId:
    return feature_id("polity", key)


PARTHIANS: Final = _p("parthian")
RASHIDUN: Final = _p("rashidun")
UMAYYADS: Final = _p("umayyad")
LAKHMIDS: Final = _p("lakhmid")
GHASSANIDS: Final = _p("ghassanid")
ARMENIA: Final = _p("armenia")

CROSSWALK: Final[Mapping[str, FeatureId | None]] = {
    "Roman Empire": ROME,
    "Eastern Roman Empire": ROME,
    "Byzantine Empire": ROME,
    "Sasanian Empire": SASANIANS,
    "Parthian Empire": PARTHIANS,
    "Rashidun Caliphate": RASHIDUN,
    "Umayyad Caliphate": UMAYYADS,
    "Abbasid Caliphate": _p("abbasid"),
    "Lakhmid Kingdom": LAKHMIDS,
    "Ghassanids": GHASSANIDS,
    "Kingdom of Armenia": ARMENIA,
    "Kingdom of Osroene": _p("osroene"),
    "Kingdom of Gordyene": _p("gordyene"),
    "Kingdom of Adiabene": _p("adiabene"),
    "Palmyrene Empire": _p("palmyra"),
    "Hephthalites": _p("hephthalite"),
    "Hunnic Empire": _p("hun"),
    "Kidarites": _p("kidarite"),
    "Dabuyid Dynasty": _p("dabuyid"),
    "Western Göktürks": _p("western_turk"),
    "Balasagan": _p("balasagan"),
    "Caucasian Albania": _p("albania"),
    "Indo-Scythians": _p("indo_scythian"),
}
"""Cliopatria names -> polity ids. One id for Rome through its renamings (Roman, Eastern
Roman, Byzantine: Wikidata Q2277 and Q12544); the Umayyads are a polity of their own
(successor of the Rashidun caliphate); client kingdoms are polities of their own."""

D_SEED: Final = 50_000.0
"""Least distance (m) between the settlements that seed units (design: 50-100 km)."""

EXTERNAL_PARAMS: Final[Mapping[str, Param]] = {
    "rome_external_strength": Uniform(10_000.0, 40_000.0),
    "rashidun_external_strength": Uniform(10_000.0, 40_000.0),
}
"""Assumed soldiers (strength units: ``military_quality`` x soldiers) the external
polities bring from outside the study area. Rome: the eastern field army of the magister
militum per Orientem, c. 20,000 around 400 (Treadgold 1995, *Byzantium and Its Army*,
要確認) with reinforcements in the great wars; the Rashidun: the Arab armies at
al-Qadisiyya and Nahavand, estimates 6,000-30,000 (要確認). Uniform over a wide range
because the figures are uncertain; recorded in the ``polity`` table and used by the border
model (P6d: the control potential from the domain boundary, the contest balance of the
onset and the beliefs, the casualty denominator; ``docs/model-description.md`` §15)."""

_HIST = SourceKind.HISTORICAL

CLIENTS: Final[tuple[Relation, ...]] = (
    Relation("client", ARMENIA, ROME, ce(299), ce(363)),
    Relation("client", ARMENIA, SASANIANS, ce(387), ce(428)),
    Relation("client", LAKHMIDS, SASANIANS, ce(270), ce(602)),
    Relation("client", GHASSANIDS, ROME, ce(529), ce(584)),
)
"""Client kingdoms and their overlords: Armenia a Roman client from the Peace of Nisibis
(299) until Jovian's treaty abandoned it (363; Ammianus 25.7.12); Persarmenia under its
Arsacid kings a Sasanian client from the partition (387, the year is disputed: 384-387,
要確認) until the kingship ended (428); the Lakhmids of al-Hira Sasanian clients until
Khosrow II deposed al-Nu'man III (602; the start, under Imru' al-Qais or earlier,
要確認 — taken as the first Cliopatria row, 270); the Ghassanids Roman clients from
al-Harith's phylarchate over the Arab allies (529, Procopius, *Wars* 1.17.47) until the
federation was broken up (584, 要確認)."""


def _region(projection: Projection, ring: Sequence[tuple[float, float]]) -> Any:
    return shapely.Polygon(projection.forward(list(ring)))


HUNS: Final = _p("hun")
ADIABENE: Final = _p("adiabene")
UNCLAIMED_UNITS: Final = feature_id("polity", "none")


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
    after: float | None = None


_UPPER_MESOPOTAMIA_EAST: Final = (
    (41.0, 36.2), (42.6, 36.0), (44.4, 36.9), (44.4, 38.2), (42.6, 38.6), (41.5, 38.4),
    (41.2, 37.4),
)  # fmt: skip
_WEST: Final = ((38.0, 33.0), (43.0, 33.0), (43.0, 37.0), (47.5, 38.5), (47.5, 41.0), (38.0, 41.0))
_SAWAD: Final = ((43.0, 31.0), (46.8, 31.0), (46.8, 34.6), (43.0, 34.6))
_JIBAL: Final = ((45.8, 33.0), (49.5, 33.0), (50.6, 35.6), (48.2, 36.6), (45.8, 35.6))
_EAST: Final = (
    (50.0, 30.0), (51.0, 28.3), (52.5, 27.3), (54.5, 26.4), (56.0, 26.9), (57.2, 25.0),
    (62.5, 25.0), (62.5, 40.5), (57.0, 40.5), (54.5, 37.0), (53.0, 35.0), (52.3, 32.0),
    (51.5, 31.0),
)  # fmt: skip
"""Fars, Kerman, Sistan, Khurasan; the southern edge follows the Iranian coast of the
Gulf (Bahrayn and Mazun, on the Arabian side, fell in 633)."""
_KHURASAN: Final = ((57.5, 33.5), (62.5, 33.5), (62.5, 40.5), (57.5, 40.5))

CURATED: Final[tuple[_Event, ...]] = (
    _Event(
        "Nisibis Roman 299-363",
        ce(299),
        ce(371),
        ((40.9, 36.8), (41.8, 36.8), (41.8, 37.3), (40.9, 37.3)),
        ROME,
        (ADIABENE,),
        "Petrus Patricius fr. 14; Dodgeon & Lieu 1991, The Roman Eastern Frontier I, 131-133 "
        "(要確認)",
        "the peace of 299 (Nisibis the place of exchange) leaves Nisibis Roman until 363; "
        "Cliopatria gives its unit to the Kingdom of Adiabene until 370 (a dataset artefact). "
        "The span runs to 371, the dataset's own cession, so that Jovian's treaty (a later "
        "event, which wins) takes Nisibis from Rome in 363",
    ),
    _Event(
        "Jovian's treaty 363",
        ce(363),
        ce(371),
        _UPPER_MESOPOTAMIA_EAST,
        SASANIANS,
        (ROME,),
        "Ammianus Marcellinus 25.7.9-11",
        "Jovian cedes Nisibis, Singara and the five Transtigritane regions (Arzanene, "
        "Moxoene, Zabdicene, Rehimene, Corduene); Cliopatria moves the line only in 367-371. "
        "Amida and Martyropolis stay Roman (outside the region)",
    ),
    _Event(
        "Hunnic raid 395 is no conquest",
        ce(396),
        ce(402),
        _WEST,
        None,
        (HUNS,),
        "Greatrex & Lieu 2002, The Roman Eastern Frontier II, ch. 2 (要確認)",
        "the Huns crossed the Caucasus in 395 and raided Armenia, Roman Mesopotamia and "
        "Syria; Cliopatria draws a Hunnic polity over them 396-401: the owners of 395 are "
        "kept",
        operation="correction",
    ),
    _Event(
        "Armenian kingship abolished 428",
        ce(428),
        ce(439),
        ((42.0, 37.5), (47.5, 37.5), (47.5, 41.0), (42.0, 41.0)),
        SASANIANS,
        (ARMENIA,),
        "Garsoïan 1997, in Hovannisian (ed.), The Armenian People I, 92-95 (要確認)",
        "Bahram V deposes Artashes IV; Persarmenia becomes a marzpanate (Cliopatria keeps a "
        "Kingdom of Armenia until 438)",
        operation="annexation",
        kind="union",
    ),
    _Event(
        "Treaty of 591",
        ce(591),
        ce(592),
        ((39.0, 36.8), (44.5, 36.8), (44.5, 41.0), (39.0, 41.0)),
        ROME,
        (SASANIANS,),
        "Theophylact Simocatta 4.13-5.15; Whitby 1988, The Emperor Maurice, 304 (要確認)",
        "Khosrow II, restored by Maurice, cedes Dara, Martyropolis and most of Persarmenia "
        "and Iberia in 591 (Cliopatria: 592)",
        after=ce(592),
    ),
    _Event(
        "No Lakhmid kingdom after 602",
        ce(629),
        ce(634),
        ((42.0, 28.5), (47.0, 28.5), (47.0, 33.0), (42.0, 33.0)),
        SASANIANS,
        (LAKHMIDS,),
        "Donner 1981, The Early Islamic Conquests, 169-173; Bosworth, 'Lakhmids', EI2 (要確認)",
        "after al-Nu'man III (602) al-Hira is ruled by Iyas b. Qabisa and then a Persian "
        "governor until Khalid b. al-Walid takes it (633); Cliopatria shows the Lakhmid "
        "kingdom again 629-633",
        operation="correction",
    ),
    _Event(
        "Persian occupation until the evacuation of 629",
        ce(626),
        ce(629),
        _WEST,
        None,
        (ROME,),
        "Howard-Johnston 1999, 'Heraclius' Persian campaigns', 23-26; Chronicon Paschale "
        "a. 628 (要確認)",
        "Heraclius campaigns in the Caucasus and Persia 624-628 but the Persian garrisons "
        "leave Roman Mesopotamia, Armenia and Syria only under the agreement with "
        "Shahrbaraz (Arabissus, July 629); Cliopatria returns them in 626-628",
        operation="correction",
    ),
    _Event(
        "Fall of Ctesiphon 637",
        ce(637),
        ce(638),
        _SAWAD,
        RASHIDUN,
        (SASANIANS,),
        "al-Tabari, Ta'rikh I 2431-2445 (16 AH); Donner 1981, The Early Islamic Conquests, "
        "212 (要確認)",
        "after al-Qadisiyya (636 or 637, 要確認) the Arabs take Ctesiphon in 637 (Cliopatria: 638)",
        operation="conquest",
        kind="conquest",
        after=ce(638),
    ),
    _Event(
        "Nahavand 642",
        ce(642),
        ce(644),
        _JIBAL,
        RASHIDUN,
        (SASANIANS,),
        "al-Tabari, Ta'rikh I 2596-2632 (21 AH); Kennedy 2007, The Great Arab Conquests, "
        "131-135 (要確認)",
        "the battle of Nahavand (642, 要確認 641/642) opens the Jibal: Hamadan and the "
        "Median plateau fall 642-643 (Cliopatria: 644)",
        operation="conquest",
        kind="conquest",
        after=ce(644),
    ),
    _Event(
        "Sasanian east holds 644-650",
        ce(644),
        ce(650),
        _EAST,
        SASANIANS,
        (RASHIDUN, UNCLAIMED_UNITS),
        "Kennedy 2007, 169-182; Pourshariati 2008, Decline and Fall of the Sasanian Empire, "
        "261-268 (要確認)",
        "Fars (Istakhr), Kerman, Sistan and Khurasan stay with Yazdegerd III until the "
        "campaigns of Ibn Amir in 649-650 (要確認); Cliopatria ends the empire in 643",
        operation="correction",
    ),
    _Event(
        "Yazdegerd III's last refuge 650-651",
        ce(650),
        ce(651),
        _KHURASAN,
        SASANIANS,
        (RASHIDUN, UNCLAIMED_UNITS),
        "al-Tabari, Ta'rikh I 2872-2881 (31 AH); Kennedy 2007, 182-187 (要確認)",
        "Khurasan and Merv remain the king's until his death near Merv in 651 (要確認 "
        "651/652), when the Sasanian empire ends (the last unit lost in the study area)",
        operation="correction",
    ),
)
"""Cited events replacing the dataset where its dates or extents are known to be off
(``data.borders.CuratedEvent``; ``to=None``: the owners before the event are kept). The
regions are coarse lon/lat rings; the ``from_`` and ``after`` filters pick the units.
The dataset's own 387 partition of Armenia (Roman west, Persarmenia a Sasanian client)
and its 602 annexation of the Lakhmid kingdom match the literature and are kept (its
Lakhmid rows 629-633 are corrected). Every event can be suppressed by its name
(``Historical(suppress=...)``)."""


def records(p: Params) -> dict[FeatureId, PolityRecord]:
    """The polity records: every polity of :data:`CROSSWALK` with the P4 empire
    properties (an assumption: the same fiscal and military rules for all); Rome and the
    Rashidun ``external`` with the realised ``external_strength``."""
    base = dict(POLITY_PROPERTIES[SASANIANS])
    out: dict[FeatureId, PolityRecord] = {}
    for pid in sorted({v for v in CROSSWALK.values() if v is not None}):
        props = dict(POLITY_PROPERTIES.get(pid, base))
        external = False
        if pid == ROME:
            props["external_strength"] = float(p.get("rome_external_strength", 0.0))
            external = True
        elif pid == RASHIDUN:
            props["external_strength"] = float(p.get("rashidun_external_strength", 0.0))
            external = True
        out[pid] = PolityRecord(pid, props, external=external)
    return out


# ----------------------------------------------------------------------------- units

_units_cache: weakref.WeakKeyDictionary[Any, dict[Any, PartitionLayer]] = (
    weakref.WeakKeyDictionary()
)


SEED_TYPES: Final = frozenset({"settlement", "fort", "station"})
"""Pleiades feature types of the places that seed units (the curated cities seed too)."""


def _seeds(area: StudyArea, places: Any | None) -> tuple[np.ndarray, np.ndarray]:
    """Seed points (planar) and priorities: the curated cities (2), then the Pleiades
    places of :data:`SEED_TYPES` attested in the period with a precise location (1)."""
    proj = area.projection
    city_xy = proj.forward(np.array([c.lonlat for c in locate(CITIES, places)]))
    pts = [np.asarray(city_xy, dtype=np.float64)]
    prio = [np.full(len(pts[0]), 2.0)]
    if places is not None:
        arrays = arrays_of(places)
        table, meta = VectorTable.from_arrays(arrays), place_meta(arrays)
        mn, mx, pr = (np.asarray(table[c]) for c in ("min_date", "max_date", "precise"))
        alive = (
            (np.nan_to_num(mn, nan=-np.inf) <= PERIOD[1])
            & (np.nan_to_num(mx, nan=np.inf) >= PERIOD[0])
            & (pr > 0)
            & np.array([bool(SEED_TYPES & {f.strip() for f in m["feature_types"]}) for m in meta])
        )
        if alive.any():
            ll = shapely.get_coordinates(np.asarray(table.geometries, dtype=object)[alive])
            pts.append(np.asarray(proj.forward(ll), dtype=np.float64))
            prio.append(np.ones(len(ll)))
    xy, pr_ = np.concatenate(pts), np.concatenate(prio)
    inside = area.mesh.locate(xy) >= 0
    return xy[inside], pr_[inside]


def units(area: StudyArea, places: Any | None = None) -> PartitionLayer:
    """The administrative units of the study area (see the module docstring). Cached per
    mesh."""
    per = _units_cache.setdefault(area.mesh, {})
    key = (id(places), D_SEED)
    if key in per:
        return per[key]
    sim = simulate(area, Baseline, seed=0, t0=PERIOD[0], t1=PERIOD[0] + 1.0, places=places)
    graph = sim.graph()
    mesh = area.mesh
    land = np.asarray(
        area.layers[LAND_FRACTION.name].values(PERIOD[0], mesh.sample_points), dtype=float
    )
    water = land < 0.5
    xy, prio = _seeds(area, places)
    nearest = graph.nearest_nodes(xy, mesh_only=True)
    dry = ~water[nearest]
    xy, prio = xy[dry], prio[dry]
    keep = thin_seeds(xy, D_SEED, priority=prio)
    layer = units_from_seeds(mesh, graph, xy[keep], tol=100.0, simplify=2_000.0, water=water)
    per[key] = layer
    return layer


# ----------------------------------------------------------------------------- timeline


NO_ARAB_CONQUEST: Final = suppress_actor(RASHIDUN, ce(633), successors=(UMAYYADS,))
"""The counterfactual "no Arab conquest": from 633 no unit passes to the Rashidun or
their successors, the Umayyads; the units stay with their owners (the Sasanians to the
end of the run) until P6d's border model takes over after a branch point."""


@dataclass(frozen=True, eq=False)
class HistoryData:
    """Everything the historical mode needs, built once per study area (:func:`history_data`)."""

    units: PartitionLayer
    rows: tuple[TimelineRow, ...]
    raw: Timeline
    plan_base: HistoricalPlan
    weight: np.ndarray

    @property
    def timeline(self) -> Timeline:
        """The corrected timeline (no counterfactual)."""
        return self.plan_base.timeline()

    @property
    def relations(self) -> tuple[Relation, ...]:
        return self.plan_base.relations

    def plan(self, p: Params) -> HistoricalPlan:
        """The plan with the polity records of the parameters ``p``."""
        key = tuple(sorted((k, float(v)) for k, v in p.items() if k in EXTERNAL_PARAMS))
        memo: dict[Any, HistoricalPlan] = self.__dict__.setdefault("_plans", {})
        if key not in memo:
            memo[key] = HistoricalPlan(
                self.raw,
                self.plan_base.events,
                self.units,
                self.plan_base.mesh,
                self.weight,
                records(p),
                self.relations,
            )
        return memo[key]

    def changes(
        self, p: Params, suppress: Sequence[str | Suppression] = ()
    ) -> tuple[BorderChange, ...]:
        return self.plan(p).changes(suppress)

    def initial(self, p: Params) -> PolityState:
        return self.plan(p).initial()


_history_cache: weakref.WeakKeyDictionary[Any, dict[Any, HistoryData]] = weakref.WeakKeyDictionary()


def curated_events(projection: Projection) -> tuple[CuratedEvent, ...]:
    """:data:`CURATED` as ``CuratedEvent`` (regions projected)."""
    return tuple(
        CuratedEvent(
            e.name,
            e.year,
            e.until,
            _region(projection, e.ring),
            e.to,
            Source(_HIST, e.citation, e.detail),
            from_=e.from_,
            detail=e.detail,
            operation=e.operation,
            kind=e.kind,
            after=e.after,
        )
        for e in CURATED
    )


def history_data(
    area: StudyArea,
    places: Any | None = None,
    paths: DataPaths | None = None,
    *,
    period: tuple[float, float] = (PERIOD[0], PERIOD[1] + 1.0),
    download: bool = False,
) -> HistoryData:
    """Units, the Cliopatria rows (mapped and projected), the raw and the corrected
    timelines over ``period`` and the relations (dataset + :data:`CLIENTS`). Cached per
    mesh. ``FileNotFoundError`` if Cliopatria is not downloaded (``download=True``
    fetches it, 47 MB)."""
    per = _history_cache.setdefault(area.mesh, {})
    key = (id(places), period)
    if key in per:
        return per[key]
    paths = paths or DataPaths.default()
    source = Cliopatria()
    if download:
        source.fetch(paths)
    product = source.extract(paths, "polities", SASANIAN_LONLAT_BOUNDS, (period[0], period[1]))
    raw_rows = cliopatria_rows(product)
    proj = area.projection
    layer = units(area, places)
    mesh = area.mesh
    rows = timeline_rows(raw_rows, CROSSWALK, proj.forward, period=period)
    land = np.asarray(
        area.layers[LAND_FRACTION.name].values(period[0], mesh.sample_points), dtype=float
    )
    weight = np.asarray(lumped_mass_vector(mesh)) * np.clip(land, 0.0, 1.0)
    raw = ownership_timeline(
        layer,
        mesh,
        rows,
        period=period,
        weight=weight,
        source=Source(_HIST, f"cliopatria {source.version}", "unit ownership by majority"),
    )
    relations = (*timeline_relations(raw_rows, CROSSWALK), *CLIENTS)
    plan = HistoricalPlan(
        raw, curated_events(proj), layer, mesh, weight, relations=tuple(relations)
    )
    data = HistoryData(layer, rows, raw, plan, weight)
    per[key] = data
    return data


# ----------------------------------------------------------------------------- scenario


class Historical(Baseline):
    """The P4 baseline with historical borders (``HistoricalBorders`` replaying
    :func:`history_data`'s timeline). ``until``: a branch point; ``suppress``: curated
    event or dataset break names, or ``state.borders.Suppression`` (e.g.
    :data:`NO_ARAB_CONQUEST`), applied to the timeline (unknown names are a
    ``ValueError``)."""

    params: ClassVar[dict[str, Param]] = dict(EXTERNAL_PARAMS)

    def __init__(
        self,
        area: StudyArea | None = None,
        *,
        places: Any | None = None,
        paths: DataPaths | None = None,
        until: float | None = None,
        suppress: Sequence[str | Suppression] = (),
    ) -> None:
        super().__init__(area, places=places)
        self.paths = paths
        self.until = until
        self.suppress = tuple(suppress)

    def history(self) -> HistoryData:
        if self.area is None:
            raise ValueError("the historical mode needs the study area")
        return history_data(self.area, self.places, self.paths)

    def features(self, base: Mapping[str, FeatureLayer], p: Params) -> Mapping[str, FeatureLayer]:
        """The baseline's features with the units as ``"polities"`` (the border state's
        units; the P4 polity faces are not used)."""
        out = dict(super().features(base, p))
        if self.area is not None:
            out["polities"] = self.history().units
        return out

    def systems(self, p: Params) -> Sequence[System | str]:
        base = super().systems(p)
        if self.area is None:
            return base
        borders = HistoricalBorders(
            plan=self.history().plan(p), until=self.until, suppress=self.suppress
        )
        return (borders, *base)

    def polities(self, units: FeatureLayer | None, p: Params) -> PolityState | None:
        if self.area is None:
            return None
        return self.history().initial(p)


# ----------------------------------------------------------------------------- model (P6d)

FORTRESSES: Final = tuple(
    feature_id("city", k)
    for k in (
        "nisibis",
        "dara",
        "amida",
        "martyropolis",
        "singara",
        "edessa",
        "resaina",
        "callinicum",
        "circesium",
    )
)
"""The walled frontier cities that withstood sieges (an assumption, ``F_u = 1`` for their
units): Nisibis (338, 346, 350), Amida (359, 502-503), Singara (360), Dara (built 505;
573), Martyropolis (589), Edessa (544), Resaina-Theodosiopolis, Callinicum and Circesium
(Diocletian's fortified line). Dignas & Winter 2007, *Rome and Persia in Late
Antiquity*, ch. 2-3; Greatrex & Lieu 2002 (要確認)."""

ARAB_CONQUEST: Final = War(
    "Arab conquest",
    ce(633),
    ce(652),
    (RASHIDUN, SASANIANS),
    intensity=1.0,
    width=150_000.0,
    outcome="a",
)
"""The Arab conquest of the Sasanian empire as a war hook (``[633, 652)``: from the first
raids into the Sawad to Yazdegerd III's death, 651). An assumption of the model mode,
like the Roman-Persian wars; the outcome (the Rashidun win) is historical."""

WAR_OUTCOMES: Final[Mapping[str, str]] = {
    "Shapur II's war": "b",  # 363: Jovian cedes Nisibis and the Transtigritane satrapies
    "Anastasian war": "status_quo",  # 506: seven-year truce, no change
    "Iberian war": "status_quo",  # 532: the "Eternal Peace", conquests returned
    "Lazic and Syrian war": "status_quo",  # 562: Fifty Years' Peace (Lazica to Rome)
    "war of 572-591": "a",  # 591: Khosrow II cedes most of Persarmenia and Iberia
    "war of 602-628": "status_quo",  # 628-630: back to the frontier of 591
    "Arab conquest": "a",
}
"""Who won each war of :func:`model_wars` (``"a"``: Rome, or the Rashidun; ``"b"``: the
Sasanians), for :class:`ModelledOutcomes`. Dignas & Winter 2007, ch. 2-3 (要確認)."""


def model_wars() -> tuple[War, ...]:
    """The wars of the model mode: :data:`~scenarios.sasanian.WARS` with their outcomes,
    and :data:`ARAB_CONQUEST`."""
    return (*(replace(w, outcome=WAR_OUTCOMES[w.name]) for w in WARS), ARAB_CONQUEST)


def entry_units(timeline: Timeline, polity: FeatureId) -> tuple[FeatureId, ...]:
    """The units ``timeline`` first gives ``polity`` (where an external polity enters the
    area in the model mode; ``()`` if never)."""
    for owners in timeline.owners:
        units = tuple(sorted((u for u, o in owners.items() if o == polity), key=str))
        if units:
            return units
    return ()


class Modelled(Historical):
    """Branch mode (``docs/p6-borders.md`` §3.5, §8.2-2): the historical timeline until
    ``branch`` (default 300), then the border model with the wars of :func:`model_wars`
    (the war system's war hooks too, so the Arab conquest also brings war pressure),
    :data:`FORTRESSES`, the Rashidun record of :func:`records` entering through
    :func:`entry_units`; ``model``: the model's parameters (defaults: the design's). With
    ``outcomes`` (:class:`ModelledOutcomes`) the treaties follow :data:`WAR_OUTCOMES`."""

    branch: ClassVar[float] = ce(300)
    outcomes: ClassVar[bool] = False
    model_params: ClassVar[BorderModelParams | None] = None
    """The model's parameters of the class (``None``: the defaults; ``model`` overrides)."""

    def __init__(
        self,
        area: StudyArea | None = None,
        *,
        places: Any | None = None,
        paths: DataPaths | None = None,
        branch: float | None = None,
        model: BorderModelParams | None = None,
        suppress: Sequence[str | Suppression] = (),
    ) -> None:
        b = type(self).branch if branch is None else branch
        super().__init__(area, places=places, paths=paths, until=b, suppress=suppress)
        self.model = model if model is not None else type(self).model_params

    def system_params(self, p: Params) -> dict[str, Any]:
        sp = dict(super().system_params(p))
        sp["war"] = replace(sp["war"], wars=model_wars())
        return sp

    def border_params(self, p: Params) -> BorderModelParams:
        history = self.history()
        rashidun = records(p)[RASHIDUN]
        return replace(
            self.model or BorderModelParams(),
            wars=model_wars(),
            outcomes=type(self).outcomes,
            fortresses=FORTRESSES,
            external=(rashidun,),
            entries=((RASHIDUN, entry_units(history.timeline, RASHIDUN)),),
        )

    def systems(self, p: Params) -> Sequence[System | str]:
        base = Baseline.systems(self, p)
        if self.area is None:
            return base
        borders = BorderModel(
            self.border_params(p),
            plan=self.history().plan(p),
            until=self.until,
            suppress=self.suppress,
        )
        return (borders, *base)


class ModelledOutcomes(Modelled):
    """:class:`Modelled` with the historical outcomes (``docs/p6-borders.md`` §3.5
    "outcomes only", §8.2-3): the winner of each war keeps all it occupied, the loser
    gives all back; which units is the model's."""

    outcomes: ClassVar[bool] = True


class ModelledP6d(Modelled):
    """:class:`Modelled` without the P6d.2 mechanisms (``docs/p6-borders.md`` §13): the
    P6d model, the baseline each mechanism is compared with (§13.5)."""

    model_params: ClassVar[BorderModelParams | None] = BorderModelParams(
        exhaustion=False, bargaining=False, cohesion=False, armies=False, renewal=False
    )


class ModelledExhaustion(Modelled):
    """:class:`Modelled` with war exhaustion (§13.1) and the P6d peace rule (no
    bargaining): mechanism (1) alone."""

    model_params: ClassVar[BorderModelParams | None] = BorderModelParams(
        bargaining=False, cohesion=False, armies=False, renewal=False
    )


class ModelledBargaining(Modelled):
    """:class:`Modelled` with war exhaustion and peace bargaining (§13.1, §13.2) and no
    cohesion: mechanisms (1) and (3)."""

    model_params: ClassVar[BorderModelParams | None] = BorderModelParams(
        cohesion=False, armies=False, renewal=False
    )


class ModelledCohesion(Modelled):
    """:class:`Modelled` without field armies (the per-unit contests): mechanisms (1),
    (2) and (3)."""

    model_params: ClassVar[BorderModelParams | None] = BorderModelParams(
        armies=False, renewal=False
    )


class ModelledInformation(Modelled):
    """:class:`Modelled` with the information peace hazard (``docs/p6-borders.md``
    §13.8, §13.11): a war ends when battles and sieges have brought the two sides' beliefs
    close enough for a bargaining range (widened by the expected cost of fighting on,
    narrowed by the costs already paid), and the settlement sets the cessions."""

    model_params: ClassVar[BorderModelParams | None] = BorderModelParams(
        peace_hazard_form="information"
    )


class ModelledInformationFuture(Modelled):
    """:class:`ModelledInformation` with the expected future cost only: the costs already
    paid do not raise the demand (``sunk_commitment = 0``, §13.11)."""

    model_params: ClassVar[BorderModelParams | None] = BorderModelParams(
        peace_hazard_form="information", sunk_commitment=0.0
    )


class ModelledInformationNoReputation(Modelled):
    """:class:`ModelledInformation` without reputation in the stakes (``reputation_weight
    = 0``, §13.13): the sensitivity's lower end."""

    model_params: ClassVar[BorderModelParams | None] = BorderModelParams(
        peace_hazard_form="information", reputation_weight=0.0
    )


class ModelledInformationReputation2(Modelled):
    """:class:`ModelledInformation` with twice the reputation weight (``2``, §13.13): the
    sensitivity's upper end."""

    model_params: ClassVar[BorderModelParams | None] = BorderModelParams(
        peace_hazard_form="information", reputation_weight=2.0
    )


class ModelledInformationOutcomes(ModelledInformation):
    """:class:`ModelledInformation` with the historical outcomes (the settlement sets
    only the size of the cession)."""

    outcomes: ClassVar[bool] = True


SHEROE: Final = MortalityShock(
    "plague of Sheroe",
    ce(627),
    ce(629),
    0.1,
    polities=(SASANIANS,),
    detail=(
        "the plague of Sheroe (Kavad II), 627-628, in the Sasanian lands (al-Tabari; "
        "Pourshariati 2008); 10 %/yr over two years is an assumption (要確認)"
    ),
)
"""The epidemic at the end of the 602-628 war (§13.3's check: does a 628-632-like crisis
follow without forcing it). Only in :class:`ModelledSheroe`: the baseline (P4/P5) has
the Justinianic plague alone."""


class ModelledSheroe(Modelled):
    """:class:`Modelled` with the plague of Sheroe (:data:`SHEROE`)."""

    def system_params(self, p: Params) -> dict[str, Any]:
        sp = dict(super().system_params(p))
        d = sp["demography"]
        sp["demography"] = replace(d, shocks=(*d.shocks, SHEROE))
        return sp


ROME_PERSIA_BEFORE: Final = tuple(
    War(name, ce(a), ce(b), (ROME, SASANIANS))
    for name, a, b in (
        ("Ardashir's war", 230, 233),
        ("Gordian's war", 241, 245),
        ("Shapur I's war", 252, 261),
        ("Carus' war", 282, 284),
        ("Galerius' war", 296, 299),
    )
)
"""The Roman-Persian wars before the branch (``[start, end)``; Dodgeon & Lieu 1991,
*The Roman Eastern Frontier and the Persian Wars AD 226-363*; the count 要確認): not
fought in the model, only the pair's rivalry ``R`` at the branch (§13.16)."""


def units_at(timeline: Timeline, polity: FeatureId, t: float) -> tuple[FeatureId, ...]:
    """The units ``timeline`` gives ``polity`` at time ``t`` (sorted; ``()`` if none)."""
    k = max((i for i, b in enumerate(timeline.breaks) if b <= t), default=0)
    return tuple(sorted((u for u, o in timeline.owners[k].items() if o == polity), key=str))


PRE_MODERN_FIELD_SHARE: Final = 0.2
"""The share of its soldiers a pre-modern state fields against one enemy in a campaign
(``docs/p6-borders.md`` §13.17): Justinian's army numbered some 150,000 (Agathias,
*Histories* 5.13.7-8) and its field armies against Persia 20,000-30,000 (Procopius,
*Wars* 1.13.23 Dara 530: 25,000; 1.18 Callinicum 531: 20,000), 0.13-0.2; the rest held
the other frontiers and the garrisons (Lee 1993, *Information and Frontiers*; Haldon
1999, *Warfare, State and Society in the Byzantine World*; 要確認)."""

MATERIAL_RECOVERY_YEARS: Final = 7.0
"""The e-folding time of material exhaustion in peace (``docs/p6-borders.md`` §13.19;
``docs/war-weariness-survey.md`` §5.2, range 5-10): a state's economy is back on its
pre-war path in 15-20 years (Organski & Kugler 1977, the phoenix factor; Davis &
Weinstein 2002, Japan's cities within 15 years), read as an exponential recovery."""

CAPITALS: Final[tuple[tuple[FeatureId, FeatureId, float], ...]] = (
    (SASANIANS, feature_id("city", "ctesiphon"), ce(226)),
    (ROME, feature_id("city", "edessa"), ce(200)),
    (ARMENIA, feature_id("city", "artaxata"), ce(200)),
    (LAKHMIDS, feature_id("city", "hira"), ce(270)),
    (ADIABENE, feature_id("city", "arbela"), ce(200)),
)
"""The capitals at the branch (``BorderModelParams.capitals``, §13.21; scenario data, not
fitted), each from its date. Later moves are the model's (a lost capital moves to the
polity's most populous unit); the historical moves that followed the wars (Rome's bases
after Nisibis in 363) are not scripted.

- Sasanians: Ctesiphon (al-Madain), the royal seat from Ardashir I (226) to 637.
- Rome: its capitals, Constantinople and the eastern command's seat Antioch (36.2 E), lie
  outside the study area (38-62 E); its on-map seat is Edessa (38.8 E), the metropolis of
  Osrhoene with an imperial arms factory (*Notitia Dignitatum* Or. XI.20-23) and the
  army's base of supply in the war of 502-506 (Joshua the Stylite 54, 70, 77; 要確認).
  Rome is external: its army still forms at its entry (the main body from outside); the
  capital is the unit its army does not abandon.
- Armenia: Artaxata (Dvin from the 330s, some 30 km north, is not among the cities;
  要確認).
- Lakhmids: al-Hira (the first Cliopatria row, 270, as :data:`CLIENTS`).
- Adiabene: Arbela.
The Rashidun (external, no unit at entry) and rebels take their most populous unit when
they first hold one."""

TRADE_BORDER_COST: Final = 2.4e5
"""``TradeParams.border_cost`` of the onset scenarios (route cost, m-equivalent, per
border crossed; §13.21), derived: a frontier duty ``τ`` lowers a gravity flow by
``(1 + τ)^ε`` (``ε`` the trade elasticity: -5.03, Head & Mayer 2014, *Handbook of
International Economics* 4, ch. 3, the median of the structural tariff-based estimates),
and the model's flow falls as ``exp(-c/λ)`` (``λ`` = 400 km), so the toll is ``λ |ε|
ln(1 + τ)``; with the late Roman frontier duty, the *octava* of 12.5 % (De Laet 1949,
*Portorium*; 要確認; the Sasanian side's duty is not known and taken equal), ``400 km x
5.03 x ln 1.125 = 237 km``. A placeholder for the order of magnitude: a modern trade
elasticity applied to late antiquity (要確認). Rome and Persia also confined their trade
to a few posts (Nisibis, Callinicum, Artaxata: *Codex Justinianus* 4.63.4, 408/409;
要確認), a detour the toll does not model."""

TRADE_WAR_CLOSURE: Final = 0.8
"""``TradeParams.war_closure`` of the onset scenarios (§13.21): the share of the trade
between two polities at war that stops. Glick & Taylor 2010 (*Review of Economics and
Statistics* 92(1)), gravity estimates over 1870-1997: war cuts the trade between
belligerents by over 80 % (coefficient -1.78, ``1 - e^{-1.78} = 0.83``; "about 80 to 90
percent"). A modern estimate applied to late antiquity (要確認; the pre-modern trade went
on at some posts in war)."""

ONSET_PARAMS: Final[Mapping[str, Any]] = {
    "onset": True,
    "onset_history": ROME_PERSIA_BEFORE,
    "field_share": PRE_MODERN_FIELD_SHARE,
    "winter_quarters": True,
    "war_weariness": False,
    "material_exhaustion": True,
    "war_year_weariness": 0.0,
    "recovery_years": MATERIAL_RECOVERY_YEARS,
    "peace_hazard_form": "information",
    "collapse_when_losing": True,
    "war_weariness_terms": False,
    "civil_war_pressure": True,
    "capital": True,
    "capitals": CAPITALS,
}
"""The border model's parameters of :class:`ModelledOnset`: onset with the wars before the
branch, pre-modern projection (seasonal campaigns, a fifth of the soldiers in the field),
exhaustion only material (no war-year term, recovering in 7 years; §13.19), the
information peace hazard and collapse only of a losing side (§13.20); civil wars with war
pressure and capitals (:data:`CAPITALS`) (§13.21). The weariness of each war
(``war_weariness``) acts in the information hazard only through the bargaining terms
(``war_weariness_terms``, §13.21); both are off, by the owner's decision of §13.21 (with
them on, the wars end in 2-3 years: :class:`ModelledOnsetWearyTerms`). ``winner_score``
acts only in the product hazard (:class:`ModelledOnsetProduct`): set here it would be an
error."""


class ModelledOnset(Modelled):
    """:class:`Modelled` with war onset (``docs/p6-borders.md`` §13.16;
    ``docs/war-onset-survey.md`` §6): after the branch no Roman-Persian war hooks, the
    wars come from the onset hazard and the renewed truces (competing risks). Rome and
    the Rashidun are gateways (external strength; Rome enters through the units it holds
    at the branch, the Rashidun through :func:`entry_units` from 633). The Arab conquest
    stays a hook: the Rashidun's rise is outside the model, and not a test of onset."""

    model_params: ClassVar[BorderModelParams | None] = BorderModelParams(**ONSET_PARAMS)

    trade_frictions: ClassVar[bool] = True
    """Trade reacts to borders and wars (§13.21): :data:`TRADE_BORDER_COST`,
    :data:`TRADE_WAR_CLOSURE`."""

    def system_params(self, p: Params) -> dict[str, Any]:
        sp = dict(super().system_params(p))
        sp["war"] = replace(sp["war"], wars=(ARAB_CONQUEST,), loss_table=True)
        if type(self).trade_frictions:
            sp["trade"] = replace(
                sp["trade"],
                border_cost=TRADE_BORDER_COST,
                war_closure=TRADE_WAR_CLOSURE,
                wars=(ARAB_CONQUEST,),
            )
        return sp

    def border_params(self, p: Params) -> BorderModelParams:
        base = super().border_params(p)
        history = self.history()
        # the instance's branch (``branch=`` overrides the class's; review 2026-12-17)
        branch = self.until if self.until is not None else type(self).branch
        rome = units_at(history.timeline, ROME, branch)
        return replace(
            base,
            wars=(ARAB_CONQUEST,),
            external=(*base.external, records(p)[ROME]),
            entries=(*base.entries, (ROME, rome)),
            gateways=((ROME, branch), (RASHIDUN, ARAB_CONQUEST.start)),
        )


class ModelledOnsetProduct(ModelledOnset):
    """:class:`ModelledOnset` with the product peace hazard (§13.20's ablation): both sides
    willing, the war score raising the loser's and the winner's willingness."""

    model_params: ClassVar[BorderModelParams | None] = BorderModelParams(
        **{
            **ONSET_PARAMS,
            "peace_hazard_form": "product",
            "winner_score": True,
            "war_weariness": True,
        }
    )


class ModelledOnsetWearyTerms(ModelledOnset):
    """:class:`ModelledOnset` with the weariness of each war in the bargaining terms
    (§13.21's switch: ``war_weariness`` and ``war_weariness_terms`` on; off by default, the
    wars ending in 2-3 years with it: §13.21, §13.22)."""

    model_params: ClassVar[BorderModelParams | None] = BorderModelParams(
        **{**ONSET_PARAMS, "war_weariness": True, "war_weariness_terms": True}
    )


class ModelledOnsetWearyStake(ModelledOnset):
    """:class:`ModelledOnsetWearyTerms` with §13.22's structural fixes (§13.23): the
    weariness of the war acts on the terms in units of the stake (``weariness_stake``, the
    conversion of the paid costs), the paid costs count once (as weariness:
    ``sunk_commitment`` 0), and the occupied and fiscal shares are of the whole polity
    (``whole_polity_shares``: Rome's and the Rashidun's soldiers outside the area,
    ``external_strength``, a boundary input)."""

    model_params: ClassVar[BorderModelParams | None] = BorderModelParams(
        **{
            **ONSET_PARAMS,
            "war_weariness": True,
            "war_weariness_terms": True,
            "weariness_stake": True,
            "sunk_commitment": 0.0,
            "whole_polity_shares": True,
        }
    )


class ModelledOnsetWearyFull(ModelledOnsetWearyStake):
    """:class:`ModelledOnsetWearyStake` with §13.24: the fiscal weariness is the field
    army's extra cost (``fiscal_field``, not the harvest's noise) and a losing side's
    weariness of the war grows faster (``losing_weariness`` 1, a placeholder)."""

    model_params: ClassVar[BorderModelParams | None] = BorderModelParams(
        **{
            **ONSET_PARAMS,
            "war_weariness": True,
            "war_weariness_terms": True,
            "weariness_stake": True,
            "sunk_commitment": 0.0,
            "whole_polity_shares": True,
            "fiscal_field": True,
            "losing_weariness": 1.0,
        }
    )


def _without(term: str) -> BorderModelParams:
    return BorderModelParams(**ONSET_PARAMS, onset_terms=ONSET_TERMS - {term})


class ModelledOnsetNoLength(ModelledOnset):
    """:class:`ModelledOnset` with ``L/L_0 = 1`` for every pair (§13.16's ablation)."""

    model_params: ClassVar[BorderModelParams | None] = _without("length")


class ModelledOnsetNoParity(ModelledOnset):
    """:class:`ModelledOnset` without the parity term."""

    model_params: ClassVar[BorderModelParams | None] = _without("parity")


class ModelledOnsetNoShift(ModelledOnset):
    """:class:`ModelledOnset` without the power-shift term."""

    model_params: ClassVar[BorderModelParams | None] = _without("shift")


class ModelledOnsetNoRivalry(ModelledOnset):
    """:class:`ModelledOnset` without the rivalry term."""

    model_params: ClassVar[BorderModelParams | None] = _without("rivalry")


class ModelledOnsetNoClaims(ModelledOnset):
    """:class:`ModelledOnset` without the claims term."""

    model_params: ClassVar[BorderModelParams | None] = _without("claims")


class ModelledOnsetNoWeakness(ModelledOnset):
    """:class:`ModelledOnset` without the opponent's-weakness term."""

    model_params: ClassVar[BorderModelParams | None] = _without("weakness")


class ModelledOnsetNoFood(ModelledOnset):
    """:class:`ModelledOnset` without the food term."""

    model_params: ClassVar[BorderModelParams | None] = _without("food")


class ModelledOnsetNoSteppe(ModelledOnset):
    """:class:`ModelledOnset` without the steppe-frontier term."""

    model_params: ClassVar[BorderModelParams | None] = _without("steppe")


class ModelledOnsetNoFitness(ModelledOnset):
    """:class:`ModelledOnset` without the fitness factor (exhaustion and crisis)."""

    model_params: ClassVar[BorderModelParams | None] = _without("fitness")
