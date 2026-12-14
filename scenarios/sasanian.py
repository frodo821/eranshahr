"""The Sasanian study area (Iranian plateau and Mesopotamia, 200-700 CE) and its baseline.

Written against eranshahr's public API only. The study area is the lon/lat box
:data:`~eranshahr.space.projection.SASANIAN_LONLAT_BOUNDS` (38-62° E, 25-40° N) in the
Sasanian LAEA projection, meshed with gmsh when installed (coast and main stems embedded,
5 km near them, 25 km inland), for the period 200-700 CE:

- CHELSA-TraCE21k centuries timeID 3-8 (200-299 ... 700-799 CE, dated mid-century 250 ...
  750 CE; times before 250 hold the 250 snapshot);
- HYDE 3.5 at its native steps 200, 300, ..., 700 CE (base, and lower/upper bounds);
- ETOPO 2022, Natural Earth, HydroRIVERS (+ GRWL widths): static, **modern** river courses
  (scenarios override them where antiquity differs).

Use::

    from scenarios.sasanian import Baseline, build

    area = build()                      # cached after the first run
    run = Baseline().realize(area.layers, seed=1)
    run.layers["precipitation"].sample(300.0, xy)

:class:`Baseline` takes the layers as built (HYDE base population). :class:`PopulationEnvelope`
draws HYDE's uncertainty instead: ``hyde_q ~ Uniform(0, 1)`` picks a population between
the lower (q = 0) and upper (q = 1) estimates for each run.

**P4: the engine run.** Given the study area (``Baseline(area)``), the baseline also
states what the engine runs (``eranshahr.engine.build.simulation``; see
``docs/p4-engine.md`` and ``scripts/p4_run.py``):

- features: the ``rivers`` of the study area; ``polities`` (:func:`polities`: Rome,
  the Sasanian empire and the unclaimed Arabian desert on an approximate frontier of
  c. 300 CE, after the Peace of Nisibis of 299); ``cities`` (the curated list of
  :mod:`scenarios.sasanian_cities`, located with Pleiades when its extract is given);
  ``roads`` (the Great Khorasan Road, :data:`KHORASAN_ROAD`);
- effects: ``rivers`` (crossings, boats), ``roads`` and ``irrigation`` (river
  irrigation potential);
- systems: production, demography (with the Justinianic plague, 541-544, and a
  :data:`SPIN_UP` of people moving before the vital rates start), local
  exchange, migration, trade (every 5 years), polity and war (the Roman-Persian wars
  :data:`WARS` as war hooks), with the defaults of their parameter classes unless a
  parameter below changes them;
- initial state: HYDE population at the run start (``population_density`` at ``t0``).

:class:`Drought` is the counterfactual: precipitation and irrigation supply ``x 0.7``
in Mesopotamia (:data:`MESOPOTAMIA`, lon/lat box) from 500 to 530 CE.
"""

from __future__ import annotations

import weakref
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, ClassVar, Final, Literal

import numpy as np
import shapely

from eranshahr.core.provenance import SourceKind
from eranshahr.core.time import Interval, ce
from eranshahr.core.uncertain import Param, Uniform
from eranshahr.data import DataPaths, StudyArea, StudyAreaConfig, blend_layers, build_study_area
from eranshahr.data.cities import CityPosition, city_layer, locate
from eranshahr.data.study_area import POPULATION_LOWER, POPULATION_UPPER, Progress
from eranshahr.data.water import WaterBody, lake_level
from eranshahr.engine.build import initial_population
from eranshahr.engine.system import System
from eranshahr.features.base import Effect, FeatureLayer, PolygonRegion
from eranshahr.features.ids import FeatureId, feature_id
from eranshahr.features.irrigation import IrrigationEffect
from eranshahr.features.network import NetworkEdge, NetworkLayer, RoadEffect
from eranshahr.features.partition import PartitionLayer
from eranshahr.features.river import RiverEffect
from eranshahr.features.spline import Polyline
from eranshahr.layers import ConstantLayer, LayerSet, Override
from eranshahr.layers.base import FunctionLayer
from eranshahr.layers.names import (
    IRRIGATION_SUPPLY,
    POPULATION_DENSITY,
    PRECIPITATION,
    SEA_LEVEL,
)
from eranshahr.mesh.fields import MeshFieldLayer
from eranshahr.mesh.spec import Mesh
from eranshahr.scenario.dsl import Params, Scenario
from eranshahr.space.projection import SASANIAN_LONLAT_BOUNDS, Projection, sasanian_laea
from eranshahr.state.polity import War
from eranshahr.state.world import World
from eranshahr.systems import (
    DemographyParams,
    DemographySystem,
    LocalExchange,
    LocalExchangeParams,
    Migration,
    MigrationParams,
    MortalityShock,
    PolityParams,
    PolitySystem,
    ProductionParams,
    ProductionSystem,
    TradeParams,
    TradeSystem,
    WarParams,
    WarSystem,
)
from eranshahr.systems.common import FAMINE_THRESHOLD
from eranshahr.systems.production import FISH_PRODUCTIVITY
from scenarios.sasanian_cities import CITIES

__all__ = [
    "ALBORZ",
    "ALBORZ_N",
    "ALBORZ_S",
    "CTESIPHON",
    "DESERT_FRONTIER",
    "KHORASAN_ROAD",
    "MESOPOTAMIA",
    "PERIOD",
    "PERSEPOLIS",
    "PLAGUE",
    "POLITY_PROPERTIES",
    "REGIONS",
    "ROMAN_FRONTIER",
    "ROME",
    "SASANIAN",
    "SASANIANS",
    "SAWAD",
    "UNCLAIMED",
    "WARS",
    "Baseline",
    "Drought",
    "EnvelopeDrought",
    "Members",
    "PopulationEnvelope",
    "build",
    "cities",
    "places",
    "polities",
    "region_of_nodes",
    "roads",
    "simulate",
]

PERIOD: Final = (ce(200), ce(700))
"""The period of interest, astronomical years."""

CTESIPHON: Final = (44.58, 33.09)
"""(lon, lat) of Ctesiphon, the Sasanian capital on the Tigris."""
PERSEPOLIS: Final = (52.89, 29.93)
"""(lon, lat) of Persepolis (Istakhr nearby), in Pars."""

# -------------------------------------------------------------------------- water levels

CASPIAN_LEVEL_KNOTS: Final = ((ce(180), -32.0), (ce(550), -32.0), (ce(650), -29.0))
"""Caspian surface (m, modern-MSL datum), linear between knots, constant outside.
Leroy et al. 2022 (Geomorphology 403, 108136, §3.1): about -32 m at AD 180 (cores Gha,
C2); no data AD 180-450, "with caution, falling levels"; the mid-Sasanian lowstand at
-31.5 to -32 m (the Tammisheh Wall terminus, 5th c., ca. -31.5 m; the 6th-c. Derbent
Wall running into the sea to -33.8 m; Gorgan Bay cores), possibly lower (Kura delta
hiatus at -42 to -37 m, cal AD 436-651, Hoogendoorn et al. 2005, with caveats); then
the late Sasanian / early post-Sasanian moderate highstand at -28.5 to -29 m (6th-8th
c.). The 2014 level was -27.4 m. Uncertainty: -42 to -28 m before 550."""

URMIA_LEVEL: Final = 1274.0
"""Lake Urmia's surface (m): its 20th-century level before the decline after 1995
(about 1274 +- 3 m; the ETOPO surface, 1268 m, is the shrunken lake of the 2010s). No
level is known for late antiquity; an assumption to override."""
URMIA_DEPTH_BELOW_DEM: Final = 1.0
"""Mean depth (m) under Urmia's DEM surface for the synthetic bed: with the 6 m between
DEM and :data:`URMIA_LEVEL` it gives a mean depth of ~6 m at that level, the
pre-decline value (Kelts & Shahrabi 1986)."""
VAN_LEVEL: Final = 1647.5
"""Lake Van's surface (m), the ETOPO surface; the lake varies by a few metres
(Holocene levels within about +-10 m of today's late in the Holocene, Kempe & Degens)."""
VAN_MEAN_DEPTH: Final = 171.0
"""Lake Van's mean depth (m; max 451 m: Degens et al. 1984)."""
HAMUN_LEVEL: Final = 474.0
"""The Hamun-e Helmand (Sistan) surface (m): ETOPO shows the dry bed (470.5 m, flat);
a full Hamun is a lake of 1-3 m. 474 m floods ~1,100 km2 of it inside the study area
with a mean depth of ~2 m. Assumption (+-2 m); 476 m floods ~7,000 km2."""

WATER_BODIES: Final = (
    WaterBody("sea", (52.0, 26.5), SEA_LEVEL.name),
    WaterBody("caspian", (51.0, 39.5), lake_level("caspian")),
    WaterBody(
        "urmia", (45.46, 37.51), lake_level("urmia"), surface=1268.0,
        mean_depth=URMIA_DEPTH_BELOW_DEM,
    ),
    WaterBody(
        "van", (42.93, 38.63), lake_level("van"), surface=1647.5, mean_depth=VAN_MEAN_DEPTH
    ),
    WaterBody("hamun", (61.26, 31.5), lake_level("hamun")),
)  # fmt: skip
"""The seas and lakes of the study area: the sea (the Gulf and the Gulf of Oman, one
body), the Caspian, Urmia, Van and the Hamun. Smaller lakes (Bakhtegan, Maharlu,
Sevan beyond 40 N) and modern reservoirs (Tharthar, Assad, Mosul, Karun dams: in ETOPO
their flat surfaces replace the valley floors) are land."""


FISH_WATERS: Final = {
    "urmia_hypersaline": ((44.9, 37.0, 46.0, 38.4), 0.0),
    "van_soda_lake": ((42.2, 38.2, 43.8, 39.0), 0.2),
}
"""``fish_productivity`` overrides (lon/lat box, factor; 1 elsewhere): Lake Urmia is
hypersaline (brine shrimp, no fish); Lake Van is a soda lake with one fish, the pearl
mullet (Alburnus tarichi), caught on its spawning runs."""


def _caspian_level(t: float, points: Any) -> Any:
    times = [k[0] for k in CASPIAN_LEVEL_KNOTS]
    levels = [k[1] for k in CASPIAN_LEVEL_KNOTS]
    return float(np.interp(t, times, levels))


WATER_LEVELS: Final = (
    ConstantLayer(SEA_LEVEL.name, 0.0, source="assumption: modern mean sea level"),
    FunctionLayer(
        lake_level("caspian"),
        _caspian_level,
        kind=SourceKind.HISTORICAL,
        source="Leroy et al. 2022",
        detail="Caspian level knots " + str(CASPIAN_LEVEL_KNOTS),
    ),
    # the unattested levels are scenario assumptions (kind OVERRIDE): they appear among
    # the causes of what they affect (famines, capacity) like any other assumption
    ConstantLayer(
        lake_level("urmia"),
        URMIA_LEVEL,
        source="assumption: 20th-c. level",
        kind=SourceKind.OVERRIDE,
    ),
    ConstantLayer(lake_level("van"), VAN_LEVEL, source="ETOPO 2022 surface"),
    ConstantLayer(
        lake_level("hamun"),
        HAMUN_LEVEL,
        source="assumption: a full Hamun",
        kind=SourceKind.OVERRIDE,
    ),
)
"""The level layers of :data:`WATER_BODIES` (override them to move the coasts)."""

SASANIAN: Final = StudyAreaConfig(
    name="sasanian",
    bbox=SASANIAN_LONLAT_BOUNDS,
    projection=sasanian_laea(),
    period=PERIOD,
    fine_size=5_000.0,
    coarse_size=25_000.0,
    water_bodies=WATER_BODIES,
    water_levels=WATER_LEVELS,
)
"""The study area configuration (see :class:`~eranshahr.data.StudyAreaConfig` for the
size and data parameters)."""


def build(
    paths: DataPaths | None = None,
    *,
    download: bool = False,
    missing: Literal["raise", "skip"] = "raise",
    progress: Progress | None = None,
    geometry: Literal["plane", "sphere"] = "plane",
) -> StudyArea:
    """Build (or load from the cache) the Sasanian study area; ``geometry="sphere"``: as a
    sphere patch (G1: the same mesh lifted onto the sphere)."""
    config = SASANIAN if geometry == "plane" else replace(SASANIAN, geometry=geometry)
    return build_study_area(config, paths, download=download, missing=missing, progress=progress)


# ----------------------------------------------------------------------------- polities

ROME: Final = feature_id("polity", "rome")
SASANIANS: Final = feature_id("polity", "sasanian")
UNCLAIMED: Final = feature_id("polity", "unclaimed")

ROMAN_FRONTIER: Final = (
    (45.5, 40.0),
    (44.8, 38.6),
    (43.7, 37.6),
    (42.6, 37.1),
    (41.86, 36.32),
    (40.5, 35.08),
    (39.2, 34.6),
    (38.6, 34.2),
    (38.0, 33.8),
)
"""(lon, lat) of the Roman-Persian frontier c. 300 CE, north to south-west: from the
northern edge of the study area (Armenia, a Roman client after 299, west of the line)
down to the Tigris at Bezabde (the five Transtigritane regions ceded at Nisibis in 299
lie west of it), Singara, the Khabur-Euphrates confluence just below Circesium (Roman),
then along the desert frontier (Strata Diocletiana, Palmyra Roman) to the western edge.
Approximate
(sources: the Peace of Nisibis as in Dodgeon & Lieu, *The Roman Eastern Frontier and
the Persian Wars AD 226-363*, 1991; Talbert (ed.), *Barrington Atlas*, maps 67, 89-91);
override with your own :class:`~eranshahr.features.partition.PartitionLayer`."""

DESERT_FRONTIER: Final = (
    (40.5, 35.08),
    (41.9, 34.4),
    (42.8, 33.6),
    (43.6, 33.5),
    (44.2, 31.8),
    (47.9, 29.6),
    (50.0, 25.0),
)
"""(lon, lat) of the edge of the settled land claimed by the Sasanians against the
Arabian desert: from below Circesium down the Euphrates (Anah, Hit; Anbar on the east
bank), past al-Hira (the Lakhmid client capital stays Sasanian), to the head of the
Gulf and across it to the southern edge. Approximate; the desert west of it is
"unclaimed" (Arab tribes, clients of either empire)."""

POLITY_PROPERTIES: Final[Mapping[FeatureId, Mapping[str, float]]] = {
    ROME: {
        "tech": 1.0,
        "tax_rate": 1.0,
        "trade_tax_rate": 0.05,
        "mobilization": 0.01,
        "soldier_cost": 1500.0,
        "military_quality": 1.0,
    },
    SASANIANS: {
        "tech": 1.0,
        "tax_rate": 1.0,
        "trade_tax_rate": 0.05,
        "mobilization": 0.01,
        "soldier_cost": 1500.0,
        "military_quality": 1.0,
    },
    UNCLAIMED: {"tech": 0.8, "tax_rate": 0.0, "trade_tax_rate": 0.0, "mobilization": 0.0},
}
"""Polity properties (``eranshahr.state.polity``): the empires command all the state's
grain (the crown's land tax and the levies of the landed nobility, who raised and fed
the cavalry); a twentieth of the trade in dues; at most one person in a hundred under
arms; a soldier costs 1.5 t of grain a year beyond his food (horse, remounts, kit).
Assumptions of the order of magnitude, the same for both empires. The desert's grain is
commanded by no one and exported."""

WARS: Final = tuple(
    War(name, ce(a), ce(b), (ROME, SASANIANS), intensity=1.0, width=150_000.0)
    for name, a, b in (
        ("Shapur II's war", 337, 364),
        ("Anastasian war", 502, 507),
        ("Iberian war", 527, 532),
        ("Lazic and Syrian war", 540, 563),
        ("war of 572-591", 572, 592),
        ("war of 602-628", 602, 629),
    )
)
"""Roman-Persian wars as war hooks (``[start, end)``, the end year included)."""

PLAGUE: Final = MortalityShock(
    "Justinianic plague",
    ce(541),
    ce(545),
    0.05,
    detail="first wave 541-544; ~20% dead over four years (assumption, a mid estimate)",
)

SPIN_UP: Final = 20.0
"""Years at the start in which people only move (exchange, migration) before births,
deaths and famine: HYDE's map is not the model's equilibrium, and without the spin-up
the first year starves the nodes HYDE fills beyond what they feed."""

MESOPOTAMIA: Final = (38.0, 29.0, 48.0, 38.0)
"""(lon0, lat0, lon1, lat1) of the drought region of :class:`Drought`."""

KHORASAN_ROAD: Final = (
    ("ctesiphon", (44.581, 33.095)),
    ("hulwan", (45.856, 34.465)),
    ("bisutun", (47.44, 34.39)),
    ("kangavar", (47.956, 34.503)),
    ("hamadan", (48.516, 34.806)),
    ("ray", (51.447, 35.594)),
    ("qumis", (54.038, 35.961)),
    ("nishapur", (58.798, 36.202)),
    ("tus", (59.540, 36.465)),
)
"""The Great Khorasan Road (stations, lon/lat), from Ctesiphon over the Zagros to Ray and
Khorasan."""

ROAD_COST: Final = 0.5
"""Cost per metre along the road (the terrain costs 1 per metre on flat, dry land)."""


def _snap_to_boundary(mesh: Mesh, xy: np.ndarray) -> np.ndarray:
    lines = shapely.MultiLineString(
        [mesh.xy[np.concatenate([loop, loop[:1]])] for loop in mesh.boundary_loops]
    )
    p = shapely.line_interpolate_point(lines, shapely.line_locate_point(lines, shapely.Point(xy)))
    return np.array([p.x, p.y])


_polity_cache: weakref.WeakKeyDictionary[Mesh, dict[str, PartitionLayer]] = (
    weakref.WeakKeyDictionary()
)


def polities(mesh: Mesh, projection: Projection | None = None) -> PartitionLayer:
    """The polity partition of ``mesh`` (see :data:`ROMAN_FRONTIER`,
    :data:`DESERT_FRONTIER`, :data:`POLITY_PROPERTIES`). Cached per mesh and projection
    (its ``crs``)."""
    proj = projection or sasanian_laea()
    per_mesh = _polity_cache.setdefault(mesh, {})
    if proj.crs in per_mesh:
        return per_mesh[proj.crs]
    roman = proj.forward(ROMAN_FRONTIER)
    desert = proj.forward(DESERT_FRONTIER)
    roman[0] = _snap_to_boundary(mesh, roman[0])
    roman[-1] = _snap_to_boundary(mesh, roman[-1])
    desert[0] = roman[5]  # Circesium: a control point of the Roman frontier
    desert[-1] = _snap_to_boundary(mesh, desert[-1])
    all_ = feature_id("polity", "all")
    east = feature_id("polity", "east")
    layer = PartitionLayer.from_mesh(mesh, all_, tol=100.0)
    layer = layer.split_face(all_, roman, ids=(east, ROME))
    layer = layer.split_face(east, desert, ids=(SASANIANS, UNCLAIMED))
    probe = proj.forward([(44.58, 33.09), (38.8, 37.1), (40.0, 30.0)])
    found = [layer.ids[k] if k >= 0 else None for k in layer.locate(probe).tolist()]
    if found != [SASANIANS, ROME, UNCLAIMED]:
        raise RuntimeError(f"polity faces on the wrong side of the frontiers: {found}")
    for fid, props in POLITY_PROPERTIES.items():
        layer = layer.with_properties(fid, props)
    per_mesh[proj.crs] = layer
    return layer


def cities(places: Any | None = None, projection: Projection | None = None) -> Any:
    """The city area layer (curated :data:`~scenarios.sasanian_cities.CITIES`, located
    with the Pleiades ``places`` extract when given, else their fallback coordinates)."""
    proj = projection or sasanian_laea()
    located: list[CityPosition] = locate(CITIES, places)
    return city_layer(located, proj)


def roads(projection: Projection | None = None) -> NetworkLayer:
    """The Great Khorasan Road (:data:`KHORASAN_ROAD`) as a network layer (``Polyline``
    segments between stations, ``cost_factor`` :data:`ROAD_COST`)."""
    proj = projection or sasanian_laea()
    xy = proj.forward([p for _, p in KHORASAN_ROAD])
    nodes = {feature_id("road", n): xy[k] for k, (n, _) in enumerate(KHORASAN_ROAD)}
    edges = {}
    props = {}
    for k in range(len(KHORASAN_ROAD) - 1):
        a, b = KHORASAN_ROAD[k][0], KHORASAN_ROAD[k + 1][0]
        eid = feature_id("road", f"{a}-{b}")
        edges[eid] = NetworkEdge(
            Polyline([xy[k], xy[k + 1]]), feature_id("road", a), feature_id("road", b)
        )
        props[eid] = {"cost_factor": ROAD_COST}
    return NetworkLayer(nodes, edges, tol=100.0, properties=props)


def _lonlat_region(
    projection: Projection, bounds: tuple[float, float, float, float]
) -> PolygonRegion:
    from eranshahr.space.projection import lonlat_box

    return PolygonRegion.from_ring(lonlat_box(projection, bounds))


# ----------------------------------------------------------------------------- scenarios


class Baseline(Scenario):
    """History as the data have it: the study area's layers unchanged; with the study
    area (``Baseline(area, places=...)``) also the P4 engine run (see the module
    docstring). Without an area, ``features`` adds nothing (P2/P3 use)."""

    params: ClassVar[dict[str, Param]] = {}

    def __init__(self, area: StudyArea | None = None, *, places: Any | None = None) -> None:
        self.area = area
        self.places = places

    @property
    def projection(self) -> Projection:
        return self.area.projection if self.area is not None else sasanian_laea()

    def features(self, base: Mapping[str, FeatureLayer], p: Params) -> Mapping[str, FeatureLayer]:
        out = dict(super().features(base, p))
        if self.area is None:
            return out
        out.setdefault("rivers", self.area.features["rivers"])
        out["polities"] = polities(self.area.mesh, self.projection)
        out["cities"] = cities(self.places, self.projection)
        out["roads"] = roads(self.projection)
        return out

    def effects(self, p: Params) -> Sequence[Effect | str]:
        if self.area is None:
            return super().effects(p)
        return (*super().effects(p), RoadEffect(), RiverEffect(), IrrigationEffect())

    def layers(self, base: LayerSet, p: Params) -> LayerSet:
        """The study area's layers plus ``fish_productivity`` (:data:`FISH_WATERS`)."""
        layers = super().layers(base, p)
        if self.area is None or FISH_PRODUCTIVITY in layers:
            return layers
        fish = ConstantLayer(FISH_PRODUCTIVITY, 1.0, source="assumption: fish productivity")
        layers = layers.with_layer(fish)
        from eranshahr.features.base import region_mask

        for name, (bounds, factor) in FISH_WATERS.items():
            where = region_mask(_lonlat_region(self.projection, bounds))
            layers = layers.override(FISH_PRODUCTIVITY, Override.set(name, factor, where=where))
        return layers

    def system_params(self, p: Params) -> dict[str, Any]:
        """The parameter dataclasses of the systems (a variant changes one with
        ``dataclasses.replace`` on ``super().system_params(p)[name]``)."""
        famine = FAMINE_THRESHOLD  # one threshold for starving and fleeing
        return {
            "production": ProductionParams(),
            "demography": DemographyParams(
                shocks=(PLAGUE,), famine_threshold=famine, spin_up=SPIN_UP
            ),
            "local_exchange": LocalExchangeParams(),
            "migration": MigrationParams(famine_threshold=famine),
            "trade": TradeParams(),
            "polity": PolityParams(),
            "war": WarParams(wars=WARS),
        }

    def systems(self, p: Params) -> Sequence[System | str]:
        sp = self.system_params(p)
        return (
            ProductionSystem(sp["production"]),
            DemographySystem(sp["demography"]),
            LocalExchange(sp["local_exchange"]),
            Migration(sp["migration"]),
            TradeSystem(sp["trade"]),
            PolitySystem(sp["polity"]),
            WarSystem(sp["war"]),
        )

    def initial(self, layers: LayerSet, world: World, p: Params, t0: float) -> Mapping[str, Any]:
        """HYDE's population at the run's start ``t0``."""
        return {"population": initial_population(layers, world, t0)}


class PopulationEnvelope(Baseline):
    """HYDE's population uncertainty as a parameter: each run draws ``hyde_q`` in
    [0, 1] and uses ``(1 - q) * lower + q * upper`` as the population density."""

    params: ClassVar[dict[str, Param]] = {"hyde_q": Uniform(0.0, 1.0)}

    def layers(self, base: LayerSet, p: Params) -> LayerSet:
        layers = super().layers(base, p)
        lower, upper = layers[POPULATION_LOWER], layers[POPULATION_UPPER]
        if not (isinstance(lower, MeshFieldLayer) and isinstance(upper, MeshFieldLayer)):
            raise TypeError("the HYDE bounds must be mesh field layers")
        return layers.with_layer(blend_layers(POPULATION_DENSITY.name, lower, upper, p["hyde_q"]))


class Drought(Baseline):
    """A 30-year drought in Mesopotamia: from 500 to 530 CE, precipitation and irrigation
    supply ``x drought_factor`` (default 0.7) inside :data:`MESOPOTAMIA`."""

    params: ClassVar[dict[str, Param]] = {"drought_factor": 0.7}
    window: ClassVar[tuple[float, float]] = (ce(500), ce(530))

    def layers(self, base: LayerSet, p: Params) -> LayerSet:
        layers = super().layers(base, p)
        if IRRIGATION_SUPPLY.name not in layers:
            layers = layers.with_layer(ConstantLayer(IRRIGATION_SUPPLY.name, 1.0))
        f = float(p["drought_factor"])
        region = _lonlat_region(self.projection, MESOPOTAMIA)
        from eranshahr.features.base import region_mask

        where = region_mask(region)
        when = Interval(*self.window)
        return layers.override(
            PRECIPITATION.name, Override.scale("mesopotamian_drought", f, where=where, when=when)
        ).override(
            IRRIGATION_SUPPLY.name,
            Override.scale("mesopotamian_drought", f, where=where, when=when),
        )


class EnvelopeDrought(Drought, PopulationEnvelope):
    """:class:`Drought` on :class:`PopulationEnvelope` (HYDE's population uncertainty
    drawn per run as ``hyde_q``): the drought counterpart of an uncertain baseline."""


def places(paths: DataPaths | None = None, *, download: bool = False) -> Any | None:
    """The Pleiades ``places`` extract for the study area (``None`` if the dump is
    neither cached nor downloadable)."""
    from eranshahr.data.sources.pleiades import Pleiades

    paths = paths or DataPaths.default()
    source = Pleiades()
    try:
        if download:
            source.fetch(paths)
        return source.extract(paths, "places", SASANIAN_LONLAT_BOUNDS)
    except (FileNotFoundError, OSError):
        return None


def simulate(
    area: StudyArea,
    scenario: type[Baseline] = Baseline,
    *,
    seed: int = 0,
    t0: float = PERIOD[0],
    t1: float = PERIOD[1],
    places: Any | None = None,
    snapshot_times: Sequence[float] = (),
    snapshot_variables: Sequence[str] = ("population",),
) -> Any:
    """A ready-to-run :class:`~eranshahr.engine.simulation.Simulation` of ``scenario`` on
    the study area over ``[t0, t1]`` (``t1`` included: the run stops after the step at
    ``t1``), with the terrain cost of :class:`~eranshahr.space.cost.TerrainCost`."""
    from eranshahr.engine.build import simulation
    from eranshahr.space.cost import TerrainCost

    return simulation(
        scenario(area, places=places),
        mesh=area.mesh,
        layers=area.layers,
        features=area.features,
        seed=seed,
        t0=t0,
        t1=t1 + 0.5,
        cost=TerrainCost(),
        projection=area.projection,
        snapshot_times=snapshot_times,
        snapshot_variables=snapshot_variables,
    )


# ----------------------------------------------------------------------------- regions

ALBORZ: Final = "Alborz slopes*"
"""The Alborz above 500 m between the Caspian lowland and the plateau, reported apart
(split into the wet northern, Hyrcanian, face and the dry southern face): HYDE puts many
people there on little cropland (valley irrigation, orchards, transhumance)."""
ALBORZ_N: Final = "Alborz north*"
ALBORZ_S: Final = "Alborz south*"

REGIONS: tuple[tuple[str, Any], ...] = (
    (
        ALBORZ,
        lambda lon, lat, z: (lat > 35.8) & (lat < 37.6) & (lon > 48.8) & (lon < 56.0) & (z >= 500),
    ),
    ("Caspian coast", lambda lon, lat, z: (lat > 36.0) & (lon > 48.5) & (lon < 56.5) & (z < 400)),
    (
        "Sawad (central)",
        lambda lon, lat, z: (lon > 43.6) & (lon < 45.8) & (lat > 32.0) & (lat < 34.3) & (z < 120),
    ),
    (
        "Mesopotamia (rest)",
        lambda lon, lat, z: (lon > 43.0) & (lon < 48.2) & (lat > 29.8) & (lat < 34.3) & (z < 120),
    ),
    (
        "Khuzestan",
        lambda lon, lat, z: (lon >= 47.5) & (lon < 50.5) & (lat > 29.8) & (lat < 33.0) & (z < 300),
    ),
    (
        "Jazira",
        lambda lon, lat, z: (lon > 38.0) & (lon < 44.5) & (lat >= 34.3) & (lat < 37.5) & (z < 600),
    ),
    ("Armenia/Azerbaijan", lambda lon, lat, z: (lat >= 37.5) & (lon < 48.5)),
    (
        "Zagros",
        lambda lon, lat, z: (
            (lon >= 44.5) & (lon < 50.0) & (lat >= 30.0) & (lat < 37.5) & (z >= 600)
        ),
    ),
    ("Fars/Kerman", lambda lon, lat, z: (lat < 31.5) & (lon >= 50.0) & (lon < 59.0) & (z >= 300)),
    (
        "Central plateau",
        lambda lon, lat, z: (lon >= 50.0) & (lon < 56.5) & (lat >= 31.5) & (lat < 36.5),
    ),
    ("Khorasan", lambda lon, lat, z: (lon >= 56.5) & (lat >= 34.0)),
    ("Sistan/Makran", lambda lon, lat, z: (lon >= 56.5) & (lat < 34.0)),
    ("Gulf coast", lambda lon, lat, z: (lat < 30.0) & (z < 300)),
    ("Syria/Arabia desert", lambda lon, lat, z: (lon < 44.5) & (lat < 34.3)),
)
"""Diagnostic regions (lon/lat/elevation tests, the first match wins; else "other")."""


def region_of_nodes(area: StudyArea) -> np.ndarray:
    """The :data:`REGIONS` label of every mesh node (object array; "other" if none
    matches), the Alborz split into :data:`ALBORZ_N` and :data:`ALBORZ_S`."""
    ll = area.projection.inverse(area.mesh.sample_points)
    z = area.layers["elevation"].values(0.0, area.mesh.sample_points)
    out = np.full(area.mesh.n_nodes, "other", dtype=object)
    for name, test in REGIONS[::-1]:
        out[test(ll[:, 0], ll[:, 1], z)] = name
    # the faces by where the water goes: the Caspian (north) or the plateau (south)
    from eranshahr.systems.production import closed_basins, downslope

    rec = downslope(area.mesh, z)
    term, _ = closed_basins(rec, np.ones(len(z)))
    north = z[term] < -10.0
    alborz = out == ALBORZ
    out[alborz & north] = ALBORZ_N
    out[alborz & ~north] = ALBORZ_S
    return out


SAWAD: Final = "Sawad (central)"
"""The central alluvium around Ctesiphon (a :data:`REGIONS` label)."""


# ----------------------------------------------------------------------------- ensembles

_LOADED: dict[tuple[str | None, str], tuple[StudyArea, Any, DataPaths]] = {}


def _loaded(
    data: str | None, geometry: Literal["plane", "sphere"] = "plane"
) -> tuple[StudyArea, Any, DataPaths]:
    """The study area, gazetteer and data paths, built from the cache once per
    process (per geometry)."""
    key = (data, geometry)
    if key not in _LOADED:
        paths = DataPaths.default() if data is None else DataPaths.under(data)
        _LOADED[key] = (build(paths, geometry=geometry), places(paths), paths)
    return _LOADED[key]


@dataclass(frozen=True)
class Members:
    """The member factory of an ensemble (:func:`eranshahr.analysis.run_ensemble`):
    ``Members(Drought)(seed)`` is :func:`simulate` of the scenario on the study area
    (built from the cache under ``data``, default ``DataPaths.default()``; once per
    process) with the Pleiades gazetteer when cached. Picklable, for worker processes.
    ``geometry="sphere"``: on the sphere patch (G1); recorded in the identity only then,
    so planar ensembles keep theirs."""

    scenario: type[Baseline] = Baseline
    t0: float = PERIOD[0]
    t1: float = PERIOD[1]
    snapshot_times: tuple[float, ...] = ()
    snapshot_variables: tuple[str, ...] = ("population",)
    data: str | None = None
    geometry: Literal["plane", "sphere"] = "plane"

    def area(self) -> StudyArea:
        return _loaded(self.data, self.geometry)[0]

    def __call__(self, seed: int) -> Any:
        area, gazetteer, _ = _loaded(self.data, self.geometry)
        return simulate(
            area,
            self.scenario,
            seed=seed,
            t0=self.t0,
            t1=self.t1,
            places=gazetteer,
            snapshot_times=self.snapshot_times,
            snapshot_variables=self.snapshot_variables,
        )

    def inputs(self) -> dict[str, Any]:
        """The identity of the data the members read (checked when an ensemble is
        resumed): the data directories, the cache keys of the study area's products, the
        mesh file (its name carries its hash) and the gazetteer's cache key."""
        area, gazetteer, paths = _loaded(self.data, self.geometry)
        out = {
            "raw": str(paths.raw.resolve()),
            "cache": str(paths.cache.resolve()),
            "products": {k: list(v) for k, v in sorted(area.products.items())},
            "mesh": area.mesh_path.name if area.mesh_path is not None else None,
            "places": getattr(gazetteer, "key", None),
        }
        if self.geometry != "plane":
            out["geometry"] = self.geometry
        return out

    def describe(self) -> dict[str, Any]:
        cls = self.scenario
        module = "__main__" if cls.__module__ == "__mp_main__" else cls.__module__
        out: dict[str, Any] = {
            "scenario": f"{module}.{cls.__qualname__}",
            "fingerprint": cls.fingerprint(),
            "t0": self.t0,
            "t1": self.t1,
            "snapshot_times": list(self.snapshot_times),
            "snapshot_variables": list(self.snapshot_variables),
        }
        if self.geometry != "plane":
            out["geometry"] = self.geometry
        return out
