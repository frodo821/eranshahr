"""The world around 1 CE (G4, ``docs/global.md`` §1, §4, §6 G4): production and population
on the global mesh, 0-200 CE, against HYDE 3.5.

    from scenarios.world import WorldMembers
    sim = WorldMembers()(seed=0)   # 0 -> 200 CE
    sim.run()

The study area is :data:`~eranshahr.data.world_area.WORLD` (the SCVT sphere mesh, about
22,000 nodes: land 100 km, sea 400 km) with its layers (ETOPO, CHELSA-TraCE21k with the
seasonal quarters, HYDE 3.5, Natural Earth, the sub-node terrain), and the inputs G4 adds
(:func:`world_inputs`):

- the crop and livestock availability around 1 CE (:data:`~eranshahr.data.crop_ranges.CROPS_1CE`:
  the diffusion limits as polygons with soft edges; the environmental limits are rules on
  the climate in the livelihoods; ``ranges="boxes"``: the first lon/lat boxes, for
  comparison);
- the summer-rain share ``summer_rain_share`` from CHELSA bio18 and bio19;
- the rivers, coasts and lakes as node areas (:mod:`eranshahr.data.world_water`): the river
  band raises HYDE's irrigated fraction to ``river_irrigable_fraction * cropland`` (as the
  regional ``irrigation`` effect), the fishing waters;
- the cities: Reba, Reitsma & Seto (2016) city seeds of the period (NC-SA, local use only:
  never redistributed), as point sites at their nodes.

Systems: production on the global livelihood table
(:data:`~eranshahr.systems.livelihoods_world.WORLD_LIVELIHOODS`, the state's grain eaten by
the ruling households, ``state_grain="elite"``, §4.4), demography (a 20-year spin-up as in
the regional baseline), local exchange and migration. No polities, wars, trade or epidemics
(G5, G6). Initial population: HYDE 3.5 base at the start. Nothing is tuned to HYDE: the
parameters are the regional defaults and the literature placeholders of the new
livelihoods.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar, Final

import numpy as np

from eranshahr.core.uncertain import Param
from eranshahr.data import DataPaths
from eranshahr.data.crop_ranges import CROPS_1CE, CROPS_1CE_BOXES, SOFT_EDGE, crop_layers
from eranshahr.data.sources.base import load_vector
from eranshahr.data.world import build_global_products
from eranshahr.data.world_area import (
    PRECIPITATION_COLDEST_QUARTER,
    PRECIPITATION_WARMEST_QUARTER,
    WORLD,
    WorldArea,
    WorldAreaConfig,
    build_world_area,
)
from eranshahr.data.world_water import RIVER_IRRIGABLE_FRACTION, WaterParams, water_layers
from eranshahr.engine.build import initial_population
from eranshahr.engine.system import System
from eranshahr.features.base import FeatureLayer
from eranshahr.features.sites import SiteLayer
from eranshahr.layers.base import Layer
from eranshahr.layers.layerset import LayerSet
from eranshahr.layers.names import CROPLAND_FRACTION, IRRIGATED_FRACTION, LAND_FRACTION
from eranshahr.layers.override import Override
from eranshahr.mesh.fields import MeshFieldLayer
from eranshahr.scenario.dsl import Params, Scenario
from eranshahr.state.world import World
from eranshahr.systems import (
    DemographyParams,
    DemographySystem,
    LocalExchange,
    LocalExchangeParams,
    Migration,
    MigrationParams,
    ProductionParams,
    ProductionSystem,
)
from eranshahr.systems.common import FAMINE_THRESHOLD
from eranshahr.systems.livelihoods_world import (
    SUMMER_RAIN_SHARE,
    WORLD_LIVELIHOODS,
    WorldLandParams,
)

__all__ = [
    "SPIN_UP",
    "WorldBaseline",
    "WorldInputs",
    "WorldMembers",
    "data_key",
    "simulate",
    "world_inputs",
]

SPIN_UP: Final = 20.0
"""Years without births, deaths or famine at the start (the regional baseline's)."""
PERIOD: Final = (0.0, 200.0)


@dataclass(frozen=True, eq=False)
class WorldInputs:
    """The study area and what G4 adds to it (module docstring)."""

    area: WorldArea
    layers: tuple[Layer, ...]
    cities: SiteLayer
    keys: Mapping[str, Any]
    """Cache keys of the inputs (the identity of an ensemble)."""
    ranges: str = "rules"
    """``"rules"`` (polygons and climate rules) or ``"boxes"`` (the first ranges)."""
    paths: DataPaths | None = None
    """The data directories the inputs were read from (the historical timeline is read
    from the same)."""


def summer_rain_layer(area: WorldArea) -> MeshFieldLayer:
    """``summer_rain_share = P_wq / (P_wq + P_cq)`` on the mesh at the CHELSA snapshot
    times (clipped to [0, 1]; 0.5 where both quarters are dry): bio18 can exceed the annual
    total in a few hyper-arid cells and the quarters can overlap (G2), hence the ratio of
    the two quarters, not of the annual total."""
    wq = area.layers[PRECIPITATION_WARMEST_QUARTER]
    cq = area.layers[PRECIPITATION_COLDEST_QUARTER]
    times = np.asarray(getattr(wq, "times", [0.0]), dtype=np.float64)
    nodes = area.mesh.nodes
    snaps = []
    for t in times:
        a = np.clip(np.nan_to_num(np.asarray(wq.values(float(t), nodes))), 0.0, None)
        b = np.clip(np.nan_to_num(np.asarray(cq.values(float(t), nodes))), 0.0, None)
        tot = a + b
        snaps.append(np.where(tot > 0, a / np.where(tot > 0, tot, 1.0), 0.5))
    return MeshFieldLayer(
        SUMMER_RAIN_SHARE,
        area.mesh,
        times,
        np.clip(np.stack(snaps), 0.0, 1.0),
        source="chelsa",
        detail="bio18 / (bio18 + bio19), CHELSA-TraCE21k (CC-BY-SA-4.0 as treated)",
        extrapolate="clamp",
    )


def city_sites(area: WorldArea, paths: DataPaths) -> tuple[SiteLayer, str]:
    """The Reba et al. (2016) city seeds of the area's period as point sites
    (``population``: the seed's; NC-SA, never redistributed) and the product key."""
    products = build_global_products(paths, area.config.data_config(), missing="skip")
    product = products.products.get("cities")
    if product is None:
        return SiteLayer.of([], np.zeros((0, 2)), []), ""
    v = load_vector(product)
    import shapely

    pts = shapely.get_coordinates(np.asarray(v.geometries, dtype=object))
    pop = np.asarray(v.columns["population"], dtype=np.float64)
    ids = np.asarray(v.columns["id"]).astype(np.int64)
    from eranshahr.data.sources.reba import city_meta

    try:
        names = [str(m.get("name", "")) for m in city_meta(product)]
    except (KeyError, ValueError):
        names = []
    return (
        SiteLayer.of(
            [str(int(i)) for i in ids],
            pts,
            [{"population": float(x)} for x in pop],
            names=names or None,
        ),
        product.key,
    )


_INPUTS: dict[tuple[str, str, WorldAreaConfig, WaterParams, str], WorldInputs] = {}


def data_key(paths: DataPaths) -> tuple[str, str]:
    """The resolved raw and cache directories (part of the per-process caches' keys)."""
    return str(paths.raw.resolve()), str(paths.cache.resolve())


RANGES: Final = ("rules", "boxes")


def world_inputs(
    paths: DataPaths | None = None,
    config: WorldAreaConfig = WORLD,
    water: WaterParams | None = None,
    *,
    data: str | None = None,
    ranges: str = "rules",
) -> WorldInputs:
    """The study area and G4's inputs, built from the cache once per process and data
    directories (``paths``, else ``data``'s, else the default; resolved)."""
    water = water or WaterParams()
    if ranges not in RANGES:
        raise ValueError(f"ranges must be one of {RANGES}, got {ranges!r}")
    paths = paths or (DataPaths.default() if data is None else DataPaths.under(data))
    key = (*data_key(paths), config, water, ranges)
    if key in _INPUTS:
        return _INPUTS[key]
    area = build_world_area(config, paths, missing="skip")
    products = build_global_products(paths, config.data_config(), missing="skip").products
    mesh = area.mesh
    land = np.asarray(area.layers[LAND_FRACTION.name].values(0.0, mesh.nodes), dtype=np.float64)
    flat = (
        np.asarray(area.layers[water.flat_slope].values(0.0, mesh.nodes), dtype=np.float64)
        if water.flat_slope in area.layers
        else None
    )
    presence = CROPS_1CE if ranges == "rules" else CROPS_1CE_BOXES
    soft = SOFT_EDGE if ranges == "rules" else 0.0
    extra: list[Layer] = [*crop_layers(mesh, presence, period=config.period, soft_edge=soft)]
    extra.append(summer_rain_layer(area))
    extra += water_layers(
        mesh, products, land, flat, paths, params=water, mesh_key=area.mesh_path.stem
    )
    cities, city_key = city_sites(area, paths)
    keys = {
        "mesh": area.mesh_path.name,
        "products": {k: list(v) for k, v in sorted(area.products.items())},
        "water": {k: products[k].key for k in ("rivers", "coastline", "lakes", "land")},
        "water_params": dataclasses.asdict(water),
        "cities": city_key,
        "crops": [r.source for r in presence.ranges],
        "ranges": ranges,
    }
    out = WorldInputs(area, tuple(extra), cities, keys, ranges, paths)
    _INPUTS[key] = out
    return out


def _river_irrigation(layers: LayerSet) -> Override:
    """``irrigated_fraction := max(HYDE, river_irrigable_fraction * cropland)``."""
    band = layers[RIVER_IRRIGABLE_FRACTION]
    crop = layers[CROPLAND_FRACTION.name]

    def fn(t: float, points: Any, values: Any) -> Any:
        b = np.asarray(band.values(t, points), dtype=np.float64)
        c = np.clip(np.asarray(crop.values(t, points), dtype=np.float64), 0.0, 1.0)
        return np.maximum(values, np.nan_to_num(b) * c)

    return Override(
        "river_band_irrigation",
        fn,
        detail="the river band irrigates its share of the node's cropland (docs/global.md §2.9)",
    )


class WorldBaseline(Scenario):
    """Production and population on the global mesh (module docstring)."""

    params: ClassVar[dict[str, Param]] = {}

    def __init__(self, inputs: WorldInputs | None = None) -> None:
        self.inputs = inputs

    @classmethod
    def input_keys(cls, inputs: WorldInputs) -> dict[str, Any]:
        """The identity of the data the scenario reads besides ``inputs.keys`` (an
        ensemble's ``inputs``; the historical modes add the timeline's)."""
        return {}

    def layers(self, base: LayerSet, p: Params) -> LayerSet:
        layers = super().layers(base, p)
        if self.inputs is None:
            return layers
        for layer in self.inputs.layers:
            layers = layers.with_layer(layer)
        if IRRIGATED_FRACTION.name in layers and RIVER_IRRIGABLE_FRACTION in layers:
            layers = layers.override(IRRIGATED_FRACTION.name, _river_irrigation(layers))
        return layers

    def features(self, base: Mapping[str, FeatureLayer], p: Params) -> Mapping[str, FeatureLayer]:
        out = dict(super().features(base, p))
        if self.inputs is not None:
            out["cities"] = self.inputs.cities
        return out

    def system_params(self, p: Params) -> dict[str, Any]:
        """The parameter dataclasses of the systems (a variant changes one with
        ``dataclasses.replace`` on ``super().system_params(p)[name]``)."""
        famine = FAMINE_THRESHOLD
        return {
            "production": ProductionParams(
                livelihoods=WORLD_LIVELIHOODS,
                world=WorldLandParams(
                    range_rules=self.inputs is None or self.inputs.ranges == "rules"
                ),
                state_grain="elite",
            ),
            "demography": DemographyParams(famine_threshold=famine, spin_up=SPIN_UP),
            "local_exchange": LocalExchangeParams(),
            "migration": MigrationParams(famine_threshold=famine),
        }

    def systems(self, p: Params) -> Sequence[System | str]:
        sp = self.system_params(p)
        return (
            ProductionSystem(sp["production"]),
            DemographySystem(sp["demography"]),
            LocalExchange(sp["local_exchange"]),
            Migration(sp["migration"]),
        )

    def initial(self, layers: LayerSet, world: World, p: Params, t0: float) -> Mapping[str, Any]:
        """HYDE's population at the run's start ``t0``."""
        return {"population": initial_population(layers, world, t0)}


def simulate(
    inputs: WorldInputs,
    scenario: type[WorldBaseline] = WorldBaseline,
    *,
    seed: int = 0,
    t0: float = PERIOD[0],
    t1: float = PERIOD[1],
    snapshot_times: Sequence[float] = (),
    snapshot_variables: Sequence[str] = ("population",),
) -> Any:
    """A ready-to-run simulation of ``scenario`` on the world over ``[t0, t1]``."""
    from eranshahr.engine.build import simulation
    from eranshahr.space.cost import TerrainCost

    area = inputs.area
    return simulation(
        scenario(inputs),
        mesh=area.mesh,
        layers=area.layers,
        features={},
        seed=seed,
        t0=t0,
        t1=t1 + 0.5,
        cost=TerrainCost(),
        snapshot_times=snapshot_times,
        snapshot_variables=snapshot_variables,
    )


@dataclass(frozen=True)
class WorldMembers:
    """The member factory of a global ensemble (picklable; the inputs are built once per
    process)."""

    scenario: type[WorldBaseline] = WorldBaseline
    t0: float = PERIOD[0]
    t1: float = PERIOD[1]
    snapshot_times: tuple[float, ...] = ()
    snapshot_variables: tuple[str, ...] = ("population",)
    data: str | None = None
    ranges: str = "rules"

    def __call__(self, seed: int) -> Any:
        return simulate(
            world_inputs(data=self.data, ranges=self.ranges),
            self.scenario,
            seed=seed,
            t0=self.t0,
            t1=self.t1,
            snapshot_times=self.snapshot_times,
            snapshot_variables=self.snapshot_variables,
        )

    def inputs(self) -> dict[str, Any]:
        inputs = world_inputs(data=self.data, ranges=self.ranges)
        return {**inputs.keys, **self.scenario.input_keys(inputs)}

    def describe(self) -> dict[str, Any]:
        cls = self.scenario
        module = "__main__" if cls.__module__ == "__mp_main__" else cls.__module__
        return {
            "scenario": f"{module}.{cls.__qualname__}",
            "fingerprint": cls.fingerprint(),
            "t0": self.t0,
            "t1": self.t1,
            "snapshot_times": list(self.snapshot_times),
            "snapshot_variables": list(self.snapshot_variables),
            "ranges": self.ranges,
        }
