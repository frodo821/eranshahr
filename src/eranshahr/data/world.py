"""The global data products (G2, ``docs/global.md`` §3, §6 G2).

:func:`build_global_products` extracts (or loads from the cache) every global product the
global runs need, over the whole globe ``(-180, -90, 180, 90)``:

==================================  =========================================================
name                                product
==================================  =========================================================
``elevation``                       ETOPO 2022 60" surface, block mean x5 (5' cells)
``subgrid_terrain``                 :func:`~eranshahr.data.terrain.subgrid_terrain` (10'; cells
                                    below 0 m inside the Natural Earth land count as land, G3)
``temperature``                     CHELSA-TraCE21k bio01, block mean x10 (5'), the period
``precipitation``                   CHELSA-TraCE21k bio12, idem
``precipitation_warmest_quarter``   CHELSA-TraCE21k bio18, idem
``precipitation_coldest_quarter``   CHELSA-TraCE21k bio19, idem
``population_density``              HYDE 3.5 base (manual download), the period
``population_density_lower``        HYDE 3.5 lower
``population_density_upper``        HYDE 3.5 upper
``cropland_fraction``               HYDE 3.5 base cropland
``irrigated_fraction``              HYDE 3.5 base total irrigated
``rivers``                          HydroRIVERS v1.0, the nine regions, upstream area >= 1000 km²
``coastline``, ``land``, ``lakes``  Natural Earth 10m (lakes without reservoirs)
``land_fraction``                   :func:`~eranshahr.data.landmask.land_fraction_raster` of the
                                    Natural Earth land (5' cells from a 1' mask, G3)
``cities``                          Reba et al. 2016 ``city_seeds`` for the period (Chandler
                                    and Modelski; NC-SA: local use only, never redistribute)
==================================  =========================================================

Once built, the products come from the cache alone: the raw files may be deleted (the
keys depend on the request, never on the raw files). Nothing is downloaded unless
``download=True`` (and HYDE never is: it raises
:class:`~eranshahr.data.source.ManualDownloadRequired` with the instructions, or with
``missing="skip"`` is left out and recorded in :attr:`GlobalProducts.missing`).
The global mesh and the projection of these products onto it are G3.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from functools import partial
from types import MappingProxyType
from typing import Final, Literal

from eranshahr.data.cache import Product
from eranshahr.data.landmask import land_fraction_raster
from eranshahr.data.paths import DataPaths
from eranshahr.data.sources.chelsa import ChelsaTrace21k
from eranshahr.data.sources.etopo import Etopo2022
from eranshahr.data.sources.hyde import Hyde35
from eranshahr.data.sources.hydrorivers import HYDRORIVERS_REGIONS, HydroRivers
from eranshahr.data.sources.naturalearth import NaturalEarth
from eranshahr.data.sources.reba import Reba2016
from eranshahr.data.terrain import WORLD_BBOX, subgrid_terrain

__all__ = [
    "CHELSA_LAYERS",
    "HYDE_LAYERS",
    "WORLD_BBOX",
    "GlobalDataConfig",
    "GlobalProducts",
    "build_global_products",
]

CHELSA_LAYERS: Final = (
    ("temperature", "bio01"),
    ("precipitation", "bio12"),
    ("precipitation_warmest_quarter", "bio18"),
    ("precipitation_coldest_quarter", "bio19"),
)
"""Global product name and CHELSA-TraCE21k variable."""
HYDE_LAYERS: Final = (
    ("population_density", "base", "population_density"),
    ("population_density_lower", "lower", "population_density"),
    ("population_density_upper", "upper", "population_density"),
    ("cropland_fraction", "base", "cropland"),
    ("irrigated_fraction", "base", "total_irrigated"),
)
"""Global product name, HYDE 3.5 variant and variable."""


@dataclass(frozen=True)
class GlobalDataConfig:
    """What :func:`build_global_products` extracts (defaults: ``docs/global.md`` §3)."""

    period: tuple[float, float] = (0.0, 200.0)
    """First and last astronomical year (HYDE steps and CHELSA centuries around it)."""
    etopo_aggregate: int = 5
    """60" ETOPO cells per block of the elevation product (5: 5' cells)."""
    terrain_block: int = 10
    """60" ETOPO cells per block of ``subgrid_terrain`` (10: 10' blocks)."""
    chelsa_aggregate: int = 10
    """30" CHELSA cells per block (10: 5' cells)."""
    river_min_upland_km2: float = 1000.0
    """Reaches kept in the river product drain at least this area."""
    river_regions: tuple[str, ...] = HYDRORIVERS_REGIONS
    chelsa_layers: tuple[tuple[str, str], ...] = CHELSA_LAYERS
    hyde_layers: tuple[tuple[str, str, str], ...] = HYDE_LAYERS
    vectors: tuple[str, ...] = ("coastline", "land", "lakes")
    """The Natural Earth layers."""
    city_window: float = 100.0
    """Years around the period in which a city's population counts (``city_seeds``)."""
    city_merge_km: float = 10.0
    """Same-named cities of Chandler and Modelski this close are one city."""

    def __post_init__(self) -> None:
        if not self.period[0] <= self.period[1]:
            raise ValueError(f"period must be (start, end), got {self.period}")


@dataclass(frozen=True)
class GlobalProducts:
    """The products by name, and the ones left out (``missing="skip"``) with why."""

    config: GlobalDataConfig
    products: Mapping[str, Product]
    missing: Mapping[str, str] = field(default_factory=dict)

    def keys(self) -> dict[str, str]:
        """Cache key of each product, by name."""
        return {name: p.key for name, p in sorted(self.products.items())}


type Progress = Callable[[str], None]


def build_global_products(
    paths: DataPaths | None = None,
    config: GlobalDataConfig | None = None,
    *,
    download: bool = False,
    missing: Literal["raise", "skip"] = "raise",
    progress: Progress | None = None,
) -> GlobalProducts:
    """Extract (or load from the cache) every global product of ``config`` (module
    docstring). ``download``: fetch the scriptable raw files first (ETOPO 0.47 GB,
    CHELSA 1.3 GB per century for the four variables, HydroRIVERS 0.56 GB, Natural Earth
    9 MB, Reba et al. 1.4 MB). ``missing="skip"``: a product whose raw files are absent
    (and not cached) is left out and recorded in :attr:`GlobalProducts.missing` instead of
    raising."""
    paths = paths or DataPaths.default()
    config = config or GlobalDataConfig()
    times = (float(config.period[0]), float(config.period[1]))
    out: dict[str, Product] = {}
    skipped: dict[str, str] = {}

    def say(text: str) -> None:
        if progress is not None:
            progress(text)

    def get(name: str, make: Callable[[], Product]) -> None:
        say(f"{name}")
        try:
            out[name] = make()
        except FileNotFoundError as exc:  # includes ManualDownloadRequired
            if missing == "raise":
                raise
            skipped[name] = str(exc)

    etopo = Etopo2022("60s")
    chelsa = ChelsaTrace21k()
    rivers = HydroRivers(config.river_regions)
    ne = NaturalEarth()
    reba = Reba2016()
    if download:
        say("fetching ETOPO 60s, CHELSA, HydroRIVERS, Natural Earth, Reba et al.")
        etopo.fetch(paths)
        for _name, var in config.chelsa_layers:
            chelsa.fetch(paths, var, times)
        rivers.fetch(paths)
        for layer in config.vectors:
            ne.fetch(paths, layer)
        reba.fetch(paths, "city_seeds")

    world = WORLD_BBOX
    get(
        "elevation",
        partial(etopo.extract, paths, "elevation", world, aggregate=config.etopo_aggregate),
    )

    def terrain() -> Product:
        land = ne.extract(paths, "land", world)
        return subgrid_terrain(paths, world, block=config.terrain_block, source=etopo, land=land)

    get("subgrid_terrain", terrain)
    for name, var in config.chelsa_layers:
        get(
            name,
            partial(chelsa.extract, paths, var, world, times, aggregate=config.chelsa_aggregate),
        )
    for name, variant, var in config.hyde_layers:
        get(name, partial(Hyde35(variant).extract, paths, var, world, times))
    minimum = config.river_min_upland_km2
    get("rivers", partial(rivers.extract, paths, "reaches", world, min_upland_km2=minimum))
    for layer in config.vectors:
        get(layer, partial(ne.extract, paths, layer, world))
    get("land_fraction", partial(land_fraction_raster, paths, world, source=ne))
    get(
        "cities",
        partial(
            reba.extract,
            paths,
            "city_seeds",
            world,
            times,
            window=config.city_window,
            merge_km=config.city_merge_km,
        ),
    )
    return GlobalProducts(config, MappingProxyType(out), MappingProxyType(skipped))
