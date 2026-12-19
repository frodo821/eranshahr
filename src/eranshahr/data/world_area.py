"""The global study area ``WORLD``: the sphere mesh and the global layers on it (G3,
``docs/global.md`` §2.4, §3.2, §6 G3).

:func:`build_world_area` (``WORLD`` by default)

1. builds (or loads) the global products of :func:`~eranshahr.data.world.build_global_products`
   for the period;
2. generates the **closed sphere mesh** with the built-in SCVT generator
   (:func:`~eranshahr.mesh.scvt.scvt_mesh`): edges of ``land_size`` (100 km) on land,
   growing linearly with the distance from that land to ``sea_size`` (400 km) at
   ``transition`` (600 km) and beyond. Land is the Natural Earth land (the
   ``land_fraction`` product's 5' cells at least half land); Antarctica (south of 60°S)
   and the Greenland ice sheet (the land polygon containing 42°W 72°N) are **coarse
   land**: meshed at sea size, as §2.8 asks. The mesh is cached in ``<cache>/meshes/`` as
   ``<name>-<key>.npz`` (the generator points and the triangles), keyed by every input of
   the generator and the land product's key;
3. projects the layers onto it (cached in ``<cache>/fields/``, keyed by the mesh key,
   the product key and :data:`~eranshahr.space.sphere.LATITUDE_VERSION`) with the centre
   rule (§3.2: the 5' cells are much smaller than the
   nodes): ``elevation``, ``temperature``, ``precipitation`` and the seasonal
   precipitation (CHELSA has no data north of 84°N: the raster is **extended to the poles
   with each column's northernmost value** before projection, :func:`extend_to_poles`),
   HYDE's population (base, lower, upper, conservative: totals are kept), cropland and
   irrigation, ``land_fraction`` and the sub-node terrain layers
   (:func:`~eranshahr.data.terrain.subgrid_terrain_layers`).

A layer is read at a longitude/latitude with :meth:`WorldArea.sample` (``"the
precipitation at x in year t"``). :func:`world_routing_graph` is the terrain routing
graph (:class:`~eranshahr.space.cost.TerrainCost`, great-circle arcs, long arcs).
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Final, Literal

import numpy as np
import shapely
from numpy.typing import ArrayLike, NDArray
from scipy.spatial import cKDTree

from eranshahr.data.cache import Product, cache_key, read_arrays, write_arrays
from eranshahr.data.grid import GeoRaster, GridProjector, GridSpec
from eranshahr.data.layers import HistoricalLayer
from eranshahr.data.licence import Licence, licences_of
from eranshahr.data.paths import DataPaths
from eranshahr.data.sources.base import load_raster, load_vector
from eranshahr.data.terrain import load_subgrid_terrain, subgrid_terrain_layers
from eranshahr.data.world import GlobalDataConfig, GlobalProducts, build_global_products
from eranshahr.layers.base import Layer
from eranshahr.layers.layerset import LayerSet
from eranshahr.layers.names import (
    CROPLAND_FRACTION,
    ELEVATION,
    IRRIGATED_FRACTION,
    LAND_FRACTION,
    POPULATION_DENSITY,
    PRECIPITATION,
    TEMPERATURE,
)
from eranshahr.mesh.scvt import mesh_quality, scvt_mesh
from eranshahr.mesh.spec import Mesh
from eranshahr.space.cost import TerrainCost
from eranshahr.space.routing import RoutingGraph
from eranshahr.space.sphere import LATITUDE_VERSION, R_Q, lonlat_to_unit, unit_to_lonlat

__all__ = [
    "GREENLAND",
    "MESH_GENERATOR",
    "P7_WORLD",
    "POPULATION_LOWER",
    "POPULATION_UPPER",
    "PRECIPITATION_COLDEST_QUARTER",
    "PRECIPITATION_WARMEST_QUARTER",
    "SUBGRID_TERRAIN",
    "WORLD",
    "WORLD_LAYERS",
    "WorldArea",
    "WorldAreaConfig",
    "build_world_area",
    "build_world_mesh",
    "extend_to_poles",
    "world_routing_graph",
    "world_size_function",
]

MESH_GENERATOR: Final = "scvt-2"
"""Version of the generator (in the mesh key)."""
GREENLAND: Final = (-42.0, 72.0)
"""A point of the Greenland ice sheet: the land polygon containing it is coarse land."""
PRECIPITATION_WARMEST_QUARTER: Final = "precipitation_warmest_quarter"
PRECIPITATION_COLDEST_QUARTER: Final = "precipitation_coldest_quarter"
POPULATION_LOWER: Final = f"{POPULATION_DENSITY.name}_lower"
POPULATION_UPPER: Final = f"{POPULATION_DENSITY.name}_upper"
SUBGRID_TERRAIN: Final = "subgrid_terrain"

_LAYERS: Final = {
    # layer name: (global product, density, fill, source, extrapolate, to the poles)
    ELEVATION.name: ("elevation", False, None, "etopo", "clamp", False),
    TEMPERATURE.name: ("temperature", False, None, "chelsa", "clamp", True),
    PRECIPITATION.name: ("precipitation", False, None, "chelsa", "clamp", True),
    PRECIPITATION_WARMEST_QUARTER: (
        "precipitation_warmest_quarter", False, None, "chelsa", "clamp", True,
    ),
    PRECIPITATION_COLDEST_QUARTER: (
        "precipitation_coldest_quarter", False, None, "chelsa", "clamp", True,
    ),
    POPULATION_DENSITY.name: ("population_density", True, 0.0, "hyde35", "error", False),
    POPULATION_LOWER: ("population_density_lower", True, 0.0, "hyde35", "error", False),
    POPULATION_UPPER: ("population_density_upper", True, 0.0, "hyde35", "error", False),
    CROPLAND_FRACTION.name: ("cropland_fraction", True, 0.0, "hyde35", "error", False),
    IRRIGATED_FRACTION.name: ("irrigated_fraction", True, 0.0, "hyde35", "error", False),
    LAND_FRACTION.name: ("land_fraction", False, None, "naturalearth", "clamp", False),
}  # fmt: skip
WORLD_LAYERS: Final = (*_LAYERS, SUBGRID_TERRAIN)
"""Every layer group :func:`build_world_area` can make (``subgrid_terrain``: the
sub-node terrain layers)."""


@dataclass(frozen=True)
class WorldAreaConfig:
    """Everything that determines the global study area (metres unless stated)."""

    name: str = "world"
    period: tuple[float, float] = (0.0, 200.0)
    """First and last astronomical year (the products' time slices around it)."""
    land_size: float = 100_000.0
    """Target edge length on land (not coarse land)."""
    sea_size: float = 400_000.0
    """Target edge length at sea and on coarse land, ``transition`` or more from land."""
    transition: float = 600_000.0
    """Distance from land over which the size grows linearly to ``sea_size``."""
    coarse_south: float = -60.0
    """Land south of this latitude (Antarctica) is coarse land."""
    coarse_greenland: bool = True
    """The Greenland ice sheet (:data:`GREENLAND`) is coarse land."""
    fine_below: float | None = None
    """Land candidates (P7, S0): if set, cells of the ``elevation`` product (5' ETOPO)
    at or above this elevation (m) are meshed at ``land_size`` like land (the shelf that
    a lower sea exposes); coarse land stays coarse. ``None`` (default): Natural Earth land
    only. Enters the mesh key only when set (existing meshes keep their keys)."""
    quadrature_level: int = 9
    iterations: int = 150
    tol: float = 1e-3
    seed: int = 0
    layers: tuple[str, ...] = WORLD_LAYERS
    data: GlobalDataConfig | None = None
    """Options of the global products (``None``: the defaults with ``period``)."""

    def __post_init__(self) -> None:
        if not self.period[0] <= self.period[1]:
            raise ValueError(f"period must be (start, end), got {self.period}")
        if not 0 < self.land_size <= self.sea_size:
            raise ValueError("need 0 < land_size <= sea_size")
        if self.transition < 0:
            raise ValueError("transition must be >= 0")
        if self.fine_below is not None and not np.isfinite(self.fine_below):
            raise ValueError("fine_below must be finite or None")
        unknown = set(self.layers) - set(WORLD_LAYERS)
        if unknown:
            raise ValueError(f"unknown layers {sorted(unknown)}; known: {WORLD_LAYERS}")

    def data_config(self) -> GlobalDataConfig:
        if self.data is not None:
            if tuple(self.data.period) != tuple(self.period):
                raise ValueError("data.period must equal period")
            return self.data
        return GlobalDataConfig(period=(float(self.period[0]), float(self.period[1])))


WORLD: Final = WorldAreaConfig()
"""The global study area (``docs/global.md`` §6 G3): land 100 km, sea 400 km, 0-200 CE."""
P7_WORLD: Final = WorldAreaConfig(name="p7", fine_below=-150.0)
"""The P7 mesh (S0, ``docs/sea-level.md`` §2): as :data:`WORLD`, with the land candidates
down to -150 m (ETOPO, 5' block means) meshed at land size. Not used by any scenario."""


@dataclass(frozen=True, eq=False)
class WorldArea:
    """The global mesh with its layers (``Licensed``)."""

    config: WorldAreaConfig
    mesh: Mesh
    layers: LayerSet
    mesh_path: Path
    products: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    """Cache keys of the global products behind each layer."""
    notes: tuple[str, ...] = ()
    missing: tuple[str, ...] = ()
    """Layers left out because their data were missing (``missing="skip"``)."""

    @property
    def licences(self) -> tuple[Licence, ...]:
        return licences_of(self.layers)

    def sample(self, name: str, t: float, lonlat: ArrayLike) -> NDArray[np.float64]:
        """Layer ``name`` at year ``t`` at the points ``lonlat`` ``(n, 2)`` (degrees;
        P1 interpolation on the mesh)."""
        pts = lonlat_to_unit(np.atleast_2d(np.asarray(lonlat, dtype=np.float64)))
        out: NDArray[np.float64] = np.asarray(self.layers[name].values(t, pts), dtype=np.float64)
        return out


type Progress = Callable[[str], None]


def _say(progress: Progress | None, text: str) -> None:
    if progress is not None:
        progress(text)


# ------------------------------------------------------------------ the mesh


def _raster_lookup(raster: GeoRaster, lonlat: NDArray[np.float64]) -> NDArray[np.float64]:
    """Nearest-cell values of a static raster at lon/lat points (NaN off the grid)."""
    g = raster.grid
    i = np.floor((np.mod(lonlat[:, 0] - g.west, 360.0)) / g.dlon).astype(np.int64)
    j = np.floor((lonlat[:, 1] - g.south) / g.dlat).astype(np.int64)
    ok = (i >= 0) & (i < g.nx) & (j >= 0) & (j < g.ny)
    out = np.full(len(lonlat), np.nan)
    out[ok] = raster.values[0][j[ok], i[ok]]
    return out


def world_size_function(
    land_fraction: GeoRaster,
    land_polygons: Sequence[object],
    config: WorldAreaConfig,
    *,
    radius: float = R_Q,
    elevation: GeoRaster | None = None,
) -> Callable[[NDArray[np.float64]], NDArray[np.float64]]:
    """The target edge length (metres) at unit vectors (module docstring): fine land is
    found **at the points the function is called with** (they must sample the sphere
    densely, as the SCVT quadrature does), so call it once with all of them.
    ``elevation``: needed when ``config.fine_below`` is set (the land candidates)."""
    if config.fine_below is not None and elevation is None:
        raise ValueError("config.fine_below needs the elevation raster")

    def size(points: NDArray[np.float64]) -> NDArray[np.float64]:
        lonlat = unit_to_lonlat(points)
        land = np.nan_to_num(_raster_lookup(land_fraction, lonlat)) >= 0.5
        if config.fine_below is not None:
            assert elevation is not None
            z = _raster_lookup(elevation, lonlat)
            land |= np.isfinite(z) & (z >= config.fine_below)
        coarse = lonlat[:, 1] < config.coarse_south
        if config.coarse_greenland:
            green = [
                part
                for g in land_polygons
                for part in getattr(g, "geoms", [g])
                if shapely.contains_xy(part, *GREENLAND)
            ]
            for g in green:
                x0, y0, x1, y1 = shapely.bounds(g)
                box = (
                    (lonlat[:, 0] >= x0)
                    & (lonlat[:, 0] <= x1)
                    & (lonlat[:, 1] >= y0)
                    & (lonlat[:, 1] <= y1)
                )
                idx = np.flatnonzero(box)
                coarse[idx[shapely.contains_xy(g, lonlat[idx, 0], lonlat[idx, 1])]] = True
        fine = land & ~coarse
        if not fine.any():
            return np.full(len(points), config.sea_size)
        chord, _ = cKDTree(points[fine]).query(points)
        dist = 2.0 * radius * np.arcsin(np.clip(chord / 2.0, 0.0, 1.0))
        ramp = np.ones(len(points)) if config.transition == 0 else dist / config.transition
        grown = config.land_size + (config.sea_size - config.land_size) * np.clip(ramp, 0.0, 1.0)
        result: NDArray[np.float64] = np.where(fine, config.land_size, grown)
        return result

    return size


def build_world_mesh(
    config: WorldAreaConfig,
    land_fraction: Product,
    land: Product,
    paths: DataPaths,
    *,
    progress: Progress | None = None,
    elevation: Product | None = None,
) -> tuple[Mesh, Path]:
    """The cached global mesh of ``config`` (module docstring) and its file.
    ``elevation``: the 5' ETOPO product, needed when ``config.fine_below`` is set."""
    spec: dict[str, object] = {
        "name": config.name,
        "generator": MESH_GENERATOR,
        "land_fraction": land_fraction.key,
        "land": land.key,
        "land_size": config.land_size,
        "sea_size": config.sea_size,
        "transition": config.transition,
        "coarse_south": config.coarse_south,
        "coarse_greenland": config.coarse_greenland,
        "quadrature_level": config.quadrature_level,
        "iterations": config.iterations,
        "tol": config.tol,
        "seed": config.seed,
        "radius": R_Q,
    }
    if config.fine_below is not None:
        if elevation is None:
            raise ValueError("config.fine_below needs the elevation product")
        spec["fine_below"] = config.fine_below
        spec["elevation"] = elevation.key
    key = cache_key(spec)
    path = paths.cache_dir("meshes", f"{config.name}-{key}.npz")
    if path.is_file():
        _say(progress, f"mesh: cached {path.name}")
        a = read_arrays(path)
        return Mesh(a["points"], a["triangles"], geometry="sphere", radius=R_Q), path
    _say(progress, "mesh: SCVT on the sphere")
    size = world_size_function(
        load_raster(land_fraction),
        list(load_vector(land).geometries),
        config,
        elevation=None
        if config.fine_below is None or elevation is None
        else load_raster(elevation),
    )
    result = scvt_mesh(
        size,
        quadrature_level=config.quadrature_level,
        iterations=config.iterations,
        tol=config.tol,
        seed=config.seed,
    )
    mesh = result.mesh
    path.parent.mkdir(parents=True, exist_ok=True)
    write_arrays(path, {"points": result.points, "triangles": mesh.triangles})
    q = mesh_quality(mesh)
    meta = {
        "key": key,
        "generator": MESH_GENERATOR,
        "nodes": mesh.n_nodes,
        "triangles": mesh.n_triangles,
        "target_nodes": result.target_nodes,
        "iterations": result.iterations,
        "max_move": result.max_move,
        "quality": {
            "min_angle_deg": q.min_angle_deg,
            "angle_p01_deg": q.angle_p01_deg,
            "aspect_median": q.aspect_median,
            "aspect_p99": q.aspect_p99,
            "aspect_max": q.aspect_max,
            "edge_km_p01_p50_p99": list(q.edge_km),
        },
    }
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(meta, sort_keys=True, indent=1) + "\n")
    os.replace(tmp, path.with_suffix(".json"))
    return mesh, path


# ------------------------------------------------------------------ the layers


def extend_to_poles(raster: GeoRaster) -> GeoRaster:
    """``raster`` with rows added up to 90°N and down to 90°S where its grid stops short,
    each holding the column's northernmost (southernmost) finite value (NaN if the column
    has none): the fill rule for CHELSA north of 84°N."""
    g = raster.grid
    north = g.south + g.ny * g.dlat
    # whole rows up to the pole; a grid offset by a sliver of a cell (CHELSA's edges are
    # half an arc-second off) stops that sliver short rather than past the pole
    add_n = max(0, int(np.ceil((90.0 - north) / g.dlat - 0.01)))
    add_s = max(0, int(np.ceil((g.south + 90.0) / g.dlat - 0.01)))
    if add_n == 0 and add_s == 0:
        return raster
    vals = raster.values.astype(np.float32)
    out = []
    for v in vals:
        finite = np.isfinite(v)
        top = np.full(g.nx, np.nan, dtype=np.float32)
        bottom = np.full(g.nx, np.nan, dtype=np.float32)
        has = finite.any(axis=0)
        j_top = g.ny - 1 - np.argmax(finite[::-1], axis=0)
        j_bot = np.argmax(finite, axis=0)
        cols = np.arange(g.nx)
        top[has] = v[j_top[has], cols[has]]
        bottom[has] = v[j_bot[has], cols[has]]
        out.append(
            np.concatenate([np.tile(bottom, (add_s, 1)), v, np.tile(top, (add_n, 1))], axis=0)
        )
    grid = GridSpec(g.west, g.south - add_s * g.dlat, g.dlon, g.dlat, g.nx, g.ny + add_s + add_n)
    return GeoRaster(grid, np.stack(out), raster.times, raster.units)


class _Fields:
    """Projected global fields cached on disk, keyed by mesh file and data product."""

    def __init__(self, paths: DataPaths, mesh: Mesh, mesh_key: str) -> None:
        self.paths, self.mesh, self.mesh_key = paths, mesh, mesh_key
        self._projectors: dict[GridSpec, GridProjector] = {}

    def projector(self, grid: GridSpec) -> GridProjector:
        if grid not in self._projectors:
            self._projectors[grid] = GridProjector.build(
                self.mesh,
                None,  # type: ignore[arg-type]  # unused on a closed sphere
                grid,
                method="centres",
            )
        return self._projectors[grid]

    def layer(
        self,
        name: str,
        product: Product,
        *,
        density: bool,
        fill: float | None,
        source: str,
        extrapolate: Literal["clamp", "error"],
        poles: bool,
    ) -> HistoricalLayer:
        spec: dict[str, object] = {
            "mesh": self.mesh_key,
            "product": product.key,
            "density": density,
            "fill": fill,
            "method": "centres",
            "latitude": LATITUDE_VERSION,
        }
        if poles:
            spec["poles"] = "northernmost-value"
        key = cache_key(spec)
        path = self.paths.cache_dir("fields", f"{name}-{key}.npz")
        raster = load_raster(product)
        kind = "conservative" if density else "area-weighted mean"
        detail = f"{product.provenance}; {kind} centres projection"
        if poles:
            detail += "; extended to the poles with each column's northernmost value"
        if path.is_file():
            arrays = read_arrays(path)
            times, snaps = arrays["times"], arrays["snapshots"]
        else:
            if poles:
                raster = extend_to_poles(raster)
            proj = self.projector(raster.grid)
            snaps = np.stack(
                [proj.project(v, density=density, fill=fill).values for v in raster.values]
            )
            times = np.asarray(raster.times if raster.times is not None else [0.0])
            write_arrays(path, {"times": times, "snapshots": snaps})
        return HistoricalLayer(
            name,
            self.mesh,
            times,
            snaps,
            source=source,
            detail=detail,
            licences=(product.licence,),
            extrapolate=extrapolate,
            unit=raster.units,
        )


def build_world_area(
    config: WorldAreaConfig = WORLD,
    paths: DataPaths | None = None,
    *,
    download: bool = False,
    missing: Literal["raise", "skip"] = "raise",
    progress: Progress | None = None,
    products: GlobalProducts | None = None,
) -> WorldArea:
    """Build (or load from the cache) the global study area (module docstring).
    ``missing="skip"``: layers whose data are absent are left out and recorded."""
    paths = paths or DataPaths.default()
    if products is None:
        products = build_global_products(
            paths, config.data_config(), download=download, missing=missing, progress=progress
        )
    got = products.products
    for needed in ("land_fraction", "land"):
        if needed not in got:
            raise FileNotFoundError(
                f"the world mesh needs the {needed!r} product: {products.missing}"
            )
    elevation = None
    if config.fine_below is not None:
        if "elevation" not in got:
            raise FileNotFoundError("the P7 mesh needs the 'elevation' product")
        elevation = got["elevation"]
    mesh, mesh_path = build_world_mesh(
        config, got["land_fraction"], got["land"], paths, progress=progress, elevation=elevation
    )
    fields = _Fields(paths, mesh, mesh_path.stem)
    built: list[Layer] = []
    keys: dict[str, tuple[str, ...]] = {}
    skipped: list[str] = []
    for name in config.layers:
        if name == SUBGRID_TERRAIN:
            continue
        product_name, density, fill, source, extrapolate, poles = _LAYERS[name]
        if product_name not in got:
            skipped.append(f"{name}: {products.missing.get(product_name, 'not built')}")
            continue
        _say(progress, f"layer {name}")
        p = got[product_name]
        built.append(
            fields.layer(
                name,
                p,
                density=density,
                fill=fill,
                source=source,
                extrapolate=extrapolate,  # type: ignore[arg-type]
                poles=poles,
            )
        )
        keys[name] = (p.key,)
    if SUBGRID_TERRAIN in config.layers:
        if SUBGRID_TERRAIN in got:
            _say(progress, "layer subgrid terrain")
            p = got[SUBGRID_TERRAIN]
            proj = fields.projector(load_subgrid_terrain(p).grid)
            for layer in subgrid_terrain_layers(p, proj):
                built.append(layer)
                keys[layer.name] = (p.key,)
        else:
            skipped.append(f"{SUBGRID_TERRAIN}: {products.missing.get(SUBGRID_TERRAIN)}")
    notes = (f"closed sphere mesh {mesh_path.name}: {mesh.n_nodes} nodes, SCVT ({MESH_GENERATOR})",)
    return WorldArea(
        config,
        mesh,
        LayerSet.of(*built),
        mesh_path,
        MappingProxyType(keys),
        notes,
        tuple(skipped),
    )


def world_routing_graph(
    area: WorldArea, t: float, *, rings: int = 2, cost: TerrainCost | None = None
) -> RoutingGraph:
    """The terrain routing graph of ``area`` at year ``t``: the
    :class:`~eranshahr.space.cost.TerrainCost` field of its layers (elevation, land
    fraction, precipitation; each optional) and great-circle arcs, long arcs up to
    ``rings`` edges apart."""
    field_ = (cost or TerrainCost()).field(area.mesh, area.layers, t)
    return RoutingGraph.from_mesh(field_, rings=rings)
