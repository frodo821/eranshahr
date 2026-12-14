"""Study areas: a mesh over a lon/lat box with every historical layer projected onto it.

:func:`build_study_area` is generic: given a :class:`StudyAreaConfig` (lon/lat bbox,
planar projection, period, mesh backend and sizes, data options), it

1. reads the Natural Earth coastline and land, HydroRIVERS reaches and GRWL widths;
2. builds the :class:`~eranshahr.mesh.spec.MeshSpec`: the domain is the projected bbox;
   constraints are the coastline (tag ``"coast"``) and the **stable main stems** (rivers
   draining at least ``river_constraint_upland_km2``, tag ``"river"``: the P2d decision to
   embed only stable main stems); the size grows linearly from ``fine_size`` on the
   constraints to ``coarse_size`` at ``transition`` metres from them;
3. generates the mesh with ``backend`` (``"gmsh"`` when installed, else ``"builtin"``,
   which supports neither constraints nor a size field: they are then dropped
   **explicitly**, the mesh is uniform at ``builtin_size`` and a note says so), cached in
   ``<cache>/meshes/`` as ``.msh`` keyed by the spec's hash;
4. projects the layers (cached in ``<cache>/fields/``): ``elevation`` (ETOPO 2022),
   ``temperature`` and ``precipitation`` (CHELSA-TraCE21k centuries over the period),
   ``population_density`` with its HYDE ``lower``/``upper`` bounds
   (``population_density_lower``/``_upper``), ``cropland_fraction``,
   ``irrigated_fraction`` (HYDE base) and ``land_fraction`` (Natural Earth; or, when
   ``water_bodies`` are given, derived from water surface levels over the ETOPO bed with
   a ``water_depth`` layer, see :mod:`eranshahr.data.water`, the level layers
   ``water_levels`` added to the set);
5. builds the ``rivers`` :class:`~eranshahr.features.river.RiverLayer` (HydroRIVERS +
   GRWL widths).

``geometry="sphere"`` (G1, ``docs/global.md`` §2.4, §3.4) runs the same study area as a
**sphere patch**: the planar mesh above (same spec, same cache file) is lifted onto the
authalic sphere (:func:`~eranshahr.mesh.sphere.lift_mesh`), and from there on the run's
planar coordinates are the gnomonic chart tangent at the projection's origin
(:attr:`StudyArea.projection` is its :class:`~eranshahr.space.chart.ChartProjection`):
the land and coastline are projected into that chart, the rivers' coordinates mapped
into it (:func:`~eranshahr.data.rivers.map_river_data`: the same vertices, so the
embedded main stems stay on their mesh edges), and the layers are
projected onto the lifted mesh with the sphere ``GridProjector`` and cached under new keys
(the mesh key plus ``"+lift-authalic.<SPHERE_PRODUCTS>"``). Planar products and their
keys are unchanged.

The result is a :class:`StudyArea`: the mesh, a ``LayerSet`` (a scenario's base layers),
the feature layers, and the licences behind them (it is
:class:`~eranshahr.data.licence.Licensed`). Nothing is downloaded unless
``download=True``; a missing HYDE file raises
:class:`~eranshahr.data.source.ManualDownloadRequired` with instructions, or with
``missing="skip"`` leaves those layers out and records why in ``StudyArea.missing``.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final, Literal

import numpy as np
import shapely
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from eranshahr.data.cache import Product, cache_key, read_arrays, write_arrays
from eranshahr.data.coast import (
    clean_land,
    coast_constraints,
    land_fraction_field,
    project_geometry,
    river_constraints,
    sanitize_constraints,
)
from eranshahr.data.grid import BBox, GridProjector, GridSpec, check_bbox
from eranshahr.data.layers import HistoricalLayer, raster_layer
from eranshahr.data.licence import Licence, licences_of
from eranshahr.data.paths import DataPaths
from eranshahr.data.rivers import RiverData, RiverOptions, build_river_network, map_river_data
from eranshahr.data.source import ManualDownloadRequired
from eranshahr.data.sources.base import load_raster, load_vector
from eranshahr.data.sources.chelsa import ChelsaTrace21k
from eranshahr.data.sources.etopo import Etopo2022
from eranshahr.data.sources.grwl import Grwl
from eranshahr.data.sources.hyde import Hyde35
from eranshahr.data.sources.hydrorivers import HydroRivers
from eranshahr.data.sources.naturalearth import NaturalEarth
from eranshahr.data.water import WaterBody, WaterModel, water_layers
from eranshahr.features.base import FeatureLayer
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
from eranshahr.mesh.backend import available_backends, generate_mesh, get_backend
from eranshahr.mesh.io import read_mesh, write_mesh
from eranshahr.mesh.spec import ConstraintCurve, Geometry, Mesh, MeshSpec
from eranshahr.mesh.sphere import LIFT, lift_mesh
from eranshahr.space.chart import ChartProjection
from eranshahr.space.projection import Projection, lonlat_box

__all__ = [
    "ALL_LAYERS",
    "POPULATION_LOWER",
    "POPULATION_UPPER",
    "SPHERE_PRODUCTS",
    "Progress",
    "StudyArea",
    "StudyAreaConfig",
    "build_study_area",
    "build_study_mesh",
]

POPULATION_LOWER: Final = f"{POPULATION_DENSITY.name}_lower"
"""Layer name of HYDE's lower population estimate."""
POPULATION_UPPER: Final = f"{POPULATION_DENSITY.name}_upper"
"""Layer name of HYDE's upper population estimate."""

ALL_LAYERS: Final = (
    ELEVATION.name,
    TEMPERATURE.name,
    PRECIPITATION.name,
    POPULATION_DENSITY.name,
    POPULATION_LOWER,
    POPULATION_UPPER,
    CROPLAND_FRACTION.name,
    IRRIGATED_FRACTION.name,
    LAND_FRACTION.name,
)
"""Every layer :func:`build_study_area` can make."""


@dataclass(frozen=True)
class StudyAreaConfig:
    """Everything that determines a study area (metres and km² unless stated)."""

    name: str
    """Short identifier (cache file names)."""
    bbox: BBox
    """``(lon_min, lat_min, lon_max, lat_max)`` in degrees."""
    projection: Projection
    period: tuple[float, float]
    """First and last astronomical year of interest (data around it are loaded)."""
    backend: str | None = None
    """Mesh backend name; ``None``: ``"gmsh"`` if installed, else ``"builtin"``."""
    fine_size: float = 5_000.0
    """Mesh size on the coastline and the embedded rivers."""
    coarse_size: float = 25_000.0
    """Mesh size far (``transition`` or more) from them."""
    transition: float = 60_000.0
    """Distance over which the size grows linearly from fine to coarse."""
    builtin_size: float = 15_000.0
    """Uniform size when the backend has no size field (``builtin``)."""
    boundary_points_per_side: int = 128
    """Vertices per side of the projected bbox (meridians and parallels curve)."""
    river_min_upland_km2: float = 10_000.0
    """Rivers in the feature layer drain at least this area."""
    river_constraint_upland_km2: float = 100_000.0
    """Main stems embedded in the mesh drain at least this area."""
    river_simplify: float = 2_000.0
    """Douglas-Peucker tolerance of river control points."""
    coast_simplify: float = 1_000.0
    """Douglas-Peucker tolerance of the coastline constraints."""
    coast_min_length: float = 20_000.0
    """Shorter coast pieces (and smaller islands, by ``min_length**2``) are dropped."""
    constraint_margin: float = 5_000.0
    """Constraints stay this far inside the domain (and rivers inside the land)."""
    chelsa_aggregate: int = 2
    """CHELSA 30" cells are block-averaged by this factor before projection."""
    etopo_aggregate: int = 4
    """ETOPO 15" cells are block-averaged by this factor before projection."""
    layers: tuple[str, ...] = ALL_LAYERS
    """Which layers to build (a subset of :data:`ALL_LAYERS`)."""
    water_bodies: tuple[WaterBody, ...] = ()
    """Seas and lakes whose levels decide land and water (:mod:`eranshahr.data.water`);
    empty: ``land_fraction`` from the Natural Earth land, fixed. Needs ``elevation``."""
    water_levels: tuple[Layer, ...] = ()
    """The level layers of ``water_bodies`` (one per level name they use), added to the
    layer set (scenario parameters: override them to move the coast)."""
    geometry: Geometry = "plane"
    """``"plane"``: the run lives in ``projection``'s plane; ``"sphere"``: the planar mesh
    is lifted onto the sphere and the run's plane is the gnomonic chart tangent at
    ``projection``'s origin (module docstring)."""

    def __post_init__(self) -> None:
        if self.geometry not in ("plane", "sphere"):
            raise ValueError(f"geometry must be 'plane' or 'sphere', got {self.geometry!r}")
        object.__setattr__(self, "bbox", check_bbox(self.bbox))
        unknown = set(self.layers) - set(ALL_LAYERS)
        if unknown:
            raise ValueError(f"unknown layers {sorted(unknown)}; known: {ALL_LAYERS}")
        if not self.period[0] <= self.period[1]:
            raise ValueError(f"period must be (start, end), got {self.period}")
        if not 0 < self.fine_size <= self.coarse_size:
            raise ValueError("need 0 < fine_size <= coarse_size")
        if self.water_bodies:
            given = {layer.name for layer in self.water_levels}
            needed = {b.level for b in self.water_bodies}
            if needed - given:
                raise ValueError(f"water levels missing for {sorted(needed - given)}")
            if ELEVATION.name not in self.layers:
                raise ValueError("water bodies need the elevation layer (the bed)")

    @property
    def mesh_backend(self) -> str:
        if self.backend is not None:
            return self.backend
        return "gmsh" if "gmsh" in available_backends() else "builtin"

    def times(self) -> tuple[float, float]:
        return (float(self.period[0]), float(self.period[1]))


@dataclass(frozen=True, eq=False)
class StudyArea:
    """A meshed study area with its historical layers and features (``Licensed``)."""

    config: StudyAreaConfig
    mesh: Mesh
    spec: MeshSpec
    """The spec the mesh was generated from (constraints dropped for ``builtin``)."""
    layers: LayerSet
    """The base layers of a run (see ``Scenario.realize``)."""
    features: Mapping[str, FeatureLayer]
    """Feature layers by name (``"rivers"``), usable in an ``EffectContext``."""
    feature_data: Mapping[str, RiverData]
    """What each feature layer was built from (licences, provenance, width sources)."""
    coastline: tuple[Any, ...]
    """Planar coastline lines (for maps), clipped to the domain."""
    land: Any
    """The planar land (Multi)Polygon inside the domain."""
    notes: tuple[str, ...] = ()
    """Decisions taken while building (e.g. constraints dropped by ``builtin``)."""
    missing: tuple[str, ...] = ()
    """Layers left out because their data were missing (``missing="skip"``)."""
    mesh_path: Path | None = None
    products: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    """Cache keys of the data products behind each layer."""
    plane: Projection | None = None
    """The run's planar projection when it is not ``config.projection`` (a sphere patch:
    the chart's :class:`~eranshahr.space.chart.ChartProjection`)."""

    @property
    def licences(self) -> tuple[Licence, ...]:
        return licences_of((self.layers, self.feature_data))

    @property
    def projection(self) -> Projection:
        """The run's planar projection: longitude/latitude <-> the coordinates of the
        features, layers and outputs (``config.projection``, or a sphere patch's chart)."""
        return self.plane if self.plane is not None else self.config.projection


SPHERE_PRODUCTS: Final = 2
"""Version of the sphere patch's projected products (in their cache keys, after
:data:`~eranshahr.mesh.sphere.LIFT`; the planar products' keys do not carry it). 2: cells
wholly on the mesh measured by their cut weights (``data.grid``)."""

_PAD_DEG: Final = 0.5
"""Vector data are read this far (degrees) beyond the bbox, then cut to the domain."""

type Progress = Callable[[str], None]
"""A callback receiving one line of progress text."""


def _say(progress: Progress | None, text: str) -> None:
    if progress is not None:
        progress(text)


def _digest(*arrays: NDArray[Any]) -> str:
    h = hashlib.sha256()
    for a in arrays:
        c = np.ascontiguousarray(a)
        h.update(f"{c.dtype.str}{c.shape}".encode())
        h.update(c.tobytes())
    return h.hexdigest()


def _size_function(
    constraints: Sequence[ConstraintCurve], config: StudyAreaConfig
) -> Callable[[NDArray[np.float64]], NDArray[np.float64]]:
    fine, coarse, ramp = config.fine_size, config.coarse_size, config.transition
    pts = [shapely.get_coordinates(shapely.segmentize(c.geometry, fine / 2)) for c in constraints]
    if not pts:
        return lambda p: np.full(len(p), coarse)
    tree = cKDTree(np.concatenate(pts))

    def size(p: NDArray[np.float64]) -> NDArray[np.float64]:
        d, _ = tree.query(np.asarray(p, dtype=np.float64))
        out: NDArray[np.float64] = fine + (coarse - fine) * np.clip(d / ramp, 0.0, 1.0)
        return out

    return size


def build_study_mesh(
    config: StudyAreaConfig,
    constraints: Sequence[ConstraintCurve],
    paths: DataPaths,
    *,
    progress: Progress | None = None,
) -> tuple[Mesh, MeshSpec, Path, tuple[str, ...]]:
    """The study mesh (cached), its spec, its file and notes. With a backend that lacks
    constraints or size fields the spec is made uniform at ``builtin_size`` without
    constraints, and a note records it."""
    outer = lonlat_box(
        config.projection, config.bbox, points_per_side=config.boundary_points_per_side
    )
    backend_name = config.mesh_backend
    backend = get_backend(backend_name)
    caps = backend.capabilities
    notes: list[str] = []
    spec = MeshSpec(
        outer,
        constraints=tuple(constraints),
        size=_size_function(constraints, config),
        min_size=config.fine_size,
        max_size=config.coarse_size,
        crs=config.projection.crs,
    )
    if not (caps.interior_constraints and caps.size_field):
        spec = spec.without_constraints().with_uniform_size(config.builtin_size)
        notes.append(
            f"mesh backend {backend_name!r} supports no constraints/size field: "
            f"{len(constraints)} constraint curves dropped, uniform size "
            f"{config.builtin_size:g} m (install eranshahr-gmsh for the graded mesh)"
        )
    key = cache_key(
        {
            "name": config.name,
            "backend": backend_name,
            "outer": _digest(spec.outer),
            "constraints": [[c.tag, c.closed, _digest(c.points)] for c in spec.constraints],
            "size": (
                {"fine": config.fine_size, "coarse": config.coarse_size, "ramp": config.transition}
                if callable(spec.size)
                else {"uniform": float(spec.size)}
            ),
            "crs": spec.crs,
        }
    )
    path = paths.cache_dir("meshes", f"{config.name}-{key}.msh")
    if path.is_file():
        _say(progress, f"mesh: cached {path.name}")
        return read_mesh(path), spec, path, tuple(notes)
    _say(progress, f"mesh: generating with {backend_name} ({len(spec.constraints)} constraints)")
    mesh = generate_mesh(spec, backend)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.msh")
    write_mesh(mesh, tmp)
    os.replace(tmp, path)
    meta = {
        "key": key,
        "backend": backend_name,
        "nodes": mesh.n_nodes,
        "triangles": mesh.n_triangles,
    }
    path.with_suffix(".json").write_text(json.dumps(meta, sort_keys=True, indent=1) + "\n")
    return mesh, spec, path, tuple(notes)


class _Fields:
    """Projected fields cached on disk, keyed by mesh file and data product."""

    def __init__(self, paths: DataPaths, mesh: Mesh, mesh_key: str, projection: Projection) -> None:
        self.paths, self.mesh, self.mesh_key, self.projection = paths, mesh, mesh_key, projection
        self._projectors: dict[GridSpec, GridProjector] = {}

    def projector(self, grid: GridSpec) -> GridProjector:
        if grid not in self._projectors:
            self._projectors[grid] = GridProjector.build(self.mesh, self.projection, grid)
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
    ) -> HistoricalLayer:
        raster = load_raster(product)
        key = cache_key(
            {"mesh": self.mesh_key, "product": product.key, "density": density, "fill": fill}
        )
        path = self.paths.cache_dir("fields", f"{name}-{key}.npz")
        detail = product.provenance
        if path.is_file():
            arrays = read_arrays(path)
            method = str(arrays["method"].tobytes().decode())
            kind = "conservative" if density else "area-weighted mean"
            return HistoricalLayer(
                name,
                self.mesh,
                arrays["times"],
                arrays["snapshots"],
                source=source,
                detail=f"{detail}; {kind} {method} projection",
                licences=(product.licence,),
                extrapolate=extrapolate,
                unit=raster.units,
            )
        layer = raster_layer(
            name,
            raster,
            self.projector(raster.grid),
            density=density,
            source=source,
            detail=detail,
            licences=(product.licence,),
            fill=fill,
            extrapolate=extrapolate,
        )
        write_arrays(
            path,
            {
                "times": np.asarray(layer.times),
                "snapshots": np.stack([f.values for f in layer.snapshots]),
                "method": np.frombuffer(self.projector(raster.grid).method.encode(), np.uint8),
            },
        )
        return layer


def build_study_area(
    config: StudyAreaConfig,
    paths: DataPaths | None = None,
    *,
    download: bool = False,
    missing: Literal["raise", "skip"] = "raise",
    progress: Progress | None = None,
) -> StudyArea:
    """Build (or load from the cache) the study area of ``config``; see the module
    docstring. ``download``: fetch missing scriptable raw files first (CHELSA files are
    ~540 MB each). ``missing="skip"``: leave out layers whose raw files are absent
    (recorded in ``StudyArea.missing``) instead of raising."""
    paths = paths or DataPaths.default()
    bbox = config.bbox
    proj = config.projection
    times = config.times()
    notes: list[str] = []
    skipped: list[str] = []
    products: dict[str, tuple[str, ...]] = {}

    ne = NaturalEarth()
    rivers_src = HydroRivers()
    grwl = Grwl()
    if download:
        _say(progress, "fetching Natural Earth, HydroRIVERS, GRWL tiles")
        ne.fetch(paths)
        rivers_src.fetch(paths)
        grwl.fetch(paths, bbox=bbox)

    # padded: clipped in lon/lat, the land's edges would not match the domain's chords
    padded = (
        max(bbox[0] - _PAD_DEG, -180.0),
        max(bbox[1] - _PAD_DEG, -90.0),
        min(bbox[2] + _PAD_DEG, 180.0),
        min(bbox[3] + _PAD_DEG, 90.0),
    )
    coast_p = ne.extract(paths, "coastline", padded)
    land_p = ne.extract(paths, "land", padded)
    outer = lonlat_box(proj, bbox, points_per_side=config.boundary_points_per_side)
    domain = shapely.Polygon(outer)
    land = shapely.intersection(
        shapely.union_all([project_geometry(g, proj) for g in load_vector(land_p).geometries]),
        domain,
    )
    coast_ll = list(load_vector(coast_p).geometries)
    coastline = tuple(
        g
        for g in (shapely.intersection(project_geometry(c, proj), domain) for c in coast_ll)
        if not g.is_empty
    )

    # rivers
    reaches_p = rivers_src.extract(
        paths, "reaches", bbox, min_upland_km2=min(config.river_min_upland_km2, 1000.0)
    )
    try:
        grwl_p: Product | None = grwl.extract(paths, "centrelines", bbox)
    except FileNotFoundError as exc:
        if missing == "raise":
            raise
        grwl_p = None
        notes.append(f"GRWL widths unavailable ({exc}); hydraulic geometry used everywhere")
    river_lics: tuple[Licence, ...] = (rivers_src.licence,) + (
        (grwl.licence,) if grwl_p is not None else ()
    )
    _say(progress, "rivers: building the network")
    river_data = build_river_network(
        load_vector(reaches_p),
        proj,
        bbox=bbox,
        options=RiverOptions(
            min_upland_km2=config.river_min_upland_km2,
            simplify_tol=config.river_simplify,
            straight_min_upland_km2=config.river_constraint_upland_km2,
        ),
        widths=load_vector(grwl_p) if grwl_p is not None else None,
        licences=river_lics,
        source_detail=reaches_p.provenance,
    )
    products["rivers"] = (reaches_p.key,) + ((grwl_p.key,) if grwl_p is not None else ())

    # mesh
    _say(progress, "constraints: coastline and main stems")
    land_clean = clean_land(land, 1.25 * config.coast_simplify)
    constraints = coast_constraints(
        land_clean,
        domain,
        margin=config.constraint_margin,
        simplify_tol=config.coast_simplify,
        min_length=config.coast_min_length,
        clean=0.0,
    ) + river_constraints(
        river_data,
        domain,
        min_upland_km2=config.river_constraint_upland_km2,
        margin=config.constraint_margin,
        land=land_clean,
        min_length=config.fine_size,
    )
    constraints, dropped = sanitize_constraints(constraints, outer, min_size=config.fine_size)
    notes += dropped
    mesh, spec, mesh_path, mesh_notes = build_study_mesh(
        config, constraints, paths, progress=progress
    )
    notes += mesh_notes
    mesh_key = mesh_path.stem
    plane: Projection | None = None
    if config.geometry == "sphere":
        _say(progress, "sphere: lifting the mesh onto the authalic sphere")
        mesh = lift_mesh(mesh, proj)
        assert mesh.chart is not None
        proj = plane = ChartProjection(mesh.chart)
        mesh_key = f"{mesh_path.stem}+lift-{LIFT}.{SPHERE_PRODUCTS}"
        domain = shapely.make_valid(mesh.domain_polygon)
        land = shapely.intersection(
            shapely.union_all([project_geometry(g, proj) for g in load_vector(land_p).geometries]),
            domain,
        )
        coastline = tuple(
            g
            for g in (shapely.intersection(project_geometry(c, proj), domain) for c in coast_ll)
            if not g.is_empty
        )
        laea, plane_proj = config.projection, proj
        river_data = map_river_data(
            river_data, lambda xy: plane_proj.forward(laea.inverse(np.asarray(xy)))
        )
        notes.append(
            f"sphere patch: mesh lifted ({LIFT} latitude), plane {mesh.chart.key}; land, "
            "coast and rivers projected into the chart"
        )
    fields = _Fields(paths, mesh, mesh_key, proj)
    built: list[Layer] = []
    wanted = set(config.layers)

    if ELEVATION.name in wanted:
        etopo = Etopo2022()
        if download:
            etopo.fetch(paths, bbox=bbox)
        _say(progress, "elevation: ETOPO 2022")
        p = etopo.extract(paths, "elevation", bbox, aggregate=config.etopo_aggregate)
        built.append(
            fields.layer(
                ELEVATION.name, p, density=False, fill=None, source="etopo", extrapolate="clamp"
            )
        )
        products[ELEVATION.name] = (p.key,)
        etopo_p = p

    chelsa = ChelsaTrace21k()
    for name, var in ((TEMPERATURE.name, "bio01"), (PRECIPITATION.name, "bio12")):
        if name not in wanted:
            continue
        if download:
            chelsa.fetch(paths, var, times)
        _say(progress, f"{name}: CHELSA-TraCE21k {var}")
        try:
            p = chelsa.extract(paths, var, bbox, times, aggregate=config.chelsa_aggregate)
        except FileNotFoundError as exc:
            if missing == "raise":
                raise
            skipped.append(f"{name}: {exc}")
            continue
        built.append(
            fields.layer(name, p, density=False, fill=None, source="chelsa", extrapolate="clamp")
        )
        products[name] = (p.key,)

    hyde_layers = (
        (POPULATION_DENSITY.name, "base", "population_density"),
        (POPULATION_LOWER, "lower", "population_density"),
        (POPULATION_UPPER, "upper", "population_density"),
        (CROPLAND_FRACTION.name, "base", "cropland"),
        (IRRIGATED_FRACTION.name, "base", "total_irrigated"),
    )
    for name, variant, var in hyde_layers:
        if name not in wanted:
            continue
        _say(progress, f"{name}: HYDE 3.5 {variant} {var}")
        try:
            p = Hyde35(variant).extract(paths, var, bbox, times)
        except ManualDownloadRequired as exc:
            if missing == "raise":
                raise
            skipped.append(f"{name}: {exc}")
            continue
        built.append(
            fields.layer(name, p, density=True, fill=0.0, source="hyde35", extrapolate="error")
        )
        products[name] = (p.key,)

    if LAND_FRACTION.name in wanted and config.water_bodies:
        raster = load_raster(etopo_p)
        grid = raster.grid
        model = WaterModel(
            mesh,
            proj,
            grid,
            raster.values[0],
            config.water_bodies,
            lambda: fields.projector(grid),
            cache=paths.cache_dir("fields"),
            key=cache_key({"mesh": mesh_key, "product": etopo_p.key}),
            source=f"etopo ({etopo_p.key})",
        )
        notes += model.notes
        built.extend(water_layers(model))
        built.extend(config.water_levels)
        products[LAND_FRACTION.name] = (etopo_p.key,)
    elif LAND_FRACTION.name in wanted:
        frac = land_fraction_field(mesh, land)
        built.append(
            HistoricalLayer(
                LAND_FRACTION.name,
                mesh,
                [0.0],
                frac.values[np.newaxis],
                source="naturalearth",
                detail=f"{land_p.provenance}; exact land share of each node's hat function",
                licences=(ne.licence,),
                unit="1",
            )
        )
        products[LAND_FRACTION.name] = (land_p.key,)

    return StudyArea(
        config=config,
        mesh=mesh,
        spec=spec,
        layers=LayerSet.of(*built),
        features=MappingProxyType({"rivers": river_data.layer}),
        feature_data=MappingProxyType({"rivers": river_data}),
        coastline=coastline,
        land=land,
        notes=tuple(notes),
        missing=tuple(skipped),
        mesh_path=mesh_path,
        products=MappingProxyType(products),
        plane=plane,
    )
