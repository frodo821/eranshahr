"""Palaeoclimate on a global mesh, -120 kyr to now (P7-1, ``docs/p7-design.md`` §3,
``docs/palaeoclimate.md``).

:func:`build_palaeoclimate` projects the 72 time slices of Beyer et al. (2020)
(:mod:`eranshahr.data.sources.beyer`) onto a closed sphere mesh (the P7 mesh
:data:`~eranshahr.data.world_area.P7_WORLD` or :data:`~eranshahr.data.world_area.WORLD`) and
returns layers that give the climate at any year ``t``:

=================================  ==============  =================================================
layer                              Beyer variable  units
=================================  ==============  =================================================
``temperature``                    BIO1            degC (annual mean)
``precipitation``                  BIO12           kg m-2 yr-1 (= mm/yr)
``precipitation_warmest_quarter``  BIO18           kg m-2 quarter-1
``precipitation_coldest_quarter``  BIO19           kg m-2 quarter-1
``ice_fraction``                   biome = 28      1 (share of the node's land under land ice)
``npp_biome4``                     npp             g C m-2 yr-1 (BIOME4; a diagnostic only)
``beyer_land_fraction``            (data or not)   1: share of the node's cells that are land in
                                                   Beyer's slice (a diagnostic of its coastline)
``npp_miami``                      (derived)       kg DM m-2 yr-1: Miami NPP of the
                                                   interpolated temperature and precipitation
=================================  ==============  =================================================

**Projection of a slice** (per node, :func:`land_mean`): the mean of the slice's *land*
cells (Beyer's sea is missing), weighted with the "centres" rule of
:class:`~eranshahr.data.grid.GridProjector` (each 0.5° cell's area goes to the three nodes
of the triangle holding its centre, by barycentric weight). A node with no land cell under
it in that slice (open sea, a shelf not yet exposed in that slice, south of the grid's
60°S) is filled with the value of the **nearest node that has one in the same slice**
(:func:`nearest_fill`; ``docs/p7-design.md`` §3.3). ``ice_fraction`` is the mean of the 0/1
land-ice indicator, i.e. the ice share of the node's land; nodes south of 60°S (Antarctica,
which the grid does not cover) are set to 1 (``south_ice``). ``beyer_land_fraction`` is the
mean of the 0/1 land indicator over all cells (so only nodes south of 60°S are filled:
meaningless there).

**Time**: a slice at ``s`` years since present is dated at astronomical year ``1950 + s``
(-118,050 .. 1,950). Between two slices every layer is linear in ``t`` node by node
(:class:`~eranshahr.mesh.fields.MeshFieldLayer`); before the first slice and after the last
the end slice is held (``extrapolate="clamp"``: -120,000 .. -118,050 is the 120 ka slice).
``npp_miami`` is computed from the interpolated climate at ``t`` (not interpolated itself).

**Ice** is uninhabitable land: :func:`habitable_fraction` is ``land_fraction * (1 -
ice_fraction)``. The model does not use any of this yet (P7-2/P7-3 will).

**Cache**: each projected layer is one file ``<cache>/fields/palaeo-<layer>-<key>.npz``
(``times``, ``snapshots``, ``filled``: nodes filled per slice), keyed by the mesh file, the
product key (source, version, variable), :data:`FIELD_METHOD` and the latitude conversion's
version (:data:`~eranshahr.space.sphere.LATITUDE_VERSION`; and ``south_ice`` for the ice).
Deterministic.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Final

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.spatial import cKDTree

from eranshahr.core.provenance import Source, SourceKind
from eranshahr.data.cache import Product, cache_key, read_arrays, write_arrays
from eranshahr.data.grid import GeoRaster, GridProjector
from eranshahr.data.layers import HistoricalLayer
from eranshahr.data.licence import Licence, licences_of
from eranshahr.data.paths import DataPaths
from eranshahr.data.sources.base import load_raster
from eranshahr.data.sources.beyer import Beyer2020
from eranshahr.layers.base import Layer, Sample
from eranshahr.layers.derived import DerivedLayer
from eranshahr.layers.layerset import LayerSet
from eranshahr.layers.names import ICE_FRACTION, PRECIPITATION, TEMPERATURE
from eranshahr.mesh.assembly import lumped_mass_vector
from eranshahr.mesh.spec import Mesh
from eranshahr.space.sphere import LATITUDE_VERSION, lonlat_to_unit, unit_to_lonlat

__all__ = [
    "BEYER_LAND",
    "FIELD_METHOD",
    "NPP_BIOME4",
    "NPP_MIAMI",
    "PALAEO_LAYERS",
    "MiamiNppLayer",
    "Palaeoclimate",
    "build_palaeoclimate",
    "habitable_fraction",
    "land_mean",
    "nearest_fill",
    "project_slices",
]

NPP_BIOME4: Final = "npp_biome4"
NPP_MIAMI: Final = "npp_miami"
BEYER_LAND: Final = "beyer_land_fraction"
PALAEO_LAYERS: Final = MappingProxyType(
    {
        TEMPERATURE.name: "BIO1",
        PRECIPITATION.name: "BIO12",
        "precipitation_warmest_quarter": "BIO18",
        "precipitation_coldest_quarter": "BIO19",
        ICE_FRACTION.name: "land_ice",
        NPP_BIOME4: "npp",
        BEYER_LAND: "land",
    }
)
"""Projected layer name and the Beyer variable behind it."""
FIELD_METHOD: Final = "centres-land-mean+nearest-node-fill-v1"
"""Version of the projection rule (module docstring), in every field key."""
_COVER_RTOL: Final = 1e-6


def land_mean(
    projector: GridProjector, values: ArrayLike, lumped: NDArray[np.float64] | None = None
) -> NDArray[np.float64]:
    """Per node, the centre-rule weighted mean of the finite cells of one slice
    ``(ny, nx)`` (rows northward); NaN where no finite cell has weight on the node."""
    vals = np.asarray(values, dtype=np.float64)
    if vals.shape != (projector.grid.ny, projector.grid.nx):
        raise ValueError(
            f"expected a {(projector.grid.ny, projector.grid.nx)} slice, got {vals.shape}"
        )
    if lumped is None:
        lumped = lumped_mass_vector(projector.mesh)
    r = vals.ravel()[projector.cells]
    valid = np.isfinite(r)
    load = np.asarray(projector.weights @ np.where(valid, r, 0.0)).ravel()
    cover = np.asarray(projector.weights @ valid.astype(np.float64)).ravel()
    empty = cover <= _COVER_RTOL * lumped
    out: NDArray[np.float64] = np.where(empty, np.nan, load / np.where(empty, 1.0, cover))
    return out


def nearest_fill(nodes: NDArray[np.float64], values: NDArray[np.float64]) -> NDArray[np.float64]:
    """``values`` with each NaN replaced by the value of the nearest node (chord distance
    between ``nodes``) that has a finite one. ``ValueError`` if none has."""
    out = np.array(values, dtype=np.float64)
    bad = ~np.isfinite(out)
    if not bad.any():
        return out
    good = np.flatnonzero(~bad)
    if len(good) == 0:
        raise ValueError("no finite value to fill from")
    _, k = cKDTree(nodes[good]).query(nodes[bad])
    out[bad] = out[good[np.asarray(k, dtype=np.intp)]]
    return out


def project_slices(
    projector: GridProjector, raster: GeoRaster, *, south_value: float | None = None
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Every slice of ``raster`` on the projector's mesh (:func:`land_mean`, then
    :func:`nearest_fill`): ``(snapshots (T, N), filled (T,))``. ``south_value``: set the
    nodes south of the grid's southern edge to this value (after the fill)."""
    if raster.grid != projector.grid:
        raise ValueError(f"raster grid {raster.grid} differs from the projector's {projector.grid}")
    mesh = projector.mesh
    lumped = lumped_mass_vector(mesh)
    south = None
    if south_value is not None:
        south = unit_to_lonlat(mesh.nodes)[:, 1] < raster.grid.south
    snaps = np.empty((raster.values.shape[0], mesh.n_nodes))
    filled = np.empty(raster.values.shape[0], dtype=np.int64)
    for k, v in enumerate(raster.values):
        m = land_mean(projector, v, lumped)
        filled[k] = int(np.count_nonzero(~np.isfinite(m)))
        m = nearest_fill(mesh.nodes, m)
        if south is not None:
            m[south] = float(south_value)  # type: ignore[arg-type]
        snaps[k] = m
    return snaps, filled


def habitable_fraction(land_fraction: ArrayLike, ice_fraction: ArrayLike) -> NDArray[np.float64]:
    """The share of a node that is land not under ice: ``land * (1 - ice)`` (ice is
    uninhabitable land, ``docs/p7-design.md`` §3.4)."""
    land = np.asarray(land_fraction, dtype=np.float64)
    ice = np.clip(np.asarray(ice_fraction, dtype=np.float64), 0.0, 1.0)
    out: NDArray[np.float64] = land * (1.0 - ice)
    return out


class MiamiNppLayer(DerivedLayer):
    """``npp_miami``: the Miami NPP (Lieth 1975, kg DM m-2 yr-1; the G4 ``hunter`` and
    herd forage rule, :func:`~eranshahr.systems.livelihoods.miami_npp`) of the
    ``temperature`` and ``precipitation`` layers at ``t``."""

    def __init__(self, name: str = NPP_MIAMI) -> None:
        super().__init__(name, (TEMPERATURE.name, PRECIPITATION.name))
        self.unit = "kg m-2 yr-1"

    def compute(self, t: float, points: ArrayLike, layers: Mapping[str, Layer]) -> Sample:
        from eranshahr.systems.livelihoods import miami_npp

        tmp = layers[TEMPERATURE.name].sample(t, points)
        prc = layers[PRECIPITATION.name].sample(t, points)
        values = miami_npp(
            np.asarray(prc.values, dtype=np.float64), np.asarray(tmp.values, dtype=np.float64)
        )
        src = Source(
            SourceKind.MODEL, "miami", "Miami NPP (Lieth 1975) of temperature and precipitation"
        )
        return Sample.uniform(values, tmp.provenances[0].then(src))


@dataclass(frozen=True, eq=False)
class Palaeoclimate:
    """The palaeoclimate layers on a mesh (module docstring)."""

    mesh: Mesh
    layers: LayerSet
    keys: Mapping[str, str] = field(default_factory=dict)
    """Cache key of each projected field, by layer."""
    filled: Mapping[str, NDArray[np.int64]] = field(default_factory=dict)
    """Per layer and slice, the nodes filled from a neighbour (no land cell under them)."""

    @property
    def licences(self) -> tuple[Licence, ...]:
        return licences_of(self.layers)

    @property
    def times(self) -> NDArray[np.float64]:
        """The slice years (astronomical) of the temperature layer."""
        layer = self.layers[TEMPERATURE.name]
        out: NDArray[np.float64] = np.asarray(layer.times)  # type: ignore[attr-defined]
        return out

    def at(self, name: str, t: float) -> NDArray[np.float64]:
        """Nodal values of layer ``name`` at year ``t``."""
        out: NDArray[np.float64] = np.asarray(
            self.layers[name].values(t, self.mesh.nodes), dtype=np.float64
        )
        return out

    def sample(self, name: str, t: float, lonlat: ArrayLike) -> NDArray[np.float64]:
        """Layer ``name`` at year ``t`` at the points ``lonlat`` ``(n, 2)`` (degrees; P1
        interpolation on the mesh)."""
        pts = lonlat_to_unit(np.atleast_2d(np.asarray(lonlat, dtype=np.float64)))
        out: NDArray[np.float64] = np.asarray(self.layers[name].values(t, pts), dtype=np.float64)
        return out


def _field(
    paths: DataPaths,
    mesh_key: str,
    name: str,
    product: Product,
    projector: GridProjector | None,
    make_projector: Callable[[GeoRaster], GridProjector],
    south_ice: bool,
) -> tuple[str, NDArray[np.float64], NDArray[np.float64], NDArray[np.int64], GridProjector | None]:
    spec: dict[str, object] = {
        "mesh": mesh_key,
        "product": product.key,
        "method": FIELD_METHOD,
        "latitude": LATITUDE_VERSION,
    }
    south = None
    if name == ICE_FRACTION.name and south_ice:
        spec["south_ice"] = 1.0
        south = 1.0
    key = cache_key(spec)
    path = paths.cache_dir("fields", f"palaeo-{name}-{key}.npz")
    if path.is_file():
        a = read_arrays(path)
        return key, a["times"], a["snapshots"], a["filled"], projector
    raster = load_raster(product)
    if projector is None or projector.grid != raster.grid:
        projector = make_projector(raster)
    snaps, filled = project_slices(projector, raster, south_value=south)
    times = np.asarray(raster.times, dtype=np.float64)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_arrays(path, {"times": times, "snapshots": snaps, "filled": filled})
    return key, times, snaps, filled, projector


def build_palaeoclimate(
    mesh: Mesh,
    mesh_key: str,
    paths: DataPaths | None = None,
    *,
    layers: Sequence[str] = tuple(PALAEO_LAYERS),
    miami: bool = True,
    south_ice: bool = True,
    download: bool = False,
    source: Beyer2020 | None = None,
) -> Palaeoclimate:
    """Project (or load from the cache) the palaeoclimate layers onto the closed sphere
    ``mesh`` whose cache identity is ``mesh_key`` (the mesh file's stem, e.g.
    ``WorldArea.mesh_path.stem``). ``miami``: add ``npp_miami`` (needs ``temperature`` and
    ``precipitation``). ``download``: fetch the Beyer file first (1.33 GB)."""
    if not mesh.is_sphere or mesh.chart is not None:
        raise ValueError("build_palaeoclimate needs a closed sphere mesh")
    unknown = set(layers) - set(PALAEO_LAYERS)
    if unknown:
        raise ValueError(
            f"unknown palaeoclimate layers {sorted(unknown)}; known {list(PALAEO_LAYERS)}"
        )
    paths = paths or DataPaths.default()
    src = source or Beyer2020()
    if download:
        src.fetch(paths, "BIO1")

    def make_projector(raster: GeoRaster) -> GridProjector:
        return GridProjector.build(mesh, None, raster.grid, method="centres")  # type: ignore[arg-type]

    projector: GridProjector | None = None
    built: list[Layer] = []
    keys: dict[str, str] = {}
    filled: dict[str, NDArray[np.int64]] = {}
    for name in layers:
        product = src.extract(paths, PALAEO_LAYERS[name])
        key, times, snaps, nfill, projector = _field(
            paths, mesh_key, name, product, projector, make_projector, south_ice
        )
        unit = str(product.attrs.get("units", ""))
        detail = (
            f"{product.provenance}; land-cell centres mean on the mesh, nodes without land "
            "filled from the nearest node with land in the same slice"
        )
        if name == ICE_FRACTION.name and south_ice:
            detail += "; 1 south of 60S (Antarctica, outside the grid)"
        built.append(
            HistoricalLayer(
                name,
                mesh,
                times,
                snaps,
                source=src.id,
                detail=detail,
                licences=(product.licence,),
                extrapolate="clamp",
                unit=unit,
            )
        )
        keys[name] = key
        filled[name] = nfill
    if miami:
        missing = {TEMPERATURE.name, PRECIPITATION.name} - set(layers)
        if missing:
            raise ValueError(f"npp_miami needs the layers {sorted(missing)}")
        built.append(MiamiNppLayer())
    return Palaeoclimate(
        mesh, LayerSet.of(*built), MappingProxyType(keys), MappingProxyType(filled)
    )
