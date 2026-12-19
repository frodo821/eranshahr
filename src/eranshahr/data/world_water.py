"""Rivers, coasts and lakes on the global mesh as node-area layers (G4, ``docs/global.md``
§2.9, §4.3).

A 100 km node is far wider than a river's irrigation band (20 km) or the fishing range
off a coast (15 km), so the distance rules of the regional run (``features.irrigation``,
the fishing range of the production system) do not carry over. Here the lines are cut
into their segments (HydroRIVERS reaches as digitised, ~0.5 km; Natural Earth coast and
lake shores simplified to ``coast_simplify`` degrees, so a fractal coast does not count
its every inlet), each segment is given to the node whose cell contains its midpoint (the
nearest node: the centre rule, §3.2), and the bands are measured as **areas per node**:

- ``river_irrigable_fraction``: the share of the node's land that gravity irrigation from
  a river can reach. Per unit length a river at least ``min_width`` wide irrigates
  ``share`` of a band whose irrigability falls linearly from the bank to ``reach``
  (``features.irrigation``: the regional rule integrated across the band, ``share * reach``
  m² per metre of river, both banks), times the node's land share with slope below
  ``flat_slope`` (the canals cannot lift water: a placeholder for the regional ``max_rise``
  test, which the node's elevation no longer resolves), capped at 1. The scenario raises
  HYDE's irrigated fraction to ``river_irrigable_fraction * cropland`` (``max``, as the
  regional effect).
- ``river_channel_area``: ``Σ w ds`` over the river segments (m²; ``w = a Q^b``, the
  hydraulic geometry of :mod:`eranshahr.data.rivers`).
- ``fish_shelf_area``: the coastal belt ``fish_range`` wide off the coasts and lake
  shores (m², landed at the nearest node at least half land; a lake's belt at most its
  area; on the coasts, scaled in 10° tiles to the true water within ``fish_range``, so
  the overlapping belts of fjords and skerries count their water once);
  ``fish_deep_area`` 0 (the belt is taken as shelf: the 5' bathymetry within 15 km of
  the coast is not resolved; 【仮置】).

Overlapping river bands (the two banks, confluences) are not deduplicated; the cap at
the node's land handles the irrigation share. The layers are static and cached in
``<cache>/fields/`` keyed by the mesh, the products, the parameters and the latitude
conversion's version (:data:`~eranshahr.space.sphere.LATITUDE_VERSION`).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any, Final

import numpy as np
import shapely
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from eranshahr.data.cache import Product, cache_key, read_arrays, write_arrays
from eranshahr.data.layers import HistoricalLayer
from eranshahr.data.paths import DataPaths
from eranshahr.data.sources.base import load_vector
from eranshahr.mesh.spec import Mesh
from eranshahr.space.sphere import LATITUDE_VERSION, central_angle, lonlat_to_unit

__all__ = [
    "FISH_DEEP_AREA",
    "FISH_SHELF_AREA",
    "RIVER_CHANNEL_AREA",
    "RIVER_IRRIGABLE_FRACTION",
    "WaterParams",
    "line_segments",
    "water_layers",
]

RIVER_IRRIGABLE_FRACTION: Final = "river_irrigable_fraction"
RIVER_CHANNEL_AREA: Final = "river_channel_area"
FISH_SHELF_AREA: Final = "fish_shelf_area"
FISH_DEEP_AREA: Final = "fish_deep_area"
VERSION: Final = "world-water-2"


@dataclass(frozen=True)
class WaterParams:
    """The rules of :func:`water_layers` (module docstring; metres unless stated)."""

    min_upland_km2: float = 10_000.0
    """Rivers kept (upstream area, km²; the regional river feature's threshold)."""
    min_width: float = 50.0
    """Narrowest river that irrigates (``features.irrigation``)."""
    reach: float = 20_000.0
    share: float = 0.8
    flat_slope: str = "land_slope_fraction_below[0.05]"
    width_a: float = 7.2
    width_b: float = 0.5
    fish_range: float = 15_000.0
    coast_simplify: float = 0.05
    """Degrees (about 5 km): the coast and lake shores are simplified first."""
    overlap_tile: float = 10.0
    """Degrees: the tiles in which the coastal belts are scaled to the true water area
    (the union, :func:`_overlap_factor`; 0 = no scaling)."""


def line_segments(
    geoms: Any, tolerance: float = 0.0
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.intp]]:
    """Segment midpoints (unit vectors, ``(S, 3)``), lengths on the unit sphere (``(S,)``)
    and the index of the geometry each comes from, for lon/lat (Multi)LineStrings or
    polygon boundaries (simplified by ``tolerance`` degrees first)."""
    arr = np.asarray(geoms, dtype=object)
    if tolerance > 0:
        arr = shapely.simplify(arr, tolerance)
    parts, owner = shapely.get_parts(arr, return_index=True)
    coords, ring = shapely.get_coordinates(parts, return_index=True)
    if len(coords) < 2:
        return np.zeros((0, 3)), np.zeros(0), np.zeros(0, np.intp)
    u = lonlat_to_unit(coords)
    same = ring[1:] == ring[:-1]
    a, b = u[:-1][same], u[1:][same]
    mid = a + b
    norm = np.linalg.norm(mid, axis=1)
    ok = norm > 0
    mid = mid[ok] / norm[ok, None]
    length = central_angle(a[ok], b[ok])
    src = np.asarray(owner, dtype=np.intp)[ring[:-1][same][ok]]
    return mid, length, src


def _per_node(
    tree: cKDTree, ids: NDArray[np.intp], points: NDArray[np.float64], values: Any, n: int
) -> NDArray[np.float64]:
    if not len(points):
        return np.zeros(n)
    _, k = tree.query(points)
    out: NDArray[np.float64] = np.bincount(ids[k], weights=values, minlength=n)
    return out


def water_layers(
    mesh: Mesh,
    products: Mapping[str, Product],
    land_fraction: NDArray[np.float64],
    flat: NDArray[np.float64] | None,
    paths: DataPaths,
    *,
    params: WaterParams | None = None,
    mesh_key: str = "",
) -> tuple[HistoricalLayer, ...]:
    """The four layers of the module docstring on the global ``mesh`` (``products``:
    ``rivers``, ``coastline``, ``lakes``; ``land_fraction`` and ``flat``, the share of
    the node's land with slope below ``flat_slope``, at the nodes)."""
    q = params or WaterParams()
    n = mesh.n_nodes
    spec = {
        "version": VERSION,
        "latitude": LATITUDE_VERSION,
        "mesh": mesh_key,
        "products": {
            k: products[k].key for k in ("rivers", "coastline", "lakes", "land") if k in products
        },
        "params": asdict(q),
        "flat": None if flat is None else float(np.asarray(flat, dtype=np.float64).sum()),
    }
    key = cache_key(spec)
    path = paths.cache_dir("fields", f"world_water-{key}.npz")
    if path.is_file():
        a = read_arrays(path)
        irr, channel, shelf = a["irrigable"], a["channel"], a["shelf"]
    else:
        irr, channel, shelf = _compute(mesh, products, land_fraction, flat, q)
        write_arrays(path, {"irrigable": irr, "channel": channel, "shelf": shelf})
    licences = tuple(products[k].licence for k in ("rivers", "coastline", "lakes"))
    out = []
    for name, values, unit, source, detail in (
        (
            RIVER_IRRIGABLE_FRACTION,
            irr,
            "1",
            "hydrorivers",
            f"river band ({q.share:g} of {q.reach / 1e3:g} km per bank, rivers >= "
            f"{q.min_width:g} m) over the node's land, times its flat share",
        ),
        (RIVER_CHANNEL_AREA, channel, "m2", "hydrorivers", "sum of w ds, w = a Q^b"),
        (
            FISH_SHELF_AREA,
            shelf,
            "m2",
            "naturalearth",
            f"{q.fish_range / 1e3:g} km belt off the coasts and lake shores",
        ),
        (FISH_DEEP_AREA, np.zeros(n), "m2", "naturalearth", "none (the belt is shelf)"),
    ):
        out.append(
            HistoricalLayer(
                name,
                mesh,
                [0.0],
                np.asarray(values, dtype=np.float64)[None],
                source=source,
                detail=detail,
                licences=(licences[0] if source == "hydrorivers" else licences[1],),
                extrapolate="clamp",
                unit=unit,
            )
        )
    return tuple(out)


def _compute(
    mesh: Mesh,
    products: Mapping[str, Product],
    land_fraction: NDArray[np.float64],
    flat: NDArray[np.float64] | None,
    q: WaterParams,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    n = mesh.n_nodes
    radius = mesh.radius
    from eranshahr.mesh.assembly import lumped_mass_vector

    mass = lumped_mass_vector(mesh)
    lf = np.clip(np.nan_to_num(land_fraction), 0.0, 1.0)
    every = np.arange(n, dtype=np.intp)
    tree = cKDTree(mesh.nodes)

    # rivers
    rivers = load_vector(products["rivers"])
    upland = np.asarray(rivers.columns["UPLAND_SKM"], dtype=np.float64)
    keep = np.flatnonzero(upland >= q.min_upland_km2)
    discharge = np.asarray(rivers.columns["DIS_AV_CMS"], dtype=np.float64)[keep]
    width = q.width_a * np.power(np.clip(discharge, 0.0, None), q.width_b)
    mid, length, src = line_segments(np.asarray(rivers.geometries, dtype=object)[keep])
    ds = length * radius
    w = width[src]
    channel = _per_node(tree, every, mid, w * ds, n)
    wide = w >= q.min_width
    band = _per_node(tree, every, mid[wide], q.share * q.reach * ds[wide], n)
    fl = np.ones(n) if flat is None else np.clip(np.nan_to_num(flat), 0.0, 1.0)
    land_area = lf * mass
    irr = np.where(land_area > 0, np.minimum(1.0, band / np.maximum(land_area, 1e-300)), 0.0) * fl

    # coasts and lake shores, landed at the nearest node at least half land
    landing = np.flatnonzero(lf >= 0.5)
    shelf = np.zeros(n)
    if len(landing):
        ltree = cKDTree(mesh.nodes[landing])
        coast = load_vector(products["coastline"])
        cmid, clen, _ = line_segments(coast.geometries, q.coast_simplify)
        belt_c = q.fish_range * clen * radius
        land_poly = load_vector(products["land"]).geometries if "land" in products else None
        belt_c = belt_c * _overlap_factor(coast.geometries, land_poly, cmid, belt_c, q, radius)
        shelf += _per_node(ltree, landing, cmid, belt_c, n)
        lakes = load_vector(products["lakes"])
        lake_geoms = np.asarray(lakes.geometries, dtype=object)
        lmid, llen, lsrc = line_segments(shapely.boundary(lake_geoms), q.coast_simplify)
        belt = q.fish_range * llen * radius
        # a lake's belt is at most its area
        area = _lake_areas(lake_geoms) * radius**2
        tot = np.bincount(lsrc, weights=belt, minlength=len(lake_geoms))
        scale = np.where(tot > 0, np.minimum(1.0, area / np.maximum(tot, 1e-300)), 0.0)
        shelf += _per_node(ltree, landing, lmid, belt * scale[lsrc], n)
    return irr, channel, shelf


def _overlap_factor(
    coast: Any,
    land: Any,
    mid: NDArray[np.float64],
    belt: NDArray[np.float64],
    q: WaterParams,
    radius: float,
) -> NDArray[np.float64]:
    """Per segment: the water within ``fish_range`` of the coast over the sum of the
    segments' belts (``length * fish_range``), in the segment's tile of ``tile`` degrees
    (at most 1). On fjord and skerry coasts the belts of nearby segments overlap and the
    sum counts the same water several times: the true area is the union of the buffered
    coast minus the land, measured in a Lambert azimuthal equal-area projection at the
    tile's centre."""
    from pyproj import Transformer

    tile = q.overlap_tile
    out = np.ones(len(mid))
    if not len(mid) or tile <= 0:
        return out
    ll = _unit_lonlat(mid)
    ti = np.floor((ll[:, 0] + 180.0) / tile).astype(np.int64)
    tj = np.floor((ll[:, 1] + 90.0) / tile).astype(np.int64)
    key = ti * 10_000 + tj
    lines = np.asarray(shapely.simplify(np.asarray(coast, dtype=object), q.coast_simplify))
    lines_tree = shapely.STRtree(lines)
    land_arr = None
    if land is not None:  # split into parts, simplified like the coast
        parts = shapely.get_parts(np.asarray(land, dtype=object))
        land_arr = np.asarray(shapely.simplify(parts, q.coast_simplify / 5.0), dtype=object)
    land_tree = None if land_arr is None else shapely.STRtree(land_arr)
    pad = np.degrees(q.fish_range / radius) * 3.0
    for k in np.unique(key):
        sel = key == k
        lon0 = -180.0 + (k // 10_000) * tile
        lat0 = -90.0 + (k % 10_000) * tile
        box = shapely.box(lon0, lat0, lon0 + tile, lat0 + tile)
        big = shapely.box(lon0 - pad * 2, max(lat0 - pad, -90.0), lon0 + tile + pad * 2,
                          min(lat0 + tile + pad, 90.0))  # fmt: skip
        idx = lines_tree.query(big)
        if not len(idx):
            continue
        tr = Transformer.from_crs(
            "EPSG:4326",
            f"+proj=laea +lat_0={lat0 + tile / 2} +lon_0={lon0 + tile / 2} +R={radius}",
            always_xy=True,
        )

        def proj(g: Any, tr: Any = tr) -> Any:
            return shapely.transform(
                g, lambda xy: np.column_stack(tr.transform(xy[:, 0], xy[:, 1]))
            )

        near = shapely.clip_by_rect(shapely.union_all(lines[idx]), *big.bounds)
        water = shapely.buffer(proj(near), q.fish_range, quad_segs=4)
        water = shapely.intersection(water, proj(box))
        if land_tree is not None and land_arr is not None:
            li = land_tree.query(big)
            if len(li):
                ground = shapely.union_all(shapely.clip_by_rect(land_arr[li], *big.bounds))
                water = shapely.difference(water, proj(ground))
        union = float(shapely.area(water))
        total = float(belt[sel].sum())
        if total > 0:
            out[sel] = min(1.0, union / total)
    return out


def _unit_lonlat(u: NDArray[np.float64]) -> NDArray[np.float64]:
    from eranshahr.space.sphere import unit_to_lonlat

    out: NDArray[np.float64] = unit_to_lonlat(u)
    return out


def _lake_areas(geoms: NDArray[Any]) -> NDArray[np.float64]:
    """Areas of lon/lat polygons on the unit sphere (by a cylindrical equal-area
    transform: ``x = λ``, ``y = sin φ``, both radians)."""

    def cea(xy: NDArray[np.float64]) -> NDArray[np.float64]:
        out = np.empty_like(xy)
        out[:, 0] = np.radians(xy[:, 0])
        out[:, 1] = np.sin(np.radians(xy[:, 1]))
        return out

    out: NDArray[np.float64] = shapely.area(shapely.transform(geoms, cea))
    return out
