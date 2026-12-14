"""Water bodies with depth: land and open water follow from water surface levels.

The sea and each lake is a :class:`WaterBody`: a seed point inside it and the name of a
**level layer** giving its surface height (m above the elevation datum, modern mean sea
level) through time. With the bed elevation ``z_b`` on the elevation raster (ETOPO 2022:
land topography and sea/lake bathymetry), the body at level ``L`` is the connected set
of cells with ``z_b < L`` that contains the seed (4-neighbour connectivity on the
raster); its depth there is ``L - z_b``. Bodies are filled in order, a cell taken by an
earlier body is not taken again (the sea first); a body whose seed is not below its
level is dry. So the coastline is not fixed: a lower Caspian exposes its shelf, a
higher sea floods the Mesopotamian lowlands, and land in a depression (the Caspian
lowland below 0 m) floods only if connected to a body. Disconnected bodies stay
disconnected: a level never joins the Gulf to the Caspian unless it overtops the land
between them.

**Flat lake surfaces.** ETOPO gives the *surface* of some lakes, not their bed (Urmia
at 1268 m, Van at 1647.5 m: flat to the decimetre over thousands of cells). For such a
body (``surface`` set), the lake's DEM extent (the connected cells within
``surface_tol`` of ``surface`` around the seed) gets a synthetic bed: depth below the
DEM surface proportional to the distance from the extent's edge (planar, at the
raster's resolution), scaled to the body's ``mean_depth`` (a literature value).
Elsewhere the raster is used as it is.

**On the mesh.** The water indicator and the depth of each cell are projected onto the
mesh nodes (area-weighted means, :class:`~eranshahr.data.grid.GridProjector`):
``land_fraction = 1 - water share`` and ``water_depth`` = mean depth over the water part
of the node's area (0 where there is none). :class:`WaterLayer` serves both as
:class:`~eranshahr.layers.derived.DerivedLayer` of the level layers, so overriding a
level (``layers.override("sea_level", ...)``) moves the coast; the state is computed
per set of levels (each level read at its body's seed at the time asked) and cached in
memory and on disk.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
import scipy.ndimage as ndi
from numpy.typing import ArrayLike, NDArray

from eranshahr.core.provenance import Provenance, Source, SourceKind
from eranshahr.data.cache import cache_key, read_arrays, write_arrays
from eranshahr.data.grid import GridProjector, GridSpec
from eranshahr.layers.base import Layer, Sample, as_points
from eranshahr.layers.derived import DerivedLayer
from eranshahr.layers.names import LAND_FRACTION, WATER_DEPTH
from eranshahr.mesh.fields import MeshField
from eranshahr.mesh.spec import Mesh
from eranshahr.space.projection import Projection

__all__ = [
    "LAKE_LEVEL_PREFIX",
    "WATER_VERSION",
    "WaterBody",
    "WaterLayer",
    "WaterModel",
    "WaterState",
    "lake_level",
    "water_layers",
]

LAKE_LEVEL_PREFIX: Final = "lake_level."
"""Level layers of lakes are named ``lake_level.<body name>`` (metres)."""

WATER_VERSION: Final = 1
"""Version of the water algorithm (fill, synthetic beds, projection) in the water cache
key: bump it when they change, so cached states are recomputed (independent of the data
cache's ``PROCESSING_VERSION``, which also keys the raw-data products)."""

_EARTH_RADIUS: Final = 6_371_008.8
_MIN_SHARE: Final = 1e-9


def lake_level(name: str) -> str:
    """The level layer name of the lake ``name``."""
    return f"{LAKE_LEVEL_PREFIX}{name}"


@dataclass(frozen=True)
class WaterBody:
    """A sea or lake (see the module docstring). ``seed``: ``(lon, lat)`` degrees, a point
    of the body's deepest part; ``level``: the name of its level layer; ``surface`` and
    ``mean_depth`` (m): for a lake whose DEM is its flat surface, that surface and the
    mean depth below it the synthetic bed gets."""

    name: str
    seed: tuple[float, float]
    level: str
    surface: float | None = None
    mean_depth: float | None = None
    surface_tol: float = 2.5

    def __post_init__(self) -> None:
        if (self.surface is None) != (self.mean_depth is None):
            raise ValueError(f"{self.name}: give both surface and mean_depth, or neither")
        if self.mean_depth is not None and not (
            math.isfinite(self.mean_depth) and self.mean_depth > 0
        ):
            raise ValueError(f"{self.name}: mean_depth must be positive")
        if not self.surface_tol >= 0:
            raise ValueError(f"{self.name}: surface_tol must be >= 0")

    def spec(self) -> dict[str, object]:
        return {
            "name": self.name,
            "seed": list(self.seed),
            "level": self.level,
            "surface": self.surface,
            "mean_depth": self.mean_depth,
            "surface_tol": self.surface_tol,
        }


@dataclass(frozen=True)
class WaterState:
    """Nodal water at one set of levels (read-only arrays): ``water`` share of each
    node's area, ``depth`` mean depth (m) of its water part, ``body`` index of the body
    with the most water at the node (``-1``: none)."""

    levels: tuple[float, ...]
    water: NDArray[np.float64]
    depth: NDArray[np.float64]
    body: NDArray[np.intp]

    @property
    def land(self) -> NDArray[np.float64]:
        out: NDArray[np.float64] = 1.0 - self.water
        return out


class WaterModel:
    """Bodies over a bed raster, projected onto a mesh (see the module docstring).

    ``bed``: ``(ny, nx)`` elevations on ``grid`` (rows northward); ``projector``: a
    callable returning the grid's :class:`GridProjector` onto ``mesh`` (called only when
    a state is not cached: building one takes seconds); ``cache``: a directory for the
    nodal states, keyed by ``key`` (identifying mesh and raster) and the levels."""

    def __init__(
        self,
        mesh: Mesh,
        projection: Projection,
        grid: GridSpec,
        bed: ArrayLike,
        bodies: Sequence[WaterBody],
        projector: Callable[[], GridProjector],
        *,
        cache: Path | None = None,
        key: str = "",
        source: str = "etopo",
    ) -> None:
        names = [b.name for b in bodies]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate water body names {names}")
        z = np.array(bed, dtype=np.float64)
        if z.shape != (grid.ny, grid.nx):
            raise ValueError(f"expected a ({grid.ny}, {grid.nx}) bed, got {z.shape}")
        self.mesh, self.projection, self.grid = mesh, projection, grid
        self.bodies = tuple(bodies)
        self.source = source
        self._projector_fn = projector
        self._projector: GridProjector | None = None
        lat_e, lon_e = np.asarray(grid.lat_edges()), np.asarray(grid.lon_edges())
        self._lat = 0.5 * (lat_e[:-1] + lat_e[1:])
        self._lon = 0.5 * (lon_e[:-1] + lon_e[1:])
        self.seeds: list[tuple[int, int]] = []
        for b in self.bodies:
            lon, lat = b.seed
            if not (lon_e[0] < lon < lon_e[-1] and lat_e[0] < lat < lat_e[-1]):
                raise ValueError(f"{b.name}: seed {b.seed} outside the raster")
            self.seeds.append(
                (int(np.searchsorted(lat_e, lat) - 1), int(np.searchsorted(lon_e, lon) - 1))
            )
        self.notes: list[str] = []
        for b, seed in zip(self.bodies, self.seeds, strict=True):
            if b.surface is not None and b.mean_depth is not None:
                z = self._synthetic_bed(z, b, seed)
        z.setflags(write=False)
        self.bed = z
        self.seed_xy = projection.forward(np.array([b.seed for b in self.bodies]).reshape(-1, 2))
        self._cache_dir = cache
        self._key = cache_key(
            {"water": key, "version": WATER_VERSION, "bodies": [b.spec() for b in self.bodies]}
        )
        self._states: dict[tuple[float, ...], WaterState] = {}

    @property
    def level_names(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(b.level for b in self.bodies))

    def _synthetic_bed(
        self, z: NDArray[np.float64], body: WaterBody, seed: tuple[int, int]
    ) -> NDArray[np.float64]:
        assert body.surface is not None
        assert body.mean_depth is not None
        flat = np.abs(z - body.surface) <= body.surface_tol
        lab, _ = ndi.label(flat)
        if lab[seed] == 0:
            raise ValueError(f"{body.name}: the DEM at the seed is not at the surface")
        extent = lab == lab[seed]
        lat0 = math.radians(float(self._lat[seed[0]]))
        dy = math.radians(self.grid.dlat) * _EARTH_RADIUS
        dx = math.radians(self.grid.dlon) * _EARTH_RADIUS * math.cos(lat0)
        dist = np.asarray(ndi.distance_transform_edt(extent, sampling=(dy, dx)))
        depth = body.mean_depth * dist / float(dist[extent].mean())
        out = z.copy()
        out[extent] = body.surface - depth[extent]
        self.notes.append(
            f"{body.name}: DEM flat at {body.surface:g} m over {int(extent.sum())} cells; "
            f"synthetic bed, mean depth {body.mean_depth:g} m below it "
            f"(max {float(depth.max()):.0f} m)"
        )
        return out

    # -- states ---------------------------------------------------------------------

    def masks(self, levels: Sequence[float]) -> tuple[NDArray[np.intp], NDArray[np.float64]]:
        """Per raster cell: the index of the body covering it (``-1``: land) and the water
        depth (0 on land), at one level per body."""
        if len(levels) != len(self.bodies):
            raise ValueError(f"expected {len(self.bodies)} levels, got {len(levels)}")
        owner = np.full(self.bed.shape, -1, dtype=np.intp)
        depth = np.zeros(self.bed.shape)
        for k, (level, seed) in enumerate(zip(levels, self.seeds, strict=True)):
            below = (self.bed < level) & (owner < 0)
            if not below[seed]:
                continue
            lab, _ = ndi.label(below)
            mask = lab == lab[seed]
            owner[mask] = k
            depth[mask] = level - self.bed[mask]
        return owner, depth

    def levels_at(self, layers: Mapping[str, Layer], t: float) -> tuple[float, ...]:
        """Each body's level: its level layer at its seed at time ``t``."""
        return self.levels_with_provenance(layers, t)[0]

    def levels_with_provenance(
        self, layers: Mapping[str, Layer], t: float
    ) -> tuple[tuple[float, ...], tuple[Provenance, ...]]:
        """Each body's level and its provenance (the level layer sampled at the seed)."""
        out, prov = [], []
        for k, b in enumerate(self.bodies):
            sample = layers[b.level].sample(t, self.seed_xy[k : k + 1])
            v = float(sample.values[0])
            if not math.isfinite(v):
                raise ValueError(f"level layer {b.level!r} is not finite at {t}")
            out.append(v)
            prov.append(sample.provenance_at(0))
        return tuple(out), tuple(prov)

    def state(self, levels: Sequence[float]) -> WaterState:
        """The nodal water at ``levels`` (one per body; cached)."""
        lv = tuple(float(v) for v in levels)
        hit = self._states.get(lv)
        if hit is not None:
            return hit
        path = None
        if self._cache_dir is not None:
            key = cache_key({"water": self._key, "levels": list(lv)})
            path = self._cache_dir / f"water-{key}.npz"
        if path is not None and path.is_file():
            arrays = read_arrays(path)
            state = WaterState(lv, arrays["water"], arrays["depth"], arrays["body"])
        else:
            state = self._compute(lv)
            if path is not None:
                write_arrays(path, {"water": state.water, "depth": state.depth, "body": state.body})
        self._states[lv] = state
        return state

    def _compute(self, levels: tuple[float, ...]) -> WaterState:
        if self._projector is None:
            self._projector = self._projector_fn()
        proj = self._projector
        owner, depth = self.masks(levels)
        wet = (owner >= 0).astype(np.float64)
        water = np.clip(proj.project(wet, density=False).values, 0.0, 1.0)
        dsum = proj.project(depth, density=False).values
        mean_depth = np.where(water > _MIN_SHARE, dsum / np.maximum(water, _MIN_SHARE), 0.0)
        shares = (
            np.stack(
                [
                    proj.project((owner == k).astype(np.float64), density=False).values
                    for k in range(len(self.bodies))
                ]
            )
            if self.bodies
            else np.zeros((0, self.mesh.n_nodes))
        )
        body = np.where(
            water > _MIN_SHARE, np.argmax(shares, axis=0) if len(shares) else -1, -1
        ).astype(np.intp)
        for a in (water, mean_depth, body):
            a.setflags(write=False)
        return WaterState(levels, water, np.clip(mean_depth, 0.0, None), body)


class WaterLayer(DerivedLayer):
    """``land_fraction`` (``quantity="land"``) or ``water_depth`` (``"depth"``) of a
    :class:`WaterModel`, derived from its level layers (on the model's mesh, P1)."""

    def __init__(self, model: WaterModel, quantity: str) -> None:
        if quantity not in ("land", "depth"):
            raise ValueError(f"quantity must be 'land' or 'depth', got {quantity!r}")
        name = LAND_FRACTION.name if quantity == "land" else WATER_DEPTH.name
        super().__init__(name, model.level_names)
        self.model = model
        self.quantity = quantity

    @property
    def mesh(self) -> Mesh:
        return self.model.mesh

    def compute(self, t: float, points: ArrayLike, layers: Mapping[str, Layer]) -> Sample:
        pts = as_points(points)
        levels, level_prov = self.model.levels_with_provenance(layers, t)
        state = self.model.state(levels)
        nodal = state.land if self.quantity == "land" else state.depth
        mesh = self.model.mesh
        if pts.shape == mesh.sample_points.shape and np.array_equal(pts, mesh.sample_points):
            values = np.array(nodal)
            body = np.asarray(state.body)
        else:
            values = MeshField(mesh, nodal).evaluate(pts)
            # the body of the nearest node
            body = _body_at(mesh, state, pts)
        detail = ", ".join(
            f"{b.name} {lv:g} m" for b, lv in zip(self.model.bodies, levels, strict=True)
        )
        model = Source(SourceKind.MODEL, self.model.source, f"water bodies at levels: {detail}")
        # per point: dry land has the model alone; a point with water inherits the history
        # of its body's level (an override or intervention of the level shows there)
        table = (Provenance.of(model), *(lp.then(model) for lp in level_prov))
        index = (np.asarray(body, dtype=np.intp) + 1).astype(np.intp)
        return Sample(values, index, table)


def _body_at(mesh: Mesh, state: WaterState, pts: NDArray[np.float64]) -> NDArray[np.intp]:
    """Per point, the body of the nearest mesh node (``-1`` where that node is dry)."""
    from scipy.spatial import cKDTree

    _, k = cKDTree(np.asarray(mesh.sample_points)).query(pts)
    out: NDArray[np.intp] = np.asarray(state.body, dtype=np.intp)[np.asarray(k, dtype=np.intp)]
    return out


def water_layers(model: WaterModel) -> tuple[WaterLayer, WaterLayer]:
    """The ``land_fraction`` and ``water_depth`` layers of ``model``."""
    return WaterLayer(model, "land"), WaterLayer(model, "depth")
