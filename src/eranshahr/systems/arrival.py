"""P7-3 records (``docs/p7-forage.md`` §3): the arrival regions, the first year each holds
at least ``N_arr`` persons, the yearly regional populations and the Z checks of the
population (``docs/evaluation-criteria.md`` §9). Off by default: only a P7 scenario adds
:class:`ArrivalSystem`.

**Regions** (:data:`REGIONS`): lon/lat polygons (degrees, a region may be several rings),
fixed before any P7 run (2026-12-18). A mesh node belongs to a region when its centre lies
inside one of the region's rings (:func:`region_nodes`); regions may overlap (``europe``
and ``europe_anatolia``). The three regions of the criteria (P7-E1-E3) follow the
criteria's words: Europe west of the Urals and the Caucasus and north of 36°N (read as the
usual boundary: Ural, Ural river, Caspian, the Greater Caucasus crest, Black Sea,
Bosporus, Aegean; Anatolia apart, with ``europe_anatolia`` for the other reading); Sahul,
Australia and New Guinea with the shelf between (west of the Timor trough and the Aru
islands, Wallacea and the Bismarcks outside); the Americas south of 55°N (Beringia and
the land north of the ice sheets outside; east of 140°W at those latitudes). The others
are diagnostics (D).

**Arrival** (the criteria's definition): the first year the population on a region's land
(the sum over its nodes, after the year's movement) is at least ``N_arr`` (1,000 persons,
【仮置】 in the criteria). Also kept: the first year at ``>= 1`` and ``>= 100`` persons
(D: the implicit local exchange puts tiny positive numbers far ahead of the front, so
only a threshold in persons is meaningful).

**Z checks of the population** (each year, table ``p7``):

- ``z1_water``: persons on nodes without land in the sea-level table (``table_land_fraction``
  = 0): **P7-Z1** (criteria v1.3), must be 0.
- ``z1_ice_full``: persons on nodes with ``ice_fraction`` >= 1, and ``on_ice``: ``Σ P ice``
  (persons on the ice-covered share of the land): **P7-D3** (v1.3, recorded only; under
  the owner's ice rule of 2026-12-18 foragers may live there, ``docs/p7-forage.md`` §2).
  v1.2's P7-Z1 counted ``z1_ice_full`` too. ``z1_ice_half`` (``ice`` >= 0.5) is a D.
- ``off_start``: persons outside the land component of the start (Africa's at the year's
  step): who crossed water.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any, Final

import numpy as np
import shapely
from numpy.typing import NDArray

from eranshahr.engine.output import TableSpec
from eranshahr.engine.system import System, SystemContext
from eranshahr.mesh.spec import Mesh
from eranshahr.space.sphere import unit_to_lonlat
from eranshahr.systems.common import POPULATION

__all__ = [
    "ARRIVAL_LEVELS",
    "N_ARR",
    "REGIONS",
    "ArrivalSystem",
    "region_nodes",
    "region_polygon",
]

N_ARR: Final = 1_000.0
"""``N_arr`` (persons): the arrival threshold of ``docs/evaluation-criteria.md`` §9 (【仮置】
there)."""
ARRIVAL_LEVELS: Final = (1.0, 100.0, N_ARR)
"""The thresholds whose first year is recorded (only ``N_ARR`` is the criterion)."""

Ring = tuple[tuple[float, float], ...]

REGIONS: Final[Mapping[str, tuple[Ring, ...]]] = MappingProxyType(
    {
        # the start (design §6: mainland Africa; the scenario keeps its land component)
        "africa": (
            (
                (-25.0, 37.5), (-5.6, 35.95), (3.0, 37.2), (9.5, 37.9), (11.5, 37.6),
                (13.0, 36.0), (25.0, 34.0), (32.35, 31.6),
                (32.55, 29.9), (33.6, 27.8), (35.6, 23.8), (38.6, 18.8), (41.7, 14.8),
                (43.35, 12.6), (45.0, 11.6), (51.5, 12.3), (56.0, 6.0), (45.0, -16.0),
                (41.0, -40.0), (10.0, -40.0), (-25.0, 0.0),
            ),
        ),
        # criteria P7-E1 (usual boundary; Anatolia apart)
        "europe": (
            (
                (-32.0, 35.95), (-32.0, 82.0), (68.0, 82.0), (66.0, 69.0), (60.0, 68.0),
                (59.0, 60.0), (59.5, 55.0), (58.0, 51.0), (51.5, 47.0), (49.5, 45.0),
                (49.8, 40.8), (47.0, 41.6), (45.0, 42.4), (42.5, 43.0), (40.0, 43.6),
                (37.5, 44.9), (36.5, 44.4), (29.1, 41.25), (26.4, 40.15), (26.0, 39.5),
                (25.5, 38.0), (26.5, 36.0), (20.0, 36.0), (14.0, 36.2), (11.8, 37.7),
                (9.5, 38.3), (3.0, 38.0), (-2.0, 36.4), (-5.6, 35.95),
            ),
        ),
        # the other reading of "west of the Urals and the Caucasus, north of 36°N"
        "europe_anatolia": (
            (
                (-32.0, 35.95), (-32.0, 82.0), (68.0, 82.0), (66.0, 69.0), (60.0, 68.0),
                (59.0, 60.0), (59.5, 55.0), (58.0, 51.0), (51.5, 47.0), (49.5, 45.0),
                (49.8, 40.8), (47.0, 41.6), (45.0, 42.4), (43.5, 41.2), (44.8, 39.7),
                (44.3, 37.1), (42.4, 37.1), (36.0, 36.0), (26.5, 36.0), (20.0, 36.0),
                (14.0, 36.2), (11.8, 37.7), (9.5, 38.3), (3.0, 38.0), (-2.0, 36.4),
                (-5.6, 35.95),
            ),
        ),
        "anatolia": (
            (
                (26.4, 40.15), (29.1, 41.25), (36.5, 44.4), (37.5, 44.9), (40.0, 43.6),
                (42.5, 43.0), (43.5, 41.2), (44.8, 39.7), (44.3, 37.1), (42.4, 37.1),
                (36.0, 36.0), (26.5, 36.0), (25.5, 38.0), (26.0, 39.5),
            ),
        ),
        # Sinai and the Levant (the first step out of Africa by land)
        "levant": (
            ((32.35, 31.6), (36.0, 36.0), (38.5, 36.0), (38.5, 29.0), (34.9, 28.0),
             (33.6, 27.8), (32.55, 29.9)),
        ),
        "arabia": (
            ((34.9, 28.0), (38.5, 29.0), (38.5, 32.0), (48.0, 30.0), (51.0, 27.5),
             (56.5, 26.5), (60.0, 22.5), (56.0, 14.0), (51.5, 12.3), (45.0, 11.6),
             (43.35, 12.6), (41.7, 14.8), (38.6, 18.8), (35.6, 23.8), (33.6, 27.8)),
        ),
        "south_asia": (
            ((61.5, 25.0), (61.5, 29.8), (67.0, 37.0), (75.0, 37.0), (80.0, 32.5),
             (88.0, 28.0), (97.0, 28.5), (93.0, 21.5), (82.0, 4.0), (76.0, 4.0),
             (66.0, 22.0)),
        ),
        # mainland East Asia with the shelf of the Yellow and East China seas, Taiwan,
        # Hainan, Korea (Japan apart)
        "east_asia": (
            ((98.0, 23.0), (100.0, 32.0), (104.0, 35.0), (100.0, 40.0), (110.0, 43.0),
             (118.0, 46.0), (125.0, 50.0), (135.0, 48.5), (131.0, 42.5), (129.6, 36.0),
             (129.2, 34.0), (127.0, 31.0), (123.5, 25.5), (122.3, 21.5), (117.0, 20.5),
             (110.0, 17.5), (107.5, 21.0), (104.0, 22.5)),
        ),
        # Honshu, Shikoku, Kyushu and their islets (Paleo-Honshu)
        "japan": (
            ((129.6, 36.0), (133.0, 37.5), (139.5, 41.35), (140.6, 41.45), (141.6, 41.65),
             (143.0, 41.6), (143.0, 34.5), (132.5, 30.5), (129.5, 30.5), (128.5, 32.0),
             (129.2, 34.0)),
        ),
        # Sunda: mainland South-east Asia and the Sunda shelf, west of Wallace's line
        "sunda": (
            ((93.0, 21.5), (97.0, 28.5), (98.0, 23.0), (104.0, 22.5), (107.5, 21.0),
             (110.0, 17.5), (117.0, 20.5), (119.5, 11.0), (117.8, 4.5), (118.8, 1.0),
             (116.3, -3.5), (115.8, -8.8), (115.6, -11.0), (94.0, -8.0), (92.0, 8.0)),
        ),
        "wallacea": (
            ((117.8, 4.5), (119.5, 11.0), (127.0, 6.0), (130.6, 1.0), (129.8, -0.3),
             (130.0, -2.5), (131.6, -3.4), (133.4, -4.4), (133.4, -7.6), (130.5, -9.5),
             (128.5, -10.8), (124.5, -11.5), (115.6, -11.0), (115.8, -8.8), (116.3, -3.5),
             (118.8, 1.0)),
        ),
        # criteria P7-E2: Australia, New Guinea, Tasmania and the shelf between
        "sahul": (
            ((112.0, -45.0), (112.0, -21.0), (120.0, -17.0), (124.5, -11.5),
             (128.5, -10.8), (130.5, -9.5), (133.4, -7.6), (133.4, -4.4), (131.6, -3.4),
             (130.0, -2.5), (129.8, -0.3), (130.6, 1.0), (140.5, -1.5), (147.0, -4.8),
             (148.0, -5.6), (148.2, -7.5), (152.0, -9.0), (156.0, -12.0), (156.0, -45.0)),
        ),
        # Siberia and the north of Asia (east of the Urals, north of 50°N, to Beringia)
        "north_asia": (
            ((68.0, 82.0), (66.0, 69.0), (60.0, 68.0), (59.0, 60.0), (59.5, 55.0),
             (58.0, 51.0), (80.0, 50.0), (118.0, 46.0), (125.0, 50.0), (135.0, 48.5),
             (142.0, 46.0), (160.0, 55.0), (160.0, 82.0)),
        ),
        # Beringia: from 160°E to 140°W, 52-75°N (two rings across the antimeridian)
        "beringia": (
            ((160.0, 52.0), (180.0, 52.0), (180.0, 75.0), (160.0, 75.0)),
            ((-180.0, 52.0), (-140.0, 55.0), (-140.0, 75.0), (-180.0, 75.0)),
        ),
        # criteria P7-E3: the Americas south of 55°N (east of 140°W)
        "americas": (
            ((-140.0, 55.0), (-50.0, 55.0), (-50.0, 45.0), (-30.0, 10.0), (-30.0, -60.0),
             (-110.0, -60.0), (-140.0, 10.0)),
        ),
    }
)  # fmt: skip
"""The region polygons (module docstring; lon, lat in degrees)."""


def region_polygon(name: str) -> shapely.Geometry:
    """The region's rings as one (multi)polygon."""
    rings = REGIONS[name]
    polys = [shapely.Polygon(r) for r in rings]
    return polys[0] if len(polys) == 1 else shapely.MultiPolygon(polys)


def region_nodes(mesh: Mesh, names: Sequence[str] | None = None) -> dict[str, NDArray[np.intp]]:
    """The nodes whose centre lies in each region (module docstring)."""
    ll = unit_to_lonlat(np.asarray(mesh.nodes, dtype=np.float64))
    out: dict[str, NDArray[np.intp]] = {}
    for name in names or tuple(REGIONS):
        inside = shapely.contains_xy(region_polygon(name), ll[:, 0], ll[:, 1])
        out[name] = np.flatnonzero(inside).astype(np.intp)
    return out


class ArrivalSystem(System):
    """Each year after every writer of the population: the regional populations, the
    first years at the :data:`ARRIVAL_LEVELS` (``arrival`` events at ``N_ARR``) and the Z
    checks (module docstring). ``table_land(t)``, ``ice(t)`` and ``components(t)``
    give the nodal table land fraction, ice share and land component of the year;
    ``start_component(t)`` the start's component id (or ``None``)."""

    tables = MappingProxyType({"p7": TableSpec(("t",)), "p7_regions": TableSpec(("t",))})

    def __init__(
        self,
        regions: Mapping[str, NDArray[np.intp]],
        *,
        table_land: Any,
        ice: Any,
        components: Any = None,
        start_component: Any = None,
        name: str = "arrival",
        region_every: float = 1.0,
    ) -> None:
        self.name = name
        self.inputs = (POPULATION,)
        self.step = 1.0
        self.regions = {k: np.asarray(v, dtype=np.intp) for k, v in regions.items()}
        self.table_land = table_land
        self.ice = ice
        self.components = components
        self.start_component = start_component
        self.region_every = float(region_every)
        self.first: dict[str, dict[float, float]] = {}

    def checkpoint_static(self) -> dict[str, object]:
        return {
            "table_land": self.table_land,
            "ice": self.ice,
            "components": self.components,
            "start_component": self.start_component,
        }

    def initialize(self, ctx: SystemContext) -> Mapping[str, Any]:
        self.first = {k: {} for k in self.regions}
        return {}

    def run(self, ctx: SystemContext) -> Mapping[str, Any]:
        t = ctx.t
        pop = np.asarray(ctx.state[POPULATION], dtype=np.float64)
        land = np.asarray(self.table_land(t), dtype=np.float64)
        ice = np.asarray(self.ice(t), dtype=np.float64)
        off_start = float("nan")
        if self.components is not None and self.start_component is not None:
            comp = np.asarray(self.components(t))
            c0 = self.start_component(t)
            if c0 is not None:
                off_start = float(pop[comp != c0].sum())
        ctx.record(
            "p7",
            population=float(pop.sum()),
            occupied_nodes=float((pop >= 1.0).sum()),
            z1_water=float(pop[land <= 0].sum()),
            z1_ice_full=float(pop[ice >= 1.0].sum()),
            z1_ice_half=float(pop[ice >= 0.5].sum()),
            on_ice=float((pop * ice).sum()),
            off_start=off_start,
        )
        row: dict[str, float] = {}
        for name, nodes in self.regions.items():
            p = float(pop[nodes].sum())
            row[name] = p
            seen = self.first[name]
            for level in ARRIVAL_LEVELS:
                if level not in seen and p >= level:
                    seen[level] = t
                    if level == N_ARR:
                        ctx.log.event(
                            "arrival",
                            f"{name}: {p:.0f} persons (>= {N_ARR:g})",
                            magnitude=p,
                            unit="persons",
                            nodes=nodes[pop[nodes] >= 1.0],
                        )
        k = (t - ctx.t0) / self.region_every
        if abs(k - round(k)) < 1e-6:
            ctx.record("p7_regions", **row)
        return {}

    def arrivals(self, level: float = N_ARR) -> dict[str, float | None]:
        """The first year at ``level`` per region (``None``: not yet)."""
        return {k: v.get(level) for k, v in self.first.items()}
