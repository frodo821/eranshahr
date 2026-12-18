"""P7-3 records (``eranshahr.systems.arrival``): the region polygons, the arrival years and
the Z checks of the population."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pytest
import shapely
from systems_support import make_world, run

from eranshahr.engine.system import System, SystemContext
from eranshahr.mesh.sphere import icosphere
from eranshahr.space.sphere import lonlat_to_unit, unit_to_lonlat
from eranshahr.systems.arrival import (
    N_ARR,
    REGIONS,
    ArrivalSystem,
    region_nodes,
    region_polygon,
)
from eranshahr.systems.common import POPULATION

SPHERE = icosphere(3)


def test_region_polygons() -> None:
    """Valid rings; places in the regions they should be in (and not in the others); the
    two readings of Europe; the start's Africa holds no European, Arabian or Levantine
    coast."""
    for name in REGIONS:
        g = region_polygon(name)
        assert g.is_valid, name
        assert g.area > 0
    places = {
        "Cairo": ((31.2, 30.0), "africa"),
        "Tunis": ((10.2, 36.8), "africa"),
        "Algiers": ((3.06, 36.75), "africa"),
        "Cape Town": ((18.4, -33.9), "africa"),
        "Tarifa": ((-5.6, 36.1), "europe"),
        "Palermo": ((13.4, 38.1), "europe"),
        "Athens": ((23.7, 38.0), "europe"),
        "Bacho Kiro": ((25.4, 42.9), "europe"),
        "Mandrin": ((4.8, 44.5), "europe"),
        "Moscow": ((37.6, 55.8), "europe"),
        "Ankara": ((32.9, 39.9), "anatolia"),
        "Jerusalem": ((35.2, 31.8), "levant"),
        "Sinai": ((33.8, 29.5), "levant"),
        "Riyadh": ((46.7, 24.7), "arabia"),
        "Aden": ((45.0, 12.8), "arabia"),
        "Delhi": ((77.2, 28.6), "south_asia"),
        "Jwalapuram": ((78.0, 15.3), "south_asia"),
        "Beijing": ((116.4, 39.9), "east_asia"),
        "Taipei": ((121.5, 25.0), "east_asia"),
        "Seoul": ((127.0, 37.6), "east_asia"),
        "Tokyo": ((139.7, 35.7), "japan"),
        "Fukuoka": ((130.4, 33.6), "japan"),
        "Bangkok": ((100.5, 13.8), "sunda"),
        "Bali": ((115.2, -8.5), "sunda"),
        "Lombok": ((116.3, -8.6), "wallacea"),
        "Sulawesi": ((120.5, -2.0), "wallacea"),
        "Timor": ((125.5, -9.0), "wallacea"),
        "Alice Springs": ((133.9, -23.7), "sahul"),
        "Port Moresby": ((147.2, -9.4), "sahul"),
        "Hobart": ((147.3, -42.9), "sahul"),
        "Novosibirsk": ((82.9, 55.0), "north_asia"),
        "Chukotka": ((175.0, 66.0), "beringia"),
        "Nome": ((-165.4, 64.5), "beringia"),
        "Mexico City": ((-99.1, 19.4), "americas"),
        "Monte Verde": ((-73.2, -41.5), "americas"),
        "White Sands": ((-106.3, 32.8), "americas"),
    }
    for place, ((lon, lat), want) in places.items():
        inside = {n for n in REGIONS if shapely.contains_xy(region_polygon(n), lon, lat)}
        expect = {want}
        if want == "europe":
            expect.add("europe_anatolia")
        if want == "anatolia":
            expect.add("europe_anatolia")
        assert inside == expect, (place, inside)
    # outside every region of the criteria
    for lon, lat in ((-150.0, 61.2), (-42.0, 72.0), (-157.8, 21.3), (174.8, -41.3)):
        for n in ("europe", "sahul", "americas"):
            assert not shapely.contains_xy(region_polygon(n), lon, lat)


def test_region_nodes_on_a_sphere() -> None:
    nodes = region_nodes(SPHERE, ("africa", "europe", "beringia"))
    ll = unit_to_lonlat(SPHERE.nodes)
    assert len(nodes["africa"]) > 0
    assert np.all(ll[nodes["europe"], 1] > 35.0)
    b = ll[nodes["beringia"]]
    assert np.all((b[:, 0] >= 160.0) | (b[:, 0] <= -140.0))  # across the antimeridian


class Grow(System):
    """Sets the population: ``rate`` more persons a year at ``node``; persons on a
    water node and an ice node from the start."""

    name = "grow"
    outputs = (POPULATION,)

    def __init__(self, node: int, rate: float) -> None:
        self.node = node
        self.rate = rate

    def run(self, ctx: SystemContext) -> Mapping[str, Any]:
        pop = np.asarray(ctx.state[POPULATION], dtype=np.float64).copy()
        pop[self.node] += self.rate
        return {POPULATION: pop}


def test_arrival_years_and_z_checks() -> None:
    w = make_world(SPHERE)
    n = SPHERE.n_nodes
    london = int(np.argmax(SPHERE.nodes @ lonlat_to_unit(np.array([[0.0, 51.5]]))[0]))
    regions = region_nodes(SPHERE, ("europe", "sahul"))
    assert london in set(regions["europe"].tolist())
    land = np.ones(n)
    land[0] = 0.0  # a water node
    ice = np.zeros(n)
    ice[1] = 1.0  # a node under full ice
    pop0 = np.zeros(n)
    pop0[1] = 5.0  # foragers on the ice (allowed by the owner's rule)
    comp = np.zeros(n, dtype=np.int32)
    comp[london] = 1
    arr = ArrivalSystem(
        regions,
        table_land=lambda t: land,
        ice=lambda t: ice,
        components=lambda t: comp,
        start_component=lambda t: 0,
    )
    sim = run(w, [Grow(london, 300.0), arr], {POPULATION: pop0}, years=6)
    first = arr.arrivals()
    assert first["sahul"] is None
    # 300 more a year after the year's growth: 300, 600, 900, 1200 -> the 4th year (t = 3)
    assert first["europe"] == 3.0
    assert arr.arrivals(1.0)["europe"] == 0.0
    assert arr.arrivals(100.0)["europe"] == 0.0
    rows = sim.recorder.rows("p7")
    assert [r["z1_water"] for r in rows] == [0.0] * 6
    assert [r["z1_ice_full"] for r in rows] == [5.0] * 6
    assert rows[-1]["off_start"] == pytest.approx(1800.0)
    assert rows[-1]["population"] == pytest.approx(1805.0)
    assert len(sim.recorder.rows("p7_regions")) == 6
    events = [e for e in sim.log.events if e.kind == "arrival"]
    assert len(events) == 1
    assert events[0].t == 3.0
    assert N_ARR == 1000.0
