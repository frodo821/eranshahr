"""The P7-3 scenario (``scenarios/p7.py``) on a synthetic world: an icosphere, a sea-level
table with an ocean strip, a uniform warm climate with ice north of 60°N. Checks the
assembly, not the numbers: the start is Africa's land at ``f K*``, nobody on water, the
hunters keep the ice-covered land, the records are written."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from eranshahr.layers import ConstantLayer
from eranshahr.layers.layerset import LayerSet
from eranshahr.mesh.fields import MeshFieldLayer
from eranshahr.mesh.sphere import icosphere
from eranshahr.sealevel.runtime import EraCoast
from eranshahr.sealevel.tables import SeaLevelTable
from eranshahr.sealevel.voyages import VoyageParams
from eranshahr.space.sphere import unit_to_lonlat
from eranshahr.systems.arrival import region_nodes
from scenarios.p7 import P7Farmers, P7Foragers, P7Inputs, P7Options, simulate

MESH = icosphere(3)
LL = unit_to_lonlat(MESH.nodes)
OCEAN = (LL[:, 0] > -40.0) & (LL[:, 0] < -20.0)  # an Atlantic strip
ICE = np.where(LL[:, 1] > 60.0, 1.0, 0.0)


class NoArcs(P7Foragers):
    options = P7Options(crossing_arcs=False)


def _inputs() -> P7Inputs:
    levels = np.arange(-3, 4)
    n = MESH.n_nodes
    ocean = np.zeros((len(levels), n), np.float32)
    ocean[:, OCEAN] = 1.0
    comp = np.zeros((len(levels), n), np.int32)
    comp[:, OCEAN] = -1
    comp[:, ~OCEAN & (LL[:, 0] < -40.0)] = 1  # the Americas
    zero = np.zeros_like(ocean)
    table = SeaLevelTable(levels, ocean, zero, zero.copy(), ocean * 100, comp, np.zeros(7))
    coast = EraCoast(MESH, table, lambda t: 0.0)
    palaeo = LayerSet.of(
        ConstantLayer("temperature", 20.0),
        ConstantLayer("precipitation", 1000.0),
        ConstantLayer("precipitation_warmest_quarter", 300.0),
        ConstantLayer("precipitation_coldest_quarter", 200.0),
        MeshFieldLayer("ice_fraction", MESH, [0.0], ICE[None, :]),
    )
    base = LayerSet.of(ConstantLayer("elevation", 200.0))
    return P7Inputs(MESH, base, coast, palaeo)


def test_p7_scenario_assembly() -> None:
    inputs = _inputs()
    sim = simulate(inputs, NoArcs, t0=0.0, t1=25.0)
    sc = sim.p7_scenario
    pop0 = np.asarray(sim.state["population"].value).copy()
    start = np.flatnonzero(pop0 > 0)
    africa = set(region_nodes(MESH, ("africa",))["africa"].tolist())
    assert len(start) == sc.start.nodes > 0
    assert set(start.tolist()) <= africa
    assert not OCEAN[start].any()
    assert sc.start.share == pytest.approx(0.1) or (
        sc.start.total == pytest.approx(1e5) or sc.start.total == pytest.approx(1e6)
    )
    assert 1e5 * (1 - 1e-9) <= pop0.sum() <= 1e6 * (1 + 1e-9)
    assert sc.start.total == pytest.approx(pop0.sum())
    sim.run()
    rows = sim.recorder.rows("p7")
    assert len(rows) == 25
    assert all(r["z1_water"] == 0.0 for r in rows)
    assert all(r["off_start"] == 0.0 for r in rows)  # no arcs: nobody reaches the Americas
    lv = sim.state["livelihoods"].value
    hunter = lv.potential[lv.names.index("hunter")]
    assert hunter[(ICE > 0) & ~OCEAN].min() > 0  # hunters keep the ice-covered land (warm)
    assert not hunter[OCEAN].any()
    assert sim.p7_scenario.options.ice_penalty == 9.0
    arrival = next(s for s in sim.systems if s.name == "arrival")
    assert arrival.arrivals()["africa"] == 0.0
    assert NoArcs.fingerprint() != P7Foragers.fingerprint()


class FarmersNoArcs(P7Farmers):
    options = dataclasses.replace(P7Farmers.options, crossing_arcs=False)


def test_p7_farmers_assembly() -> None:
    """The farming window (``docs/p7-crop.md``): every land node starts at the foragers'
    ``K*``; wheat known from its centre's date grows cropland; cropland only where a crop
    is known and never on the ice; P7-Z4 holds."""
    inputs = _inputs()
    sim = simulate(inputs, FarmersNoArcs, t0=-7060.0, t1=-6960.0)
    pop0 = np.asarray(sim.state["population"].value).copy()
    assert (pop0[~OCEAN] > 0).all()
    assert not pop0[OCEAN].any()
    sim.run()
    known = sim.state["known_crops"].value
    wheat = known.known[:, known.index("winter_cereals")]
    # cassava (roots, 9,000 BP = -7050) also becomes known inside this window
    keys = ("winter_cereals", "qanat", "rice", "millet", "roots", "maize", "potato", "date_palm")
    any_crop = np.zeros_like(wheat)
    for k in keys:
        any_crop |= known.known[:, known.index(k)]
    crop = np.asarray(sim.state["cropland"].value)
    assert wheat.any()
    assert crop[wheat].max() > 0.0
    assert (crop[~any_crop] == 0.0).all()
    assert (crop[ICE > 0] == 0.0).all()
    assert not crop[OCEAN].any()
    for r in sim.recorder.rows("crop_knowledge_z4"):
        assert r["labour"] == 0.0
        assert r["early"] == 0
    assert P7Farmers.fingerprint() != P7Foragers.fingerprint()


class EmptyOutcomes:
    def candidates(self, step: int) -> tuple[np.ndarray, np.ndarray]:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)

    def outcome(self, step: int, src: int, dst: int) -> object:
        raise AssertionError("no candidates")


class WithVoyages(P7Foragers):
    options = P7Options(crossing_arcs=False, voyages=VoyageParams())

    def voyage_outcomes(self) -> EmptyOutcomes:  # type: ignore[override]
        return EmptyOutcomes()


def test_option_e_is_off_by_default_and_assembles_when_on() -> None:
    from eranshahr.sealevel.runtime import SeaCrossings
    from eranshahr.sealevel.voyages import VoyageCrossings

    assert P7Options().voyages is None
    inputs = _inputs()
    off = NoArcs(inputs)
    p: dict[str, float] = {}
    names_off = [getattr(s, "name", s) for s in off.systems(p)]
    assert "sea_voyages" not in names_off
    assert [type(e) for e in off.effects(p)] == [SeaCrossings]
    on = WithVoyages(inputs)
    names_on = [getattr(s, "name", s) for s in on.systems(p)]
    assert names_on == [*names_off[:-1], "sea_voyages", names_off[-1]]
    assert [type(e) for e in on.effects(p)] == [VoyageCrossings]
    sim = simulate(inputs, WithVoyages, t0=0.0, t1=3.0).run()
    rows = sim.recorder.rows("sea_voyages")
    assert len(rows) == 3
    assert all(r["launches"] == 0.0 for r in rows)
