"""The Sasanian configuration and its scenarios (offline: synthetic layers)."""

import numpy as np
import pytest

from eranshahr.data import HistoricalLayer, StudyAreaConfig
from eranshahr.data.sources.hyde import HYDE_LICENCE
from eranshahr.data.study_area import POPULATION_LOWER, POPULATION_UPPER
from eranshahr.layers import LayerSet
from eranshahr.mesh.spec import rectangle_mesh
from eranshahr.space.projection import SASANIAN_LONLAT_BOUNDS
from scenarios.sasanian import (
    CTESIPHON,
    PERIOD,
    PERSEPOLIS,
    SASANIAN,
    Baseline,
    PopulationEnvelope,
)

MESH = rectangle_mesh((0.0, 0.0, 10.0, 10.0), 2, 2)


def _pop(name: str, value: float) -> HistoricalLayer:
    return HistoricalLayer(
        name,
        MESH,
        [200.0, 300.0],
        np.full((2, MESH.n_nodes), value),
        source="hyde35",
        detail=f"synthetic {name}",
        licences=(HYDE_LICENCE,),
    )


def test_configuration() -> None:
    assert isinstance(SASANIAN, StudyAreaConfig)
    assert SASANIAN.bbox == SASANIAN_LONLAT_BOUNDS == (38.0, 25.0, 62.0, 40.0)
    assert PERIOD == (200.0, 700.0)
    assert SASANIAN.period == PERIOD
    assert (SASANIAN.fine_size, SASANIAN.coarse_size) == (5_000.0, 25_000.0)
    xy = SASANIAN.projection.forward([CTESIPHON, PERSEPOLIS])
    assert np.all(np.abs(xy) < 1.5e6)  # both well inside the LAEA domain


def test_baseline_keeps_the_layers() -> None:
    base = LayerSet.of(_pop("population_density", 1.0))
    run = Baseline().realize(base, seed=3)
    assert run.layers is base
    assert dict(run.params) == {}


def test_population_envelope_blends_hyde_bounds() -> None:
    base = LayerSet.of(
        _pop("population_density", 1.0),
        _pop(POPULATION_LOWER, 0.5),
        _pop(POPULATION_UPPER, 2.0),
    )
    runs = [PopulationEnvelope().realize(base, seed=s) for s in range(5)]
    for run in runs:
        q = run.params["hyde_q"]
        assert 0.0 <= q <= 1.0
        got = run.layers["population_density"].sample(250.0, [[5.0, 5.0]])
        assert got.values[0] == pytest.approx(0.5 + 1.5 * q)
        assert "q=" in got.provenance_at(0).origin.detail
    assert len({r.params["hyde_q"] for r in runs}) == 5
    again = PopulationEnvelope().realize(base, seed=2)
    assert again.params["hyde_q"] == runs[2].params["hyde_q"]


def test_drought_lowers_precipitation_and_irrigation_in_mesopotamia_only() -> None:
    from eranshahr.layers import ConstantLayer
    from scenarios.sasanian import Drought

    base = LayerSet.of(ConstantLayer("precipitation", 300.0))
    run = Drought().realize(base, seed=0)
    proj = SASANIAN.projection
    xy = proj.forward([CTESIPHON, PERSEPOLIS])
    for t, expected in ((499.0, [300.0, 300.0]), (510.0, [210.0, 300.0]), (530.0, [300, 300])):
        np.testing.assert_allclose(run.layers["precipitation"].sample(t, xy).values, expected)
    np.testing.assert_allclose(run.layers["irrigation_supply"].sample(510.0, xy).values, [0.7, 1])
    assert run.params["drought_factor"] == 0.7
    assert run.features == {}
    assert run.effects == ()


def test_engine_hooks_need_the_study_area() -> None:
    scenario = Baseline()
    assert scenario.effects({}) == ()
    systems = scenario.systems({})
    assert [getattr(s, "name", s) for s in systems] == [
        "production",
        "demography",
        "local_exchange",
        "migration",
        "trade",
        "polity",
        "war",
    ]


def test_initial_population_is_taken_at_the_runs_start() -> None:
    """Regression: a run starting in 300 starts from HYDE 300, not from 200."""
    from eranshahr.engine.build import simulation
    from eranshahr.state.world import World

    snaps = np.stack([np.full(MESH.n_nodes, 1e-6), np.full(MESH.n_nodes, 3e-6)])
    hyde = HistoricalLayer(
        "population_density",
        MESH,
        [200.0, 300.0],
        snaps,
        source="hyde35",
        detail="synthetic",
        licences=(HYDE_LICENCE,),
    )
    layers = LayerSet.of(hyde)
    world = World(MESH, layers)
    pop = Baseline().initial(layers, world, {}, 300.0)["population"].value
    np.testing.assert_allclose(pop.sum(), 3e-6 * 100.0)  # the 10 x 10 m square

    class Probe(Baseline):
        def systems(self, p):  # type: ignore[no-untyped-def]
            return ()

    sim = simulation(Probe(), mesh=MESH, layers=layers, seed=0, t0=300.0, t1=301.0)
    np.testing.assert_allclose(sim.state["population"].value.sum(), 3e-6 * 100.0)


def test_polity_cache_depends_on_the_projection() -> None:
    """Regression: the cache was keyed by mesh only, so a second projection got the
    first one's frontiers."""
    from eranshahr.space.projection import SASANIAN_CENTER, laea, sasanian_laea
    from scenarios.sasanian import ROMAN_FRONTIER, polities

    mesh = rectangle_mesh((-2.5e6, -2.0e6, 2.5e6, 2.0e6), 10, 8)
    lon, lat = SASANIAN_CENTER
    a, b = sasanian_laea(), laea(lon + 1.0, lat)
    pa, pb = polities(mesh, a), polities(mesh, b)
    assert pa is polities(mesh, a)
    assert pb is not pa
    assert pb is polities(mesh, b)
    # each projection's frontier lies where that projection puts the Roman frontier
    ctesiphon_a = a.forward([(44.58, 33.09)])
    ctesiphon_b = b.forward([(44.58, 33.09)])
    assert pa.locate(ctesiphon_a)[0] == pb.locate(ctesiphon_b)[0] >= 0
    assert not np.allclose(a.forward(ROMAN_FRONTIER), b.forward(ROMAN_FRONTIER))
