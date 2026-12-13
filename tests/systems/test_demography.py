"""Demography: exact logistic growth, famine/war/epidemic mortality, and the famine
event that explains itself."""

import math

import numpy as np
import pytest
from systems_support import make_world, run

from eranshahr.core.provenance import Provenance, Source, SourceKind
from eranshahr.core.time import Interval
from eranshahr.engine import Update
from eranshahr.layers import Override
from eranshahr.state.variables import NodalProvenance
from eranshahr.systems import (
    DemographyParams,
    DemographySystem,
    MortalityShock,
    ProductionParams,
    ProductionSystem,
)
from eranshahr.systems.demography import logistic

N = 10


def fixed_inputs(n: int, k: float, phi: float, war: float | None = None) -> dict[str, object]:
    from eranshahr.systems.production import Harvest

    ones = np.ones(n)
    out: dict[str, object] = {
        "carrying_capacity": np.full(n, k),
        "food_ratio": np.full(n, phi),
        "harvest": Harvest(ones, ones, 0 * ones, ones, {}),
    }
    if war is not None:
        out["war_pressure"] = np.full(n, war)
    return out


def test_logistic_is_exact_and_never_overshoots() -> None:
    p, k, r = np.array([10.0, 50.0, 100.0, 150.0]), np.full(4, 100.0), 0.02
    one = logistic(p, k, r, 30.0)
    expected = k * p * math.exp(r * 30) / (k + p * (math.exp(r * 30) - 1))
    np.testing.assert_allclose(one[:3], expected[:3])
    assert one[3] == 150.0  # above K: no growth
    # thirty one-year steps equal one thirty-year step (the exact solution)
    many = p[:3].copy()
    for _ in range(30):
        many = logistic(many, k[:3], r, 1.0)
    np.testing.assert_allclose(many, one[:3], rtol=1e-12)
    assert np.all(one <= np.maximum(k, p))


def test_growth_through_the_engine() -> None:
    w = make_world()
    pop = np.full(w.n_nodes, 100.0)
    sim = run(
        w,
        [DemographySystem()],
        {"population": pop, **fixed_inputs(w.n_nodes, 1000.0, 2.0)},
        years=10.0,
    )
    expected = logistic(pop, np.full(w.n_nodes, 1000.0), 0.005, 10.0)
    np.testing.assert_allclose(sim.state["population"].value, expected, rtol=1e-12)


def test_famine_mortality() -> None:
    w = make_world()
    n = w.n_nodes
    pop = np.full(n, 1000.0)
    params = DemographyParams(growth_rate=0.0, famine_event_min=1.0)
    sim = run(w, [DemographySystem(params)], {"population": pop, **fixed_inputs(n, 900.0, 0.45)})
    # shortfall 1 - 0.45 / 0.9 = 0.5; survivors exp(-0.3 * 0.5)
    np.testing.assert_allclose(sim.state["population"].value, 1000.0 * math.exp(-0.15))
    row = sim.recorder.rows("demography")[0]
    assert row["famine_deaths"] == pytest.approx(n * 1000.0 * (1 - math.exp(-0.15)))
    (famine,) = sim.log.query(kind="famine")
    assert famine.magnitude == pytest.approx(row["famine_deaths"])


def test_war_and_epidemic_mortality() -> None:
    w = make_world()
    n = w.n_nodes
    plague = MortalityShock("plague", 2.0, 4.0, 0.1, detail="test")
    params = DemographyParams(growth_rate=0.0, shocks=(plague,), war_mortality=0.02)
    sim = run(
        w,
        [DemographySystem(params)],
        {"population": np.full(n, 1000.0), **fixed_inputs(n, 2000.0, 2.0, war=0.5)},
        years=5.0,
    )
    expected = 1000.0 * math.exp(-0.02 * 0.5 * 5) * 0.9**2
    np.testing.assert_allclose(sim.state["population"].value, expected)
    rows = sim.recorder.rows("demography")
    assert [r["epidemic_deaths"] > 0 for r in rows] == [False, False, True, True, False]
    assert len(sim.log.query(kind="epidemic")) == 2
    prov = sim.state["population"].provenance
    assert isinstance(prov, NodalProvenance)
    assert any(s.name == "plague" for s in prov.at(0).chain)
    with pytest.raises(ValueError, match="rate"):
        MortalityShock("x", 0, 1, 1.5)


def test_the_event_log_explains_a_famine() -> None:
    """A drought override on precipitation makes a famine; the famine's causes carry the
    precipitation with the override in its provenance, so ``because_of`` finds it."""
    drought = Override.scale("great_drought", 0.3, when=Interval(5.0, 7.0))
    w = make_world(precipitation=400.0)
    w = type(w)(w.mesh, w.layers.override("precipitation", drought))
    params = ProductionParams(harvest_sd=0.0, pastoral_offtake=0.0, extraction_efficiency=0.0)
    production = ProductionSystem(params)
    k0 = 0.015 * 0.625 * 0.5 * np.asarray(w.mass) / 250.0  # default y_max; f_W(400) = 0.625
    sim = run(
        w,
        [production, DemographySystem(DemographyParams(famine_event_min=1.0))],
        {"population": Update(0.95 * k0, NodalProvenance.uniform(w.n_nodes, _origin()))},
        years=8.0,
    )
    famines = sim.log.query(kind="famine")
    assert famines
    assert all(5.0 <= e.t < 7.0 for e in famines)
    assert set(sim.log.because_of("great_drought")) == set(famines)
    text = sim.log.why(famines[0])
    assert "food_ratio" in text
    assert "precipitation = 120" in text
    assert "great_drought" in text
    cause = next(c for c in famines[0].causes if c.name == "precipitation")
    assert any(s.kind is SourceKind.OVERRIDE for s in cause.sources)
    # the population inherits the override in its provenance
    prov = sim.state["population"].provenance
    assert isinstance(prov, NodalProvenance)
    assert any(s.name == "great_drought" for s in prov.at(0).chain)


def _origin() -> Provenance:
    return Provenance.of(Source(SourceKind.MODEL, "test"))
