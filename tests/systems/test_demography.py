"""Demography: births and deaths driven by food per person (the Malthusian equilibrium
at the subsistence population), famine/war/epidemic mortality, and the famine event
that explains itself."""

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
    MigrationParams,
    MortalityShock,
    ProductionParams,
    ProductionSystem,
)
from eranshahr.systems.common import FAMINE_THRESHOLD
from eranshahr.systems.demography import vital_rates

N = 10


def fixed_inputs(n: int, k: float, phi: float, war: float | None = None) -> dict[str, object]:
    from eranshahr.systems.production import Harvest

    ones = np.ones(n)
    out: dict[str, object] = {
        "food_capacity": np.full(n, k),
        "food_ratio": np.full(n, phi),
        "harvest": Harvest(ones, ones, 0 * ones, ones, {}),
    }
    if war is not None:
        out["war_pressure"] = np.full(n, war)
    return out


def test_vital_rates() -> None:
    """``b = b0 min(φ, φ_sat)^η_b``, ``d = b0 max(φ, φ_min)^(-η_d)``: stationary at the
    need, growing above, shrinking below; births saturate, deaths stop at the floor."""
    p = DemographyParams()
    phi = np.array([0.1, 0.5, 1.0, 1.2, 1.5, 3.0])
    b, d = vital_rates(phi, p)
    np.testing.assert_allclose(b, 0.04 * np.minimum(phi, 1.5) ** 0.3)
    np.testing.assert_allclose(d, 0.04 * np.maximum(phi, 0.2) ** -0.5)
    assert b[2] == pytest.approx(d[2])
    r = b - d
    assert r[0] < r[1] < 0.0 < r[3] < r[4] < r[5] < 0.03  # births saturate, deaths fall
    assert 0.004 < r[3] < 0.01  # 0.6 %/yr with a fifth more food than needed
    assert r[4] < 0.015  # pre-modern growth stays near 1 %/yr with ample food


def test_mortality_floor() -> None:
    """``d_min`` (P7-surv): deaths never fall below it, so growth is capped at
    ``b0 φ_sat^η_b - d_min``; off (``0``) by default and then the same as without."""
    phi = np.array([0.1, 0.5, 1.0, 1.5, 3.0, 10.0, 1e6])
    b0, d0 = vital_rates(phi, DemographyParams())
    b, d = vital_rates(phi, DemographyParams(mortality_floor=0.022))
    np.testing.assert_array_equal(b, b0)
    np.testing.assert_array_equal(d, np.maximum(d0, 0.022))
    assert d.min() == pytest.approx(0.022)
    assert (b - d).max() == pytest.approx(0.04 * 1.5**0.3 - 0.022)
    assert b[2] == pytest.approx(d[2])  # still stationary at the need
    off = vital_rates(phi, DemographyParams(mortality_floor=0.0))
    np.testing.assert_array_equal(off[1], d0)


def test_literature_elasticities() -> None:
    """The P7-surv elasticities (``η_b`` 0.13, ``η_d`` 0.12): stationary at the need,
    the linear return rate ``b0 (η_b + η_d)`` is 0.01/yr."""
    p = DemographyParams(
        fertility_elasticity=0.13, mortality_elasticity=0.12, mortality_floor=0.022
    )
    b, d = vital_rates(np.array([0.99, 1.0, 1.01, 3.0]), p)
    assert b[1] == pytest.approx(d[1])
    slope = ((b[2] - d[2]) - (b[0] - d[0])) / 0.02
    assert slope == pytest.approx(0.04 * (0.13 + 0.12), rel=1e-3)
    assert 0.006 < b[3] - d[3] < 0.008  # about 0.7 %/yr at three times the need


def test_growth_through_the_engine() -> None:
    w = make_world()
    pop = np.full(w.n_nodes, 100.0)
    sim = run(
        w,
        [DemographySystem()],
        {"population": pop, **fixed_inputs(w.n_nodes, 1000.0, 1.2)},
        years=10.0,
    )
    b, d = vital_rates(np.array([1.2]), DemographyParams())
    np.testing.assert_allclose(
        sim.state["population"].value, 100.0 * np.exp(10 * float((b - d)[0])), rtol=1e-12
    )


def test_population_settles_at_the_subsistence_population() -> None:
    """Production and demography together on a uniform world: from above and below the
    population tends to ``K*`` (food per person at the need), where it is stationary."""
    w = make_world()
    params = ProductionParams(harvest_sd=0.0, pastoral_offtake=0.0, extraction_efficiency=0.0)
    probe = run(w, [ProductionSystem(params)], {"population": np.full(w.n_nodes, 1.0)}, years=1.0)
    k = np.asarray(probe.state["carrying_capacity"].value)
    for start in (0.5, 2.0):
        sim = run(
            w,
            [ProductionSystem(params), DemographySystem()],
            {"population": start * k},
            years=600.0,
        )
        pop = np.asarray(sim.state["population"].value)
        np.testing.assert_allclose(pop, k, rtol=0.02)
        phi = np.asarray(sim.state["food_ratio"].value)
        np.testing.assert_allclose(phi, 1.0, atol=0.02)


def test_famine_mortality() -> None:
    w = make_world()
    n = w.n_nodes
    pop = np.full(n, 1000.0)
    params = DemographyParams(birth_rate=0.0, famine_threshold=0.9, famine_event_min=1.0)
    sim = run(w, [DemographySystem(params)], {"population": pop, **fixed_inputs(n, 900.0, 0.45)})
    # shortfall 1 - 0.45 / 0.9 = 0.5; survivors exp(-0.3 * 0.5)
    np.testing.assert_allclose(sim.state["population"].value, 1000.0 * math.exp(-0.15))
    row = sim.recorder.rows("demography")[0]
    assert row["famine_deaths"] == pytest.approx(n * 1000.0 * (1 - math.exp(-0.15)))
    (famine,) = sim.log.query(kind="famine")
    assert famine.magnitude == pytest.approx(row["famine_deaths"])


def test_spin_up_holds_the_vital_rates() -> None:
    """During the spin-up (the first ``spin_up`` years) a hungry population neither
    starves nor grows; afterwards the famine strikes."""
    w = make_world()
    n = w.n_nodes
    params = DemographyParams(famine_event_min=1.0, spin_up=3.0)
    sim = run(
        w,
        [DemographySystem(params)],
        {"population": np.full(n, 1000.0), **fixed_inputs(n, 900.0, 0.45)},
        years=5.0,
    )
    rows = sim.recorder.rows("demography")
    assert [r["famine_deaths"] > 0 for r in rows] == [False, False, False, True, True]
    assert all(r["growth"] == pytest.approx(0.0, abs=1e-9) for r in rows[:3])
    assert len(sim.log.query(kind="famine")) == 2


def test_the_famine_threshold_is_shared() -> None:
    assert DemographyParams().famine_threshold == MigrationParams().famine_threshold
    assert DemographyParams().famine_threshold == FAMINE_THRESHOLD


def test_war_and_epidemic_mortality() -> None:
    w = make_world()
    n = w.n_nodes
    plague = MortalityShock("plague", 2.0, 4.0, 0.1, detail="test")
    params = DemographyParams(birth_rate=0.0, shocks=(plague,), war_mortality=0.02)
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


def test_an_epidemic_on_fixed_nodes() -> None:
    """A shock with ``nodes`` strikes only those nodes, whoever holds them (G6)."""
    w = make_world()
    n = w.n_nodes
    hit = (0, 2, 3)
    plague = MortalityShock("plague", 0.0, 2.0, 0.1, nodes=hit)
    params = DemographyParams(birth_rate=0.0, shocks=(plague,))
    sim = run(
        w,
        [DemographySystem(params)],
        {"population": np.full(n, 1000.0), **fixed_inputs(n, 2000.0, 2.0)},
        years=2.0,
    )
    pop = np.asarray(sim.state["population"].value)
    mask = np.isin(np.arange(n), hit)
    np.testing.assert_allclose(pop[mask], 1000.0 * 0.9**2)
    np.testing.assert_allclose(pop[~mask], 1000.0)
    events = sim.log.query(kind="epidemic")
    assert len(events) == 2
    assert sorted(events[0].nodes.tolist()) == list(hit)


def test_the_event_log_explains_a_famine() -> None:
    """A drought override on precipitation makes a famine; the famine's causes carry the
    precipitation with the override in its provenance, so ``because_of`` finds it."""
    drought = Override.scale("great_drought", 0.3, when=Interval(5.0, 7.0))
    w = make_world(precipitation=400.0)
    w = type(w)(w.mesh, w.layers.override("precipitation", drought))
    params = ProductionParams(harvest_sd=0.0, pastoral_offtake=0.0, extraction_efficiency=0.0)
    production = ProductionSystem(params)
    probe = run(w, [production], {"population": np.full(w.n_nodes, 1.0)}, years=1.0)
    k0 = np.asarray(probe.state["carrying_capacity"].value)  # the subsistence population
    sim = run(
        w,
        [production, DemographySystem(DemographyParams(famine_event_min=1.0))],
        {"population": Update(0.95 * k0, NodalProvenance.uniform(w.n_nodes, _origin()))},
        years=8.0,
    )
    famines = sim.log.query(kind="famine")
    assert famines
    # the drought (5-7) leaves the dry fields abandoned (no rain-fed potential below
    # P_min): the year the rain returns they are being sown again, and still short
    assert {e.t for e in famines} == {5.0, 6.0, 7.0}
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
