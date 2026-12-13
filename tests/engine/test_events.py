"""The causal event log: queries, causal chains and "why"."""

import numpy as np
import pytest

from eranshahr.core.provenance import Provenance, Source, SourceKind
from eranshahr.engine import Cause, EventLog
from eranshahr.engine.events import cause_of


def test_queries_chains_and_why() -> None:
    log = EventLog()
    drought = Provenance.of(Source(SourceKind.OVERRIDE, "drought", "x0.7"))
    famine = log.add(
        500.0,
        "demography",
        "famine",
        "famine at 3 nodes",
        magnitude=1000.0,
        unit="persons",
        region="polity:a",
        nodes=[1, 2, 3],
        causes=(Cause("precipitation", 120.0, "mm/yr", provenance=(drought,)),),
    )
    flight = log.add(500.0, "migration", "migration", "flight", caused_by=[famine.id])
    other = log.add(501.0, "polity", "war", "war")
    assert log.query(kind="famine") == (famine,)
    assert log.query(t0=500.5) == (other,)
    assert log.query(node=2) == (famine,)
    assert log.query(region="polity:a") == (famine,)
    assert log.ancestors(flight) == (famine,)
    assert log.because_of("drought") == (famine, flight)
    assert log.because_of(SourceKind.OVERRIDE) == (famine, flight)
    text = log.why(flight)
    assert "following:" in text
    assert "precipitation = 120" in text
    assert "override:drought" in text
    rows = log.rows()
    assert [r["kind"] for r in rows] == ["famine", "migration", "war"]
    with pytest.raises((ValueError, KeyError, IndexError)):
        log.add(502.0, "x", "y", "z", caused_by=[99])


def test_cause_of_weights_values() -> None:
    c = cause_of("food_ratio", np.array([0.5, 1.0]), np.array([3.0, 1.0]))
    assert c.value == pytest.approx(0.625)
