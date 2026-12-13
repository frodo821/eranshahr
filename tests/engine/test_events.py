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


def test_why_depth_counts_generations() -> None:
    """``depth`` is generations back (0: the event alone); the default 4 shows what the
    pre-P5 default (8 indentation levels, two per generation) showed."""
    log = EventLog()
    chain = [log.add(0.0, "s", "k", "e0")]
    for i in range(1, 7):
        chain.append(log.add(float(i), "s", "k", f"e{i}", caused_by=[chain[-1].id]))
    last = chain[-1]
    assert log.why(last).count("following:") == 4
    assert log.why(last, depth=0).count("following:") == 0
    assert log.why(last, depth=1).count("following:") == 1
    assert len(log.explain(last).chain()) == 5
    assert log.why(last) == str(log.explain(last))


def test_query_filters_and_records_round_trip() -> None:
    log = EventLog()
    dry = Provenance.of(Source(SourceKind.OVERRIDE, "dry", "x0.5"))
    a = log.add(
        1.0,
        "s",
        "famine",
        "a",
        magnitude=2.0,
        nodes=[1, 2],
        causes=(Cause("rain", 10.0, "mm", provenance=(dry,)),),
    )
    b = log.add(2.0, "s", "flight", "b", nodes=[5], caused_by=[a.id])
    c = log.add(3.0, "s", "famine", "c", nodes=[3])
    assert log.query(nodes=[2, 9]) == (a,)
    assert log.query(nodes=np.array([5, 3])) == (b, c)
    assert log.query(because="dry") == (a, b)
    assert log.query(kind="famine", because="dry") == (a,)
    assert log.explain(b).assumptions() == (Source(SourceKind.OVERRIDE, "dry", "x0.5"),)
    back = EventLog.from_records(log.to_records())
    assert back.to_records() == log.to_records()
    assert back.why(b) == log.why(b)
    assert np.isnan(back.events[1].magnitude)
