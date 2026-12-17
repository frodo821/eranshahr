"""The second implementation review (2026-12-18) on stored runs: the aggregations treat a
stopped war's stop as its end (regional, finding 2; the old global diagnosis, finding 3),
the war-contact audit of Z-2 sees a renewal with no contact on an unchanged map (finding
1), and the mobilisation cap is measured on the settled soldiers (finding 4). Adapted from
the reviewer's ``test_findings.py`` (marker ``data``: needs the cached runs ``g6v-rev-h0``,
``g6-dist-ab``, ``g6-herd`` and, for two of them, the outputs of
``scripts/g6_diag.py --criteria`` and ``scripts/g6_run.py --analyse-only --summary-out``
in ``runs/g6-criteria-analysis``)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import pytest

from eranshahr.analysis import Ensemble
from eranshahr.data import DataPaths

SCRIPTS = str(Path(__file__).resolve().parents[2] / "scripts")
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)

import criteria as cr  # noqa: E402
import g6_diag  # noqa: E402

pytestmark = pytest.mark.data

RUNS = DataPaths.default().cache_dir("runs")
ANALYSIS = RUNS / "g6-criteria-analysis"


def need(*paths: Path) -> None:
    for p in paths:
        if not p.exists():
            pytest.skip(f"needs {p}")


class _Single:
    """One stored regional member (``runs/g6v-rev-h0/onset``, ``ModelledOnset`` seed 0
    with the stop fix) read as seed 0 of an ensemble."""

    table = Ensemble.table
    events = Ensemble.events

    def member(self, seed: int) -> Path:
        return RUNS / "g6v-rev-h0" / "onset"


def test_regional_end_is_the_stop() -> None:
    need(RUNS / "g6v-rev-h0" / "onset" / "events.parquet")
    import p6d_dist_analysis

    e: Any = _Single()
    units = list(dict.fromkeys(e.table(0, "borders")["unit"].to_pylist()))
    m = p6d_dist_analysis.load_member(e, 0, units, {})
    ends = {w.name: (w.end, w.how) for w in m.wars}
    ends.update({"civil war " + r: (t, "civil") for r, _, t, _ in m.civil})
    stopped = {
        str(ev.summary).split(" stops:")[0]: ev.t
        for ev in e.events(0).events
        if ev.kind == "war_stopped"
    }
    assert stopped
    assert stopped == {s: ends[s][0] for s in stopped}
    assert all(ends[s][1] in ("stopped", "civil") for s in stopped)


def test_legacy_diagnostics_see_war_system_stops() -> None:
    d = RUNS / "g6-dist-ab" / "members" / "members" / "seed-5"
    need(d / "events.json", RUNS / "g6-diag-analysis" / "geo.npz")
    geo = g6_diag.load_geo(RUNS / "g6-diag-analysis" / "geo.npz")
    m = g6_diag.load_member(d, geo)
    stops = {
        e["summary"].split(" stops:")[0]: e["t"]
        for e in json.loads((d / "events.json").read_text())
        if e["kind"] == "war_stopped"
    }
    assert stops
    assert stops == {w.name: w.end for w in g6_diag.wars_of(m) if w.name in stops}


def test_renewal_without_contact_is_counted() -> None:
    """g6-herd seed 2: Caucasian Albania and Parthia renew their war in 94 on a map no
    border change touched that year, with no unit of one next to one of the other."""
    d = RUNS / "g6-herd" / "members" / "members" / "seed-2"
    need(d / "events.json", RUNS / "g6-diag-analysis" / "geo.npz", ANALYSIS / "reference.npz")
    geo = g6_diag.load_geo(RUNS / "g6-diag-analysis" / "geo.npz")
    ref = g6_diag.world_reference(ANALYSIS / "reference.npz")
    m = g6_diag.load_member(d, geo, controller=True)
    assert m.controller is not None
    name = "caucasian_albania-parthian_empire war of 66 renewal 94"
    w = next(x for x in cr.war_starts(m.events, lambda e, k: e[k]) if x.name == name)
    assert w.quiet
    assert w.kind == "renewal"
    b = pq.read_table(d / "borders.parquet", filters=[("t", "=", 93.0)]).to_pylist()
    a, c = ({geo.col[q["unit"]] for q in b if q["controller"] == s} for s in (w.a, w.b))
    assert a
    assert c
    assert not any(geo.adj[u] & c for u in a)  # the reviewer's check
    heads = cr.heads_at(m.codes, ref.relations, w.t)
    ca = {m.code(p) for p in cr.camp(w.a, heads)} - {-1}
    cb = {m.code(p) for p in cr.camp(w.b, heads)} - {-1}
    row = m.controller[int(w.t) - 1 - g6_diag.T0]
    assert cr.contact(row, ca, cb, ref.ia, ref.ib, ref.sea) == "none"


def test_mobilisation_cap_on_settled_soldiers() -> None:
    run = RUNS / "g6-herd"
    need(run / "members" / "members" / "seed-15" / "polity.parquet")
    import g6_run

    vals, rows_all = [], []
    for s in range(16):
        p = pq.read_table(run / "members" / "members" / f"seed-{s}" / "polity.parquet").to_pydict()
        vals.append(
            np.mean(
                [
                    p["soldiers"][i] - p["herder_soldiers"][i]
                    >= 0.01 * (p["population"][i] - p["herders"][i]) * (1 - 1e-6)
                    for i, t in enumerate(p["t"])
                    if t >= 1 and p["population"][i] > 0
                ]
            )
        )
        rows = {
            (float(t), str(q)): {k: p[k][i] for k in p}
            for i, (t, q) in enumerate(zip(p["t"], p["polity"], strict=True))
        }
        rows_all.append(g6_run.cap_binding(rows))
    assert [r[0] for r in rows_all] == pytest.approx(vals)
    assert all(r[1] <= r[0] for r in rows_all)  # the old rule never binds more
    out = ANALYSIS / "g6-herd" / "summary.json"
    need(out)
    got = json.loads(out.read_text())["population"]["mobilisation_cap_binding_share"]["median"]
    assert got == pytest.approx(np.median(vals))
