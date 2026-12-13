"""The P4 real-data run: baseline and drought, 200-700 CE, on the Sasanian study area
(marker ``data``: needs the study area and HYDE in the cache; Pleiades if present)."""

import time

import numpy as np
import pytest

from eranshahr.data import DataPaths
from eranshahr.engine import Simulation
from eranshahr.mesh.fields import MeshField
from scenarios.sasanian import MESOPOTAMIA, Baseline, Drought, build, places, simulate

pytestmark = pytest.mark.data

CENTURIES = (300.0, 400.0, 500.0, 600.0, 700.0)


@pytest.fixture(scope="module")
def runs() -> dict[str, object]:
    paths = DataPaths.default()
    try:
        area = build(paths)
    except FileNotFoundError as exc:  # includes ManualDownloadRequired
        pytest.skip(f"study area not buildable from the cache: {exc}")
    gazetteer = places(paths)
    out: dict[str, object] = {"area": area}
    for name, cls in (("baseline", Baseline), ("drought", Drought)):
        start = time.perf_counter()
        sim = simulate(area, cls, seed=1, places=gazetteer, snapshot_times=[530.0])
        sim.run()
        out[name] = sim
        out[f"{name}_seconds"] = time.perf_counter() - start
    return out


def total_at(sim: Simulation, t: float) -> float:
    (row,) = [r for r in sim.recorder.rows("production") if r["t"] == t]
    return float(row["population"])


def test_population_follows_hyde_in_order_of_magnitude(runs: dict[str, object]) -> None:
    area, base = runs["area"], runs["baseline"]
    assert isinstance(base, Simulation)
    for t in CENTURIES:
        hyde = {
            k: MeshField.from_layer(area.layers[k], area.mesh, t).integrate()  # type: ignore[attr-defined]
            for k in ("population_density", "population_density_lower", "population_density_upper")
        }
        model = total_at(base, t)
        assert hyde["population_density_lower"] <= model <= hyde["population_density_upper"]
        assert 0.5 < model / hyde["population_density"] < 2.0


def test_polities_trade_and_events(runs: dict[str, object]) -> None:
    base = runs["baseline"]
    assert isinstance(base, Simulation)
    rows = [r for r in base.recorder.rows("polity") if r["t"] == 500.0]
    by = {r["polity"]: r for r in rows}
    assert by["polity:sasanian"]["tax"] > by["polity:rome"]["tax"] > 0
    assert by["polity:unclaimed"]["tax"] == 0
    for r in rows:
        assert r["soldiers"] <= 0.01 * r["population"] + 1e-6
    flows: dict[tuple[str, str], float] = {}
    for r in base.recorder.rows("trade"):
        key = (r["origin"], r["destination"])
        flows[key] = flows.get(key, 0.0) + r["flow"]
    top = max(flows, key=flows.__getitem__)
    assert "city:ctesiphon" in top
    assert base.recorder.rows("routes")
    kinds = {e.kind for e in base.log.events}
    assert {"famine", "war", "epidemic"} <= kinds
    assert runs["baseline_seconds"] < 300.0  # type: ignore[operator]


def test_the_drought_acts_from_500_in_mesopotamia(runs: dict[str, object]) -> None:
    area, base, drought = runs["area"], runs["baseline"], runs["drought"]
    assert isinstance(base, Simulation)
    assert isinstance(drought, Simulation)
    assert total_at(base, 499.0) == total_at(drought, 499.0)  # identical before
    assert total_at(drought, 530.0) < total_at(base, 530.0)
    lon0, lat0, lon1, lat1 = MESOPOTAMIA
    ll = area.config.projection.inverse(area.mesh.nodes)  # type: ignore[attr-defined]
    inside = (ll[:, 0] > lon0) & (ll[:, 0] < lon1) & (ll[:, 1] > lat0) & (ll[:, 1] < lat1)
    diff = drought.snapshots[("population", 530.0)] - base.snapshots[("population", 530.0)]
    assert diff[inside].sum() < 0
    assert np.sum(diff) == pytest.approx(total_at(drought, 530.0) - total_at(base, 530.0), rel=1e-6)
    cited = drought.log.because_of("mesopotamian_drought")
    assert cited
    assert all(500.0 <= e.t < 531.0 for e in cited if e.kind == "famine")
