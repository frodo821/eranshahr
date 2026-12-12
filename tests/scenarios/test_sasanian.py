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
