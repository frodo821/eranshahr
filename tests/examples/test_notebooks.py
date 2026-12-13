"""P5: the notebook examples (``examples/notebook_*.py``) run end to end from the cache,
with a small ensemble over a short period (marker ``data``: needs the study area and
HYDE in the cache)."""

from __future__ import annotations

import runpy
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from eranshahr.data import DataPaths
from scenarios.sasanian import SAWAD, build

pytestmark = pytest.mark.data

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def run(tmp_path_factory: pytest.TempPathFactory) -> Any:
    try:
        build(DataPaths.default())
    except FileNotFoundError as exc:  # includes ManualDownloadRequired
        pytest.skip(f"study area not buildable from the cache: {exc}")
    tmp = tmp_path_factory.mktemp("notebooks")
    env = {
        "ERANSHAHR_EXAMPLE_N": "2",
        "ERANSHAHR_EXAMPLE_T0": "498",
        "ERANSHAHR_EXAMPLE_T1": "532",
        "ERANSHAHR_WORKERS": "1",
        "ERANSHAHR_RUNS_DIR": str(tmp / "runs"),
        "ERANSHAHR_EXAMPLE_OUT": str(tmp / "figures"),
    }

    def run_one(name: str) -> dict[str, Any]:
        with pytest.MonkeyPatch.context() as mp:
            for k, v in env.items():
                mp.setenv(k, v)
            mp.chdir(ROOT)
            mp.setenv("MPLBACKEND", "Agg")
            return runpy.run_path(str(ROOT / "examples" / f"notebook_{name}.py"), run_name="nb")

    run_one.figures = tmp / "figures"  # type: ignore[attr-defined]
    return run_one


def test_a_area(run: Any) -> None:
    ns = run("a_area")
    assert ns["mesh"].n_nodes > 10_000
    assert (ns["regions"] == SAWAD).sum() > 100
    assert {p.name for p in run.figures.glob("a_*.png")} == {
        "a_elevation.png",
        "a_precipitation.png",
        "a_population_density.png",
    }


def test_b_ensembles_c_why_d_counterfactual(run: Any) -> None:
    b = run("b_ensembles")
    assert b["base"].seeds == b["drought"].seeds == (0, 1)
    field = b["field"]
    sawad = b["regions"] == SAWAD
    assert np.mean(field["p_neg"][sawad]) > 0.5  # the drought lowers the Sawad
    rows = {r["region"]: r for r in b["cmp"].by_region("population", 530.0, b["regions"])}
    assert rows[SAWAD]["diff_q50"] < 0
    assert rows[SAWAD]["p_neg"] == 1.0
    for name in ("b_fan.png", "b_diff_median.png", "b_diff_probability.png"):
        assert (run.figures / name).exists()

    c = run("c_why")  # reuses (b)'s ensembles
    assert c["att"].events > 0
    assert c["att"].share == 1.0
    assert c["ref"].attributed == 0
    assert "mesopotamian_drought" in [s.name for s in c["chain"].assumptions()]

    d = run("d_counterfactual")
    rows = {r["region"]: r for r in d["cmp"].by_region("population", 532.0, d["regions"])}
    assert rows[SAWAD]["diff_q50"] > 0  # the canal irrigates the Sawad
