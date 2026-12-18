"""The sea-level curve (S0): the Spratt & Lisiecki source on a synthetic file, the
interpolation in time, the late-Holocene and sigma options, the 1 m steps, the layer."""

from pathlib import Path

import numpy as np
import pytest

from eranshahr.data import DataPaths
from eranshahr.data.licence import Redistribution
from eranshahr.data.source import get_source
from eranshahr.data.sources.spratt import SPRATT_FILE, SprattLisiecki2016, read_stack
from eranshahr.layers.names import SEA_LEVEL
from eranshahr.sealevel.curve import (
    SeaLevelCurve,
    SeaLevelLayer,
    SeaLevelOptions,
    level_step,
    spratt_curve,
)

HEADER = (
    "age_calkaBP\tSeaLev_shortPC1\tSeaLev_shortPC1_err_sig\tSeaLev_shortPC1_err_lo\t"
    "SeaLev_shortPC1_err_up\tSeaLev_longPC1\tSeaLev_longPC1_err_sig\tSeaLev_longPC1_err_lo\t"
    "SeaLev_longPC1_err_up"
)
# age, short (level, sig, lo, up), long (level, sig, lo, up); the short stack stops at 3 ka
ROWS = [
    (0, 8.0, 5.0, -2.0, 18.0, 9.0, 6.0, -1.0, 20.0),
    (1, 4.0, 5.0, -5.0, 14.0, 5.0, 5.0, -5.0, 14.0),
    (2, 0.0, 4.0, -8.0, 6.0, 0.0, 4.0, -8.0, 6.0),
    (3, -20.0, 10.0, -40.0, -5.0, -18.0, 12.0, -45.0, -2.0),
    (4, float("nan"), float("nan"), float("nan"), float("nan"), -60.0, 9.0, -80.0, -40.0),
]


def _write(path: Path) -> None:
    lines = ["# a comment", "#", HEADER]
    lines += ["\t".join("NaN" if v != v else f"{v:g}" for v in r) for r in ROWS]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


@pytest.fixture
def product(tmp_path: Path):  # type: ignore[no-untyped-def]
    paths = DataPaths.under(tmp_path)
    _write(paths.raw_dir("spratt2016", SPRATT_FILE))
    return SprattLisiecki2016().extract(paths, "stack")


def test_read_stack(tmp_path: Path) -> None:
    p = tmp_path / "s.txt"
    _write(p)
    a = read_stack(p)
    assert a["age_ka"].tolist() == [0, 1, 2, 3, 4]
    assert a["short_level"][3] == -20.0
    assert np.isnan(a["short_level"][4])
    assert a["long_upper95"][4] == -40.0
    bad = tmp_path / "bad.txt"
    bad.write_text("# nothing\n")
    with pytest.raises(ValueError, match="no data"):
        read_stack(bad)


def test_source_is_registered_and_restricted() -> None:
    src = get_source("spratt2016")
    assert isinstance(src, SprattLisiecki2016)
    (remote,) = src.remote_files()
    assert remote.size == 51_519
    assert remote.sha256 is not None
    assert src.licence.redistribution is Redistribution.RESTRICTED
    assert "10.5194/cp-12-1079-2016" in src.licence.citation


def test_interpolation_and_years(product) -> None:  # type: ignore[no-untyped-def]
    c = spratt_curve(product, SeaLevelOptions(late_holocene="raw"))
    assert c.age_range == (0.0, 3000.0)  # the short stack stops at 3 ka here
    assert c.at_age(2500.0) == pytest.approx(-10.0)
    # astronomical year t is 1950 - t years BP
    assert c(1950 - 2500) == pytest.approx(-10.0)
    assert c.year_range == (1950.0 - 3000.0, 1950.0)
    with pytest.raises(ValueError, match="outside"):
        c(1950 - 3001)
    assert c.total_variation(1950 - 3000, 1950) == pytest.approx(20.0 + 8.0)
    long = spratt_curve(product, SeaLevelOptions(record="long", late_holocene="raw"))
    assert long.age_range == (0.0, 4000.0)


def test_late_holocene_and_sigma(product) -> None:  # type: ignore[no-untyped-def]
    zero = spratt_curve(product, SeaLevelOptions(zero_age_ka=2.0))
    assert zero.at_age(0.0) == 0.0
    assert zero.at_age(1000.0) == 0.0
    assert zero.at_age(3000.0) == -20.0  # older knots unchanged
    shifted = spratt_curve(product, SeaLevelOptions(late_holocene="raw", sigma_shift=-1.0))
    assert shifted.at_age(3000.0) == pytest.approx(-30.0)
    assert shifted.spec["sigma_shift"] == -1.0
    with pytest.raises(ValueError, match="record"):
        SeaLevelOptions(record="medium")  # type: ignore[arg-type]


def test_level_step() -> None:
    assert level_step([-0.2, 0.0, 0.99, -139.5, -200.0, 12.0]).tolist() == [
        -1, 0, 0, -140, -140, 10,
    ]  # fmt: skip


def test_layer_is_uniform(product) -> None:  # type: ignore[no-untyped-def]
    c = spratt_curve(product, SeaLevelOptions(late_holocene="raw"))
    layer = SeaLevelLayer(c)
    assert layer.name == SEA_LEVEL.name
    s = layer.sample(1950 - 2500, np.zeros((4, 2)))
    assert np.allclose(s.values, -10.0)
    nodes = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])  # a sphere mesh's nodes
    assert np.allclose(layer.values(1950 - 2500, nodes), -10.0)
    assert layer.licences == c.licences
    assert "spratt2016" in str(s.provenance_at(0))


def test_curve_validation() -> None:
    one = np.zeros(1)
    with pytest.raises(ValueError, match="two knots"):
        SeaLevelCurve(one, one, one, one, one)
    a = np.array([0.0, 1.0])
    with pytest.raises(ValueError, match="increase"):
        SeaLevelCurve(a[::-1].copy(), a.copy(), a.copy(), a.copy(), a.copy())
