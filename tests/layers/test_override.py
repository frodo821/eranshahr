"""P1 completion condition: two stages of overrides, read back with provenance."""

import numpy as np
import pytest

from eranshahr.core.provenance import SourceKind
from eranshahr.core.time import Interval, bce, ce
from eranshahr.layers import ConstantLayer, FunctionLayer, LayerSet, Override
from eranshahr.layers.base import Points

# Two points west of x = 0 ("Mesopotamia"), one east ("the plateau").
POINTS = np.array([[-2.0, 0.0], [-1.0, 1.0], [3.0, 0.0]])


def in_mesopotamia(_t: float, p: Points) -> np.ndarray:
    return p[:, 0] < 0


def historical_precip() -> FunctionLayer:
    return FunctionLayer(
        "precipitation",
        lambda _t, p: 300.0 + 10.0 * p[:, 0],
        kind=SourceKind.HISTORICAL,
        source="CHELSA-TraCE21k",
    )


def test_base_layer_reports_its_origin() -> None:
    s = historical_precip().sample(ce(300), POINTS)
    np.testing.assert_allclose(s.values, [280.0, 290.0, 330.0])
    for i in range(3):
        prov = s.provenance_at(i)
        assert prov.origin.kind is SourceKind.HISTORICAL
        assert not prov.is_modified


def test_two_stage_override_with_provenance() -> None:
    drought = Override.scale("drought", 0.8, where=in_mesopotamia, when=Interval(ce(300), ce(320)))
    canal = Override.shift(
        "canal_repair", 50.0, where=lambda _t, p: p[:, 1] > 0, kind=SourceKind.INTERVENTION
    )
    layer = historical_precip().override(drought).override(canal)

    s = layer.sample(ce(310), POINTS)
    np.testing.assert_allclose(s.values, [280 * 0.8, 290 * 0.8 + 50, 330])

    chains = [[src.name for src in s.provenance_at(i).chain] for i in range(3)]
    assert chains == [
        ["CHELSA-TraCE21k", "drought"],
        ["CHELSA-TraCE21k", "drought", "canal_repair"],
        ["CHELSA-TraCE21k"],
    ]
    assert s.provenance_at(1).latest.kind is SourceKind.INTERVENTION


def test_override_outside_its_time_leaves_values_and_provenance_alone() -> None:
    drought = Override.scale("drought", 0.8, when=Interval(ce(300), ce(320)))
    layer = historical_precip().override(drought)

    s = layer.sample(ce(320), POINTS)
    np.testing.assert_allclose(s.values, historical_precip().values(ce(320), POINTS))
    assert not any(s.provenance_at(i).is_modified for i in range(3))


def test_override_sees_the_values_beneath_it() -> None:
    clamp = Override("cap", lambda _t, _p, v: np.minimum(v, 285.0))
    s = historical_precip().override(clamp).sample(ce(300), POINTS)
    np.testing.assert_allclose(s.values, [280.0, 285.0, 285.0])


def test_override_set_and_scalar_where() -> None:
    s = (
        ConstantLayer("sea_level", 0.0)
        .override(Override.set("transgression", 5.0))
        .sample(bce(500), POINTS)
    )
    np.testing.assert_allclose(s.values, [5.0, 5.0, 5.0])
    assert len(s.provenances) == 2  # untouched origin + one modified history


def test_provenance_table_stays_small() -> None:
    pts = np.column_stack([np.linspace(-5, 5, 10_000), np.zeros(10_000)])
    s = (
        historical_precip()
        .override(Override.scale("d", 0.5, where=in_mesopotamia))
        .sample(ce(300), pts)
    )
    assert len(s.provenances) == 2


def test_override_errors_name_the_override() -> None:
    bad_shape = Override("bad", lambda _t, _p, _v: np.zeros(2))
    with pytest.raises(ValueError, match="'bad'"):
        historical_precip().override(bad_shape).sample(ce(300), POINTS)

    bad_mask = Override.set("bad_mask", 1.0, where=lambda _t, _p: np.ones(2, dtype=bool))
    with pytest.raises(ValueError, match="'bad_mask'"):
        historical_precip().override(bad_mask).sample(ce(300), POINTS)


def test_override_kind_must_be_a_modification() -> None:
    with pytest.raises(ValueError, match="override or intervention"):
        Override("x", lambda _t, _p, v: v, kind=SourceKind.HISTORICAL)


def test_points_shape_is_checked() -> None:
    with pytest.raises(ValueError, match=r"\(n, 2\)"):
        historical_precip().sample(ce(300), np.zeros((3, 3)))
    assert historical_precip().values(ce(300), [1.0, 2.0]).shape == (1,)


def test_layerset_override_returns_a_new_set() -> None:
    base = LayerSet.of(historical_precip(), ConstantLayer("soil", 1.0))
    changed = base.override("precipitation", Override.scale("d", 0.5))

    assert base["precipitation"].values(ce(300), POINTS)[2] == 330.0
    assert changed["precipitation"].values(ce(300), POINTS)[2] == 165.0
    assert changed["soil"] is base["soil"]


def test_layerset_rejects_duplicates_and_reports_missing_names() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        LayerSet.of(ConstantLayer("a", 1), ConstantLayer("a", 2))
    with pytest.raises(KeyError, match="no layer named 'b'"):
        LayerSet.of(ConstantLayer("a", 1))["b"]
