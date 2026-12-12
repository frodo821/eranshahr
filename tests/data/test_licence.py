"""Licences: the model, propagation into layers and features, and export checks."""

import warnings

import numpy as np
import pytest

from eranshahr.core.provenance import SourceKind
from eranshahr.data import (
    HistoricalLayer,
    Licence,
    Redistribution,
    RestrictedDataError,
    RestrictedDataWarning,
    blend_layers,
    check_export,
    licence_report,
    licences_of,
)
from eranshahr.data.sources.chelsa import CHELSA_LICENCE
from eranshahr.data.sources.etopo import ETOPO_LICENCE
from eranshahr.data.sources.grwl import GRWL_LICENCE
from eranshahr.data.sources.hyde import HYDE_LICENCE
from eranshahr.data.sources.hydrorivers import HYDRORIVERS_LICENCE
from eranshahr.data.sources.naturalearth import NATURAL_EARTH_LICENCE
from eranshahr.layers import ConstantLayer, LayerSet, Override
from eranshahr.mesh.spec import rectangle_mesh

MESH = rectangle_mesh((0.0, 0.0, 10.0, 10.0), 2, 2)


def _layer(name: str, *lics: Licence) -> HistoricalLayer:
    return HistoricalLayer(
        name,
        MESH,
        [0.0, 100.0],
        np.ones((2, MESH.n_nodes)),
        source="test",
        detail="synthetic",
        licences=lics,
    )


def test_builtin_licences_are_classified() -> None:
    assert ETOPO_LICENCE.redistribution is Redistribution.FREE
    assert NATURAL_EARTH_LICENCE.redistribution is Redistribution.FREE
    assert HYDE_LICENCE.redistribution is Redistribution.ATTRIBUTION
    assert GRWL_LICENCE.redistribution is Redistribution.ATTRIBUTION
    assert CHELSA_LICENCE.redistribution is Redistribution.SHARE_ALIKE
    assert "ambiguous" in CHELSA_LICENCE.notes
    assert HYDRORIVERS_LICENCE.restricted
    assert "derivative" in HYDRORIVERS_LICENCE.notes
    for lic in (ETOPO_LICENCE, HYDE_LICENCE, GRWL_LICENCE, CHELSA_LICENCE, HYDRORIVERS_LICENCE):
        assert "doi" in lic.citation


def test_licence_validation() -> None:
    with pytest.raises(ValueError, match="SPDX"):
        Licence("CC BY", "x", "y", Redistribution.FREE)
    with pytest.raises(ValueError, match="attribution"):
        Licence("CC0-1.0", "", "y", Redistribution.FREE)
    assert Licence("CC0-1.0", "a", "c", "free").redistribution is Redistribution.FREE  # type: ignore[arg-type]


def test_historical_layer_records_licence_in_provenance() -> None:
    layer = _layer("precipitation", CHELSA_LICENCE)
    prov = layer.sample(50.0, [[1.0, 1.0]]).provenance_at(0)
    assert prov.origin.kind is SourceKind.HISTORICAL
    assert "licence CC-BY-SA-4.0 (share-alike)" in prov.origin.detail
    assert layer.licences == (CHELSA_LICENCE,)
    with pytest.raises(ValueError, match="licence"):
        _layer("x")


def test_licences_propagate_through_overrides_and_layersets() -> None:
    base = _layer("population_density", HYDE_LICENCE)
    over = base.override(Override.scale("plague", 0.5))
    assert licences_of(over) == (HYDE_LICENCE,)
    layers = LayerSet.of(over, _layer("elevation", ETOPO_LICENCE), ConstantLayer("c", 1.0))
    assert licences_of(layers) == (HYDE_LICENCE, ETOPO_LICENCE)  # most restrictive first
    blended = blend_layers("population_density", base, _layer("u", HYDE_LICENCE), 0.3)
    assert blended.licences == (HYDE_LICENCE,)


def test_report_and_restricted_warning() -> None:
    class Rivers:  # anything Licensed counts
        licences = (HYDRORIVERS_LICENCE, GRWL_LICENCE)

    items = {"layers": LayerSet.of(_layer("elevation", ETOPO_LICENCE)), "rivers": Rivers()}
    report = licence_report(items)
    assert report.restricted == ("rivers",)
    assert report.redistribution is Redistribution.RESTRICTED
    assert report.licences[0] is HYDRORIVERS_LICENCE
    assert "Items:" in report.text()
    with pytest.warns(RestrictedDataWarning, match="rivers"):
        check_export(items)
    with pytest.raises(RestrictedDataError, match="HydroSHEDS"):
        check_export(items, strict=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert check_export({"layers": items["layers"]}).restricted == ()
