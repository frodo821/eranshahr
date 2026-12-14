"""Regression (G2, ``docs/global.md`` §3.4): the cache keys of the existing regional
products do not change when the sources learn global extraction.

The keys were recorded at 661b4ca (before G2) from the Sasanian study area's requests
(``build_study_area`` with ``scenarios/sasanian.py``'s ``SASANIAN``, the Pleiades
gazetteer and the P6 Cliopatria extracts). Each request below is made through the
source's real ``extract`` with the source's ``cached`` step intercepted, so the spec
under test is the one ``extract`` builds. With the real cache present (``-m data``),
the study area's recorded product keys are checked too.
"""

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pytest

from eranshahr.data import DataPaths
from eranshahr.data.cache import Product, cache_key, verify_product
from eranshahr.data.sources import (
    ChelsaTrace21k,
    Cliopatria,
    Etopo2022,
    Grwl,
    Hyde35,
    HydroRivers,
    NaturalEarth,
    Pleiades,
)
from eranshahr.data.sources.base import SourceBase

BBOX = (38.0, 25.0, 62.0, 40.0)
PADDED = (37.5, 24.5, 62.5, 40.5)
PERIOD = (200.0, 700.0)

REGIONAL_KEYS: Mapping[str, tuple[Callable[[DataPaths], object], str]] = {
    "etopo elevation x4": (
        lambda p: Etopo2022().extract(p, "elevation", BBOX, aggregate=4),
        "aba73ac88f220d9d1628",
    ),
    "chelsa bio01 x2": (
        lambda p: ChelsaTrace21k().extract(p, "bio01", BBOX, PERIOD, aggregate=2),
        "11c01f6c9e837eda92d6",
    ),
    "chelsa bio12 x2": (
        lambda p: ChelsaTrace21k().extract(p, "bio12", BBOX, PERIOD, aggregate=2),
        "6f24e009ff17fe4d8970",
    ),
    "hyde population base": (
        lambda p: Hyde35("base").extract(p, "population_density", BBOX, PERIOD),
        "cdf00eddd38c862f8e43",
    ),
    "hyde population lower": (
        lambda p: Hyde35("lower").extract(p, "population_density", BBOX, PERIOD),
        "a0c5e8cddc913d5ab268",
    ),
    "hyde population upper": (
        lambda p: Hyde35("upper").extract(p, "population_density", BBOX, PERIOD),
        "8bd5b01d95b416c1483b",
    ),
    "hyde cropland": (
        lambda p: Hyde35("base").extract(p, "cropland", BBOX, PERIOD),
        "a09a8dbc1edb4433045b",
    ),
    "hyde irrigated": (
        lambda p: Hyde35("base").extract(p, "total_irrigated", BBOX, PERIOD),
        "cec316bef6b04bf7f11d",
    ),
    "hyde population 300 (P3 check)": (
        lambda p: Hyde35("base").extract(p, "population_density", BBOX, (300.0, 300.0)),
        "3ac143fa3e6498556c32",
    ),
    "hydrorivers eu": (
        lambda p: HydroRivers().extract(p, "reaches", BBOX, min_upland_km2=1000.0),
        "c9641c6a88bfa4dc0d2e",
    ),
    "grwl": (lambda p: Grwl().extract(p, "centrelines", BBOX), "816c3c82f059a121ff18"),
    "naturalearth coastline": (
        lambda p: NaturalEarth().extract(p, "coastline", PADDED),
        "bb34b06a472172a2477e",
    ),
    "naturalearth land": (
        lambda p: NaturalEarth().extract(p, "land", PADDED),
        "e1fd852e9853d4d11537",
    ),
    "pleiades": (lambda p: Pleiades().extract(p, "places", BBOX), "64f198f847ba1e7fa789"),
    "cliopatria 200-701": (
        lambda p: Cliopatria().extract(p, "polities", BBOX, (200.0, 701.0)),
        "c3d6b4cd1c48d657351e",
    ),
}


class _CapturedError(Exception):
    def __init__(self, spec: Mapping[str, object]) -> None:
        super().__init__("captured")
        self.spec = spec


def _capture(
    self: SourceBase, paths: DataPaths, spec: Mapping[str, object], compute: object
) -> Any:
    raise _CapturedError(spec)


@pytest.mark.parametrize("name", sorted(REGIONAL_KEYS))
def test_regional_product_keys_are_unchanged(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    request, expected = REGIONAL_KEYS[name]
    monkeypatch.setattr(SourceBase, "cached", _capture)
    with pytest.raises(_CapturedError) as captured:
        request(DataPaths.under(tmp_path))
    assert cache_key(captured.value.spec) == expected


@pytest.mark.data
def test_the_sasanian_study_area_reads_the_same_products() -> None:
    import sys

    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "scenarios"))
    try:
        from sasanian import Members  # type: ignore[import-not-found]
    finally:
        sys.path.remove(str(root / "scenarios"))
    paths = DataPaths.default()
    if not (paths.cache / "meshes" / "sasanian-274cc6de98568a8cd892.msh").is_file():
        pytest.skip("the Sasanian study area is not cached")
    inputs = Members().inputs()
    assert inputs["mesh"] == "sasanian-274cc6de98568a8cd892.msh"
    assert inputs["places"] == "64f198f847ba1e7fa789"
    assert inputs["products"] == {
        "cropland_fraction": ["a09a8dbc1edb4433045b"],
        "elevation": ["aba73ac88f220d9d1628"],
        "irrigated_fraction": ["cec316bef6b04bf7f11d"],
        "land_fraction": ["aba73ac88f220d9d1628"],
        "population_density": ["cdf00eddd38c862f8e43"],
        "population_density_lower": ["a0c5e8cddc913d5ab268"],
        "population_density_upper": ["8bd5b01d95b416c1483b"],
        "precipitation": ["6f24e009ff17fe4d8970"],
        "rivers": ["c9641c6a88bfa4dc0d2e", "816c3c82f059a121ff18"],
        "temperature": ["11c01f6c9e837eda92d6"],
    }
    # the cached arrays still match the SHA-256 recorded in their sidecars
    for request, key in REGIONAL_KEYS.values():
        product = request(paths)
        assert isinstance(product, Product)
        assert product.key == key
        assert verify_product(product)
