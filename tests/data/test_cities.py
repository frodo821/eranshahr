"""Pleiades source (from a small synthetic dump) and city extents."""

import csv
import gzip
import io
import math
from pathlib import Path

import numpy as np
import pytest

from eranshahr import plugins
from eranshahr.data import DataPaths
from eranshahr.data.cities import (
    SIZE_CLASSES,
    CityPosition,
    CitySpec,
    auto_cities,
    city_layer,
    city_radius,
    locate,
)
from eranshahr.data.sources.pleiades import PLEIADES_LICENCE, Pleiades, place_meta
from eranshahr.data.vector import VectorTable
from eranshahr.features.ids import feature_id
from eranshahr.space.projection import laea

PROJ = laea(45.0, 33.0)
COLUMNS = [
    "id",
    "title",
    "reprLong",
    "reprLat",
    "minDate",
    "maxDate",
    "locationPrecision",
    "featureTypes",
    "timePeriodsKeys",
]
ROWS = [
    [
        "893976",
        "Ctesiphon",
        "44.581",
        "33.095",
        "-540",
        "2000",
        "precise",
        "settlement",
        "late-antique-sasanian-middle-east",
    ],
    ["2", "Ruin", "44.0", "33.5", "", "", "rough", "settlement", ""],
    [
        "3",
        "Town A/Alias",
        "45.5",
        "34.0",
        "-30",
        "640",
        "precise",
        "settlement,temple-2",
        "late-antique-sasanian-middle-east,parthian",
    ],
    [
        "4",
        "Near Ctesiphon",
        "44.60",
        "33.10",
        "-30",
        "640",
        "precise",
        "settlement",
        "late-antique-sasanian-middle-east",
    ],
    ["5", "Far away", "10.0", "50.0", "", "", "precise", "settlement", ""],
    [
        "6",
        "Shrine",
        "45.9",
        "33.9",
        "",
        "",
        "precise",
        "temple-2",
        "late-antique-sasanian-middle-east",
    ],
]


def write_dump(paths: DataPaths, version: str) -> Path:
    raw = paths.raw_dir("pleiades")
    raw.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(COLUMNS)
    w.writerows(ROWS)
    path = raw / f"pleiades-places-{version}.csv.gz"
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        fh.write(buf.getvalue())
    return path


def places(tmp_path: Path):  # type: ignore[no-untyped-def]
    paths = DataPaths.under(tmp_path)
    write_dump(paths, "20000101")
    return Pleiades("20000101").extract(paths, "places", (40.0, 30.0, 50.0, 36.0))


def test_pleiades_extract(tmp_path: Path) -> None:
    product = places(tmp_path)
    table = VectorTable.from_arrays(product.arrays())
    assert table["id"].tolist() == [2, 3, 4, 6, 893976]  # in the bbox, id order
    meta = place_meta(product)
    assert meta[1]["title"] == "Town A/Alias"
    assert meta[1]["feature_types"] == ["settlement", "temple-2"]
    assert table["precise"].tolist() == [0.0, 1.0, 1.0, 1.0, 1.0]
    assert math.isnan(table["min_date"][0])
    assert table["max_date"][1] == 640.0
    assert product.licence == PLEIADES_LICENCE
    assert "pleiades" in plugins.names(plugins.DATASOURCES)
    with pytest.raises(ValueError, match="YYYYMMDD"):
        Pleiades("2026-12-12")
    assert Pleiades().remote_files()[0].sha256  # the pinned dump is checked


def test_locate_and_auto_selection(tmp_path: Path) -> None:
    product = places(tmp_path)
    specs = [
        CitySpec("ctesiphon", "Ctesiphon", 893976, "capital", lonlat=(0.0, 0.0)),
        CitySpec("hira", "al-Hira", None, "regional", lonlat=(44.39, 31.98)),
    ]
    located = locate(specs, product)
    assert located[0].lonlat == pytest.approx((44.581, 33.095))
    assert located[0].source == "pleiades:893976"
    assert located[1].source == "curated"
    assert locate(specs, None)[0].lonlat == (0.0, 0.0)
    with pytest.raises(KeyError):
        locate([CitySpec("x", "X", 999)], product)
    auto = auto_cities(product, PROJ, exclude_near=located)
    assert [c.spec.key for c in auto] == ["p3"]  # 2 rough, 4 too near, 6 no settlement
    assert auto[0].spec.name == "Town A"


def test_city_extents() -> None:
    assert city_radius(300_000) == pytest.approx(math.sqrt(300_000 / (math.pi * 0.015)))
    assert city_radius(10) == 500.0
    specs = [
        CityPosition(
            CitySpec("big", "Big", None, "capital", lonlat=(45.0, 33.0)), (45.0, 33.0), "t"
        ),
        CityPosition(
            CitySpec("near", "Near", None, population=5000.0, founded=260.0, lonlat=(45.03, 33.0)),
            (45.03, 33.0),
            "t",
        ),
    ]
    layer = city_layer(specs, PROJ)
    big, near = feature_id("city", "big"), feature_id("city", "near")
    assert set(layer.ids) == {big, near}
    props = layer.properties(big)
    assert props["population"] == SIZE_CLASSES["capital"]
    assert "founded" not in props
    assert layer.properties(near)["founded"] == 260.0
    # 2.8 km apart: discs shrunk to 0.45 x the distance, so they do not overlap
    assert not layer.geometry(big).intersects(layer.geometry(near))
    area = layer.geometry(big).area
    d = float(np.hypot(*np.subtract(*PROJ.forward([(45.0, 33.0), (45.03, 33.0)]))))
    assert area == pytest.approx(math.pi * (0.45 * d) ** 2, rel=0.03)
    scaled = city_layer(specs[:1], PROJ, scale=2.0)
    assert scaled.properties(big)["population"] == 2 * SIZE_CLASSES["capital"]
    with pytest.raises(ValueError, match="size class"):
        CitySpec("x", "X", 1, "metropolis")
