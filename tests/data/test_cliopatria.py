"""The Cliopatria source (P6c): pinned download, licence, extract from a synthetic zip."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
import shapely

from eranshahr.data import DataPaths
from eranshahr.data.licence import Redistribution
from eranshahr.data.source import get_source
from eranshahr.data.sources.cliopatria import (
    CLIOPATRIA_LICENCE,
    CLIOPATRIA_VERSION,
    Cliopatria,
    cliopatria_rows,
)


def feature(
    name: str, first: int, last: int, ring: list[tuple[float, float]], kind: str = "POLITY"
) -> dict[str, object]:
    return {
        "type": "Feature",
        "properties": {
            "Name": name,
            "Type": kind,
            "FromYear": first,
            "ToYear": last,
            "Area": 1234.5,
            "Wikidata": "Q1",
            "Wikipedia": name,
            "SeshatID": "x_y",
            "Components": "A; B" if kind == "RELATION" else "",
            "MemberOf": "",
        },
        "geometry": {"type": "Polygon", "coordinates": [[*ring, ring[0]]]},
    }


def write_zip(paths: DataPaths, features: list[dict[str, object]]) -> Path:
    path = paths.raw_dir("cliopatria", Cliopatria().filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = {
        "type": "FeatureCollection",
        "crs": {"type": "name", "properties": {"name": "urn:ogc:def:crs:OGC:1.3:CRS84"}},
        "features": features,
    }
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("cliopatria.geojson", json.dumps(doc))
    return path


def test_the_pinned_version_and_licence() -> None:
    src = get_source("cliopatria")
    assert isinstance(src, Cliopatria)
    assert src.version == CLIOPATRIA_VERSION
    (remote,) = src.remote_files()
    assert remote.sha256
    assert remote.size
    assert "04b4e06bb4cce4f4834a057efbd23d4453619256" in remote.url  # the v0.2.2 commit
    assert CLIOPATRIA_LICENCE.spdx == "CC-BY-4.0"
    assert CLIOPATRIA_LICENCE.redistribution is Redistribution.ATTRIBUTION
    assert "Cioni" in CLIOPATRIA_LICENCE.citation
    with pytest.raises(ValueError, match="unknown Cliopatria version"):
        Cliopatria("v9")


def test_extract_filters_by_bbox_and_years_and_clips(tmp_path: Path) -> None:
    paths = DataPaths.under(tmp_path)
    write_zip(
        paths,
        [
            feature("Alpha", 100, 300, [(0, 0), (10, 0), (10, 10), (0, 10)]),
            feature("Beta", 400, 500, [(0, 0), (4, 0), (4, 4), (0, 4)]),  # after the years
            feature("Gamma", 100, 300, [(50, 50), (51, 50), (51, 51)]),  # outside the bbox
            feature("(Alpha subject to Delta)", 200, 210, [(3, 3), (4, 3), (4, 4)], "RELATION"),
        ],
    )
    src = Cliopatria()
    with pytest.raises(FileNotFoundError):
        src.extract(DataPaths.under(tmp_path / "empty"), "polities", (2, 2, 6, 6), (150, 350))
    product = src.extract(paths, "polities", (2, 2, 6, 6), (150, 350))
    rows = cliopatria_rows(product)
    assert [r.name for r in rows] == ["Alpha", "(Alpha subject to Delta)"]
    alpha = rows[0]
    assert (alpha.from_year, alpha.to_year, alpha.type) == (100, 300, "POLITY")
    assert alpha.geometry.equals(shapely.box(2, 2, 6, 6))  # clipped to the bbox
    assert alpha.valid_in(300)
    assert not alpha.valid_in(301)
    assert rows[1].is_relation
    assert rows[1].components == ("A", "B")
    assert np.isclose(alpha.area_km2, 1234.5)
    again = src.extract(paths, "polities", (2, 2, 6, 6), (150, 350))
    assert again.path == product.path  # served from the cache
    assert cliopatria_rows(again.arrays()) == rows
