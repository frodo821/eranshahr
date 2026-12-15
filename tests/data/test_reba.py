"""Reba et al. (2016) city populations and the global city seeds: the CSV reader (the
real files' encoding, years, stray no-break spaces), bboxes across the antimeridian, the
seed rule (nearest observation, window, cross-dataset duplicates) and cache keys."""

from pathlib import Path

import pytest

from eranshahr.data import DataPaths
from eranshahr.data.cache import cache_key
from eranshahr.data.licence import Redistribution
from eranshahr.data.sources import Reba2016
from eranshahr.data.sources.base import SourceBase, load_vector
from eranshahr.data.sources.reba import REBA_LICENCE, city_meta, read_reba_csv
from eranshahr.data.synthetic import SyntheticCity, write_reba

WORLD = (-180.0, -90.0, 180.0, 90.0)
ACROSS = (170.0, -10.0, 190.0, 10.0)
PERIOD = (0.0, 200.0)

CHANDLER = [
    SyntheticCity("Córdoba", -4.78, 37.88, {"BC_100": 20000, "AD_100": 50000}, "Corduba"),
    SyntheticCity("Seleucia", 44.52, 33.10, {"BC_100": 300000, "AD_100": 200000}),
    SyntheticCity("West", 179.0, 0.0, {"AD_100": 10000}),
    SyntheticCity("East", -179.0, 0.0, {"AD_100": 12000}, "Est, Oost"),
    SyntheticCity("Late", 10.0, 10.0, {"AD_900": 30000}, certainty=3),
]
MODELSKI = [
    SyntheticCity("Cordoba", -4.79, 37.89, {"AD_1": 40000}, "Córdoba, Corduba"),
    SyntheticCity("Ctesiphon", 44.58, 33.09, {"AD_1": 100000, "AD_200": 250000}),
    SyntheticCity("Early", 20.0, 20.0, {"BC_200": 5000}),
]


def _paths(tmp_path: Path) -> DataPaths:
    paths = DataPaths.under(tmp_path)
    write_reba(paths, "chandler", CHANDLER)
    write_reba(paths, "modelski_ancient", MODELSKI)
    return paths


def test_reader_parses_years_names_and_coordinates(tmp_path: Path) -> None:
    path = write_reba(DataPaths.under(tmp_path), "chandler", CHANDLER)
    assert b"\r\n" in path.read_bytes()
    assert b"\xa0" in path.read_bytes()
    cities = read_reba_csv(path)
    assert [c.name for c in cities] == ["Córdoba", "Seleucia", "West", "East", "Late"]
    cordoba = cities[0]
    assert cordoba.row == 1
    assert (cordoba.lon, cordoba.lat) == (-4.78, 37.88)
    assert cordoba.observations == ((-99.0, 20000.0), (100.0, 50000.0))  # BC_100 is -99
    assert cities[3].other_names == ("Est", "Oost")
    assert cities[4].certainty == 3


def test_observations_in_a_period(tmp_path: Path) -> None:
    paths = _paths(tmp_path)
    product = Reba2016().extract(paths, "chandler", WORLD, (0.0, 1000.0))
    table = load_vector(product)
    assert table["year"].tolist() == [100.0, 100.0, 100.0, 100.0, 900.0]
    assert table["city"].tolist() == [1, 2, 3, 4, 5]
    meta = city_meta(product)
    assert meta[0] == {
        "name": "Córdoba",
        "other_names": ["Corduba"],
        "country": "Nowhere",
        "dataset": "chandler",
    }
    every = load_vector(Reba2016().extract(paths, "chandler", WORLD))
    assert len(every) == 7
    with pytest.raises(ValueError, match="first, last"):
        Reba2016().extract(paths, "chandler", WORLD, (200.0, 0.0))


def test_cities_across_the_antimeridian(tmp_path: Path) -> None:
    paths = _paths(tmp_path)
    table = load_vector(Reba2016().extract(paths, "chandler", ACROSS))
    assert [g.x for g in table.geometries] == [179.0, 181.0]
    seeds = Reba2016().extract(paths, "city_seeds", ACROSS, PERIOD)
    assert [m["name"] for m in city_meta(seeds)] == ["West", "East"]
    assert [g.x for g in load_vector(seeds).geometries] == [179.0, 181.0]


def test_city_seeds(tmp_path: Path) -> None:
    paths = _paths(tmp_path)
    product = Reba2016().extract(paths, "city_seeds", WORLD, PERIOD)
    table = load_vector(product)
    names = [m["name"] for m in city_meta(product)]
    # Late (900) and Early (-199, outside the 100-year window) are not seeds; the two
    # Córdobas (1.4 km apart, a shared name) are one city, Chandler's (its 100 is the
    # period's midpoint); Seleucia and Ctesiphon (5.7 km apart) stay two
    assert names == ["Córdoba", "Seleucia", "West", "East", "Ctesiphon"]
    assert table["id"].tolist() == [1, 2, 3, 4, 100002]
    assert table["dataset"].tolist() == [0, 0, 0, 0, 1]
    # Ctesiphon: AD 1 is 99 years from the midpoint, AD 200 is 100
    assert table["year"].tolist() == [100.0, 100.0, 100.0, 100.0, 1.0]
    assert table["population"].tolist() == [50000.0, 200000.0, 10000.0, 12000.0, 100000.0]
    assert table["observations"].tolist() == [2, 2, 1, 1, 2]
    assert product.attrs["merged"] == 1
    # a wider window takes Early; no merging keeps both Córdobas
    wide = Reba2016().extract(paths, "city_seeds", WORLD, PERIOD, window=300.0, merge_km=0.0)
    wide_names = [m["name"] for m in city_meta(wide)]
    assert "Early" in wide_names
    assert {"Córdoba", "Cordoba"} <= set(wide_names)
    # Chandler alone
    alone = Reba2016().extract(paths, "city_seeds", WORLD, PERIOD, datasets=("chandler",))
    assert len(load_vector(alone)) == 4
    with pytest.raises(ValueError, match="needs times"):
        Reba2016().extract(paths, "city_seeds", WORLD)
    with pytest.raises(ValueError, match="datasets"):
        Reba2016().extract(paths, "city_seeds", WORLD, PERIOD, datasets=("nope",))


def test_cache_keys_and_reuse(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    paths = _paths(tmp_path)
    seeds = Reba2016().extract(paths, "city_seeds", WORLD, PERIOD)
    observations = Reba2016().extract(paths, "chandler", WORLD, (0.0, 1000.0))
    # pinned: a change of these keys orphans the cached products
    assert seeds.key == "1808007d57f1b06ecfbb"
    assert seeds.meta["spec"]["options"] == {
        "window": 100.0,
        "merge_km": 10.0,
        "datasets": ["chandler", "modelski_ancient"],
    }
    assert observations.key == cache_key(observations.meta["spec"])
    assert observations.meta["spec"]["options"] == {}
    others = {
        Reba2016().extract(paths, "city_seeds", WORLD, (0.0, 100.0)).key,
        Reba2016().extract(paths, "city_seeds", WORLD, PERIOD, window=50.0).key,
        Reba2016().extract(paths, "city_seeds", WORLD, PERIOD, merge_km=5.0).key,
        Reba2016().extract(paths, "city_seeds", ACROSS, PERIOD).key,
    }
    assert len(others) == 4
    assert seeds.key not in others
    # from the cache alone, without the raw files
    for f in paths.raw_dir("reba2016").iterdir():
        f.unlink()
    again = Reba2016().extract(paths, "city_seeds", WORLD, PERIOD)
    assert again.path == seeds.path

    def refuse(self: SourceBase, *args: object) -> None:
        raise AssertionError("recomputed")

    monkeypatch.setattr(Reba2016, "require", refuse)
    Reba2016().extract(paths, "chandler", WORLD, (0.0, 1000.0))


def test_missing_files_name_the_fetch(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match=r"chandlerV2\.csv.*fetch"):
        Reba2016().extract(DataPaths.under(tmp_path), "city_seeds", WORLD, PERIOD)


def test_licence_is_restricted() -> None:
    assert REBA_LICENCE.restricted
    assert REBA_LICENCE.redistribution is Redistribution.RESTRICTED
    assert "NC-SA" in REBA_LICENCE.spdx
    assert "do not redistribute" in REBA_LICENCE.notes
    files = Reba2016().remote_files()
    assert [f.filename for f in files] == [
        "chandlerV2.csv",
        "modelskiAncientV2.csv",
        "modelskiModernV2.csv",
    ]
    assert all(f.sha256 and f.size for f in files)
