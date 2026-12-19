"""P7-1 palaeoclimate: the Beyer et al. (2020) source on a synthetic file, the projection
onto a closed sphere mesh, the interpolation in time, the ice masks, Miami NPP, the cache
keys and determinism."""

from pathlib import Path

import numpy as np
import pytest

from eranshahr.data import DataPaths
from eranshahr.data.cache import read_arrays
from eranshahr.data.licence import Redistribution
from eranshahr.data.palaeoclimate import (
    BEYER_LAND,
    NPP_BIOME4,
    NPP_MIAMI,
    PALAEO_LAYERS,
    build_palaeoclimate,
    habitable_fraction,
    nearest_fill,
)
from eranshahr.data.source import get_source
from eranshahr.data.sources.beyer import (
    BEYER_FILE,
    BEYER_SIZE,
    Beyer2020,
    read_beyer,
    slice_year,
)
from eranshahr.data.synthetic import write_beyer
from eranshahr.mesh.sphere import icosphere
from eranshahr.space.sphere import unit_to_lonlat
from eranshahr.systems.livelihoods import miami_npp

RES = 5.0
NX, NY = 72, 30
SINCE = [-60_000.0, -120_000.0, 0.0]  # out of order on purpose
LAT = 90.0 - RES * (np.arange(NY) + 0.5)
LON = -180.0 + RES * (np.arange(NX) + 0.5)
# per slice (in SINCE order): temperature, precipitation, ice north of this latitude
SLICES = {
    -60_000.0: (0.0, 500.0, 50.0),
    -120_000.0: (10.0, 1000.0, 70.0),
    0.0: (20.0, 800.0, 80.0),
}


def _variables() -> dict[str, np.ndarray]:
    nt = len(SINCE)
    shape = (nt, NY, NX)
    out = {
        k: np.empty(shape, dtype=np.float32)
        for k in ("BIO1", "BIO12", "BIO18", "BIO19", "npp", "biome")
    }
    sea = np.zeros((NY, NX), dtype=bool)
    sea[:, LON > 120.0] = True  # a strip of sea
    for k, s in enumerate(SINCE):
        tmp, prc, ice_lat = SLICES[s]
        out["BIO1"][k] = tmp
        out["BIO12"][k] = prc
        out["BIO18"][k] = prc / 4
        out["BIO19"][k] = prc / 8
        out["npp"][k] = 400.0
        biome = np.full((NY, NX), 5.0, dtype=np.float32)
        biome[ice_lat < LAT, :] = 28.0
        out["biome"][k] = biome
        # in the glacial slice the strip's western half is exposed shelf (land)
        here = sea.copy()
        if s == -60_000.0:
            here[:, (LON > 120.0) & (LON < 150.0)] = False
        for v in out.values():
            v[k][here] = np.nan
    return out


@pytest.fixture
def paths(tmp_path: Path) -> DataPaths:
    p = DataPaths.under(tmp_path)
    write_beyer(p, SINCE, _variables(), res=RES)
    return p


def test_source_registered_and_pinned() -> None:
    src = get_source("beyer2020")
    assert isinstance(src, Beyer2020)
    files = src.remote_files()
    assert files[0].filename == BEYER_FILE
    assert files[0].size == BEYER_SIZE
    assert files[0].sha256 is not None
    assert len(src.remote_files("BIO1")) == 1
    assert src.licence.redistribution is Redistribution.ATTRIBUTION
    assert "12293345" in src.licence.citation


def test_read_beyer_times_sea_and_ice(paths: DataPaths) -> None:
    path = paths.raw_dir("beyer2020", BEYER_FILE)
    r = read_beyer(path, "BIO1")
    assert list(r.times or []) == [slice_year(-120_000), slice_year(-60_000), slice_year(0)]
    assert (r.times or [])[-1] == 1950.0
    assert (r.grid.nx, r.grid.ny, r.grid.south) == (NX, NY, -60.0)
    assert np.all(r.values[0][np.isfinite(r.values[0])] == 10.0)  # sorted: -120 ka first
    sea_cols = r.values[2][:, LON > 150.0]
    assert np.isnan(sea_cols).all()
    ice = read_beyer(path, "land_ice")
    rows_north = r.grid.south + r.grid.dlat * (np.arange(NY) + 0.5)  # rows northward
    finite = np.isfinite(ice.values[1])
    assert np.all(ice.values[1][finite & (rows_north[:, None] > 50.0)] == 1.0)
    assert np.all(ice.values[1][finite & (rows_north[:, None] < 50.0)] == 0.0)
    assert np.isnan(ice.values[1][:, LON > 165.0]).all()
    land = read_beyer(path, "land")
    assert set(np.unique(land.values).tolist()) == {0.0, 1.0}
    assert land.values[1][:, (LON > 120.0) & (LON < 150.0)].min() == 1.0  # the shelf
    assert land.values[2][:, (LON > 120.0) & (LON < 150.0)].max() == 0.0


def test_extract_key_ignores_selection(paths: DataPaths) -> None:
    src = Beyer2020()
    a = src.extract(paths, "BIO12")
    b = src.extract(paths, "BIO12", (0.0, 0.0, 10.0, 10.0), [5.0])
    assert a.key == b.key
    assert a.key != src.extract(paths, "BIO1").key


@pytest.fixture
def climate(paths: DataPaths):  # type: ignore[no-untyped-def]
    mesh = icosphere(3)
    return build_palaeoclimate(mesh, "ico3", paths)


def test_interpolation_in_time(climate) -> None:  # type: ignore[no-untyped-def]
    pc = climate
    assert pc.times.tolist() == [-118_050.0, -58_050.0, 1950.0]
    # uniform slices: exact values everywhere (land means and the nearest fill)
    assert np.allclose(pc.at("temperature", -118_050.0), 10.0)
    assert np.allclose(pc.at("temperature", -88_050.0), 5.0)
    assert np.allclose(pc.at("temperature", -58_050.0 + 0.25 * 60_000), 5.0)
    assert np.allclose(pc.at("precipitation", -28_050.0), 650.0)
    # held before the first and after the last slice
    assert np.allclose(pc.at("temperature", -120_000.0), 10.0)
    assert np.allclose(pc.at("temperature", 2000.0), 20.0)
    assert np.allclose(pc.at("precipitation_warmest_quarter", 1950.0), 200.0)
    assert np.allclose(pc.at(NPP_BIOME4, -50_000.0), 400.0)
    # sampling at points (P1 on the mesh) agrees
    v = pc.sample("temperature", -88_050.0, [[10.0, 45.0], [-100.0, -30.0]])
    assert np.allclose(v, 5.0)


def test_miami_from_interpolated_climate(climate) -> None:  # type: ignore[no-untyped-def]
    pc = climate
    t = -30_000.0
    expected = miami_npp(pc.at("precipitation", t), pc.at("temperature", t))
    assert np.allclose(pc.at(NPP_MIAMI, t), expected)
    # not the interpolation of the slices' Miami values (Miami is nonlinear)
    t0, t1 = -58_050.0, 1950.0
    w = (t - t0) / (t1 - t0)
    lerp = (1 - w) * pc.at(NPP_MIAMI, t0) + w * pc.at(NPP_MIAMI, t1)
    assert not np.allclose(lerp, expected)


def test_ice_masks(climate) -> None:  # type: ignore[no-untyped-def]
    pc = climate
    lat = unit_to_lonlat(pc.mesh.nodes)[:, 1]
    lon = unit_to_lonlat(pc.mesh.nodes)[:, 0]
    glacial = pc.at("ice_fraction", -58_050.0)
    assert np.all(glacial[lat > 60.0] == 1.0)
    assert np.all(glacial[(lat < 40.0) & (lat > -55.0)] == 0.0)
    assert np.all(glacial[lat < -60.0] == 1.0)  # Antarctica (south of the grid)
    now = pc.at("ice_fraction", 1950.0)
    assert np.all(now[(lat < 70.0) & (lat > -55.0)] == 0.0)
    assert np.all(now[lat > 85.0] == 1.0)
    # in between, the ice share is the linear mix of the slices
    mid = pc.at("ice_fraction", -28_050.0)
    assert np.allclose(mid, 0.5 * (glacial + now))
    assert np.all((mid >= 0.0) & (mid <= 1.0))
    # Beyer's land share: the strip is sea now, half of it shelf (land) in the glacial
    strip = (lon > 130.0) & (lon < 170.0) & (np.abs(lat) < 50.0)
    shelf = (lon > 129.0) & (lon < 141.0) & (np.abs(lat) < 50.0)
    assert strip.sum() >= 3
    assert shelf.sum() >= 3
    assert np.all(pc.at(BEYER_LAND, 1950.0)[strip] == 0.0)
    assert np.all(pc.at(BEYER_LAND, -58_050.0)[shelf] == 1.0)
    assert np.all(pc.at(BEYER_LAND, 1950.0)[shelf] == 0.0)
    # ice is uninhabitable land
    hab = habitable_fraction(pc.at(BEYER_LAND, -58_050.0), glacial)
    assert np.all(hab[lat > 60.0] == 0.0)
    assert np.allclose(habitable_fraction([1.0, 0.5, 0.0], [0.25, 1.0, 0.0]), [0.75, 0.0, 0.0])


def test_south_ice_switch(paths: DataPaths) -> None:
    mesh = icosphere(3)
    pc = build_palaeoclimate(
        mesh, "ico3", paths, layers=("ice_fraction",), miami=False, south_ice=False
    )
    on = build_palaeoclimate(mesh, "ico3", paths, layers=("ice_fraction",), miami=False)
    lat = unit_to_lonlat(mesh.nodes)[:, 1]
    assert (lat < -65.0).sum() >= 3
    assert np.all(pc.at("ice_fraction", 1950.0)[lat < -65.0] == 0.0)  # filled from the north
    assert pc.keys["ice_fraction"] != on.keys["ice_fraction"]


def test_cache_keys_and_determinism(paths: DataPaths, tmp_path: Path) -> None:
    mesh = icosphere(3)
    a = build_palaeoclimate(mesh, "ico3", paths)
    assert set(a.keys) == set(PALAEO_LAYERS)
    assert len(set(a.keys.values())) == len(PALAEO_LAYERS)
    for name, key in a.keys.items():
        f = paths.cache_dir("fields", f"palaeo-{name}-{key}.npz")
        assert f.is_file()
    # the same request reads the cache and gives the same values
    b = build_palaeoclimate(mesh, "ico3", paths)
    assert dict(b.keys) == dict(a.keys)
    for name in PALAEO_LAYERS:
        assert np.array_equal(a.at(name, -40_000.0), b.at(name, -40_000.0))
    # another mesh identity, other keys
    c = build_palaeoclimate(mesh, "other", paths, layers=("temperature",), miami=False)
    assert c.keys["temperature"] != a.keys["temperature"]
    # an independent build (another cache) writes the same bytes under the same keys
    other = DataPaths.under(tmp_path / "second")
    write_beyer(other, SINCE, _variables(), res=RES)
    d = build_palaeoclimate(mesh, "ico3", other)
    assert dict(d.keys) == dict(a.keys)
    for name, key in a.keys.items():
        x = read_arrays(paths.cache_dir("fields", f"palaeo-{name}-{key}.npz"))
        y = read_arrays(other.cache_dir("fields", f"palaeo-{name}-{key}.npz"))
        for k in x:
            assert np.array_equal(x[k], y[k])


def test_rejects_bad_requests(paths: DataPaths) -> None:
    mesh = icosphere(2)
    with pytest.raises(ValueError, match="unknown"):
        build_palaeoclimate(mesh, "m", paths, layers=("wind",))
    with pytest.raises(ValueError, match="npp_miami needs"):
        build_palaeoclimate(mesh, "m", paths, layers=("temperature",))


def test_nearest_fill() -> None:
    nodes = np.array([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0], [0.9, 0.1, 0]])
    nodes /= np.linalg.norm(nodes, axis=1)[:, None]
    out = nearest_fill(nodes, np.array([1.0, 2.0, 3.0, np.nan]))
    assert out.tolist() == [1.0, 2.0, 3.0, 1.0]
    with pytest.raises(ValueError, match="no finite"):
        nearest_fill(nodes, np.full(4, np.nan))


def test_cache_key_records_the_latitude_conversion(
    paths: DataPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``docs/p7-fix.md`` §9: the fields depend on the latitude conversion, so a new
    version of it gives new keys (the old entries stay, unused)."""
    import eranshahr.data.palaeoclimate as pc_mod
    from eranshahr.space.sphere import LATITUDE_VERSION

    assert LATITUDE_VERSION == 2
    mesh = icosphere(3)
    a = build_palaeoclimate(mesh, "ico3", paths, layers=("temperature",), miami=False)
    monkeypatch.setattr(pc_mod, "LATITUDE_VERSION", LATITUDE_VERSION + 1)
    b = build_palaeoclimate(mesh, "ico3", paths, layers=("temperature",), miami=False)
    assert a.keys["temperature"] != b.keys["temperature"]
    assert paths.cache_dir("fields", f"palaeo-temperature-{a.keys['temperature']}.npz").is_file()
