"""Data paths and the deterministic product cache."""

import json
from pathlib import Path

import numpy as np
import pytest

from eranshahr.data import DataPaths
from eranshahr.data.cache import (
    KEY_LENGTH,
    SourceFile,
    cache_key,
    read_product,
    verify_product,
    write_arrays,
    write_product,
)
from eranshahr.data.paths import DATA_DIR_ENV
from eranshahr.data.sources.etopo import ETOPO_LICENCE


def test_default_paths_follow_the_environment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv(DATA_DIR_ENV, raising=False)
    assert DataPaths.default() == DataPaths(Path("data/raw"), Path("data/cache"))
    monkeypatch.setenv(DATA_DIR_ENV, str(tmp_path))
    paths = DataPaths.default()
    assert paths.raw == tmp_path / "raw"
    assert paths.cache == tmp_path / "cache"
    assert paths.raw_dir("chelsa", "a.tif") == tmp_path / "raw" / "chelsa" / "a.tif"
    assert not paths.raw.exists()  # nothing is created eagerly


def test_cache_key_is_canonical() -> None:
    a = cache_key({"source": "x", "bbox": [1.0, 2.0], "times": None})
    b = cache_key({"times": None, "bbox": (1.0, 2.0), "source": "x"})
    assert a == b
    assert len(a) == KEY_LENGTH
    assert cache_key({"source": "x", "bbox": [1.0, 2.5], "times": None}) != a


def test_arrays_are_written_deterministically(tmp_path: Path) -> None:
    arrays = {"b": np.arange(5.0), "a": np.ones((2, 3), dtype=np.float32)}
    write_arrays(tmp_path / "one.npz", arrays)
    write_arrays(tmp_path / "two.npz", dict(reversed(list(arrays.items()))))
    assert (tmp_path / "one.npz").read_bytes() == (tmp_path / "two.npz").read_bytes()
    with pytest.raises(TypeError, match="object"):
        write_arrays(tmp_path / "bad.npz", {"x": np.array([None])})


def test_product_round_trip_and_verification(tmp_path: Path) -> None:
    raw = tmp_path / "raw.bin"
    raw.write_bytes(b"hello")
    spec = {"source": "s", "version": "1", "variable": "v", "bbox": [0, 0, 1, 1]}
    product = write_product(
        tmp_path / "cache",
        "v",
        spec,
        {"values": np.arange(3.0)},
        licence=ETOPO_LICENCE,
        provenance="made up",
        source_files=[SourceFile.of(raw, tmp_path)],
        attrs={"units": "m"},
    )
    again = read_product(tmp_path / "cache", "v", spec)
    assert again is not None
    assert again.key == product.key
    assert again.licence == ETOPO_LICENCE
    assert again.provenance == "made up"
    assert again.attrs == {"units": "m"}
    sidecar = json.loads(product.sidecar.read_text())
    assert sidecar["source_files"][0]["name"] == "raw.bin"
    assert sidecar["source_files"][0]["sha256"].startswith("2cf24dba")  # sha256("hello")
    assert verify_product(again)
    np.testing.assert_array_equal(again.arrays()["values"], np.arange(3.0))
    assert read_product(tmp_path / "cache", "v", {**spec, "variable": "w"}) is None
    write_arrays(product.path, {"values": np.zeros(3)})  # tampered
    assert not verify_product(product)
