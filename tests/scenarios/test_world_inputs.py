"""The global inputs' per-process caches and identity (no data; ``docs/p6-borders.md``
§13.26 4): the world inputs and the historical timeline are cached per resolved data
directories and read the timeline from the inputs' directories; an ensemble's inputs carry
the timeline's product key in the historical and model modes."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from eranshahr.data import DataPaths


def test_world_inputs_are_cached_per_data_directory(monkeypatch: Any, tmp_path: Any) -> None:
    from eranshahr.data.world_area import WORLD
    from eranshahr.data.world_water import WaterParams
    from scenarios import world

    here = DataPaths.under(tmp_path / "here")
    other = DataPaths.under(tmp_path / "other")
    cached = object()
    monkeypatch.setattr(
        world, "_INPUTS", {(*world.data_key(here), WORLD, WaterParams(), "rules"): cached}
    )

    def missing(config: Any, paths: DataPaths, **kw: Any) -> Any:
        raise FileNotFoundError(str(paths.raw))

    monkeypatch.setattr(world, "build_world_area", missing)
    assert world.world_inputs(paths=here) is cached
    # the same directories by another spelling
    assert world.world_inputs(data=str(tmp_path / "x" / ".." / "here")) is cached
    with pytest.raises(FileNotFoundError, match="other/raw"):
        world.world_inputs(paths=other)
    with pytest.raises(FileNotFoundError, match="other/raw"):
        world.world_inputs(data=str(tmp_path / "other"))


def test_the_timeline_is_read_from_the_inputs_directories(monkeypatch: Any, tmp_path: Any) -> None:
    from scenarios import world_borders as wb
    from scenarios.world import data_key

    mesh = object()
    here = DataPaths.under(tmp_path / "here")
    other = DataPaths.under(tmp_path / "other")
    cached: Any = SimpleNamespace(units=SimpleNamespace(mesh=mesh))
    p = wb.UnitParams()
    monkeypatch.setattr(wb, "_HISTORY", {(id(mesh), p, *data_key(here)): cached})
    read: list[DataPaths] = []

    class Missing:
        version = "test"

        def extract(self, paths: DataPaths, *a: Any) -> Any:
            read.append(paths)
            raise FileNotFoundError(str(paths.raw))

    monkeypatch.setattr(wb, "Cliopatria", Missing)
    inputs: Any = SimpleNamespace(area=SimpleNamespace(mesh=mesh), paths=here)
    assert wb.world_history(inputs, p) is cached
    elsewhere: Any = SimpleNamespace(area=SimpleNamespace(mesh=mesh), paths=other)
    with pytest.raises(FileNotFoundError, match="other/raw"):
        wb.world_history(elsewhere, p)
    # the scenario reads the timeline its inputs were read with
    with pytest.raises(FileNotFoundError, match="other/raw"):
        wb.WorldHistorical(elsewhere).history()
    assert read == [other, other]


def test_the_ensemble_inputs_carry_the_timeline_key(monkeypatch: Any) -> None:
    from scenarios import world
    from scenarios import world_borders as wb
    from scenarios.world_model import WorldModelled

    seen: list[Any] = []

    def inputs(data: str | None = None, ranges: str = "rules") -> Any:
        seen.append(data)
        return SimpleNamespace(keys={"mesh": "m.npz"})

    monkeypatch.setattr(world, "world_inputs", inputs)
    monkeypatch.setattr(
        wb, "world_history", lambda inp, p=None, paths=None: SimpleNamespace(key="clio-1")
    )
    assert world.WorldMembers().inputs() == {"mesh": "m.npz"}
    assert world.WorldMembers(wb.WorldHistorical).inputs() == {
        "mesh": "m.npz",
        "timeline": "clio-1",
    }
    assert world.WorldMembers(WorldModelled, data="elsewhere").inputs()["timeline"] == "clio-1"
    assert seen[-1] == "elsewhere"
