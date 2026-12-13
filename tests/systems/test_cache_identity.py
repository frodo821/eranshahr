"""The systems' caches are valid only for the very objects they were made from: an
``id`` reused by a later object (after the first is freed, or forced here) never hands
out the earlier object's result."""

from __future__ import annotations

import gc
import math
from typing import Any

import numpy as np
import pytest
from systems_support import MESH, make_world, run, uniform_population

import eranshahr.systems.common as common
from eranshahr.layers import FunctionLayer
from eranshahr.mesh.spec import rectangle_mesh
from eranshahr.systems import ProductionParams, ProductionSystem
from eranshahr.systems.common import Pin, cached
from eranshahr.systems.production import NAMES

STREAM = NAMES.index("stream")


class Owner:
    """A cache owner (weakly referable, hashed by identity)."""


class Dep:
    """A weakly referable dependency."""


class Rigid:
    """A dependency that cannot be referred to weakly (pinned strongly)."""

    __slots__ = ("v",)

    def __init__(self, v: int) -> None:
        self.v = v


def counting() -> tuple[list[int], Any]:
    calls: list[int] = []

    def make() -> int:
        calls.append(1)
        return len(calls)

    return calls, make


def test_cached_recomputes_for_another_object_with_the_same_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every dependency forced to the same ``id``: only identity tells them apart."""
    monkeypatch.setattr(common, "id", lambda _obj: 7, raising=False)
    owner = Owner()
    calls, make = counting()
    a, b = Dep(), Dep()
    assert cached(owner, "k", make, deps=(a,)) == 1
    assert cached(owner, "k", make, deps=(a,)) == 1  # same object: a hit
    assert cached(owner, "k", make, deps=(b,)) == 2  # same id, another object
    assert cached(owner, "k", make, deps=(a,)) == 3
    r, s = Rigid(1), Rigid(2)
    assert cached(owner, "r", make, deps=(r,)) == 4
    assert cached(owner, "r", make, deps=(r,)) == 4
    assert cached(owner, "r", make, deps=(s,)) == 5
    assert cached(owner, "n", make, deps=(None,)) == 6
    assert cached(owner, "n", make, deps=(None,)) == 6
    assert cached(owner, "n", make, deps=(a,)) == 7
    assert len(calls) == 7


def test_cached_after_a_freed_dependency_id_is_reused() -> None:
    """Free a dependency and make new ones until one takes its ``id`` (CPython reuses
    the memory at once): the new object gets a fresh value, and the dead entry is gone."""
    owner = Owner()
    calls, make = counting()
    a = Dep()
    old = id(a)
    assert cached(owner, "k", make, deps=(a,)) == 1
    del a
    gc.collect()
    assert common._caches[owner] == {}  # dropped with its dependency
    keep = []
    for _ in range(10_000):
        b = Dep()
        if id(b) == old:
            break
        keep.append(b)
    else:  # pragma: no cover - allocator dependent
        pytest.skip("no id reuse observed")
    assert cached(owner, "k", make, deps=(b,)) == 2
    assert len(calls) == 2


def test_pin() -> None:
    d, r = Dep(), Rigid(0)
    pd, pr, pn = Pin(d), Pin(r), Pin(None)
    assert all(pin.holds(obj) for pin, obj in ((pd, d), (pr, r), (pn, None)))
    assert not any(pin.holds(obj) for pin, obj in ((pd, Dep()), (pr, Rigid(0)), (pn, d)))
    del d
    gc.collect()
    assert pd.get() is None  # weak: dead
    del r
    assert pr.get().v == 0  # strong: kept alive, so its id cannot be reused


def stream_potential(world: Any) -> Any:
    p = ProductionParams(
        harvest_sd=0.0, stream_efficiency=0.3, seed_ratio=(math.inf,) * 9, fish_yield=0.0
    )
    sim = run(world, [ProductionSystem(p)], {"population": uniform_population(world, 1e-6)})
    return np.asarray(sim.state["livelihoods"].value.potential[STREAM])


def test_terrain_cache_follows_the_elevation_layer(monkeypatch: pytest.MonkeyPatch) -> None:
    """The flaky-test case: one mesh, two worlds whose elevation layers share an ``id``
    (forced). The streams follow each world's own slope, as on a fresh mesh."""
    monkeypatch.setattr(common, "id", lambda _obj: 7, raising=False)

    def world(mesh: Any, sign: float) -> Any:
        elev = FunctionLayer("elevation", lambda t, p: 1000.0 - sign * 0.019 * (p[:, 0] - 50e3))
        rain = FunctionLayer("precipitation", lambda t, p: np.where(p[:, 0] < 30e3, 600.0, 300.0))
        temp = FunctionLayer("temperature", lambda t, p: np.where(p[:, 0] < 30e3, 2.0, 18.0))
        return make_world(mesh, layers=[elev, rain, temp])

    west_high = stream_potential(world(MESH, 1.0))
    east_high = stream_potential(world(MESH, -1.0))  # the same mesh, a colliding layer
    fresh = rectangle_mesh((0.0, 0.0, 100_000.0, 50_000.0), 20, 10)
    np.testing.assert_array_equal(east_high, stream_potential(world(fresh, -1.0)))
    assert not np.array_equal(west_high, east_high)
