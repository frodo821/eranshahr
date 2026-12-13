"""Helpers shared by the built-in systems (state names, polity grouping, caches)."""

from __future__ import annotations

import weakref
from collections.abc import Callable, Hashable
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from eranshahr.engine.system import SystemContext
from eranshahr.state.polity import Membership

__all__ = [
    "CARRYING_CAPACITY",
    "CITY_REFERENCE",
    "FAMINE_THRESHOLD",
    "FOOD",
    "FOOD_CAPACITY",
    "FOOD_RATIO",
    "GRANARY",
    "HARVEST",
    "LABOUR_SHARES",
    "LIVELIHOODS",
    "MILITARY_STRENGTH",
    "POLITIES",
    "POPULATION",
    "SURPLUS",
    "TRADE_INCOME",
    "URBAN_PULL",
    "WAR_PRESSURE",
    "Pin",
    "cached",
    "membership",
    "regions",
]

POPULATION: Final = "population"
"""Persons per mesh node, ``(N,)`` (the population density field is ``population /
mass``)."""
CARRYING_CAPACITY: Final = "carrying_capacity"
"""The subsistence population ``K*`` per node: the persons whose food per head is the
need in an average year with labour at equal marginal products (a diagnostic of
production, written every ``capacity_interval`` years), ``(N,)``."""
FOOD_CAPACITY: Final = "food_capacity"
"""The persons a node's food would feed at the need in an average year, estimated each
year from its food per person (one Newton step toward the subsistence population with
the current labour shares), ``(N,)``. ``population / food_capacity`` is the population
pressure of local exchange and migration (above 1: food per person below the need)."""
LABOUR_SHARES: Final = "labour_shares"
"""Shares of each node's farm labour per livelihood, ``(N, K)`` (columns in the order of
``systems.production.NAMES``; summing to 1 over the livelihoods a node has)."""
LIVELIHOODS: Final = "livelihoods"
"""Production by livelihood (a ``Livelihoods``: land potential, labour, output, wage,
urban and non-farm persons, the subsistence population, exports and imports)."""
FOOD: Final = "food"
"""Grain equivalent eaten this year by the people of each node, kg/yr, ``(N,)``."""
FOOD_RATIO: Final = "food_ratio"
"""``food / (need * population)`` per node, ``(N,)`` (large where nobody lives)."""
SURPLUS: Final = "surplus"
"""The state's grain per node handed to the polity: the rent left after feeding the
non-farm people, the cities and the granaries, kg/yr, ``(N,)``. The polity pays its
soldiers from it and exports the rest."""
GRANARY: Final = "granary"
"""Grain in store per node (state and temple granaries), kg, ``(N,)``."""
FAMINE_THRESHOLD: Final = 0.8
"""The food ratio below which people starve and flee (demography and migration share
it; a scenario passes one ``Param`` to both)."""
HARVEST: Final = "harvest"
"""The drivers of this year's harvest (:class:`~eranshahr.systems.production.Harvest`)."""
MILITARY_STRENGTH: Final = "military_strength"
"""Military strength by polity id (the polity system's last value)."""
WAR_PRESSURE: Final = "war_pressure"
"""War intensity felt at each node, 0..1, ``(N,)``."""
TRADE_INCOME: Final = "trade_income"
"""Trade volume (exports + imports, kg grain-eq/yr) of each city, by city id."""
URBAN_PULL: Final = "urban_pull"
"""City mass (persons) at each city's node, ``(N,)`` (0 elsewhere)."""
CITY_REFERENCE: Final = "city_reference"
"""Hinterland population of each city at the start (trade's reference), by city id."""
POLITIES: Final = "polities"
"""Default name of the polity partition feature layer."""


class _Store(dict[Hashable, "_Entry"]):
    """An owner's entries (a ``dict`` subclass, so the entries' callbacks can refer to it
    weakly and not keep the owner alive)."""


_caches: weakref.WeakKeyDictionary[Any, _Store] = weakref.WeakKeyDictionary()


class Pin:
    """A reference to an object that is valid only while that very object lives: a weak
    reference when the object allows one, else a strong one (which keeps it alive, so
    its ``id`` cannot be reused). ``None`` pins ``None``."""

    __slots__ = ("_ref", "_strong")

    def __init__(self, obj: object, callback: Callable[[Any], None] | None = None) -> None:
        self._strong: object = None
        self._ref: weakref.ref[Any] | None = None
        if obj is None:
            return
        try:
            self._ref = weakref.ref(obj, callback)
        except TypeError:
            self._strong = obj

    def get(self) -> Any:
        """The pinned object, or ``None`` once it is dead (or if it was ``None``)."""
        return self._ref() if self._ref is not None else self._strong

    def holds(self, obj: object) -> bool:
        """Whether ``obj`` is the pinned object itself (``is``), alive."""
        return self.get() is obj


class _Entry:
    __slots__ = ("pins", "value")

    def __init__(self, pins: tuple[Pin, ...], value: Any) -> None:
        self.pins = pins
        self.value = value


def cached(
    owner: Any, key: Hashable, make: Callable[[], Any], deps: tuple[object, ...] = ()
) -> Any:
    """``make()`` cached on ``owner`` (an object kept alive by the run, e.g. a feature
    layer or a routing graph) under ``key``, valid only for the very objects ``deps``
    (other layers, worlds, meshes, features ``make`` reads besides ``owner``).

    The entry pins each dependency (:class:`Pin`) and is made again if any of them is no
    longer the same object (``is``): an ``id`` alone is not enough, as a freed object's
    ``id`` is reused by the next one (a later test's elevation layer, an ensemble
    member's world on the same mesh) and the cache would hand out another object's
    result. An entry is dropped when a weakly pinned dependency dies. Values equal by
    ``key`` but made for different dependencies are kept side by side."""
    store = _caches.setdefault(owner, _Store())
    full = (key, tuple(id(d) for d in deps))
    entry = store.get(full)
    if entry is not None and all(pin.holds(d) for pin, d in zip(entry.pins, deps, strict=True)):
        return entry.value
    store_ref = weakref.ref(store)

    def drop(_: Any) -> None:
        live = store_ref()
        if live is not None and live.get(full) is fresh:
            del live[full]

    fresh = _Entry((), None)
    fresh.pins = tuple(Pin(d, drop) for d in deps)
    fresh.value = make()
    store[full] = fresh
    return fresh.value


def membership(ctx: SystemContext, layer: str = POLITIES) -> Membership | None:
    """The node shares of the polity layer ``layer`` (``None`` if the world has none)."""
    feature = ctx.world.features.get(layer)
    if feature is None:
        return None
    out: Membership = cached(
        feature, ("membership",), lambda: Membership(feature, ctx.mesh), deps=(ctx.mesh,)
    )
    return out


def regions(ctx: SystemContext, layer: str = POLITIES) -> list[tuple[str, NDArray[np.intp]]]:
    """``(region id, nodes)`` for reporting: each polity's main nodes, or the whole
    domain as ``"domain"`` without a polity layer."""
    m = membership(ctx, layer)
    if m is None:
        return [("domain", np.arange(ctx.mesh.n_nodes, dtype=np.intp))]
    return [(str(f), m.nodes_of(f)) for f in m.ids]
