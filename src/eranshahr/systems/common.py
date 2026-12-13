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
    "FOOD_RATIO",
    "GRANARY",
    "HARVEST",
    "LIVELIHOODS",
    "MILITARY_STRENGTH",
    "POLITIES",
    "POPULATION",
    "SURPLUS",
    "TRADE_INCOME",
    "URBAN_PULL",
    "WAR_PRESSURE",
    "cached",
    "membership",
    "regions",
]

POPULATION: Final = "population"
"""Persons per mesh node, ``(N,)`` (the population density field is ``population /
mass``)."""
CARRYING_CAPACITY: Final = "carrying_capacity"
"""The subsistence population ``K*`` per node: the persons whose food per head is the
need in an average year (a diagnostic of production), ``(N,)``."""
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

_caches: weakref.WeakKeyDictionary[Any, dict[Hashable, Any]] = weakref.WeakKeyDictionary()


def cached(owner: Any, key: Hashable, make: Callable[[], Any]) -> Any:
    """``make()`` cached on ``owner`` (an object kept alive by the run, e.g. a feature
    layer or a routing graph) under ``key``."""
    store = _caches.setdefault(owner, {})
    if key not in store:
        store[key] = make()
    return store[key]


def membership(ctx: SystemContext, layer: str = POLITIES) -> Membership | None:
    """The node shares of the polity layer ``layer`` (``None`` if the world has none)."""
    feature = ctx.world.features.get(layer)
    if feature is None:
        return None
    out: Membership = cached(
        feature, ("membership", id(ctx.world.mesh)), lambda: Membership(feature, ctx.mesh)
    )
    return out


def regions(ctx: SystemContext, layer: str = POLITIES) -> list[tuple[str, NDArray[np.intp]]]:
    """``(region id, nodes)`` for reporting: each polity's main nodes, or the whole
    domain as ``"domain"`` without a polity layer."""
    m = membership(ctx, layer)
    if m is None:
        return [("domain", np.arange(ctx.mesh.n_nodes, dtype=np.intp))]
    return [(str(f), m.nodes_of(f)) for f in m.ids]
