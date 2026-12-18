"""Helpers shared by the built-in systems (state names, polity grouping, caches)."""

from __future__ import annotations

import weakref
from collections.abc import Callable, Hashable
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from eranshahr.engine.system import SystemContext
from eranshahr.state.borders import POLITY_STATE, UNOWNED, GroupedMembership, PolityState
from eranshahr.state.polity import Membership, PolityMembership, UnitShares

__all__ = [
    "CARRYING_CAPACITY",
    "CITY_REFERENCE",
    "FAMINE_THRESHOLD",
    "FOOD",
    "FOOD_CAPACITY",
    "FOOD_RATIO",
    "GARRISON",
    "GRANARY",
    "HARVEST",
    "KNOWN_CROPS",
    "LABOUR_SHARES",
    "LIVELIHOODS",
    "MILITARY_GRAIN",
    "MILITARY_STRENGTH",
    "MOBILIZABLE",
    "MOBILIZATION_WEIGHT",
    "MODEL_WARS",
    "POLITIES",
    "POLITY_STATE",
    "POPULATION",
    "SURPLUS",
    "TRADE_INCOME",
    "URBAN_PULL",
    "VITAL",
    "WARS_ENDED",
    "WAR_PRESSURE",
    "Pin",
    "cached",
    "membership",
    "polity_state",
    "regions",
    "seed_unit_shares",
    "unit_shares",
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
MILITARY_GRAIN: Final = "military_grain"
"""The grain the soldiers of each polity cost, kg/yr, by polity id (the polity system's
last value; written only with herder mobilisation, ``PolityParams.herder_mobilization``:
herders' soldiers live off their herds and cost no grain, so the pay is no longer
``soldier_cost`` times the soldiers). Without it readers take ``soldier_cost`` times the
soldiers."""
MOBILIZABLE: Final = "mobilizable"
"""The herders the polity system mobilises, for the border model's potential resistance
(``PolityParams.mobilizable``, ``BorderModelParams.holding_resistance``): a mapping with
``"herders"``, ``(N,)`` the herders of each node (persons; the nodes where herding is at
least ``herder_threshold`` of the farm labour, zeros without herder mobilisation) and
``"mu_h"``, the share of them under arms (``herder_mobilization``, 0 when off)."""
MOBILIZATION_WEIGHT: Final = "mobilization_weight"
"""``(N,)`` the share of each node's people a polity can raise (the border model's
``holding_mobilization``: ``κ_u`` on the nodes of new land not yet integrated, 1
elsewhere; also with ``holding_taxation``), read by the polity system with
``PolityParams.integrated_mobilization`` (the people raised) and
``PolityParams.integrated_taxation`` (the surplus taxed)."""
GARRISON: Final = "garrison"
"""The garrison each polity keeps in its new land, by polity id (strength units, as
``military_strength``): the border model's ``holding_garrison``, ``min(L, C)``; the polity
system with ``PolityParams.garrison_drain`` takes it out of ``military_strength``."""
WAR_PRESSURE: Final = "war_pressure"
"""War intensity felt at each node, 0..1, ``(N,)``."""
WARS_ENDED: Final = "wars_ended"
"""Wars the border model ended before their hook's end (P6d.2: peace by exhaustion), by
war name: the time of the peace. Absent without the border model."""
MODEL_WARS: Final = "model_wars"
"""Wars the border model starts itself between polities (P6d.2 B: a truce renewed), by
war name: the :class:`~eranshahr.state.polity.War` (from its start to the cap on its
length; its peace is in ``wars_ended``). Consumers treat them as war hooks. Absent
without the border model."""
TRADE_INCOME: Final = "trade_income"
"""Trade volume (exports + imports, kg grain-eq/yr) of each city, by city id."""
URBAN_PULL: Final = "urban_pull"
"""City mass (persons) at each city's node, ``(N,)`` (0 elsewhere)."""
CITY_REFERENCE: Final = "city_reference"
"""Hinterland population of each city at the start (trade's reference), by city id."""
VITAL: Final = "vital"
"""The demography's births and deaths of its last step per node (persons in the step): a
mapping with ``"births"`` and ``"deaths"`` (all causes), ``(N,)`` each. Written only with
``DemographyParams.vital_state`` (a record for the population groups, P7-5)."""
KNOWN_CROPS: Final = "known_crops"
"""The crop knowledge per node and key (P7-4: a
:class:`~eranshahr.systems.agriculture.KnownCrops`, written by
:class:`~eranshahr.systems.agriculture.CropKnowledge`; read by production with
``ProductionParams.crop_knowledge``)."""
POLITIES: Final = "polities"
"""Default name of the polity partition feature layer."""


class _Store(dict[Hashable, "_Entry"]):
    """An owner's entries (a ``dict`` subclass, so the entries' callbacks can refer to it
    weakly and not keep the owner alive)."""


_caches: weakref.WeakKeyDictionary[Any, _Store] = weakref.WeakKeyDictionary()

CACHE_ATTRIBUTE: Final = "_cached_store"
"""Attribute holding the entries of an owner whose class sets ``CACHE_ON_SELF = True``."""


def _store_of(owner: Any) -> _Store:
    """The owner's entries. Kept in a global weak-keyed table, except for owners whose
    class sets ``CACHE_ON_SELF`` (P6: border states, units layers): their entries live
    on the owner itself, because the cached values refer back to the owner (a
    membership to its state, unit shares to their layer). In the weak-keyed table such a
    value would keep its key alive forever; on the owner it is an ordinary cycle that the
    garbage collector frees with the owner. Such classes leave the attribute out when
    pickled."""
    if getattr(type(owner), "CACHE_ON_SELF", False):
        store: _Store | None = owner.__dict__.get(CACHE_ATTRIBUTE)
        if store is None:
            store = _Store()
            object.__setattr__(owner, CACHE_ATTRIBUTE, store)
        return store
    return _caches.setdefault(owner, _Store())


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

    def __reduce__(self) -> tuple[Any, tuple[object]]:
        """Pickled as a pin of the same object, without the callback (checkpoints,
        :mod:`eranshahr.engine.checkpoint`; a dead pin pickles as a pin of ``None``)."""
        return (Pin, (self.get(),))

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
    store = _store_of(owner)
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


def polity_state(ctx: SystemContext) -> PolityState | None:
    """The run's border state (``state.borders.POLITY_STATE``) if there is one and the
    system declared it (``optional``); else ``None``."""
    if POLITY_STATE in ctx.state:
        out: PolityState = ctx.state[POLITY_STATE]
        return out
    return None


def unit_shares(units: Any, mesh: Any) -> UnitShares:
    """The node shares of the units layer ``units`` on ``mesh``, cached on the layer
    (identity-pinned to the mesh): cut once per units layer, or seeded incrementally by
    :func:`seed_unit_shares`."""
    out: UnitShares = cached(
        units, ("unit_shares",), lambda: UnitShares.of(units, mesh), deps=(mesh,)
    )
    return out


def seed_unit_shares(shares: UnitShares) -> UnitShares:
    """Register ``shares`` (e.g. ``old.updated(new_units)``) as the shares of its layer, so
    :func:`unit_shares` returns it instead of cutting afresh (a border system calls this
    after a geometry change). An existing entry for that layer wins."""
    out: UnitShares = cached(shares.layer, ("unit_shares",), lambda: shares, deps=(shares.mesh,))
    return out


def membership(ctx: SystemContext, layer: str = POLITIES) -> PolityMembership | None:
    """The polities' node shares: with a border state (:func:`polity_state`), the
    polities of that state (``GroupedMembership``, cached on the state object; ``layer``
    must be the name of the layer the state replaces, ``PolityState.layer``, else
    ``ValueError``); otherwise the faces of the feature layer ``layer`` (``None`` if the
    world has none)."""
    state = polity_state(ctx)
    if state is not None:
        if layer != state.layer:
            raise ValueError(
                f"polities of layer {layer!r} asked for, but the run's border state replaces "
                f"{state.layer!r}: configure the system with {state.layer!r}"
            )
        grouped: GroupedMembership = cached(
            state,
            ("membership",),
            lambda: GroupedMembership(state, unit_shares(state.units, ctx.mesh)),
            deps=(ctx.mesh,),
        )
        return grouped
    feature = ctx.world.features.get(layer)
    if feature is None:
        return None
    out: Membership = cached(
        feature, ("membership",), lambda: Membership(feature, ctx.mesh), deps=(ctx.mesh,)
    )
    return out


def regions(ctx: SystemContext, layer: str = POLITIES) -> list[tuple[str, NDArray[np.intp]]]:
    """``(region id, nodes)`` for reporting: each polity's main nodes, or the whole
    domain as ``"domain"`` without a polity layer. With a border state, the nodes mostly
    in units of no polity are a last region ``"polity:none"`` (``UNOWNED``)."""
    m = membership(ctx, layer)
    if m is None:
        return [("domain", np.arange(ctx.mesh.n_nodes, dtype=np.intp))]
    out = [(str(f), m.nodes_of(f)) for f in m.ids]
    if isinstance(m, GroupedMembership):
        rest = m.unowned_nodes()
        if len(rest):
            out.append((str(UNOWNED), rest))
    return out
