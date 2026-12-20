"""Plugin discovery and registration, shared by every extension point.

Each extension point is an entry-point *group*. A plugin is a named, zero-argument
**factory** (a function or a class) that returns the plugin object; what that object must
be depends on the group:

======================== ==================================================================
group                    the factory returns
======================== ==================================================================
eranshahr.mesh_backends  a ``eranshahr.mesh.backend.MeshBackend``
eranshahr.effects        a ``eranshahr.features.base.Effect``
eranshahr.features       a ``eranshahr.features.base.FeatureKind`` (kind name + layer class)
eranshahr.datasources    a ``eranshahr.data.source.DataSource``
eranshahr.systems        a ``eranshahr.engine.system.System``
eranshahr.livelihoods    a ``eranshahr.systems.livelihoods.Livelihood`` (a row of the
                         production system's livelihood table)
eranshahr.executors      a ``eranshahr.executors.Executor`` (where a script job runs)
======================== ==================================================================

Plugins come from three places, consulted in this order:

1. in-process registrations (:func:`register`), e.g. from a scenario, a notebook or a test;
2. installed distributions, via ``[project.entry-points."<group>"]`` in their metadata;
3. the plugins built into eranshahr itself (the ``builtin`` mesh backend, the ``roads``,
   ``rivers`` and ``irrigation`` effects, the ``partition``/``area``/``network``/``river``
   feature kinds, the ``beyer2020``/``chelsa``/``etopo``/``glorys12``/``grwl``/``hyde35``/
   ``hydrorivers``/``naturalearth``/``pleiades``/``reba2016`` data sources and the
   ``production``/``demography``/``local_exchange``/``migration``/``diffusion``/``trade``/
   ``polity``/``war`` systems, the livelihoods of the regional and global tables and the
   ``local`` executor).

A name provided by more than one installed distribution, or by a distribution and the
built-ins, is ambiguous and raises :class:`PluginError` when looked up. An in-process
registration may shadow an installed or built-in plugin only with ``replace=True``.
Lookups never cache objects: each :func:`create` calls the factory again.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from importlib.metadata import EntryPoint, entry_points
from typing import Final

__all__ = [
    "DATASOURCES",
    "EFFECTS",
    "EXECUTORS",
    "FEATURES",
    "GROUPS",
    "LIVELIHOODS",
    "MESH_BACKENDS",
    "SYSTEMS",
    "Factory",
    "PluginError",
    "PluginInfo",
    "create",
    "describe",
    "factory",
    "names",
    "register",
    "registered",
    "unregister",
]

MESH_BACKENDS: Final = "eranshahr.mesh_backends"
DATASOURCES: Final = "eranshahr.datasources"
SYSTEMS: Final = "eranshahr.systems"
FEATURES: Final = "eranshahr.features"
EFFECTS: Final = "eranshahr.effects"
LIVELIHOODS: Final = "eranshahr.livelihoods"
EXECUTORS: Final = "eranshahr.executors"
GROUPS: Final = frozenset(
    {MESH_BACKENDS, DATASOURCES, SYSTEMS, FEATURES, EFFECTS, LIVELIHOODS, EXECUTORS}
)

type Factory = Callable[[], object]
"""A zero-argument callable returning a plugin object."""

_BUILTINS: Final[dict[str, dict[str, str]]] = {
    MESH_BACKENDS: {"builtin": "eranshahr.mesh.builtin:BuiltinBackend"},
    DATASOURCES: {
        "beyer2020": "eranshahr.data.sources.beyer:Beyer2020",
        "chelsa": "eranshahr.data.sources.chelsa:ChelsaTrace21k",
        "etopo": "eranshahr.data.sources.etopo:Etopo2022",
        "glorys12": "eranshahr.data.sources.glorys:Glorys12Climatology",
        "grwl": "eranshahr.data.sources.grwl:Grwl",
        "hyde35": "eranshahr.data.sources.hyde:Hyde35",
        "hydrorivers": "eranshahr.data.sources.hydrorivers:HydroRivers",
        "naturalearth": "eranshahr.data.sources.naturalearth:NaturalEarth",
        "pleiades": "eranshahr.data.sources.pleiades:Pleiades",
        "reba2016": "eranshahr.data.sources.reba:Reba2016",
        "cliopatria": "eranshahr.data.sources.cliopatria:Cliopatria",
        "spratt2016": "eranshahr.data.sources.spratt:SprattLisiecki2016",
    },
    EXECUTORS: {"local": "eranshahr.executors:LocalExecutor"},
    EFFECTS: {
        "irrigation": "eranshahr.features.irrigation:IrrigationEffect",
        "rivers": "eranshahr.features.river:RiverEffect",
        "roads": "eranshahr.features.network:RoadEffect",
    },
    FEATURES: {
        "area": "eranshahr.features.base:area_kind",
        "network": "eranshahr.features.base:network_kind",
        "partition": "eranshahr.features.base:partition_kind",
        "river": "eranshahr.features.base:river_kind",
    },
    SYSTEMS: {
        "border_model": "eranshahr.systems.border_model:BorderModel",
        "borders": "eranshahr.systems.borders:BorderSystem",
        "crop_knowledge": "eranshahr.systems.agriculture:CropKnowledge",
        "demography": "eranshahr.systems.demography:DemographySystem",
        "diffusion": "eranshahr.systems.movement:Diffusion",
        "groups": "eranshahr.systems.groups:GroupsSystem",
        "local_exchange": "eranshahr.systems.movement:LocalExchange",
        "migration": "eranshahr.systems.movement:Migration",
        "polity": "eranshahr.systems.polity:PolitySystem",
        "production": "eranshahr.systems.production:ProductionSystem",
        "trade": "eranshahr.systems.trade:TradeSystem",
        "war": "eranshahr.systems.polity:WarSystem",
    },
    LIVELIHOODS: {
        name: f"eranshahr.systems.livelihoods:{name.upper()}"
        for name in (
            "rain",
            "canal",
            "stream",
            "qanat",
            "summer",
            "dates",
            "pastoral",
            "transhumant",
            "fish",
        )
    }
    | {
        name: f"eranshahr.systems.livelihoods_world:{name.upper()}"
        for name in ("paddy", "millet", "roots", "milpa", "andean", "hunter")
    },
}
"""Plugins shipped with eranshahr, as ``module:attribute`` references (imported lazily)."""

_registry: dict[str, dict[str, Factory]] = {group: {} for group in GROUPS}


class PluginError(LookupError):
    """A plugin is missing, ambiguous, or failed to load."""


@dataclass(frozen=True, slots=True)
class PluginInfo:
    """Where a plugin name resolves to (for diagnostics)."""

    group: str
    name: str
    origin: str
    """``"registered"``, ``"builtin"`` or ``"entry point"``."""
    reference: str
    """``module:attribute`` for entry points and built-ins; the factory's repr otherwise."""
    distribution: str | None = None


def _check_group(group: str) -> None:
    if group not in GROUPS:
        raise ValueError(f"unknown plugin group {group!r}; known: {sorted(GROUPS)}")


def _entry_points(group: str) -> dict[str, list[EntryPoint]]:
    found: dict[str, list[EntryPoint]] = {}
    for ep in entry_points(group=group):
        found.setdefault(ep.name, []).append(ep)
    return found


def _resolve(group: str, name: str) -> tuple[PluginInfo, Callable[[], Factory]]:
    """Where ``name`` comes from, and a thunk that loads its factory."""
    _check_group(group)
    if name in _registry[group]:
        fac = _registry[group][name]
        return PluginInfo(group, name, "registered", repr(fac)), lambda: fac

    eps = _entry_points(group).get(name, [])
    builtin = _BUILTINS.get(group, {}).get(name)
    if len(eps) + (builtin is not None) > 1:
        sources = [f"{ep.dist.name if ep.dist else '?'} ({ep.value})" for ep in eps]
        if builtin is not None:
            sources.append(f"eranshahr built-in ({builtin})")
        raise PluginError(f"plugin {name!r} in {group} is ambiguous: provided by {sources}")
    if eps:
        ep = eps[0]
        dist = ep.dist.name if ep.dist else None
        return PluginInfo(group, name, "entry point", ep.value, dist), lambda: _load(ep)
    if builtin is not None:
        ep = EntryPoint(name=name, value=builtin, group=group)
        return PluginInfo(group, name, "builtin", builtin, "eranshahr"), lambda: _load(ep)
    raise PluginError(f"no plugin {name!r} in {group}; available: {list(names(group))}")


def _load(ep: EntryPoint) -> Factory:
    try:
        obj = ep.load()
    except Exception as exc:
        raise PluginError(f"plugin {ep.name!r} in {ep.group} failed to load ({ep.value})") from exc
    if not callable(obj):
        raise PluginError(
            f"plugin {ep.name!r} in {ep.group} must resolve to a zero-argument factory, "
            f"got {type(obj).__name__}"
        )
    fac: Factory = obj
    return fac


def names(group: str) -> tuple[str, ...]:
    """Every plugin name available in ``group``, sorted (ambiguous names included)."""
    _check_group(group)
    found = set(_registry[group]) | set(_entry_points(group)) | set(_BUILTINS.get(group, {}))
    return tuple(sorted(found))


def describe(group: str) -> tuple[PluginInfo, ...]:
    """Where each unambiguous name in ``group`` resolves to, sorted by name."""
    infos = []
    for name in names(group):
        try:
            infos.append(_resolve(group, name)[0])
        except PluginError:
            continue
    return tuple(infos)


def factory(group: str, name: str) -> Factory:
    """The factory registered as ``name`` in ``group`` (loading its module if needed)."""
    return _resolve(group, name)[1]()


def create(group: str, name: str) -> object:
    """Call the factory of ``name`` in ``group`` and return the new plugin object."""
    fac = factory(group, name)
    try:
        return fac()
    except Exception as exc:
        raise PluginError(f"plugin {name!r} in {group}: factory raised") from exc


def register(group: str, name: str, fac: Factory, *, replace: bool = False) -> None:
    """Register ``fac`` as ``name`` in ``group`` for this process.

    Raises :class:`PluginError` if the name is already registered, installed or built in,
    unless ``replace`` is true (then this registration takes precedence).
    """
    _check_group(group)
    if not name or not name.strip() or name != name.strip():
        raise ValueError(f"invalid plugin name {name!r}")
    if not callable(fac):
        raise TypeError("a plugin factory must be callable")
    if not replace and name in names(group):
        raise PluginError(f"plugin {name!r} already exists in {group}; pass replace=True")
    _registry[group][name] = fac


def unregister(group: str, name: str) -> None:
    """Remove an in-process registration (installed and built-in plugins are unaffected)."""
    _check_group(group)
    try:
        del _registry[group][name]
    except KeyError:
        raise PluginError(f"plugin {name!r} is not registered in-process in {group}") from None


@contextmanager
def registered(group: str, name: str, fac: Factory, *, replace: bool = False) -> Iterator[None]:
    """Register ``fac`` for the duration of a ``with`` block, restoring the previous state."""
    _check_group(group)
    previous = _registry[group].get(name)
    register(group, name, fac, replace=replace)
    try:
        yield
    finally:
        if previous is None:
            _registry[group].pop(name, None)
        else:
            _registry[group][name] = previous
