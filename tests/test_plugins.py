"""Plugin discovery: entry points, built-ins, in-process registration."""

from pathlib import Path

import pytest

from eranshahr import plugins
from eranshahr.features.base import load_effects


class Dummy:
    pass


def test_groups_are_the_documented_ones() -> None:
    assert {
        "eranshahr.mesh_backends",
        "eranshahr.datasources",
        "eranshahr.systems",
        "eranshahr.features",
        "eranshahr.effects",
        "eranshahr.livelihoods",
        "eranshahr.executors",
    } == plugins.GROUPS
    with pytest.raises(ValueError, match="unknown plugin group"):
        plugins.names("eranshahr.nope")


def test_livelihoods_are_plugins() -> None:
    from eranshahr.systems.livelihoods import REGIONAL_LIVELIHOODS, Livelihood

    for lv in REGIONAL_LIVELIHOODS:
        obj = plugins.create(plugins.LIVELIHOODS, lv.name)
        assert isinstance(obj, Livelihood)
        assert obj is lv


def test_builtin_and_installed_backends_are_listed() -> None:
    names = plugins.names(plugins.MESH_BACKENDS)
    assert "builtin" in names
    assert "gmsh" in names  # the workspace plugin, via its entry point
    info = {i.name: i for i in plugins.describe(plugins.MESH_BACKENDS)}
    assert info["builtin"].origin == "builtin"
    assert info["builtin"].reference == "eranshahr.mesh.builtin:BuiltinBackend"
    assert "roads" in plugins.names(plugins.EFFECTS)


def test_register_create_unregister() -> None:
    plugins.register(plugins.SYSTEMS, "dummy", Dummy)
    try:
        assert "dummy" in plugins.names(plugins.SYSTEMS)
        a = plugins.create(plugins.SYSTEMS, "dummy")
        b = plugins.create(plugins.SYSTEMS, "dummy")
        assert isinstance(a, Dummy)
        assert a is not b  # each create calls the factory again
        with pytest.raises(plugins.PluginError, match="already exists"):
            plugins.register(plugins.SYSTEMS, "dummy", Dummy)
    finally:
        plugins.unregister(plugins.SYSTEMS, "dummy")
    assert "dummy" not in plugins.names(plugins.SYSTEMS)
    with pytest.raises(plugins.PluginError, match="no plugin 'dummy'"):
        plugins.create(plugins.SYSTEMS, "dummy")
    with pytest.raises(plugins.PluginError, match="not registered"):
        plugins.unregister(plugins.SYSTEMS, "dummy")


def test_registered_context_manager_shadows_only_with_replace() -> None:
    with pytest.raises(plugins.PluginError, match="already exists"):
        plugins.register(plugins.MESH_BACKENDS, "builtin", Dummy)
    with plugins.registered(plugins.MESH_BACKENDS, "builtin", Dummy, replace=True):
        assert isinstance(plugins.create(plugins.MESH_BACKENDS, "builtin"), Dummy)
        info = {i.name: i for i in plugins.describe(plugins.MESH_BACKENDS)}["builtin"]
        assert info.origin == "registered"
    assert not isinstance(plugins.create(plugins.MESH_BACKENDS, "builtin"), Dummy)


def test_bad_registrations() -> None:
    with pytest.raises(ValueError, match="invalid plugin name"):
        plugins.register(plugins.EFFECTS, " x", Dummy)
    with pytest.raises(TypeError):
        plugins.register(plugins.EFFECTS, "x", 42)  # type: ignore[arg-type]


def test_factory_errors_are_wrapped() -> None:
    def broken() -> object:
        raise RuntimeError("boom")

    with plugins.registered(plugins.FEATURES, "broken", broken):
        with pytest.raises(plugins.PluginError, match="factory raised") as info:
            plugins.create(plugins.FEATURES, "broken")
        assert isinstance(info.value.__cause__, RuntimeError)


# --------------------------------------------------------------------- ambiguity


def _install(root: Path, dist: str, effects: dict[str, str]) -> None:
    """Write a minimal installed distribution providing ``effects`` (name -> reference)."""
    info = root / f"{dist}-0.0.0.dist-info"
    info.mkdir()
    (info / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: {dist}\nVersion: 0.0.0\n", encoding="utf-8"
    )
    lines = [f"[{plugins.EFFECTS}]", *(f"{k} = {v}" for k, v in sorted(effects.items()))]
    (info / "entry_points.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


@pytest.fixture
def two_distributions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``dist_a`` provides ``roads`` (clashing with the built-in) and ``twin``;
    ``dist_b`` provides ``twin`` too; ``dist_b`` alone provides ``solo``."""
    _install(tmp_path, "dist_a", {"roads": "test_plugins:Dummy", "twin": "test_plugins:Dummy"})
    _install(tmp_path, "dist_b", {"twin": "test_plugins:Dummy", "solo": "test_plugins:Dummy"})
    monkeypatch.syspath_prepend(str(tmp_path))


@pytest.mark.usefixtures("two_distributions")
@pytest.mark.parametrize(
    ("name", "providers"),
    [("twin", ["dist_a", "dist_b"]), ("roads", ["dist_a", "eranshahr built-in"])],
)
def test_a_name_from_two_providers_is_ambiguous(name: str, providers: list[str]) -> None:
    group = plugins.EFFECTS
    for lookup in (plugins.factory, plugins.create):
        with pytest.raises(plugins.PluginError, match="ambiguous") as info:
            lookup(group, name)
        for p in providers:
            assert p in str(info.value)
    with pytest.raises(plugins.PluginError, match="ambiguous"):
        load_effects([name])
    assert name in plugins.names(group)  # listed ...
    assert name not in {i.name for i in plugins.describe(group)}  # ... but not resolved
    solo = {i.name: i for i in plugins.describe(group)}["solo"]  # unambiguous still works
    assert (solo.origin, solo.distribution) == ("entry point", "dist_b")
    with pytest.raises(plugins.PluginError, match="already exists"):
        plugins.register(group, name, Dummy)


@pytest.mark.usefixtures("two_distributions")
@pytest.mark.parametrize("name", ["twin", "roads"])
def test_an_in_process_registration_resolves_an_ambiguous_name(name: str) -> None:
    group = plugins.EFFECTS
    with plugins.registered(group, name, Dummy, replace=True):
        assert isinstance(plugins.create(group, name), Dummy)
        assert {i.name: i for i in plugins.describe(group)}[name].origin == "registered"
    plugins.register(group, name, Dummy, replace=True)
    try:
        assert isinstance(plugins.create(group, name), Dummy)
    finally:
        plugins.unregister(group, name)
    with pytest.raises(plugins.PluginError, match="ambiguous"):
        plugins.create(group, name)


def test_builtin_systems_are_plugins() -> None:
    from eranshahr.engine import System, load_systems

    names = plugins.names(plugins.SYSTEMS)
    expected = {
        "production",
        "demography",
        "local_exchange",
        "migration",
        "diffusion",
        "trade",
        "polity",
        "war",
    }
    assert expected <= set(names)
    systems = load_systems(sorted(expected))
    assert all(isinstance(s, System) for s in systems)
    assert {s.name for s in systems} == expected
