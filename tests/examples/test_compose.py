"""The three examples as installed plugins: discovered through entry points, composed by
name with the core's ``roads`` in one world.

``examples_installed`` installs the examples the way a third-party package is installed:
it writes a minimal ``eranshahr_examples-0.0.0.dist-info`` (``METADATA`` and an
``entry_points.txt`` built from each module's ``ENTRY_POINTS``) into a temporary
directory on ``sys.path``. ``importlib.metadata`` then discovers it like any installed
distribution, so the core resolves ``"wall"``, ``"walls"``, ``"dams"``, ... through its
*entry-point* path, with no in-process registration and no change to the core.
"""

from collections.abc import Mapping
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
from numpy.typing import NDArray

import examples.canals
import examples.dams
import examples.walls
from eranshahr import plugins
from eranshahr.features.base import (
    Effect,
    EffectContext,
    FeatureKind,
    FeatureLayer,
    apply_effects,
    apply_routing_effects,
    effect_order_graph,
    feature_kind,
    load_effects,
)
from eranshahr.features.ids import feature_id
from eranshahr.features.network import COST_FACTOR, NetworkLayer
from eranshahr.features.spline import Polyline
from eranshahr.layers.base import Points
from eranshahr.layers.layerset import LayerSet
from eranshahr.layers.names import CROP_YIELD, ELEVATION, WATER_AVAILABILITY
from eranshahr.mesh.fields import MeshField, MeshFieldLayer
from eranshahr.mesh.spec import rectangle_mesh
from eranshahr.space.routing import RoutingGraph
from examples.canals import CanalLayer
from examples.dams import HEIGHT, DamLayer
from examples.walls import Gate, Wall, WallLayer

MODULES = (examples.walls, examples.dams, examples.canals)
DISTRIBUTION = "eranshahr-examples"


def entry_points_txt(tables: list[Mapping[str, Mapping[str, str]]]) -> str:
    """The ``entry_points.txt`` of a distribution providing every table in ``tables``."""
    groups: dict[str, dict[str, str]] = {}
    for table in tables:
        for group, entries in table.items():
            groups.setdefault(group, {}).update(entries)
    lines: list[str] = []
    for group in sorted(groups):
        lines.append(f"[{group}]")
        lines += [f"{name} = {ref}" for name, ref in sorted(groups[group].items())]
        lines.append("")
    return "\n".join(lines)


@pytest.fixture
def examples_installed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    info = tmp_path / "eranshahr_examples-0.0.0.dist-info"
    info.mkdir()
    (info / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: {DISTRIBUTION}\nVersion: 0.0.0\n", encoding="utf-8"
    )
    (info / "entry_points.txt").write_text(
        entry_points_txt([m.ENTRY_POINTS for m in MODULES]), encoding="utf-8"
    )
    monkeypatch.syspath_prepend(str(tmp_path))


# -------------------------------------------------------------------- entry points


@pytest.mark.usefixtures("examples_installed")
@pytest.mark.parametrize("module", MODULES, ids=lambda m: m.__name__)
def test_examples_are_discovered_as_an_installed_distribution(module: ModuleType) -> None:
    table = module.ENTRY_POINTS
    assert set(table) == {plugins.FEATURES, plugins.EFFECTS}
    for group, entries in table.items():
        found = {info.name: info for info in plugins.describe(group)}
        for name, reference in entries.items():
            info = found[name]
            assert info.origin == "entry point"
            assert info.distribution == DISTRIBUTION
            assert info.reference == reference
    (kind_name,) = table[plugins.FEATURES]
    assert isinstance(feature_kind(kind_name), FeatureKind)
    (effect_name,) = table[plugins.EFFECTS]
    (effect,) = load_effects([effect_name])
    assert isinstance(effect, Effect)
    assert effect.name == effect_name


def test_without_installation_the_names_are_unknown() -> None:
    for module in MODULES:
        for group, entries in module.ENTRY_POINTS.items():
            for name in entries:
                assert name not in plugins.names(group)


# ------------------------------------------------------------------- one world

SIDE = 100_000.0
MESH = rectangle_mesh((0.0, 0.0, SIDE, SIDE), 20, 20)
T = 600.0
WALL_X = 52_500.0
P, Q = (10_000.0, 20_000.0), (90_000.0, 20_000.0)  # along the canal
A, B = (20_000.0, 50_000.0), (80_000.0, 50_000.0)  # along the road


def elevation(points: Points) -> NDArray[np.float64]:
    """A valley along y = 80 km, its floor rising eastward (gentle: the mesh is coarse)."""
    out: NDArray[np.float64] = 100.0 + 0.002 * points[:, 0] + 0.004 * np.abs(points[:, 1] - 8e4)
    return out


def features(*, water_gate: bool) -> dict[str, FeatureLayer]:
    a, b = feature_id("town", "a"), feature_id("town", "b")
    roads = NetworkLayer({a: A, b: B}, tol=1.0).add_edge(
        feature_id("road", "ab"), a, b, properties={COST_FACTOR: 0.2}
    )
    p, q = feature_id("lock", "p"), feature_id("lock", "q")
    canals = CanalLayer({p: P, q: Q}, tol=1.0).add_edge(
        feature_id("canal", "pq"), p, q, properties={COST_FACTOR: 0.1}
    )
    gates = [Gate((WALL_X, 50_000.0), 2_000.0)]  # where the road crosses
    if water_gate:
        gates.append(Gate((WALL_X, 20_000.0), 2_000.0))  # where the canal crosses
    line = Polyline([(WALL_X, -1_000.0), (WALL_X, 70_000.0)])  # stops short of the valley
    walls = WallLayer({feature_id("wall", "limes"): Wall(line, tuple(gates))}, tol=1.0)
    dam_axis = Polyline([(70_250.0, 60_000.0), (70_250.0, SIDE + 1_000.0)])
    dams = DamLayer(
        {feature_id("dam", "upper"): dam_axis},
        tol=1.0,
        properties={feature_id("dam", "upper"): {HEIGHT: 30.0}},
    )
    return {"roads": roads, "canals": canals, "walls": walls, "dams": dams}


def layers() -> LayerSet:
    def constant(name: str, value: float) -> MeshFieldLayer:
        return MeshFieldLayer.constant(name, MeshField(MESH, np.full(MESH.n_nodes, value)))

    elev = MeshFieldLayer.constant(ELEVATION.name, MeshField.from_function(MESH, elevation))
    return LayerSet.of(elev, constant(WATER_AVAILABILITY.name, 1.0), constant(CROP_YIELD.name, 2.0))


def graph() -> RoutingGraph:
    return RoutingGraph.from_mesh(MeshField(MESH, np.ones(MESH.n_nodes)))


@pytest.mark.usefixtures("examples_installed")
def test_all_examples_compose_by_name_with_the_core_roads() -> None:
    names = ["roads", "canals", "walls", "dams"]
    # the walls run last by declaration (after=CUT_AFTER), not by the accident of names
    order = effect_order_graph(names)
    assert order.ancestors("walls") == ("canals", "roads")
    assert {str(e) for e in order.edges} == {
        "canals -> walls (after, declared by 'walls')",
        "roads -> walls (after, declared by 'walls')",
    }
    for water_gate in (False, True):
        ctx = EffectContext(T, MESH, features(water_gate=water_gate), layers())
        g = apply_routing_effects(names, graph(), ctx)
        assert set(g.labels) == {"mesh", "roads", "roads.access", "canals", "canals.access"}
        # the road passes its gate; cross-country travel through that gate does too
        assert g.shortest_path(A, B).cost < 0.3 * 60_000.0
        by_canal = g.shortest_path(P, Q).cost
        if water_gate:
            assert by_canal == pytest.approx(0.1 * 80_000.0, rel=1e-6)
        else:  # the wall cut the canal: no boat crosses it
            assert by_canal > 5 * 0.1 * 80_000.0
            crossing = g.arcs_crossing([(WALL_X, -1_000.0), (WALL_X, 70_000.0)])
            assert "canals" not in {g.label_of(int(k)) for k in crossing}

        world = apply_effects(names, ctx)
        canal_side = np.array([[30_000.0, 21_000.0]])
        reservoir = np.array([[76_000.0, 80_000.0]])
        assert world[CROP_YIELD.name].values(T, canal_side)[0] == pytest.approx(3.0)
        assert world[WATER_AVAILABILITY.name].values(T, reservoir)[0] == pytest.approx(4.0)
        assert world[WATER_AVAILABILITY.name].sample(T, reservoir).provenance_at(0).latest.name == (
            "dams.dam:upper.reservoir"
        )
        assert world[ELEVATION.name] is ctx.layers[ELEVATION.name]  # walls/roads override nothing
