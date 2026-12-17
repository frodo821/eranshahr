"""Node-set units on the closed sphere (G5, ``features.node_units``) and the historical
timeline on them (``data.borders`` with node coordinates in longitude/latitude)."""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import pytest
import shapely

from eranshahr.core.provenance import Source, SourceKind
from eranshahr.data.borders import (
    CuratedEvent,
    HistoricalPlan,
    TimelineRow,
    ownership_timeline,
)
from eranshahr.features.ids import feature_id
from eranshahr.features.node_units import (
    NodeUnits,
    SeedSpacing,
    node_units,
    weighted_farthest_seeds,
)
from eranshahr.features.partition import PartitionLayer
from eranshahr.mesh.assembly import lumped_mass_vector
from eranshahr.mesh.fields import MeshField
from eranshahr.mesh.sphere import icosphere
from eranshahr.space.routing import RoutingGraph
from eranshahr.space.sphere import unit_to_lonlat
from eranshahr.state.borders import UNOWNED, replay
from eranshahr.state.polity import UnitShares

MESH = icosphere(3)  # 642 nodes, edges ~ 1,000 km
LONLAT = unit_to_lonlat(MESH.nodes)
GRAPH = RoutingGraph.from_mesh(MeshField(MESH, np.ones(MESH.n_nodes)))
# "land": a band of latitudes and a far island; water elsewhere
WATER = ~((np.abs(LONLAT[:, 1]) < 40) & (np.abs(LONLAT[:, 0]) < 100))
WATER[np.argmin(np.abs(LONLAT[:, 0] - 150) + np.abs(LONLAT[:, 1]))] = False  # an island


def _units() -> NodeUnits:
    seeds = weighted_farthest_seeds(
        MESH, ~WATER, np.ones(MESH.n_nodes), spacing=SeedSpacing(2.5e6, 2.5e6, stop=1.0)
    )
    return node_units(MESH, GRAPH, seeds, water=WATER)


def test_seeds_spacing_and_determinism() -> None:
    sp = SeedSpacing(2.0e6, 2.0e6, stop=1.0)
    a = weighted_farthest_seeds(MESH, ~WATER, np.zeros(MESH.n_nodes), spacing=sp)
    b = weighted_farthest_seeds(MESH, ~WATER, np.zeros(MESH.n_nodes), spacing=sp)
    assert np.array_equal(a, b)
    assert not WATER[a].any()
    x = MESH.nodes[a]
    d = 2 * MESH.radius * np.arcsin(np.clip(np.linalg.norm(x[:, None] - x[None], axis=2) / 2, 0, 1))
    np.fill_diagonal(d, np.inf)
    assert d.min() >= 2.0e6  # seeds at least the spacing apart
    land = np.flatnonzero(~WATER)  # every land node within the spacing of a seed
    dl = (
        2
        * MESH.radius
        * np.arcsin(np.clip(np.linalg.norm(MESH.nodes[land][:, None] - x[None], axis=2) / 2, 0, 1))
    )
    assert dl.min(axis=1).max() < 2.0e6
    # denser where the density is higher
    dense = weighted_farthest_seeds(
        MESH, ~WATER, np.full(MESH.n_nodes, 100.0), spacing=SeedSpacing(1.0e6, 2.0e6, stop=1.0)
    )
    assert len(dense) > len(a)


def test_priority_seeds_first_and_thinned() -> None:
    sp = SeedSpacing(2.0e6, 2.0e6, stop=1.0)
    land = np.flatnonzero(~WATER)
    first, near = int(land[0]), int(GRAPH.nearest_nodes(MESH.nodes[land[0]][None])[0])
    out = weighted_farthest_seeds(
        MESH, ~WATER, np.zeros(MESH.n_nodes), priority=[first, near], spacing=sp
    )
    assert out[0] == first
    assert list(out).count(first) == 1


def test_units_cover_every_node_once_and_shares_are_exact() -> None:
    u = _units()
    assert sorted(np.unique(u.labels).tolist()) == list(range(len(u.ids)))
    water_units = [f for f in u.ids if u.properties(f).get("water")]
    assert water_units  # the ocean is one (or more) water body units
    for f in water_units:
        assert WATER[u.nodes_of(f)].all()
    shares = UnitShares.of(u, MESH)
    s = shares.shares.toarray()
    assert set(np.unique(s).tolist()) <= {0.0, 1.0}
    assert np.array_equal(s.sum(axis=0), np.ones(MESH.n_nodes))
    mass = lumped_mass_vector(MESH)
    assert sum(u.area(f) for f in u.ids) == pytest.approx(float(mass.sum()), rel=1e-12)
    # units are connected over mesh edges (an island assigned to a far seed is its own piece)
    e = np.asarray(MESH.edges)
    for f in u.ids:
        nodes = set(u.nodes_of(f).tolist())
        if len(nodes) == 1:
            continue
        inside = [(a, b) for a, b in e.tolist() if a in nodes and b in nodes]
        seen, stack = {min(nodes)}, [min(nodes)]
        while stack:
            x = stack.pop()
            for a, b in inside:
                for p, q in ((a, b), (b, a)):
                    if p == x and q not in seen:
                        seen.add(q)
                        stack.append(q)
        assert seen == nodes, f


def test_adjacency_edges_and_geometry() -> None:
    u = _units()
    for eid, (a, b) in u.edges.items():
        assert u.edge_faces(eid) == (a, b)
        assert b in u.adjacency()[a]
        assert a in u.adjacency()[b]
    g = u.geometry(u.ids[0])
    assert isinstance(g, shapely.MultiPoint)
    assert len(shapely.get_coordinates(g)) == len(u.nodes_of(u.ids[0]))
    with pytest.raises(NotImplementedError):
        u.edge_polyline(1)
    assert u.geometry(u.ids[0]) is g  # one object per unit (state diffs compare by identity)
    assert u.boundary_edges() == ()


def test_locate_central_node_lengths_and_frontier_distance() -> None:
    """The border model's geometry on node sets (G6): a point's unit, a unit's central
    node, the median-dual boundary lengths and the distance to a frontier."""
    u = _units()
    # locate: every node's own coordinates find its unit
    k = u.locate(LONLAT)
    assert np.array_equal(k, u.labels)
    for f in u.ids:
        assert u.central_node(f) in set(u.nodes_of(f).tolist())
    shared, perimeter = u.shared_lengths()
    assert set(shared) == {(a, b) for a, b in u.edges.values()} | {
        (b, a) for a, b in u.edges.values()
    }
    for (a, b), v in shared.items():
        assert v > 0
        assert shared[(b, a)] == v
    for f in u.ids:  # the closed sphere: a unit's perimeter is all shared
        assert perimeter[f] == pytest.approx(sum(shared[(f, g)] for g in u.adjacency()[f]))
    # the dual boundary between two units: the sum
    # over the mesh edges whose ends lie in different units
    tri = MESH.triangles
    c = MESH.nodes[tri].mean(axis=1)
    total = 0.0
    for a_, b_ in ((0, 1), (1, 2), (2, 0)):
        i, j = tri[:, a_], tri[:, b_]
        m = 0.5 * (MESH.nodes[i] + MESH.nodes[j])
        cut = u.labels[i] != u.labels[j]
        total += float((MESH.radius * np.linalg.norm(m - c, axis=1))[cut].sum())
    assert sum(shared.values()) == pytest.approx(2 * total)  # keyed both ways
    # frontier distance: 0-ish next to the frontier, larger away, inf without contact
    a, b = next(iter(u.edges.values()))
    ia, ib = u.ids.index(a), u.ids.index(b)
    sa = np.zeros(len(u.ids), dtype=bool)
    sb = np.zeros(len(u.ids), dtype=bool)
    sa[ia], sb[ib] = True, True
    d = u.frontier_distance(sa, sb)
    near = np.concatenate([u.nodes_of(a), u.nodes_of(b)])
    assert np.isfinite(d).all()
    assert d[near].min() < 1.0e6  # icosphere(3) edges are about 1,000 km
    assert d.max() <= np.pi * MESH.radius
    far = [k for k, f in enumerate(u.ids) if f not in u.adjacency()[a] and f != a]
    sc = np.zeros(len(u.ids), dtype=bool)
    sc[far[0]] = True
    assert np.isinf(u.frontier_distance(sa, sc)).all()


def test_bad_labels() -> None:
    with pytest.raises(ValueError, match="one entry per node"):
        NodeUnits(MESH, np.zeros(3, dtype=np.intp), (feature_id("unit", "0"),))
    with pytest.raises(ValueError, match="without nodes"):
        NodeUnits(
            MESH,
            np.zeros(MESH.n_nodes, dtype=np.intp),
            (feature_id("unit", "0"), feature_id("unit", "1")),
        )


def _box(w: float, s: float, e: float, n: float) -> Any:
    return shapely.box(w, s, e, n)


def test_timeline_in_lonlat_replays_exactly() -> None:
    u = _units()
    layer = cast(PartitionLayer, u)
    a, b = feature_id("polity", "a"), feature_id("polity", "b")
    rows = (
        TimelineRow(a, -10, 49, _box(-100, -40, 0, 40)),
        TimelineRow(b, 0, 99, _box(0, -40, 100, 40)),
        TimelineRow(a, 50, 99, _box(-100, -40, 30, 40)),
    )
    weight = lumped_mass_vector(MESH) * (~WATER)
    tl = ownership_timeline(layer, MESH, rows, period=(0.0, 100.0), weight=weight, nodes=LONLAT)
    assert tl.breaks == (0.0, 50.0)
    owned = {p for o in tl.owners for p in o.values()}
    assert {a, b, UNOWNED} <= owned
    for f in u.ids:
        if u.properties(f).get("water"):
            assert all(o[f] == UNOWNED for o in tl.owners)
    event = CuratedEvent(
        "b keeps its west",
        50.0,
        60.0,
        _box(0, -40, 30, 40),
        None,
        Source(SourceKind.HISTORICAL, "test"),
        from_=(a,),
        operation="correction",
    )
    plan = HistoricalPlan(tl, (event,), layer, MESH, weight, nodes=LONLAT)
    hist = replay(plan.initial(), plan.changes(), t0=0.0, mesh=MESH)
    cur = plan.timeline()
    for k, t in enumerate(cur.breaks):
        assert dict(hist.at(t).owner) == dict(cur.owners[k])
