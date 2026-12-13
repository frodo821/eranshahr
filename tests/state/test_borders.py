"""Border state (P6a/b): ownership, operations and replay, incremental unit shares, and
the polities' grouped membership."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse
import scipy.sparse.linalg
import shapely
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from eranshahr.core.provenance import Source, SourceKind
from eranshahr.features.border_ops import displaced
from eranshahr.features.ids import FeatureId, feature_id
from eranshahr.features.partition import PartitionLayer
from eranshahr.features.topology import TopologyError
from eranshahr.features.units import units_from_seeds
from eranshahr.mesh.fields import MeshField
from eranshahr.mesh.spec import rectangle_mesh
from eranshahr.space.chart import IdentityChart
from eranshahr.space.routing import RoutingGraph
from eranshahr.state.borders import (
    UNOWNED,
    BorderChange,
    BorderHistory,
    EndPolity,
    FoundPolity,
    GroupedMembership,
    MergeUnits,
    MovePoints,
    Occupy,
    PolityRecord,
    PolityState,
    Release,
    SetPolityProperties,
    SplitUnit,
    Transfer,
    apply_change,
    frontier_edges,
    ownership_matrix,
    replay,
    state_diff,
)
from eranshahr.state.polity import REFRESH_EVERY, Membership, UnitShares

MESH = rectangle_mesh((0.0, 0.0, 100_000.0, 80_000.0), 20, 16)
GRAPH = RoutingGraph.from_mesh(MeshField(MESH, np.ones(MESH.n_nodes)))
SEEDS = [
    (15_000.0, 15_000.0),
    (15_000.0, 60_000.0),
    (50_000.0, 40_000.0),
    (85_000.0, 15_000.0),
    (85_000.0, 65_000.0),
]
UNITS = units_from_seeds(MESH, GRAPH, SEEDS, tol=1.0, simplify=2000.0)
U = UNITS.ids
A, B, C = (feature_id("polity", k) for k in "abc")
SRC = Source(SourceKind.OVERRIDE, "test", "")


def initial() -> PolityState:
    owner = {U[0]: A, U[1]: A, U[2]: A, U[3]: B, U[4]: B}
    return PolityState(UNITS, owner, owner, {A: PolityRecord(A), B: PolityRecord(B)})


def change(t: float, *ops: object, name: str = "") -> BorderChange:
    return BorderChange(t, tuple(ops), SRC, "test", name=name)  # type: ignore[arg-type]


def cut_across(layer: PartitionLayer, unit: FeatureId) -> np.ndarray:
    """End points of a north-south cut through ``unit`` at its centroid (the longest
    piece of the line inside it)."""
    poly = layer.geometry(unit)
    x = poly.centroid.x
    _, miny, _, maxy = poly.bounds
    inside = shapely.intersection(shapely.LineString([(x, miny - 1.0), (x, maxy + 1.0)]), poly)
    pieces = list(getattr(inside, "geoms", [inside]))
    best = max(pieces, key=lambda g: g.length)
    return np.array(shapely.get_coordinates(best))[[0, -1]]


def interior_edge(layer: PartitionLayer) -> int:
    return max(
        (e for e in layer.edges if all(f is not None for f in layer.edge_faces(e))),
        key=lambda e: len(layer.edges[e].curve.control_points),
    )


# ----------------------------------------------------------------------------- state


def test_state_invariants_and_queries() -> None:
    s = initial()
    assert s.active == (A, B)
    assert s.units_of(A) == (U[0], U[1], U[2])
    o = ownership_matrix(s).toarray()
    assert o.shape == (2, 5)
    assert np.array_equal(o.sum(axis=0), np.ones(5))
    assert frontier_edges(s, A, B)
    assert frontier_edges(s, A, A) == ()
    with pytest.raises(ValueError, match="every unit"):
        PolityState(UNITS, {U[0]: A}, {U[0]: A}, {A: PolityRecord(A)})
    with pytest.raises(ValueError, match="unknown polity"):
        PolityState(UNITS, dict.fromkeys(U, C), dict.fromkeys(U, C), {A: PolityRecord(A)})
    owner = dict.fromkeys(U, A)
    with pytest.raises(ValueError, match="occupied_since"):
        PolityState(UNITS, owner, {**owner, U[0]: B}, {A: PolityRecord(A), B: PolityRecord(B)})


def test_ownership_operations() -> None:
    s = initial()
    s1 = apply_change(s, change(10.0, Occupy((U[2],), B)))
    assert s1.controller[U[2]] == B
    assert s1.owner[U[2]] == A
    assert s1.occupied_since == {U[2]: 10.0}
    assert s1.version == 1
    assert s.version == 0
    assert s1.units is s.units  # ownership never touches geometry
    s2 = apply_change(s1, change(12.0, Release((U[2],))))
    assert s2.controller[U[2]] == A
    assert not s2.occupied_since
    s3 = apply_change(s1, change(12.0, Transfer((U[2],), B, "conquest")))
    assert s3.owner[U[2]] == B == s3.controller[U[2]]
    assert not s3.occupied_since
    assert state_diff(s, s3) == frozenset({U[2]})
    rec = PolityRecord(C, {"tax_rate": 0.2})
    s4 = apply_change(s, change(20.0, FoundPolity(rec, (U[4],))))
    assert s4.polities[C].founded == 20.0
    assert s4.owner[U[4]] == C
    assert s4.property(C, "tax_rate") == 0.2
    s5 = apply_change(s4, change(21.0, SetPolityProperties(C, {"tax_rate": 0.3})))
    assert s5.property(C, "tax_rate") == 0.3
    with pytest.raises(ValueError, match="still holds"):
        apply_change(s4, change(30.0, EndPolity(C)))
    s6 = apply_change(s4, change(30.0, Transfer((U[4],), B), EndPolity(C)))
    assert s6.polities[C].ended == 30.0
    assert C not in s6.active
    with pytest.raises(ValueError, match="never reused"):
        apply_change(s6, change(31.0, FoundPolity(PolityRecord(C))))
    with pytest.raises(ValueError, match="ended"):
        apply_change(s6, change(31.0, Transfer((U[0],), C)))


def test_split_and_merge_keep_ownership() -> None:
    s = apply_change(initial(), change(5.0, Occupy((U[2],), B)))
    ends = cut_across(s.units, U[2])
    halves = (feature_id("unit", "w"), feature_id("unit", "e"))
    s1 = apply_change(s, change(6.0, SplitUnit(U[2], ends, halves)))
    assert U[2] not in s1.owner
    for h in halves:
        assert s1.owner[h] == A
        assert s1.controller[h] == B
        assert s1.occupied_since[h] == 5.0
    s2 = apply_change(s1, change(7.0, MergeUnits(*halves, new_id=U[2])))
    assert s2.owner[U[2]] == A
    assert s2.occupied_since[U[2]] == 5.0
    assert s2.units.area(U[2]) == pytest.approx(s.units.area(U[2]), rel=1e-9)
    with pytest.raises(ValueError, match="different owners"):
        apply_change(s, change(8.0, MergeUnits(U[0], U[3])))


def test_a_failing_change_is_not_applied_at_all() -> None:
    s = initial()
    e = interior_edge(s.units)
    pts = s.units.edges[e].curve.control_points
    bad = MovePoints(e, (1,), np.array([pts[1] + (500_000.0, 0.0)]))
    with pytest.raises((TopologyError, ValueError)):
        apply_change(s, change(1.0, Transfer((U[0],), B), bad))
    assert s.owner[U[0]] == A
    assert s.version == 0
    with pytest.raises(KeyError):
        apply_change(s, change(1.0, Transfer((feature_id("unit", "nope"),), B)))


def test_replay_is_deterministic_and_history_answers_queries() -> None:
    s = initial()
    e = interior_edge(s.units)
    moved = displaced(
        s.units, e, np.full(len(s.units.edges[e].curve.control_points) - 2, 3000.0), IdentityChart()
    )
    xy = moved.edges[e].curve.control_points[1:-1]
    ops = [
        change(10.0, Occupy((U[2],), B), name="raid"),
        change(5.0, MovePoints(e, tuple(range(1, len(xy) + 1)), xy), name="drift"),
        change(10.0, Transfer((U[2],), B), name="treaty"),  # same time: after the raid
    ]
    h1 = replay(s, ops, t0=0.0)
    h2 = replay(s, ops, t0=0.0)
    assert h1.times == h2.times == (0.0, 5.0, 10.0, 10.0)
    for a, b in zip(h1.states, h2.states, strict=True):
        assert dict(a.owner) == dict(b.owner)
        for f in a.units.ids:
            assert a.units.geometry(f).equals_exact(b.units.geometry(f), 0.0)
    assert h1.at(7.0).owner[U[2]] == A
    assert h1.latest.owner[U[2]] == B
    assert [c.name for c in h1.changes_between(0.0, 10.5)] == ["drift", "raid", "treaty"]
    assert {c.name for c in h1.changes_of(U[2])} >= {"raid", "treaty"}
    hu = h1.units_history()
    for f in U:  # rebuilt from the change log: equal, not the same objects
        assert hu.at(7.0).geometry(f).equals_exact(h1.at(7.0).units.geometry(f), 0.0)
    with pytest.raises(ValueError, match="before"):
        replay(s, [change(-1.0, Release((U[0],)))], t0=0.0)
    hist = BorderHistory.start(0.0, s).apply(ops[1])
    assert hist.latest.version == 1


# ----------------------------------------------------------------------------- shares


def test_unit_shares_of_faces_equal_membership_bit_for_bit() -> None:
    full = UnitShares.of(UNITS, MESH)
    m = Membership(UNITS, MESH)
    assert (full.shares != m.shares).nnz == 0
    state = PolityState.from_faces(UNITS)
    g = GroupedMembership(state, full)
    assert g.ids == m.ids
    assert (g.shares != m.shares).nnz == 0
    assert np.array_equal(g.main, m.main)
    pop = np.linspace(1.0, 2.0, MESH.n_nodes)
    assert dict(g.totals(pop)) == dict(m.totals(pop))
    for f in m.ids:
        assert np.array_equal(g.nodes_of(f), m.nodes_of(f))
    assert np.array_equal(g.node_property("tech"), m.node_property("tech"))


def test_grouped_membership_sums_the_units_and_conserves_population() -> None:
    s = initial()
    shares = UnitShares.of(s.units, MESH)
    g = GroupedMembership(s, shares)
    pop = 1.0 + MESH.nodes[:, 0] / 1e5
    tot = g.totals(pop)
    assert tot[A] + tot[B] == pytest.approx(float(np.dot(shares.shares.sum(axis=0).A1, pop)))
    s2 = apply_change(s, change(1.0, Transfer((U[2],), B)))
    g2 = GroupedMembership(s2, shares)  # same units: the same shares
    tot2 = g2.totals(pop)
    moved = float((shares.shares[U.index(U[2])] @ pop)[0])
    assert tot2[A] == pytest.approx(tot[A] - moved, rel=1e-12)
    assert tot2[B] == pytest.approx(tot[B] + moved, rel=1e-12)
    assert tot2[A] + tot2[B] == pytest.approx(tot[A] + tot[B], rel=1e-14)
    with pytest.raises(ValueError, match="another units layer"):
        GroupedMembership(s, UnitShares.of(PartitionLayer.from_mesh(MESH, A, tol=1.0), MESH))


def test_incremental_shares_match_a_full_cut() -> None:
    s = UnitShares.of(UNITS, MESH)
    e = interior_edge(UNITS)
    n = len(UNITS.edges[e].curve.control_points)
    moved = displaced(UNITS, e, np.linspace(-3000.0, 4000.0, n - 2), IdentityChart())
    inc = s.updated(moved)
    full = UnitShares.of(moved, MESH)
    assert inc.increments == 1
    assert abs(inc.weights - full.weights).max() <= 1e-12 * abs(full.weights).max()
    left, right = moved.edge_faces(e)
    for f in UNITS.ids:  # untouched faces keep their very rows
        if f not in (left, right):
            k = UNITS.ids.index(f)
            assert (inc.weights[k] != s.weights[k]).nnz == 0
    assert s.updated(UNITS) is s
    # after REFRESH_EVERY increments everything is cut afresh
    cur, layer = s, UNITS
    for k in range(REFRESH_EVERY):
        layer = displaced(layer, e, np.full(n - 2, 50.0 * (-1) ** k), IdentityChart())
        cur = cur.updated(layer)
    assert cur.increments < REFRESH_EVERY - 1
    ref = UnitShares.of(layer, MESH)
    assert abs(cur.weights - ref.weights).max() <= 1e-12 * abs(ref.weights).max()


def test_shares_of_new_faces_after_a_split() -> None:
    s = UnitShares.of(UNITS, MESH)
    st0 = PolityState.from_faces(UNITS)
    ends = cut_across(UNITS, U[2])
    new = apply_change(st0, change(1.0, SplitUnit(U[2], ends))).units
    inc = s.updated(new)
    full = UnitShares.of(new, MESH)
    assert inc.ids == full.ids
    assert abs(inc.weights - full.weights).max() <= 1e-12 * abs(full.weights).max()


@settings(max_examples=15, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    st.lists(st.tuples(st.integers(0, 10_000), st.floats(-4000.0, 4000.0)), min_size=1, max_size=6)
)
def test_frontier_drift_keeps_the_partition_valid_and_the_totals(
    moves: list[tuple[int, float]],
) -> None:
    """Random drift (whole edges pushed along their normals): every applied change keeps
    a valid partition of the domain (areas sum to the domain's), rejected ones change
    nothing, and the incrementally kept shares stay a partition of unity whose population
    totals are conserved."""
    state = initial()
    shares = UnitShares.of(state.units, MESH)
    edges = sorted(e for e in UNITS.edges if all(f is not None for f in UNITS.edge_faces(e)))
    pop = 1.0 + MESH.nodes[:, 1] / 1e5
    covered = shares.shares.sum(axis=0).A1
    total = float(covered @ pop)
    domain = sum(UNITS.area(f) for f in U)
    for k, (pick, amount) in enumerate(moves):
        e = edges[pick % len(edges)]
        n = len(state.units.edges[e].curve.control_points)
        if n <= 2:
            continue
        try:
            moved = displaced(state.units, e, np.full(n - 2, amount), IdentityChart())
        except TopologyError:
            continue
        xy = moved.edges[e].curve.control_points[1:-1]
        state = apply_change(state, change(float(k), MovePoints(e, tuple(range(1, n - 1)), xy)))
        shares = shares.updated(state.units)
        assert sum(state.units.area(f) for f in state.units.ids) == pytest.approx(domain, rel=1e-9)
        g = GroupedMembership(state, shares)
        tot = g.totals(pop)
        assert sum(tot.values()) == pytest.approx(total, rel=1e-12)
        assert np.allclose(shares.shares.sum(axis=0).A1, covered, rtol=0, atol=1e-12)
    ref = UnitShares.of(state.units, MESH)
    assert scipy.sparse.linalg.norm(
        shares.weights - ref.weights
    ) <= 1e-9 * scipy.sparse.linalg.norm(ref.weights)


def test_unit_ids_are_feature_ids() -> None:
    assert all(isinstance(f, str) for f in U)
    assert U[:5] == tuple(FeatureId(f"unit:{k}") for k in range(5))


# ----------------------------------------------------------------------------- review fixes


def test_split_unit_may_keep_the_old_id() -> None:
    s = apply_change(initial(), change(5.0, Occupy((U[2],), B)))
    ends = cut_across(s.units, U[2])
    other = feature_id("unit", "2b")
    s1 = apply_change(s, change(6.0, SplitUnit(U[2], ends, (U[2], other))))
    assert set(s1.units.ids) == {*U, other}
    for u in (U[2], other):
        assert s1.owner[u] == A
        assert s1.controller[u] == B
        assert s1.occupied_since[u] == 5.0
    s2 = apply_change(s, change(6.0, SplitUnit(U[2], ends, (other, U[2]))))
    assert s2.owner[U[2]] == s2.owner[other] == A


def test_unowned_units_are_no_polity() -> None:
    s = apply_change(initial(), change(1.0, Transfer((U[2],), UNOWNED, "secession")))
    assert s.owner[U[2]] == UNOWNED
    assert UNOWNED not in s.active
    assert frontier_edges(s, A, UNOWNED) == ()
    assert ownership_matrix(s).toarray()[:, U.index(U[2])].sum() == 0
    shares = UnitShares.of(s.units, MESH)
    g = GroupedMembership(s, shares)
    pop = np.ones(MESH.n_nodes)
    unit_pop = float((shares.shares[U.index(U[2])] @ pop)[0])
    assert sum(g.totals(pop).values()) + unit_pop == pytest.approx(float(pop.sum()), rel=1e-12)
    assert float(g.unowned @ pop) == pytest.approx(unit_pop, rel=1e-12)
    rest = g.unowned_nodes()
    assert len(rest) > 0
    assert (g.main[rest] == -1).all()
    with pytest.raises(ValueError, match="reserved"):
        PolityRecord(UNOWNED)
    with pytest.raises(ValueError, match="not a polity"):
        apply_change(initial(), change(1.0, Occupy((U[0],), UNOWNED)))
    back = apply_change(s, change(2.0, Transfer((U[2],), A)))
    assert back.owner[U[2]] == A


def test_history_keeps_checkpoints_and_rebuilds_the_rest() -> None:
    s = initial()
    e = interior_edge(s.units)
    n = len(s.units.edges[e].curve.control_points)
    hist = BorderHistory.start(0.0, s, every=4)
    kept_states = [s]
    for k in range(1, 11):
        moved = displaced(hist.latest.units, e, np.full(n - 2, 200.0 * (-1) ** k), IdentityChart())
        xy = moved.edges[e].curve.control_points[1:-1]
        ch = change(float(k), MovePoints(e, tuple(range(1, n - 1)), xy))
        hist = hist.apply(ch, t=k + 0.5)  # applied later than its nominal time
        kept_states.append(hist.latest)
    assert [j for j, _ in hist.checkpoints] == [0, 4, 8, 10]
    assert hist.times[3] == 3.5
    assert hist.changes[3] is not None
    assert hist.changes[3].t == 3.0
    for k in (1, 3, 5, 9):
        rebuilt = hist.state(k)
        for f in U:
            assert rebuilt.units.geometry(f).equals_exact(kept_states[k].units.geometry(f), 0.0)
    assert hist.at(3.2).version == 2  # applied at 3.5: not yet in force at 3.2
    assert hist.at(3.5).version == 3
    with pytest.raises(ValueError, match="time order"):
        hist.record(hist.latest, change(20.0, Release((U[0],))), t=1.0)
