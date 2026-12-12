"""The gmsh backend: embedded constraints, graded size, determinism, gmsh lifecycle, and a
realistic coast + river domain.

The backend-agnostic suite (``tests/mesh/test_backends.py``) also runs on gmsh.
"""

import subprocess
import sys
import threading
from pathlib import Path

import gmsh
import numpy as np
import pytest
import scipy.sparse
import scipy.sparse.csgraph
import shapely
from numpy.typing import NDArray

from eranshahr.mesh.backend import generate_mesh
from eranshahr.mesh.io import read_mesh, write_mesh
from eranshahr.mesh.spec import ConstraintCurve, Mesh, MeshSpec, check_conforms
from eranshahr_gmsh import GmshBackend

CRS = "+proj=laea +lat_0=33 +lon_0=50 +ellps=WGS84 +units=m"
ORIGIN = np.array([3_200_000.0, -1_100_000.0])
W, H = 300_000.0, 200_000.0


def min_angle_deg(mesh: Mesh) -> float:
    p = mesh.nodes[mesh.triangles]
    angles = []
    for k in range(3):
        u = p[:, (k + 1) % 3] - p[:, k]
        v = p[:, (k + 2) % 3] - p[:, k]
        cross = np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])
        angles.append(np.degrees(np.arctan2(cross, (u * v).sum(axis=1))))
    return float(np.min(angles))


def node_index(mesh: Mesh, point: NDArray[np.float64]) -> int:
    hit = np.flatnonzero((mesh.nodes == point).all(axis=1))
    assert len(hit) == 1, f"{point} is not exactly one mesh node"
    return int(hit[0])


def assert_same_mesh(a: Mesh, b: Mesh) -> None:
    assert a.nodes.tobytes() == b.nodes.tobytes()
    np.testing.assert_array_equal(a.triangles, b.triangles)
    assert a.crs == b.crs
    assert list(a.tags) == list(b.tags)
    for tag in a.tags:
        np.testing.assert_array_equal(a.tags[tag], b.tags[tag])


def components_without(mesh: Mesh, cut_edges: NDArray[np.intp]) -> NDArray[np.intp]:
    """Triangle labels of the pieces left when ``cut_edges`` (edge ids) are cut."""
    et = mesh.edge_triangles
    keep = (et >= 0).all(axis=1)
    keep[cut_edges] = False
    a, b = et[keep, 0], et[keep, 1]
    adj = scipy.sparse.coo_matrix(
        (np.ones(len(a)), (a, b)), shape=(mesh.n_triangles, mesh.n_triangles)
    )
    _, labels = scipy.sparse.csgraph.connected_components(adj, directed=False)
    out: NDArray[np.intp] = labels.astype(np.intp)
    return out


# -- a realistic domain -------------------------------------------------------------------


def at(x: float, y: float) -> NDArray[np.float64]:
    """The point ``(x, y)`` metres from :data:`ORIGIN`."""
    out: NDArray[np.float64] = ORIGIN + np.array([x, y])
    return out


def coastline() -> NDArray[np.float64]:
    """An irregular coast from the west edge to the east edge (sea to the south)."""
    x = np.linspace(0.0, W, 121)
    y = (
        100_000.0
        + 15_000.0 * np.sin(x / 23_000.0)
        + 6_000.0 * np.sin(x / 7_100.0 + 1.0)
        + 2_500.0 * np.sin(x / 2_300.0 + 2.0)
    )
    out: NDArray[np.float64] = np.column_stack([x, np.round(y)]) + ORIGIN
    return out


def coast_and_river_spec() -> MeshSpec:
    coast = coastline()
    outer = np.array([ORIGIN, at(W, 0.0), coast[-1], at(W, H), at(0.0, H), coast[0]])
    # the river mouth: a coast vertex near x = 150 km where the coast is flattest
    k0 = 55 + int(np.argmin(np.abs(np.diff(coast[55:66, 1]))))
    mouth = coast[k0]
    t = np.linspace(0.0, 1.0, 26)[1:]
    river = np.column_stack(
        [
            mouth[0] + 25_000.0 * t + 4_000.0 * np.sin(9.0 * t),
            mouth[1] + (ORIGIN[1] + 185_000.0 - mouth[1]) * t,
        ]
    )
    river = np.vstack([mouth, np.round(river)])
    junction = river[12]
    tributary = junction + np.array([(0.0, 0.0), (-8_000.0, 6_000.0), (-20_000.0, 9_000.0)])
    island = ORIGIN + np.array(
        [(60_000.0, 40_000.0), (85_000.0, 35_000.0), (95_000.0, 55_000.0), (70_000.0, 62_000.0)]
    )
    coast_line = shapely.LineString(coast)

    def size(p: NDArray[np.float64]) -> NDArray[np.float64]:
        d = np.asarray(shapely.distance(shapely.points(p), coast_line))
        out: NDArray[np.float64] = 2_000.0 + 0.15 * d
        return out

    return MeshSpec(
        outer,
        constraints=(
            ConstraintCurve("coast", coast),
            ConstraintCurve("coast", island, closed=True),
            ConstraintCurve("river", river),
            ConstraintCurve("river", tributary),
        ),
        size=size,
        min_size=2_000.0,
        max_size=12_000.0,
        crs=CRS,
    )


@pytest.fixture(scope="module")
def coast_spec() -> MeshSpec:
    return coast_and_river_spec()


@pytest.fixture(scope="module")
def coast_mesh(coast_spec: MeshSpec) -> Mesh:
    return generate_mesh(coast_spec, "gmsh")


def test_coast_and_river_mesh_conforms(coast_spec: MeshSpec, coast_mesh: Mesh) -> None:
    mesh = coast_mesh
    check_conforms(mesh, coast_spec)
    assert mesh.crs == CRS
    assert mesh.tag_names == ("boundary", "coast", "river")
    assert min_angle_deg(mesh) >= 10.0
    # every constraint vertex is a node, bit for bit
    for c in coast_spec.constraints:
        for p in c.points:
            node_index(mesh, p)


def test_river_meets_the_coast_at_its_mouth(coast_spec: MeshSpec, coast_mesh: Mesh) -> None:
    mesh = coast_mesh
    river = next(c for c in coast_spec.constraints if c.tag == "river")
    tributary = coast_spec.constraints[3]
    mouth = node_index(mesh, river.points[0])
    junction = node_index(mesh, tributary.points[0])
    coast_deg = np.bincount(mesh.tags["coast"].ravel(), minlength=mesh.n_nodes)
    river_deg = np.bincount(mesh.tags["river"].ravel(), minlength=mesh.n_nodes)
    assert coast_deg[mouth] == 2
    assert river_deg[mouth] == 1  # the river ends at the coast
    assert river_deg[junction] == 3  # main stem in and out, tributary joins
    on_river = np.flatnonzero(river_deg)
    assert sorted(set(river_deg[on_river].tolist())) == [1, 2, 3]
    assert np.count_nonzero(river_deg == 1) == 3  # mouth, source, tributary source
    # the coast tags trace the curves: degree 2 everywhere except the two boundary ends
    on_coast = np.flatnonzero(coast_deg)
    assert np.count_nonzero(coast_deg[on_coast] == 1) == 2
    assert set(coast_deg[on_coast].tolist()) == {1, 2}


def test_coast_separates_land_sea_and_island(coast_spec: MeshSpec, coast_mesh: Mesh) -> None:
    mesh = coast_mesh
    labels = components_without(mesh, mesh.tag_edge_ids("coast"))
    assert labels.max() + 1 == 3  # sea, land, island
    areas = np.bincount(labels, weights=mesh.triangle_areas)
    coast = coast_spec.constraints[0].points
    land_ring = np.vstack([coast, at(W, H), at(0.0, H)])
    island = shapely.Polygon(coast_spec.constraints[1].points)
    want = sorted([shapely.Polygon(land_ring).area, island.area])
    want.append(coast_spec.polygon.area - sum(want))
    np.testing.assert_allclose(np.sort(areas), np.sort(want), rtol=1e-9)
    # rivers are inside the land component
    river_tris = mesh.edge_triangles[mesh.tag_edge_ids("river")]
    land = int(np.argmax(np.abs(areas - shapely.Polygon(land_ring).area) < 1.0))
    assert np.all(labels[river_tris[river_tris >= 0]] == land)


def test_coast_mesh_follows_the_size_field(coast_spec: MeshSpec, coast_mesh: Mesh) -> None:
    mesh = coast_mesh
    mid = mesh.nodes[mesh.edges].mean(axis=1)
    r = mesh.edge_lengths / coast_spec.size_at(mid)
    assert 0.8 <= np.median(r) <= 1.2
    lo, hi = np.percentile(r, [5, 95])
    # coast segments 2.5-4 km long at h = 2 km must be split into whole pieces, some of
    # ~0.65 h: the input geometry, not the size field, sets the short tail here
    assert lo >= 0.55
    assert hi <= 1.5
    near = coast_spec.size_at(mid) < 3_000.0
    far = coast_spec.size_at(mid) >= 11_000.0
    assert mesh.edge_lengths[far].mean() > 3.0 * mesh.edge_lengths[near].mean()


def test_coast_mesh_is_deterministic_and_round_trips(
    coast_spec: MeshSpec, coast_mesh: Mesh, tmp_path: Path
) -> None:
    again = GmshBackend().generate(coast_and_river_spec())
    assert_same_mesh(coast_mesh, again)
    path = tmp_path / "coast.msh"
    write_mesh(coast_mesh, path)
    back = read_mesh(path)
    assert_same_mesh(coast_mesh, back)
    check_conforms(back, coast_spec)


def test_written_tags_are_physical_groups_for_gmsh(coast_mesh: Mesh, tmp_path: Path) -> None:
    path = tmp_path / "coast.msh"
    write_mesh(coast_mesh, path)
    gmsh.initialize(argv=[], readConfigFiles=False, run=False, interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.open(str(path))
        groups = {
            gmsh.model.getPhysicalName(d, t): (d, t) for d, t in gmsh.model.getPhysicalGroups()
        }
        assert set(groups) == {"coast", "river"}
        dim, tag = groups["river"]
        nodes, _ = gmsh.model.mesh.getNodesForPhysicalGroup(dim, tag)
        assert len(nodes) == len(np.unique(coast_mesh.tags["river"]))
    finally:
        gmsh.finalize()


# -- gmsh lifecycle and errors ------------------------------------------------------------

SQUARE = [(0.0, 0.0), (100_000.0, 0.0), (100_000.0, 100_000.0), (0.0, 100_000.0)]


def test_discovering_the_plugin_does_not_import_gmsh() -> None:
    code = (
        "import sys, eranshahr_gmsh\n"
        "from eranshahr.mesh.backend import get_backend\n"
        "get_backend('gmsh')\n"
        "print('gmsh' in sys.modules)\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


def test_gmsh_is_finalised_after_each_call() -> None:
    GmshBackend().generate(MeshSpec(SQUARE, size=20_000.0))
    assert not gmsh.isInitialized()


def test_size_function_errors_propagate_and_gmsh_is_finalised() -> None:
    def bad(p: NDArray[np.float64]) -> NDArray[np.float64]:
        out: NDArray[np.float64] = np.where(p[:, 0] > 50_000.0, -1.0, 10_000.0)
        return out

    spec = MeshSpec(SQUARE, size=bad, min_size=5_000.0, max_size=20_000.0)
    with pytest.raises(ValueError, match="positive finite"):
        GmshBackend().generate(spec)
    assert not gmsh.isInitialized()


def test_gmsh_failures_become_runtime_errors_and_gmsh_is_finalised(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def boom(dim: int = 3) -> None:
        raise Exception("synthetic gmsh failure")  # what the gmsh API raises

    monkeypatch.setattr(gmsh.model.mesh, "generate", boom)
    with pytest.raises(RuntimeError, match="gmsh failed to mesh the spec: synthetic"):
        GmshBackend().generate(MeshSpec(SQUARE, size=20_000.0))
    assert not gmsh.isInitialized()


def test_an_existing_gmsh_session_is_left_alone() -> None:
    gmsh.initialize(argv=[], readConfigFiles=False, run=False, interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("users-model")
        with pytest.raises(RuntimeError, match="already initialised"):
            GmshBackend().generate(MeshSpec(SQUARE, size=20_000.0))
        assert gmsh.isInitialized()
        assert gmsh.model.getCurrent() == "users-model"
    finally:
        gmsh.finalize()


def test_concurrent_calls_are_serialised_and_identical() -> None:
    spec = MeshSpec(SQUARE, holes=[[(4e4, 4e4), (6e4, 4e4), (5e4, 6e4)]], size=4_000.0)
    results: list[Mesh] = []
    errors: list[BaseException] = []

    def run() -> None:
        try:
            results.append(GmshBackend().generate(spec))
        except BaseException as exc:  # pragma: no cover - reported below
            errors.append(exc)

    threads = [threading.Thread(target=run) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert len(results) == 3
    for other in results[1:]:
        assert_same_mesh(results[0], other)


def test_closed_constraint_touching_nothing_and_shared_vertices() -> None:
    # two rivers meeting at a shared vertex, both ending on boundary vertices
    side = 100_000.0
    outer = [(0, 0), (side, 0), (side, side), (side / 2, side), (0, side)]
    a = ConstraintCurve("river", [(0.0, 0.0), (40_000.0, 50_000.0), (side / 2, side)])
    b = ConstraintCurve("ridge", [(side, 0.0), (40_000.0, 50_000.0)])
    ring = ConstraintCurve(
        "lake", [(70e3, 60e3), (85e3, 60e3), (85e3, 75e3), (70e3, 75e3)], closed=True
    )
    spec = MeshSpec(outer, constraints=(a, b, ring), size=5_000.0)
    mesh = generate_mesh(spec, "gmsh")
    shared = node_index(mesh, np.array([40_000.0, 50_000.0]))
    assert np.count_nonzero(mesh.tags["river"] == shared) == 2
    assert np.count_nonzero(mesh.tags["ridge"] == shared) == 1
    assert min_angle_deg(mesh) >= 10.0
    lake = mesh.tags["lake"]
    assert len(lake) == 12  # 4 sides of 15 km at h = 5 km
