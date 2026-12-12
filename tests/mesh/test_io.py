"""Mesh I/O: exact round trips through gmsh 2.2 ``.msh`` (nodes bit for bit, triangle
order, tags, crs) and the meshio encoding."""

import tempfile
from pathlib import Path

import meshio
import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from eranshahr.mesh.io import CRS_PREFIX, from_meshio, read_mesh, to_meshio, write_mesh
from eranshahr.mesh.spec import Mesh, rectangle_mesh

CRS = "+proj=laea +lat_0=33 +lon_0=50 +x_0=0 +y_0=0 +ellps=WGS84 +units=m +no_defs"


def tagged_mesh(crs: str | None = CRS) -> Mesh:
    """A 4 x 3 rectangle with awkward coordinates and overlapping / empty tags."""
    m = rectangle_mesh((0.1, 1.0 / 3.0, 4.7, 2.0 + np.pi), 4, 3, crs=crs)
    bottom = [(0, 1), (1, 2), (2, 3)]
    diagonal = [(m.edges[k, 0], m.edges[k, 1]) for k in range(len(m.edges))][5:9]
    return m.with_tags(
        {
            "coast": [*bottom, (3, 4)],
            "river": [(1, 2), *diagonal],  # (1, 2) is both coast and river
            "dry wadi é": [],  # empty tag, non-ASCII name with a space
        }
    )


def assert_identical(a: Mesh, b: Mesh) -> None:
    assert a.nodes.dtype == b.nodes.dtype == np.float64
    assert a.nodes.tobytes() == b.nodes.tobytes()  # bit for bit (incl. signed zeros)
    np.testing.assert_array_equal(a.triangles, b.triangles)
    assert a.crs == b.crs
    assert list(a.tags) == list(b.tags)
    for tag in a.tags:
        np.testing.assert_array_equal(a.tags[tag], b.tags[tag])


def test_round_trip_is_exact(tmp_path: Path) -> None:
    mesh = tagged_mesh()
    path = tmp_path / "mesh.msh"
    write_mesh(mesh, path)
    back = read_mesh(path)
    assert_identical(mesh, back)
    assert back.tag_names == ("boundary", "coast", "dry wadi é", "river")
    assert len(back.tags["dry wadi é"]) == 0


def test_round_trip_without_crs_or_tags(tmp_path: Path) -> None:
    mesh = rectangle_mesh((0.0, 0.0, 1.0, 1.0), 2, 2)
    write_mesh(mesh, tmp_path / "plain.msh")
    back = read_mesh(str(tmp_path / "plain.msh"))  # str paths work too
    assert_identical(mesh, back)
    assert back.crs is None
    assert dict(back.tags) == {}


@pytest.mark.parametrize(
    "crs",
    [
        "EPSG:3035",
        '+proj=laea +lat_0=33 +lon_0=50 +towgs84="x" 100% \\ done',
        'PROJCRS["LAEA",BASEGEOGCRS["WGS 84",DATUM["World Geodetic System 1984"]]]',
        "проекция",
        "",
    ],
)
def test_any_crs_string_round_trips(tmp_path: Path, crs: str) -> None:
    mesh = tagged_mesh(crs)
    write_mesh(mesh, tmp_path / "m.msh")
    assert read_mesh(tmp_path / "m.msh").crs == crs


@given(
    scale=st.floats(1e-3, 1e7, allow_nan=False, allow_infinity=False),
    shift_x=st.floats(-1e7, 1e7, allow_nan=False, allow_infinity=False),
    shift_y=st.floats(-1e7, 1e7, allow_nan=False, allow_infinity=False),
)
def test_coordinates_round_trip_bit_for_bit(scale: float, shift_x: float, shift_y: float) -> None:
    base = rectangle_mesh((0.0, 0.0, 3.0, 2.0), 3, 2)
    nodes = base.nodes * (scale * (1.0 + 1e-3 * np.sin(np.arange(base.n_nodes))))[:, None]
    nodes = nodes + np.array([shift_x, shift_y])
    try:
        mesh = Mesh(nodes, base.triangles, {"t": [(0, 1)]})
    except ValueError:
        return  # the shift swamped the scale: not a valid mesh to begin with
    back = from_meshio(_through_file(to_meshio(mesh)))
    assert_identical(mesh, back)


def _through_file(m: object) -> object:
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "x.msh"
        meshio.write(path, m, file_format="gmsh22", binary=True)
        return meshio.read(path, file_format="gmsh")


def test_file_is_gmsh_2_2_with_physical_names(tmp_path: Path) -> None:
    path = tmp_path / "m.msh"
    write_mesh(tagged_mesh(), path)
    raw = path.read_bytes()
    assert raw.startswith(b"$MeshFormat\n2.2 ")
    assert b'1 1 "coast"\n' in raw
    assert b'1 3 "river"\n' in raw
    assert b'2 0 "eranshahr:crs=+proj=laea%20+lat_0=33' in raw


def test_meshio_encoding() -> None:
    mesh = tagged_mesh()
    m = to_meshio(mesh)
    assert [b.type for b in m.cells] == ["triangle", "line"]
    np.testing.assert_array_equal(m.cells[0].data, mesh.triangles)
    np.testing.assert_array_equal(m.points, mesh.nodes)
    phys = m.cell_data["gmsh:physical"]
    geom = m.cell_data["gmsh:geometrical"]
    assert np.all(phys[0] == 0)
    for p, g in zip(phys, geom, strict=True):
        np.testing.assert_array_equal(p, g)
    # tag numbers in sorted tag order, from 1; empty tags are still named
    names = {k: v.tolist() for k, v in m.field_data.items()}
    crs_key = CRS_PREFIX + "+proj=laea%20+lat_0=33%20+lon_0=50%20+x_0=0%20+y_0=0%20"
    crs_key += "+ellps=WGS84%20+units=m%20+no_defs"
    assert names == {"coast": [1, 1], "dry wadi é": [2, 1], "river": [3, 1], crs_key: [0, 2]}
    # an edge with several tags is written once per tag; the boundary is not written
    lines = m.cells[1].data
    assert len(lines) == len(mesh.tags["coast"]) + len(mesh.tags["river"])
    np.testing.assert_array_equal(lines[phys[1] == 1], mesh.tags["coast"])
    np.testing.assert_array_equal(lines[phys[1] == 3], mesh.tags["river"])
    assert "boundary" not in m.field_data


def test_suffix_selects_the_format(tmp_path: Path) -> None:
    mesh = tagged_mesh()
    write_mesh(mesh, tmp_path / "UPPER.MSH")
    assert_identical(mesh, read_mesh(tmp_path / "UPPER.MSH"))
    for bad in ("m.vtu", "m.obj", "m"):
        with pytest.raises(ValueError, match="unsupported mesh file suffix"):
            write_mesh(mesh, tmp_path / bad)
        with pytest.raises(ValueError, match="unsupported mesh file suffix"):
            read_mesh(tmp_path / bad)


@pytest.mark.parametrize("name", ['say "hi"', "back\\slash", "two\nlines", CRS_PREFIX + "x"])
def test_unencodable_tag_names_are_refused(name: str) -> None:
    mesh = rectangle_mesh((0.0, 0.0, 1.0, 1.0), 1, 1).with_tags({name: [(0, 1)]})
    with pytest.raises(ValueError, match="cannot be stored as a gmsh physical name"):
        to_meshio(mesh)


# -- reading foreign or broken encodings ---------------------------------------------------

TRI = np.array([[0, 1, 2], [0, 2, 3]])
PTS = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]])


def _m(
    cells: list[tuple[str, object]],
    physical: list[list[int]] | None,
    field_data: dict[str, list[int]],
    points: np.ndarray = PTS,
) -> object:
    cell_data = {} if physical is None else {"gmsh:physical": [np.array(p) for p in physical]}
    fd = {k: np.array(v) for k, v in field_data.items()}
    return meshio.Mesh(points, cells, cell_data=cell_data, field_data=fd)


def test_reading_is_lenient_with_common_gmsh_extras() -> None:
    m = _m(
        [("vertex", [[0]]), ("triangle", TRI), ("line", [[0, 1], [1, 2], [2, 3]])],
        [[7], [5, 5], [0, 1, 1]],  # untagged line 0, surface physical 5
        {"edge": [1, 1], "domain": [5, 2], "corner": [7, 0]},
    )
    mesh = from_meshio(m)
    np.testing.assert_array_equal(mesh.triangles, TRI)
    assert dict(mesh.tags).keys() == {"edge"}
    np.testing.assert_array_equal(mesh.tags["edge"], [[1, 2], [2, 3]])
    assert mesh.crs is None


@pytest.mark.parametrize(
    ("m", "match"),
    [
        (_m([("line", [[0, 1]])], [[1]], {"a": [1, 1]}), "no triangles"),
        (_m([("triangle", TRI), ("line", [[0, 1]])], [[0, 0], [2]], {"a": [1, 1]}), "unnamed"),
        (_m([("triangle", TRI), ("line", [[0, 1]])], None, {}), "without 'gmsh:physical'"),
        (_m([("triangle", TRI)], [[0, 0]], {"a": [1, 1], "b": [1, 1]}), "named both"),
        (
            _m([("triangle", TRI)], [[0, 0]], {CRS_PREFIX + "a": [0, 2], CRS_PREFIX + "b": [0, 2]}),
            "more than one crs",
        ),
        (_m([("triangle", TRI), ("quad", [[0, 1, 2, 3]])], [[0, 0], [0]], {}), "quad"),
        (_m([("triangle", TRI)], [[0, 0]], {}, PTS + np.array([0.0, 0.0, 1.0])), "not planar"),
        (_m([("triangle", TRI)], [[0, 0]], {"boundary": [1, 1]}), "reserved"),
        (_m([("triangle", TRI[:, ::-1])], [[0, 0]], {}), "counter-clockwise"),
        (_m([("triangle", TRI), ("line", [[1, 3]])], [[0, 0], [1]], {"a": [1, 1]}), "not in"),
    ],
)
def test_inconsistent_encodings_are_refused(m: object, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        from_meshio(m)


def test_two_dimensional_points_are_accepted() -> None:
    m = _m([("triangle", TRI)], [[0, 0]], {}, PTS[:, :2])
    assert from_meshio(m).n_nodes == 4
