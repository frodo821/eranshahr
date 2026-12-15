"""The built-in global mesh generator (SCVT on the sphere, G3): the quadrature,
determinism, quality, the closed-sphere invariants and the graded spacing."""

import math

import numpy as np
import pytest

from eranshahr.mesh.assembly import lumped_mass_vector
from eranshahr.mesh.scvt import HEX_AREA, icosahedral_quadrature, mesh_quality, scvt_mesh
from eranshahr.space.sphere import R_Q


@pytest.fixture(scope="module")
def quadrature():  # type: ignore[no-untyped-def]
    return icosahedral_quadrature(6)


def _uniform(h: float):  # type: ignore[no-untyped-def]
    return lambda p: np.full(len(p), h)


def _graded(p: np.ndarray) -> np.ndarray:
    # 700 km north of 20N, 1400 km south of 20S, linear between
    t = np.clip((0.342 - p[:, 2]) / 0.684, 0.0, 1.0)
    out: np.ndarray = 700e3 + 700e3 * t
    return out


def test_quadrature_covers_the_sphere() -> None:
    for level in (0, 1, 4):
        q = icosahedral_quadrature(level)
        assert len(q.points) == 10 * 4**level + 2
        assert q.weights.sum() == pytest.approx(4 * math.pi, rel=1e-12)
        np.testing.assert_allclose(np.linalg.norm(q.points, axis=1), 1.0, rtol=1e-14)
        assert q.weights.min() > 0


def test_same_spec_same_mesh(quadrature) -> None:  # type: ignore[no-untyped-def]
    a = scvt_mesh(_graded, quadrature=quadrature, iterations=15)
    b = scvt_mesh(_graded, quadrature=quadrature, iterations=15)
    assert np.array_equal(a.mesh.nodes, b.mesh.nodes)
    assert np.array_equal(a.mesh.triangles, b.mesh.triangles)
    c = scvt_mesh(_graded, quadrature=quadrature, iterations=15, seed=1)
    assert not np.array_equal(a.mesh.nodes, c.mesh.nodes)


def test_closed_sphere_invariants(quadrature) -> None:  # type: ignore[no-untyped-def]
    mesh = scvt_mesh(_graded, quadrature=quadrature, iterations=30).mesh
    assert mesh.is_sphere
    assert mesh.n_nodes - len(mesh.edges) + mesh.n_triangles == 2  # Euler
    # every edge has two triangles, every directed edge once (closed and oriented)
    t = mesh.triangles
    directed = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    assert len(np.unique(directed, axis=0)) == len(directed)
    assert not mesh.boundary_edges.any()
    p = mesh.nodes[t]
    outward = np.einsum("ij,ij->i", np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), p.sum(1))
    assert (outward > 0).all()
    assert lumped_mass_vector(mesh).sum() == pytest.approx(4 * math.pi * R_Q**2, rel=1e-12)


def test_quality_and_size(quadrature) -> None:  # type: ignore[no-untyped-def]
    result = scvt_mesh(_uniform(900e3), quadrature=quadrature, iterations=60)
    expected = 4 * math.pi * R_Q**2 / (HEX_AREA * 900e3**2)
    assert result.target_nodes == round(expected)
    q = mesh_quality(result.mesh)
    assert q.min_angle_deg > 25.0
    assert q.aspect_median < 1.35  # measured 1.25 (min angle 35 deg)
    assert q.aspect_p99 < 2.0  # measured 1.88
    assert q.edge_km[1] == pytest.approx(900.0, rel=0.08)


def test_graded_spacing_follows_the_size(quadrature) -> None:  # type: ignore[no-untyped-def]
    mesh = scvt_mesh(_graded, quadrature=quadrature, iterations=60).mesh
    e = mesh.edges
    length = R_Q * np.arccos(np.einsum("ij,ij->i", mesh.nodes[e[:, 0]], mesh.nodes[e[:, 1]]))
    mid_z = (mesh.nodes[e[:, 0], 2] + mesh.nodes[e[:, 1], 2]) / 2
    north = np.median(length[mid_z > 0.6])
    south = np.median(length[mid_z < -0.6])
    assert north == pytest.approx(700e3, rel=0.1)
    assert south / north == pytest.approx(2.0, rel=0.12)
    q = mesh_quality(mesh)
    assert q.min_angle_deg > 20.0


def test_bad_sizes(quadrature) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(ValueError, match="positive"):
        scvt_mesh(lambda p: np.zeros(len(p)), quadrature=quadrature)
    with pytest.raises(ValueError, match="finer quadrature"):
        scvt_mesh(_uniform(100e3), quadrature=quadrature)
    with pytest.raises(ValueError, match="at least 12"):
        scvt_mesh(_uniform(2e7), quadrature=quadrature)
