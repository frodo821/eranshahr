"""G1: cut integration on sphere meshes (``features.cut``, ``docs/global.md`` §2.6)."""

from __future__ import annotations

import numpy as np
import pytest
import shapely

from eranshahr.features.cut import cut_matrix, cut_matrix_charts, cut_matrix_in_chart
from eranshahr.mesh.assembly import lumped_mass_vector
from eranshahr.mesh.backend import generate_mesh
from eranshahr.mesh.fields import MeshField
from eranshahr.mesh.spec import Mesh, MeshSpec
from eranshahr.mesh.sphere import icosphere, lift_mesh
from eranshahr.space.chart import CubeAtlas, GnomonicChart
from eranshahr.space.projection import laea
from eranshahr.space.sphere import lonlat_to_unit, spherical_polygon_area


@pytest.fixture(scope="module")
def sphere() -> Mesh:
    return icosphere(4)


def _face_squares(atlas: CubeAtlas) -> list[shapely.Polygon]:
    """Each cube face's own square (the cube's tiling of the sphere), in its plane."""
    s = atlas.radius
    return [shapely.box(-s, -s, s, s) for _ in atlas.faces]


def test_cube_partition_sums_to_the_lumped_mass(sphere: Mesh) -> None:
    """The six faces tile the sphere: their cut rows sum to the lumped mass."""
    atlas = CubeAtlas(sphere.radius)
    w = cut_matrix_charts(sphere, _face_squares(atlas), list(atlas.faces), atlas=atlas)
    lumped = lumped_mass_vector(sphere)
    assert np.abs(np.asarray(w.sum(axis=0)).ravel() - lumped).max() <= 1e-12 * lumped.max()
    # each face is a sixth of the sphere (the cube's faces are congruent)
    rows = np.asarray(w.sum(axis=1)).ravel()
    assert np.allclose(rows, rows.mean(), rtol=1e-3)


def test_seam_crossing_polygon_tiled_equals_one_chart(sphere: Mesh) -> None:
    """A polygon across the seam of faces 0 and 1 (lon 45) and near the 0/1/4 corner:
    cut across the tiles equals cut in one chart that holds it all (relative 1e-12)."""
    atlas = CubeAtlas(sphere.radius)
    lonlat = np.array([[30.0, 20.0], [60.0, 25.0], [58.0, 45.0], [40.0, 50.0], [32.0, 38.0]])
    u = lonlat_to_unit(lonlat)
    one = GnomonicChart.tangent((45.0, 35.0), radius=sphere.radius)
    w_one = cut_matrix_in_chart(sphere, [shapely.Polygon(one.to_plane(u))], one)
    home = atlas.chart_for(u)
    w_tiled = cut_matrix_charts(sphere, [shapely.Polygon(home.to_plane(u))], [home], atlas=atlas)
    diff = abs(w_one - w_tiled).max()
    assert diff <= 1e-12 * abs(w_one).sum()
    # and its total is the spherical polygon's area to the mesh's resolution
    area = sphere.radius**2 * spherical_polygon_area(u[None])[0]
    assert w_one.sum() == pytest.approx(area, rel=1e-3)


def test_cut_of_a_whole_patch_is_the_lumped_mass() -> None:
    half = 500_000.0
    square = [(-half, -half), (half, -half), (half, half), (-half, half)]
    patch = lift_mesh(generate_mesh(MeshSpec(square, size=50_000.0)), laea(50.0, 33.0))
    # a partition of the chart plane: four quadrants, larger than the patch
    big = 2e6
    quads = [
        shapely.box(-big, -big, 0, 0),
        shapely.box(0, -big, big, 0),
        shapely.box(0, 0, big, big),
        shapely.box(-big, 0, 0, big),
    ]
    w = cut_matrix(patch, quads)
    lumped = lumped_mass_vector(patch)
    assert np.abs(np.asarray(w.sum(axis=0)).ravel() - lumped).max() <= 1e-12 * lumped.max()
    # integrals through MeshField agree
    f = MeshField(patch, np.random.default_rng(0).uniform(0, 1, patch.n_nodes))
    assert float((w @ f.values).sum()) == pytest.approx(f.integrate(), rel=1e-12)


def test_cut_matrix_refuses_a_global_mesh(sphere: Mesh) -> None:
    with pytest.raises(ValueError, match="no plane"):
        cut_matrix(sphere, [shapely.box(0, 0, 1, 1)])
