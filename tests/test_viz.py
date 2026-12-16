"""Matplotlib maps of mesh fields, lines and rivers."""

from pathlib import Path

import numpy as np
import pytest
import shapely

pytest.importorskip("matplotlib")
import matplotlib

matplotlib.use("Agg")

from eranshahr import viz
from eranshahr.features.ids import feature_id
from eranshahr.features.network import NetworkEdge
from eranshahr.features.river import RiverLayer
from eranshahr.features.spline import Polyline
from eranshahr.mesh.fields import MeshField
from eranshahr.mesh.spec import rectangle_mesh


def test_field_map_writes_a_png(tmp_path: Path) -> None:
    mesh = rectangle_mesh((0.0, 0.0, 100_000.0, 80_000.0), 10, 8)
    field = MeshField(mesh, mesh.nodes[:, 0] / 1000)
    a, b = feature_id("rivernode", "a"), feature_id("rivernode", "b")
    x = feature_id("river", "x")
    rivers = RiverLayer(
        nodes={a: (10_000.0, 10_000.0), b: (90_000.0, 70_000.0)},
        edges={
            x: NetworkEdge(
                Polyline([(10_000.0, 10_000.0), (50_000.0, 30_000.0), (90_000.0, 70_000.0)]),
                a,
                b,
            )
        },
        tol=10.0,
        widths={x: [50.0, 200.0, 800.0]},
    )
    coast = (shapely.LineString([(0.0, 60_000.0), (100_000.0, 75_000.0)]),)
    fig = viz.field_map(field, title="x", label="km", coast=coast, rivers=rivers)
    path = tmp_path / "map.png"
    fig.savefig(path)
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert np.isfinite(fig.axes[0].get_xlim()).all()


def test_equal_earth_matches_proj() -> None:
    """The sphere formulas on authalic unit vectors are EPSG:8857 on WGS 84."""
    pyproj = pytest.importorskip("pyproj")
    from eranshahr.space.sphere import lonlat_to_unit

    rng = np.random.default_rng(0)
    ll = np.column_stack([rng.uniform(-180, 180, 500), rng.uniform(-89.9, 89.9, 500)])
    t = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:8857", always_xy=True)
    ref = np.column_stack(t.transform(ll[:, 0], ll[:, 1]))
    assert np.abs(viz.equal_earth(lonlat_to_unit(ll)) - ref).max() < 1e-6


def test_a_global_field_is_drawn_in_equal_earth(tmp_path: Path) -> None:
    from eranshahr.mesh.sphere import icosphere

    mesh = icosphere(2)
    field = MeshField(mesh, mesh.nodes[:, 2].copy())
    ax = viz.plot_field(field, colorbar="z")
    # antimeridian triangles are drawn on both sides: the map spans the whole width
    half_width = viz.equal_earth(np.array([[-1.0, 0.0, 0.0]]))[0, 0]
    x0, x1 = ax.get_xlim()
    assert x0 == pytest.approx(-abs(half_width) * 1e-3, rel=0.05)
    assert x1 == pytest.approx(abs(half_width) * 1e-3, rel=0.05)
    fig = ax.get_figure(root=True)
    assert fig is not None
    fig.savefig(tmp_path / "globe.png")
    assert (tmp_path / "globe.png").stat().st_size > 0


def test_mercator_matches_web_mercator() -> None:
    """The spherical formulas on the WGS 84 radius are EPSG:3857."""
    pyproj = pytest.importorskip("pyproj")
    rng = np.random.default_rng(1)
    ll = np.column_stack([rng.uniform(-180, 180, 500), rng.uniform(-84.0, 84.0, 500)])
    t = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
    ref = np.column_stack(t.transform(ll[:, 0], ll[:, 1]))
    assert np.abs(viz.mercator(ll, radius=6_378_137.0) - ref).max() < 1e-6


def test_a_field_and_lines_are_drawn_in_mercator(tmp_path: Path) -> None:
    from eranshahr.mesh.sphere import icosphere
    from eranshahr.space.projection import ProjProjection

    mesh = icosphere(2)
    field = MeshField(mesh, mesh.nodes[:, 2].copy())
    ax = viz.plot_field(field, projection="mercator")
    y0, y1 = ax.get_ylim()
    assert np.isfinite([y0, y1]).all()
    assert y1 > 0 > y0
    # planar lines of a projection go through their longitudes and latitudes
    utm = ProjProjection("EPSG:32638")
    line = shapely.LineString(utm.forward([[44.0, 33.0], [45.0, 34.0]]))
    viz.plot_lines([line], ax, mercator_from=utm)
    xy = ax.lines[-1].get_xydata()
    assert np.allclose(xy, viz.mercator([[44.0, 33.0], [45.0, 34.0]]) * 1e-3, atol=1e-6)
    with pytest.raises(ValueError, match="unknown projection"):
        viz.plot_field(field, projection="lambert")
    fig = ax.get_figure(root=True)
    assert fig is not None
    fig.savefig(tmp_path / "mercator.png")
