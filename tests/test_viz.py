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
