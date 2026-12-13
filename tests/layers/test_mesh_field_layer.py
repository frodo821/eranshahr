"""MeshFieldLayer: snapshots interpolated in time, provenance, sampling and integration."""

import numpy as np
import pytest
import shapely

from eranshahr.core.provenance import Provenance, Source, SourceKind
from eranshahr.features.base import PolygonRegion
from eranshahr.layers.base import Layer
from eranshahr.layers.override import Override
from eranshahr.mesh.fields import MeshField, MeshFieldLayer
from eranshahr.mesh.spec import rectangle_mesh

MESH = rectangle_mesh((0.0, 0.0, 4.0, 2.0), 4, 2)
N = MESH.n_nodes


def _layer(**kwargs: object) -> MeshFieldLayer:
    """Snapshots at years -100, 0, 300: constant 1, then x, then 2x + 3."""
    x = MESH.nodes[:, 0]
    snaps = np.stack([np.ones(N), x, 2 * x + 3])
    return MeshFieldLayer("rain", MESH, [-100.0, 0.0, 300.0], snaps, **kwargs)  # type: ignore[arg-type]


def test_is_a_mesh_layer() -> None:
    layer = _layer()
    assert isinstance(layer, Layer)
    assert layer.name == "rain"
    assert layer.mesh is MESH


def test_snapshots_are_exact_at_their_times() -> None:
    layer = _layer()
    x = MESH.nodes[:, 0]
    np.testing.assert_array_equal(layer.field_at(-100.0).values, np.ones(N))
    np.testing.assert_array_equal(layer.field_at(0.0).values, x)
    np.testing.assert_array_equal(layer.field_at(300.0).values, 2 * x + 3)


def test_linear_interpolation_in_time() -> None:
    layer = _layer()
    x = MESH.nodes[:, 0]
    np.testing.assert_allclose(layer.field_at(-25.0).values, 0.25 * 1 + 0.75 * x)
    np.testing.assert_allclose(layer.field_at(100.0).values, (2 / 3) * x + (1 / 3) * (2 * x + 3))
    pts = np.array([[0.5, 0.5], [3.5, 1.5]])
    np.testing.assert_allclose(
        layer.values(150.0, pts), 0.5 * pts[:, 0] + 0.5 * (2 * pts[:, 0] + 3)
    )


def test_extrapolation() -> None:
    with pytest.raises(ValueError, match="outside"):
        _layer().field_at(300.5)
    with pytest.raises(ValueError, match="outside"):
        _layer(extrapolate="error").sample(-101.0, [[1.0, 1.0]])
    clamped = _layer(extrapolate="clamp")
    np.testing.assert_array_equal(clamped.field_at(-1e6).values, np.ones(N))
    np.testing.assert_array_equal(clamped.field_at(1e6).values, 2 * MESH.nodes[:, 0] + 3)
    with pytest.raises(ValueError, match="finite"):
        clamped.field_at(float("nan"))


def test_single_snapshot_is_constant_in_time() -> None:
    f = MeshField.from_function(MESH, lambda p: p[:, 1])
    layer = MeshFieldLayer("one", MESH, [1000.0], f.values[None, :])
    for t in (-1e9, 1000.0, 5e9):
        np.testing.assert_array_equal(layer.field_at(t).values, f.values)
    const = MeshFieldLayer.constant("c", f, kind=SourceKind.HISTORICAL, detail="d")
    assert const.mesh is MESH
    np.testing.assert_array_equal(const.field_at(-3.0).values, f.values)
    assert const.sample(0.0, [[0.0, 0.0]]).provenances == (
        Provenance.of(Source(SourceKind.HISTORICAL, "c", "d")),
    )


def test_provenance_and_outside_points() -> None:
    layer = _layer(kind=SourceKind.HISTORICAL, source="paleo-v2", detail="100y steps")
    s = layer.sample(0.0, [[1.0, 1.0], [9.0, 9.0], [4.0, 2.0]])
    np.testing.assert_allclose(s.values[[0, 2]], [1.0, 4.0])
    assert np.isnan(s.values[1])
    assert s.provenances == (
        Provenance.of(Source(SourceKind.HISTORICAL, "paleo-v2", "100y steps")),
    )
    np.testing.assert_array_equal(s.provenance_index, [0, 0, 0])
    default = _layer().sample(0.0, [[1.0, 1.0]]).provenances[0]
    assert default == Provenance.of(Source(SourceKind.SYNTHETIC, "rain", ""))
    assert _layer(outside=-1.0).values(0.0, [[9.0, 9.0]])[0] == -1.0


def test_validation() -> None:
    with pytest.raises(ValueError, match="increasing"):
        MeshFieldLayer("x", MESH, [0.0, 0.0], np.zeros((2, N)))
    with pytest.raises(ValueError, match="increasing"):
        MeshFieldLayer("x", MESH, [1.0, 0.0], np.zeros((2, N)))
    with pytest.raises(ValueError, match="shape"):
        MeshFieldLayer("x", MESH, [0.0, 1.0], np.zeros((2, N + 1)))
    with pytest.raises(ValueError, match="shape"):
        MeshFieldLayer("x", MESH, [0.0], np.zeros(N))
    with pytest.raises(ValueError, match="at least one"):
        MeshFieldLayer("x", MESH, [], np.zeros((0, N)))
    with pytest.raises(ValueError, match="finite"):
        MeshFieldLayer("x", MESH, [0.0], np.full((1, N), np.inf))
    with pytest.raises(ValueError, match="finite"):
        MeshFieldLayer("x", MESH, [np.nan], np.zeros((1, N)))
    with pytest.raises(ValueError, match="extrapolate"):
        MeshFieldLayer("x", MESH, [0.0], np.zeros((1, N)), extrapolate="wrap")  # type: ignore[arg-type]


def test_integrate_whole_mesh_and_regions() -> None:
    layer = _layer()
    # ∫ x over [0,4]x[0,2] = 16; ∫ (2x + 3) = 32 + 24 = 56
    assert layer.integrate(0.0) == pytest.approx(16.0, rel=1e-13)
    assert layer.integrate(300.0) == pytest.approx(56.0, rel=1e-13)
    assert layer.integrate(150.0) == pytest.approx(36.0, rel=1e-13)

    # Region integration is exact for the P1 field over region.polygon(tol), via features.cut:
    # ∫ x over [0,1]x[0,1] = 0.5; ∫ (2x + 3) over [1.5,3.5]x[0.5,2] = 3 * (2 * 2.5 + 3) = 24
    seen: list[float | None] = []

    class _Box:
        def __init__(self, *bounds: float) -> None:
            self.geom = shapely.box(*bounds)

        def polygon(self, tol: float | None = None) -> shapely.Polygon:
            seen.append(tol)
            return self.geom

    assert layer.integrate(0.0, _Box(0.0, 0.0, 1.0, 1.0), tol=0.1) == pytest.approx(0.5)
    assert layer.integrate(300.0, PolygonRegion(shapely.box(1.5, 0.5, 3.5, 2.0))) == (
        pytest.approx(24.0)
    )
    assert seen == [0.1]


def test_overridden_mesh_layers_integrate_through_the_nodes() -> None:
    layer = _layer()
    scaled = layer.override(Override.scale("double", 2.0))
    assert scaled.mesh is MESH
    assert scaled.integrate(0.0) == pytest.approx(32.0, rel=1e-13)
    shifted = layer.override(Override.shift("up", 1.0))
    assert shifted.integrate(300.0) == pytest.approx(56.0 + 8.0, rel=1e-13)


def test_sampling_at_the_mesh_nodes_takes_the_fast_path() -> None:
    layer = _layer()
    fast = layer.sample(150.0, MESH.nodes)  # the nodes array itself
    slow = layer.sample(150.0, MESH.nodes.copy())  # located like any points
    np.testing.assert_allclose(fast.values, slow.values, atol=1e-12)
    assert fast.provenance_at(0) == slow.provenance_at(0)
    fast.values[0] = -1.0  # a copy: the layer is unchanged
    assert layer.sample(150.0, MESH.nodes).values[0] != -1.0
