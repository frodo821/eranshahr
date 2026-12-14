"""P1 (continuous piecewise-linear) fields on a mesh, and layers backed by them.

Owner: impl-fields (``MeshField``'s data layout, validation and ``with_values`` /
``from_function`` are contract and implemented).

A :class:`MeshField` holds one value per mesh node; between nodes it is linear on each
triangle. Units are the field's own (e.g. persons per square metre); integrals are in
that unit times square metres; gradients in that unit per metre.

A :class:`MeshFieldLayer` is a :class:`~eranshahr.layers.base.Layer` whose value at time
``t`` is the linear-in-time interpolation of snapshots (e.g. 100-year paleoclimate steps).
It supports ``integrate(t, region)`` as well as point sampling.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

from eranshahr.core.provenance import Provenance, Source, SourceKind
from eranshahr.features import cut as _cut
from eranshahr.layers.base import Layer, Points, Sample, Values, as_points
from eranshahr.mesh.spec import Mesh

if TYPE_CHECKING:
    from eranshahr.features.base import Region

__all__ = ["MeshField", "MeshFieldLayer", "default_tol"]

DEFAULT_REL_TOL = 0.01
"""Suggested polygonisation tolerance, relative to the median edge length."""


def default_tol(mesh: Mesh) -> float:
    """A reasonable polygonisation tolerance (metres) for curves on this mesh:
    ``DEFAULT_REL_TOL`` times the mesh's median edge length (e.g. to pick a feature
    layer's ``tol``)."""
    return DEFAULT_REL_TOL * mesh.median_edge_length


@dataclass(frozen=True, eq=False, init=False)
class MeshField:
    """Nodal values ``(N,)`` (finite float64, stored read-only) on ``mesh``."""

    mesh: Mesh
    values: Values

    def __init__(self, mesh: Mesh, values: ArrayLike) -> None:
        object.__setattr__(self, "mesh", mesh)
        vals = np.array(values, dtype=np.float64)
        if vals.shape != (self.mesh.n_nodes,):
            raise ValueError(f"expected {self.mesh.n_nodes} nodal values, got shape {vals.shape}")
        if not np.all(np.isfinite(vals)):
            raise ValueError("field values must be finite")
        vals.setflags(write=False)
        object.__setattr__(self, "values", vals)

    @classmethod
    def from_function(cls, mesh: Mesh, fn: Callable[[Points], ArrayLike]) -> MeshField:
        """Nodal interpolation: ``values = fn(mesh.nodes)``."""
        raw = np.asarray(fn(mesh.nodes), dtype=np.float64)
        return cls(mesh, np.array(np.broadcast_to(raw, (mesh.n_nodes,))))

    @classmethod
    def from_layer(cls, layer: Layer, mesh: Mesh, t: float) -> MeshField:
        """Nodal interpolation of any layer at time ``t``:
        ``layer.values(t, mesh.sample_points)`` (``mesh.nodes`` on a plane mesh). Lets a
        non-mesh layer (e.g. one with overrides) be integrated."""
        return cls(mesh, layer.values(t, mesh.sample_points))

    def with_values(self, values: ArrayLike) -> MeshField:
        return MeshField(self.mesh, np.asarray(values, dtype=np.float64))

    def evaluate(self, points: ArrayLike, *, outside: float = np.nan) -> Values:
        """Value at each point (``(n, 2)`` metres; on a sphere mesh unit vectors ``(n, 3)``
        or a patch's plane points) by barycentric interpolation in the containing triangle
        (``Mesh.barycentric``); ``outside`` for points off the mesh. Exact at nodes;
        continuous across edges."""
        pts = points if self.mesh.is_sphere else as_points(points)
        tri, bary = self.mesh.barycentric(pts)
        out: Values = np.full(len(tri), float(outside))
        on = tri >= 0
        if np.any(on):
            corner_values = self.values[self.mesh.triangles[tri[on]]]
            out[on] = np.einsum("ij,ij->i", bary[on], corner_values)
        return out

    def integrate(self, region: Region | None = None, *, tol: float | None = None) -> float:
        """``∫ f dA`` over the mesh, or over ``region ∩ mesh``.

        Whole mesh: ``sum(area_T * mean(f at T's nodes))`` (exact for P1). Region:
        ``eranshahr.features.cut`` on ``region.polygon(tol)`` (exact for the polygon).
        ``tol`` is passed through unchanged (``None``: the region chooses; feature regions
        always use their layer's own tolerance).
        """
        if region is None:
            mesh = self.mesh
            means = self.values[mesh.triangles].mean(axis=1)
            return float(np.dot(mesh.triangle_areas, means))
        weights = _cut.cut_weights(self.mesh, region.polygon(tol))
        return float(np.dot(weights, self.values))

    def gradient(self) -> NDArray[np.float64]:
        """``(M, 2)`` gradient on each triangle (constant per triangle for P1). Sphere
        meshes: ``(M, 3)``, the gradient in the plane of each flat triangle (a 3-D vector
        tangent to it, per metre)."""
        mesh = self.mesh
        if mesh.is_sphere:
            p = mesh.positions[mesh.triangles]
            e = np.roll(p, 1, axis=1) - np.roll(p, -1, axis=1)  # edge opposite k, CCW
            n = mesh.triangle_normals
            grad_lam = np.cross(n[:, None, :], e) / (2.0 * mesh.chord_areas)[:, None, None]
            g3: NDArray[np.float64] = np.einsum("mk,mki->mi", self.values[mesh.triangles], grad_lam)
            return g3
        corners = mesh.nodes[mesh.triangles]
        f = self.values[mesh.triangles]
        e1 = corners[:, 1] - corners[:, 0]
        e2 = corners[:, 2] - corners[:, 0]
        d1 = f[:, 1] - f[:, 0]
        d2 = f[:, 2] - f[:, 0]
        det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
        gx = (d1 * e2[:, 1] - d2 * e1[:, 1]) / det
        gy = (e1[:, 0] * d2 - e2[:, 0] * d1) / det
        out: NDArray[np.float64] = np.column_stack([gx, gy])
        return out


class MeshFieldLayer(Layer):
    """A layer interpolating mesh-field snapshots linearly in time.

    ``times``: strictly increasing astronomical years ``(T,)``; ``snapshots``: ``(T, N)``
    nodal values. Between two times the nodal values are interpolated linearly; outside
    ``[times[0], times[-1]]``, ``extrapolate="clamp"`` holds the end snapshot and
    ``"error"`` raises ``ValueError``. A single snapshot is constant in time (always
    clamped). Every sampled point has the layer's single provenance
    (``Source(kind, source or name, detail)``); points off the mesh get ``outside``.
    """

    def __init__(
        self,
        name: str,
        mesh: Mesh,
        times: Sequence[float] | ArrayLike,
        snapshots: ArrayLike,
        *,
        kind: SourceKind = SourceKind.SYNTHETIC,
        source: str | None = None,
        detail: str = "",
        extrapolate: Literal["clamp", "error"] = "error",
        outside: float = np.nan,
    ) -> None:
        super().__init__(name)
        tms = np.array(times, dtype=np.float64).reshape(-1)
        if len(tms) == 0:
            raise ValueError("a mesh field layer needs at least one snapshot time")
        if not np.all(np.isfinite(tms)):
            raise ValueError("snapshot times must be finite")
        if np.any(np.diff(tms) <= 0):
            raise ValueError("snapshot times must be strictly increasing")
        snaps = np.array(snapshots, dtype=np.float64)
        if snaps.shape != (len(tms), mesh.n_nodes):
            raise ValueError(
                f"expected snapshots of shape {(len(tms), mesh.n_nodes)}, got {snaps.shape}"
            )
        if extrapolate not in ("clamp", "error"):
            raise ValueError(f"extrapolate must be 'clamp' or 'error', got {extrapolate!r}")
        tms.setflags(write=False)
        self._mesh = mesh
        self.times: NDArray[np.float64] = tms
        """Snapshot times (astronomical years), strictly increasing, read-only."""
        self._fields = tuple(MeshField(mesh, row) for row in snaps)
        self.extrapolate: Literal["clamp", "error"] = extrapolate
        self.outside = float(outside)
        self.provenance = Provenance.of(Source(kind, source or name, detail))
        """The single provenance of every sampled value."""

    @classmethod
    def constant(cls, name: str, field: MeshField, **kwargs: object) -> MeshFieldLayer:
        """A layer holding one field for all time."""
        options = cast("dict[str, Any]", kwargs)
        return cls(name, field.mesh, [0.0], field.values[np.newaxis, :], **options)

    @property
    def mesh(self) -> Mesh:
        """The layer's mesh (never ``None``; see ``Layer.mesh``)."""
        return self._mesh

    @property
    def snapshots(self) -> tuple[MeshField, ...]:
        """The snapshot fields, one per entry of :attr:`times`."""
        return self._fields

    def field_at(self, t: float) -> MeshField:
        """The interpolated snapshot at time ``t``."""
        t = float(t)
        if not np.isfinite(t):
            raise ValueError(f"time must be finite, got {t}")
        times, fields = self.times, self._fields
        if len(fields) == 1:
            return fields[0]
        if t < times[0] or t > times[-1]:
            if self.extrapolate == "error":
                raise ValueError(
                    f"layer {self.name!r}: time {t} outside the snapshot range "
                    f"[{times[0]}, {times[-1]}] (use extrapolate='clamp' to hold the ends)"
                )
            return fields[0] if t < times[0] else fields[-1]
        i = int(np.searchsorted(times, t, side="right")) - 1
        if times[i] == t:
            return fields[i]
        w = (t - times[i]) / (times[i + 1] - times[i])
        return MeshField(self._mesh, (1.0 - w) * fields[i].values + w * fields[i + 1].values)

    def sample(self, t: float, points: ArrayLike) -> Sample:
        """Values at ``points``. Fast path: when ``points`` *is* the mesh's ``nodes``
        array (the same object, as systems pass it), the nodal values are returned
        without locating the points (the same values up to rounding: a node interpolates
        to its own value)."""
        field = self.field_at(t)
        if points is self._mesh.nodes or points is self._mesh.sample_points:
            return Sample.uniform(np.array(field.values, dtype=np.float64), self.provenance)
        values = field.evaluate(points, outside=self.outside)
        return Sample.uniform(values, self.provenance)

    def integrate(
        self, t: float, region: Region | None = None, *, tol: float | None = None
    ) -> float:
        """``field_at(t).integrate(region, tol=tol)``."""
        return self.field_at(t).integrate(region, tol=tol)
