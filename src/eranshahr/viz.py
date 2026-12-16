"""Maps of mesh fields with river and coast overlays (optional: needs matplotlib).

Install the extra with ``pip install eranshahr[viz]`` (or ``uv sync --extra viz``).
Importing this module never imports matplotlib; each function does, and raises an
``ImportError`` explaining the extra if it is missing. Functions draw on a given
matplotlib ``Axes`` (or a new figure) and return the axes, so maps compose; coordinates
are the run's planar metres, shown in kilometres (a sphere patch: its chart's plane).
A *global* sphere mesh is drawn in the Equal Earth projection (:func:`equal_earth`, the
EPSG:8857 formulas on the authalic sphere), its triangles across the antimeridian drawn
on both sides. Every map can instead be drawn in the (spherical) Mercator projection
(``projection="mercator"``; :func:`mercator`, :func:`plane_to_mercator`): the default
stays the run's plane or Equal Earth.

- :func:`plot_field`: a ``tripcolor`` map of a :class:`~eranshahr.mesh.fields.MeshField`
  (Gouraud shading, i.e. the P1 field itself);
- :func:`plot_rivers`: river centrelines with line widths following the channel width;
- :func:`plot_lines`: any planar shapely lines (coastlines);
- :func:`field_map`: a field with coast and rivers, titled, with a colour bar.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

import numpy as np
import shapely

from eranshahr.mesh.fields import MeshField
from eranshahr.mesh.spec import Mesh
from eranshahr.space.sphere import R_Q, unit_to_lonlat

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from eranshahr.features.river import RiverLayer
    from eranshahr.space.projection import Projection

__all__ = [
    "PROJECTIONS",
    "equal_earth",
    "field_map",
    "mercator",
    "plane_to_mercator",
    "plot_field",
    "plot_lines",
    "plot_rivers",
    "require_matplotlib",
]

_KM = 1e-3

_EE_A = (1.340264, -0.081106, 0.000893, 0.003796)

PROJECTIONS = ("native", "mercator")
"""The maps' projections: ``"native"`` (the run's plane, a patch's chart plane, or Equal
Earth for a global sphere mesh; the default) and ``"mercator"``."""

MERCATOR_MAX_LAT = 85.0
"""Latitudes beyond ±this (degrees) are clipped in :func:`mercator` (the poles are at
infinity)."""


def mercator(lonlat: Any, *, radius: float = R_Q) -> np.ndarray:
    """Spherical Mercator coordinates, metres, of ``(n, 2)`` longitude/latitude degrees on
    a sphere of ``radius``: ``x = R lambda``, ``y = R ln tan(pi/4 + phi/2)``, latitudes
    clipped to ``±MERCATOR_MAX_LAT``. Conformal: draw it with an equal aspect."""
    ll = np.atleast_2d(np.asarray(lonlat, dtype=np.float64))
    lam = np.radians(ll[:, 0])
    phi = np.radians(np.clip(ll[:, 1], -MERCATOR_MAX_LAT, MERCATOR_MAX_LAT))
    return np.column_stack([lam, np.log(np.tan(np.pi / 4 + phi / 2))]) * radius


def plane_to_mercator(xy: Any, projection: Projection, *, radius: float = R_Q) -> np.ndarray:
    """Mercator coordinates (metres) of planar points ``xy`` ``(n, 2)`` of ``projection``
    (a run's projection or a patch's chart projection)."""
    return mercator(
        projection.inverse(np.atleast_2d(np.asarray(xy, dtype=np.float64))), radius=radius
    )


def equal_earth(points: Any, *, radius: float = R_Q, lon_shift: Any = 0.0) -> np.ndarray:
    """Equal Earth (Šavrič, Patterson & Jenny 2018; EPSG:8857) coordinates, metres, of
    unit vectors ``points`` ``(n, 3)`` on the authalic sphere of ``radius`` (their
    ``z`` is the sine of the authalic latitude, as the ellipsoidal EPSG:8857 uses).
    ``lon_shift`` (radians, scalar or per point) is added to the longitude unwrapped, to
    draw a piece beyond ±180°."""
    u = np.asarray(points, dtype=np.float64)
    lam = np.arctan2(u[:, 1], u[:, 0]) + np.asarray(lon_shift, dtype=np.float64)
    beta = np.arcsin(np.clip(u[:, 2], -1.0, 1.0))
    a1, a2, a3, a4 = _EE_A
    m = np.sqrt(3.0) / 2.0
    th = np.arcsin(m * np.sin(beta))
    t2 = th * th
    t6 = t2 * t2 * t2
    x = (
        2.0
        * np.sqrt(3.0)
        * lam
        * np.cos(th)
        / (3.0 * (9 * a4 * t6 * t2 + 7 * a3 * t6 + 3 * a2 * t2 + a1))
    )
    y = th * (a1 + a2 * t2 + t6 * (a3 + a4 * t2))
    return np.column_stack([x, y]) * radius


def _crossing(mesh: Mesh) -> np.ndarray:
    lon = np.arctan2(mesh.nodes[:, 1], mesh.nodes[:, 0])[mesh.triangles]
    out: np.ndarray = lon.max(axis=1) - lon.min(axis=1) > np.pi
    return out


def _mercator_coords(mesh: Mesh) -> tuple[np.ndarray, np.ndarray]:
    """Mercator node coordinates (metres) and the triangles not crossing the
    antimeridian; a planar mesh needs a PROJ ``crs`` to find its longitudes."""
    if mesh.is_sphere:
        lonlat = unit_to_lonlat(mesh.nodes)
        keep = ~_crossing(mesh)
        return mercator(lonlat, radius=mesh.radius), mesh.triangles[keep]
    if not mesh.crs:
        raise ValueError("a planar mesh without a crs has no Mercator coordinates")
    from eranshahr.space.projection import ProjProjection

    return plane_to_mercator(mesh.xy, ProjProjection(mesh.crs)), mesh.triangles


def _plot_coords(mesh: Mesh, projection: str = "native") -> tuple[np.ndarray, np.ndarray]:
    """Node coordinates (metres) and triangles to draw: the stored plane, a patch's
    chart plane, or Equal Earth with antimeridian triangles duplicated on both sides;
    or Mercator (``projection="mercator"``)."""
    if projection not in PROJECTIONS:
        raise ValueError(f"unknown projection {projection!r}: {PROJECTIONS}")
    if projection == "mercator":
        return _mercator_coords(mesh)
    if not mesh.is_sphere or mesh.chart is not None:
        return mesh.xy, mesh.triangles
    lon = np.arctan2(mesh.nodes[:, 1], mesh.nodes[:, 0])
    cross = np.flatnonzero(_crossing(mesh))
    base = equal_earth(mesh.nodes, radius=mesh.radius)
    if not len(cross):
        return base, mesh.triangles
    keep = np.setdiff1d(np.arange(mesh.n_triangles), cross)
    parts, tris = [base], [mesh.triangles[keep]]
    offset = mesh.n_nodes
    for side in (1.0, -1.0):  # east copy (negative longitudes + 2π), west copy
        nodes = mesh.triangles[cross].ravel()
        shift = np.where(side * lon[nodes] < 0, side * 2 * np.pi, 0.0)
        parts.append(equal_earth(mesh.nodes[nodes], radius=mesh.radius, lon_shift=shift))
        tris.append(offset + np.arange(len(nodes)).reshape(-1, 3))
        offset += len(nodes)
    return np.concatenate(parts), np.concatenate(tris)


def require_matplotlib() -> Any:
    """``matplotlib.pyplot``, or ``ImportError`` naming the ``viz`` extra."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover (matplotlib is in the dev group)
        raise ImportError("eranshahr.viz needs matplotlib: pip install 'eranshahr[viz]'") from exc
    return plt


def _axes(ax: Axes | None) -> Axes:
    if ax is not None:
        return ax
    plt = require_matplotlib()
    _fig, new = plt.subplots(figsize=(9, 6.5), layout="constrained")
    new.set_aspect("equal")
    new.set_xlabel("x (km)")
    new.set_ylabel("y (km)")
    result: Axes = new
    return result


def plot_field(
    field: MeshField,
    ax: Axes | None = None,
    *,
    cmap: str = "viridis",
    vmin: float | None = None,
    vmax: float | None = None,
    norm: Any = None,
    colorbar: str | None = None,
    projection: str = "native",
) -> Axes:
    """Draw the P1 field (``tripcolor`` with Gouraud shading); ``colorbar`` labels a
    colour bar if given. A global sphere mesh is drawn in Equal Earth (``"native"``), or
    any mesh in Mercator (``projection="mercator"``)."""
    ax = _axes(ax)
    mesh = field.mesh
    xy, triangles = _plot_coords(mesh, projection)
    values = np.asarray(field.values)
    if (
        projection == "native" and len(xy) > mesh.n_nodes
    ):  # duplicated antimeridian nodes carry their values
        dup = mesh.triangles[_crossing(mesh)].ravel()
        values = np.concatenate([values, values[dup], values[dup]])
    x, y = xy[:, 0] * _KM, xy[:, 1] * _KM
    kwargs: dict[str, Any] = {"cmap": cmap, "shading": "gouraud"}
    if norm is not None:
        kwargs["norm"] = norm
    else:
        kwargs.update(vmin=vmin, vmax=vmax)
    tripcolor: Any = ax.tripcolor  # (overloads cannot see the shading in **kwargs)
    art = tripcolor(x, y, triangles, values, **kwargs)
    if colorbar is not None:
        ax.figure.colorbar(art, ax=ax, label=colorbar, shrink=0.8)
    if projection == "native" and mesh.is_sphere and mesh.chart is None:  # ±180°, poles
        corner = equal_earth(np.array([[-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]), radius=mesh.radius)
        ax.set_xlim(-abs(corner[0, 0]) * _KM, abs(corner[0, 0]) * _KM)
        ax.set_ylim(-corner[1, 1] * _KM, corner[1, 1] * _KM)
        return ax
    ax.set_xlim(x.min(), x.max())
    ax.set_ylim(y.min(), y.max())
    return ax


def plot_lines(
    lines: Iterable[Any],
    ax: Axes | None = None,
    *,
    color: str = "black",
    linewidth: float = 0.6,
    mercator_from: Projection | None = None,
) -> Axes:
    """Draw planar shapely (Multi)LineStrings or polygon boundaries; with
    ``mercator_from`` (the lines' projection) in Mercator."""
    ax = _axes(ax)
    for geom in lines:
        g = geom.boundary if geom.geom_type in ("Polygon", "MultiPolygon") else geom
        for part in shapely.get_parts(g):
            c = shapely.get_coordinates(part)
            if mercator_from is not None and len(c):
                c = plane_to_mercator(c, mercator_from)
            c = c * _KM
            if len(c) > 1:
                ax.plot(c[:, 0], c[:, 1], color=color, linewidth=linewidth)
    return ax


def plot_rivers(
    rivers: RiverLayer,
    ax: Axes | None = None,
    *,
    color: str = "#1f5fbf",
    width_scale: float = 1.0 / 250.0,
    min_linewidth: float = 0.3,
    max_linewidth: float = 4.0,
) -> Axes:
    """Draw river centrelines, each polyline segment ``width * width_scale`` points
    wide (clipped to ``[min_linewidth, max_linewidth]``): channel width at a glance."""
    from matplotlib.collections import LineCollection

    ax = _axes(ax)
    segs: list[Any] = []
    widths: list[float] = []
    for fid in rivers.ids:
        pts, s = rivers.centreline(fid)
        if len(pts) < 2:
            continue
        mid = (s[1:] + s[:-1]) / 2
        w = rivers.width(fid, mid)
        segs.extend(np.stack([pts[:-1], pts[1:]], axis=1) * _KM)
        widths.extend(np.clip(w * width_scale, min_linewidth, max_linewidth).tolist())
    if segs:
        ax.add_collection(LineCollection(segs, linewidths=widths, colors=color, capstyle="round"))
    return ax


def field_map(
    field: MeshField,
    *,
    title: str,
    label: str,
    coast: Iterable[Any] = (),
    rivers: RiverLayer | None = None,
    cmap: str = "viridis",
    vmin: float | None = None,
    vmax: float | None = None,
    norm: Any = None,
    projection: str = "native",
    source: Projection | None = None,
) -> Figure:
    """A complete map: the field, the coastline (black) and the rivers (blue). In
    Mercator (``projection="mercator"``) the coastline is reprojected from ``source``
    (the run's projection) and the rivers are left out (their widths are planar)."""
    ax = plot_field(
        field, cmap=cmap, vmin=vmin, vmax=vmax, norm=norm, colorbar=label, projection=projection
    )
    if projection == "mercator":
        if source is None:
            raise ValueError("a Mercator map needs the coastline's source projection")
        plot_lines(coast, ax, mercator_from=source)
    else:
        plot_lines(coast, ax)
        if rivers is not None:
            plot_rivers(rivers, ax)
    ax.set_title(title)
    fig: Figure = ax.figure  # type: ignore[assignment]
    return fig
