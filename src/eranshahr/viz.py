"""Maps of mesh fields with river and coast overlays (optional: needs matplotlib).

Install the extra with ``pip install eranshahr[viz]`` (or ``uv sync --extra viz``).
Importing this module never imports matplotlib; each function does, and raises an
``ImportError`` explaining the extra if it is missing. Functions draw on a given
matplotlib ``Axes`` (or a new figure) and return the axes, so maps compose; coordinates
are the run's planar metres, shown in kilometres.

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

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from eranshahr.features.river import RiverLayer

__all__ = ["field_map", "plot_field", "plot_lines", "plot_rivers", "require_matplotlib"]

_KM = 1e-3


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
) -> Axes:
    """Draw the P1 field (``tripcolor`` with Gouraud shading); ``colorbar`` labels a
    colour bar if given."""
    ax = _axes(ax)
    mesh = field.mesh
    x, y = mesh.nodes[:, 0] * _KM, mesh.nodes[:, 1] * _KM
    kwargs: dict[str, Any] = {"cmap": cmap, "shading": "gouraud"}
    if norm is not None:
        kwargs["norm"] = norm
    else:
        kwargs.update(vmin=vmin, vmax=vmax)
    tripcolor: Any = ax.tripcolor  # (overloads cannot see the shading in **kwargs)
    art = tripcolor(x, y, mesh.triangles, np.asarray(field.values), **kwargs)
    if colorbar is not None:
        ax.figure.colorbar(art, ax=ax, label=colorbar, shrink=0.8)
    ax.set_xlim(x.min(), x.max())
    ax.set_ylim(y.min(), y.max())
    return ax


def plot_lines(
    lines: Iterable[Any],
    ax: Axes | None = None,
    *,
    color: str = "black",
    linewidth: float = 0.6,
) -> Axes:
    """Draw planar shapely (Multi)LineStrings or polygon boundaries."""
    ax = _axes(ax)
    for geom in lines:
        g = geom.boundary if geom.geom_type in ("Polygon", "MultiPolygon") else geom
        for part in shapely.get_parts(g):
            c = shapely.get_coordinates(part) * _KM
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
) -> Figure:
    """A complete map: the field, the coastline (black) and the rivers (blue)."""
    ax = plot_field(field, cmap=cmap, vmin=vmin, vmax=vmax, norm=norm, colorbar=label)
    plot_lines(coast, ax)
    if rivers is not None:
        plot_rivers(rivers, ax)
    ax.set_title(title)
    fig: Figure = ax.figure  # type: ignore[assignment]
    return fig
