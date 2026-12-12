"""Saving and loading meshes with meshio, tags and crs included.

Owner: impl-mesh.

So that users without a mesh-generation plugin can run with distributed meshes, a mesh
written by :func:`write_mesh` and read back by :func:`read_mesh` is identical: node
coordinates bit-for-bit, triangles in the same order, the same tags with the same edge
sets, and the same ``crs``.

Encoding (meshio): triangles as a ``"triangle"`` cell block; each tag as ``"line"`` cells
(the tagged node pairs). Integer cell data ``"gmsh:physical"`` (and an equal
``"gmsh:geometrical"``) holds the tag number per cell, ``0`` for triangles, and
``field_data[tag_name] = [tag_number, 1]`` names it (gmsh physical-name convention, so
gmsh itself reads the tags as physical groups). Tag numbers are assigned in sorted tag
order starting at 1; an edge with several tags is written once per tag. The derived
``"boundary"`` tag is not written. ``crs`` is stored in a way the chosen format preserves
(document it in this module), or ``None`` if absent.

**crs encoding**: one more ``field_data`` entry, ``[0, 2]`` (dimension 2, number 0: it
names the triangles' physical group ``0``), whose name is :data:`CRS_PREFIX` followed by
the crs percent-encoded (``urllib.parse.quote`` keeping ``+=,:._-/`` readable; spaces,
quotes and backslashes are escaped), e.g. ``eranshahr:crs=+proj=laea%20+lat_0=33``. In
``.msh`` it is a ``$PhysicalNames`` line, so gmsh and meshio carry it along. No entry
means ``crs is None``. Tag names may not contain ``"``, ``\\``, line breaks, or start with
:data:`CRS_PREFIX` (``ValueError``): gmsh 2.2 physical names cannot hold them.

Formats: ``.msh`` is written as **gmsh 2.2** (``meshio.write(..., file_format="gmsh22")``,
meshio's own writer: no gmsh dependency) and must round-trip exactly. (meshio's gmsh 4.1
writer refuses mixed triangle/line cells without ``gmsh:dim_tags``, and its reader then
loses the physical tags.) Implementers may support more formats (e.g. ``.vtu`` for
visualisation, which drops ``field_data``) and must state which round-trip.

Supported here: only ``.msh`` (binary gmsh 2.2: doubles are stored bit-for-bit), which
round-trips exactly. :func:`read_mesh` also accepts other gmsh versions through meshio,
but only gmsh 2.2 files are guaranteed to keep the tags.

Reading (:func:`from_meshio`) is lenient where gmsh files commonly differ and strict where
the tags could be misread: ``"vertex"`` cells are ignored, ``"line"`` cells with physical
number ``0`` (untagged) are ignored, physical groups of other dimensions are ignored;
a tagged line whose number has no dimension-1 name, two names for one number, several
crs entries, other cell types, non-zero ``z`` coordinates, or no triangles raise
``ValueError``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Final
from urllib.parse import quote, unquote

import meshio
import numpy as np
from numpy.typing import NDArray

from eranshahr.mesh.spec import Mesh

__all__ = [
    "CRS_PREFIX",
    "SUPPORTED_SUFFIXES",
    "from_meshio",
    "read_mesh",
    "to_meshio",
    "write_mesh",
]

CRS_PREFIX: Final = "eranshahr:crs="
"""Physical-name prefix of the entry that stores the mesh's crs."""

SUPPORTED_SUFFIXES: Final = (".msh",)
"""File suffixes :func:`write_mesh` and :func:`read_mesh` accept (case-insensitive)."""

_CRS_SAFE: Final = "+=,:._-/"
_FORBIDDEN_IN_NAMES: Final = ('"', "\\", "\n", "\r")
_C_INT: Final = np.dtype("i")


def to_meshio(mesh: Mesh) -> Any:
    """A ``meshio.Mesh`` with the encoding described in the module docstring."""
    names = sorted(mesh.tags)
    for name in names:
        if any(ch in name for ch in _FORBIDDEN_IN_NAMES) or name.startswith(CRS_PREFIX):
            raise ValueError(
                f"tag name {name!r} cannot be stored as a gmsh physical name (no quotes, "
                f"backslashes or line breaks, and no {CRS_PREFIX!r} prefix)"
            )
    cells: list[tuple[str, NDArray[np.intp]]] = [("triangle", np.asarray(mesh.triangles))]
    physical: list[NDArray[Any]] = [np.zeros(mesh.n_triangles, dtype=_C_INT)]
    field_data: dict[str, NDArray[Any]] = {}
    lines = [mesh.tags[name] for name in names]
    numbers = [np.full(len(e), k + 1, dtype=_C_INT) for k, e in enumerate(lines)]
    if any(len(e) for e in lines):
        cells.append(("line", np.concatenate(lines)))
        physical.append(np.concatenate(numbers))
    for k, name in enumerate(names):
        field_data[name] = np.array([k + 1, 1], dtype=_C_INT)
    if mesh.crs is not None:
        field_data[CRS_PREFIX + quote(mesh.crs, safe=_CRS_SAFE)] = np.array([0, 2], dtype=_C_INT)
    return meshio.Mesh(
        np.asarray(mesh.nodes),
        cells,
        cell_data={
            "gmsh:physical": physical,
            "gmsh:geometrical": [p.copy() for p in physical],
        },
        field_data=field_data,
    )


def from_meshio(m: Any) -> Mesh:
    """Inverse of :func:`to_meshio`; ``ValueError`` if ``m`` has no triangles or its tag
    encoding is inconsistent. Mesh invariants are validated by ``Mesh``."""
    points = np.asarray(m.points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] not in (2, 3):
        raise ValueError(f"points must have shape (N, 2) or (N, 3), got {points.shape}")
    if points.shape[1] == 3 and np.any(points[:, 2] != 0):
        raise ValueError("mesh is not planar: some z coordinates are non-zero")
    nodes = np.ascontiguousarray(points[:, :2])

    crs: str | None = None
    names: dict[int, str] = {}
    for key, value in m.field_data.items():
        entry = np.asarray(value).ravel()
        if len(entry) < 2:
            raise ValueError(f"field_data[{key!r}] must be [number, dimension], got {value!r}")
        number, dim = int(entry[0]), int(entry[1])
        if key.startswith(CRS_PREFIX):
            if crs is not None:
                raise ValueError("more than one crs entry in field_data")
            crs = unquote(key[len(CRS_PREFIX) :])
        elif dim == 1:
            if number in names:
                raise ValueError(f"tag number {number} is named both {names[number]!r} and {key!r}")
            names[number] = key

    physical = m.cell_data.get("gmsh:physical")
    triangles: list[NDArray[Any]] = []
    tagged: dict[str, list[NDArray[Any]]] = {name: [] for name in names.values()}
    for k, block in enumerate(m.cells):
        data = np.asarray(block.data)
        if block.type == "triangle":
            triangles.append(data)
        elif block.type == "line":
            if physical is None:
                if len(data):
                    raise ValueError("line cells without 'gmsh:physical' tag numbers")
                continue
            nums = np.asarray(physical[k]).ravel()
            if len(nums) != len(data):
                raise ValueError("'gmsh:physical' does not match the line cells")
            unknown = set(np.unique(nums).tolist()) - set(names) - {0}
            if unknown:
                raise ValueError(f"line cells carry unnamed tag numbers {sorted(unknown)}")
            for number, name in names.items():
                tagged[name].append(data[nums == number])
        elif block.type != "vertex":
            raise ValueError(f"unsupported cell type {block.type!r} (triangles and lines only)")
    if not triangles:
        raise ValueError("the mesh has no triangles")
    tags = {
        name: np.concatenate(parts) if parts else np.zeros((0, 2), dtype=np.intp)
        for name, parts in tagged.items()
    }
    return Mesh(nodes, np.concatenate(triangles), tags, crs=crs)


def _format(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise ValueError(
            f"unsupported mesh file suffix {path.suffix!r} (supported: {list(SUPPORTED_SUFFIXES)})"
        )
    return suffix


def write_mesh(mesh: Mesh, path: str | Path) -> None:
    """Write ``mesh`` to ``path``; the suffix picks the format (``ValueError`` if
    unsupported)."""
    path = Path(path)
    _format(path)
    m = to_meshio(mesh)
    meshio.write(path, m, file_format="gmsh22", binary=True)


def read_mesh(path: str | Path) -> Mesh:
    """Read a mesh written by :func:`write_mesh`."""
    path = Path(path)
    _format(path)
    return from_meshio(meshio.read(path, file_format="gmsh"))
