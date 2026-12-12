"""The ``gmsh`` mesh backend.

Owner: impl-mesh.

Contract (see ``eranshahr.mesh.backend.MeshBackend`` and ``eranshahr.mesh.spec``):

- the domain (outer ring and holes) becomes a plane surface; every ring vertex is a mesh
  node and boundary edges subdivide the ring's segments;
- every ``ConstraintCurve`` is embedded in the surface (``gmsh.model.mesh.embed``), its
  vertices are mesh nodes, and the mesh edges along it carry its tag;
- element size follows ``spec.size_at`` (a size callback or a background field sampled
  from it), clipped to ``[min_size, max_size]``;
- deterministic: fixed algorithm and options, ``General.NumThreads = 1``, a fixed
  ``Mesh.RandomSeed``; the result is renumbered to drop unused nodes and oriented CCW;
- ``import gmsh`` happens inside :meth:`GmshBackend.generate` (so discovering the plugin
  is cheap) and gmsh is initialised/finalised around each call, leaving no global state.

Implementation notes:

- Geometry uses gmsh's built-in (``geo``) kernel: one gmsh point per distinct vertex (ring
  and constraint vertices within ``1e-9 *`` the domain size are merged, as ``MeshSpec``
  treats them as shared; the first occurrence, ring vertices first, wins), one straight
  line per ring or constraint segment.
- Size: a uniform spec sets ``Mesh.MeshSizeMin = Mesh.MeshSizeMax = size`` (the constant
  clipped to ``[min_size, max_size]``, i.e. ``spec.size_at``); a size function is
  evaluated through ``gmsh.model.mesh.setSizeCallback`` within ``[min_size, max_size]``
  (exceptions raised by it are re-raised after meshing). Sizes from points, curvature
  and boundary extension are switched off so that only ``spec.size_at`` decides.
- Algorithm 6 (Frontal-Delaunay), first order, no recombination, ``Mesh.RandomSeed = 1``,
  one thread. gmsh's terminal output is off; its log is attached to errors.
- Output: nodes in gmsh node-tag order with domain and constraint vertices set to the
  spec's exact coordinates; triangles in gmsh element order, made counter-clockwise.
- Calls are serialised with a lock (gmsh is a process-global singleton). If gmsh is
  already initialised by other code, :meth:`GmshBackend.generate` refuses
  (``RuntimeError``) rather than finalising someone else's session.
"""

from __future__ import annotations

import threading
from collections.abc import Sequence
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from eranshahr.layers.base import Points
from eranshahr.mesh.backend import BackendCapabilities, check_supported
from eranshahr.mesh.spec import Mesh, MeshSpec

__all__ = ["BACKEND_NAME", "GmshBackend"]

BACKEND_NAME: Final = "gmsh"

_RANDOM_SEED: Final = 1
_ALGORITHM_FRONTAL_DELAUNAY: Final = 6
_MERGE_REL_TOL: Final = 1e-9
"""Vertices closer than this times the domain size are one gmsh point (as in MeshSpec)."""
_LOG_LINES: Final = 20

_LOCK: Final = threading.Lock()


class GmshBackend:
    """Backend ``"gmsh"``: constrained, size-graded triangulation with gmsh."""

    name: Final = BACKEND_NAME
    capabilities: Final = BackendCapabilities(
        interior_constraints=True, size_field=True, holes=True
    )

    def generate(self, spec: MeshSpec) -> Mesh:
        """Mesh ``spec`` with gmsh (see the module docstring). Deterministic for a given
        spec and gmsh version. ``RuntimeError`` if gmsh fails or is already initialised
        by other code; gmsh is always finalised before returning or raising."""
        check_supported(self, spec)
        import gmsh

        with _LOCK:
            if gmsh.isInitialized():
                raise RuntimeError(
                    "gmsh is already initialised by other code; the gmsh mesh backend "
                    "initialises and finalises gmsh itself (call gmsh.finalize() first)"
                )
            gmsh.initialize(argv=[], readConfigFiles=False, run=False, interruptible=False)
            try:
                gmsh.option.setNumber("General.Terminal", 0)
                gmsh.logger.start()
                try:
                    return _generate(gmsh, spec)
                except Exception as exc:
                    if type(exc) is not Exception:  # gmsh raises bare Exception
                        raise
                    log = gmsh.logger.get()[-_LOG_LINES:]
                    detail = "\n".join(log)
                    raise RuntimeError(
                        f"gmsh failed to mesh the spec: {exc}"
                        + (f"\ngmsh log (last lines):\n{detail}" if detail else "")
                    ) from exc
            finally:
                try:
                    gmsh.logger.stop()
                finally:
                    gmsh.finalize()


def _size_bounds(spec: MeshSpec) -> tuple[float, float]:
    """``(MeshSizeMin, MeshSizeMax)``: the clipped constant twice for a uniform spec (no
    size callback is registered then, so gmsh meshes at ``MeshSizeMax``), else the
    spec's bounds."""
    if spec.is_uniform:
        h = float(spec.size_at(spec.outer[:1])[0])
        return h, h
    assert spec.min_size is not None
    assert spec.max_size is not None
    return float(spec.min_size), float(spec.max_size)


def _set_options(gmsh: Any, spec: MeshSpec) -> None:
    size_min, size_max = _size_bounds(spec)
    numbers = {
        "General.Terminal": 0,
        "General.NumThreads": 1,
        "Mesh.MaxNumThreads1D": 1,
        "Mesh.MaxNumThreads2D": 1,
        "Mesh.RandomSeed": _RANDOM_SEED,
        "Mesh.Algorithm": _ALGORITHM_FRONTAL_DELAUNAY,
        "Mesh.ElementOrder": 1,
        "Mesh.RecombineAll": 0,
        "Mesh.MeshSizeFactor": 1.0,
        "Mesh.MeshSizeFromPoints": 0,
        "Mesh.MeshSizeFromCurvature": 0,
        "Mesh.MeshSizeExtendFromBoundary": 0,
        "Mesh.MeshSizeMin": size_min,
        "Mesh.MeshSizeMax": size_max,
        "Geometry.AutoCoherence": 0,
    }
    for key, value in numbers.items():
        gmsh.option.setNumber(key, value)


def _merged_vertices(spec: MeshSpec) -> tuple[Points, NDArray[np.intp]]:
    """All ring and constraint vertices (rings first, in order) and, for each, the index
    of the first vertex within the merge tolerance (its representative)."""
    groups = [spec.outer, *spec.holes, *(c.points for c in spec.constraints)]
    verts = np.concatenate(groups)
    scale = float(np.ptp(np.concatenate([spec.outer, *spec.holes]), axis=0).max())
    near = cKDTree(verts).query_ball_point(verts, r=_MERGE_REL_TOL * scale)
    rep = np.array([min(ix) for ix in near], dtype=np.intp)
    while np.any(rep[rep] != rep):  # collapse chains so every rep is its own rep
        rep = rep[rep]
    return verts, rep


def _generate(gmsh: Any, spec: MeshSpec) -> Mesh:
    _set_options(gmsh, spec)
    gmsh.model.add("eranshahr")
    geo = gmsh.model.geo

    verts, rep = _merged_vertices(spec)
    point_tag = np.zeros(len(verts), dtype=np.intp)
    for i in range(len(verts)):
        if rep[i] == i:
            point_tag[i] = geo.addPoint(float(verts[i, 0]), float(verts[i, 1]), 0.0)
    point_tag = point_tag[rep]

    def add_lines(first: int, count: int, closed: bool) -> list[int]:
        tags = point_tag[first : first + count].tolist()
        ends = [*tags[1:], tags[0]] if closed else tags[1:]
        return [int(geo.addLine(a, b)) for a, b in zip(tags, ends, strict=False)]

    offset = 0
    loops = []
    for ring in (spec.outer, *spec.holes):
        loops.append(geo.addCurveLoop(add_lines(offset, len(ring), closed=True)))
        offset += len(ring)
    surface = geo.addPlaneSurface(loops)
    curve_lines: list[tuple[str, list[int]]] = []
    for c in spec.constraints:
        curve_lines.append((c.tag, add_lines(offset, len(c.points), closed=c.closed)))
        offset += len(c.points)
    geo.synchronize()

    embedded = [line for _, lines in curve_lines for line in lines]
    if embedded:
        gmsh.model.mesh.embed(1, embedded, 2, surface)

    errors: list[BaseException] = []
    if not spec.is_uniform:
        assert spec.max_size is not None  # required with a size function
        fallback = float(spec.max_size)

        def size_callback(dim: int, tag: int, x: float, y: float, z: float, lc: float) -> float:
            if errors:
                return fallback
            try:
                return float(spec.size_at(np.array([[x, y]]))[0])
            except Exception as exc:  # re-raised after meshing
                errors.append(exc)
                return fallback

        gmsh.model.mesh.setSizeCallback(size_callback)

    gmsh.model.mesh.generate(2)
    if errors:
        raise errors[0]

    return _extract(gmsh, spec, surface, verts, point_tag, curve_lines)


def _extract(
    gmsh: Any,
    spec: MeshSpec,
    surface: int,
    verts: Points,
    point_tag: NDArray[np.intp],
    curve_lines: Sequence[tuple[str, list[int]]],
) -> Mesh:
    node_tags, coords, _ = gmsh.model.mesh.getNodes()
    node_tags = np.asarray(node_tags, dtype=np.int64)
    order = np.argsort(node_tags, kind="stable")
    node_tags = node_tags[order]
    nodes = np.asarray(coords, dtype=np.float64).reshape(-1, 3)[order, :2].copy()

    def index_of(tags: Any) -> NDArray[np.intp]:
        t = np.asarray(tags, dtype=np.int64)
        pos = np.minimum(np.searchsorted(node_tags, t), len(node_tags) - 1)
        if np.any(node_tags[pos] != t):
            raise RuntimeError("gmsh returned an element with an unknown node")
        return pos.astype(np.intp)

    # Pin geometry vertices to the spec's exact coordinates.
    for tag, i in _first_occurrence(point_tag):
        node = gmsh.model.mesh.getNodes(0, int(tag))[0]
        if len(node) != 1:
            raise RuntimeError(f"gmsh point {tag} has {len(node)} mesh nodes")
        nodes[index_of(node)[0]] = verts[i]

    tris = _elements(gmsh, 2, surface, element_type=2, n_nodes=3)
    tris = index_of(tris.ravel()).reshape(-1, 3)
    p = nodes[tris]
    cross = (p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1]) - (p[:, 1, 1] - p[:, 0, 1]) * (
        p[:, 2, 0] - p[:, 0, 0]
    )
    tris = np.where((cross < 0)[:, None], tris[:, [0, 2, 1]], tris)

    tag_edges: dict[str, list[NDArray[np.intp]]] = {}
    for name, lines in curve_lines:
        for line in lines:
            seg = _elements(gmsh, 1, line, element_type=1, n_nodes=2)
            tag_edges.setdefault(name, []).append(index_of(seg.ravel()).reshape(-1, 2))

    used = np.unique(tris)
    remap = np.full(len(nodes), -1, dtype=np.intp)
    remap[used] = np.arange(len(used), dtype=np.intp)
    tags = {name: remap[np.concatenate(parts)] for name, parts in sorted(tag_edges.items())}
    if any(np.any(t < 0) for t in tags.values()):
        raise RuntimeError("gmsh tagged an edge whose nodes are in no triangle")
    return Mesh(nodes[used], remap[tris], tags, crs=spec.crs)


def _first_occurrence(point_tag: NDArray[np.intp]) -> list[tuple[int, int]]:
    """``(gmsh point tag, first vertex index)`` for each distinct point, by tag."""
    tags, first = np.unique(point_tag, return_index=True)
    return list(zip(tags.tolist(), first.tolist(), strict=True))


def _elements(gmsh: Any, dim: int, tag: int, *, element_type: int, n_nodes: int) -> Any:
    """Node tags ``(k, n_nodes)`` of the elements of one entity, which must all be of
    ``element_type`` (gmsh: 1 = 2-node line, 2 = 3-node triangle)."""
    types, _, node_tags = gmsh.model.mesh.getElements(dim, tag)
    types = [int(t) for t in types]
    if any(t != element_type for t in types):
        raise RuntimeError(f"gmsh produced element types {types} on entity ({dim}, {tag})")
    if not types:
        return np.zeros((0, n_nodes), dtype=np.int64)
    return np.asarray(node_tags[0], dtype=np.int64).reshape(-1, n_nodes)
