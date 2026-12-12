"""Mesh backends: the plugin interface for mesh generators.

Owner: impl-mesh may extend; the protocol, ``BackendCapabilities``, ``UnsupportedSpec``,
``check_supported``, ``get_backend``, ``available_backends`` and ``generate_mesh`` are
contract and implemented here.

A backend turns a :class:`~eranshahr.mesh.spec.MeshSpec` into a
:class:`~eranshahr.mesh.spec.Mesh`. Backends are discovered through the entry-point group
``eranshahr.mesh_backends``; each entry point resolves to a zero-argument factory (usually
the backend class) returning an object that satisfies :class:`MeshBackend`. The core ships
``builtin`` (no interior constraints, uniform size); ``eranshahr-gmsh`` (GPL, separate
package) provides ``gmsh``. Users without a plugin can still load distributed meshes with
``eranshahr.mesh.io``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from eranshahr import plugins
from eranshahr.mesh.spec import Mesh, MeshSpec, NonConformingMeshError, check_conforms

__all__ = [
    "BackendCapabilities",
    "MeshBackend",
    "UnsupportedSpec",
    "available_backends",
    "check_supported",
    "generate_mesh",
    "get_backend",
]


class UnsupportedSpec(ValueError):  # noqa: N818 (name fixed by the P2 brief)
    """The backend cannot honour this spec (e.g. interior constraints on ``builtin``)."""


@dataclass(frozen=True, slots=True)
class BackendCapabilities:
    """What a backend can honour. A backend asked for more must raise
    :class:`UnsupportedSpec` (``check_supported`` does it for you)."""

    interior_constraints: bool
    """Embeds ``MeshSpec.constraints`` as tagged edge chains."""
    size_field: bool
    """Grades the mesh by a size *function*; otherwise only a constant ``size``."""
    holes: bool
    """Meshes domains with holes."""


@runtime_checkable
class MeshBackend(Protocol):
    """A mesh generator.

    ``generate`` must be deterministic (same spec, same backend version -> identical
    mesh) and return a mesh that honours the spec: see
    :func:`eranshahr.mesh.spec.check_conforms` (the domain boundary is exact: every
    domain vertex is a node and boundary edges subdivide the domain's edges). Edge lengths
    should follow ``spec.size_at`` within a factor of about 1.5.
    The mesh's ``crs`` must be ``spec.crs``.
    """

    @property
    def name(self) -> str: ...

    @property
    def capabilities(self) -> BackendCapabilities: ...

    def generate(self, spec: MeshSpec) -> Mesh: ...


def check_supported(backend: MeshBackend, spec: MeshSpec) -> None:
    """Raise :class:`UnsupportedSpec` if ``spec`` needs a capability ``backend`` lacks."""
    caps = backend.capabilities
    missing = []
    if spec.constraints and not caps.interior_constraints:
        missing.append(f"interior constraints {list(spec.constraint_tags)}")
    if not spec.is_uniform and not caps.size_field:
        missing.append("a size function (use spec.with_uniform_size(h))")
    if spec.holes and not caps.holes:
        missing.append("holes")
    if missing:
        raise UnsupportedSpec(
            f"mesh backend {backend.name!r} does not support {', '.join(missing)}; "
            "use a backend that does (e.g. install eranshahr-gmsh) or simplify the spec"
            + (" with spec.without_constraints()" if spec.constraints else "")
        )


def available_backends() -> tuple[str, ...]:
    """Names of every discoverable backend, sorted (``"builtin"`` always included)."""
    return plugins.names(plugins.MESH_BACKENDS)


def get_backend(name: str = "builtin") -> MeshBackend:
    """A new instance of the backend called ``name``.

    ``eranshahr.plugins.PluginError`` if there is no such backend or it fails to load;
    ``TypeError`` if the factory returns something that is not a :class:`MeshBackend`.
    """
    obj = plugins.create(plugins.MESH_BACKENDS, name)
    if not isinstance(obj, MeshBackend):
        raise TypeError(f"mesh backend {name!r} returned {type(obj).__name__}, not a MeshBackend")
    return obj


def generate_mesh(spec: MeshSpec, backend: str | MeshBackend = "builtin") -> Mesh:
    """Check support, generate, and verify the result honours ``spec``.

    Raises :class:`UnsupportedSpec` before generating, or
    :class:`~eranshahr.mesh.spec.NonConformingMeshError` if the backend's output is wrong.
    """
    be = get_backend(backend) if isinstance(backend, str) else backend
    check_supported(be, spec)
    mesh = be.generate(spec)
    if mesh.crs != spec.crs:
        raise NonConformingMeshError(f"backend {be.name!r} dropped the crs ({mesh.crs!r})")
    check_conforms(mesh, spec, constraints=bool(spec.constraints))
    return mesh
