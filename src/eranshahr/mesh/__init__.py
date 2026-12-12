"""Triangle meshes: the spec/mesh data contract, backends, I/O, fields and assembly.

Only the dependency-free data types are re-exported here; import ``fields``,
``assembly``, ``project``, ``backend`` and ``io`` from their modules.
"""

from eranshahr.mesh.spec import (
    BOUNDARY_TAG,
    ConstraintCurve,
    Mesh,
    MeshSpec,
    NonConformingMeshError,
    check_conforms,
    rectangle_mesh,
)

__all__ = [
    "BOUNDARY_TAG",
    "ConstraintCurve",
    "Mesh",
    "MeshSpec",
    "NonConformingMeshError",
    "check_conforms",
    "rectangle_mesh",
]
