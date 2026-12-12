"""gmsh-based mesh generation backend for eranshahr (GPL-3.0-or-later).

The entry point ``gmsh`` in group ``eranshahr.mesh_backends`` resolves to
:class:`GmshBackend`, whose zero-argument constructor is the backend factory.
"""

from eranshahr_gmsh.backend import BACKEND_NAME, GmshBackend

__all__ = ["BACKEND_NAME", "GmshBackend"]
