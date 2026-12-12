"""Shared test configuration and fixtures.

Hypothesis profiles: ``default`` (200 examples, no deadline: numeric code has variable
run times) and ``thorough`` (5000 examples), selected with
``--hypothesis-profile=thorough``. Tests should not hard-code ``max_examples``.

Backend-agnostic tests request ``mesh_backend_name`` (parametrised over every
discoverable mesh backend: ``builtin`` and, when installed, ``gmsh``) or
``make_square_mesh`` (a factory ``h -> Mesh`` of :data:`SQUARE` on that backend), so the
same test runs once per backend.
"""

from collections.abc import Callable

import pytest
from hypothesis import settings

from eranshahr.mesh.backend import available_backends, generate_mesh
from eranshahr.mesh.spec import Mesh, MeshSpec

settings.register_profile("default", deadline=None, max_examples=200)
settings.register_profile("thorough", deadline=None, max_examples=5000)
settings.load_profile("default")

SQUARE_SIDE = 100_000.0
"""Side of the standard test square, in metres (100 km)."""
SQUARE = [(0.0, 0.0), (SQUARE_SIDE, 0.0), (SQUARE_SIDE, SQUARE_SIDE), (0.0, SQUARE_SIDE)]


@pytest.fixture(params=available_backends())
def mesh_backend_name(request: pytest.FixtureRequest) -> str:
    name: str = request.param
    return name


@pytest.fixture
def make_square_mesh(mesh_backend_name: str) -> Callable[[float], Mesh]:
    """``make(h)``: the 100 km square meshed at uniform size ``h`` metres by the backend
    under test (verified with ``check_conforms``)."""

    def make(h: float) -> Mesh:
        return generate_mesh(MeshSpec(SQUARE, size=h), mesh_backend_name)

    return make
