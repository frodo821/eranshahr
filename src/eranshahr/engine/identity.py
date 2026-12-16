"""What a single run read and how it was set up, for its ``run.json`` (requirement F5: the
scenario's content and the data's version are recorded with the result).

The scenario fingerprint names the assumptions; :func:`input_identity` adds the data:
each layer of the run's input world by the provenances it reports and a digest of its
values at the mesh nodes at the start and the end, each feature layer by a digest of its
features, and the keys of the scenario's static data. Two runs with the same scenario
fingerprint, seed, code and input identity read the same data (within what the nodes at
those times show). The ensemble manifest has its own identity check (``inputs()``).
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from typing import Any

import numpy as np
import shapely

from eranshahr.state.world import World

__all__ = ["input_identity"]


def _digest(h: Any) -> str:
    return str(h.hexdigest()[:16])


def _layer_identity(world: World, name: str, times: tuple[float, ...]) -> dict[str, Any]:
    points = world.mesh.sample_points
    h = hashlib.sha256()
    provenance: dict[str, None] = {}
    for t in times:
        try:
            sample = world.layers[name].sample(t, points)
        except Exception as exc:  # recorded by name: e.g. a layer outside its time span
            h.update(f"{t!r}:{type(exc).__name__}\0".encode())
            continue
        h.update(f"{t!r}\0".encode())
        h.update(np.ascontiguousarray(sample.values, dtype="<f8").tobytes())
        for p in sample.provenances:
            provenance.setdefault(str(p), None)
    return {"provenance": list(provenance), "values": _digest(h)}


def _feature_identity(layer: Any) -> str:
    h = hashlib.sha256(f"{getattr(layer, 'kind', type(layer).__name__)}\0".encode())
    for fid in layer.ids:
        h.update(f"{fid}\0".encode())
        h.update(shapely.to_wkb(layer.geometry(fid), hex=False))
        props = layer.properties(fid)
        h.update(repr(sorted((str(k), repr(v)) for k, v in dict(props).items())).encode())
    return _digest(h)


def input_identity(world: World, t0: float, t1: float) -> dict[str, Any]:
    """The data a run starting from ``world`` read (module docstring): ``layers`` (name
    -> provenances and a values digest at ``t0`` and ``t1``), ``features`` (name ->
    digest) and ``data`` (the keys of ``World.data``)."""
    times = (float(t0),) if t1 == t0 else (float(t0), float(t1))
    layers = {name: _layer_identity(world, name, times) for name in sorted(world.layers)}
    features: Mapping[str, Any] = world.features
    return {
        "layers": layers,
        "features": {str(n): _feature_identity(features[n]) for n in sorted(features)},
        "data": sorted(str(k) for k in world.data),
    }
