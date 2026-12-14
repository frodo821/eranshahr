"""The crop presence layer (G2 shape, ``docs/global.md`` §4.2) on synthetic ranges."""

import math

import numpy as np
import pytest
import shapely

from eranshahr.core.provenance import SourceKind
from eranshahr.data.crops import (
    RAMP_YEARS,
    CropPresence,
    CropRange,
    crop_layer_name,
    crop_presence_layer,
)
from eranshahr.mesh.backend import generate_mesh
from eranshahr.mesh.spec import MeshSpec
from eranshahr.mesh.sphere import icosphere
from eranshahr.space.projection import lonlat_box, sasanian_laea
from eranshahr.space.sphere import unit_to_lonlat

OLD_WORLD = shapely.box(-20, -40, 150, 60)
NEW_WORLD = shapely.box(-170, -60, -30, 70)
PACIFIC = shapely.box(170, -30, 200, 0)  # across the antimeridian

PRESENCE = CropPresence(
    [
        CropRange("wheat", OLD_WORLD, source="test: Old World"),
        CropRange("maize", NEW_WORLD, source="test: New World"),
        CropRange("maize", OLD_WORLD, start=1500.0, source="test: Columbian exchange"),
        CropRange("taro", PACIFIC, end=900.0, source="test: Pacific"),
    ]
)


def test_ranges_are_checked() -> None:
    with pytest.raises(ValueError, match="start < end"):
        CropRange("wheat", OLD_WORLD, start=10.0, end=10.0, source="x")
    with pytest.raises(ValueError, match="source"):
        CropRange("wheat", OLD_WORLD)
    with pytest.raises(TypeError):
        CropRange("wheat", shapely.Point(0, 0), source="x")
    with pytest.raises(ValueError, match="crop name"):
        CropRange(" wheat", OLD_WORLD, source="x")


def test_presence_at_points_and_years() -> None:
    pts = np.array([[40.0, 30.0], [-90.0, 20.0], [-175.0, -10.0], [175.0, -10.0]])
    assert PRESENCE.crops == ("maize", "taro", "wheat")
    assert PRESENCE.present("wheat", pts, 1.0).tolist() == [True, False, False, False]
    assert PRESENCE.present("maize", pts, 1.0).tolist() == [False, True, False, False]
    assert PRESENCE.present("maize", pts, 1600.0).tolist() == [True, True, False, False]
    # the Pacific range crosses the antimeridian: -175 is 185
    assert PRESENCE.present("taro", pts, 1.0).tolist() == [False, False, True, True]
    assert PRESENCE.present("taro", pts, 900.0).tolist() == [False] * 4  # [start, end)
    assert PRESENCE.changes("maize") == (1500.0,)
    assert PRESENCE.changes("wheat") == ()


def test_layer_on_a_sphere_mesh() -> None:
    mesh = icosphere(3)
    ll = unit_to_lonlat(mesh.nodes)
    layer = crop_presence_layer(PRESENCE, "maize", mesh, period=(0.0, 2000.0))
    assert layer.name == crop_layer_name("maize") == "crop_availability[maize]"
    assert layer.times.tolist() == [1500.0 - RAMP_YEARS, 1500.0]
    assert layer.provenance.origin.kind is SourceKind.HISTORICAL
    assert "Columbian exchange" in layer.provenance.origin.detail
    before = layer.field_at(1.0).values
    after = layer.field_at(1800.0).values
    np.testing.assert_array_equal(before, PRESENCE.present("maize", ll, 1.0))
    np.testing.assert_array_equal(after, PRESENCE.present("maize", ll, 1800.0))
    assert set(np.unique(before)) <= {0.0, 1.0}
    assert 0 < before.sum() < after.sum()
    # mid-ramp: in between
    mid = layer.field_at(1500.0 - RAMP_YEARS / 2).values
    assert set(np.unique(mid)) <= {0.0, 0.5, 1.0}
    # nothing changes inside the period: one snapshot of its state
    wheat = crop_presence_layer(PRESENCE, "wheat", mesh, period=(0.0, 200.0))
    assert wheat.times.tolist() == [0.0]
    with pytest.raises(ValueError, match="no range"):
        crop_presence_layer(PRESENCE, "rice", mesh)


def test_layer_on_a_plane_mesh_needs_the_projection() -> None:
    proj = sasanian_laea()
    mesh = generate_mesh(
        MeshSpec(lonlat_box(proj, (38, 25, 62, 40), points_per_side=9), size=200e3)
    )
    with pytest.raises(ValueError, match="projection"):
        crop_presence_layer(PRESENCE, "wheat", mesh)
    layer = crop_presence_layer(PRESENCE, "wheat", mesh, projection=proj)
    assert layer.field_at(300.0).values.min() == 1.0  # all of Iran is in the Old World box
    assert not math.isnan(layer.field_at(-5000.0).values.sum())  # held constant
