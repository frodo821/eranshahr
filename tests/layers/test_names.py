"""Standard layer names: one quantity, one unit, everywhere."""

import dataclasses

import pytest

from eranshahr.layers import LayerName, standard_layer
from eranshahr.layers.names import (
    CROP_YIELD,
    CROPLAND_FRACTION,
    ELEVATION,
    IRRIGATED_FRACTION,
    LAND_FRACTION,
    MOVEMENT_COST,
    POPULATION_DENSITY,
    PRECIPITATION,
    SOIL_FERTILITY,
    STANDARD_LAYERS,
    TEMPERATURE,
    WATER_AVAILABILITY,
)


def test_the_table_of_standard_layers() -> None:
    expected = {
        "crop_yield": "kg m-2 yr-1",
        "cropland_fraction": "1",
        "elevation": "m",
        "ice_fraction": "1",
        "irrigated_fraction": "1",
        "irrigation_supply": "1",
        "land_fraction": "1",
        "movement_cost": "cost m-1",
        "population_density": "m-2",
        "precipitation": "kg m-2 yr-1",
        "sea_level": "m",
        "soil_fertility": "1",
        "temperature": "degC",
        "water_availability": "kg m-2 yr-1",
        "water_depth": "m",
    }
    assert {name: ln.unit for name, ln in STANDARD_LAYERS.items()} == expected
    assert list(STANDARD_LAYERS) == sorted(expected)
    for ln in (
        CROP_YIELD,
        CROPLAND_FRACTION,
        ELEVATION,
        IRRIGATED_FRACTION,
        LAND_FRACTION,
        MOVEMENT_COST,
        POPULATION_DENSITY,
        PRECIPITATION,
        SOIL_FERTILITY,
        TEMPERATURE,
        WATER_AVAILABILITY,
    ):
        assert standard_layer(ln.name) is ln
        assert str(ln) == ln.name
        assert ln.description


def test_layer_names_are_frozen_and_validated() -> None:
    with pytest.raises(dataclasses.FrozenInstanceError):
        ELEVATION.unit = "ft"  # type: ignore[misc]
    with pytest.raises(ValueError, match="invalid layer name"):
        LayerName(" elevation", "m", "")
    with pytest.raises(ValueError, match="unit"):
        LayerName("albedo", "", "")
    with pytest.raises(KeyError, match="known"):
        standard_layer("lava")
