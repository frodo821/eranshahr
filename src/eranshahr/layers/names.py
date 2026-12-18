"""Standard names (and units) of the world's field layers.

Effects, systems and data loaders find layers by name in a
:class:`~eranshahr.layers.layerset.LayerSet`. A name means one quantity in one unit
everywhere, so an effect written by one package reads the layer another package wrote.
Use these constants (``ELEVATION.name``) instead of string literals; a layer outside
this table is free to use any other name.

Units are written as SI unit strings (UDUNITS style: ``"kg m-2 yr-1"``, ``"1"`` for a
dimensionless quantity). Two conventions:

- **per year**: annual totals use ``yr`` (a Julian year), not seconds, because data and
  models are annual. ``kg m-2 yr-1`` of water is the same number as millimetres per year
  (1 kg of water over 1 m² is 1 mm deep).
- **cost**: :data:`MOVEMENT_COST` is in routing cost units per metre. The cost unit
  itself (hours, days of travel, a price) is the scenario's choice; road
  ``cost_factor`` properties and the river effect's crossing costs are in the same
  unit (see :mod:`eranshahr.space.routing`).

Densities are per square metre, so integrating a layer over a region (m²) gives a total:
:data:`POPULATION_DENSITY` integrates to persons, :data:`CROP_YIELD` to kilograms per
year; fractions of the area (:data:`LAND_FRACTION`, :data:`CROPLAND_FRACTION`) integrate to
areas.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Final

__all__ = [
    "CROPLAND_FRACTION",
    "CROP_YIELD",
    "ELEVATION",
    "ICE_FRACTION",
    "IRRIGATED_FRACTION",
    "IRRIGATION_SUPPLY",
    "LAND_FRACTION",
    "MOVEMENT_COST",
    "POPULATION_DENSITY",
    "PRECIPITATION",
    "SEA_LEVEL",
    "SOIL_FERTILITY",
    "STANDARD_LAYERS",
    "TEMPERATURE",
    "WATER_AVAILABILITY",
    "WATER_DEPTH",
    "LayerName",
    "standard_layer",
]


@dataclass(frozen=True, slots=True)
class LayerName:
    """A standard layer: its ``name`` in a ``LayerSet``, its ``unit`` (SI unit string)
    and what it means. ``str(layer_name)`` is the name."""

    name: str
    unit: str
    description: str

    def __post_init__(self) -> None:
        if not self.name or self.name != self.name.strip():
            raise ValueError(f"invalid layer name {self.name!r}")
        if not self.unit:
            raise ValueError(f"layer {self.name!r} needs a unit ('1' if dimensionless)")

    def __str__(self) -> str:
        return self.name


ELEVATION: Final = LayerName("elevation", "m", "height of the ground above mean sea level")
PRECIPITATION: Final = LayerName(
    "precipitation",
    "kg m-2 yr-1",
    "mean annual precipitation (equal to mm/yr of water)",
)
TEMPERATURE: Final = LayerName(
    "temperature",
    "degC",
    "mean annual near-surface air temperature, in degrees Celsius (not kelvin: "
    "palaeoclimate data and crop thresholds are given in degC)",
)
LAND_FRACTION: Final = LayerName(
    "land_fraction", "1", "fraction of the area that is land (1) rather than open water (0)"
)
ICE_FRACTION: Final = LayerName(
    "ice_fraction",
    "1",
    "fraction of the land that is under a land ice sheet or glacier (0-1); ice is "
    "uninhabitable land (P7, palaeoclimate)",
)
WATER_DEPTH: Final = LayerName(
    "water_depth",
    "m",
    "mean depth of the open water (sea, lake) over the water part of the area: water "
    "surface level minus bed elevation; 0 where there is no water",
)
SEA_LEVEL: Final = LayerName(
    "sea_level",
    "m",
    "height of the sea surface above the elevation datum (modern mean sea level); 0 today",
)
WATER_AVAILABILITY: Final = LayerName(
    "water_availability",
    "kg m-2 yr-1",
    "renewable water available for use per unit area and year (rain-fed plus river and "
    "irrigation supply), as a depth of water (equal to mm/yr)",
)
SOIL_FERTILITY: Final = LayerName(
    "soil_fertility", "1", "relative soil fertility, 1 for a reference soil (0 barren)"
)
MOVEMENT_COST: Final = LayerName(
    "movement_cost",
    "cost m-1",
    "cost of travelling one metre over the terrain, in the routing cost unit (the "
    "positive cost field of RoutingGraph.from_mesh)",
)
POPULATION_DENSITY: Final = LayerName(
    "population_density", "m-2", "persons per square metre (integrates to persons)"
)
CROPLAND_FRACTION: Final = LayerName(
    "cropland_fraction",
    "1",
    "fraction of the area under cropland (integrates to the cropland area in m2)",
)
IRRIGATED_FRACTION: Final = LayerName(
    "irrigated_fraction",
    "1",
    "fraction of the area that is irrigated cropland (integrates to the irrigated area in m2)",
)
IRRIGATION_SUPPLY: Final = LayerName(
    "irrigation_supply",
    "1",
    "irrigation water available relative to normal river discharge (1 normal, 0 none): "
    "scales irrigated yields; drought scenarios lower it",
)
CROP_YIELD: Final = LayerName(
    "crop_yield",
    "kg m-2 yr-1",
    "harvested staple crop (grain equivalent) per unit area and year (integrates to kg/yr)",
)

STANDARD_LAYERS: Final = MappingProxyType(
    {
        ln.name: ln
        for ln in sorted(
            (
                ELEVATION,
                PRECIPITATION,
                TEMPERATURE,
                LAND_FRACTION,
                ICE_FRACTION,
                WATER_AVAILABILITY,
                WATER_DEPTH,
                SEA_LEVEL,
                SOIL_FERTILITY,
                MOVEMENT_COST,
                POPULATION_DENSITY,
                CROP_YIELD,
                CROPLAND_FRACTION,
                IRRIGATED_FRACTION,
                IRRIGATION_SUPPLY,
            ),
            key=lambda ln: ln.name,
        )
    }
)
"""Every standard layer by name, sorted by name."""


def standard_layer(name: str) -> LayerName:
    """The standard layer called ``name`` (``KeyError`` naming the known ones if none)."""
    try:
        return STANDARD_LAYERS[name]
    except KeyError:
        raise KeyError(f"no standard layer {name!r}; known: {list(STANDARD_LAYERS)}") from None
