"""The Sasanian study area (Iranian plateau and Mesopotamia, 200-700 CE) and its baseline.

Written against eranshahr's public API only. The study area is the lon/lat box
:data:`~eranshahr.space.projection.SASANIAN_LONLAT_BOUNDS` (38-62° E, 25-40° N) in the
Sasanian LAEA projection, meshed with gmsh when installed (coast and main stems embedded,
5 km near them, 25 km inland), for the period 200-700 CE:

- CHELSA-TraCE21k centuries timeID 3-8 (200-299 ... 700-799 CE, dated mid-century 250 ...
  750 CE; times before 250 hold the 250 snapshot);
- HYDE 3.5 at its native steps 200, 300, ..., 700 CE (base, and lower/upper bounds);
- ETOPO 2022, Natural Earth, HydroRIVERS (+ GRWL widths): static, **modern** river courses
  (scenarios override them where antiquity differs).

Use::

    from scenarios.sasanian import Baseline, build

    area = build()                      # cached after the first run
    run = Baseline().realize(area.layers, seed=1)
    run.layers["precipitation"].sample(300.0, xy)

:class:`Baseline` takes the layers as built (HYDE base population). :class:`PopulationEnvelope`
draws HYDE's uncertainty instead: ``hyde_q ~ Uniform(0, 1)`` picks a population between
the lower (q = 0) and upper (q = 1) estimates for each run.
"""

from __future__ import annotations

from typing import ClassVar, Final, Literal

from eranshahr.core.time import ce
from eranshahr.core.uncertain import Param, Uniform
from eranshahr.data import DataPaths, StudyArea, StudyAreaConfig, blend_layers, build_study_area
from eranshahr.data.study_area import POPULATION_LOWER, POPULATION_UPPER, Progress
from eranshahr.layers import LayerSet
from eranshahr.layers.names import POPULATION_DENSITY
from eranshahr.mesh.fields import MeshFieldLayer
from eranshahr.scenario.dsl import Params, Scenario
from eranshahr.space.projection import SASANIAN_LONLAT_BOUNDS, sasanian_laea

__all__ = [
    "CTESIPHON",
    "PERIOD",
    "PERSEPOLIS",
    "SASANIAN",
    "Baseline",
    "PopulationEnvelope",
    "build",
]

PERIOD: Final = (ce(200), ce(700))
"""The period of interest, astronomical years."""

CTESIPHON: Final = (44.58, 33.09)
"""(lon, lat) of Ctesiphon, the Sasanian capital on the Tigris."""
PERSEPOLIS: Final = (52.89, 29.93)
"""(lon, lat) of Persepolis (Istakhr nearby), in Pars."""

SASANIAN: Final = StudyAreaConfig(
    name="sasanian",
    bbox=SASANIAN_LONLAT_BOUNDS,
    projection=sasanian_laea(),
    period=PERIOD,
    fine_size=5_000.0,
    coarse_size=25_000.0,
)
"""The study area configuration (see :class:`~eranshahr.data.StudyAreaConfig` for the
size and data parameters)."""


def build(
    paths: DataPaths | None = None,
    *,
    download: bool = False,
    missing: Literal["raise", "skip"] = "raise",
    progress: Progress | None = None,
) -> StudyArea:
    """Build (or load from the cache) the Sasanian study area."""
    return build_study_area(SASANIAN, paths, download=download, missing=missing, progress=progress)


class Baseline(Scenario):
    """History as the data have it: the study area's layers unchanged."""

    params: ClassVar[dict[str, Param]] = {}


class PopulationEnvelope(Baseline):
    """HYDE's population uncertainty as a parameter: each run draws ``hyde_q`` in
    [0, 1] and uses ``(1 - q) * lower + q * upper`` as the population density."""

    params: ClassVar[dict[str, Param]] = {"hyde_q": Uniform(0.0, 1.0)}

    def layers(self, base: LayerSet, p: Params) -> LayerSet:
        layers = super().layers(base, p)
        lower, upper = layers[POPULATION_LOWER], layers[POPULATION_UPPER]
        if not (isinstance(lower, MeshFieldLayer) and isinstance(upper, MeshFieldLayer)):
            raise TypeError("the HYDE bounds must be mesh field layers")
        return layers.with_layer(blend_layers(POPULATION_DENSITY.name, lower, upper, p["hyde_q"]))
