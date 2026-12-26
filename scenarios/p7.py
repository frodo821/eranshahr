"""P7-3: hunter-gatherers and their dispersal from Africa, -120 kyr onwards, no scripted
history (``docs/p7-design.md`` §5-§6, ``docs/p7-forage.md``).

    from scenarios.p7 import P7Foragers, p7_inputs, simulate
    inputs = p7_inputs(paths, table=..., curve=..., crossings=..., fishing=...)
    sim = simulate(inputs, P7Foragers, seed=0, t0=-120_000.0, t1=-100_000.0)
    sim.run()

``scripts/p7_forage.py`` loads the S0/P7-2 products and runs it (with checkpoints).

**Assembly** (nothing here is used by any other scenario; every new parameter of the
model code is off by default):

- the P7 mesh (:data:`~eranshahr.data.world_area.P7_WORLD`, S0) with its elevation;
- the sea level and the era coast (S0, P7-2: :class:`~eranshahr.sealevel.runtime.EraCoast`,
  the table read at the 1 m step, nothing interpolated between steps): ``land_fraction``
  is the table's land of the step (**not** cut by the ice: the owner's ice rule below),
  ``water_depth``, the fishing belt of the era coast (``fish_shelf_area``; no rivers:
  ``river_channel_area`` 0, so the global fishing rule reads the era belt);
- the palaeoclimate (P7-1, Beyer et al. 2020 interpolated between its slices):
  ``temperature``, ``precipitation``, ``summer_rain_share`` from the warmest and coldest
  quarters, ``ice_fraction``; the hunters' NPP is Miami's of the interpolated climate
  (the G4 rule, owner's decision §12 の 4);
- **the ice** (owner, 2026-12-18: 「氷に覆われたノードについては狩猟採集以外のリソースを
  減らして対応するのがいいかも」): nobody is moved off the ice; the potential of every
  livelihood but ``hunter`` and ``fish`` is multiplied by ``1 - ice``
  (``ProductionParams.ice_layer``); the hunters keep the land, with their density set by
  the climate alone (the ``hunter_ice_temp`` ramp empties the cold ice-sheet interiors);
  walking over ice costs ``1 + ice_penalty * ice`` (``TerrainCost``, 10 times flat
  land at full cover, design §3.4);
- the routing of P7-2: the sea is crossed only by the crossing arcs
  (:class:`~eranshahr.sealevel.runtime.SeaCrossings`: ``ell`` 200 km, 1.0 m/s, the risk
  factor ``r_sea``; arcs the table could not judge take the still-water time, or are
  closed in the ``"closed"`` variant); the graph and the migration reach are rebuilt at
  every 1 m step; people on drowned nodes are moved to the nearest land
  (:class:`~eranshahr.sealevel.runtime.SeaLevelSystem`);
- the systems of ``WorldBaseline`` (production on the global livelihood table, demography
  with its 20-year spin-up, local exchange, migration with the cutoff ``cutoff * λ``) and
  :class:`~eranshahr.systems.arrival.ArrivalSystem` (regional populations, arrivals, Z
  checks). No crops, herds or rivers (every ``crop_availability`` 0 but ``inhabited`` 1,
  cropland 0): ``hunter`` and ``fish`` are the only livelihoods that produce. No
  agriculture (P7-4), polities (P7-6), groups or ``O`` (P7-5), cities, trade, epidemics.
  ``active_nodes`` on (P7-2's approximation, ``docs/p7-land.md`` §5.2);
- **the start** (design §6, owner's decision: Africa only, 10⁵-10⁶, no Levant): the nodes
  of the ``africa`` region (:data:`~eranshahr.systems.arrival.REGIONS`) in the land
  component of mainland Africa at the start's step, at ``f K*`` with ``K*`` the model's
  own subsistence population at ``t0`` (production's ``carrying_capacity``, computed by a
  one-year probe of the coast and production only) and ``f`` = 0.1 【仮置】; if the total
  falls outside 10⁵-10⁶, ``f`` is moved to the nearest end (recorded). No HYDE, no
  Cliopatria.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar, Final

import numpy as np
from numpy.typing import NDArray

from eranshahr.core.uncertain import Param
from eranshahr.data import DataPaths
from eranshahr.data.crop_ranges import CROPS_1CE
from eranshahr.data.world_water import RIVER_CHANNEL_AREA
from eranshahr.engine.system import System
from eranshahr.layers import ConstantLayer
from eranshahr.layers.base import Layer
from eranshahr.layers.layerset import LayerSet
from eranshahr.layers.names import (
    CROPLAND_FRACTION,
    ELEVATION,
    ICE_FRACTION,
    IRRIGATED_FRACTION,
    PRECIPITATION,
    TEMPERATURE,
)
from eranshahr.mesh.fields import MeshFieldLayer
from eranshahr.mesh.spec import Mesh
from eranshahr.scenario.dsl import Params, Scenario
from eranshahr.sealevel.runtime import (
    CrossingChoice,
    EraCoast,
    SeaCrossings,
    SeaLevelSystem,
    coast_layers,
)
from eranshahr.sealevel.voyages import (
    ArcOutcomes,
    SeaVoyages,
    VoyageCrossings,
    VoyageOutcomes,
    VoyageParams,
)
from eranshahr.state.world import World
from eranshahr.systems import (
    DemographyParams,
    DemographySystem,
    LocalExchange,
    LocalExchangeParams,
    Migration,
    MigrationParams,
    ProductionParams,
    ProductionSystem,
)
from eranshahr.systems.arrival import ArrivalSystem, region_nodes
from eranshahr.systems.common import CARRYING_CAPACITY, FAMINE_THRESHOLD, POPULATION
from eranshahr.systems.cropland import CroplandParams
from eranshahr.systems.livelihoods_world import (
    SUMMER_RAIN_SHARE,
    WORLD_LIVELIHOODS,
    WorldLandParams,
    crop_layer,
)

__all__ = [
    "AFRICA_POINT",
    "SLOPE_LAYERS",
    "P7Farmers",
    "P7Foragers",
    "P7Inputs",
    "P7Options",
    "StartRecord",
    "p7_inputs",
    "require_slope_layers",
    "simulate",
    "slope_layers",
    "with_gentle_slopes",
    "world_land_params",
]

AFRICA_POINT: Final = (20.0, 5.0)
"""A point of mainland Africa (lon, lat; the Central African Republic): the start is the
``africa`` region's part of this point's land component."""
SPIN_UP: Final = 20.0
PALAEO: Final = (
    TEMPERATURE.name,
    PRECIPITATION.name,
    "precipitation_warmest_quarter",
    "precipitation_coldest_quarter",
    ICE_FRACTION.name,
)


@dataclass(frozen=True)
class P7Options:
    """The P7-3 choices (【仮置】 unless noted; ``docs/p7-forage.md`` §5 for the
    sensitivities)."""

    sea_risk: float = 3.0
    """``r_sea``, the risk factor of a crossing's sailing time (design §5.3 4)."""
    cutoff: float = 3.0
    """The migration reach ``cutoff * λ`` (``MigrationParams.cutoff``, λ = 150 km)."""
    undetermined: str = "still"
    """The undetermined arcs: still-water time (owner's decision) or ``"closed"``."""
    crossing_arcs: bool = True
    """``False``: no crossing arcs at all (a diagnostic, not a variant of the design)."""
    ice_penalty: float = 9.0
    """``a_ice``: walking over full ice costs ``1 + a_ice`` times the land (design §3.4)."""
    active_nodes: bool = True
    """P7-2's active nodes (an approximation, ``docs/p7-land.md`` §5.2)."""
    start_share: float = 0.1
    """``f`` (design §6)."""
    start_total: tuple[float, float] = (1e5, 1e6)
    """The range of the start's total (design §6, owner's decision)."""
    start: str = "africa"
    """``"africa"`` (design §6) or ``"land"``: ``f K*`` on every land node at ``t0``, the
    total not clipped (a window that starts after the dispersal, ``docs/p7-crop.md``)."""
    agriculture: bool = False
    """P7-4's crop knowledge (``docs/p7-agri.md`` §7): production reads ``known_crops``,
    the exchange and migration record their flows, the :class:`CropKnowledge` system with
    its defaults runs after migration."""
    crop_knowledge: Any = None
    """The crop knowledge's parameters (a
    :class:`~eranshahr.systems.agriculture.CropKnowledgeParams`; ``None``: its defaults),
    with ``agriculture``."""
    tool_knowledge: Any = None
    """The tool knowledge (``docs/p7-know.md``): a
    :class:`~eranshahr.systems.knowledge.KnowledgeParams` of the metal keys, run as a
    second instance of the general knowledge layer after the crop knowledge (needs
    ``agriculture``, whose flows it reads); ``None`` (the default): off."""
    cropland: Any = None
    """The cropland from farm labour (``docs/p7-crop.md``): a
    :class:`~eranshahr.systems.cropland.CroplandParams` (``None``: the cropland layer, 0)."""
    voyages: VoyageParams | None = None
    """Option E (``docs/p7-seafaring.md`` §10.1; ``None``, the default: off): the crossing
    arcs between land components leave the routing and crossings become discrete voyages
    (:class:`~eranshahr.sealevel.voyages.SeaVoyages`, outcomes from
    :meth:`P7Foragers.voyage_outcomes`)."""
    slopes: str | None = None
    """The sub-node slope shares of the global rules' small streams, qanats and paddies
    (``WorldLandParams.stream_slope``, ``qanat_slope``, ``paddy_flat``; ``docs/p7-trig.md``):
    ``None`` (the default): the P7 world has none of their layers, so the rules read 1
    everywhere (as before); a key of :data:`SLOPE_LAYERS` (``"node"``: the share of the
    node's whole area, dry shelves included, as ``docs/p7-crop.md`` §1.2; ``"land"``: the
    share of its area at or above 0 m) points the three at those layers, which the world
    must hold (:func:`with_gentle_slopes` with ``slopes``; missing ones raise)."""


@dataclass(frozen=True, eq=False)
class P7Inputs:
    """The P7 mesh with its static layers, the era coast and the palaeoclimate."""

    mesh: Mesh
    base: LayerSet
    """Elevation (the area's layers)."""
    coast: EraCoast
    palaeo: LayerSet
    keys: Mapping[str, Any] = field(default_factory=dict)

    @property
    def ice(self) -> Layer:
        return self.palaeo[ICE_FRACTION.name]

    def ice_at(self, t: float) -> NDArray[np.float64]:
        v = np.asarray(self.ice.values(t, self.mesh.nodes), dtype=np.float64)
        out: NDArray[np.float64] = np.clip(np.nan_to_num(v), 0.0, 1.0)
        return out


def summer_rain_share(palaeo: LayerSet, mesh: Mesh) -> MeshFieldLayer:
    """``P_wq / (P_wq + P_cq)`` at the palaeoclimate's slice times (as
    ``scenarios.world.summer_rain_layer`` on CHELSA)."""
    wq = palaeo["precipitation_warmest_quarter"]
    cq = palaeo["precipitation_coldest_quarter"]
    times = np.asarray(getattr(wq, "times", [0.0]), dtype=np.float64)
    snaps = []
    for t in times:
        a = np.clip(np.nan_to_num(np.asarray(wq.values(float(t), mesh.nodes))), 0.0, None)
        b = np.clip(np.nan_to_num(np.asarray(cq.values(float(t), mesh.nodes))), 0.0, None)
        tot = a + b
        snaps.append(np.where(tot > 0, a / np.where(tot > 0, tot, 1.0), 0.5))
    return MeshFieldLayer(
        SUMMER_RAIN_SHARE,
        mesh,
        times,
        np.clip(np.stack(snaps), 0.0, 1.0),
        source="beyer2020",
        detail="BIO18 / (BIO18 + BIO19), Beyer et al. 2020",
        extrapolate="clamp",
    )


def p7_inputs(
    paths: DataPaths,
    *,
    mesh_path_stem: str | None = None,
    table: Any,
    curve: Callable[[float], float],
    crossings: Any,
    fishing: tuple[NDArray[np.int64], NDArray[np.float64]],
) -> P7Inputs:
    """The inputs on the P7 mesh: the area's elevation, the era coast (the sea-level
    ``table``, the ``curve``, the crossing table and fishing belts of P7-2) and the
    palaeoclimate of P7-1. ``mesh_path_stem``: refuse a mesh of another key."""
    from eranshahr.data.palaeoclimate import build_palaeoclimate
    from eranshahr.data.world import GlobalDataConfig, build_global_products
    from eranshahr.data.world_area import P7_WORLD, build_world_area

    config = dataclasses.replace(P7_WORLD, layers=(ELEVATION.name,))
    products = build_global_products(
        paths, GlobalDataConfig(hyde_layers=()), missing="skip", progress=None
    )
    area = build_world_area(config, paths, missing="skip", products=products)
    if mesh_path_stem is not None and area.mesh_path.stem != mesh_path_stem:
        raise RuntimeError(f"area mesh {area.mesh_path.stem} is not the P7 mesh {mesh_path_stem}")
    mesh = area.mesh
    coast = EraCoast(mesh, table, curve, crossings=crossings, fishing=fishing)  # no ice
    pc = build_palaeoclimate(mesh, area.mesh_path.stem, paths, layers=PALAEO, miami=False)
    palaeo = pc.layers.with_layer(summer_rain_share(pc.layers, mesh))
    keys = {
        "mesh": area.mesh_path.name,
        "palaeoclimate": dict(pc.keys),
        "area_products": {k: list(v) for k, v in sorted(area.products.items())},
    }
    return P7Inputs(mesh, area.layers, coast, palaeo, keys)


@dataclass
class StartRecord:
    """How the start was made (written to the run's summary)."""

    nodes: int = 0
    capacity_africa: float = 0.0
    capacity_world: float = 0.0
    share: float = 0.0
    total: float = 0.0
    step: int = 0
    component: int = -1


class P7Foragers(Scenario):
    """Hunter-gatherers from Africa on the era coast and palaeoclimate (module
    docstring)."""

    params: ClassVar[dict[str, Param]] = {}
    options: ClassVar[P7Options] = P7Options()

    def __init__(self, inputs: P7Inputs) -> None:
        self.inputs = inputs
        self.start = StartRecord()
        self._regions = region_nodes(inputs.mesh)

    # -- world ---------------------------------------------------------------------------

    def layers(self, base: LayerSet, p: Params) -> LayerSet:
        layers = super().layers(base, p)
        inp = self.inputs
        for name in inp.palaeo:
            layers = layers.with_layer(inp.palaeo[name])
        for layer in coast_layers(inp.coast):
            layers = layers.with_layer(layer)
        for name in (CROPLAND_FRACTION.name, IRRIGATED_FRACTION.name, RIVER_CHANNEL_AREA):
            layers = layers.with_layer(ConstantLayer(name, 0.0))
        for crop in CROPS_1CE.crops:  # no crops, herds, fly or qanats; people anywhere
            layers = layers.with_layer(ConstantLayer(crop_layer(crop), float(crop == "inhabited")))
        require_slope_layers(layers, type(self).options.slopes)
        return layers

    @classmethod
    def crossing_choice(cls) -> CrossingChoice:
        """The crossing arcs the scenario uses: the routing's, the voyages' candidates and
        the post-hoc tools' (``docs/p7-integ.md`` #4)."""
        o = cls.options
        return CrossingChoice(
            sea_risk=o.sea_risk, undetermined=o.undetermined, arcs=o.crossing_arcs
        )

    def effects(self, p: Params) -> Sequence[Any]:
        o = type(self).options
        choice = self.crossing_choice()
        if o.voyages is not None:
            return (VoyageCrossings(self.inputs.coast, choice),)
        return (SeaCrossings(self.inputs.coast, choice),)

    def voyage_outcomes(self) -> VoyageOutcomes:
        """Option E's outcome table: the upper-bound version (c), the scenario's own
        passable crossing arcs reach their target (a subclass may give drift tables)."""
        return ArcOutcomes(self.inputs.coast, self.crossing_choice())

    def system_params(self, p: Params) -> dict[str, Any]:
        o = type(self).options
        famine = FAMINE_THRESHOLD
        return {
            "production": ProductionParams(
                livelihoods=WORLD_LIVELIHOODS,
                world=world_land_params(o.slopes),
                state_grain="elite",
                active_nodes=o.active_nodes,
                ice_layer=ICE_FRACTION.name,
                crop_knowledge=o.agriculture,
                cropland=o.cropland,
            ),
            "demography": DemographyParams(famine_threshold=famine, spin_up=SPIN_UP),
            "local_exchange": LocalExchangeParams(record_flows=o.agriculture),
            "migration": MigrationParams(
                famine_threshold=famine, cutoff=o.cutoff, record_flows=o.agriculture
            ),
        }

    def _start_component(self, t: float) -> int | None:
        """Mainland Africa's land component at the step of ``t``."""
        coast = self.inputs.coast
        c = int(coast.components(coast.step(t))[self._africa_node()])
        return c if c >= 0 else None

    def _africa_node(self) -> int:
        from eranshahr.space.sphere import lonlat_to_unit

        mesh = self.inputs.mesh
        u = lonlat_to_unit(np.array([AFRICA_POINT], dtype=np.float64))[0]
        return int(np.argmax(np.asarray(mesh.nodes) @ u))

    def systems(self, p: Params) -> Sequence[System | str]:
        sp = self.system_params(p)
        inp = self.inputs
        coast = inp.coast
        o = type(self).options
        voyages: tuple[System, ...] = ()
        if o.voyages is not None:
            vp = dataclasses.replace(o.voyages, demography=sp["demography"])
            voyages = (SeaVoyages(coast, self.voyage_outcomes(), vp),)
        farming: tuple[System, ...] = ()
        if type(self).options.agriculture:
            from eranshahr.systems import CropKnowledge, CropKnowledgeParams

            farming = (CropKnowledge(o.crop_knowledge or CropKnowledgeParams()),)
            if o.tool_knowledge is not None:
                from eranshahr.systems.knowledge import Knowledge

                farming = (
                    *farming,
                    Knowledge(
                        o.tool_knowledge,
                        after=("local_exchange", "migration", "crop_knowledge"),
                    ),
                )
        elif o.tool_knowledge is not None:
            raise ValueError("tool_knowledge needs agriculture (the flows it reads)")
        return (
            SeaLevelSystem(coast),
            ProductionSystem(sp["production"]),
            DemographySystem(sp["demography"]),
            LocalExchange(sp["local_exchange"]),
            Migration(sp["migration"]),
            *farming,
            *voyages,
            ArrivalSystem(
                self._regions,
                table_land=lambda t: coast.land_fraction(coast.step(t)),
                ice=inp.ice_at,
                components=lambda t: coast.components(coast.step(t)),
                start_component=self._start_component,
            ),
        )

    # -- the start -----------------------------------------------------------------------

    def start_nodes(self, t0: float) -> NDArray[np.intp]:
        """The ``africa`` region's nodes with land in mainland Africa's component."""
        coast = self.inputs.coast
        k = coast.step(t0)
        land = coast.land_fraction(k) > 0
        if type(self).options.start == "land":
            out_l: NDArray[np.intp] = np.flatnonzero(land).astype(np.intp)
            return out_l
        comp = coast.components(k)
        c0 = comp[self._africa_node()]
        nodes = self._regions["africa"]
        out: NDArray[np.intp] = nodes[(comp[nodes] == c0) & land[nodes]].astype(np.intp)
        return out

    def capacity(self, world: World, p: Params, t0: float) -> NDArray[np.float64]:
        """``K*`` at ``t0``: a one-year probe of the coast and production (no people move;
        ``K*`` does not depend on the population without towns)."""
        from eranshahr.engine import Simulation

        sp = self.system_params(p)
        prod = dataclasses.replace(
            sp["production"], active_nodes=False, crop_knowledge=False, cropland=None
        )
        seed = np.zeros(world.mesh.n_nodes)
        seed[self.start_nodes(t0)] = 1.0
        probe = Simulation(
            world,
            [SeaLevelSystem(self.inputs.coast), ProductionSystem(prod)],
            t0=t0,
            t1=t0 + 1.0,
            seed=0,
            initial={POPULATION: seed},
        )
        probe.run()
        out: NDArray[np.float64] = np.asarray(
            probe.state[CARRYING_CAPACITY].value, dtype=np.float64
        )
        return out

    def initial(self, layers: LayerSet, world: World, p: Params, t0: float) -> Mapping[str, Any]:
        """``f K*`` on the start nodes (module docstring)."""
        o = type(self).options
        k_star = self.capacity(world, p, t0)
        nodes = self.start_nodes(t0)
        cap = float(k_star[nodes].sum())
        lo, hi = o.start_total
        f = o.start_share
        if o.start == "africa" and cap > 0 and not lo <= f * cap <= hi:
            f = (lo if f * cap < lo else hi) / cap
        pop = np.zeros(world.mesh.n_nodes)
        pop[nodes] = f * k_star[nodes]
        coast = self.inputs.coast
        self.start = StartRecord(
            nodes=len(nodes),
            capacity_africa=cap,
            capacity_world=float(k_star.sum()),
            share=f,
            total=float(pop.sum()),
            step=coast.step(t0),
            component=int(coast.components(coast.step(t0))[self._africa_node()]),
        )
        return {POPULATION: pop}


GENTLE_SLOPE: Final = "slope_fraction_below[0.15]"
"""The share of a node with slopes below 0.15 m/m (the sub-node terrain product; all of
the node's area, so the shelves a low sea leaves dry count too)."""
SLOPE_LAYERS: Final[Mapping[str, tuple[str, str]]] = {
    "node": ("slope_fraction_below[0.15]", "slope_fraction_below[0.05]"),
    "land": ("land_slope_fraction_below[0.15]", "land_slope_fraction_below[0.05]"),
}
"""``P7Options.slopes``: the layers of the small streams (``< 0.15`` m/m) and of the qanats
and paddies (``< 0.05`` m/m; the thresholds of :data:`~eranshahr.data.terrain.SLOPE_THRESHOLDS`)."""


def slope_layers(slopes: str) -> tuple[str, str]:
    """The ``(stream, qanat and paddy)`` layers of ``P7Options.slopes``."""
    if slopes not in SLOPE_LAYERS:
        raise ValueError(f"slopes must be one of {tuple(SLOPE_LAYERS)} or None, got {slopes!r}")
    return SLOPE_LAYERS[slopes]


def require_slope_layers(layers: Iterable[str], slopes: str | None) -> None:
    """``KeyError`` unless ``layers`` (names) hold the layers of ``slopes`` (``None``:
    nothing needed): an absent slope layer is not read as 1 (``docs/p7-trig.md``)."""
    if slopes is None:
        return
    have = set(layers)
    missing = [n for n in slope_layers(slopes) if n not in have]
    if missing:
        raise KeyError(f"slopes={slopes!r} needs the layers {missing} "
                       "(with_gentle_slopes(..., slopes=...))")  # fmt: skip


def world_land_params(slopes: str | None) -> WorldLandParams:
    """The global rules of the P7 world: their defaults, or with ``slopes`` the small
    streams, qanats and paddies read :func:`slope_layers` (``docs/p7-trig.md``)."""
    if slopes is None:
        return WorldLandParams()
    stream, flat = slope_layers(slopes)
    return WorldLandParams(stream_slope=stream, qanat_slope=flat, paddy_flat=flat)


class P7Farmers(P7Foragers):
    """A window with farming (``docs/p7-crop.md``): P7-4's crop knowledge and the cropland
    from farm labour (its defaults; the gentle-slope share bounds the arable land where
    that layer is given, :func:`with_gentle_slopes`), started with the foragers' own
    ``K*`` on every land node (``start="land"``, ``f`` = 1). Not the design's run from
    -120 kyr."""

    options = P7Options(
        start="land",
        start_share=1.0,
        agriculture=True,
        cropland=CroplandParams(slope_layer=GENTLE_SLOPE),
    )


def with_gentle_slopes(inputs: P7Inputs, paths: DataPaths, slopes: str | None = None) -> P7Inputs:
    """``inputs`` with :data:`GENTLE_SLOPE` on the P7 mesh among the static layers (for
    ``CroplandParams(slope_layer=GENTLE_SLOPE)``); with ``slopes`` ``None`` (the default)
    only that layer, so the global rules that read the ``land_slope_fraction_below`` layers
    keep their defaults; otherwise also the layers of ``P7Options.slopes``
    (:func:`slope_layers`, ``docs/p7-trig.md``)."""
    from eranshahr.data.world import GlobalDataConfig, build_global_products
    from eranshahr.data.world_area import P7_WORLD, SUBGRID_TERRAIN, build_world_area

    config = dataclasses.replace(P7_WORLD, layers=(SUBGRID_TERRAIN,))
    products = build_global_products(
        paths, GlobalDataConfig(hyde_layers=()), missing="skip", progress=None
    )
    area = build_world_area(config, paths, missing="skip", products=products)
    if GENTLE_SLOPE not in area.layers:
        raise RuntimeError(f"no {GENTLE_SLOPE} on the P7 mesh (sub-node terrain missing)")
    base = inputs.base.with_layer(area.layers[GENTLE_SLOPE])
    keys = {**inputs.keys, "gentle_slope": GENTLE_SLOPE}
    if slopes is not None:
        names = slope_layers(slopes)
        missing = [n for n in names if n not in area.layers]
        if missing:
            raise RuntimeError(f"no {missing} on the P7 mesh (sub-node terrain missing)")
        for name in names:
            if name != GENTLE_SLOPE:
                base = base.with_layer(area.layers[name])
        keys = {**keys, "slopes": slopes}
    return dataclasses.replace(inputs, base=base, keys=keys)


def simulate(
    inputs: P7Inputs,
    scenario: type[P7Foragers] = P7Foragers,
    *,
    seed: int = 0,
    t0: float = -120_000.0,
    t1: float = -100_000.0,
    snapshot_times: Sequence[float] = (),
    snapshot_variables: Sequence[str] = (POPULATION,),
) -> Any:
    """A ready-to-run simulation of ``scenario`` over ``[t0, t1)`` (one-year steps); the
    scenario object (with its :class:`StartRecord`) is ``sim.p7_scenario``."""
    from eranshahr.engine.build import simulation
    from eranshahr.space.cost import TerrainCost

    sc = scenario(inputs)
    sim = simulation(
        sc,
        mesh=inputs.mesh,
        layers=inputs.base,
        features={},
        seed=seed,
        t0=t0,
        t1=t1,
        cost=TerrainCost(sea_passable=False, ice_penalty=scenario.options.ice_penalty),
        snapshot_times=snapshot_times,
        snapshot_variables=snapshot_variables,
    )
    sim.p7_scenario = sc  # type: ignore[attr-defined]
    return sim
