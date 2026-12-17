"""The model mode on the globe (G6, ``docs/global.md`` §6 G6): the G5 historical mode
(:class:`~scenarios.world_borders.WorldHistorical`) until a branch year, then the border
model of the regional ``ModelledOnset`` (``docs/p6-borders.md`` §13.16-13.25) on the global
node-set units, 0-200 CE.

    from scenarios.world import WorldMembers
    from scenarios.world_model import WorldModelled
    sim = WorldMembers(WorldModelled)(seed=0)   # timeline 0 -> 1, the model 1 -> 200
    sim.run()

- **branch** (:data:`BRANCH`, ``WorldModelled(branch=...)``): the Cliopatria timeline (with
  the G5 corrections) is replayed up to and including the branch year (its breaks at the
  branch apply: the 1 CE map); its later changes are dropped
  (``HistoricalBorders(until=...)`` just past the branch) and the model starts at the
  branch (``BorderModelParams.start``). From the branch the borders move only by the
  model: onset, information-form peace, field armies, cohesion and crises (one revolt per
  crisis), truce and renewal, capitals, the review fixes (deterministic cession priority);
  every move is a whole-unit transfer (G5 owner's decision 1: no ``PartitionLayer`` on the
  sphere, no frontier drift);
- **parameters** (:data:`WORLD_ONSET_PARAMS`): the regional ``ONSET_PARAMS``
  (``scenarios.sasanian_borders``) unchanged (``h_0`` = 0.01, weariness off, no fitting),
  except the two entries that are data of the Sasanian region: ``onset_history`` (the
  Roman-Persian wars before 300) and ``capitals`` (the capitals of 300) are empty;
- **no external strengths** (``docs/global.md`` §4.6 4): the globe is closed, every polity
  is whole. :meth:`WorldModelled.border_params` refuses ``external``, ``entries``,
  ``gateways`` and ``whole_polity_shares``; :func:`~scenarios.world_borders.records`
  already refuses the ``external_strength`` property;
- **capitals**: none is given (【仮置】 :data:`WORLD_CAPITALS` empty): every polity takes
  its most populous unit it owns and holds (the model's rule for a polity without a
  capital, §13.21), and moves it when it loses it;
- **wars' pressure**: the war system turns the model's wars (onsets, renewals, civil wars)
  into deaths and flight near the frontier (``WarSystem``, the regional mechanism); no war
  hook is given after the branch (no scripted war or conquest);
- **boundary inputs**: the Antonine plague (165-180, in the units the Roman Empire holds
  each year, as G5; in the model mode that is the model's Rome) stays. Trade stays off
  (G5 owner's decision 5).

Not modelled (the scope of the regional model): wars into unowned land (``polity:none``:
the land Cliopatria leaves to no polity stays unowned; polities are born only of
secessions), raids, alliances (the dataset's Han-Xiongnu alliance is kept as a relation
but, as in the region, it does not act), crossing the sea (the onset needs units that share
a mesh edge; where a mesh edge spans a strait, two land units touch across it:
``scripts/g6_run.py`` lists those pairs and the wars fought only across them).
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping, Sequence
from typing import Any, ClassVar, Final

from eranshahr.data import DataPaths
from eranshahr.engine.system import System
from eranshahr.features.ids import FeatureId
from eranshahr.scenario.dsl import Params
from eranshahr.state.borders import Suppression
from eranshahr.systems import BorderModel, BorderModelParams, PolitySystem, WarParams, WarSystem
from scenarios.sasanian_borders import ONSET_PARAMS
from scenarios.world import WorldBaseline, WorldInputs
from scenarios.world_borders import UnitParams, WorldHistorical

__all__ = [
    "BRANCH",
    "WORLD_CAPITALS",
    "WORLD_ONSET_PARAMS",
    "WorldModelled",
    "WorldModelledNoWarPressure",
]

BRANCH: Final = 1.0
"""The branch year: Cliopatria's 1 CE (the G5 validation's slice, 44 polities); the
timeline's first break is 0 (``docs/global.md`` §1.2). Override with
``WorldModelled(branch=...)``."""

WORLD_CAPITALS: Final[tuple[tuple[FeatureId, FeatureId, float], ...]] = ()
"""【仮置】 The capitals at the branch (``BorderModelParams.capitals``): none. Every polity
takes its most populous unit it owns and holds (the model's rule, §13.21). A list of the
historical seats (Rome, Chang'an, Ctesiphon, ...) as Reba city ids is scenario data to
add (owner's decision)."""

WORLD_ONSET_PARAMS: Final[Mapping[str, Any]] = {
    **ONSET_PARAMS,
    "onset_history": (),
    "capitals": WORLD_CAPITALS,
}
"""The border model's parameters on the globe: the regional ``ONSET_PARAMS`` (onset with
``h_0`` = 0.01, information peace hazard, collapse only when losing, material exhaustion
recovering in 7 years without a war-year term, field share 0.2 with winter quarters,
civil-war pressure, capitals; weariness of each war off) with its two pieces of Sasanian
data emptied: no wars before the branch (the pairs' rivalry ``R`` starts at 0) and no
listed capitals (:data:`WORLD_CAPITALS`). Not re-tuned."""


class WorldModelled(WorldHistorical):
    """The global model mode (module docstring). ``branch``: the branch year (default
    :data:`BRANCH`); ``model``: the border model's parameters (default
    :data:`WORLD_ONSET_PARAMS`); the other arguments as :class:`WorldHistorical`."""

    branch: ClassVar[float] = BRANCH
    model_params: ClassVar[BorderModelParams] = BorderModelParams(**WORLD_ONSET_PARAMS)
    war_pressure: ClassVar[bool] = True
    """The war system turns the model's wars into deaths and flight (the regional
    ``ModelledOnset``'s)."""
    war_loss_table: ClassVar[bool] = True
    """The war system's ``war_losses`` diagnostic table (the run is the same either way)."""

    def __init__(
        self,
        inputs: WorldInputs | None = None,
        *,
        branch: float | None = None,
        model: BorderModelParams | None = None,
        units: UnitParams | None = None,
        suppress: Sequence[str | Suppression] = (),
        properties: Mapping[FeatureId, Mapping[str, float]] | None = None,
        paths: DataPaths | None = None,
    ) -> None:
        b = type(self).branch if branch is None else float(branch)
        # the branch year's own breaks are replayed (the timeline's state *at* the branch:
        # ``until`` drops changes at or after it, so it sits just past ``b``); the model
        # starts at ``b`` (``BorderModelParams.start``)
        super().__init__(
            inputs,
            units=units,
            until=math.nextafter(b, math.inf),
            suppress=suppress,
            properties=properties,
            paths=paths,
        )
        self.branch_year = b
        self.model = model if model is not None else type(self).model_params

    def border_params(self, p: Params) -> BorderModelParams:
        """The model's parameters; ``ValueError`` if they bring polities from outside the
        map (the globe is closed, ``docs/global.md`` §4.6 4) or war hooks (no scripted war
        after the branch)."""
        m = self.model
        outside = [
            name
            for name, value in (
                ("external", m.external),
                ("entries", m.entries),
                ("gateways", m.gateways),
                ("whole_polity_shares", m.whole_polity_shares),
            )
            if value
        ]
        if outside:
            raise ValueError(
                f"the globe is closed: no polity from outside the map ({', '.join(outside)})"
            )
        if m.wars:
            raise ValueError("no scripted war after the branch (BorderModelParams.wars)")
        return m if m.start is not None else dataclasses.replace(m, start=self.branch_year)

    def system_params(self, p: Params) -> dict[str, Any]:
        sp = super().system_params(p)
        sp["war"] = WarParams(loss_table=type(self).war_loss_table)
        return sp

    def systems(self, p: Params) -> Sequence[System | str]:
        base = WorldBaseline.systems(self, p)
        if self.inputs is None:
            return base
        sp = self.system_params(p)
        borders = BorderModel(
            self.border_params(p),
            plan=self.history().plan(self.properties),
            until=self.until,
            suppress=self.suppress,
        )
        out: list[System | str] = [borders, *base, PolitySystem(sp["polity"])]
        if type(self).war_pressure:
            out.append(WarSystem(sp["war"]))
        return tuple(out)


class WorldModelledNoWarPressure(WorldModelled):
    """:class:`WorldModelled` without the war system (the wars move borders but kill and
    displace no one): a sensitivity of the economy's response, not a mode."""

    war_pressure: ClassVar[bool] = False
