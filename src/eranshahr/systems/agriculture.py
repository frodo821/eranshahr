"""Crop knowledge: domestication as a boundary input, spread by people (P7-4,
``docs/p7-agri.md``, ``docs/p7-design.md`` §7): the crop instance of the general
knowledge layer (:mod:`eranshahr.systems.knowledge`, ``docs/p7-know.md``). Off by
default: no scenario lists the system, and production reads the knowledge only with
``ProductionParams.crop_knowledge``.

**State** ``known_crops`` (:class:`KnownCrops`): per node and knowledge key ``k`` (a crop
or herd of the livelihood table, :data:`~eranshahr.data.domestication.KNOWLEDGE_KEYS`)
whether ``k`` is known (0/1) and the year it became so. With the crop knowledge on, the
global livelihoods read ``known[k]`` in place of the layer ``crop_availability[k]``
(:class:`~eranshahr.systems.livelihoods_world.WorldLand`), so a crop yields nothing where
it is not known, whatever the climate.

**Centres** (the only scripted history of P7). At the first step whose year reaches a
centre's switch-on year (:attr:`~eranshahr.data.domestication.DomesticationCentre.year`,
the completion of domestication), its key becomes known at the centre's nodes
(:func:`~eranshahr.data.domestication.centre_nodes`), whether or not anyone lives there.

**Spread** (``docs/p7-design.md`` §7.2). People carry what they know: of the persons
moving into node ``j`` this year (local exchange's flows along the mesh edges, by
default the one-way dispersal whose difference is the net flow (``exchange``), and the
persons migration sent; :class:`~eranshahr.systems.movement.ExchangeFlows` and
:class:`~eranshahr.systems.movement.Flows`, written by those systems with
``record_flows``), ``I_jk`` came from nodes that know ``k`` and put at
least ``s_min`` of their farm labour into it (the livelihoods whose ``crop`` is one of
``carriers[k]``: the horse rides with the herders). The labour is this year's, as
production worked it (``Livelihoods.labour``, :func:`realised_shares`), not the shares
production leaves in ``labour_shares`` for next year (``docs/p7-integ.md`` #5). Where
``k`` is not yet known and ``I_jk >= I_min`` (default 0: any arrival) it becomes known
with probability ``1 - exp(-I_jk / I_0)``: one uniform per node and key,
``node_uniforms(b, j)`` with ``b`` one 64-bit draw from ``ctx.substream("p7.crop", k, t)``
(a counter-based hash of the node index, so adding a node or a key shifts no other draw
and no generator is made per node).
Knowledge is never lost by default (【仮置】); the general layer's holder loss
(``holder_min``, :mod:`eranshahr.systems.knowledge`, ``docs/p7-know.md``) is off by
default. The system runs after migration, so production uses the
year's new knowledge from the next year: a crop is farmed only after its date (P7-Z4).

The spread is not given a speed: it is what the model's movement makes of it (the
exchange's mobility, the famine and war migration, the crops' carrying capacities).
``s_min`` and ``I_min`` are 【仮置】; ``I_0`` (10, band 3-35) is the order of magnitude of
Fort 2012's conversion rate (owner's decision of 2026-12-18); none is chosen from results
(the farming front's speed is a criterion, P7-R4, not a target).

**P7-Z4** (:func:`z4_violations`, a table column every year): this year's farm labour
in a livelihood whose key is not known at the node, and the nodes knowing a key before
its first centre's year, are both zero.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from eranshahr.core.uncertain import Param
from eranshahr.data.domestication import (
    DOMESTICATION_CENTRES,
    KNOWLEDGE_KEYS,
    DomesticationCentre,
    first_year,
)
from eranshahr.engine.output import TableSpec
from eranshahr.engine.system import SystemContext
from eranshahr.systems.common import KNOWN_CROPS
from eranshahr.systems.knowledge import (
    Knowledge,
    KnowledgeParams,
    KnownKeys,
    carrier_shares,
    node_uniforms,
    realised_shares,
    spread_inflow,
)
from eranshahr.systems.livelihoods import Livelihood

__all__ = [
    "CARRIERS",
    "INFLOW_SCALE_BAND",
    "KNOWN_CROPS",
    "CropKnowledge",
    "CropKnowledgeParams",
    "KnownCrops",
    "carrier_shares",
    "node_uniforms",
    "realised_shares",
    "spread_inflow",
    "z4_violations",
]

CARRIERS: Final[Mapping[str, tuple[str, ...]]] = MappingProxyType({"horse": ("livestock",)})
"""Keys carried by the labour of other keys' livelihoods (default: a key by its own)."""

KnownCrops = KnownKeys
"""The crop knowledge's state (:class:`~eranshahr.systems.knowledge.KnownKeys`, every key
a practice: ``known`` (N, K), ``since`` (N, K))."""


INFLOW_SCALE_BAND: Final = (3.0, 35.0)
"""The sensitivity band of ``I_0`` (:attr:`CropKnowledgeParams.inflow_scale`): Fort's
``T / C`` range rounded (owner's decision of 2026-12-18)."""


@dataclass(frozen=True)
class CropKnowledgeParams(KnowledgeParams):
    """Parameters (module docstring; the three numbers 【仮置】, ``docs/p7-agri.md`` §3).
    The general layer's options (:class:`~eranshahr.systems.knowledge.KnowledgeParams`:
    ``holder_min``, ``kinds``, ``hazards``) are off by default."""

    centres: tuple[Any, ...] = DOMESTICATION_CENTRES
    keys: tuple[str, ...] = KNOWLEDGE_KEYS
    carriers: Mapping[str, tuple[str, ...]] = field(default_factory=lambda: dict(CARRIERS))
    inflow_scale: Param = 10.0
    """``I_0`` (persons a year, i.e. carrier-years per year): carriers arriving whose
    knowledge takes hold with probability ``1 - 1/e`` within the year. 10, band 3 and 35
    (the owner's decision of 2026-12-18; was 100 【仮置】): from Fort 2012 (PNAS 109:18669),
    a farmer at the front converts ``C`` = 1.0-10.9 foragers per generation ``T`` = 29-35
    years (Pinhasi, Fort & Ammerman 2005); reading "the first conversion makes the key
    known", one carrier present for a year gives the hazard ``C / T`` and
    ``I_0 = T / C`` = 29/10.9-35/1.0 ≈ 2.7-35 carrier-years (``docs/p7-fix.md`` §5).
    An order of magnitude: Fort's ``C`` is foragers taking up farming, not farmers taking
    up a new crop."""
    stream: str = "p7.crop"
    strict: bool = False
    """Raise on a P7-Z4 violation (else only recorded)."""


def z4_violations(
    known: KnownKeys,
    shares: NDArray[np.float64] | None,
    table: Sequence[Livelihood],
    centres: Sequence[DomesticationCentre],
    t: float,
    *,
    tol: float = 1e-12,
) -> dict[str, float]:
    """P7-Z4: ``labour`` the largest farm-labour share in a livelihood whose key is not
    known at the node (keys of the knowledge only), ``early`` the nodes knowing a key
    before its first centre's year (both 0 when the criterion holds)."""
    worst = 0.0
    if shares is not None:
        s = np.asarray(shares, dtype=np.float64)
        for i, lv in enumerate(table):
            if lv.crop is None or lv.crop not in known.keys:
                continue
            bad = ~known.known[:, known.index(lv.crop)]
            if bad.any():
                worst = max(worst, float(s[bad, i].max(initial=0.0)))
    early = 0
    for k, key in enumerate(known.keys):
        if t < first_year(key, centres) - 1e-9:
            early += int(known.known[:, k].sum())
    return {"labour": worst if worst > tol else 0.0, "early": float(early)}


class CropKnowledge(Knowledge):
    """The crop knowledge (module docstring): the general layer writing ``known_crops``
    and the tables ``crop_knowledge`` (gains), ``crop_knowledge_z4`` and, with the holder
    loss on, ``crop_knowledge_loss``."""

    tables = MappingProxyType(
        {
            "crop_knowledge": TableSpec(("t", "crop"), zero=("new", "from_centre")),
            "crop_knowledge_z4": TableSpec(("t",)),
            "crop_knowledge_loss": TableSpec(("t", "crop"), zero=("lost",)),
        }
    )
    key_column = "crop"
    params: CropKnowledgeParams

    def __init__(
        self,
        params: CropKnowledgeParams | None = None,
        *,
        name: str = "crop_knowledge",
        after: tuple[str, ...] = ("local_exchange", "migration"),
    ) -> None:
        super().__init__(
            params or CropKnowledgeParams(),
            name=name,
            output=KNOWN_CROPS,
            table="crop_knowledge",
            after=after,
        )

    def _before(self, ctx: SystemContext, prev: KnownKeys, shares: Any) -> None:
        p = self.params
        z4 = z4_violations(prev, shares, self.table, p.centres, ctx.t)
        ctx.record("crop_knowledge_z4", labour=z4["labour"], early=z4["early"])
        if getattr(p, "strict", False) and (z4["labour"] > 0 or z4["early"] > 0):
            raise RuntimeError(f"P7-Z4 violated at {ctx.t}: {z4}")

    def _record_loss(self, ctx: SystemContext, key: str, lost: int, known: int) -> None:
        ctx.record("crop_knowledge_loss", crop=key, lost=float(lost), known=float(known))
