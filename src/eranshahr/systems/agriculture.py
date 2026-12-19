"""Crop knowledge: domestication as a boundary input, spread by people (P7-4,
``docs/p7-agri.md``, ``docs/p7-design.md`` §7). Off by default: no scenario lists the
system, and production reads the knowledge only with ``ProductionParams.crop_knowledge``.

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
Knowledge is never lost (【仮置】). The system runs after migration, so production uses the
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
    centre_nodes,
    first_year,
)
from eranshahr.engine.output import TableSpec
from eranshahr.engine.system import System, SystemContext, param
from eranshahr.systems.common import KNOWN_CROPS, LIVELIHOODS
from eranshahr.systems.livelihoods import Livelihood
from eranshahr.systems.movement import EXCHANGE_FLOWS, MIGRATION_FLOWS, ExchangeFlows, Flows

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


@dataclass(frozen=True, eq=False)
class KnownCrops:
    """``known`` ``(N, K)`` 0/1 and ``since`` ``(N, K)`` (the year it became known, NaN
    while unknown) for the keys ``keys``."""

    keys: tuple[str, ...]
    known: NDArray[np.bool_]
    since: NDArray[np.float64]

    def index(self, key: str) -> int:
        return self.keys.index(key)

    def column(self, key: str) -> NDArray[np.float64]:
        """``known[:, key]`` as 0.0/1.0."""
        out: NDArray[np.float64] = self.known[:, self.index(key)].astype(np.float64)
        return out


INFLOW_SCALE_BAND: Final = (3.0, 35.0)
"""The sensitivity band of ``I_0`` (:attr:`CropKnowledgeParams.inflow_scale`): Fort's
``T / C`` range rounded (owner's decision of 2026-12-18)."""


@dataclass(frozen=True)
class CropKnowledgeParams:
    """Parameters (module docstring; the three numbers 【仮置】, ``docs/p7-agri.md`` §3)."""

    centres: tuple[DomesticationCentre, ...] = DOMESTICATION_CENTRES
    keys: tuple[str, ...] = KNOWLEDGE_KEYS
    livelihoods: tuple[Livelihood, ...] | None = None
    """The production table (its ``crop`` column says which livelihood carries which
    key); ``None``: :data:`~eranshahr.systems.livelihoods_world.WORLD_LIVELIHOODS`."""
    carriers: Mapping[str, tuple[str, ...]] = field(default_factory=lambda: dict(CARRIERS))
    share_min: Param = 0.1
    """``s_min``: the share of a node's farm labour in a key's livelihoods from which its
    emigrants carry the key (a tenth: a practice of many households, not of a few;
    【仮置】)."""
    inflow_min: Param = 0.0
    """``I_min`` (persons a year): fewer carriers arriving teach nothing. 0: no threshold
    (the owner's decision of 2026-12-18, proposed after the trial's speeds were seen: a
    per-step threshold depends on the time step, the hazard ``1 - exp(-I/I_0)`` does not;
    ``docs/p7-agri.md`` §3). The design's 1 person a year remains a choice."""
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
    exchange: str = "one_way"
    """Which of local exchange's flows carry knowledge (``exchange_flows``):
    ``"one_way"`` (the dispersal both ways along an edge, whose difference is the net
    flow; ``docs/p7-agri.md`` §2: knowledge travels with persons, and two opposite
    streams that cancel in numbers still carry it), ``"net"`` (the net flow only, the
    literal reading of ``docs/p7-design.md`` §7.2) or ``"off"``."""
    migration: bool = True
    """Count migration's flows (``migration_flows``)."""
    strict: bool = False
    """Raise on a P7-Z4 violation (else only recorded)."""


def carrier_shares(
    shares: NDArray[np.float64],
    table: Sequence[Livelihood],
    keys: Sequence[str],
    carriers: Mapping[str, tuple[str, ...]],
) -> NDArray[np.float64]:
    """``(N, K)``: for each key the node's farm-labour share in the livelihoods carrying
    it (``shares`` ``(N, L)`` in table order)."""
    s = np.asarray(shares, dtype=np.float64)
    out = np.zeros((s.shape[0], len(keys)))
    for k, key in enumerate(keys):
        crops = carriers.get(key, (key,))
        cols = [i for i, lv in enumerate(table) if lv.crop in crops]
        if cols:
            out[:, k] = s[:, cols].sum(axis=1)
    return out


def realised_shares(live: Any, table: Sequence[Livelihood]) -> NDArray[np.float64]:
    """``(N, L)`` in table order: the share of each node's farm labour that production
    put into each livelihood this year (``Livelihoods.labour / Livelihoods.farm``; 0 where
    nobody farms)."""
    names = tuple(lv.name for lv in table)
    if tuple(live.names) != names:
        raise ValueError(f"livelihoods has {tuple(live.names)}, the table {names}")
    labour = np.asarray(live.labour, dtype=np.float64)
    farm = labour.sum(axis=0)
    out: NDArray[np.float64] = np.where(
        farm[:, None] > 0, labour.T / np.where(farm > 0, farm, 1.0)[:, None], 0.0
    )
    return out


def spread_inflow(
    flows: Sequence[Flows], carrying: NDArray[np.bool_], n: int
) -> NDArray[np.float64]:
    """``(N, K)``: ``I_jk``, the persons arriving at each node from nodes ``carrying``
    ``(N, K)`` the key."""
    out = np.zeros((n, carrying.shape[1]))
    for f in flows:
        if not len(f.src):
            continue
        for k in range(carrying.shape[1]):
            if carrying[:, k].any():
                out[:, k] += f.inflow(n, carrying[:, k])
    return out


def node_uniforms(base: int, nodes: NDArray[np.intp]) -> NDArray[np.float64]:
    """Uniforms in [0, 1), one per node, from the 64-bit ``base``: the splitmix64 hash of
    ``base + (node + 1) * 0x9E3779B97F4A7C15`` (Steele, Lea & Flood 2014), top 53 bits.
    Each node's value depends only on ``base`` and its index."""
    with np.errstate(over="ignore"):
        z = np.uint64(base) + (np.asarray(nodes, dtype=np.uint64) + np.uint64(1)) * np.uint64(
            0x9E3779B97F4A7C15
        )
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
    out: NDArray[np.float64] = (z >> np.uint64(11)).astype(np.float64) * 2.0**-53
    return out


def z4_violations(
    known: KnownCrops,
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


class CropKnowledge(System):
    """The crop knowledge (module docstring)."""

    tables = MappingProxyType(
        {
            "crop_knowledge": TableSpec(("t", "crop"), zero=("new", "from_centre")),
            "crop_knowledge_z4": TableSpec(("t",)),
        }
    )

    def __init__(
        self,
        params: CropKnowledgeParams | None = None,
        *,
        name: str = "crop_knowledge",
        after: tuple[str, ...] = ("local_exchange", "migration"),
    ) -> None:
        self.params = params or CropKnowledgeParams()
        self.name = name
        self.optional = (LIVELIHOODS, EXCHANGE_FLOWS, MIGRATION_FLOWS)
        self.outputs = (KNOWN_CROPS,)
        self.after = after
        self.step = 1.0
        self._nodes: dict[int, NDArray[np.intp]] = {}

    @property
    def table(self) -> tuple[Livelihood, ...]:
        if self.params.livelihoods is not None:
            return self.params.livelihoods
        from eranshahr.systems.livelihoods_world import WORLD_LIVELIHOODS

        return WORLD_LIVELIHOODS

    def _centre_nodes(self, ctx: SystemContext, c: int) -> NDArray[np.intp]:
        if c not in self._nodes:
            self._nodes[c] = centre_nodes(self.params.centres[c], ctx.mesh)
        return self._nodes[c]

    def _switch_on(
        self, ctx: SystemContext, known: NDArray[np.bool_], since: NDArray[np.float64]
    ) -> dict[str, int]:
        """Switch on the centres whose year has come; the nodes newly known per key."""
        keys = self.params.keys
        new: dict[str, int] = {}
        for c, centre in enumerate(self.params.centres):
            if centre.key not in keys or centre.year > ctx.t + 1e-9:
                continue
            k = keys.index(centre.key)
            nodes = self._centre_nodes(ctx, c)
            fresh = nodes[~known[nodes, k]]
            if len(fresh):
                known[fresh, k] = True
                since[fresh, k] = ctx.t
                new[centre.key] = new.get(centre.key, 0) + len(fresh)
        return new

    def initialize(self, ctx: SystemContext) -> Mapping[str, Any]:
        self._nodes = {}
        n = int(ctx.mesh.n_nodes)
        keys = self.params.keys
        for key in self.params.carriers:
            if key not in keys:
                raise ValueError(f"carrier key {key!r} is not a knowledge key")
        known = np.zeros((n, len(keys)), dtype=bool)
        since = np.full((n, len(keys)), np.nan)
        self._switch_on(ctx, known, since)
        return {KNOWN_CROPS: KnownCrops(keys, known, since)}

    def run(self, ctx: SystemContext) -> Mapping[str, Any]:
        p = self.params
        prev: KnownCrops = ctx.state[KNOWN_CROPS]
        keys = p.keys
        if prev.keys != keys:
            raise ValueError(f"known_crops has keys {prev.keys}, the system {keys}")
        n = prev.known.shape[0]
        known = prev.known.copy()
        since = prev.since.copy()
        # this year's labour (production ran before the movers), not ``labour_shares``,
        # which already holds next year's
        shares = (
            realised_shares(ctx.state[LIVELIHOODS], self.table)
            if LIVELIHOODS in ctx.state
            else None
        )
        z4 = z4_violations(prev, shares, self.table, p.centres, ctx.t)
        ctx.record("crop_knowledge_z4", labour=z4["labour"], early=z4["early"])
        if p.strict and (z4["labour"] > 0 or z4["early"] > 0):
            raise RuntimeError(f"P7-Z4 violated at {ctx.t}: {z4}")
        # spread by the year's movers (from the knowledge they had when they moved)
        spread: dict[str, int] = {}
        flows: list[Flows] = []
        if p.exchange not in ("one_way", "net", "off"):
            raise ValueError(f"exchange must be one_way, net or off, got {p.exchange!r}")
        if p.exchange != "off" and EXCHANGE_FLOWS in ctx.state:
            ex: ExchangeFlows = ctx.state[EXCHANGE_FLOWS]
            flows.append(ex.one_way() if p.exchange == "one_way" else ex.net())
        if p.migration and MIGRATION_FLOWS in ctx.state:
            flows.append(ctx.state[MIGRATION_FLOWS])
        if shares is not None and flows:
            carry = carrier_shares(shares, self.table, keys, p.carriers)
            carrying = known & (carry >= param(p.share_min))
            if carrying.any():
                inflow = spread_inflow(flows, carrying, n)
                i_min, i_0 = param(p.inflow_min), param(p.inflow_scale)
                for k, key in enumerate(keys):
                    cand = np.flatnonzero(
                        (~known[:, k]) & (inflow[:, k] >= i_min) & (inflow[:, k] > 0)
                    )
                    if not len(cand):
                        continue
                    prob = -np.expm1(-inflow[cand, k] / i_0)
                    rng = ctx.substream("p7.crop", key, round(ctx.t))
                    base = int(rng.integers(0, 2**63, dtype=np.int64))
                    hit = cand[node_uniforms(base, cand) < prob]
                    known[hit, k] = True
                    since[hit, k] = ctx.t
                    if len(hit):
                        spread[key] = spread.get(key, 0) + len(hit)
        centre = self._switch_on(ctx, known, since)
        for k, key in enumerate(keys):
            got = spread.get(key, 0) + centre.get(key, 0)
            if got:
                ctx.record(
                    "crop_knowledge",
                    crop=key,
                    new=float(got),
                    from_centre=float(centre.get(key, 0)),
                    known=float(known[:, k].sum()),
                )
        return {KNOWN_CROPS: KnownCrops(keys, known, since)}
