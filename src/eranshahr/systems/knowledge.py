"""The general knowledge layer: generation, spread and loss of knowledge keys
(``docs/p7-know.md``; generalised from P7-4's crop knowledge, ``docs/p7-agri.md``).

**Keys and kinds.** A knowledge key is a crop or herd (P7-4) or a technique (a metal tool).
Each key has a kind:

- ``"practice"`` (the default; crops and herds): knowing it and doing it are one; the
  state holds one layer, ``known``.
- ``"artefact"`` (tools): two layers. ``known`` is **can use** (access to the object: the
  node has the tool), ``make`` is **can make** (the production knowledge: smelting and
  smithing). ``make`` implies ``known``. Can-use spreads with the year's flows of persons
  and goods (below); can-make is a structural slot: it is placed at the key's centres and
  does not spread (``KnowledgeParams.make_spread`` = ``"off"``, the only rule so far).

**State** (:class:`KnownKeys`): per node and key ``known`` (0/1) and ``since`` (the year it
became known, NaN while unknown); for artefact keys also ``make`` and ``make_since``.

**Generation** (per key, one of):

1. *Centres* (literature centre and date, the default): at the first step whose year
   reaches a centre's switch-on year (``centre.year``), the key becomes known (and, for an
   artefact, makeable) at the centre's nodes (``centre_nodes``), whether or not anyone
   lives there (with the holder loss on: at its nodes with holders). The switch-on is
   applied at every step: a centre is a standing boundary input (with the holder loss, a
   depopulated centre node gets its key back when it is refilled).
2. *Hazard* (:class:`HazardGeneration`, a structural slot, unused): where a precondition
   holds and the key is not known, it is generated with a given probability. The rule
   (both callables) must be supplied: no rule and no value is adopted here.

**Spread** (``docs/p7-design.md`` §7.2, as P7-4): of the persons moving into node ``j``
this year (local exchange's flows, by default the one-way dispersal, and migration's;
written with ``record_flows``), ``I_jk`` came from **carriers** of ``k``: nodes that know
``k`` and put at least ``s_min`` of their farm labour into the livelihoods whose ``crop``
is one of ``carriers[k]`` (default: the key's own). Where ``k`` is not known and
``I_jk >= I_min`` it becomes known with probability ``1 - exp(-I_jk / I_0)``: one uniform
per node and key, ``node_uniforms(b, j)`` with ``b`` one 64-bit draw from
``ctx.substream(stream, k, t)``. For a tool the carriers are the nodes that can use it
and farm (the clearing livelihoods: every crop with a labour requirement).

**Loss.** (a) *Holder loss* (``holder_min``, off by default): knowledge needs holders; at
each step every node whose population (after this year's movers) is below ``h_min``
persons has no holders: it loses every key it knew (``known``, ``make``; ``since`` back to
NaN), and neither learns a key from the flows nor gets one from a centre or a hazard that
year. A reoccupied node learns again only from new flows (or its centre). The table rows
``lost`` count the nodes that lost a key in the year. (b) Gradual loss (small
populations, disuse): not implemented (``docs/p7-know.md`` §4: no form with
literature-backed values).

The system runs after migration; production (for the crop keys) uses the year's new
knowledge from the next year.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from eranshahr.core.uncertain import Param
from eranshahr.data.domestication import centre_nodes
from eranshahr.engine.output import TableSpec
from eranshahr.engine.system import System, SystemContext, param
from eranshahr.systems.common import LIVELIHOODS, POPULATION
from eranshahr.systems.livelihoods import Livelihood
from eranshahr.systems.movement import EXCHANGE_FLOWS, MIGRATION_FLOWS, ExchangeFlows, Flows

__all__ = [
    "KINDS",
    "KNOWN_TOOLS",
    "HazardGeneration",
    "Knowledge",
    "KnowledgeParams",
    "KnownKeys",
    "carrier_shares",
    "clearing_crops",
    "holder_loss",
    "node_uniforms",
    "realised_shares",
    "spread_inflow",
    "tool_knowledge_params",
]

KINDS: Final = ("practice", "artefact")
"""The kinds of knowledge key (module docstring)."""
KNOWN_TOOLS: Final = "known_tools"
"""The state of the tool knowledge (a :class:`KnownKeys` of the metal keys)."""


@dataclass(frozen=True, eq=False)
class KnownKeys:
    """``known`` ``(N, K)`` 0/1 (can use) and ``since`` ``(N, K)`` (the year it became
    known, NaN while unknown) for the keys ``keys``; ``make`` and ``make_since`` the same
    for can make (``None``: every key a practice, ``make`` is ``known``)."""

    keys: tuple[str, ...]
    known: NDArray[np.bool_]
    since: NDArray[np.float64]
    make: NDArray[np.bool_] | None = None
    make_since: NDArray[np.float64] | None = None

    def index(self, key: str) -> int:
        return self.keys.index(key)

    def column(self, key: str) -> NDArray[np.float64]:
        """``known[:, key]`` as 0.0/1.0."""
        out: NDArray[np.float64] = self.known[:, self.index(key)].astype(np.float64)
        return out

    def can_make(self, key: str) -> NDArray[np.bool_]:
        """``make[:, key]`` (``known`` for a practice)."""
        src = self.known if self.make is None else self.make
        out: NDArray[np.bool_] = np.asarray(src[:, self.index(key)], dtype=bool)
        return out


@dataclass(frozen=True)
class HazardGeneration:
    """Generation (ii), a structural slot: where ``precondition(ctx, state)`` ``(N,)`` holds
    and the key is not known, it becomes known (and makeable) with probability
    ``hazard(ctx, state)`` ``(N,)`` in the year. Both rules are supplied by the caller; no
    key uses this slot yet (``docs/p7-know.md`` §2)."""

    precondition: Callable[[SystemContext, KnownKeys], NDArray[np.bool_]]
    hazard: Callable[[SystemContext, KnownKeys], NDArray[np.float64]]
    note: str = ""


@dataclass(frozen=True)
class KnowledgeParams:
    """Parameters of the general layer (module docstring). The spread's three numbers are
    P7-4's (``docs/p7-agri.md`` §3, ``docs/p7-fix.md`` §5)."""

    centres: tuple[Any, ...] = ()
    """The literature centres (objects with ``key``, ``year`` and ``polygon``:
    :class:`~eranshahr.data.domestication.DomesticationCentre`,
    :class:`~eranshahr.data.metallurgy.MetalCentre`)."""
    keys: tuple[str, ...] = ()
    kinds: Mapping[str, str] = field(default_factory=dict)
    """The kind of each key (:data:`KINDS`; missing: ``"practice"``)."""
    hazards: Mapping[str, HazardGeneration] = field(default_factory=dict)
    """Keys generated by a hazard (structural slot, empty)."""
    livelihoods: tuple[Livelihood, ...] | None = None
    """The production table (its ``crop`` column says which livelihood carries which
    key); ``None``: :data:`~eranshahr.systems.livelihoods_world.WORLD_LIVELIHOODS`."""
    carriers: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    """The livelihood ``crop`` values whose labour carries a key (missing: the key)."""
    share_min: Param = 0.1
    """``s_min``: the share of a node's farm labour in a key's carrying livelihoods from
    which its emigrants carry the key (【仮置】, P7-4)."""
    inflow_min: Param = 0.0
    """``I_min`` (persons a year), P7-4 (owner's decision 2026-12-18: 0)."""
    inflow_scale: Param = 10.0
    """``I_0`` (persons a year), P7-4 (owner's decision 2026-12-18: 10, band 3-35)."""
    exchange: str = "one_way"
    """Which of local exchange's flows carry knowledge: ``"one_way"``, ``"net"``, ``"off"``."""
    migration: bool = True
    """Count migration's flows."""
    make_spread: str = "off"
    """How can-make spreads (artefact keys): ``"off"`` (placed at the centres only) or
    ``"migration"`` (``docs/p7-swidA.md`` R2: like can-use, by the year's migration flows
    only, from the nodes that can make and farm, with the same ``I_0`` and ``s_min``)."""
    use_radius_km: float | None = None
    """``docs/p7-swidA.md`` R1 (artefact keys): a node can use a key only within this
    great-circle distance (km) of a node that can make it; can-use is lost where no maker
    is near (Rivers 1912). ``None`` (default): off."""
    holder_min: Param | None = None
    """``h_min`` (persons): the holder loss (module docstring); ``None``: off."""
    stream: str = "p7.know"
    """The label of the random substreams (``ctx.substream(stream, key, t)``)."""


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


def clearing_crops(table: Sequence[Livelihood]) -> tuple[str, ...]:
    """The ``crop`` keys of the livelihoods that clear and till land (those with a labour
    requirement, ``labour_days``): a tool's carriers."""
    out: list[str] = []
    for lv in table:
        if lv.labour_days is not None and lv.crop is not None and lv.crop not in out:
            out.append(lv.crop)
    return tuple(out)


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


def holder_loss(population: NDArray[np.float64], holder_min: float) -> NDArray[np.bool_]:
    """``(N,)``: the nodes without holders (population below ``holder_min`` persons)."""
    out: NDArray[np.bool_] = np.asarray(population, dtype=np.float64) < holder_min
    return out


class Knowledge(System):
    """The general knowledge layer (module docstring): one instance per state (the crop
    knowledge, :class:`~eranshahr.systems.agriculture.CropKnowledge`, writes
    ``known_crops``; the tool knowledge writes :data:`KNOWN_TOOLS`). The table ``table``
    gets a row ``(t, key)`` for each key that gained or lost nodes in the year."""

    key_column: str = "key"

    def __init__(
        self,
        params: KnowledgeParams | None = None,
        *,
        name: str = "tool_knowledge",
        output: str = KNOWN_TOOLS,
        table: str = "tool_knowledge",
        after: tuple[str, ...] = ("local_exchange", "migration"),
    ) -> None:
        self.params = params or KnowledgeParams()
        self.name = name
        self.output = output
        self.table_name = table
        if type(self).tables is System.tables:  # a subclass may declare its own
            self.tables = MappingProxyType(
                {table: TableSpec(("t", self.key_column), zero=("new", "from_centre", "lost"))}
            )
        optional: tuple[str, ...] = (LIVELIHOODS, EXCHANGE_FLOWS, MIGRATION_FLOWS)
        if self.params.holder_min is not None:
            optional = (*optional, POPULATION)
        self.optional = optional
        self.outputs = (output,)
        self.after = after
        self.step = 1.0
        self._nodes: dict[int, NDArray[np.intp]] = {}

    # -- configuration ------------------------------------------------------------------

    @property
    def table(self) -> tuple[Livelihood, ...]:
        if self.params.livelihoods is not None:
            return self.params.livelihoods
        from eranshahr.systems.livelihoods_world import WORLD_LIVELIHOODS

        return WORLD_LIVELIHOODS

    def kind(self, key: str) -> str:
        return self.params.kinds.get(key, "practice")

    @property
    def has_make(self) -> bool:
        return any(self.kind(k) == "artefact" for k in self.params.keys)

    def _validate(self) -> None:
        p = self.params
        for key in p.carriers:
            if key not in p.keys:
                raise ValueError(f"carrier key {key!r} is not a knowledge key")
        for key, kind in p.kinds.items():
            if key not in p.keys:
                raise ValueError(f"kind of {key!r}, not a knowledge key")
            if kind not in KINDS:
                raise ValueError(f"{key}: kind {kind!r} (one of {KINDS})")
        for key in p.hazards:
            if key not in p.keys:
                raise ValueError(f"hazard of {key!r}, not a knowledge key")
        if p.make_spread not in ("off", "migration"):
            raise ValueError(f"make_spread {p.make_spread!r}: 'off' or 'migration'")

    def _centre_nodes(self, ctx: SystemContext, c: int) -> NDArray[np.intp]:
        if c not in self._nodes:
            self._nodes[c] = centre_nodes(self.params.centres[c], ctx.mesh)
        return self._nodes[c]

    # -- the steps ----------------------------------------------------------------------

    def _switch_on(
        self,
        ctx: SystemContext,
        known: NDArray[np.bool_],
        since: NDArray[np.float64],
        make: NDArray[np.bool_] | None = None,
        make_since: NDArray[np.float64] | None = None,
        holders: NDArray[np.bool_] | None = None,
    ) -> dict[str, int]:
        """Switch on the centres whose year has come (at their nodes with ``holders``, all
        when ``None``); the nodes newly known per key."""
        keys = self.params.keys
        new: dict[str, int] = {}
        for c, centre in enumerate(self.params.centres):
            if centre.key not in keys or centre.year > ctx.t + 1e-9:
                continue
            k = keys.index(centre.key)
            nodes = self._centre_nodes(ctx, c)
            if holders is not None:
                nodes = nodes[holders[nodes]]
            if make is not None and make_since is not None and self.kind(centre.key) == "artefact":
                fresh_m = nodes[~make[nodes, k]]
                make[fresh_m, k] = True
                make_since[fresh_m, k] = ctx.t
            fresh = nodes[~known[nodes, k]]
            if len(fresh):
                known[fresh, k] = True
                since[fresh, k] = ctx.t
                new[centre.key] = new.get(centre.key, 0) + len(fresh)
        return new

    def _hazard(
        self,
        ctx: SystemContext,
        state: KnownKeys,
        known: NDArray[np.bool_],
        since: NDArray[np.float64],
        make: NDArray[np.bool_] | None,
        make_since: NDArray[np.float64] | None,
        holders: NDArray[np.bool_] | None = None,
    ) -> dict[str, int]:
        """Generation (ii) for the keys with a :class:`HazardGeneration`."""
        out: dict[str, int] = {}
        for key, gen in self.params.hazards.items():
            k = self.params.keys.index(key)
            ok = np.asarray(gen.precondition(ctx, state), dtype=bool)
            if holders is not None:
                ok = ok & holders
            cand = np.flatnonzero(ok & ~known[:, k])
            if not len(cand):
                continue
            prob = np.clip(np.asarray(gen.hazard(ctx, state), dtype=np.float64)[cand], 0.0, 1.0)
            rng = ctx.substream(self.params.stream, "generation", key, round(ctx.t))
            base = int(rng.integers(0, 2**63, dtype=np.int64))
            hit = cand[node_uniforms(base, cand) < prob]
            known[hit, k] = True
            since[hit, k] = ctx.t
            if make is not None and make_since is not None and self.kind(key) == "artefact":
                make[hit, k] = True
                make_since[hit, k] = ctx.t
            if len(hit):
                out[key] = len(hit)
        return out

    def _make_spread(
        self,
        ctx: SystemContext,
        shares: Any,
        known: NDArray[np.bool_],
        since: NDArray[np.float64],
        make: NDArray[np.bool_],
        make_since: NDArray[np.float64],
        holders: NDArray[np.bool_] | None,
    ) -> dict[str, int]:
        """R2 (``docs/p7-swidA.md``): can-make spreads with the year's migration flows from
        the nodes that can make a key and farm (``s_min``), with probability
        ``1 - exp(-I/I_0)`` (substream ``(stream, "make", key, t)``); a new maker can use
        the key too. The nodes newly makeable per key."""
        p = self.params
        if shares is None or not p.migration or MIGRATION_FLOWS not in ctx.state:
            return {}
        keys = p.keys
        n = known.shape[0]
        carry = carrier_shares(shares, self.table, keys, p.carriers)
        art = np.array([self.kind(k) == "artefact" for k in keys], dtype=bool)
        carrying = make & (carry >= param(p.share_min)) & art[None, :]
        if not carrying.any():
            return {}
        inflow = spread_inflow([ctx.state[MIGRATION_FLOWS]], carrying, n)
        i_min, i_0 = param(p.inflow_min), param(p.inflow_scale)
        out: dict[str, int] = {}
        for k, key in enumerate(keys):
            if not art[k]:
                continue
            ok = (~make[:, k]) & (inflow[:, k] >= i_min) & (inflow[:, k] > 0)
            if holders is not None:
                ok &= holders
            cand = np.flatnonzero(ok)
            if not len(cand):
                continue
            prob = -np.expm1(-inflow[cand, k] / i_0)
            rng = ctx.substream(p.stream, "make", key, round(ctx.t))
            base = int(rng.integers(0, 2**63, dtype=np.int64))
            hit = cand[node_uniforms(base, cand) < prob]
            make[hit, k] = True
            make_since[hit, k] = ctx.t
            fresh = hit[~known[hit, k]]
            known[fresh, k] = True
            since[fresh, k] = ctx.t
            if len(fresh):
                out[key] = len(fresh)
        return out

    def _near_maker(
        self,
        ctx: SystemContext,
        known: NDArray[np.bool_],
        since: NDArray[np.float64],
        make: NDArray[np.bool_],
    ) -> dict[str, int]:
        """R1 (``docs/p7-swidA.md``): can-use only within :attr:`KnowledgeParams.
        use_radius_km` of a maker (great circle on a sphere mesh, straight on a plane);
        the nodes that lost can-use per key."""
        from scipy.spatial import cKDTree

        mesh = ctx.mesh
        pts = np.asarray(mesh.nodes, dtype=np.float64)
        d_m = float(self.params.use_radius_km) * 1e3  # type: ignore[arg-type]
        if pts.shape[1] == 3:  # unit vectors: the chord of the arc
            radius = float(getattr(mesh, "radius", 6_371_000.0))
            lim = 2.0 * np.sin(min(d_m / (2.0 * radius), np.pi / 2))
        else:
            lim = d_m
        out: dict[str, int] = {}
        for k, key in enumerate(self.params.keys):
            if self.kind(key) != "artefact":
                continue
            users = np.flatnonzero(known[:, k] & ~make[:, k])
            if not len(users):
                continue
            makers = np.flatnonzero(make[:, k])
            if len(makers):
                dist, _ = cKDTree(pts[makers]).query(pts[users], k=1)
                far = users[dist > lim * (1.0 + 1e-12)]
            else:
                far = users
            if len(far):
                known[far, k] = False
                since[far, k] = np.nan
                out[key] = len(far)
        return out

    def _before(self, ctx: SystemContext, prev: KnownKeys, shares: Any) -> None:
        """A hook before the spread (the crop knowledge's P7-Z4)."""

    def _record_gain(
        self, ctx: SystemContext, key: str, new: int, from_centre: int, known: int,
        make: int | None,
    ) -> None:  # fmt: skip
        row: dict[str, Any] = {
            self.key_column: key,
            "new": float(new),
            "from_centre": float(from_centre),
            "known": float(known),
        }
        if make is not None:
            row["make"] = float(make)
        ctx.record(self.table_name, **row)

    def _record_loss(self, ctx: SystemContext, key: str, lost: int, known: int) -> None:
        ctx.record(self.table_name, **{self.key_column: key, "lost": float(lost),
                                       "known": float(known)})  # fmt: skip

    def initialize(self, ctx: SystemContext) -> Mapping[str, Any]:
        self._validate()
        self._nodes = {}
        n = int(ctx.mesh.n_nodes)
        keys = self.params.keys
        known = np.zeros((n, len(keys)), dtype=bool)
        since = np.full((n, len(keys)), np.nan)
        make = np.zeros((n, len(keys)), dtype=bool) if self.has_make else None
        make_since = np.full((n, len(keys)), np.nan) if self.has_make else None
        self._switch_on(ctx, known, since, make, make_since)
        return {self.output: KnownKeys(keys, known, since, make, make_since)}

    def run(self, ctx: SystemContext) -> Mapping[str, Any]:
        p = self.params
        prev: KnownKeys = ctx.state[self.output]
        keys = p.keys
        if prev.keys != keys:
            raise ValueError(f"{self.output} has keys {prev.keys}, the system {keys}")
        n = prev.known.shape[0]
        known = prev.known.copy()
        since = prev.since.copy()
        make = None if prev.make is None else prev.make.copy()
        make_since = None if prev.make_since is None else prev.make_since.copy()
        # this year's labour (production ran before the movers), not ``labour_shares``,
        # which already holds next year's
        shares = (
            realised_shares(ctx.state[LIVELIHOODS], self.table)
            if LIVELIHOODS in ctx.state
            else None
        )
        self._before(ctx, prev, shares)
        # the holder loss: the nodes with holders (``None``: off); a node without them
        # neither learns, nor is switched on, and loses what it knew (module docstring)
        holders = (
            ~holder_loss(np.asarray(ctx.state[POPULATION]), float(param(p.holder_min)))
            if p.holder_min is not None
            else None
        )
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
                    ok = (~known[:, k]) & (inflow[:, k] >= i_min) & (inflow[:, k] > 0)
                    if holders is not None:
                        ok &= holders
                    cand = np.flatnonzero(ok)
                    if not len(cand):
                        continue
                    prob = -np.expm1(-inflow[cand, k] / i_0)
                    rng = ctx.substream(p.stream, key, round(ctx.t))
                    base = int(rng.integers(0, 2**63, dtype=np.int64))
                    hit = cand[node_uniforms(base, cand) < prob]
                    known[hit, k] = True
                    since[hit, k] = ctx.t
                    if len(hit):
                        spread[key] = spread.get(key, 0) + len(hit)
        if p.hazards:
            gen = self._hazard(ctx, prev, known, since, make, make_since, holders)
            for key, got in gen.items():
                spread[key] = spread.get(key, 0) + got
        if p.make_spread == "migration" and make is not None and make_since is not None:
            made = self._make_spread(ctx, shares, known, since, make, make_since, holders)
            for key, got in made.items():
                spread[key] = spread.get(key, 0) + got
        centre = self._switch_on(ctx, known, since, make, make_since, holders)
        lost: dict[str, int] = {}
        if p.use_radius_km is not None and make is not None:  # R1 (docs/p7-swidA.md)
            for key, c in self._near_maker(ctx, known, since, make).items():
                lost[key] = lost.get(key, 0) + c
        if holders is not None:
            gone = ~holders
            if gone.any():
                for k, key in enumerate(keys):
                    c = int(known[gone, k].sum())
                    if c:
                        lost[key] = lost.get(key, 0) + c
                known[gone] = False
                since[gone] = np.nan
                if make is not None and make_since is not None:
                    make[gone] = False
                    make_since[gone] = np.nan
        for k, key in enumerate(keys):
            got = spread.get(key, 0) + centre.get(key, 0)
            if got:
                self._record_gain(
                    ctx, key, got, centre.get(key, 0), int(known[:, k].sum()),
                    None if make is None or self.kind(key) != "artefact"
                    else int(make[:, k].sum()),
                )  # fmt: skip
            if lost.get(key):
                self._record_loss(ctx, key, lost[key], int(known[:, k].sum()))
        return {self.output: KnownKeys(keys, known, since, make, make_since)}


def tool_knowledge_params(holder_min: Param | None = None, **kw: Any) -> KnowledgeParams:
    """The tool knowledge (``docs/p7-know.md`` §2): the metal keys
    (:data:`~eranshahr.data.metallurgy.METAL_KEYS`) as artefacts at their centres
    (:data:`~eranshahr.data.metallurgy.METAL_CENTRES`), carried by the nodes that can use
    them and farm (:func:`clearing_crops` of the global table), on their own substreams
    (``"p7.tool"``); the spread's numbers are the crop knowledge's."""
    from eranshahr.data.metallurgy import METAL_CENTRES, METAL_KEYS
    from eranshahr.systems.livelihoods_world import WORLD_LIVELIHOODS

    clearing = clearing_crops(WORLD_LIVELIHOODS)
    base: dict[str, Any] = {
        "centres": METAL_CENTRES,
        "keys": METAL_KEYS,
        "kinds": {k: "artefact" for k in METAL_KEYS},
        "carriers": {k: clearing for k in METAL_KEYS},
        "stream": "p7.tool",
        "holder_min": holder_min,
    }
    return KnowledgeParams(**{**base, **kw})
