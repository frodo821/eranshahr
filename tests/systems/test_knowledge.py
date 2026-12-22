"""The general knowledge layer (``docs/p7-know.md``): artefact keys (can use / can make),
the holder loss, the hazard slot, the metal centres, and that the crop knowledge is
unchanged with the new options off."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pytest
from systems_support import make_world, run

from eranshahr.data.domestication import BP_ZERO, centre_nodes
from eranshahr.data.metallurgy import METAL_CENTRES, METAL_KEYS, MetalCentre
from eranshahr.engine import System
from eranshahr.engine.system import SystemContext
from eranshahr.mesh.spec import rectangle_mesh
from eranshahr.systems import CropKnowledge, CropKnowledgeParams
from eranshahr.systems.common import (
    KNOWN_CROPS,
    LABOUR_SHARES,
    LIVELIHOODS,
    POPULATION,
)
from eranshahr.systems.knowledge import (
    KNOWN_TOOLS,
    HazardGeneration,
    Knowledge,
    KnowledgeParams,
    KnownKeys,
    clearing_crops,
    holder_loss,
    tool_knowledge_params,
)
from eranshahr.systems.livelihoods_world import WORLD_LIVELIHOODS
from eranshahr.systems.movement import (
    EXCHANGE_FLOWS,
    MIGRATION_FLOWS,
    ExchangeFlows,
    Flows,
)

H = 100_000.0
NAMES = [lv.name for lv in WORLD_LIVELIHOODS]


def strip(nx: int = 4, ny: int = 1) -> Any:
    return rectangle_mesh((0.0, 0.0, nx * H, ny * H), nx, ny)


def metal(x1: float, year: float = -10.0, key: str = "iron") -> MetalCentre:
    """A test centre over the nodes with ``x <= x1`` (planar mesh coordinates)."""
    bp = BP_ZERO - year
    return MetalCentre(
        key, "test", ((-1.0, -1e9), (x1, -1e9), (x1, 1e9), (-1.0, 1e9)), "test", bp,
        (bp, bp), None, ("test",), "要確認",
    )  # fmt: skip


def crop_centre(x1: float, year: float = -10.0) -> Any:
    from eranshahr.data.domestication import DomesticationCentre

    bp = BP_ZERO - year
    return DomesticationCentre(
        "winter_cereals", "test", ((-1.0, -1e9), (x1, -1e9), (x1, 1e9), (-1.0, 1e9)),
        "test", bp, (bp, bp), None, ("test",), "要確認",
    )  # fmt: skip


def _livelihoods(shares: np.ndarray, farm: float = 100.0) -> Any:
    from eranshahr.systems.production import Livelihoods

    n, k = shares.shape
    z = np.zeros((k, n))
    zn = np.zeros(n)
    return Livelihoods(tuple(NAMES), z, z, np.zeros(k), shares.T * farm, z, zn, zn, zn, zn,
                       zn, zn)  # fmt: skip


class World(System):
    """Fixed labour (``now``, every node), fixed migration flows and a population that
    follows ``pop(t)`` ``(N,)``."""

    def __init__(self, flows: Flows, n: int, now: str = "rain", pop: Any = None) -> None:
        self.name = "movers"
        self.outputs = (LABOUR_SHARES, LIVELIHOODS, EXCHANGE_FLOWS, MIGRATION_FLOWS, POPULATION)
        self.before = ("crop_knowledge", "tool_knowledge")
        self.flows = flows
        s = np.zeros((n, len(NAMES)))
        s[:, NAMES.index(now)] = 1.0
        self.shares = s
        self.pop = pop or (lambda t: np.full(n, 100.0))

    def initialize(self, ctx: SystemContext) -> Mapping[str, Any]:
        return {POPULATION: self.pop(ctx.t)}

    def run(self, ctx: SystemContext) -> Mapping[str, Any]:
        none = np.zeros(0, np.intp)
        return {
            LABOUR_SHARES: self.shares,
            LIVELIHOODS: _livelihoods(self.shares),
            EXCHANGE_FLOWS: ExchangeFlows(none, none, np.zeros(0), np.zeros(len(self.shares))),
            MIGRATION_FLOWS: self.flows,
            POPULATION: self.pop(ctx.t),
        }


def _nodes(mesh: Any) -> tuple[int, int, int]:
    x = np.asarray(mesh.nodes)[:, 0]
    return (int(np.flatnonzero(x == 0)[0]), int(np.flatnonzero(x == H)[0]),
            int(np.flatnonzero(x == 4 * H)[0]))  # fmt: skip


def _tools(flows: Flows, years: int = 5, now: str = "rain", pop: Any = None, **kw: Any
           ) -> tuple[KnownKeys, Any]:  # fmt: skip
    mesh = strip()
    params = tool_knowledge_params(centres=(metal(0.5 * H),), **kw)
    systems = [World(flows, mesh.n_nodes, now, pop), Knowledge(params)]
    sim = run(make_world(mesh), systems, {}, years=float(years))
    return sim.state[KNOWN_TOOLS].value, sim


# -- the metal table ---------------------------------------------------------------------


def test_metal_table_keys_dates_and_sources() -> None:
    assert METAL_KEYS == ("copper", "bronze", "iron")
    assert METAL_CENTRES, "no metal centres"
    for c in METAL_CENTRES:
        assert c.key in METAL_KEYS
        assert c.tools_range[0] >= c.tools >= c.tools_range[1]
        assert c.year < 0.0 + 1e-9, f"{c.name}: after the P7 window"
        assert c.sources
        assert all(s for s in c.sources)
        assert c.status in ("確認済み", "要確認")
        if c.first is not None:
            assert c.first >= c.tools
    with pytest.raises(ValueError, match="unknown metal key"):
        metal(1.0, key="gold")


def test_clearing_crops_are_the_cultivated_livelihoods() -> None:
    crops = clearing_crops(WORLD_LIVELIHOODS)
    assert "livestock" not in crops
    assert {"winter_cereals", "rice", "millet", "roots", "maize", "potato"} <= set(crops)


# -- artefacts: can use, can make --------------------------------------------------------


def test_artefact_make_at_the_centre_use_spreads() -> None:
    mesh = strip()
    src, near, far = _nodes(mesh)
    f = Flows(np.array([src]), np.array([far]), np.array([1000.0]))
    kt, sim = _tools(f)
    k = kt.index("iron")
    assert kt.make is not None
    assert kt.known[far, k]
    assert not kt.make[far, k]
    assert kt.make[src, k]
    assert kt.known[src, k]
    assert np.array_equal(np.flatnonzero(kt.make[:, k]), centre_nodes(metal(0.5 * H), mesh))
    assert not kt.known[near, k]
    rows = sim.recorder.rows("tool_knowledge")
    assert any(r["key"] == "iron" and r["new"] > 0 for r in rows)
    # can-make never spreads in this stage
    with pytest.raises(ValueError, match="make_spread"):
        _tools(f, make_spread="persons")


def test_tools_are_carried_by_farmers_not_herders() -> None:
    mesh = strip()
    src, _near, far = _nodes(mesh)
    f = Flows(np.array([src]), np.array([far]), np.array([1000.0]))
    kt, _ = _tools(f, now="pastoral")
    assert not kt.known[far, kt.index("iron")]
    kt, _ = _tools(f, now="roots")
    assert kt.known[far, kt.index("iron")]


# -- the holder loss ---------------------------------------------------------------------


def test_holder_loss_needs_holders_and_reoccupied_nodes_relearn() -> None:
    mesh = strip()
    src, _near, far = _nodes(mesh)
    f = Flows(np.array([src]), np.array([far]), np.array([1000.0]))

    def pop(t: float) -> np.ndarray:  # the far node empties in years 3-5, then refills
        p = np.full(mesh.n_nodes, 100.0)
        if 3.0 <= t < 6.0:
            p[far] = 0.5
        return p

    # off: the emptied node keeps its knowledge (the ghost of docs/p7-know.md §1)
    kt, _ = _tools(Flows.empty(), years=8, pop=pop)
    assert not kt.known[far].any()
    kt, _ = _tools(f, years=8, pop=pop)
    assert kt.known[far, kt.index("iron")]
    # on: lost while below h_min, learned again only by new flows
    flows_until = Flows(np.array([src]), np.array([far]), np.array([1000.0]))
    kt, sim = _tools(flows_until, years=4, pop=pop, holder_min=1.0)
    assert not kt.known[far].any()
    assert np.isnan(kt.since[far]).all()
    rows = [r for r in sim.recorder.rows("tool_knowledge") if r.get("lost")]
    assert rows
    assert rows[0]["key"] == "iron"

    # a centre node without holders does not hold its key, and gets it back when refilled
    def empty_centre(t: float) -> np.ndarray:
        p = np.full(mesh.n_nodes, 100.0)
        if t < 3.0:
            p[src] = 0.0
        return p

    kt, _ = _tools(Flows.empty(), years=2, pop=empty_centre, holder_min=1.0)
    assert kt.make is not None
    assert not kt.known[src].any()
    assert not kt.make[src].any()
    kt, _ = _tools(Flows.empty(), years=5, pop=empty_centre, holder_min=1.0)
    assert kt.make is not None
    assert kt.known[src, kt.index("iron")]
    assert kt.make[src, kt.index("iron")]


def test_holder_loss_function() -> None:
    gone = holder_loss(np.array([0.0, 0.99, 1.0, 5.0]), 1.0)
    assert gone.tolist() == [True, True, False, False]


def test_crop_holder_loss_table() -> None:
    mesh = strip()
    src, _near, far = _nodes(mesh)
    f = Flows(np.array([src]), np.array([far]), np.array([1000.0]))

    def pop(t: float) -> np.ndarray:
        p = np.full(mesh.n_nodes, 100.0)
        if t >= 3.0:
            p[far] = 0.0
        return p

    systems = [World(f, mesh.n_nodes, "rain", pop),
               CropKnowledge(CropKnowledgeParams(centres=(crop_centre(0.5 * H),),
                                                 holder_min=1.0))]  # fmt: skip
    sim = run(make_world(mesh), systems, {}, years=5.0)
    kc = sim.state[KNOWN_CROPS].value
    assert not kc.known[far].any()
    lost = sim.recorder.rows("crop_knowledge_loss")
    assert lost
    assert lost[0]["crop"] == "winter_cereals"
    # off: no loss table and no population read
    ck = CropKnowledge(CropKnowledgeParams(centres=(crop_centre(0.5 * H),)))
    assert POPULATION not in ck.optional


# -- the crop knowledge with the new options off ------------------------------------------


def test_a_tool_instance_changes_no_crop_draw() -> None:
    """The tool knowledge draws on its own substreams: the crop knowledge is the same
    with and without it (and without the holder loss: the defaults)."""
    mesh = strip(6, 1)
    x = np.asarray(mesh.nodes)[:, 0]
    src = int(np.flatnonzero(x == 0)[0])
    dst = np.flatnonzero(x > 0)
    f = Flows(np.full(len(dst), src), dst, np.full(len(dst), 3.0))

    def go(tools: bool) -> KnownKeys:
        systems: list[System] = [
            World(f, mesh.n_nodes),
            CropKnowledge(CropKnowledgeParams(centres=(crop_centre(0.5 * H),))),
        ]
        if tools:
            systems.append(Knowledge(tool_knowledge_params(centres=(metal(0.5 * H),)),
                                     after=("crop_knowledge",)))  # fmt: skip
        out: KnownKeys = run(make_world(mesh), systems, {}, years=30.0).state[KNOWN_CROPS].value
        return out

    a, b = go(False), go(True)
    assert np.array_equal(a.known, b.known)
    assert np.array_equal(a.since, b.since, equal_nan=True)
    assert a.make is None


def test_crop_defaults_are_off() -> None:
    p = CropKnowledgeParams()
    assert p.holder_min is None
    assert not p.hazards
    assert not p.kinds
    assert p.stream == "p7.crop"
    assert p.make_spread == "off"


# -- the hazard slot ---------------------------------------------------------------------


def test_hazard_slot_generates_where_the_precondition_holds() -> None:
    mesh = strip()
    n = mesh.n_nodes
    x = np.asarray(mesh.nodes)[:, 0]
    gate = x >= 2 * H
    gen = HazardGeneration(lambda ctx, s: gate, lambda ctx, s: np.ones(n), "test")
    params = KnowledgeParams(keys=("iron",), kinds={"iron": "artefact"},
                             hazards={"iron": gen})  # fmt: skip
    sim = run(make_world(mesh), [World(Flows.empty(), n), Knowledge(params)], {}, years=2.0)
    kt = sim.state[KNOWN_TOOLS].value
    assert np.array_equal(kt.known[:, 0], gate)
    assert kt.make is not None
    assert np.array_equal(kt.make[:, 0], gate)
    with pytest.raises(ValueError, match="hazard of"):
        Knowledge(KnowledgeParams(keys=("iron",), hazards={"copper": gen})).initialize(
            None  # type: ignore[arg-type]
        )
