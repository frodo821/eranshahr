"""``docs/p7-alloc.md`` §4: the entry judgements batched on one mesh (``EntryParams.batch``)
give the same decisions and the same next state as judged one by one, bit for bit, for
settlements of different climates, elevations, land and sizes side by side (the cold one with
summer-only pastures, the transhumance ranges; neighbours at other elevations, the runoff
routing and the slopes), and the per-group substeps of the labour transition
(``ProductionParams.transition_groups``) change nothing when every node is its own group's."""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import p7_ret as ret  # noqa: E402
from eranshahr.engine import Simulation  # noqa: E402
from eranshahr.layers import LayerSet  # noqa: E402
from eranshahr.mesh.spec import rectangle_mesh  # noqa: E402
from eranshahr.state.world import World  # noqa: E402
from eranshahr.systems import ProductionSystem  # noqa: E402
from eranshahr.systems.clearing import LAND_SPLIT, BudgetParams  # noqa: E402
from eranshahr.systems.common import LABOUR_SHARES, POPULATION  # noqa: E402
from eranshahr.systems.entry import EntryParams, NodalLayer  # noqa: E402
from eranshahr.systems.production import labour_transition  # noqa: E402

# node: temperature (°C), precipitation (mm), elevation (m), land fraction, open share,
# farm persons (a rectangle mesh of 3 x 1 cells: nodes 0-3 the bottom row, 4-7 the top)
SITES = (
    (18.0, 550.0, 200.0, 0.9, 1.0, 100.0),  # Near-East open land
    (25.0, 2000.0, 50.0, 1.0, 0.0, 300.0),  # hot and wet (roots)
    (3.0, 700.0, 2500.0, 0.8, 0.0, 100.0),  # cold, high (summer-only pastures)
    (22.0, 150.0, 400.0, 1.0, 0.5, 40.0),  # arid
    (10.0, 800.0, 100.0, 0.6, 0.0, 2000.0),  # temperate, many settlements
    (27.0, 900.0, 800.0, 1.0, 0.2, 150.0),  # hot savanna
    (26.0, 1800.0, 10.0, 0.4, 0.0, 500.0),  # monsoon lowland (rice), part sea
    (6.0, 450.0, 1500.0, 0.7, 0.3, 80.0),  # cool upland
)
KEYS = ("winter_cereals", "rice", "millet", "roots", "maize", "livestock")


def world() -> World:
    mesh = rectangle_mesh((0.0, 0.0, 3 * ret.H, ret.H), 3, 1)
    cols = {"temperature": 0, "precipitation": 1, "elevation": 2, "land_fraction": 3,
            "swida_open_share": 4}  # fmt: skip
    layers = [NodalLayer(k, np.array([s[i] for s in SITES])) for k, i in cols.items()]
    layers += [NodalLayer(k, np.zeros(len(SITES)))
               for k in ("cropland_fraction", "irrigated_fraction")]  # fmt: skip
    return World(mesh, LayerSet.of(*layers), {}, ())


def params(batch: bool, horizon: int, blocks: int = 512, land: str = "disc",
           herds: bool = False) -> Any:  # fmt: skip
    bud = BudgetParams(land_share=ret.LAND_SHARE, initial=(0.1, 0.1),
                       clearing=ret._clearing(True), herd_entry=herds,
                       entry=EntryParams(horizon=horizon, batch=batch,
                                         batch_blocks=blocks, land=land))  # fmt: skip
    return ret.production_params(bud)


def start() -> dict[str, Any]:
    """A year without crop knowledge from the equal-marginal-product start: every node's crop
    shares are 0 (the entry's candidates)."""
    w = world()
    p = params(False, 1)
    farm = np.array([s[5] for s in SITES])
    sigma = 0.1
    st = ret.ne_settlement(True).virgin(np.zeros(len(ret.NAMES)), (0.1, 0.1))
    n = w.mesh.n_nodes
    st = {k: (np.repeat(v[:1], n, axis=0) if isinstance(v, np.ndarray) else v)
          for k, v in st.items() if k != LABOUR_SHARES}  # fmt: skip
    st[POPULATION] = farm / (1.0 - sigma)
    sim = Simulation(w, [ret.FixedKnowledge(("livestock",)), ret.FixedTools(False),
                         ProductionSystem(dataclasses.replace(p, cropland=dataclasses.replace(
                             p.cropland, intensity=dataclasses.replace(
                                 p.cropland.intensity, budget=None))))],
                     t0=-7000.0, t1=-6999.0, seed=0, initial=st)  # fmt: skip
    sim.run()
    out = {k: (v.value.copy() if isinstance(v.value, np.ndarray) else v.value)
           for k, v in sim.state.items()}  # fmt: skip
    out[LAND_SPLIT] = np.tile(np.array([0.1, 0.1]), (n, 1))
    return out


def entry_year(batch: bool, st: dict[str, Any], horizon: int, blocks: int = 512,
               land: str = "disc", herds: bool = False) -> tuple[Any, Any]:  # fmt: skip
    prod = ProductionSystem(params(batch, horizon, blocks, land, herds))
    sim = Simulation(world(), [ret.FixedKnowledge(KEYS), ret.FixedTools(False), prod],
                     t0=-6999.0, t1=-6998.0, seed=0, initial=dict(st))  # fmt: skip
    sim.run()
    return prod, sim.state


def same(a: Any, b: Any) -> bool:
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return bool(np.array_equal(np.asarray(a), np.asarray(b), equal_nan=True))
    if dataclasses.is_dataclass(a) and not isinstance(a, type):
        return type(a) is type(b) and all(
            same(getattr(a, f.name), getattr(b, f.name)) for f in dataclasses.fields(a)
        )
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, float) and isinstance(b, float) and np.isnan(a) and np.isnan(b):
        return True
    return bool(a == b)


@pytest.fixture(scope="module")
def start_state() -> dict[str, Any]:
    st = start()
    crops = ret.CROP_ROW
    assert np.all(np.asarray(st[LABOUR_SHARES])[:, crops].sum(axis=1) == 0)
    return st


def test_batched_judgements_are_bit_identical(start_state: dict[str, Any]) -> None:
    one, s_one = entry_year(False, start_state, 29)
    many, s_many = entry_year(True, start_state, 29)
    assert len(one.entry_record) >= 6  # most sites are judged (they know a crop that grows)
    assert one.entry_record.keys() == many.entry_record.keys()
    for node, res in one.entry_record.items():
        assert same(res, many.entry_record[node]), node
    assert {r["crop"] is not None for r in one.entry_record.values()} == {True, False}
    assert s_one.keys() == s_many.keys()
    for key in s_one:
        assert same(s_one[key].value, s_many[key].value), key


def test_batch_chunks_change_nothing(start_state: dict[str, Any]) -> None:
    """Chunks of at most 7 paths (several meshes, one node's paths never split; a node with
    more paths than that alone on its mesh) give the same as one mesh."""
    whole, s_whole = entry_year(True, start_state, 5)
    parts, s_parts = entry_year(True, start_state, 5, blocks=7)
    for node, res in whole.entry_record.items():
        assert same(res, parts.entry_record[node]), node
    for key in s_whole:
        assert same(s_whole[key].value, s_parts[key].value), key


def test_transition_groups_of_one_node_each_change_nothing() -> None:
    """Every node in its own group: each takes the substeps it needs alone, which is what one
    node alone gets; the default (one group) can differ only where stiff nodes share a count."""
    rng = np.random.default_rng(3)
    k, n = 4, 9
    lam = rng.uniform(0.0, 5.0, (k, n)) * 1e5
    ref = rng.uniform(1.0, 50.0, (k, n))
    lam[:, :3] *= 1e3  # stiff
    alpha = np.array([0.5, 0.7, 0.7, 0.3])
    h = rng.uniform(10.0, 500.0, n)
    s0 = rng.dirichlet(np.ones(k), n).T
    rates = np.full(k, 0.2)
    alone = np.column_stack([
        labour_transition(s0[:, [i]], lam[:, [i]], ref[:, [i]], alpha, h[[i]], rates, 0.001,
                          1.0)[0][:, 0] for i in range(n)])  # fmt: skip
    grouped, _ = labour_transition(s0, lam, ref, alpha, h, rates, 0.001, 1.0,
                                   groups=np.arange(n))  # fmt: skip
    assert np.array_equal(grouped, alone)
    default, _ = labour_transition(s0, lam, ref, alpha, h, rates, 0.001, 1.0)
    same_groups, _ = labour_transition(s0, lam, ref, alpha, h, rates, 0.001, 1.0,
                                       groups=np.zeros(n, dtype=np.intp))  # fmt: skip
    assert np.array_equal(default, same_groups)


def test_entry_batch_is_off_by_default() -> None:
    from eranshahr.systems.production import ProductionParams

    assert EntryParams().batch is False
    assert ProductionParams().transition_groups is False


# -- docs/p7-rep.md: R2 (the node's land per settlement) and R3 (the herds' entry) ----------


@pytest.mark.parametrize(("land", "herds"), [("node", False), ("node", True), ("disc", True)])
def test_batched_judgements_are_bit_identical_with_r2_r3(
    start_state: dict[str, Any], land: str, herds: bool
) -> None:
    """R2 (scaled settlement masses) and R3 (herd candidates) batched give the same as judged
    one by one, bit for bit (the herd decisions too)."""
    from eranshahr.systems.entry import herd_rows
    from eranshahr.systems.livelihoods_world import WORLD_LIVELIHOODS

    st = dict(start_state)
    if herds:  # the herds idle too (the start had them): herd candidates
        sh = np.array(st[LABOUR_SHARES], dtype=np.float64)
        hr = herd_rows(WORLD_LIVELIHOODS)
        assert sh.shape[1] == len(hr)
        assert np.any(sh[:, hr] > 0)
        sh[:, hr] = 0.0
        st[LABOUR_SHARES] = sh / sh.sum(axis=1, keepdims=True)
    one, s_one = entry_year(False, st, 5, land=land, herds=herds)
    many, s_many = entry_year(True, st, 5, land=land, herds=herds)
    assert one.entry_record.keys() == many.entry_record.keys()
    for node, res in one.entry_record.items():
        assert same(res, many.entry_record[node]), node
    assert one.entry_herd_record.keys() == many.entry_herd_record.keys()
    for node, res in one.entry_herd_record.items():
        assert same(res, many.entry_herd_record[node]), node
    if herds:
        assert one.entry_herd_record  # the sites know livestock: some are judged
        rows = set(np.flatnonzero(herd_rows(one.table)).tolist())
        assert all(set(r["G"]) <= rows for r in one.entry_herd_record.values())
        assert all(r["q"] is None for r in one.entry_herd_record.values())
    for key in s_one:
        assert same(s_one[key].value, s_many[key].value), key


def test_r2_settlement_land_is_the_node_land_per_settlement(start_state: dict[str, Any]) -> None:
    """R2: node 0 of the settlement has the node's land per settlement ``L/max(N_f/m, 1)``
    (not capped at the disc); the default keeps ``min(π d², L/max(N_f/m, 1))``."""
    from eranshahr.systems.entry import representative

    w = world()
    sim = Simulation(w, [ret.FixedKnowledge(KEYS), ret.FixedTools(False),
                         ProductionSystem(params(False, 1, land="node"))],
                     t0=-6999.0, t1=-6998.0, seed=0, initial=dict(start_state))  # fmt: skip
    ctxs: list[Any] = []
    orig = ProductionSystem._entry

    def spy(self: Any, ctx: Any, *a: Any) -> Any:
        ctxs.append((self, ctx, a))
        return orig(self, ctx, *a)

    ProductionSystem._entry = spy  # type: ignore[method-assign,assignment]
    try:
        sim.run()
    finally:
        ProductionSystem._entry = orig  # type: ignore[method-assign]
    system, ctx, (_, _, _, farm, arable) = ctxs[0]
    lf = np.asarray(ctx.values("land_fraction"))
    mass = np.asarray(ctx.mass)
    ip = system.params.cropland.intensity
    m = float(ip.infield.settlement)
    disc = np.pi * float(ip.infield.territory_km) ** 2
    seen = set()
    probe = rectangle_mesh((0.0, 0.0, 2e5, 1e5), 2, 1)
    probe_mass = World(probe, LayerSet.of(NodalLayer("land_fraction", np.ones(6))), {}, ()).mass
    for node in range(len(farm)):
        if farm[node] <= 0:
            continue
        want = lf[node] * mass[node] / 1e6 / max(farm[node] / m, 1.0)
        rep, _ = representative(system, ctx, node, float(farm[node]), float(arable[node]))
        lf_rep = rep.world.layers["land_fraction"].values(0.0, rep.world.mesh.sample_points)
        got = float(np.asarray(lf_rep)[0] * np.asarray(rep.world.mass)[0] / 1e6)
        assert got == pytest.approx(want, rel=1e-12)
        assert rep.land_km2 == pytest.approx(want, rel=1e-12)
        seen.add((want > disc, want * 1e6 > float(np.asarray(probe_mass)[0])))
        disc_sys = ProductionSystem(params(False, 1, land="disc"))
        rep0, _ = representative(disc_sys, ctx, node, float(farm[node]), float(arable[node]))
        assert rep0.land_km2 == pytest.approx(min(disc, want), rel=1e-12)
    # sites beyond the disc, and beyond the settlement node's mass (its masses scaled)
    assert (True, True) in seen
    assert (False, False) in seen


def test_r3_idle_herds_do_not_start_without_the_judgement() -> None:
    """R3: ``entry_weights`` ``None`` is the default; a livelihood with weight 0 and share 0
    stays at 0 (no ``ε m_k``), the shares still sum to 1."""
    rng = np.random.default_rng(5)
    k, n = 4, 6
    lam = rng.uniform(1.0, 5.0, (k, n)) * 1e5
    ref = rng.uniform(1.0, 50.0, (k, n))
    alpha = np.array([0.5, 0.7, 0.7, 0.3])
    h = rng.uniform(10.0, 500.0, n)
    s0 = rng.dirichlet(np.ones(k), n).T
    s0[2] = 0.0
    s0 /= s0.sum(axis=0)
    rates = np.full(k, 0.2)
    a, _ = labour_transition(s0, lam, ref, alpha, h, rates, 0.001, 1.0)
    b, _ = labour_transition(s0, lam, ref, alpha, h, rates, 0.001, 1.0, entry_weights=ref)
    assert np.array_equal(a, b)
    assert np.all(a[2] > 0)  # the default: ε m_k starts it
    w = ref.copy()
    w[2] = 0.0
    c, _ = labour_transition(s0, lam, ref, alpha, h, rates, 0.001, 1.0, entry_weights=w)
    assert np.all(c[2] == 0.0)
    assert np.allclose(c.sum(axis=0), 1.0)


def test_r2_r3_are_off_by_default() -> None:
    from eranshahr.systems.clearing import ClearingParams

    assert EntryParams().land == "disc"
    assert BudgetParams().herd_entry is False
    assert ClearingParams().open_required is False
    with pytest.raises(ValueError, match="land"):
        EntryParams(land="settlement")
    with pytest.raises(ValueError, match="open_layer"):
        ClearingParams(open_required=True)
