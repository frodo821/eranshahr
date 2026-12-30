"""The entry of the crops from zero labour (``docs/p7-entry.md`` §2.1, candidate A, adopted
provisionally by the owner on 2026-12-26; off by default: ``BudgetParams.entry`` is ``None``).

With the person-day budget (``docs/p7-ret.md``) a node whose crop enterprise has no days
plants nothing, so the crops have no land potential, the entry term ``ε (m_k - s_k)`` of the
labour transition has ``m_k = 0`` and the replicator keeps the crops at 0. Entry is decided
instead by comparing two paths of a **representative settlement** of the node (``m`` farm
persons on its territory ``min(π d², L/M)``, the node's layer values, knowledge and tools,
the node's crop state) over ``T`` years:

- staying out: the model's labour transition from the node's allocation (the baseline);
- the joint entry: the baseline's allocation every year plus ``Δ = D`` person-days (one
  person's year) moved from the other livelihoods (in proportion to their days) into the
  clearing, the upkeep and crop ``i``'s cultivation in the proportions ``(q_c, q_m, q_u)``
  (``"third"``: 1/3 each; ``"s_land"``: ``s/2, s/2, 1 - s`` with ``s = s_land,i``).

``G = (Q_T(entry) - Q_T(out)) / Δ`` (kg per person-day), ``Q_T = Σ_{k<T} β^k Y_k`` with ``Y``
the settlement's average-year net output of every livelihood and the terminal value 0. Per
crop the proportions with the larger ``Q_T`` (at ``β = 1``) are taken; rule ``"A"``: entry if
``G > 0`` at every ``β``, no entry if ``G <= 0`` at every ``β``, undecided (no entry)
otherwise; rule ``"B"``: entry if ``G > 0`` at ``β = 1``. Of the crops with entry, the one with
the largest ``G`` (``β = 1``) enters: its share becomes ``δ = 1/m`` (one person's year per
settlement), the other livelihoods give it up in proportion to their shares, and the land
split becomes its ``(q_c, q_m)``; from then on the labour transition as before.

A node is judged when its crop enterprise is 0, it knows a crop with a land potential, it has
farm persons and arable land, and in that year its crop knowledge or tools changed or it is
the system's first run with entry (:func:`triggered`; ``EntryParams.trigger="knowledge"``, the
owner's decision of 2026-12-27, ``docs/p7-trig.md``); ``trigger="land"`` also judges every
candidate in a year the land potentials were recomputed (``docs/p7-entry.md`` §6.2: in P7 that
is every year, ``docs/p7-layer.md`` §8). No new values: ``m``,
``d``, ``D``, ``s_land`` are the model's; ``T``, ``β`` and the rule are the owner's choices
(``docs/p7-ret.md`` §5, ``docs/p7-entry.md`` §4).

Two options of ``docs/p7-rep.md`` (off by default; then nothing changes):

- R2, ``EntryParams.land="node"``: the representative settlement's land is the node's land
  per settlement ``L/max(N_f/m, 1)`` (not capped at the disc ``π d²``; the infield disc of
  the crops is the model's either way). Where it exceeds the representative node's lumped
  mass the settlement mesh's masses are scaled up (its geometry, so every distance, is
  unchanged), as :class:`Batch` sets its blocks' masses.
- R3, ``BudgetParams.herd_entry``: the herds (livelihoods with a knowledge key and no
  labour days: ``pastoral``, ``transhumant``) start like the crops. Where a node's herd
  enterprise has no labour they are left out of the entry term's ``m`` of the labour
  transition (no start from labour-free land), and with the entry they are judged by the
  same comparison of paths (their own candidates, decided apart from the crops: the move
  ``Δ`` goes into the herd livelihood, taken from the livelihoods outside the herds in
  proportion to their shares; no land split).

``docs/p7-returns-design.md`` §2.1 (``docs/p7-scale.md``; off by default), ``EntryParams.scale``
with ``land="node"``: the representative settlement is the node scaled by ``z = max(1, N_f/m)``:
its land ``L/z``, its farm persons ``N_f/z`` (``N_f`` itself below ``m``: no fictitious
persons) and its seed field ``B_N/z`` (``data["seed_scale"]`` of its world with the node's
``seed_rule="fixed"``; with ``"settlements"`` the settlement's own ``N_f/z`` gives it). The move
is still the share ``δ = 1/m``, so ``δ D N_f/z`` person-days, and ``G`` divides by those.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from eranshahr.core.provenance import Provenance, Source, SourceKind
from eranshahr.layers.base import Layer, Sample

RATIOS: Final = ("third", "s_land")
RULES: Final = ("A", "B")
TRIGGERS: Final = ("knowledge", "land")
LANDS: Final = ("disc", "node")
HERD: Final = "herd"
"""The ratio name (and the move's tag) of a herd livelihood's entry (``docs/p7-rep.md`` R3)."""
REP_SIZE: Final = 100_000.0
"""The representative world's cell (m): the mesh of ``scripts/p7_ret.py``'s settlement."""


@dataclass(frozen=True)
class EntryParams:
    """The entry of a crop from zero labour (module docstring)."""

    horizon: int = 29
    """``T`` (years): one fallow cycle of the roots (``docs/p7-ret.md``, the owner's main)."""
    betas: tuple[float, ...] = (1.0, 0.97, 0.95)
    """``β`` of rule A (the first must be 1: rule B and the choice of proportions use it)."""
    rule: str = "A"
    """``"A"`` or ``"B"`` (module docstring)."""
    ratios: tuple[str, ...] = RATIOS
    """The joint entry's proportions tried (the larger ``Q_T`` is taken)."""
    trigger: str = "knowledge"
    """When a candidate node is judged (:func:`triggered`): ``"knowledge"`` (the default,
    ``docs/p7-trig.md``) in the first year and when its crop knowledge or tools changed;
    ``"land"`` (``docs/p7-entry.md`` §6.2) also in every year the land was recomputed."""
    batch: bool = False
    """``docs/p7-alloc.md`` §4 (off by default, then nothing changes): the year's judgements
    run together, every path of every judged node a block of one strip mesh, the years in
    lockstep (:func:`judge_batch`); an internal speed-up meant to give the same results
    (``tests/systems/test_entry_batch.py``)."""
    batch_blocks: int = 512
    """With :attr:`batch`: the most paths (blocks) on one mesh; the judged nodes are taken in
    order in chunks of whole nodes up to this many paths (memory; the blocks are independent,
    so the chunks change nothing)."""
    land: str = "disc"
    """The representative settlement's land: ``"disc"`` (default, ``docs/p7-entry.md`` §6.2)
    ``min(π d², L/max(N_f/m, 1))``; ``"node"`` (``docs/p7-rep.md`` R2) the node's land per
    settlement ``L/max(N_f/m, 1)`` (module docstring)."""
    scale: bool = False
    """``docs/p7-returns-design.md`` §2.1 (needs ``land="node"``): the settlement is the node
    scaled by ``z = max(1, N_f/m)`` in land, farm persons and seed field, and ``G`` divides by
    the person-days moved (module docstring); ``False`` (default): ``m`` farm persons, the
    seed field of the node, ``G`` per ``D``."""

    def __post_init__(self) -> None:
        if self.horizon < 1:
            raise ValueError("horizon must be >= 1")
        if not self.betas or self.betas[0] != 1.0 or any(not 0 < b <= 1 for b in self.betas):
            raise ValueError(f"betas must start with 1 and lie in (0, 1]: {self.betas}")
        if self.rule not in RULES:
            raise ValueError(f"rule must be one of {RULES}, got {self.rule!r}")
        if not self.ratios or any(r not in RATIOS for r in self.ratios):
            raise ValueError(f"ratios must be among {RATIOS}, got {self.ratios}")
        if self.trigger not in TRIGGERS:
            raise ValueError(f"trigger must be one of {TRIGGERS}, got {self.trigger!r}")
        if self.batch_blocks < 1:
            raise ValueError("batch_blocks must be >= 1")
        if self.land not in LANDS:
            raise ValueError(f"land must be one of {LANDS}, got {self.land!r}")
        if self.scale and self.land != "node":
            raise ValueError("scale needs land='node' (the node's land per settlement)")


def triggered(
    prev: tuple[Any, Any] | None,
    now: tuple[Any, Any],
    n: int,
    *,
    land_recomputed: bool,
    trigger: str,
) -> NDArray[np.bool_]:
    """The nodes ``(n,)`` whose judgement this year is triggered: all in the first year
    (``prev`` ``None``); otherwise those whose known crops or tools (``(N, keys)`` arrays or
    ``None``, ``now`` against ``prev``) changed, all if a key set appeared or vanished, and
    with ``trigger="land"`` all in a year the land was recomputed."""
    if trigger not in TRIGGERS:
        raise ValueError(f"trigger must be one of {TRIGGERS}, got {trigger!r}")
    if prev is None:
        return np.ones(n, dtype=bool)
    out = np.zeros(n, dtype=bool)
    for cur, before in zip(now, prev, strict=True):
        if cur is not None and before is not None and cur.shape == before.shape:
            out |= (cur != before).any(axis=1)
        elif (cur is None) != (before is None):
            out[:] = True
    if trigger == "land" and land_recomputed:
        out[:] = True
    return out


def proportions(ratio: str, s_land: float) -> tuple[float, float, float]:
    """``(q_c, q_m, q_u)`` of the joint entry."""
    if ratio == "third":
        return (1 / 3, 1 / 3, 1 / 3)
    if ratio == "s_land":
        return (s_land / 2, s_land / 2, 1.0 - s_land)
    raise ValueError(f"unknown ratio {ratio!r}")


def verdict(g: Mapping[float, float], rule: str) -> str:
    """``"entry"``, ``"no entry"`` or ``"undecided"`` from ``G`` by ``β``."""
    if rule == "B":
        return "entry" if g[1.0] > 0 else "no entry"
    vals = list(g.values())
    if all(v > 0 for v in vals):
        return "entry"
    if all(v <= 0 for v in vals):
        return "no entry"
    return "undecided"


def q_value(y: Sequence[float], horizon: int, beta: float) -> float:
    """``Σ_{k<T} β^k Y_k``."""
    ys = np.asarray(y[:horizon], dtype=np.float64)
    return float((ys * beta ** np.arange(len(ys))).sum())


def moved_allocation(
    shares: NDArray[np.float64],
    split: NDArray[np.float64],
    crop_row: NDArray[np.bool_],
    crop: int,
    q: tuple[float, float, float],
    delta_share: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """The labour shares ``(K,)`` and land split ``(2,)`` of the allocation ``(shares,
    split)`` with ``delta_share`` (of the year's person-days) moved from the other livelihoods
    (in proportion to their shares) into the crop enterprise: clearing ``q_c``, upkeep
    ``q_m``, crop ``crop``'s cultivation ``q_u``. The enterprise's other crops keep their
    cultivation days."""
    s = np.clip(np.asarray(shares, dtype=np.float64), 0.0, None)
    sp = np.asarray(split, dtype=np.float64)
    crop_tot = float(s[crop_row].sum())
    other = np.where(crop_row, 0.0, s)
    o_tot = float(other.sum())
    if o_tot < delta_share - 1e-12:
        raise ValueError(f"the other livelihoods have {o_tot} of the year, need {delta_share}")
    clear = sp[0] * crop_tot + q[0] * delta_share
    maint = sp[1] * crop_tot + q[1] * delta_share
    cult = np.where(crop_row, s * (1.0 - sp.sum()), 0.0)
    cult[crop] += q[2] * delta_share
    new_crop = crop_tot + delta_share
    cult_tot = float(cult.sum())
    out = other * (1.0 - delta_share / o_tot) if o_tot > 0 else other.copy()
    w = cult / cult_tot if cult_tot > 0 else np.where(np.arange(len(s)) == crop, 1.0, 0.0)
    out = out + w * new_crop
    return out, np.array([clear / new_crop, maint / new_crop])


def herd_rows(table: Sequence[Any]) -> NDArray[np.bool_]:
    """The herd livelihoods of ``table`` (``docs/p7-rep.md`` R3): a knowledge key and no
    labour days (``pastoral``, ``transhumant``)."""
    return np.array([lv.labour_days is None and lv.crop is not None for lv in table])


def moved_herd(
    shares: NDArray[np.float64], herds: NDArray[np.bool_], herd: int, delta_share: float
) -> NDArray[np.float64]:
    """The labour shares ``(K,)`` with ``delta_share`` moved into herd livelihood ``herd``
    from the livelihoods outside the herds (in proportion to their shares)."""
    s = np.clip(np.asarray(shares, dtype=np.float64), 0.0, None)
    other = np.where(herds, 0.0, s)
    o_tot = float(other.sum())
    if o_tot < delta_share - 1e-12:
        raise ValueError(f"the other livelihoods have {o_tot} of the year, need {delta_share}")
    out = np.where(herds, s, other * (1.0 - delta_share / o_tot) if o_tot > 0 else other)
    out[herd] += delta_share
    return out


def herd_candidates(
    idle: NDArray[np.bool_],
    rows: NDArray[np.bool_],
    farm: NDArray[np.float64],
    arable: NDArray[np.float64],
    need_arable: bool = True,
) -> NDArray[np.bool_]:
    """The herd candidates ``(N,)`` of ``docs/p7-rep.md`` R3: the herds idle (``idle``), a
    known herd livelihood with pasture (``rows`` ``(K, N)``) and farm persons; with
    ``need_arable`` (the default, as R3) arable land too (``BudgetParams.herd_without_arable``,
    ``docs/p7-returns-design.md`` §5.2: not)."""
    out = np.asarray(idle, dtype=bool) & np.asarray(rows, dtype=bool).any(axis=0)
    out = out & (np.asarray(farm) > 0)
    if need_arable:
        out = out & (np.asarray(arable) > 0)
    return out


def apply_move(
    shares: NDArray[np.float64], split: NDArray[np.float64], move: Any
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """A path's move: a crop's (``(crop_row, crop, q, δ)``, :func:`moved_allocation`) or a
    herd's (``(HERD, herds, row, δ)``, :func:`moved_herd`; the land split unchanged); a list
    of moves is applied in order (``docs/p7-returns-design.md`` §4.1: the crop, then the
    herd)."""
    if isinstance(move, list):
        s, sp = np.asarray(shares, dtype=np.float64), np.asarray(split, dtype=np.float64)
        for mv in move:
            s, sp = apply_move(s, sp, mv)
        return s, np.array(sp, dtype=np.float64)
    if isinstance(move[0], str):
        _, herds, row, delta = move
        return moved_herd(shares, herds, row, delta), np.array(split, dtype=np.float64)
    return moved_allocation(shares, split, *move)


def fixed_system(name: str, values: Mapping[str, Any]) -> Any:
    """A system holding fixed states (the knowledge and tools of the settlement)."""
    from eranshahr.engine import System

    class Fixed(System):
        def initialize(self, ctx: Any) -> Any:
            return dict(values)

        def run(self, ctx: Any) -> Any:
            return {}

    out = Fixed()
    out.name = name
    out.outputs = tuple(values)
    return out


@dataclass
class Representative:
    """One representative settlement of a node (module docstring): its world, fixed states
    and production; :meth:`path` runs years of it."""

    world: Any
    fixed: Mapping[str, Mapping[str, Any]]
    params: Any
    n: int
    land_km2: float = float("nan")
    """The settlement's land (km², node 0 of the settlement mesh)."""
    farm: float = float("nan")
    """The settlement's farm persons ``N_{f,R}``."""
    z: float = 1.0
    """The scale ``z`` of ``EntryParams.scale`` (1 without it)."""
    scaled: bool = False
    """Built with the scale (``G`` per the person-days moved, ``δ D N_{f,R}``)."""

    def systems(self) -> list[Any]:
        from eranshahr.systems import ProductionSystem

        return [*(fixed_system(k, v) for k, v in self.fixed.items()), ProductionSystem(self.params)]

    def step(self, state: Mapping[str, Any], t: float) -> tuple[dict[str, Any], float]:
        from eranshahr.engine import Simulation
        from eranshahr.systems.common import LIVELIHOODS

        sim = Simulation(self.world, self.systems(), t0=t, t1=t + 1.0, seed=0,
                         initial=dict(state))  # fmt: skip
        sim.run()
        new: dict[str, Any] = {k: (v.value.copy() if isinstance(v.value, np.ndarray) else v.value)
               for k, v in sim.state.items()}  # fmt: skip
        y = float(np.asarray(new[LIVELIHOODS].output)[:, 0].sum())
        return new, y

    def path(
        self,
        state: Mapping[str, Any],
        t: float,
        years: int,
        plan: Sequence[tuple[NDArray[np.float64], NDArray[np.float64]]] | None = None,
        move: Any = None,
        once: bool = False,
    ) -> tuple[list[float], list[tuple[NDArray[np.float64], NDArray[np.float64]]]]:
        """``years`` years from ``state``: the outputs and the allocations used (shares and
        land split of node 0). With ``move`` (``crop_row, crop, q, δ``, or a list of moves
        applied in order) every year's allocation is ``plan``'s (year 0: the state's) with the
        move; with ``once`` only year 0's (then the model's labour transition)."""
        from eranshahr.systems.clearing import LAND_SPLIT
        from eranshahr.systems.common import LABOUR_SHARES

        cur = dict(state)
        ys: list[float] = []
        allocs: list[tuple[NDArray[np.float64], NDArray[np.float64]]] = []
        for k in range(years):
            if move is not None and (k == 0 or not once):
                base = (
                    (np.asarray(cur[LABOUR_SHARES])[0], np.asarray(cur[LAND_SPLIT])[0])
                    if plan is None or k == 0
                    else plan[k]
                )
                s, sp = apply_move(base[0], base[1], move)
                cur[LABOUR_SHARES] = np.tile(s, (self.n, 1))
                cur[LAND_SPLIT] = np.tile(sp, (self.n, 1))
            allocs.append((np.asarray(cur[LABOUR_SHARES])[0].copy(),
                           np.asarray(cur[LAND_SPLIT])[0].copy()))  # fmt: skip
            cur, y = self.step(cur, t + k)
            ys.append(y)
        return ys, allocs


def representative(
    system: Any,
    ctx: Any,
    node: int,
    farm_node: float,
    arable_node: float,
    *,
    z: float | None = None,
    pure_land: bool | None = None,
) -> tuple[Representative, dict[str, Any]]:
    """The representative settlement of ``node`` and its starting state. ``z`` (diagnostic,
    ``docs/p7-scale.md``): the scale of ``EntryParams.scale`` forced to this value whatever
    the parameters (``z = 1``: the node itself on the settlement mesh, its layer values held
    as the boundary conditions). ``pure_land`` (``None``: with the scale): the settlement's
    land is the whole of its mesh nodes (land fraction 1, the masses scaled to the land),
    so no part of a node is water: without it a land fraction below 1 leaves the rest of
    the node as water that the fish land on (from 0.5 up), an area that does not scale with
    the settlement (``docs/p7-scale.md`` §5)."""
    from eranshahr.engine.system import param
    from eranshahr.layers import ConstantLayer, LayerSet
    from eranshahr.mesh.spec import rectangle_mesh
    from eranshahr.state.world import World
    from eranshahr.systems.clearing import LAND_SPLIT
    from eranshahr.systems.common import KNOWN_CROPS, LABOUR_SHARES, POPULATION
    from eranshahr.systems.cropland import INTENSITY
    from eranshahr.systems.fallow import CROPPED, FALLOW, FERTILITY, VEGETATION
    from eranshahr.systems.knowledge import KNOWN_TOOLS, KnownKeys

    p = system.params
    ip = p.cropland.intensity
    bud = ip.budget
    m = float(ip.infield.settlement)
    d_km = float(ip.infield.territory_km)
    mass_n = float(np.asarray(ctx.mass)[node])
    lf_n = float(ctx.values("land_fraction")[node]) if ctx.has_layer("land_fraction") else 1.0
    node_km2 = lf_n * mass_n / 1e6
    settlements = max(farm_node / m, 1.0)
    land_mode = bud.entry.land if bud.entry is not None else "disc"
    scaled = z is not None or (bud.entry is not None and bool(bud.entry.scale))
    zz = 1.0
    farm_rep = m
    if scaled:  # docs/p7-returns-design.md §2.1: the node scaled by z
        zz = settlements if z is None else float(z)
        if not zz > 0:
            raise ValueError(f"the scale z must be positive, got {zz}")
        land_mode = "node"
        land_km2 = node_km2 / zz
        farm_rep = farm_node / zz
    elif land_mode == "node":  # docs/p7-rep.md R2: the node's land per settlement
        land_km2 = node_km2 / settlements
    else:
        land_km2 = min(np.pi * d_km**2, node_km2 / settlements)
    mesh = rectangle_mesh((0.0, 0.0, 2 * REP_SIZE, REP_SIZE), 2, 1)
    probe = World(mesh, LayerSet.of(ConstantLayer("land_fraction", 1.0)), {}, ())
    mass0 = float(np.asarray(probe.mass)[0])
    scale = land_km2 / node_km2 if node_km2 > 0 else 0.0
    layers = []
    for name in ctx.layers:
        if name == "land_fraction":
            continue
        v = float(np.nan_to_num(ctx.values(name)[node]))
        if name.endswith("_area"):  # m² per node: the settlement's part
            v *= scale
        layers.append(ConstantLayer(name, v))
    frac = land_km2 * 1e6 / mass0
    pure = scaled if pure_land is None else bool(pure_land)
    layers.append(ConstantLayer("land_fraction", 1.0 if pure else min(frac, 1.0)))
    data: dict[str, Any] = {}
    if scaled and getattr(p.cropland, "seed_rule", "fixed") == "fixed":  # B_R = B_N / z
        data["seed_scale"] = np.full(mesh.n_nodes, 1.0 / zz)
    world = World(mesh, LayerSet.of(*layers), {}, (), data=data)
    if pure or (land_mode == "node" and frac > 1.0):  # R2: beyond node 0's mass: masses scaled
        mass = np.asarray(world.mass, dtype=np.float64) * frac
        mass.setflags(write=False)
        world.__dict__["mass"] = mass  # the cached property (World is a frozen dataclass)
    n = mesh.n_nodes
    fixed: dict[str, dict[str, Any]] = {}
    if KNOWN_CROPS in ctx.state:
        kc = ctx.state[KNOWN_CROPS]
        fixed["knowledge"] = {KNOWN_CROPS: KnownKeys(
            kc.keys, np.tile(kc.known[node], (n, 1)), np.tile(kc.since[node], (n, 1)))}  # fmt: skip
    if KNOWN_TOOLS in ctx.state:
        kt = ctx.state[KNOWN_TOOLS]

        def tile(a: Any) -> Any:
            return None if a is None else np.tile(np.asarray(a)[node], (n, 1))

        fixed["tools"] = {KNOWN_TOOLS: KnownKeys(kt.keys, tile(kt.known), tile(kt.since),
                                                 tile(kt.make), tile(kt.make_since))}  # fmt: skip
    inner_bud = dataclasses.replace(bud, entry=None)
    inner_ip = dataclasses.replace(ip, budget=inner_bud)
    inner = dataclasses.replace(
        p, active_nodes=False, cropland=dataclasses.replace(p.cropland, intensity=inner_ip)
    )
    sigma = float(param(p.rural_nonfarm))
    k_c = sum(lv.labour_days is not None for lv in system.table)
    state: dict[str, Any] = {
        POPULATION: np.full(n, (farm_rep if scaled else m) / (1.0 - sigma)),
        INTENSITY: np.zeros(n),
        CROPPED: np.zeros((n, k_c)),
        FALLOW: np.zeros((n, k_c)),
        VEGETATION: np.ones(n),
    }
    for key in (INTENSITY, CROPPED, FALLOW, VEGETATION, FERTILITY):
        if key in ctx.state:
            arr = np.asarray(ctx.state[key], dtype=np.float64)
            state[key] = np.tile(arr[node], (n, 1)) if arr.ndim == 2 else np.full(n, arr[node])
    state[LABOUR_SHARES] = np.tile(np.asarray(ctx.state[LABOUR_SHARES])[node], (n, 1))
    if LAND_SPLIT in ctx.state:
        split = np.asarray(ctx.state[LAND_SPLIT], dtype=np.float64)[node]
    else:
        split = np.asarray(bud.initial, dtype=np.float64)
    state[LAND_SPLIT] = np.tile(split, (n, 1))
    del arable_node
    return Representative(world, fixed, inner, n, land_km2, farm_rep, zz, scaled), state


def judge(
    system: Any,
    ctx: Any,
    node: int,
    farm_node: float,
    arable_node: float,
    crops: Sequence[int],
) -> dict[str, Any]:
    """The entry decision of ``node`` (module docstring) over the crop rows ``crops`` (table
    order): ``{"crop": row or None, "q": (q_c, q_m, q_u), "G": {row: {ratio: {β: G}}},
    "verdict": {row: str}}``."""
    ep: EntryParams = system.params.cropland.intensity.budget.entry
    rep, state = representative(system, ctx, node, farm_node, arable_node)
    t = float(ctx.t)
    y_out, plan = rep.path(state, t, ep.horizon)
    ys: dict[tuple[int, str], list[float]] = {}
    for k, ratio, move in _moves(system, crops):
        ys[k, ratio], _ = rep.path(state, t, ep.horizon, plan, move)
    return _decision(system, crops, y_out, ys, rep.farm if rep.scaled else None)


def _ratios(system: Any, row: int) -> tuple[str, ...]:
    """The proportions tried for ``row``: the entry's ratios for a crop, :data:`HERD` for a
    herd livelihood (``docs/p7-rep.md`` R3)."""
    if system.table[row].labour_days is None:
        return (HERD,)
    out: tuple[str, ...] = system.params.cropland.intensity.budget.entry.ratios
    return out


def _moves(system: Any, crops: Sequence[int]) -> list[tuple[int, str, Any]]:
    """The joint entries tried, in :func:`judge`'s order: ``(row, ratio, move)``."""
    bud = system.params.cropland.intensity.budget
    m = float(system.params.cropland.intensity.infield.settlement)
    crop_row = np.array([lv.labour_days is not None for lv in system.table])
    names = [lv.name for lv in system.table]
    out: list[tuple[int, str, Any]] = []
    for k in crops:
        if not crop_row[k]:  # a herd livelihood (docs/p7-rep.md R3)
            out.append((k, HERD, (HERD, herd_rows(system.table), k, 1.0 / m)))
            continue
        for ratio in bud.entry.ratios:
            q = proportions(ratio, float(bud.land_share.get(names[k], 0.0)))
            out.append((k, ratio, (crop_row, k, q, 1.0 / m)))
    return out


def _decision(
    system: Any,
    crops: Sequence[int],
    y_out: Sequence[float],
    ys: Mapping[tuple[int, str], Sequence[float]],
    farm: float | None = None,
) -> dict[str, Any]:
    """:func:`judge`'s record from the outputs of the paths (``ys[row, ratio]``). ``farm``:
    the settlement's farm persons ``N_{f,R}`` (``EntryParams.scale``: ``G`` per the
    person-days moved, ``δ D N_{f,R}``); ``None``: per ``δ m D`` (one person's year)."""
    from eranshahr.engine.system import param

    bud = system.params.cropland.intensity.budget
    ep: EntryParams = bud.entry
    work = float(param(system.params.work_days))
    m = float(system.params.cropland.intensity.infield.settlement)
    delta = 1.0 / m
    unit = delta * m * work if farm is None else delta * float(farm) * work
    names = [lv.name for lv in system.table]
    res: dict[str, Any] = {"crop": None, "q": None, "G": {}, "verdict": {}, "ratio": {}}
    best: tuple[float, int, tuple[float, float, float] | None] | None = None
    for k in crops:
        per: dict[str, dict[float, float]] = {}
        for ratio in _ratios(system, k):
            y_in = ys[k, ratio]
            per[ratio] = {
                b: (q_value(y_in, ep.horizon, b) - q_value(y_out, ep.horizon, b)) / unit
                for b in ep.betas
            }  # kg per person-day: Δ = δ m persons x D days = one person's year (scale: δ N_f,R)
        ratio = max(per, key=lambda r: per[r][1.0])
        res["G"][k] = per
        res["ratio"][k] = ratio
        v = verdict(per[ratio], ep.rule)
        res["verdict"][k] = v
        if v == "entry" and (best is None or per[ratio][1.0] > best[0]):
            q = None if ratio == HERD else proportions(ratio, bud.land_share.get(names[k], 0.0))
            best = (per[ratio][1.0], k, q)
    if best is not None:
        res["crop"], res["q"] = best[1], best[2]
    return res


def candidate_moves(system: Any, crops: Sequence[int]) -> list[tuple[int, str, Any]]:
    """The joint entries :func:`judge` tries for the candidate rows ``crops``: ``(row,
    ratio, move)`` in its order (diagnostics, ``docs/p7-scale.md``)."""
    return _moves(system, crops)


def decision(
    system: Any,
    crops: Sequence[int],
    y_out: Sequence[float],
    ys: Mapping[tuple[int, str], Sequence[float]],
    farm: float | None = None,
) -> dict[str, Any]:
    """:func:`judge`'s record from the paths' outputs (diagnostics, ``docs/p7-scale.md``;
    ``farm`` as :func:`_decision`)."""
    return _decision(system, crops, y_out, ys, farm)


class NodalLayer(Layer):
    """A layer of fixed values, one per mesh node (the batched settlements' layers): sampled
    only at the nodes of its mesh, in node order."""

    def __init__(self, name: str, values: NDArray[np.float64]) -> None:
        super().__init__(name)
        self._values = np.array(values, dtype=np.float64)
        self._provenance = Provenance.of(Source(SourceKind.SYNTHETIC, name, "batched settlements"))

    def sample(self, t: float, points: Any) -> Sample:
        if len(points) != len(self._values):
            raise ValueError(f"{self.name}: sampled at {len(points)} points, not the nodes")
        return Sample.uniform(self._values.copy(), self._provenance)


BRIDGE_CELLS_MIN: Final = 2
"""The fewest bridge cells between two blocks of :class:`Batch` (always even: every block
starts at an even column and keeps the representative mesh's diagonals)."""


class Batch:
    """The representative settlements ``reps`` (with their starting states) as blocks of one
    strip mesh (``docs/p7-alloc.md`` §4): block ``b`` is a copy of settlement ``owner[b]``.
    Each block has the representative mesh's six nodes, layer values and lumped masses; the
    bridges between blocks have no land, no ``_area``, no people and the elevation of the
    block they touch, and are long enough that no route of ``reach`` (m) joins two blocks.
    The labour transition's substeps are per block (``ProductionParams.transition_groups``)."""

    def __init__(
        self,
        reps: Sequence[Representative],
        states: Sequence[Mapping[str, Any]],
        owner: Sequence[int],
        reach: float,
    ) -> None:
        import math

        from eranshahr.layers import LayerSet
        from eranshahr.mesh.spec import rectangle_mesh
        from eranshahr.state.world import World
        from eranshahr.systems.knowledge import KnownKeys

        rep0 = reps[0]
        mesh0 = rep0.world.mesh
        n0 = mesh0.n_nodes
        if n0 != 6:
            raise ValueError("the representative mesh must be the 2 x 1 rectangle")
        names = list(rep0.world.layers)
        for r in reps:
            if list(r.world.layers) != names or r.n != n0:
                raise ValueError("the settlements must have the same layers")
        values = [{nm: np.asarray(r.world.layers[nm].values(0.0, mesh0.sample_points),
                                  dtype=np.float64) for nm in names} for r in reps]  # fmt: skip
        for v in values:
            for nm, arr in v.items():
                if not np.all(arr == arr[0]):
                    raise ValueError(f"layer {nm} is not constant on a settlement")
        cost = [float(v["movement_cost"][0]) for v in values] if "movement_cost" in names else [1.0]
        c_min = min(cost)
        if not c_min > 0:
            raise ValueError("the movement cost must be positive to keep the blocks apart")
        size = float(mesh0.nodes[1, 0] - mesh0.nodes[0, 0])
        gap = max(BRIDGE_CELLS_MIN, math.floor(reach / (size * c_min)) + 1)
        gap += gap % 2  # even: the blocks start at even columns (the diagonals)
        stride = 2 + gap
        n_blocks = len(owner)
        nx = n_blocks * stride - gap
        mesh = rectangle_mesh((0.0, 0.0, nx * size, size), nx, 1)
        n = mesh.n_nodes
        cols = np.arange(n) % (nx + 1)
        rows_ = np.arange(n) // (nx + 1)
        block = np.minimum(cols // stride, n_blocks - 1)
        local = cols - block * stride
        inside = local <= 2
        left = local - 2 <= (gap + 1) // 2  # bridge nodes next to their own block
        side = np.where(inside | left, block, np.minimum(block + 1, n_blocks - 1))
        self.nodes = [np.flatnonzero(inside & (block == b)) for b in range(n_blocks)]
        """Per block: its mesh nodes, in the representative mesh's node order."""
        for b, idx in enumerate(self.nodes):
            want = rows_[idx] * 3 + local[idx]
            self.nodes[b] = idx[np.argsort(want, kind="stable")]
        src = np.array([owner[b] for b in side.tolist()], dtype=np.intp)
        layers = []
        for nm in names:
            arr = np.array([values[o][nm][0] for o in src.tolist()], dtype=np.float64)
            if nm == "land_fraction" or nm.endswith("_area"):
                arr[~inside] = 0.0
            layers.append(NodalLayer(nm, arr))
        groups = np.where(inside, block, n_blocks + np.arange(n)).astype(np.intp)
        data: dict[str, Any] = {"transition_groups": groups}
        if any("seed_scale" in r.world.data for r in reps):  # per block (design §2.1)
            per = [float(np.asarray(r.world.data.get("seed_scale", [1.0]))[0]) for r in reps]
            data["seed_scale"] = np.array([per[o] for o in src.tolist()], dtype=np.float64)
        world = World(mesh, LayerSet.of(*layers), {}, (), data=data)
        mass = np.array(world.mass, dtype=np.float64)
        for b, idx in enumerate(self.nodes):  # each block its settlement's (R2: scaled) masses
            mass[idx] = np.asarray(reps[owner[b]].world.mass, dtype=np.float64)
        mass.setflags(write=False)
        world.__dict__["mass"] = mass  # the cached property (World is a frozen dataclass)
        self.world = world
        self.params = dataclasses.replace(rep0.params, transition_groups=True)
        self.fixed: dict[str, dict[str, Any]] = {}
        for sys_name, held in rep0.fixed.items():
            out: dict[str, Any] = {}
            for key, kk in held.items():
                parts = [reps[o].fixed[sys_name][key] for o in src.tolist()]

                def rows(attr: str, parts: list[Any] = parts) -> Any:
                    if getattr(parts[0], attr) is None:
                        return None
                    return np.stack([np.asarray(getattr(q, attr))[0] for q in parts])

                out[key] = KnownKeys(kk.keys, rows("known"), rows("since"), rows("make"),
                                     rows("make_since"))  # fmt: skip
            self.fixed[sys_name] = out
        self.state: dict[str, Any] = {}
        for key in states[0]:
            parts = [np.asarray(states[o][key]) for o in src.tolist()]
            arr = np.stack([q[0] for q in parts]).astype(parts[0].dtype)
            for b, idx in enumerate(self.nodes):
                arr[idx] = np.asarray(states[owner[b]][key])
            self.state[key] = arr
        from eranshahr.systems.common import POPULATION

        self.state[POPULATION][~inside] = 0.0
        self.n = n

    def systems(self) -> list[Any]:
        from eranshahr.systems import ProductionSystem

        return [*(fixed_system(k, v) for k, v in self.fixed.items()), ProductionSystem(self.params)]

    def step(self, state: Mapping[str, Any], t: float) -> tuple[dict[str, Any], list[float]]:
        """One year of every block: the state after it and each block's output (node 0)."""
        from eranshahr.engine import Simulation
        from eranshahr.systems.common import LIVELIHOODS

        sim = Simulation(self.world, self.systems(), t0=t, t1=t + 1.0, seed=0,
                         initial=dict(state))  # fmt: skip
        sim.run()
        new: dict[str, Any] = {k: (v.value.copy() if isinstance(v.value, np.ndarray) else v.value)
               for k, v in sim.state.items()}  # fmt: skip
        out = np.asarray(new[LIVELIHOODS].output)
        return new, [float(out[:, idx[0]].sum()) for idx in self.nodes]


def judge_batch(
    system: Any,
    ctx: Any,
    nodes: Sequence[tuple[int, float, float, Sequence[int]]],
) -> list[dict[str, Any]]:
    """:func:`judge` of every ``(node, farm, arable, crops)`` in ``nodes``, all paths as
    blocks of :class:`Batch` meshes of at most ``EntryParams.batch_blocks`` paths (whole
    nodes, in order), the years in lockstep (``docs/p7-alloc.md`` §4): each entry path's
    year-``k`` allocation is the move on its node's staying-out path's allocation at the
    start of year ``k`` (year 0: its own, the same state)."""
    ep: EntryParams = system.params.cropland.intensity.budget.entry
    out: list[dict[str, Any]] = []
    chunk: list[tuple[int, float, float, Sequence[int]]] = []
    size = 0
    for a in nodes:
        need = 1 + len(_moves(system, a[3]))
        if chunk and size + need > ep.batch_blocks:
            out += _judge_chunk(system, ctx, chunk)
            chunk, size = [], 0
        chunk.append(a)
        size += need
    if chunk:
        out += _judge_chunk(system, ctx, chunk)
    return out


def _judge_chunk(
    system: Any,
    ctx: Any,
    nodes: Sequence[tuple[int, float, float, Sequence[int]]],
) -> list[dict[str, Any]]:
    """:func:`judge_batch` of one chunk: one :class:`Batch`."""
    from eranshahr.engine.system import param
    from eranshahr.systems.clearing import LAND_SPLIT
    from eranshahr.systems.common import LABOUR_SHARES

    if not nodes:
        return []
    ep: EntryParams = system.params.cropland.intensity.budget.entry
    reps, states = [], []
    for node, farm_node, arable_node, _ in nodes:
        rep, st = representative(system, ctx, int(node), float(farm_node), float(arable_node))
        reps.append(rep)
        states.append(st)
    owner: list[int] = []
    paths: list[tuple[int, int | None, str | None, Any]] = []  # (node, row, ratio, move)
    base_block: list[int] = []
    for j, (_, _, _, crops) in enumerate(nodes):
        base_block.append(len(owner))
        owner.append(j)
        paths.append((j, None, None, None))
        for k, ratio, move in _moves(system, crops):
            owner.append(j)
            paths.append((j, k, ratio, move))
    batch = Batch(reps, states, owner, float(param(system.params.transhumance_range)))
    cur = dict(batch.state)
    ys: list[list[float]] = [[] for _ in paths]
    t = float(ctx.t)
    for yr in range(ep.horizon):
        shares = np.array(cur[LABOUR_SHARES], dtype=np.float64)
        split = np.array(cur[LAND_SPLIT], dtype=np.float64)
        for b, (j, _, _, move) in enumerate(paths):
            if move is None:
                continue
            at = batch.nodes[b if yr == 0 else base_block[j]][0]
            s, sp = apply_move(shares[at], split[at], move)
            idx = batch.nodes[b]
            shares[idx] = s
            split[idx] = sp
        cur[LABOUR_SHARES], cur[LAND_SPLIT] = shares, split
        cur, y = batch.step(cur, t + yr)
        for b, v in enumerate(y):
            ys[b].append(v)
    out = []
    for j, (_, _, _, crops) in enumerate(nodes):
        mine = {(k, r): ys[b] for b, (o, k, r, _) in enumerate(paths) if o == j and k is not None}
        farm = reps[j].farm if reps[j].scaled else None
        out.append(_decision(system, crops, ys[base_block[j]], mine, farm))  # type: ignore[arg-type]
    return out
