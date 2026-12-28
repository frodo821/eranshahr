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
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

RATIOS: Final = ("third", "s_land")
RULES: Final = ("A", "B")
TRIGGERS: Final = ("knowledge", "land")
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
    ) -> tuple[list[float], list[tuple[NDArray[np.float64], NDArray[np.float64]]]]:
        """``years`` years from ``state``: the outputs and the allocations used (shares and
        land split of node 0). With ``move`` (``crop_row, crop, q, δ``) every year's
        allocation is ``plan``'s (year 0: the state's) with the move."""
        from eranshahr.systems.clearing import LAND_SPLIT
        from eranshahr.systems.common import LABOUR_SHARES

        cur = dict(state)
        ys: list[float] = []
        allocs: list[tuple[NDArray[np.float64], NDArray[np.float64]]] = []
        for k in range(years):
            if move is not None:
                base = (
                    (np.asarray(cur[LABOUR_SHARES])[0], np.asarray(cur[LAND_SPLIT])[0])
                    if plan is None or k == 0
                    else plan[k]
                )
                s, sp = moved_allocation(base[0], base[1], *move)
                cur[LABOUR_SHARES] = np.tile(s, (self.n, 1))
                cur[LAND_SPLIT] = np.tile(sp, (self.n, 1))
            allocs.append((np.asarray(cur[LABOUR_SHARES])[0].copy(),
                           np.asarray(cur[LAND_SPLIT])[0].copy()))  # fmt: skip
            cur, y = self.step(cur, t + k)
            ys.append(y)
        return ys, allocs


def representative(
    system: Any, ctx: Any, node: int, farm_node: float, arable_node: float
) -> tuple[Representative, dict[str, Any]]:
    """The representative settlement of ``node`` and its starting state."""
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
    layers.append(ConstantLayer("land_fraction", min(land_km2 * 1e6 / mass0, 1.0)))
    world = World(mesh, LayerSet.of(*layers), {}, ())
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
        POPULATION: np.full(n, m / (1.0 - sigma)),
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
    return Representative(world, fixed, inner, n), state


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
    from eranshahr.engine.system import param

    bud = system.params.cropland.intensity.budget
    ep: EntryParams = bud.entry
    work = float(param(system.params.work_days))
    rep, state = representative(system, ctx, node, farm_node, arable_node)
    m = float(system.params.cropland.intensity.infield.settlement)
    delta = 1.0 / m
    t = float(ctx.t)
    y_out, plan = rep.path(state, t, ep.horizon)
    crop_row = np.array([lv.labour_days is not None for lv in system.table])
    names = [lv.name for lv in system.table]
    res: dict[str, Any] = {"crop": None, "q": None, "G": {}, "verdict": {}, "ratio": {}}
    best: tuple[float, int, tuple[float, float, float]] | None = None
    for k in crops:
        per: dict[str, dict[float, float]] = {}
        for ratio in ep.ratios:
            q = proportions(ratio, float(bud.land_share.get(names[k], 0.0)))
            y_in, _ = rep.path(state, t, ep.horizon, plan, (crop_row, k, q, delta))
            per[ratio] = {
                b: (q_value(y_in, ep.horizon, b) - q_value(y_out, ep.horizon, b))
                / (delta * m * work)
                for b in ep.betas
            }  # kg per person-day: Δ = δ m persons x D days = one person's year
        ratio = max(per, key=lambda r: per[r][1.0])
        res["G"][k] = per
        res["ratio"][k] = ratio
        v = verdict(per[ratio], ep.rule)
        res["verdict"][k] = v
        if v == "entry" and (best is None or per[ratio][1.0] > best[0]):
            best = (per[ratio][1.0], k, proportions(ratio, bud.land_share.get(names[k], 0.0)))
    if best is not None:
        res["crop"], res["q"] = best[1], best[2]
    return res
