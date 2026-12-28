"""P7 ret (docs/p7-ret.md): the returns of a person-day moved between tasks in one settlement
(``docs/p7-returns-review.md`` §2.4) with the person-day budget
(:class:`~eranshahr.systems.clearing.BudgetParams`, off by default in the model). Diagnostics
on one settlement, nothing tuned.

    uv run python scripts/p7_ret.py grid <out.json>      # the β / T / π grid (docs/p7-ret.md §5)

**The settlement**: production alone on a small mesh (every node the same settlement; node 0
is read), population, climate, knowledge and tools fixed, the P7 main setting ``acct-h``'s
production (``p7_burn.scenario("acct-h")``) with the budget on. Each year is its own
:class:`~eranshahr.engine.Simulation` started from the previous year's state, so a branch is
a copy of the state with this year's allocation changed.

**Q and G** (``docs/p7-returns-review.md`` §2.4): ``Q_T(X, u) = Σ_{k<T} β^k Y(X_k, u_k)`` with
the terminal value 0, ``Y`` the sum of every livelihood's average-year net output at the
settlement (kg/yr), ``u_0 = u`` and ``u_k`` (k ≥ 1) from the decision rule ``π``:
``"replicator"`` (the labour transition of the model; the clearing and upkeep fractions of the
crop enterprise held) or ``"hold"`` (the year-0 allocation every year).
``G_{i←j}(Δ) = (Q_T(X, u + Δ (e_i - e_j)) - Q_T(X, u)) / Δ`` (kg per person-day); a joint entry
moves ``Δ`` from ``j`` into clearing, upkeep and cultivation in given proportions.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402

from eranshahr.data.domestication import KNOWLEDGE_KEYS  # noqa: E402
from eranshahr.engine import Simulation, System  # noqa: E402
from eranshahr.layers import ConstantLayer, LayerSet  # noqa: E402
from eranshahr.mesh.spec import rectangle_mesh  # noqa: E402
from eranshahr.state.world import World  # noqa: E402
from eranshahr.systems.agriculture import KnownCrops  # noqa: E402
from eranshahr.systems.clearing import (  # noqa: E402
    BUDGET_LEDGER,
    CLEARED_BACK,
    CLEARED_NEW,
    LAND_SPLIT,
    LEDGER_COLUMNS,
    BudgetParams,
)
from eranshahr.systems.common import (  # noqa: E402
    KNOWN_CROPS,
    LABOUR_SHARES,
    LIVELIHOODS,
    POPULATION,
)
from eranshahr.systems.cropland import INTENSITY  # noqa: E402
from eranshahr.systems.fallow import (  # noqa: E402
    CROPPED,
    FALLOW,
    FERTILITY,
    OMEGA,
    VEGETATION,
)
from eranshahr.systems.knowledge import KNOWN_TOOLS, KnownKeys  # noqa: E402
from eranshahr.systems.livelihoods_world import WORLD_LIVELIHOODS  # noqa: E402

LAND_SHARE: dict[str, float] = {
    "roots": 0.15, "milpa": 0.15, "dates": 0.0,
    **dict.fromkeys(("rain", "canal", "stream", "qanat", "paddy", "millet", "andean"), 0.2),
}  # fmt: skip
"""``s_land`` of ``docs/p7-swidA.md`` §2.3 (roots supported, milpa and the permanent fields
range only, dates 【仮置】): the land work's share of ``ℓ_i``, used as the reference unit."""

NAMES = tuple(lv.name for lv in WORLD_LIVELIHOODS)
CROPS = tuple(lv.name for lv in WORLD_LIVELIHOODS if lv.labour_days is not None)
CROP_ROW = np.array([lv.labour_days is not None for lv in WORLD_LIVELIHOODS])
CLIMATE = {"temperature": 18.0, "precipitation": 550.0, "cropland_fraction": 0.0,
           "irrigated_fraction": 0.0}  # fmt: skip
"""The generic test climate of ``tests/systems/systems_support.py`` (winter cereals grow)."""
H = 100_000.0


def world(land_km2: float, **values: float) -> World:
    """Two nodes of a rectangle mesh (the settlement tests' mesh), the node land ``land_km2``
    and constant layers."""
    mesh = rectangle_mesh((0.0, 0.0, 2 * H, H), 2, 1)
    base = World(mesh, LayerSet.of(ConstantLayer("land_fraction", 1.0)), {}, ())
    mass = float(np.asarray(base.mass)[0])
    kw = {**CLIMATE, "elevation": 200.0, **values, "land_fraction": land_km2 * 1e6 / mass}
    return World(mesh, LayerSet.of(*(ConstantLayer(k, v) for k, v in kw.items())), {}, ())


class FixedKnowledge(System):
    """The crop knowledge, the same at every node."""

    name = "knowledge"
    outputs = (KNOWN_CROPS,)

    def __init__(self, keys: Sequence[str]) -> None:
        super().__init__()
        self.keys = tuple(keys)

    def initialize(self, ctx: Any) -> Any:
        n = ctx.mesh.n_nodes
        known = np.zeros((n, len(KNOWLEDGE_KEYS)), dtype=bool)
        for k in self.keys:
            known[:, KNOWLEDGE_KEYS.index(k)] = True
        since = np.where(known, ctx.t, np.nan)
        return {KNOWN_CROPS: KnownCrops(tuple(KNOWLEDGE_KEYS), known, since)}

    def run(self, ctx: Any) -> Any:
        return {}


class FixedTools(System):
    """The tool knowledge, the same at every node: iron usable or not."""

    name = "tools"
    outputs = (KNOWN_TOOLS,)

    def __init__(self, iron: bool) -> None:
        super().__init__()
        self.iron = iron

    def initialize(self, ctx: Any) -> Any:
        n = ctx.mesh.n_nodes
        k = np.zeros((n, 3), dtype=bool)
        k[:, 2] = self.iron
        since = np.where(k, ctx.t, np.nan)
        return {KNOWN_TOOLS: KnownKeys(("copper", "bronze", "iron"), k, since, k.copy(),
                                       since.copy())}  # fmt: skip

    def run(self, ctx: Any) -> Any:
        return {}


def production_params(budget: BudgetParams | None, *, veg_split: bool = True,
                      transfer: bool = True, season_days: str = "full") -> Any:  # fmt: skip
    """``acct-h``'s production (``p7_burn``) on one settlement: active nodes off, the budget
    ``budget`` (``None``: ``acct-h`` itself), ``V_n``/``V_r`` (``veg_split``), the fallow
    passed between rules (``transfer``) and ``ProductionParams.season_days``."""
    import p7_burn

    sc, _ = p7_burn.scenario("acct-h")
    pp = object.__new__(sc).system_params(None)["production"]
    ip = pp.cropland.intensity
    if budget is not None:
        fp = dataclasses.replace(ip.fallow, transfer=transfer)
        bp = dataclasses.replace(ip.burn, split_vegetation=veg_split)
        ip = dataclasses.replace(ip, budget=budget, fallow=fp, burn=bp)
    cl = dataclasses.replace(pp.cropland, intensity=ip)
    return dataclasses.replace(pp, active_nodes=False, cropland=cl, season_days=season_days)


@dataclasses.dataclass(frozen=True)
class Settlement:
    """One settlement (module docstring): ``farm`` farm persons on ``land_km2``, ``keys``
    known, iron or stone, from model year ``t0``."""

    keys: tuple[str, ...]
    farm: float = 100.0
    land_km2: float = 28.0
    iron: bool = False
    t0: float = 0.0
    budget: BudgetParams | None = dataclasses.field(
        default_factory=lambda: BudgetParams(land_share=LAND_SHARE)
    )
    climate: Mapping[str, float] = dataclasses.field(default_factory=dict)
    season_days: str = "full"

    def params(self) -> Any:
        return production_params(self.budget, season_days=self.season_days)

    def world(self) -> World:
        return world(self.land_km2, **self.climate)

    def population(self) -> float:
        from eranshahr.engine.system import param

        sigma = float(param(self.params().rural_nonfarm))
        return self.farm / (1.0 - sigma)

    def virgin(self, shares: np.ndarray, split: tuple[float, float]) -> dict[str, Any]:
        """A new settlement on virgin land with this allocation (``shares`` ``(K,)``)."""
        w = self.world()
        n = w.mesh.n_nodes
        k = len(CROPS)
        out: dict[str, Any] = {
            POPULATION: np.full(n, self.population()),
            INTENSITY: np.zeros(n), CROPPED: np.zeros((n, k)), FALLOW: np.zeros((n, k)),
            VEGETATION: np.ones(n), LABOUR_SHARES: np.tile(shares, (n, 1)),
        }  # fmt: skip
        if self.budget is not None:
            out[LAND_SPLIT] = np.tile(np.asarray(split, dtype=np.float64), (n, 1))
        return out

    def step(self, state: Mapping[str, Any], t: float) -> tuple[dict[str, Any], dict[str, Any]]:
        """One year from ``state`` at ``t``: the state after it and node 0's record."""
        from eranshahr.systems import ProductionSystem

        w = self.world()
        prod = ProductionSystem(self.params())
        systems = [FixedKnowledge(self.keys), FixedTools(self.iron), prod]
        sim = Simulation(w, systems, t0=t, t1=t + 1.0, seed=0, initial=dict(state))
        sim.run()
        new = {k: _copy(v.value) for k, v in sim.state.items()}
        return new, record(new, w, self.land_km2 * 1e6 / float(np.asarray(w.mass)[0]))


def _copy(v: Any) -> Any:
    return v.copy() if isinstance(v, np.ndarray) else v


def record(after: Mapping[str, Any], w: World, lf: float) -> dict[str, Any]:
    """Node 0's year: the outputs, labour (person-days), land (ha), the hunters' and the
    herds' land (shares of the node), ``A₀``, ``θ`` and the ledger."""
    lv = after[LIVELIHOODS]
    work = 100.0
    mass = float(np.asarray(w.mass)[0])
    om = float(np.asarray(after[OMEGA])[0]) if OMEGA in after else 1.0
    p_sh = float(np.asarray(after[CROPPED])[0].sum() * om)
    f_sh = float(np.asarray(after[FALLOW])[0].sum() * om)
    out: dict[str, Any] = {
        "Y": float(np.asarray(lv.output)[:, 0].sum()),
        "output": {nm: float(np.asarray(lv.output)[k, 0]) for k, nm in enumerate(NAMES)},
        "days": {nm: float(np.asarray(lv.labour)[k, 0]) * work for k, nm in enumerate(NAMES)},
        "cropped_ha": p_sh * mass / 1e4,
        "fallow_ha": f_sh * mass / 1e4,
        "cropped_share": p_sh,
        "system_share": p_sh + f_sh,
        # acct-h: the hunters' land lf - P (w_F = 1), the herds' lf - c (shares of the node)
        "hunt_land": lf - p_sh,
        "herd_land": lf - p_sh - f_sh,
        "A0": float(np.asarray(after[INTENSITY])[0]),
        "theta": float(np.asarray(after[FERTILITY])[0]),
        "vegetation": float(np.asarray(after[VEGETATION])[0]),
    }
    for key in (CLEARED_NEW, CLEARED_BACK):
        if key in after:
            out[key] = float(np.asarray(after[key])[0])
    if BUDGET_LEDGER in after:
        row = np.asarray(after[BUDGET_LEDGER])[0]
        out["ledger"] = {c: float(row[i]) for i, c in enumerate(LEDGER_COLUMNS)}
    return out


# -- allocations ------------------------------------------------------------------------


def allocation(state: Mapping[str, Any], farm: float, work: float = 100.0) -> dict[str, float]:
    """The year's chosen allocation in ``state`` at node 0 (person-days): ``"clear"``,
    ``"maint"``, each crop's cultivation and each other livelihood."""
    s = np.asarray(state[LABOUR_SHARES], dtype=np.float64)[0]
    split = np.asarray(state[LAND_SPLIT], dtype=np.float64)[0]
    days = s * farm * work
    crop = float(days[CROP_ROW].sum())
    out = {"clear": float(split[0]) * crop, "maint": float(split[1]) * crop}
    cult = 1.0 - float(split.sum())
    for k, nm in enumerate(NAMES):
        out[nm] = float(days[k]) * (cult if CROP_ROW[k] else 1.0)
    return out


def with_allocation(state: Mapping[str, Any], u: Mapping[str, float], farm: float,
                    work: float = 100.0) -> dict[str, Any]:  # fmt: skip
    """``state`` with the allocation ``u`` (person-days, :func:`allocation`'s keys) at every
    node. A crop enterprise without cultivation keeps last year's crop proportions."""
    total = farm * work
    cult = np.array([u[nm] for nm in NAMES])
    crop_land = u["clear"] + u["maint"]
    crop_cult = float(cult[CROP_ROW].sum())
    crop = crop_land + crop_cult
    s = np.where(CROP_ROW, 0.0, cult) / total
    if crop > 0:
        if crop_cult > 0:
            w = np.where(CROP_ROW, cult, 0.0) / crop_cult
        else:
            prev = np.asarray(state[LABOUR_SHARES], dtype=np.float64)[0]
            pc = np.where(CROP_ROW, prev, 0.0)
            w = pc / pc.sum() if pc.sum() > 0 else np.where(CROP_ROW, 1.0, 0.0) / CROP_ROW.sum()
        s = s + w * crop / total
        split = np.array([u["clear"] / crop, u["maint"] / crop])
    else:
        split = np.asarray(state[LAND_SPLIT], dtype=np.float64)[0]
    if abs(s.sum() - 1.0) > 1e-9:
        raise ValueError(
            f"the allocation must use the year's {total} person-days: {s.sum() * total}"
        )
    out = dict(state)
    n = np.asarray(state[LABOUR_SHARES]).shape[0]
    out[LABOUR_SHARES] = np.tile(s, (n, 1))
    out[LAND_SPLIT] = np.tile(split, (n, 1))
    return out


def moved(u: Mapping[str, float], delta: float, into: Mapping[str, float],
          source: str) -> dict[str, float] | None:  # fmt: skip
    """``u`` with ``delta`` person-days moved from ``source`` into ``into`` (proportions summing
    to 1); ``None`` if the source has fewer days."""
    if u[source] < delta - 1e-12:
        return None
    out = dict(u)
    out[source] -= delta
    for k, f in into.items():
        out[k] += f * delta
    return out


# -- paths, Q and G ---------------------------------------------------------------------


POLICIES = (
    "open-loop", "closed-loop-base", "replicator", "replicator-held", "hold", "open-loop-entry",
)  # fmt: skip
"""``π`` from year 1 (``docs/p7-ret.md`` §1.5). The labour shares are state (the replicator's
inertia), so a one-year move carries forward the physical state (``P, F, V, θ, A``) and the
moved shares themselves; the rules differ in the latter.

- ``"open-loop"`` (main): the baseline path's allocations ``u_k`` (shares and land split)
  every year from year 1; only the physical state differs.
- ``"closed-loop-base"`` (sensitivity): from year 1 the replicator from the baseline path's
  shares ``s_1`` (and its land split ``f̄``): the rule reacts to the changed physical state
  without the moved shares' inertia.
- ``"replicator"``: the replicator on the branch's own shares, the land split set to ``f̄``.
- ``"replicator-held"``: the same with each branch's year-0 land split kept.
- ``"hold"``: each branch's year-0 shares and land split every year.
- ``"open-loop-entry"`` (``docs/p7-entry.md`` §2, a candidate's diagnostic): the baseline
  path's allocations from year 1 with the branch's move (``entry``: ``Δ``, proportions,
  source) applied to each of them, so an entry from zero keeps its days.

The baseline path itself always follows ``"replicator"``."""
Entry = tuple[float, Mapping[str, float], str]
PLAN_KEYS = (LABOUR_SHARES, LAND_SPLIT)


def path(sett: Settlement, state: Mapping[str, Any], t: float, years: int,
         policy: str = "replicator", split: Any = None,
         plan: Sequence[Mapping[str, Any]] | None = None, entry: Entry | None = None,
         ) -> tuple[list[dict[str, Any]], dict[str, Any]]:  # fmt: skip
    """``years`` years from ``state`` at ``t`` under ``policy`` (:data:`POLICIES`; ``split``
    the rule's ``f̄``, ``None``: the state's; ``plan`` the baseline path's allocations at the
    start of each year, :func:`plan_of`, for the baseline rules; ``entry`` the move
    ``"open-loop-entry"`` keeps): the records (each with ``"alloc"``, the allocation the year
    used) and the end state."""
    if policy not in POLICIES:
        raise ValueError(f"policy must be one of {POLICIES}, got {policy!r}")
    planned = ("open-loop", "closed-loop-base", "open-loop-entry")
    if policy in planned and (plan is None or len(plan) < years):
        raise ValueError(f"{policy} needs the baseline plan of {years} years")
    if (policy == "open-loop-entry") != (entry is not None):
        raise ValueError("open-loop-entry needs the entry move (and only it takes one)")
    held = {k: _copy(state[k]) for k in PLAN_KEYS if k in state}
    f_bar = held.get(LAND_SPLIT) if split is None else split
    recs = []
    cur = dict(state)
    for k in range(years):
        alloc = {key: _copy(cur[key]) for key in PLAN_KEYS if key in cur}
        cur, rec = sett.step(cur, t + k)
        rec["alloc"] = alloc
        recs.append(rec)
        nxt = k + 1
        if policy == "hold":
            cur.update({key: _copy(v) for key, v in held.items()})
        elif policy == "open-loop-entry":
            assert plan is not None
            assert entry is not None
            if nxt < len(plan):
                cur.update(entry_allocation(plan[nxt], entry, sett.farm))
        elif policy == "open-loop" or (policy == "closed-loop-base" and nxt == 1):
            assert plan is not None
            if nxt < len(plan):
                cur.update({key: _copy(v) for key, v in plan[nxt].items()})
        elif policy in ("replicator", "closed-loop-base") and f_bar is not None:
            cur[LAND_SPLIT] = _copy(f_bar)
    return recs, cur


def entry_allocation(alloc: Mapping[str, Any], entry: Entry, farm: float) -> dict[str, Any]:
    """The baseline allocation ``alloc`` (:data:`PLAN_KEYS`) with the move ``entry`` applied
    (``"open-loop-entry"``)."""
    delta, into, source = entry
    un = moved(allocation(alloc, farm), delta, into, source)
    if un is None:
        raise ValueError(f"the baseline allocation has fewer than {delta} days on {source}")
    out = with_allocation(alloc, un, farm)
    return {key: out[key] for key in PLAN_KEYS}


def plan_of(recs: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The allocations a path used, year by year (its records' ``"alloc"``)."""
    return [dict(r["alloc"]) for r in recs]


def q_value(y: Sequence[float], horizon: int, beta: float) -> float:
    """``Σ_{k<T} β^k Y_k`` (terminal value 0)."""
    ys = np.asarray(y[:horizon], dtype=np.float64)
    if len(ys) < horizon:
        raise ValueError(f"the path has {len(ys)} years, need {horizon}")
    return float((ys * beta ** np.arange(horizon)).sum())


def gains(y_base: Sequence[float], y_new: Sequence[float], delta: float,
          horizons: Sequence[int], betas: Sequence[float]) -> dict[str, float]:  # fmt: skip
    """``G = (Q_T(new) - Q_T(base)) / Δ`` for every ``T`` and ``β`` (keys ``"T=…,b=…"``)."""
    return {f"T={h},b={b}": (q_value(y_new, h, b) - q_value(y_base, h, b)) / delta
            for h in horizons for b in betas}  # fmt: skip


# -- the grid (docs/p7-ret.md §5) --------------------------------------------------------

HORIZONS = (1, 10, 29, 60)
"""``T``: this year, ten years, one fallow cycle (``τ_p + τ_f`` ≈ 2 + 26.9 ≈ 29 years for
roots, ``docs/p7-acct.md`` §2.3) and two cycles."""
BETAS = (1.0, 0.97, 0.95)


def ne_settlement(open_land: bool = False) -> Settlement:
    """Winter cereals and livestock, 100 farm persons on ``π d_max²`` (one settlement, its
    territory the whole land), stone, at -7,000 (the winter cereals' yield ramp)."""
    clim = {"swida_open_share": 1.0} if open_land else {}
    bud = BudgetParams(land_share=LAND_SHARE, clearing=_clearing(open_land))
    return Settlement(("winter_cereals", "livestock"), land_km2=float(np.pi * 25.0),
                      t0=-7000.0, budget=bud, climate=clim)  # fmt: skip


def _clearing(open_land: bool) -> Any:
    from eranshahr.systems.clearing import ClearingParams

    return ClearingParams(open_layer="swida_open_share") if open_land else ClearingParams()


def roots_settlement() -> Settlement:
    """Roots, 100 farm persons on 28 km² at 25 °C and 2,000 mm (the settlement of
    ``docs/p7-qualitative-review.md`` §2.1 and ``tests/systems/test_p7_acct.py``), stone."""
    return Settlement(("roots",), land_km2=28.0,
                      climate={"temperature": 25.0, "precipitation": 2000.0})  # fmt: skip


def base_shares(sett: Settlement, crop: str, crop_share: float) -> np.ndarray:
    """``crop_share`` on ``crop`` and the rest on the other livelihoods with land, split as the
    model's own allocation of a settlement without crops (one year of the labour transition
    from the equal-marginal-product start)."""
    st = sett.virgin(np.zeros(len(NAMES)), (0.0, 0.0))
    st.pop(LABOUR_SHARES)
    new, _ = sett.step(st, sett.t0)
    lv = new[LIVELIHOODS]
    lab = np.asarray(lv.labour)[:, 0].copy()
    lab[CROP_ROW] = 0.0
    other = lab / lab.sum()
    s: np.ndarray = (1.0 - crop_share) * other
    s[NAMES.index(crop)] += crop_share
    return s


def run_branch(sett: Settlement, x: Mapping[str, Any], u: Mapping[str, float], years: int,
               policy: str, plan: Sequence[Mapping[str, Any]] | None = None,
               entry: Entry | None = None) -> list[dict[str, Any]]:  # fmt: skip
    """The path from ``x`` with this year's allocation ``u``; the rule's ``f̄`` is ``x``'s;
    ``plan`` the baseline path's allocations (the baseline rules), ``entry`` the move
    ``"open-loop-entry"`` keeps."""
    f_bar = _copy(x[LAND_SPLIT]) if LAND_SPLIT in x else None
    recs, _ = path(sett, with_allocation(x, u, sett.farm), sett.t0, years, policy, f_bar, plan,
                   entry)  # fmt: skip
    return recs


def _terminal(y: Sequence[float], horizon: int, beta: float) -> float:
    """The perpetuity of year ``T``'s output, ``β^T Y_T / (1 - β)`` (a contrast to 0)."""
    return 0.0 if beta >= 1.0 else float(beta**horizon * y[horizon] / (1.0 - beta))


Moves = Mapping[str, tuple[str, Mapping[str, float]]]


def compare(sett: Settlement, x: Mapping[str, Any], moves: Moves,
            deltas: Sequence[float], policies: Sequence[str] = POLICIES,
            years: int = 61) -> dict[str, Any]:  # fmt: skip
    """``G`` of each move (name → (source, proportions into)) and ``Δ`` from the state ``x``
    (its own allocation the base), every ``T``, ``β`` and ``π``; with the year-0 ledger of
    each branch and the crop share of the path."""
    u = allocation(x, sett.farm)
    out: dict[str, Any] = {"u": u, "policies": {}}
    baseline = run_branch(sett, x, u, years, "replicator")
    plan = plan_of(baseline)
    for pol in policies:
        shared = ("open-loop", "closed-loop-base", "replicator", "open-loop-entry")
        base = baseline if pol in shared else run_branch(sett, x, u, years, pol)
        yb = [r["Y"] for r in base]
        res: dict[str, Any] = {"base": summary(base), "moves": {}}
        for name, (src, into) in moves.items():
            for d in deltas:
                un = moved(u, d, into, src)
                key = f"{name}|{d:g}"
                if un is None:
                    res["moves"][key] = None
                    continue
                ent = (d, into, src) if pol == "open-loop-entry" else None
                try:
                    recs = run_branch(sett, x, un, years, pol, plan, ent)
                except ValueError as err:  # open-loop-entry: the source ran out on the baseline
                    if ent is None or "fewer than" not in str(err):
                        raise
                    res["moves"][key] = {"skipped": str(err)}
                    continue
                yn = [r["Y"] for r in recs]
                g0 = gains(yb, yn, d, HORIZONS, BETAS)
                gt = {f"T={h},b={b}": g0[f"T={h},b={b}"]
                      + (_terminal(yn, h, b) - _terminal(yb, h, b)) / d
                      for h in HORIZONS for b in BETAS if b < 1.0}  # fmt: skip
                dy = [a - b for a, b in zip(yn, yb, strict=True)]
                res["moves"][key] = {"G": g0, "G_perpetuity": gt, "path": summary(recs), "dY": dy}
        out["policies"][pol] = res
    return out


def summary(recs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Year 0's ledger, outputs and land, and the crop share and output along the path."""
    r0 = recs[0]
    crop = [sum(r["days"][c] for c in CROPS) / sum(r["days"].values()) for r in recs]
    keep = ("Y", "cropped_ha", "fallow_ha", "A0", "theta", "hunt_land", "herd_land",
            CLEARED_NEW, CLEARED_BACK)  # fmt: skip
    return {
        "year0": {
            **{k: r0.get(k) for k in keep},
            "ledger": r0.get("ledger"),
            "output": {k: v for k, v in r0["output"].items() if v},
            "days": {k: v for k, v in r0["days"].items() if v},
        },
        "crop_share": [crop[k] for k in (0, 1, 9, 28, len(crop) - 1)],
        "Y": [recs[k]["Y"] for k in (0, 1, 9, 28, len(recs) - 1)],
        "cropped_ha": [recs[k]["cropped_ha"] for k in (0, 1, 9, 28, len(recs) - 1)],
    }


ROOTS_MOVES: dict[str, tuple[str, dict[str, float]]] = {
    "clear<-hunter": ("hunter", {"clear": 1.0}),
    "maint<-hunter": ("hunter", {"maint": 1.0}),
    "roots<-hunter": ("hunter", {"roots": 1.0}),
    "hunter<-clear": ("clear", {"hunter": 1.0}),
    "hunter<-maint": ("maint", {"hunter": 1.0}),
    "hunter<-roots": ("roots", {"hunter": 1.0}),
    "maint<-roots": ("roots", {"maint": 1.0}),
    "clear<-roots": ("roots", {"clear": 1.0}),
}
"""The roots settlement's moves (``i<-j``)."""


def ne_moves(other: str) -> dict[str, tuple[str, dict[str, float]]]:
    """The Near-East moves: the upkeep from each source (``docs/p7-returns-review.md`` §4 2),
    cultivation and clearing alone, and the joint entry from ``other``."""
    s = LAND_SHARE["rain"]
    return {
        "maint<-rain": ("rain", {"maint": 1.0}),
        "maint<-clear": ("clear", {"maint": 1.0}),
        "maint<-hunter": ("hunter", {"maint": 1.0}),
        f"maint<-{other}": (other, {"maint": 1.0}),
        f"rain<-{other}": (other, {"rain": 1.0}),
        f"clear<-{other}": (other, {"clear": 1.0}),
        f"joint(1/3)<-{other}": (other, {"clear": 1 / 3, "maint": 1 / 3, "rain": 1 / 3}),
        f"joint(s_land)<-{other}": (other, {"clear": s / 2, "maint": s / 2, "rain": 1.0 - s}),
    }


def run_grid() -> dict[str, Any]:
    """docs/p7-ret.md §5: the roots settlement after 30 years and the Near-East winter crop
        settlement from virgin land at three crop shares, on forest and on open land (the seed
    field paid in clearing days)."""
    out: dict[str, Any] = {"horizons": HORIZONS, "betas": BETAS}
    roots = roots_settlement()
    sh = base_shares(roots, "roots", 0.57)
    _, x = path(roots, roots.virgin(sh, (0.075, 0.075)), roots.t0, 30)
    x30 = dict(x)
    out["roots"] = compare(dataclasses.replace(roots, t0=roots.t0 + 30), x30, ROOTS_MOVES,
                           (10.0, 100.0))  # fmt: skip
    out["ne"] = {}
    for label, open_land in (("forest", False), ("open", True)):
        ne = ne_settlement(open_land)
        other = "pastoral"
        for cs in NE_CROP_SHARES:
            sh = base_shares(ne, "rain", cs)
            x0 = ne.virgin(sh, (0.1, 0.1))
            out["ne"][f"{label}|{cs:g}"] = compare(ne, x0, ne_moves(other), (10.0, 100.0, 1000.0))
    return out


NE_CROP_SHARES = (0.0, 0.0115, 0.0893)
"""Zero, tiny and mixed: ``acct-h``'s median crop labour shares of the Near-East box's crop
nodes at -6,700 and -2,200 (``docs/p7-returns-review.md`` §1)."""


# -- the test sites of docs/p7-ret.md §7 (fixed before computing) -------------------------

BEYER_FILE = Path("data/raw/beyer2020/LateQuaternary_Environment.nc")
BEYER_PRESENT = 1950.0


def _beyer_bands(var: str, ybp: float) -> list[int]:
    import rasterio

    with rasterio.open(f'NETCDF:"{BEYER_FILE}":{var}') as ds:
        found = {}
        for b in range(1, ds.count + 1):
            t = ds.tags(b)
            if float(t["NETCDF_DIM_time"]) == ybp:
                found[int(t.get("NETCDF_DIM_month", 0))] = b
    return [found[m] for m in sorted(found)]


def beyer_slice(year: float) -> float:
    """The Beyer et al. 2020 slice (years since 1950) nearest the calendar ``year``."""
    slices = np.array([*range(-120000, -22000, 2000), *range(-22000, 1, 1000)], dtype=float)
    return float(slices[np.argmin(np.abs(slices - (year - BEYER_PRESENT)))])


def beyer_box(var: str, year: float, bbox: Sequence[float]) -> tuple[Any, np.ndarray]:
    """``(grid, values (bands, ny, nx))`` of ``var`` in ``bbox`` at the slice nearest ``year``
    (monthly variables: 12 bands)."""
    from eranshahr.data.sources.base import read_netcdf

    return read_netcdf(BEYER_FILE, var, bbox, _beyer_bands(var, beyer_slice(year)))


def beyer_monthly(lat: float, lon: float, year: float) -> tuple[np.ndarray, np.ndarray]:
    """Monthly mean temperature (°C) and precipitation (mm) of the 0.5° cell at
    ``(lat, lon)`` at the slice nearest ``year``."""
    out = []
    for var in ("temperature", "precipitation"):
        g, v = beyer_box(var, year, (lon - 0.5, lat - 0.5, lon + 0.5, lat + 0.5))
        j, i = int((lat - g.south) // g.dlat), int((lon - g.west) // g.dlon)
        out.append(np.asarray(v[:, j, i], dtype=np.float64))
    return out[0], out[1]


def site_climate(lat: float, lon: float, year: float) -> dict[str, float]:
    """The constant layers of a site (``docs/p7-ret.md`` §7.2): annual mean temperature and
    precipitation, the summer-rain share from the warmest and coldest three months and the
    growing period (:func:`~eranshahr.systems.growing.growing_period`)."""
    from eranshahr.systems.growing import growing_period

    t, p = beyer_monthly(lat, lon, year)
    q = np.array([np.roll(t, -k)[:3].mean() for k in range(12)])
    pq = np.array([np.roll(p, -k)[:3].sum() for k in range(12)])
    p_wq, p_cq = pq[int(np.argmax(q))], pq[int(np.argmin(q))]
    r = p_wq / (p_wq + p_cq) if p_wq + p_cq > 0 else 0.5
    return {
        "temperature": float(t.mean()),
        "precipitation": float(p.sum()),
        "summer_rain_share": float(r),
        "lgp_days": float(growing_period(t, p, lat)[0]),
    }


def arid_cell(year: float = -7000.0) -> tuple[float, float]:
    """S4's cell (``docs/p7-ret.md`` §7.2): in 33-36°N, 37-40°E the land cell with annual
    precipitation below 200 mm at the slice nearest ``year``, northernmost, then easternmost."""
    g, v = beyer_box("precipitation", year, (37.0, 33.0, 40.0, 36.0))
    annual = np.asarray(v, dtype=np.float64).sum(axis=0)
    ok = np.argwhere(np.isfinite(annual) & (annual < 200.0))
    if not len(ok):
        raise ValueError("no cell below 200 mm")
    j, i = max(ok.tolist(), key=lambda ji: (ji[0], ji[1]))
    return g.south + (j + 0.5) * g.dlat, g.west + (i + 0.5) * g.dlon


SITE_CROP = {"roots": "roots", "maize": "milpa", "winter_cereals": "rain"}


@dataclasses.dataclass(frozen=True)
class Site:
    """A test site of ``docs/p7-ret.md`` §7.1."""

    name: str
    lat: float
    lon: float
    year: float
    key: str
    open_land: bool
    expect: str  # "entry" / "no entry"
    label: str  # "supported" / "range only" / "excluded"


def sites() -> tuple[Site, ...]:
    lat4, lon4 = arid_cell()
    return (
        Site("S1", -5.8, 144.3, -8000.0, "roots", False, "entry", "supported"),
        Site("S2", 8.5, -82.5, -5000.0, "roots", False, "entry", "supported"),
        Site("S2-maize", 8.5, -82.5, -5000.0, "maize", False, "entry", "supported"),
        Site("S3", 36.4, 38.2, -9000.0, "winter_cereals", True, "entry", "supported"),
        Site("S4", lat4, lon4, -7000.0, "winter_cereals", True, "no entry", "range only"),
        Site("S5", 62.0, 26.0, -3000.0, "winter_cereals", False, "no entry", "range only"),
        Site("S6", 55.5, 10.0, -5000.0, "winter_cereals", False, "no entry", "excluded"),
    )


SITE_LIVESTOCK_RUN = "p7fix1-modal-acct-h"
"""The run whose crop knowledge says where the model has livestock (``docs/p7-entry.md`` §3)."""
SITE_LIVESTOCK: Mapping[str, bool] = {
    "S1": False, "S2": False, "S2-maize": False, "S3": False, "S4": True, "S5": True, "S6": True,
}  # fmt: skip
"""``docs/p7-entry.md`` §3 (fixed before computing ``G``): livestock known at the site's
nearest node of :data:`SITE_LIVESTOCK_RUN` by the site's year (``final_knowledge.npz``'s
``crop_since``; :func:`model_livestock` recomputes it). The livestock centre's year is -7,050
(9,000 BP), so no site before it has herds."""
HERDS = ("none", "model", "all")
"""Herds at the sites: none (``docs/p7-ret.md`` §7.2), where the model has livestock
(:data:`SITE_LIVESTOCK`, main of ``docs/p7-entry.md`` §3) or everywhere (sensitivity; the
model's own herd rules, e.g. no herds under closed tropical forest, still apply)."""


def model_livestock(run: str = SITE_LIVESTOCK_RUN) -> dict[str, Any]:
    """Per site: the nearest node of the P7 mesh, its year of learning livestock in ``run``
    and whether that is by the site's year."""
    import p7_acct
    import p7_swida

    g = p7_swida._geo()
    z = np.load(p7_acct._resolve(run) / "final_knowledge.npz")
    keys = [str(k) for k in z["crop_keys"]]
    i = keys.index("livestock")
    out: dict[str, Any] = {}
    for site in sites():
        d = (g["lat"] - site.lat) ** 2 + ((g["lon"] - site.lon) * np.cos(np.radians(site.lat))) ** 2
        n = int(np.argmin(d))
        since = float(z["crop_since"][n, i])
        known = bool(np.isfinite(since) and since <= site.year)
        out[site.name] = {"node": n, "lat": float(g["lat"][n]), "lon": float(g["lon"][n]),
                          "since": since, "known": known}  # fmt: skip
    return out


def site_herds(site: Site, herds: str) -> bool:
    if herds not in HERDS:
        raise ValueError(f"herds must be one of {HERDS}, got {herds!r}")
    return herds == "all" or (herds == "model" and SITE_LIVESTOCK[site.name])


# -- the sites' non-climate layers (docs/p7-layer.md) --------------------------------------

LAYERS = ("none", "model", "data")
"""The sites' non-climate layers (``docs/p7-layer.md`` §3): ``"none"``, ``docs/p7-ret.md`` §7.2
(only the climate, elevation 200 m and the land; every other layer absent); ``"model"``, the
layers the P7 main world (``acct-h``: ``with_gentle_slopes`` and ``P7Foragers.layers``) has
at the site's nearest node and year; ``"data"``, those and the sub-node slope shares the
global rules read (``WorldLandParams.stream_slope``, ``qanat_slope``, ``paddy_flat``), which
the data have but the P7 main world does not supply."""
LAYERS_HELP = (
    "docs/p7-layer.md §3; default data (the main setting from docs/p7-trig.md, "
    "the owner's decision of 2026-12-27); none reproduces docs/p7-ret.md §7.2"
)
MODEL_LAYERS = ("slope_fraction_below[0.15]", "ice_fraction", "fish_shelf_area",
                "fish_deep_area", "river_channel_area")  # fmt: skip
"""The P7 main world's layers the harness of ``docs/p7-ret.md`` §7.2 did not have and the
production reads (besides ``crop_availability[*]``, constants of ``P7Foragers.layers``). The
``_area`` layers (m² per node) are scaled to the settlement's land."""
DATA_LAYERS = ("land_slope_fraction_below[0.15]", "land_slope_fraction_below[0.05]")
"""The sub-node slope shares of the global rules (absent from the P7 main world)."""
SITE_LAYERS: Mapping[str, Mapping[str, float]] = {
    "S1": {
        "node": 1092,
        "node_land_km2": 9198.062687933118,
        "slope_fraction_below[0.15]": 0.7900621170911748,
        "ice_fraction": 0.0,
        "fish_shelf_area": 0.0,
        "fish_deep_area": 0.0,
        "river_channel_area": 0.0,
        "land_slope_fraction_below[0.15]": 0.7900621170911748,
        "land_slope_fraction_below[0.05]": 0.2813194511288521,
    },
    "S2": {
        "node": 11970,
        "node_land_km2": 6406.8352509533615,
        "slope_fraction_below[0.15]": 0.9233466177856794,
        "ice_fraction": 0.0,
        "fish_shelf_area": 3770260297.6428947,
        "fish_deep_area": 0.0,
        "river_channel_area": 0.0,
        "land_slope_fraction_below[0.15]": 0.6317526981378848,
        "land_slope_fraction_below[0.05]": 0.4061822160824914,
    },
    "S2-maize": {
        "node": 11970,
        "node_land_km2": 6406.8352509533615,
        "slope_fraction_below[0.15]": 0.9233466177856794,
        "ice_fraction": 0.0,
        "fish_shelf_area": 3770260297.6428947,
        "fish_deep_area": 0.0,
        "river_channel_area": 0.0,
        "land_slope_fraction_below[0.15]": 0.6317526981378848,
        "land_slope_fraction_below[0.05]": 0.4061822160824914,
    },
    "S3": {
        "node": 19120,
        "node_land_km2": 8056.065895814467,
        "slope_fraction_below[0.15]": 1.0,
        "ice_fraction": 0.0,
        "fish_shelf_area": 0.0,
        "fish_deep_area": 0.0,
        "river_channel_area": 0.0,
        "land_slope_fraction_below[0.15]": 1.0,
        "land_slope_fraction_below[0.05]": 0.997998708396118,
    },
    "S4": {
        "node": 19067,
        "node_land_km2": 7157.1226611730945,
        "slope_fraction_below[0.15]": 1.0,
        "ice_fraction": 0.0,
        "fish_shelf_area": 0.0,
        "fish_deep_area": 0.0,
        "river_channel_area": 0.0,
        "land_slope_fraction_below[0.15]": 1.0,
        "land_slope_fraction_below[0.05]": 0.9993166520601393,
    },
    "S5": {
        "node": 16345,
        "node_land_km2": 9181.809214884965,
        "slope_fraction_below[0.15]": 0.9999999999999999,
        "ice_fraction": 0.0,
        "fish_shelf_area": 0.0,
        "fish_deep_area": 0.0,
        "river_channel_area": 0.0,
        "land_slope_fraction_below[0.15]": 0.9999999999999999,
        "land_slope_fraction_below[0.05]": 0.999662135843314,
    },
    "S6": {
        "node": 18239,
        "node_land_km2": 3816.822838963202,
        "slope_fraction_below[0.15]": 1.0,
        "ice_fraction": 0.0,
        "fish_shelf_area": 3469184319.820059,
        "fish_deep_area": 0.0,
        "river_channel_area": 0.0,
        "land_slope_fraction_below[0.15]": 0.5302103083382482,
        "land_slope_fraction_below[0.05]": 0.5302103083382482,
    },
}  # fmt: skip
"""Filled by ``sites-layers`` (:func:`model_site_layers`; ``docs/p7-layer.md`` §2): per site
the nearest node of the P7 mesh (as :func:`model_livestock`), its land (km², the coast at
the site's year) and the values of :data:`MODEL_LAYERS` and :data:`DATA_LAYERS` there at the
site's year (the ``_area`` layers per node, unscaled)."""


def model_site_layers() -> dict[str, Any]:
    """Per site: the values behind :data:`SITE_LAYERS`, from the P7 inputs (``acct-h``'s
    world, the coast at the site's year) and the sub-node terrain product on the P7 mesh."""
    import p7_acct
    import p7_burn
    import p7_swida
    from eranshahr.data import DataPaths
    from eranshahr.data.world import GlobalDataConfig, build_global_products
    from eranshahr.data.world_area import P7_WORLD, SUBGRID_TERRAIN, build_world_area

    inp = p7_acct._inputs()
    paths = DataPaths.default()
    config = dataclasses.replace(P7_WORLD, layers=(SUBGRID_TERRAIN,))
    products = build_global_products(paths, GlobalDataConfig(hyde_layers=()), missing="skip",
                                     progress=None)  # fmt: skip
    terrain = build_world_area(config, paths, missing="skip", products=products).layers
    sc, _ = p7_burn.scenario("acct-h")
    world_layers = sc(inp).layers(inp.base, None)
    mesh = inp.mesh
    mass = _mesh_mass(mesh)
    g = p7_swida._geo()
    out: dict[str, Any] = {}
    for site in sites():
        d = (g["lat"] - site.lat) ** 2 + ((g["lon"] - site.lon) * np.cos(np.radians(site.lat))) ** 2
        n = int(np.argmin(d))
        row: dict[str, float] = {"node": n}
        lf_layer = world_layers["land_fraction"]
        lf = float(np.asarray(lf_layer.sample(site.year, mesh.nodes).values)[n])
        row["node_land_km2"] = lf * float(mass[n]) / 1e6
        for name in MODEL_LAYERS + DATA_LAYERS:
            layer = world_layers[name] if name in world_layers else terrain[name]
            row[name] = float(np.asarray(layer.sample(site.year, mesh.nodes).values)[n])
        out[site.name] = row
    return out


def _mesh_mass(mesh: Any) -> np.ndarray:
    return np.asarray(World(mesh, LayerSet.of(ConstantLayer("land_fraction", 1.0)), {}, ()).mass)


def site_layer_values(site: Site, layers: str, land_km2: float) -> dict[str, float]:
    """The non-climate layers of ``site`` under ``layers`` (:data:`LAYERS`) for a settlement
    on ``land_km2``: ``{}`` for ``"none"``; otherwise :data:`SITE_LAYERS` (the ``_area`` layers
    scaled to the settlement's land) and the P7 world's ``crop_availability[*]`` constants.
    A layer the site lacks raises (an absent layer is not read as "usable everywhere")."""
    from eranshahr.data.crop_ranges import CROPS_1CE
    from eranshahr.systems.livelihoods_world import crop_layer

    if layers not in LAYERS:
        raise ValueError(f"layers must be one of {LAYERS}, got {layers!r}")
    if layers == "none":
        return {}
    row = SITE_LAYERS.get(site.name)
    names = MODEL_LAYERS + (DATA_LAYERS if layers == "data" else ())
    if row is None or any(k not in row or not np.isfinite(row[k]) for k in names):
        raise KeyError(f"{site.name}: no data for the layers {names} (docs/p7-layer.md §3)")
    scale = land_km2 / row["node_land_km2"] if row["node_land_km2"] > 0 else 0.0
    out = {k: float(row[k]) * (scale if k.endswith("_area") else 1.0) for k in names}
    for crop in CROPS_1CE.crops:  # P7Foragers.layers: no crops, herds, fly or qanats
        out[crop_layer(crop)] = float(crop == "inhabited")
    return out


def site_settlement(site: Site, lgp_cap: bool = False, livestock: bool = False,
                    layers: str = "data") -> tuple[Settlement, dict[str, float]]:  # fmt: skip
    """The settlement of ``site`` (``docs/p7-ret.md`` §7.2), with herds (the ``livestock``
    key known) if ``livestock`` and the non-climate layers ``layers`` (:data:`LAYERS`)."""
    clim = site_climate(site.lat, site.lon, site.year)
    land_km2 = float(np.pi * 25.0)
    layers_ = {**site_layer_values(site, layers, land_km2), **clim}
    if site.open_land:
        layers_["swida_open_share"] = 1.0
    bud = BudgetParams(land_share=LAND_SHARE, clearing=_clearing(site.open_land),
                       season_layer="lgp_days" if lgp_cap else None)  # fmt: skip
    keys = (site.key, "livestock") if livestock else (site.key,)
    sett = Settlement(keys, land_km2=land_km2, t0=site.year, budget=bud,
                      climate=layers_)  # fmt: skip
    return sett, clim


SITE_POLICIES = ("open-loop", "closed-loop-base")
SITE_DELTAS = (10.0, 100.0, 1000.0)


def verdicts(g: Mapping[str, float]) -> dict[str, str]:
    """Rules A and B of ``docs/p7-ret.md`` §7.3 on the ``G`` of one move."""
    vals = [g[f"T=29,b={b}"] for b in BETAS]
    a = "entry" if all(v > 0 for v in vals) else ("no entry" if all(v <= 0 for v in vals)
                                                  else "undecided")  # fmt: skip
    b = "entry" if g["T=29,b=1.0"] > 0 else "no entry"
    return {"A": a, "B": b}


def run_sites(herds: str = "none", policies: Sequence[str] = SITE_POLICIES,
              caps: Sequence[bool] = (False, True),
              layers: str = "data") -> dict[str, Any]:  # fmt: skip
    """``docs/p7-ret.md`` §7 (``herds="none"``, the default policies and caps) or
    ``docs/p7-entry.md`` §3 (herds where the model has livestock or everywhere; the
    candidates' policies)."""
    out: dict[str, Any] = {"sites": {}, "herds": herds, "policies": list(policies),
                           "layers": layers}  # fmt: skip
    for site in sites():
        for cap in caps:
            herd = site_herds(site, herds)
            sett, clim = site_settlement(site, cap, herd, layers)
            crop = SITE_CROP[site.key]
            x0 = sett.virgin(base_shares(sett, crop, 0.0), (0.1, 0.1))
            u = allocation(x0, sett.farm)
            other = max((k for k in NAMES if not CROP_ROW[NAMES.index(k)]), key=lambda k: u[k])
            moves = {"joint(1/3)": (other, {"clear": 1 / 3, "maint": 1 / 3, crop: 1 / 3})}
            res = compare(sett, x0, moves, SITE_DELTAS, policies)
            rows = {}
            for pol in policies:
                for d in SITE_DELTAS:
                    v = res["policies"][pol]["moves"][f"joint(1/3)|{d:g}"]
                    rows[f"{pol}|{d:g}"] = (
                        None
                        if v is None
                        else {
                            "G": v["G"],
                            "verdict": verdicts(v["G"]),
                            "year0": v["path"]["year0"],
                            "crop_share": v["path"]["crop_share"],
                        }
                    )
            out["sites"][f"{site.name}|cap={cap}"] = {
                "site": dataclasses.asdict(site), "climate": clim, "other": other,
                "livestock": herd, "base": res["policies"][policies[0]]["base"],
                "base_by_policy": {p: res["policies"][p]["base"] for p in policies},
                "rows": rows}  # fmt: skip
    return out


def cmd_sites(args: argparse.Namespace) -> None:
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(out)
    a = time.perf_counter()
    pols = tuple(args.policies.split(",")) if args.policies else SITE_POLICIES
    caps = (False,) if args.no_cap_runs else (False, True)
    res = run_sites(args.herds, pols, caps, args.layers)
    res["seconds"] = time.perf_counter() - a
    out.write_text(json.dumps(res, indent=1, default=float))
    print(out, f"{res['seconds']:.0f} s")


def entry_judgement(sett: Settlement, crop: str, x0: Mapping[str, Any]) -> dict[str, Any]:
    """``docs/p7-entry.md`` §6: the entry mechanism's own judgement (candidate A,
    :func:`eranshahr.systems.entry.judge`) of the settlement in ``x0``: ``G`` of every crop it
    judged (both proportions, every ``β``), rules A and B on the chosen proportions of the
    site's crop ``crop``, and the crop the mechanism would let enter (rule A)."""
    from eranshahr.engine import Simulation
    from eranshahr.systems import ProductionSystem
    from eranshahr.systems.entry import EntryParams, verdict

    assert sett.budget is not None
    s = dataclasses.replace(sett, budget=dataclasses.replace(sett.budget, entry=EntryParams()))
    prod = ProductionSystem(s.params())
    systems = [FixedKnowledge(s.keys), FixedTools(s.iron), prod]
    sim = Simulation(s.world(), systems, t0=s.t0, t1=s.t0 + 1.0, seed=0, initial=dict(x0))
    a = time.perf_counter()
    sim.run()
    seconds = time.perf_counter() - a  # the year with the judgement (docs/p7-layer.md §4 6)
    res = prod.entry_record.get(0)
    if res is None:
        return {"judged": False, "seconds": seconds}
    k = NAMES.index(crop)
    out: dict[str, Any] = {
        "judged": True,
        "seconds": seconds,
        "judged_nodes": len(prod.entry_record),
        "G": {NAMES[r]: {q: {str(b): g for b, g in v.items()} for q, v in d.items()}
              for r, d in res["G"].items()},
        "entered": None if res["crop"] is None else NAMES[res["crop"]],
        "q": res["q"],
    }  # fmt: skip
    if k in res["G"]:
        ratio = res["ratio"][k]
        g = res["G"][k][ratio]
        out["site_crop"] = {"ratio": ratio, "G": {str(b): v for b, v in g.items()},
                            "verdict": {"A": verdict(g, "A"), "B": verdict(g, "B")}}  # fmt: skip
    return out


def entry_decomposition(sett: Settlement, crop: str, x0: Mapping[str, Any]) -> dict[str, Any]:
    """``docs/p7-layer.md`` §4 2: the mechanism's judgement of ``x0`` (:func:`entry_judgement`)
    with every path of the representative settlement recorded year by year (node 0's output
    and person-days of each livelihood), and for each judged crop and proportions ``ΔQ_T`` of
    each livelihood over ``D`` (its term of ``G``, kg per person-day; the terms add up to ``G``),
    plus the baseline's year-0 marginal products ``(1 - a_k) Y_k / L_k`` (kg per person-day;
    ``Y = Λ (H / H°)^(1 - a)``, ``a`` the land elasticity), ``Λ``, ``H°`` and ``H / H°``."""
    from eranshahr.systems import entry as entry_mod
    from eranshahr.systems.entry import EntryParams

    rows: list[tuple[np.ndarray, np.ndarray]] = []
    lv0: list[Any] = []
    orig = entry_mod.Representative.step

    def step(self: Any, state: Mapping[str, Any], t: float) -> tuple[dict[str, Any], float]:
        new, y = orig(self, state, t)
        lv = new[LIVELIHOODS]
        lv0.append(lv)
        rows.append((np.asarray(lv.output)[:, 0].copy(), np.asarray(lv.labour)[:, 0] * 100.0))
        return new, y

    entry_mod.Representative.step = step  # type: ignore[method-assign]
    try:
        judged = entry_judgement(sett, crop, x0)
    finally:
        entry_mod.Representative.step = orig  # type: ignore[method-assign]
    if not judged.get("judged"):
        return {"judgement": judged}
    ep = EntryParams()
    t_h = ep.horizon
    work = 100.0
    if len(rows) % t_h:
        raise RuntimeError(f"{len(rows)} recorded years, not a multiple of T = {t_h}")
    chunks = [rows[i : i + t_h] for i in range(0, len(rows), t_h)]
    out_b = np.stack([r[0] for r in chunks[0]])  # (T, K)
    days_b = np.stack([r[1] for r in chunks[0]])
    judged_crops = list(judged["G"])  # table order, as judge()
    labels = [(c, q) for c in judged_crops for q in ep.ratios]
    per_node = 1 + len(labels)  # every node of the harness mesh is judged; node 0 first
    if len(chunks) != per_node * int(judged["judged_nodes"]):
        raise RuntimeError(f"{len(chunks)} paths for {judged['judged_nodes']} nodes x {per_node}")
    chunks = chunks[:per_node]
    from eranshahr.systems import ProductionSystem

    alpha = np.asarray(ProductionSystem(sett.params()).alpha, dtype=np.float64)
    paths: dict[str, Any] = {}
    for (c, q), ch in zip(labels, chunks[1:], strict=True):
        out_e = np.stack([r[0] for r in ch])
        days_e = np.stack([r[1] for r in ch])
        terms = {}
        for b in ep.betas:
            disc = b ** np.arange(t_h)
            d_q = ((out_e - out_b) * disc[:, None]).sum(axis=0) / work
            terms[str(b)] = {nm: float(d_q[k]) for k, nm in enumerate(NAMES) if d_q[k] != 0}
        paths[f"{c}|{q}"] = {
            "terms": terms,
            "output_entry": out_e.tolist(),
            "days_entry": days_e.tolist(),
        }
    y0 = out_b[0]
    d0 = days_b[0]
    mp = {nm: float((1.0 - alpha[k]) * y0[k] / d0[k]) for k, nm in enumerate(NAMES) if d0[k] > 0}
    first = lv0[0]  # the baseline's year 0 at node 0
    lam0 = np.asarray(first.potential)[:, 0]
    ref0 = np.asarray(first.reference)[:, 0]
    lab0 = np.asarray(first.labour)[:, 0]
    pressure = {nm: {"potential": float(lam0[k]), "reference_days": float(ref0[k]) * work,
                     "H_over_Href": float(lab0[k] / ref0[k]) if ref0[k] > 0 else None}
                for k, nm in enumerate(NAMES) if lam0[k] > 0}  # fmt: skip
    ap = {nm: float(y0[k] / d0[k]) for k, nm in enumerate(NAMES) if d0[k] > 0}
    return {
        "judgement": judged,
        "names": list(NAMES),
        "alpha": {nm: float(alpha[k]) for k, nm in enumerate(NAMES)},
        "output_base": out_b.tolist(),
        "days_base": days_b.tolist(),
        "marginal_product_year0": mp,
        "potential_year0": pressure,
        "average_product_year0": ap,
        "paths": paths,
    }


def run_entry_decomposition(names: Sequence[str], herds: str = "model",
                            layers: str = "data") -> dict[str, Any]:  # fmt: skip
    """:func:`entry_decomposition` at the sites ``names`` (no growing-period cap)."""
    out: dict[str, Any] = {"sites": {}, "herds": herds, "layers": layers}
    for site in sites():
        if site.name not in names:
            continue
        herd = site_herds(site, herds)
        sett, clim = site_settlement(site, False, herd, layers)
        crop = SITE_CROP[site.key]
        x0 = sett.virgin(base_shares(sett, crop, 0.0), (0.1, 0.1))
        dec = entry_decomposition(sett, crop, x0)
        out["sites"][site.name] = {"site": dataclasses.asdict(site), "climate": clim,
                                   "livestock": herd, "decomposition": dec}  # fmt: skip
    return out


def cmd_entry_decomposition(args: argparse.Namespace) -> None:
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(out)
    a = time.perf_counter()
    res = run_entry_decomposition(args.sites.split(","), args.herds, args.layers)
    res["seconds"] = time.perf_counter() - a
    out.write_text(json.dumps(res, indent=1, default=float))
    print(out, f"{res['seconds']:.0f} s")


def run_sites_entry(herds: str = "model", caps: Sequence[bool] = (False, True),
                    layers: str = "data") -> dict[str, Any]:  # fmt: skip
    """``docs/p7-entry.md`` §6: the mechanism's judgement at every site (crop enterprise 0)."""
    out: dict[str, Any] = {"sites": {}, "herds": herds, "layers": layers}
    for site in sites():
        for cap in caps:
            herd = site_herds(site, herds)
            sett, clim = site_settlement(site, cap, herd, layers)
            crop = SITE_CROP[site.key]
            x0 = sett.virgin(base_shares(sett, crop, 0.0), (0.1, 0.1))
            out["sites"][f"{site.name}|cap={cap}"] = {
                "site": dataclasses.asdict(site), "climate": clim, "livestock": herd,
                "entry": entry_judgement(sett, crop, x0)}  # fmt: skip
    return out


def cmd_sites_entry(args: argparse.Namespace) -> None:
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(out)
    a = time.perf_counter()
    res = run_sites_entry(args.herds, layers=args.layers)
    res["seconds"] = time.perf_counter() - a
    out.write_text(json.dumps(res, indent=1, default=float))
    print(out, f"{res['seconds']:.0f} s")


def cmd_livestock(args: argparse.Namespace) -> None:
    res = model_livestock()
    print(json.dumps(res, indent=1))
    got = {k: v["known"] for k, v in res.items()}
    if got != dict(SITE_LIVESTOCK):
        raise SystemExit(f"SITE_LIVESTOCK differs from {SITE_LIVESTOCK_RUN}: {got}")


def cmd_site_layers(args: argparse.Namespace) -> None:
    res = model_site_layers()
    print(json.dumps(res, indent=1))
    if args.print:
        return
    bad = {}
    for s, row in res.items():
        for k, v in row.items():
            want = SITE_LAYERS.get(s, {}).get(k)
            if want is None or not np.isclose(v, want, rtol=1e-9, atol=0.0):
                bad[f"{s}/{k}"] = (v, want)
    if bad:
        raise SystemExit(f"SITE_LAYERS differs from the P7 inputs: {bad}")


def cmd_grid(args: argparse.Namespace) -> None:
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(out)
    a = time.perf_counter()
    res = run_grid()
    res["seconds"] = time.perf_counter() - a
    out.write_text(json.dumps(res, indent=1, default=float))
    print(out, f"{res['seconds']:.0f} s")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("grid")
    g.add_argument("out")
    g.set_defaults(func=cmd_grid)
    st = sub.add_parser("sites")
    st.add_argument("out")
    st.add_argument("--herds", choices=HERDS, default="none")
    st.add_argument("--policies", default="", help="comma-separated (default: §7's two)")
    st.add_argument("--no-cap-runs", action="store_true", help="skip the growing-period cap")
    st.add_argument("--layers", choices=LAYERS, default="data", help=LAYERS_HELP)
    st.set_defaults(func=cmd_sites)
    se = sub.add_parser("sites-entry")
    se.add_argument("out")
    se.add_argument("--herds", choices=HERDS, default="model")
    se.add_argument("--layers", choices=LAYERS, default="data", help=LAYERS_HELP)
    se.set_defaults(func=cmd_sites_entry)
    lv = sub.add_parser("sites-livestock")
    lv.set_defaults(func=cmd_livestock)
    sl = sub.add_parser("sites-layers")
    sl.add_argument("--print", action="store_true", help="print the table, do not compare")
    sl.set_defaults(func=cmd_site_layers)
    ed = sub.add_parser("entry-decomposition")
    ed.add_argument("out")
    ed.add_argument("--sites", default="S5", help="comma-separated site names")
    ed.add_argument("--herds", choices=HERDS, default="model")
    ed.add_argument("--layers", choices=LAYERS, default="data")
    ed.set_defaults(func=cmd_entry_decomposition)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
