"""G6 expansion diagnosis (``docs/g6-expansion-diagnosis.md``): small instrumented and
ablation ensembles of the global model mode. Nothing in ``src/`` or ``scenarios/`` changes:
each variant is a subclass in this script (parameter overrides, one recording subclass of
the border model, one overridden method for the army split). Not fits: each variant turns
one mechanism on or off to see whether it is a cause.

    uv run python scripts/g6_diag_run.py trace   [--n 8] [--workers 4]
    uv run python scripts/g6_diag_run.py nocap   [--n 8]
    uv run python scripts/g6_diag_run.py capital [--n 8]
    uv run python scripts/g6_diag_run.py split   [--n 8]

Variants (output ``data/cache/runs/g6-diag-<variant>``, seeds ``0..n-1``):

- ``trace``: ``WorldModelled`` unchanged, plus the table ``diag_fronts`` (each war, side
  and year: the side's strength, fitness, wars, its potential and the enemy's on the front
  it attacks, the supply factor ``exp(-c/λ)`` there from its nearest held city (the model's
  rule) and from its capital) and ``diag_shares`` (each polity at war and year: its number
  of wars ``k``, field share ``c`` and army share ``min(c, 1/k)``). Recording only: the run
  is the same as ``g6-r3``'s members of the same seeds (checked by the diagnosis script).
- ``nocap``: every polity's ``mobilization`` 1.0 (soldiers = state grain / soldier cost:
  the 1 % of population cap removed).
- ``capital``: the potential (supply) comes from the capital's unit only, not from every
  held city (a loss-of-strength gradient from the capital; the model's rule when the
  polity does not hold its capital).
- ``split``: each army is ``field_share / k`` of the polity's strength (``k`` its wars)
  instead of ``min(field_share, 1/k)``: a polity at war on several fronts divides the
  same field force.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from types import MappingProxyType
from typing import Any, ClassVar

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT, ROOT / "scripts"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import numpy as np  # noqa: E402

from eranshahr.analysis import run_ensemble  # noqa: E402
from eranshahr.data import DataPaths  # noqa: E402
from eranshahr.engine.output import TableSpec  # noqa: E402
from eranshahr.engine.system import System, SystemContext, param  # noqa: E402
from eranshahr.scenario.dsl import Params  # noqa: E402
from eranshahr.state.borders import PolityState  # noqa: E402
from eranshahr.systems import BorderModel, BorderModelParams, PolitySystem, WarSystem  # noqa: E402
from eranshahr.systems.border_model import supply_costs  # noqa: E402
from scenarios.world import WorldBaseline, WorldMembers  # noqa: E402
from scenarios.world_borders import POLITY_PROPERTIES  # noqa: E402
from scenarios.world_model import WORLD_ONSET_PARAMS, WorldModelledPreHolding  # noqa: E402

SNAP = (0.5, 100.5, 200.5)
SNAP_VARS = ("population", "food_ratio")


class TracedBorderModel(BorderModel):
    """:class:`BorderModel` that also records ``diag_fronts`` and ``diag_shares`` (module
    docstring). Reads only: no draw, no state change (the cost caches give the same
    values)."""

    tables = MappingProxyType(
        {
            **BorderModel.tables,
            "diag_fronts": TableSpec(("t", "war", "side")),
            "diag_shares": TableSpec(("t", "polity")),
        }
    )
    split: bool = False
    capital_only: bool = False

    def _cost(self, ctx: SystemContext, state: PolityState, polity: Any, kind: str) -> Any:
        """With ``capital_only``: the internal route cost from the capital unit's graph
        node only (the polity's other held cities are no sources); the model's rule
        without a capital or when the polity does not hold it."""
        seat = self._seat.get(polity)
        if (
            not self.capital_only
            or kind != "internal"
            or seat is None
            or state.controller.get(seat) != polity
        ):
            return super()._cost(ctx, state, polity, kind)
        key = (id(ctx.graph), seat)
        hit = self._cap_costs.get(key)
        if hit is not None and hit[0] is ctx.graph:
            return hit[1]
        out = supply_costs(ctx.graph, [self._places(ctx, state).node[seat]], [0.0])
        if len(self._cap_costs) > 256:
            self._cap_costs.clear()
        self._cap_costs[key] = (ctx.graph, out)
        return out

    def _reset(self) -> None:
        super()._reset()
        self._cap_costs: dict[Any, Any] = {}

    def _field_share(self, state: PolityState, polity: Any) -> float:
        c = super()._field_share(state, polity)
        if not self.split:
            return c
        t = self._crisis_now
        k = len(
            [
                w
                for w in self._active_wars(t)  # type: ignore[arg-type]
                if polity in w.sides and set(w.sides) <= set(state.active)
            ]
        )
        return c / max(k, 1)

    def _army_campaigns(self, ctx: SystemContext, state: PolityState) -> Any:
        self._trace_fronts(ctx, state)
        out = super()._army_campaigns(ctx, state)
        for s_, a in sorted(self._army_share.items(), key=lambda kv: str(kv[0])):
            k = sum(
                1
                for w in self._active_wars(ctx.t)
                if s_ in w.sides and set(w.sides) <= set(state.active)
            )
            ctx.record(
                "diag_shares",
                polity=str(s_),
                wars=k,
                field=self._field.get(s_, math.nan),
                army_share=a,
            )
        return out

    def _trace_fronts(self, ctx: SystemContext, state: PolityState) -> None:
        t = ctx.t
        active = set(state.active)
        wars = [w for w in self._active_wars(t) if set(w.sides) <= active]
        if not wars:
            return
        strength = self._strengths(ctx)
        places = self._places(ctx, state)
        lam = float(param(self.params.lambda_logistics))
        people = self._totals(ctx, state, "population")
        n_wars: dict[Any, int] = {}
        for w in wars:
            for s_ in w.sides:
                n_wars[s_] = n_wars.get(s_, 0) + 1
        cap_cost: dict[Any, np.ndarray] = {}
        for w in wars:
            sides = {s_: self._members(state, s_, t) for s_ in w.sides}
            sets = {s_: set(m) for s_, m in sides.items()}
            for x, y in (w.sides, w.sides[::-1]):
                # the units of y that x attacks: held by y next to a unit x holds
                front = self._front(state, sets[x], sets[y], self._entries(x))
                if not front:
                    continue
                nodes = np.array([places.node[u] for u in front], dtype=np.intp)
                px = self._potential(ctx, state, sides[x], nodes, strength)[0]
                py = self._potential(ctx, state, sides[y], nodes, strength)[0]
                c_int = self._cost(ctx, state, x, "internal")[nodes]
                if x not in cap_cost:
                    seat = self._seat.get(x)
                    cap_cost[x] = (
                        supply_costs(ctx.graph, [places.node[seat]], [0.0])
                        if seat is not None
                        else np.full(ctx.graph.n_nodes, math.inf)
                    )
                c_cap = cap_cost[x][nodes]
                ctx.record(
                    "diag_fronts",
                    war=w.name,
                    side=str(x),
                    enemy=str(y),
                    civil=self._is_civil(w),
                    n_front=len(front),
                    strength=float(strength.get(x, 0.0)),
                    strength_enemy=float(strength.get(y, 0.0)),
                    fitness=float(self.fitness(x)),
                    fitness_enemy=float(self.fitness(y)),
                    people=float(people.get(x, 0.0)),
                    people_enemy=float(people.get(y, 0.0)),
                    wars=n_wars.get(x, 0),
                    wars_enemy=n_wars.get(y, 0),
                    pot=float(px.mean()),
                    pot_enemy=float(py.mean()),
                    supply_nearest=float(np.exp(-c_int / lam).mean()),
                    supply_capital=float(np.exp(-c_cap / lam).mean()),
                    cost_nearest_km=float(np.median(c_int) / 1e3),
                    cost_capital_km=float(np.median(c_cap) / 1e3),
                )


class Traced(WorldModelledPreHolding):
    """``WorldModelled`` with :class:`TracedBorderModel` (recording only); no holding
    (``WorldModelledPreHolding``: the model of the diagnosis runs, before 2026-12-18)."""

    split: ClassVar[bool] = False
    capital_only: ClassVar[bool] = False
    mobilization: ClassVar[float | None] = None
    model_params: ClassVar[BorderModelParams] = BorderModelParams(**WORLD_ONSET_PARAMS)

    def __init__(self, inputs: Any = None, **kw: Any) -> None:
        super().__init__(inputs, **kw)
        m = type(self).mobilization
        if m is not None and inputs is not None:
            pols = self.history()._polities()
            self.properties = {p: {**POLITY_PROPERTIES, "mobilization": m} for p in pols}

    def systems(self, p: Params) -> Sequence[System | str]:
        base = WorldBaseline.systems(self, p)
        if self.inputs is None:
            return base
        sp = self.system_params(p)
        borders = TracedBorderModel(
            self.border_params(p),
            plan=self.history().plan(self.properties),
            until=self.until,
            suppress=self.suppress,
        )
        borders.split = type(self).split
        borders.capital_only = type(self).capital_only
        out: list[System | str] = [borders, *base, PolitySystem(sp["polity"])]
        if type(self).war_pressure:
            out.append(WarSystem(sp["war"]))
        return tuple(out)


class NoCap(Traced):
    """Every polity's ``mobilization`` 1.0: soldiers = state grain / soldier cost."""

    mobilization: ClassVar[float | None] = 1.0


class CapitalSupply(Traced):
    """Supply from the capital's unit only: the potential's route cost from the capital
    unit's node (``TracedBorderModel.capital_only``), not from every held city."""

    capital_only: ClassVar[bool] = True


class Split(Traced):
    """Each army ``field_share / k`` of the polity's strength (``k`` wars)."""

    split: ClassVar[bool] = True


VARIANTS: dict[str, type[Traced]] = {
    "trace": Traced,
    "nocap": NoCap,
    "capital": CapitalSupply,
    "split": Split,
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("variant", choices=sorted(VARIANTS))
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    out = DataPaths.default().cache_dir("runs", f"g6-diag-{args.variant}")
    out.mkdir(parents=True, exist_ok=True)
    factory = WorldMembers(
        VARIANTS[args.variant], snapshot_times=SNAP, snapshot_variables=SNAP_VARS
    )
    t0 = time.perf_counter()
    secs: dict[int, float] = {}

    def progress(seed: int, s: float) -> None:
        secs[seed] = s
        print(
            f"[{time.perf_counter() - t0:7.1f}s] {args.variant} member {seed} done in {s:.1f}s",
            flush=True,
        )

    run_ensemble(factory, range(args.n), out / "members", workers=args.workers, progress=progress)
    info = {"variant": args.variant, "members": args.n, "workers": args.workers,
            "wall_seconds": time.perf_counter() - t0, "member_seconds": secs,
            "doc": VARIANTS[args.variant].__doc__}  # fmt: skip
    (out / "run_info.json").write_text(json.dumps(info, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
