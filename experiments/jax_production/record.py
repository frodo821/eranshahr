"""Record one year's inputs and outputs of the production and demography kernels from the
Sasanian baseline (real data), and the substep statistics of every year before it.

    uv run python experiments/jax_production/record.py [--year 450] [--out year.npz]

Uses eranshahr internals (an experiment, not a script on the public API)."""

from __future__ import annotations

import argparse
import dataclasses
from pathlib import Path
from typing import Any

import numpy as np

import eranshahr.systems.production as prod
from eranshahr.data import DataPaths
from eranshahr.systems.common import GRANARY, LABOUR_SHARES, POPULATION
from eranshahr.systems.demography import DemographySystem
from scenarios.sasanian import Baseline, build, places, simulate

HERE = Path(__file__).parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=float, default=450.0)
    ap.add_argument("--out", type=Path, default=HERE / "year.npz")
    args = ap.parse_args()
    year = args.year
    rec: dict[str, Any] = {}
    stiff_counts: list[int] = []

    transition0 = prod.labour_transition

    def transition(
        shares: Any,
        lam: Any,
        ref: Any,
        alpha: Any,
        labour: Any,
        rates: Any,
        entry: float,
        dt: float,
        **kw: Any,
    ) -> Any:
        out = transition0(shares, lam, ref, alpha, labour, rates, entry, dt, **kw)
        if dt > 0:  # the nodes the stiff group holds (moving, more than one substep)
            s, _ = transition0(shares, lam, ref, alpha, labour, rates, 0.0, 0.0)
            h = np.maximum(labour, 1.0)
            sig = prod.factor_shares(lam, ref, alpha, s, h)
            stiff = rates.max() * np.maximum(1.0, sig / (s + prod.TRANSITION_SHARE_TOL)).max(axis=0)
            need = np.maximum(dt * stiff / prod.TRANSITION_CFL, dt * (rates.max() + entry))
            moving = ((lam > 0) & (ref > 0)).sum(axis=0) >= 2
            stiff_counts.append(int((moving & (need > 1.0 + 1e-9)).sum()))
        return out

    prod.labour_transition = transition

    run0 = prod.ProductionSystem.run

    def run(self: prod.ProductionSystem, ctx: Any) -> Any:
        if abs(ctx.t - year) > 1e-9:
            return run0(self, ctx)
        p = self.params
        pop = np.array(ctx.state[POPULATION], dtype=np.float64)
        shares = np.array(ctx.state[LABOUR_SHARES], dtype=np.float64).T
        stock0 = np.array(ctx.state[GRANARY], dtype=np.float64)
        out = run0(self, ctx)
        memo = self._land_memo
        assert memo is not None
        cities = ctx.world.features.get(p.cities)
        _, _, cost = self._supply_costs(ctx, cities)
        lam_g = prod.param(p.supply_scale)
        with np.errstate(over="ignore", invalid="ignore"):
            access = np.where(np.isfinite(cost), np.exp(-cost / lam_g), 0.0)
        _, _, room = self.towns(ctx)
        cell = prod.param(p.harvest_cell)
        ij = np.floor(ctx.mesh.nodes / cell).astype(np.int64)
        keys, inverse = np.unique(ij, axis=0, return_inverse=True)
        seed_s, fodder_s, loss_s = self.deductions
        # the potentials' dependence on y_max and the pastoral offtake (checked linear)
        scaled = {}
        for field, factor in (("yield_max", 1.1), ("pastoral_offtake", 1.1)):
            other = prod.ProductionSystem(
                dataclasses.replace(p, **{field: prod.param(getattr(p, field)) * factor}),
                name=self.name,
            )
            lam2, ref2, _, _ = other.land(ctx)
            scaled[field] = (np.array(lam2), np.array(ref2))
        live = out["livelihoods"]
        rec.update(
            t=year,
            dt=ctx.dt,
            pop=pop,
            shares=shares,
            stock0=stock0,
            gross_lam=np.array(memo.potential),
            ref=np.array(memo.reference),
            alpha=self.alpha,
            rates=self.rates,
            seed_s=seed_s,
            fodder_s=fodder_s,
            loss_s=loss_s,
            room=np.array(room),
            access=access,
            eps=np.array(out["harvest"].harvest_factor),
            inverse=inverse.reshape(-1),
            n_cells=len(keys),
            harvest_sd=prod.param(p.harvest_sd),
            need=prod.param(p.need),
            nonfarm=prod.param(p.rural_nonfarm),
            town_farmers=prod.param(p.town_farmers),
            theta=prod.param(p.rent_share),
            spoilage=prod.param(p.granary_spoilage),
            granary_size=prod.param(p.granary_size),
            relief=prod.param(p.relief_threshold),
            entry=prod.param(p.entry_rate),
            yield_max=prod.param(p.yield_max),
            offtake=prod.param(p.pastoral_offtake),
            lam_ymax=scaled["yield_max"][0],
            ref_ymax=scaled["yield_max"][1],
            lam_offtake=scaled["pastoral_offtake"][0],
            ref_offtake=scaled["pastoral_offtake"][1],
            out_food=np.array(out["food"].value),
            out_ratio=np.array(out["food_ratio"].value),
            out_kf=np.array(out["food_capacity"].value),
            out_granary=np.array(out["granary"]),
            out_surplus=np.array(out["surplus"].value),
            out_shares=np.array(out["labour_shares"].value).T,
            out_labour=np.array(live.labour),
            out_exports=np.array(live.exports),
            out_imports=np.array(live.imports),
        )
        return out

    prod.ProductionSystem.run = run  # type: ignore[method-assign]

    demo0 = DemographySystem.run

    def demo(self: DemographySystem, ctx: Any) -> Any:
        if abs(ctx.t - year) > 1e-9:
            return demo0(self, ctx)
        p = self.params
        pop = np.array(ctx.state[POPULATION], dtype=np.float64)
        out = demo0(self, ctx)
        s_e = np.ones_like(pop)
        for shock in p.shocks:
            if shock.active(ctx.t):
                s_e[self._shock_mask(ctx, shock)] *= (1.0 - shock.rate) ** ctx.dt
        war = (
            np.array(ctx.state["war_pressure"], dtype=np.float64)
            if "war_pressure" in ctx.state
            else np.zeros_like(pop)
        )
        rec.update(
            d_pop=pop,
            d_phi=np.array(ctx.state["food_ratio"], dtype=np.float64),
            d_war=war,
            d_shock=s_e,
            d_out=np.array(out["population"].value),
            birth_rate=prod.param(p.birth_rate),
            fert=prod.param(p.fertility_elasticity),
            mort=prod.param(p.mortality_elasticity),
            sat=prod.param(p.food_saturation),
            floor=prod.param(p.food_floor),
            famine_threshold=prod.param(p.famine_threshold),
            famine_mortality=prod.param(p.famine_mortality),
            war_mortality=prod.param(p.war_mortality),
            relaxing=float(ctx.t < ctx.t0 + float(prod.param(p.spin_up))),
        )
        return out

    DemographySystem.run = demo  # type: ignore[method-assign]

    paths = DataPaths.default()
    area = build(paths)
    sim = simulate(area, Baseline, seed=1, t1=700.0, places=places(paths))
    sim.run(until=year + 0.5)
    rec["stiff_counts"] = np.array(stiff_counts)
    np.savez_compressed(args.out, **rec)
    print(
        f"recorded year {year}: N = {len(rec['pop'])}, C = {rec['access'].shape[0]}; "
        f"stiff nodes per year: max {max(stiff_counts)}, mean {np.mean(stiff_counts):.1f}"
    )


if __name__ == "__main__":
    main()
