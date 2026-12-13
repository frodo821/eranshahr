"""The year's per-node kernels with the current numpy code: production (livelihood output,
the labour-share transition, deductions, rent, provisioning, granaries, food), the food
capacity and demography (vital rates, famine and war mortality). The eranshahr functions
are called as they are; the glue repeats ``ProductionSystem.run`` and
``DemographySystem.run`` line for line (checked against the recorded run in
``bench.py``). The non-kernel parts are inputs: the land potentials, the city room and
the provisioning accessibility, the harvest factors, war pressure and epidemics."""

from __future__ import annotations

from typing import Any

import numpy as np

import eranshahr.systems.production as prod
from eranshahr.systems.demography import DemographyParams, vital_rates

CROPS = [prod.NAMES.index(k) for k in ("rain", "canal", "stream", "qanat")]
HERDS = [prod.NAMES.index(k) for k in ("pastoral", "transhumant")]


def potentials(rec: Any, y_max: float, offtake: float) -> tuple[Any, Any]:
    """The gross potentials and reference labour at ``y_max`` and the pastoral offtake
    (both enter linearly: the crop rows scale with ``y_max``, the herds' potential and
    reference labour with the offtake)."""
    lam = np.array(rec["gross_lam"], dtype=np.float64)
    ref = np.array(rec["ref"], dtype=np.float64)
    lam[CROPS] *= y_max / float(rec["yield_max"])
    g = offtake / float(rec["offtake"])
    lam[HERDS] *= g
    ref[HERDS] *= g
    return lam, ref


def provision(access: Any, rent: Any, demand: Any) -> tuple[Any, Any, Any]:
    """``ProductionSystem.provision`` with the accessibility given."""
    a = access
    pull = demand[:, None] * a
    tot = pull.sum(axis=0)
    split = np.where(tot > 0, pull / np.where(tot > 0, tot, 1.0), 0.0)
    offer = np.clip(rent, 0.0, None)[None, :] * a * split
    offered = offer.sum(axis=1)
    taken = np.minimum(demand, offered)
    scale = np.where(offered > 0, taken / np.where(offered > 0, offered, 1.0), 0.0)
    flow = offer * scale[:, None]
    return flow.sum(axis=0), taken, flow


def production_year(
    rec: Any, prm: dict[str, float], pop: Any, shares: Any, stock0: Any, eps: Any
) -> dict[str, Any]:
    """One year of ``ProductionSystem.run`` from the land potentials on (transitions on)."""
    gross_lam, ref = potentials(rec, prm["yield_max"], prm["offtake"])
    alpha, rates = rec["alpha"], rec["rates"]
    seed_s, fodder_s, loss_s = rec["seed_s"], rec["fodder_s"], rec["loss_s"]
    nu = 1.0 - seed_s - fodder_s - loss_s
    lam = nu[:, None] * gross_lam
    pop = np.clip(pop, 0.0, None)
    n = len(pop)
    need, sigma, s_pu, theta = prm["need"], prm["nonfarm"], prm["town_farmers"], prm["theta"]
    room = rec["room"]
    cap = room.sum(axis=0)
    dwellers = np.minimum(pop, cap)
    frac = np.where(cap > 0, room / np.maximum(cap, 1e-300), 0.0)
    dwellers_of = frac * dwellers[None, :]
    townsfolk = (1.0 - s_pu) * dwellers
    rural = pop - dwellers
    nonfarm = townsfolk + sigma * rural
    farm = s_pu * dwellers + (1.0 - sigma) * rural
    s, _ = prod.labour_transition(shares, lam, ref, alpha, farm, rates, 0.0, 0.0)
    labour = s * farm[None, :]
    next_shares, substeps = prod.labour_transition(
        s, lam, ref, alpha, farm, rates, prm["entry"], float(rec["dt"])
    )
    y = prod.output(lam, ref, alpha, labour)
    y_gross = y / nu[:, None]
    gross = eps[None, :] * y_gross
    lost = loss_s[:, None] * gross
    seed = np.minimum(seed_s[:, None] * y_gross, gross - lost)
    fodder = np.minimum(fodder_s[:, None] * y_gross, gross - lost - seed)
    produced = (gross - lost - seed - fodder).sum(axis=0)
    rent = theta * produced
    local = np.minimum(rent, need * nonfarm)
    unfed = need * nonfarm - local
    town_unfed = np.where(nonfarm > 0, unfed * townsfolk / np.maximum(nonfarm, 1e-300), 0.0)
    of = np.where(dwellers[None, :] > 0, dwellers_of / np.maximum(dwellers, 1e-300)[None, :], 0.0)
    want = of * town_unfed[None, :]
    demand = want.sum(axis=1)
    exports, city_imports, _ = provision(rec["access"], rent - local, demand)
    got = np.where(demand > 0, city_imports / np.maximum(demand, 1e-300), 0.0)
    imports = (want * got[:, None]).sum(axis=0)
    state_grain = rent - local - exports
    spoiled = prm["spoilage"] * stock0
    stock = stock0 - spoiled
    capacity = prm["granary_size"] * need * pop
    stored = np.minimum(state_grain, np.maximum(0.0, capacity - stock))
    stock = stock + stored
    eaten = (1.0 - theta) * produced + local + imports
    demand_food = need * pop
    relief = prm["relief"] * demand_food
    drawn = np.minimum(stock, np.maximum(0.0, relief - eaten))
    stock = stock - drawn
    food = eaten + drawn
    ratio = np.where(demand_food > 0, food / np.maximum(demand_food, 1e-300), 1e9)
    k_food = prod.food_capacity(
        lam,
        ref,
        alpha,
        s,
        pop,
        need,
        imports,
        rent_share=theta,
        nonfarm=sigma,
        town=cap,
        town_farmers=s_pu,
    )
    return {
        "food": food,
        "ratio": ratio,
        "kf": k_food,
        "granary": stock,
        "surplus": state_grain - stored,
        "shares": next_shares,
        "labour": labour,
        "exports": exports,
        "imports": imports,
        "substeps": substeps,
        "n": n,
    }


def demography_year(
    prm: dict[str, float], pop: Any, phi: Any, war: Any, shock: Any, dt: float
) -> Any:
    """``DemographySystem.run``'s population update (outside the spin-up)."""
    p = DemographyParams(
        birth_rate=prm["birth_rate"],
        fertility_elasticity=prm["fert"],
        mortality_elasticity=prm["mort"],
        food_saturation=prm["sat"],
        food_floor=prm["floor"],
    )
    deficit = np.maximum(0.0, 1.0 - phi / prm["famine_threshold"])
    s_f = np.exp(-prm["famine_mortality"] * deficit * dt)
    s_w = np.exp(-prm["war_mortality"] * np.clip(war, 0.0, 1.0) * dt)
    survivors = pop * s_f * s_w * shock
    births, deaths = vital_rates(np.where(pop > 0, phi, 1.0), p)
    return survivors * np.exp((births - deaths) * dt)


def rollout(rec: Any, prm: dict[str, float], eps_years: Any) -> tuple[Any, Any, Any]:
    """Years of production then demography from the recorded state (no exchange,
    migration, trade or polity; war and epidemics as recorded; the land held)."""
    pop, shares, stock = rec["pop"], rec["shares"], rec["stock0"]
    dt = float(rec["dt"])
    for eps in eps_years:
        out = production_year(rec, prm, pop, shares, stock, eps)
        pop = demography_year(prm, pop, out["ratio"], rec["d_war"], rec["d_shock"], dt)
        shares, stock = out["shares"], out["granary"]
    return pop, shares, stock


def params_of(rec: Any) -> dict[str, float]:
    keys = (
        "yield_max",
        "offtake",
        "need",
        "nonfarm",
        "town_farmers",
        "theta",
        "spoilage",
        "granary_size",
        "relief",
        "entry",
        "birth_rate",
        "fert",
        "mort",
        "sat",
        "floor",
        "famine_threshold",
        "famine_mortality",
        "war_mortality",
    )
    return {k: float(rec[k]) for k in keys}


def harvest_factors(rec: Any, rng: np.random.Generator, years: int) -> Any:
    """``ProductionSystem._harvest_factor`` for ``years`` years from ``rng`` (numpy)."""
    sd = float(rec["harvest_sd"])
    z = rng.standard_normal((years, int(rec["n_cells"])))
    return np.exp(sd * z - 0.5 * sd * sd)[:, rec["inverse"]]
