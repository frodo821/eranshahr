"""The kernels of ``kernels_np.py`` in JAX (float64): pure functions of arrays and a
parameter dict, so they jit, vmap over ensemble members and differentiate.

The labour transition keeps the numpy scheme (SSP-RK3, per-node power-of-two substeps,
two groups): the one-substep group is computed for every node and selected; the stiff
nodes (more than one substep, at the largest count among them) are gathered into a
fixed-size block of ``STIFF_CAPACITY`` rows (``jnp.nonzero(size=...)``) and stepped
``TRANSITION_MAX_SUBSTEPS`` times, the steps past their count masked (a ``scan`` with a
fixed trip count, so it differentiates in reverse mode)."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp

import eranshahr.systems.production as prod

jax.config.update("jax_enable_x64", True)

STIFF_CAPACITY = 256
STIFF_LOOP = "cond"
"""How the stiff block takes its substeps: ``"cond"`` (a scan of ``MAX_SUB`` steps, each
a branch; reverse-differentiable; under vmap both branches run), ``"mask"`` (every step
computed, the extra discarded) or ``"while"`` (a loop of the count; forward only)."""
SORTED = False
"""Order the livelihoods by sorting (as numpy) or by pairwise comparisons (faster here)."""
LOWER = jnp.tril(jnp.ones((9, 9), bool), -1).T  # [j, k]: j < k
CROPS = jnp.array([prod.NAMES.index(k) for k in ("rain", "canal", "stream", "qanat")])
HERDS = jnp.array([prod.NAMES.index(k) for k in ("pastoral", "transhumant")])
CFL = prod.TRANSITION_CFL
TOL = prod.TRANSITION_SHARE_TOL
MAX_SUB = prod.TRANSITION_MAX_SUBSTEPS


def potentials(c: dict[str, Any], y_max: Any, offtake: Any) -> tuple[Any, Any]:
    lam = c["gross_lam"]
    ref = c["ref"]
    crop = jnp.zeros(lam.shape[0], bool).at[CROPS].set(True)[:, None]
    herd = jnp.zeros(lam.shape[0], bool).at[HERDS].set(True)[:, None]
    g = offtake / c["offtake0"]
    lam = jnp.where(crop, lam * (y_max / c["yield_max0"]), lam)
    lam = jnp.where(herd, lam * g, lam)
    ref = jnp.where(herd, ref * g, ref)
    return lam, ref


def output(lam: Any, ref: Any, a: Any, h: Any) -> Any:
    ok = (lam > 0) & (ref > 0) & (h > 0)
    y = lam * jnp.power(jnp.where(ok, h / jnp.where(ok, ref, 1.0), 1.0), 1.0 - a[:, None])
    return jnp.where(ok, y, 0.0)


def factor_shares(lam: Any, ref: Any, a: Any, s: Any, h: Any) -> Any:
    a = a[:, None]
    h = h[None, :]
    ok = (lam > 0) & (ref > 0) & (s > 0) & (h > 0)
    log_g = jnp.where(
        ok,
        jnp.log(jnp.where(ok, (1.0 - a) * lam, 1.0))
        + (1.0 - a) * jnp.log(jnp.where(ok, s * h / jnp.where(ok, ref, 1.0), 1.0)),
        -jnp.inf,
    )
    top = log_g.max(axis=0)
    g = jnp.where(ok, jnp.exp(log_g - jnp.where(jnp.isfinite(top), top, 0.0)[None, :]), 0.0)
    tot = g.sum(axis=0)
    return jnp.where(tot > 0, g / jnp.where(tot > 0, tot, 1.0), 0.0)


def admit(shares: Any, lam: Any, ref: Any) -> tuple[Any, Any, Any]:
    """``labour_transition`` with ``dt = 0``: the admitted shares, ``m`` and ``avail``."""
    avail = (lam > 0) & (ref > 0)
    w_ref = jnp.where(avail, ref, 0.0)
    tot_ref = w_ref.sum(axis=0)
    m = jnp.where(tot_ref > 0, w_ref / jnp.where(tot_ref > 0, tot_ref, 1.0), 0.0)
    s = jnp.where(avail, jnp.clip(shares, 0.0, None), 0.0)
    tot = s.sum(axis=0)
    s = jnp.where(tot > 0, s / jnp.where(tot > 0, tot, 1.0), m)
    return s, m, avail


def transition(
    s: Any,
    m: Any,
    avail: Any,
    lam: Any,
    ref: Any,
    a: Any,
    labour: Any,
    r: Any,
    entry: Any,
    dt: float,
) -> tuple[Any, Any, Any]:
    """``labour_transition`` from admitted shares: the new shares, the largest substep
    count and whether the stiff nodes overflowed the block."""
    n = lam.shape[1]
    h = jnp.maximum(labour, 1.0)
    rate = r.max() + entry
    sig = factor_shares(lam, ref, a, s, h)
    stiff = r.max() * jnp.maximum(1.0, sig / (s + TOL)).max(axis=0)
    need = jnp.maximum(dt * stiff / CFL, dt * rate)
    n_sub = 2.0 ** jnp.clip(jnp.ceil(jnp.log2(jnp.maximum(need, 1.0) - 1e-9)), 0, None)
    n_sub = jax.lax.stop_gradient(jnp.minimum(n_sub, MAX_SUB))
    b_row = (1.0 - a)[None, :]
    moving = avail.sum(axis=0) >= 2
    ok = avail.T
    m_s = m.T
    c = jnp.where(
        ok,
        jnp.log(jnp.where(ok, b_row * lam.T, 1.0))
        + b_row * jnp.log(jnp.where(ok, h[:, None] / jnp.where(ok, ref.T, 1.0), 1.0)),
        0.0,
    )
    rates_n = jnp.broadcast_to(r[None, :], ok.shape)

    def rhs(x: Any, c: Any, ok: Any, m_s: Any) -> Any:
        pos = ok & (x > 0)
        lg = jnp.where(pos, c + b_row * jnp.log(jnp.where(pos, x, 1.0)), -jnp.inf)
        top = lg.max(axis=1, keepdims=True)
        g = jnp.where(pos, jnp.exp(lg - jnp.where(jnp.isfinite(top), top, 0.0)), 0.0)
        tot_g = g.sum(axis=1, keepdims=True)
        sg = jnp.where(tot_g > 0, g / jnp.where(tot_g > 0, tot_g, 1.0), 0.0)
        key = jnp.where(x > 0, sg / jnp.where(x > 0, x, 1.0), 0.0)
        if SORTED:
            order = jnp.argsort(key, axis=1, stable=True)
            xs = jnp.take_along_axis(x, order, axis=1)
            ss = jnp.take_along_axis(sg, order, axis=1)
            rs = jnp.take_along_axis(rates_n[: x.shape[0]], order, axis=1)
            below_s = jnp.cumsum(xs, axis=1) - xs
            below_g = jnp.cumsum(ss, axis=1) - ss
            rx, rg = rs * xs, rs * ss
            above_rs = rx.sum(axis=1, keepdims=True) - jnp.cumsum(rx, axis=1)
            above_rg = rg.sum(axis=1, keepdims=True) - jnp.cumsum(rg, axis=1)
            ds = rs * (ss * below_s - xs * below_g) + ss * above_rs - xs * above_rg
            d = jnp.take_along_axis(ds, jnp.argsort(order, axis=1), axis=1)
            return d + entry * (m_s - x)
        # the same order by comparisons, no sort: j is below k when its key is smaller
        # (ties by index, as the stable sort); the sums below and above by masks
        kj, kk = key[:, :, None], key[:, None, :]
        below = (kj < kk) | ((kj == kk) & LOWER[None])  # (N, j, k): j below k
        bf = below.astype(x.dtype)
        below_s = jnp.einsum("nj,njk->nk", x, bf)
        below_g = jnp.einsum("nj,njk->nk", sg, bf)
        above_rs = jnp.einsum("nk,njk->nj", r[None, :] * x, bf)  # Σ over k above j
        above_rg = jnp.einsum("nk,njk->nj", r[None, :] * sg, bf)
        ds = r[None, :] * (sg * below_s - x * below_g) + sg * above_rs - x * above_rg
        return ds + entry * (m_s - x)

    def step(x: Any, hs: Any, c: Any, ok: Any, m_s: Any) -> Any:
        x1 = x + hs * rhs(x, c, ok, m_s)
        x2 = 0.75 * x + 0.25 * (x1 + hs * rhs(x1, c, ok, m_s))
        x = x / 3.0 + 2.0 / 3.0 * (x2 + hs * rhs(x2, c, ok, m_s))
        return jnp.where(ok, jnp.maximum(x, 0.0), 0.0)

    x0 = s.T
    one = step(x0, dt, c, ok, m_s)
    out = jnp.where((moving & (n_sub == 1))[:, None], one, x0)
    stiff_mask = moving & (n_sub > 1)
    count = stiff_mask.sum()
    (idx,) = jnp.nonzero(stiff_mask, size=STIFF_CAPACITY, fill_value=n)
    n_max = jnp.where(stiff_mask, n_sub, 1.0).max()
    hs = dt / n_max
    g_c, g_ok, g_m = c[idx.clip(0, n - 1)], ok[idx.clip(0, n - 1)], m_s[idx.clip(0, n - 1)]

    xg = x0[idx.clip(0, n - 1)]
    if STIFF_LOOP == "while":  # as many substeps as needed (forward only, no reverse grad)
        xs = jax.lax.fori_loop(0, n_max.astype(int), lambda _, x: step(x, hs, g_c, g_ok, g_m), xg)
    else:

        def sub(x: Any, j: Any) -> tuple[Any, None]:
            if STIFF_LOOP == "cond":  # a branch: skipped steps cost nothing (but under vmap)
                x = jax.lax.cond(j < n_max, lambda x: step(x, hs, g_c, g_ok, g_m), lambda x: x, x)
            else:  # "mask": every step computed, the extra ones discarded
                x = jnp.where(j < n_max, step(x, hs, g_c, g_ok, g_m), x)
            return x, None

        xs, _ = jax.lax.scan(sub, xg, jnp.arange(MAX_SUB))
    out = out.at[idx].set(xs, mode="drop")
    out = out.T
    tot = out.sum(axis=0)
    out = jnp.where(tot > 0, out / jnp.where(tot > 0, tot, 1.0), 0.0)
    return out, n_sub.max(), count > STIFF_CAPACITY


def provision(access: Any, rent: Any, demand: Any) -> tuple[Any, Any]:
    a = access
    pull = demand[:, None] * a
    tot = pull.sum(axis=0)
    split = jnp.where(tot > 0, pull / jnp.where(tot > 0, tot, 1.0), 0.0)
    offer = jnp.clip(rent, 0.0, None)[None, :] * a * split
    offered = offer.sum(axis=1)
    taken = jnp.minimum(demand, offered)
    scale = jnp.where(offered > 0, taken / jnp.where(offered > 0, offered, 1.0), 0.0)
    return (offer * scale[:, None]).sum(axis=0), taken


def food_capacity(
    lam: Any,
    ref: Any,
    a: Any,
    s: Any,
    pop: Any,
    need: Any,
    imp: Any,
    theta: Any,
    sigma: Any,
    u: Any,
    s_pu: Any,
    steps: int = 3,
) -> Any:
    a = a[:, None]
    ok = (lam > 0) & (ref > 0) & (s > 0)
    base = jnp.where(
        ok,
        jnp.log(jnp.where(ok, lam, 1.0))
        + (1.0 - a) * jnp.log(jnp.where(ok, s / jnp.where(ok, ref, 1.0), 1.0)),
        -jnp.inf,
    )

    def food(p: Any) -> tuple[Any, Any]:
        inside = p < u
        dwell = jnp.where(inside, p, u)
        h = s_pu * dwell + (1.0 - sigma) * (p - dwell)
        dh = jnp.where(inside, s_pu, 1.0 - sigma) * p
        log_h = jnp.log(jnp.maximum(h, 1e-300))[None, :]
        y_k = jnp.where(ok, jnp.exp(jnp.minimum(base + (1.0 - a) * log_h, 700.0)), 0.0)
        y = y_k.sum(axis=0)
        dy = ((1.0 - a) * y_k).sum(axis=0) * dh / jnp.maximum(h, 1e-300)
        nf = need * (p - h)
        covered = theta * y >= nf
        f = (1.0 - theta) * y + jnp.where(covered, nf, theta * y) + imp
        df = (1.0 - theta) * dy + jnp.where(covered, need * (p - dh), theta * dy)
        return f, df

    x = jnp.log(jnp.maximum(pop, 1.0))
    for _ in range(steps):
        p = jnp.exp(x)
        f, df = food(p)
        pos = f > 0
        beta = jnp.where(pos, df / jnp.where(pos, f, 1.0), 0.0)
        log_phi = jnp.where(pos, jnp.log(jnp.where(pos, f, 1.0) / (need * p)), 0.0)
        x = x + jnp.clip(log_phi / jnp.maximum(1.0 - beta, 0.05), -20.0, 20.0)
    f, _ = food(jnp.exp(x))
    return jnp.where(f > 0, jnp.exp(x), 0.0)


def production_year(
    c: dict[str, Any],
    prm: dict[str, Any],
    pop: Any,
    shares: Any,
    stock0: Any,
    eps: Any,
    with_capacity: bool = True,
) -> dict[str, Any]:
    gross_lam, ref = potentials(c, prm["yield_max"], prm["offtake"])
    alpha, rates = c["alpha"], c["rates"]
    seed_s, fodder_s, loss_s = c["seed_s"], c["fodder_s"], c["loss_s"]
    nu = 1.0 - seed_s - fodder_s - loss_s
    lam = nu[:, None] * gross_lam
    pop = jnp.clip(pop, 0.0, None)
    need, sigma, s_pu, theta = prm["need"], prm["nonfarm"], prm["town_farmers"], prm["theta"]
    room = c["room"]
    cap = room.sum(axis=0)
    dwellers = jnp.minimum(pop, cap)
    frac = jnp.where(cap > 0, room / jnp.maximum(cap, 1e-300), 0.0)
    dwellers_of = frac * dwellers[None, :]
    townsfolk = (1.0 - s_pu) * dwellers
    rural = pop - dwellers
    nonfarm = townsfolk + sigma * rural
    farm = s_pu * dwellers + (1.0 - sigma) * rural
    s, m, avail = admit(shares, lam, ref)
    labour = s * farm[None, :]
    next_shares, substeps, overflow = transition(
        s, m, avail, lam, ref, alpha, farm, rates, prm["entry"], c["dt"]
    )
    y = output(lam, ref, alpha, labour)
    y_gross = y / nu[:, None]
    gross = eps[None, :] * y_gross
    lost = loss_s[:, None] * gross
    seed = jnp.minimum(seed_s[:, None] * y_gross, gross - lost)
    fodder = jnp.minimum(fodder_s[:, None] * y_gross, gross - lost - seed)
    produced = (gross - lost - seed - fodder).sum(axis=0)
    rent = theta * produced
    local = jnp.minimum(rent, need * nonfarm)
    unfed = need * nonfarm - local
    town_unfed = jnp.where(nonfarm > 0, unfed * townsfolk / jnp.maximum(nonfarm, 1e-300), 0.0)
    of = jnp.where(dwellers[None, :] > 0, dwellers_of / jnp.maximum(dwellers, 1e-300)[None, :], 0.0)
    want = of * town_unfed[None, :]
    demand = want.sum(axis=1)
    exports, city_imports = provision(c["access"], rent - local, demand)
    got = jnp.where(demand > 0, city_imports / jnp.maximum(demand, 1e-300), 0.0)
    imports = (want * got[:, None]).sum(axis=0)
    state_grain = rent - local - exports
    spoiled = prm["spoilage"] * stock0
    stock = stock0 - spoiled
    capacity = prm["granary_size"] * need * pop
    stored = jnp.minimum(state_grain, jnp.maximum(0.0, capacity - stock))
    stock = stock + stored
    eaten = (1.0 - theta) * produced + local + imports
    demand_food = need * pop
    relief = prm["relief"] * demand_food
    drawn = jnp.minimum(stock, jnp.maximum(0.0, relief - eaten))
    stock = stock - drawn
    food = eaten + drawn
    ratio = jnp.where(demand_food > 0, food / jnp.maximum(demand_food, 1e-300), 1e9)
    out = {
        "food": food,
        "ratio": ratio,
        "granary": stock,
        "surplus": state_grain - stored,
        "shares": next_shares,
        "labour": labour,
        "exports": exports,
        "imports": imports,
        "substeps": substeps,
        "overflow": overflow,
    }
    if with_capacity:
        out["kf"] = food_capacity(lam, ref, alpha, s, pop, need, imports, theta, sigma, cap, s_pu)
    return out


def demography_year(
    prm: dict[str, Any], pop: Any, phi: Any, war: Any, shock: Any, dt: float
) -> Any:
    deficit = jnp.maximum(0.0, 1.0 - phi / prm["famine_threshold"])
    s_f = jnp.exp(-prm["famine_mortality"] * deficit * dt)
    s_w = jnp.exp(-prm["war_mortality"] * jnp.clip(war, 0.0, 1.0) * dt)
    survivors = pop * s_f * s_w * shock
    f = jnp.where(pop > 0, phi, 1.0)
    # 0 ** η has an infinite derivative: the power only where the food is positive (people
    # with no food at all: the same 0, a zero gradient instead of NaN)
    fb = jnp.minimum(jnp.maximum(f, 0.0), prm["sat"])
    births = prm["birth_rate"] * jnp.where(fb > 0, jnp.where(fb > 0, fb, 1.0) ** prm["fert"], 0.0)
    deaths = prm["birth_rate"] * jnp.maximum(f, prm["floor"]) ** (-prm["mort"])
    return survivors * jnp.exp((births - deaths) * dt)


def rollout(c: dict[str, Any], prm: dict[str, Any], eps_years: Any) -> tuple[Any, Any]:
    """``kernels_np.rollout`` as a ``scan`` over the years: the final population and
    whether any year's stiff nodes overflowed the block."""
    dt = c["dt"]

    def year(state: Any, eps: Any) -> tuple[Any, Any]:
        pop, shares, stock = state
        out = production_year(c, prm, pop, shares, stock, eps, with_capacity=False)
        pop = demography_year(prm, pop, out["ratio"], c["d_war"], c["d_shock"], dt)
        return (pop, out["shares"], out["granary"]), out["overflow"]

    (pop, _, _), overflow = jax.lax.scan(year, (c["pop"], c["shares"], c["stock0"]), eps_years)
    return pop, overflow.any()


ARRAYS = (
    "gross_lam",
    "ref",
    "alpha",
    "rates",
    "seed_s",
    "fodder_s",
    "loss_s",
    "room",
    "access",
    "pop",
    "shares",
    "stock0",
    "d_war",
    "d_shock",
)


def constants(rec: Any) -> dict[str, Any]:
    """The recorded arrays as device arrays (and the scalars the kernels close over)."""
    c: dict[str, Any] = {k: jnp.asarray(rec[k], dtype=jnp.float64) for k in ARRAYS}
    c["dt"] = float(rec["dt"])
    c["yield_max0"] = float(rec["yield_max"])
    c["offtake0"] = float(rec["offtake"])
    return c
