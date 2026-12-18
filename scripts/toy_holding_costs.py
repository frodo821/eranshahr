# ruff: noqa: E501  (report lines)
"""Toy model of the costs of holding (``docs/g6-expansion-diagnosis.md`` §22): whether and
when K1 (new land taxed at ``e_occ + (1 - e_occ) κ``), K2 (the garrison ``G = min(L, C)``
out of the war strength) and K3 (both) can matter, with B4's mobilisation weight, before
any further full run. numpy only, seconds; nothing is fitted.

    uv run python scripts/toy_holding_costs.py                  # the toy alone
    uv run python scripts/toy_holding_costs.py --runs           # and the saved full runs
    uv run python scripts/toy_holding_costs.py --runs --json data/cache/runs/g6-toy-costs/toy.json

The formulas are the full model's (``PolitySystem.run``, ``BorderModel._holding``; they
are written inline there, so this script restates them in :func:`soldiers`,
:func:`tax_weight`, :func:`kappa`, :func:`holding`) with the model's own coefficients read
from ``BorderModelParams``, ``PolityParams``, ``WORLD_HERDER_PARAMS`` and the global
``POLITY_PROPERTIES``; the contest is the model's own :func:`capture_probability`.
``--runs`` first checks the restated formulas against the saved tables of the K3 run
(``runs/g6-hk2-both`` seed 0: soldiers, net strength, garrison, holding load) and stops if
they disagree.

- **Q1 (K1)**: per polity-year the grain-to-people ratio ``r = tax / (c μ_s (P - H))``
  (``r ≥ 1``: the people cap binds) and the integration deficit of the tax
  ``a = (1 - e_occ) Σ_u (1 - κ_u) P_u / P`` (new land's surplus taken in proportion to its
  people: a proxy, checked against the K1 run's ``grain_integration_loss``). K1 cuts the
  settled soldiers by ``Δ1 = 1 - min(r (1 - a), 1) / min(r, 1)``.
- **Q2 (K2)**: the garrison share ``δ = G / S_gross = min(L / S_gross, g_s)``; its effect on
  the Tullock contest ``π = S_A / (S_A + S_B)`` (gamma = 1) and on the onset hazard's parity
  ``exp(-β_P |2π - 1|)`` and shift ``exp(β_Δ |Δ|)`` terms.
- **Q3 (K1 × K2 × B4)**: the strength left with each on its own and together.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from numpy.typing import NDArray  # noqa: E402

from eranshahr.systems.border_model import capture_probability  # noqa: E402
from eranshahr.systems.polity import PolityParams  # noqa: E402
from scenarios.world_borders import POLITY_PROPERTIES  # noqa: E402
from scenarios.world_model import WORLD_HERDER_PARAMS, WorldModelled  # noqa: E402

M = WorldModelled.model_params
MU_S = float(POLITY_PROPERTIES["mobilization"])
COST = float(POLITY_PROPERTIES["soldier_cost"])
TAX = float(POLITY_PROPERTIES["tax_rate"])
MU_H = float(WORLD_HERDER_PARAMS["herder_mobilization"])
E_OCC = float(PolityParams().occupation_efficiency)  # type: ignore[arg-type]
G_S = float(M.holding_soldier_share)  # type: ignore[arg-type]
TAU_I = float(M.integration_years)  # type: ignore[arg-type]
GAMMA = float(M.gamma)  # type: ignore[arg-type]
B_PAR = float(M.onset_parity)  # type: ignore[arg-type]
B_SHIFT = float(M.onset_shift)  # type: ignore[arg-type]
RUNS = ROOT / "data" / "cache" / "runs"
X_RUN = "g6-hx-b3x"  # B3' = WorldModelled's default; seeds 0-15
K1_RUN, K2_RUN, K3_RUN = "g6-hk2-tax", "g6-hk2-gar", "g6-hk2-both"
SEEDS = range(16)


# ----------------------------------------------------------------------- the formulas


def kappa(age: NDArray[np.float64] | float) -> NDArray[np.float64]:
    """``κ = 1 - exp(-a/τ_I)`` (``supply_integration``, ``holding_capacity``)."""
    return 1.0 - np.exp(-np.asarray(age, dtype=np.float64) / TAU_I)


def tax_weight(k: NDArray[np.float64] | float) -> NDArray[np.float64]:
    """K1: a node's taxable surplus weight, ``e_occ + (1 - e_occ) w`` (``w`` = κ on new
    land, 1 elsewhere; ``PolityParams.integrated_taxation``)."""
    return E_OCC + (1.0 - E_OCC) * np.asarray(k, dtype=np.float64)


def soldiers(
    grain: Any, people: Any, herders: Any, raised_people: Any = None, raised_herders: Any = None
) -> NDArray[np.float64]:
    """``min(grain / c, μ_s (P_r - H_r)) + μ_h H_r`` (``PolitySystem.run``; ``P_r``, ``H_r``
    the people and herders raised: B4 weighs new land's by κ, else ``P``, ``H``). The
    herders are capped at the people, as there."""
    p = np.asarray(people if raised_people is None else raised_people, dtype=np.float64)
    h = np.asarray(herders if raised_herders is None else raised_herders, dtype=np.float64)
    h = np.minimum(h, p)
    return np.minimum(np.asarray(grain, dtype=np.float64) / COST, MU_S * (p - h)) + MU_H * h


def holding(
    resist: NDArray[np.float64], k: NDArray[np.float64], phi: NDArray[np.float64], gross: float
) -> tuple[float, float, float]:
    """B3''s load ``L = Σ (1 - κ_u) R_u / φ_u`` (reachable units), capacity ``C = g_s S_gross``,
    and K2's garrison ``G = min(L, C)`` (``BorderModel._holding``)."""
    ok = phi > 0
    load = float(np.sum((1.0 - k[ok]) * resist[ok] / np.maximum(phi[ok], 1e-12)))
    cap = G_S * gross
    return load, cap, min(load, cap)


def contest(a: float, b: float) -> float:
    """The model's contest (``capture_probability``, no fortress)."""
    return capture_probability(a, b, gamma=GAMMA)


# ------------------------------------------------------------------- the toy, analytic


def q1_grid() -> dict[str, Any]:
    """K1's cut of the settled soldiers over (r, nu, κ): ``Δ1 = 1 - min(r(1-a),1)/min(r,1)``,
    ``a = (1 - e_occ) nu (1 - κ)`` (new land a share nu of the people and the surplus)."""
    rs = np.array([0.25, 0.5, 0.8, 0.9, 1.0, 1.05, 1.1, 1.25, 1.5, 2.0, 4.0])
    nus = np.array([0.02, 0.05, 0.1, 0.2, 0.5])
    ks = np.array([0.0, 0.2, 0.5])
    out: dict[str, Any] = {"r": rs.tolist(), "nu": nus.tolist(), "kappa": ks.tolist(), "cut": {}}
    for k in ks:
        rows = []
        for nu in nus:
            a = (1.0 - E_OCC) * nu * (1.0 - k)
            cut = 1.0 - np.minimum(rs * (1.0 - a), 1.0) / np.minimum(rs, 1.0)
            rows.append(cut.round(4).tolist())
        out["cut"][f"{k:g}"] = rows
    out["bites_below_r"] = {
        f"{nu:g}": float(1.0 / (1.0 - (1.0 - E_OCC) * nu)) for nu in nus
    }  # κ = 0: K1 changes nothing for r ≥ this
    return out


def q2_grid() -> dict[str, Any]:
    """K2: the garrison share δ over (new-land share nu, herder share h of new land, φ, κ)
    for a polity whose own soldiers are at the people cap (``S = μ_s P``), and its effect
    on the contest and on the onset hazard's parity and shift terms."""
    out: dict[str, Any] = {}
    rows = []
    for nu in (0.02, 0.05, 0.1, 0.2):
        for h in (0.0, 0.2, 0.5):
            for phi in (1.0, 0.37, 0.14):  # c/λ = 0, 1, 2
                for k in (0.0, 0.2):
                    p_new = nu
                    resist = np.array([MU_S * p_new * (1 - h) + MU_H * p_new * h])
                    gross = MU_S * 1.0  # S = μ_s P, P = 1, no herders at home
                    load, cap, g = holding(resist, np.array([k]), np.array([phi]), gross)
                    rows.append(
                        {"nu": nu, "h": h, "phi": phi, "kappa": k, "load_over_cap": load / cap,
                         "delta": g / gross}
                    )  # fmt: skip
    out["delta"] = rows
    xs = np.array([0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 10.0])
    out["x"] = xs.tolist()
    out["dpi"] = {}
    out["parity"] = {}
    for d in (0.02, 0.05, 0.1):
        pi0 = np.array([contest(x, 1.0) for x in xs])
        pi1 = np.array([contest((1 - d) * x, 1.0) for x in xs])
        out["dpi"][f"{d:g}"] = (pi0 - pi1).round(4).tolist()
        par0 = np.exp(-B_PAR * np.abs(2 * pi0 - 1))
        par1 = np.exp(-B_PAR * np.abs(2 * pi1 - 1))
        out["parity"][f"{d:g}"] = (par1 / par0).round(4).tolist()
    out["dpi_max_at_gs"] = float((1 - math.sqrt(1 - G_S)) / (1 + math.sqrt(1 - G_S)))
    out["shift_max_at_gs"] = float(math.exp(B_SHIFT * abs(math.log(1 - G_S))))
    return out


def q3_grid() -> dict[str, Any]:
    """K1, B4 and K2 alone and together on one polity: settled people ``P = 1``, new land nu
    at κ, grain ratio r; strength left relative to none of them."""
    rows = []
    for r in (0.5, 0.9, 1.0, 1.1, 2.0):
        for nu in (0.05, 0.2):
            for k in (0.0, 0.5):
                for h in (0.0, 0.5):  # herder share of the new land
                    rows.append(_q3_case(r, nu, k, h))
    return {"rows": rows}


def _q3_case(r: float, nu: float, k: float, h: float) -> dict[str, float]:
    p_old, p_new = 1.0 - nu, nu
    herd_new = h * p_new
    people, herders = 1.0, herd_new
    grain_full = r * COST * MU_S * (people - herders)  # r of the settled cap

    def strength(k1: bool, b4: bool, k2: bool) -> float:
        grain = grain_full
        if k1:  # new land's surplus share = its people share (the toy's assumption)
            grain = grain_full * ((p_old + p_new * float(tax_weight(k))) / people)
        rp, rh = people, herders
        if b4:
            rp, rh = p_old + k * p_new, k * herd_new
        s = float(soldiers(grain, people, herders, rp, rh))
        if not k2:
            return s
        resist = np.array([MU_S * (p_new - herd_new) + MU_H * herd_new])
        _, _, g = holding(resist, np.array([k]), np.array([1.0]), s)  # φ = 1: the least load
        return max(0.0, s - g)

    base = strength(False, False, False)
    out = {"r": r, "nu": nu, "kappa": k, "h": h}
    for name, flags in (("K1", (1, 0, 0)), ("B4", (0, 1, 0)), ("K2", (0, 0, 1)),
                        ("K1+B4", (1, 1, 0)), ("K3", (1, 0, 1)), ("B4+K2", (0, 1, 1)),
                        ("all", (1, 1, 1))):  # fmt: skip
        out[name] = 1.0 - strength(*map(bool, flags)) / base
    return out


# -------------------------------------------------------------------- the saved runs


def _read(
    run: str, seed: int, table: str, cols: list[str] | None = None
) -> dict[str, NDArray[Any]]:
    import pyarrow.parquet as pq

    path = RUNS / run / "members" / "members" / f"seed-{seed}" / f"{table}.parquet"
    t = pq.read_table(path, columns=cols)
    return {c: t.column(c).to_numpy(zero_copy_only=False) for c in t.column_names}


def check_formulas() -> dict[str, float]:
    """The restated formulas against the K3 run (both costs on), seed 0: the largest
    relative error of soldiers, net strength, garrison and the units' loads."""
    p = _read(K3_RUN, 0, "polity")
    h = _read(K3_RUN, 0, "holding")
    hu = _read(K3_RUN, 0, "holding_units")
    sel = p["population"] > 0
    # soldiers from the table's tax: the raised people are P (no B4 in K3)
    s = soldiers(p["tax"][sel], p["population"][sel], p["herders"][sel])
    err_s = float(np.max(np.abs(s - p["soldiers"][sel]) / np.maximum(p["soldiers"][sel], 1e-9)))
    net = np.maximum(0.0, p["soldiers"][sel] - p["garrison"][sel])
    err_net = float(
        np.max(np.abs(net - p["military_strength"][sel]) / np.maximum(p["soldiers"][sel], 1e-9))
    )
    err_g = float(np.max(np.abs(np.minimum(h["load"], h["capacity"]) - h["garrison"])))
    load = (1.0 - hu["kappa"]) * hu["measure"] / np.exp(-hu["cost_hold"])
    ok = np.isfinite(hu["cost_hold"])
    err_l = float(np.max(np.abs(load[ok] - hu["load"][ok]) / np.maximum(hu["load"][ok], 1e-9)))
    err_k = float(np.max(np.abs(kappa(hu["age"]) - hu["kappa"])))
    # the polity's capacity is g_s x the gross strength (net + last year's garrison)
    return {"soldiers": err_s, "net_strength": err_net, "garrison": err_g, "unit_load": err_l,
            "kappa": err_k}  # fmt: skip


def _new_land(run: str, seed: int) -> dict[tuple[float, str], tuple[float, float]]:
    """Per (t, polity): Σ_u P_u and Σ_u (1 - κ_u) P_u over the polity's new units (the
    ``holding_units`` rows)."""
    hu = _read(run, seed, "holding_units", ["t", "polity", "people", "kappa"])
    out: dict[tuple[float, str], list[float]] = {}
    for t, pol, pp, k in zip(hu["t"], hu["polity"], hu["people"], hu["kappa"], strict=True):
        v = out.setdefault((float(t), str(pol)), [0.0, 0.0])
        v[0] += float(pp)
        v[1] += (1.0 - float(k)) * float(pp)
    return {key: (v[0], v[1]) for key, v in out.items()}


def q1_runs() -> dict[str, Any]:
    """Q1 on B3' (X, 16 members): r, a and K1's cut Δ1 per polity-year from the branch."""
    rs, cuts, nus, strengths, has_new = [], [], [], [], []
    for seed in SEEDS:
        p = _read(
            X_RUN,
            seed,
            "polity",
            ["t", "polity", "population", "tax", "herders", "soldiers", "herder_soldiers"],
        )
        new = _new_land(X_RUN, seed)
        for t, pol, pop, tax, herd, sol, _hs in zip(*p.values(), strict=True):
            if t < 1.0 or pop <= 0:
                continue
            settled_cap = MU_S * (pop - min(herd, pop))
            if settled_cap <= 0:
                continue
            r = tax / (COST * settled_cap)
            n_p, n_def = new.get((float(t), str(pol)), (0.0, 0.0))
            if n_p > pop:  # the units' people of the start of the year, the polity's after
                n_p, n_def = pop, n_def * pop / n_p  # its losses: at most the whole polity
            a = (1.0 - E_OCC) * n_def / pop
            settled = min(r, 1.0) * settled_cap
            cut_settled = 1.0 - min(r * (1.0 - a), 1.0) / min(r, 1.0) if r > 0 else 0.0
            rs.append(r)
            cuts.append(cut_settled * settled / sol if sol > 0 else 0.0)  # of all soldiers
            nus.append(n_p / pop)
            strengths.append(sol)
            has_new.append(n_p > 0)
    r_ = np.array(rs)
    c_ = np.array(cuts)
    nu_ = np.array(nus)
    w_ = np.array(strengths)
    nw = np.array(has_new)
    return {
        "polity_years": len(r_),
        "grain_binds": float(np.mean(r_ < 1.0)),
        "r_quantiles": np.quantile(r_, [0.1, 0.25, 0.5, 0.75, 0.9]).round(3).tolist(),
        "with_new_land": float(np.mean(nw)),
        "nu_with_new_land_q": np.quantile(nu_[nw], [0.5, 0.9, 0.99]).round(4).tolist(),
        "grain_binds_with_new_land": float(np.mean(r_[nw] < 1.0)),
        "cut_ge_0.05_all": float(np.mean(c_ >= 0.05)),
        "cut_ge_0.05_with_new_land": float(np.mean(c_[nw] >= 0.05)),
        "cut_ge_0.01_with_new_land": float(np.mean(c_[nw] >= 0.01)),
        "cut_mean_strength_weighted": float(np.sum(c_ * w_) / np.sum(w_)),
        "cut_q_with_new_land": np.quantile(c_[nw], [0.5, 0.9, 0.99]).round(4).tolist(),
        "cut_max": float(c_.max()),
    }


def q1_proxy() -> dict[str, Any]:
    """The proxy (new land's surplus in proportion to its people) against the K1 run: the
    predicted ``(1 - e_occ) Σ (1 - κ) P_u / P x surplus`` over the recorded
    ``grain_integration_loss``, per polity-year with a loss."""
    ratios = []
    for seed in SEEDS:
        p = _read(
            K1_RUN,
            seed,
            "polity",
            ["t", "polity", "population", "surplus", "grain_integration_loss"],
        )
        new = _new_land(K1_RUN, seed)
        for t, pol, pop, sur, loss in zip(*p.values(), strict=True):
            if loss <= 0 or pop <= 0:
                continue
            _, n_def = new.get((float(t), str(pol)), (0.0, 0.0))
            ratios.append((1.0 - E_OCC) * n_def / pop * sur / loss)
    r = np.array(ratios)
    return {"n": len(r), "ratio_q": np.quantile(r, [0.1, 0.5, 0.9]).round(3).tolist()}


def _logit(x: float) -> float:
    return math.log(max(x, 1e-12) / max(1.0 - x, 1e-12))


def q2_runs() -> dict[str, Any]:
    """Q2 on the K2 run: the garrison share δ = G / (S + G) of the polities with new land,
    and, at each war onset (``war_onset`` started), the contest's and the hazard terms'
    change between the gross and the net strengths of the two sides (the strengths of the
    polity table the year before, the year the border model read)."""
    deltas, dpis, pars, shifts, onsets_g = [], [], [], [], 0
    n_onsets = 0
    for seed in SEEDS:
        p = _read(K2_RUN, seed, "polity", ["t", "polity", "military_strength", "garrison"])
        net = {(float(t), str(q)): float(s) for t, q, s, _ in zip(*p.values(), strict=True)}
        gar = {(float(t), str(q)): float(g) for t, q, _, g in zip(*p.values(), strict=True)}
        for key, g in gar.items():
            if g > 0 and key[0] >= 1.0:
                deltas.append(g / (net[key] + g))
        o = _read(K2_RUN, seed, "war_onset", ["t", "a", "b", "started"])
        for t, a, b, st in zip(*o.values(), strict=True):
            if not st:
                continue
            n_onsets += 1
            k_a, k_b = (float(t) - 1.0, str(a)), (float(t) - 1.0, str(b))
            if k_a not in net or k_b not in net:
                continue
            sa, sb = net[k_a], net[k_b]
            ga, gb = gar.get(k_a, 0.0), gar.get(k_b, 0.0)
            if ga + gb <= 0:
                continue
            onsets_g += 1
            pi_net, pi_gross = contest(sa, sb), contest(sa + ga, sb + gb)
            dpis.append(abs(pi_net - pi_gross))
            pars.append(
                math.exp(-B_PAR * abs(2 * pi_net - 1)) / math.exp(-B_PAR * abs(2 * pi_gross - 1))
            )
            shifts.append(math.exp(B_SHIFT * abs(_logit(pi_net) - _logit(pi_gross))))
    d, dp = np.array(deltas), np.array(dpis)
    return {
        "garrison_share_q": np.quantile(d, [0.5, 0.9, 0.99]).round(4).tolist(),
        "garrison_share_at_cap": float(np.mean(d >= G_S * (1 - 1e-6))),
        "onsets": n_onsets,
        "onsets_with_garrison": onsets_g,
        "dpi_q": np.quantile(dp, [0.5, 0.75, 0.9, 1.0]).round(4).tolist() if len(dp) else [],
        "dpi_ge_0.05": float(np.mean(dp >= 0.05)) if len(dp) else math.nan,
        "dpi_lt_0.02": float(np.mean(dp < 0.02)) if len(dp) else math.nan,
        "parity_factor_q": np.quantile(pars, [0.1, 0.5, 0.9]).round(4).tolist() if pars else [],
        "shift_factor_q": np.quantile(shifts, [0.5, 0.9, 1.0]).round(4).tolist() if shifts else [],
    }


def q3_runs() -> dict[str, Any]:
    """Q3 on X's polity-years with new land: the strength cut of K1, B4 and K2 alone and
    together, from each polity-year's r, nu, mean kappa and herders (φ from the holding table:
    K2's G = min(L, g_s S) with X's own load L), relative to the largest single cut and the
    product form ``1 - Π(1 - cut_i)``."""
    rows = []
    for seed in SEEDS:
        p = _read(
            X_RUN, seed, "polity", ["t", "polity", "population", "tax", "herders", "soldiers"]
        )
        h = _read(X_RUN, seed, "holding", ["t", "polity", "load"])
        loads = {(float(t), str(q)): float(v) for t, q, v in zip(*h.values(), strict=True)}
        hu = _read(X_RUN, seed, "holding_units", ["t", "polity", "people", "kappa"])
        new: dict[tuple[float, str], list[float]] = {}
        for t, q, pp, k in zip(*hu.values(), strict=True):
            v = new.setdefault((float(t), str(q)), [0.0, 0.0, 0.0])
            v[0] += float(pp)
            v[1] += (1.0 - float(k)) * float(pp)
            v[2] += float(k) * float(pp)
        for t, pol, pop, tax, herd, sol in zip(*p.values(), strict=True):
            key = (float(t), str(pol))
            if t < 1.0 or pop <= 0 or key not in new or sol <= 0:
                continue
            n_p, n_def, n_k = new[key]
            if n_p > pop:  # as in q1_runs
                n_p, n_def, n_k = pop, n_def * pop / n_p, n_k * pop / n_p
            herd = min(herd, pop)
            share_h = herd / pop  # herders spread evenly (the toy's assumption)
            # K1: the grain term
            grain1 = tax * (1.0 - (1.0 - E_OCC) * n_def / pop)
            # B4: new land's people and herders raised at κ
            rp = pop - n_p + n_k
            rh = herd * (rp / pop)
            cases = {}
            for name, k1, b4, k2 in (("K1", 1, 0, 0), ("B4", 0, 1, 0), ("K2", 0, 0, 1),
                                     ("K1+B4", 1, 1, 0), ("K3", 1, 0, 1), ("all", 1, 1, 1)):  # fmt: skip
                s = float(
                    soldiers(
                        grain1 if k1 else tax, pop, herd, rp if b4 else None, rh if b4 else None
                    )
                )
                if k2:
                    s = max(0.0, s - min(loads.get(key, 0.0), G_S * s))
                cases[name] = 1.0 - s / sol
            cases["share_h"] = share_h
            rows.append(cases)
    if not rows:
        return {}
    arr = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    prod3 = 1.0 - (1.0 - arr["K1"]) * (1.0 - arr["K2"])
    big3 = np.maximum(arr["K1"], arr["K2"])
    prod_all = 1.0 - (1.0 - arr["K1"]) * (1.0 - arr["B4"]) * (1.0 - arr["K2"])
    return {
        "n": len(rows),
        "cut_median": {k: float(np.median(v)) for k, v in arr.items() if k != "share_h"},
        "cut_p90": {k: float(np.quantile(v, 0.9)) for k, v in arr.items() if k != "share_h"},
        "K3_over_product_median": float(np.median(arr["K3"][prod3 > 0] / prod3[prod3 > 0]))
        if np.any(prod3 > 0)
        else math.nan,
        "K3_over_largest_median": float(np.median(arr["K3"][big3 > 0] / big3[big3 > 0]))
        if np.any(big3 > 0)
        else math.nan,
        "all_over_product_median": float(
            np.median(arr["all"][prod_all > 0] / prod_all[prod_all > 0])
        )
        if np.any(prod_all > 0)
        else math.nan,
        "K1_given_B4_extra_median": float(np.median(arr["K1+B4"] - arr["B4"])),
        "K1_given_B4_extra_p90": float(np.quantile(arr["K1+B4"] - arr["B4"], 0.9)),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", action="store_true", help="also read the saved full runs")
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()
    out: dict[str, Any] = {
        "coefficients": {
            "mu_s": MU_S,
            "soldier_cost": COST,
            "tax_rate": TAX,
            "mu_h": MU_H,
            "e_occ": E_OCC,
            "g_s": G_S,
            "tau_I": TAU_I,
            "gamma": GAMMA,
            "beta_parity": B_PAR,
            "beta_shift": B_SHIFT,
        },
        "q1": q1_grid(),
        "q2": q2_grid(),
        "q3": q3_grid(),
    }
    if args.runs:
        chk = check_formulas()
        out["check"] = chk
        print("formula check (largest error):", chk, flush=True)
        if max(chk.values()) > 1e-6:
            print("the restated formulas disagree with the saved tables: stop", flush=True)
            return 1
        out["q1_runs"] = q1_runs()
        out["q1_proxy"] = q1_proxy()
        out["q2_runs"] = q2_runs()
        out["q3_runs"] = q3_runs()
    text = json.dumps(out, indent=1)
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
