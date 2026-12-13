"""Measure the JAX kernels against the numpy ones on the recorded year (``record.py``).

    uv run --group jax python experiments/jax_production/bench.py

1. equivalence and time per simulated year (production + food capacity + demography),
   compile time; 2. vmap over 32 members vs 32 calls; 3. ``jax.grad`` of the total
   population after 50 years w.r.t. ``yield_max``, the pastoral offtake and ``θ``
   against central finite differences of the numpy kernels."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import kernels_jax as kj
import kernels_np as kn

HERE = Path(__file__).parent
MEMBERS = 32
YEARS = 50
GRAD = ("yield_max", "offtake", "theta")


def rel(a: Any, b: Any) -> float:
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    d = np.abs(a - b)
    return float(np.max(np.where(d == 0, 0.0, d / np.maximum(np.abs(b), 1e-300))))


def best(f: Any, repeat: int = 7) -> float:
    """The median wall time of ``f()`` (seconds)."""
    times = []
    for _ in range(repeat):
        t = time.perf_counter()
        f()
        times.append(time.perf_counter() - t)
    return float(np.median(times))


def main() -> None:
    rec = dict(np.load(HERE / "year.npz"))
    prm = kn.params_of(rec)
    c = kj.constants(rec)
    pj = {k: jnp.float64(v) for k, v in prm.items()}
    dt = float(rec["dt"])
    eps = rec["eps"]
    print(
        f"N = {len(rec['pop'])}, K = {rec['gross_lam'].shape[0]}, C = {rec['access'].shape[0]}"
        f"; stiff nodes per year in the run to {rec['t']:.0f}: max {rec['stiff_counts'].max()},"
        f" mean {rec['stiff_counts'].mean():.1f} (block {kj.STIFF_CAPACITY})"
    )

    # -- 1. one year ---------------------------------------------------------------------
    def year_np(prm: dict[str, float], eps: Any) -> Any:
        out = kn.production_year(rec, prm, rec["pop"], rec["shares"], rec["stock0"], eps)
        pop = kn.demography_year(prm, rec["pop"], out["ratio"], rec["d_war"], rec["d_shock"], dt)
        return out, pop

    def year_jax(prm: dict[str, Any], eps: Any) -> Any:
        out = kj.production_year(c, prm, c["pop"], c["shares"], c["stock0"], eps)
        pop = kj.demography_year(prm, c["pop"], out["ratio"], c["d_war"], c["d_shock"], dt)
        return out, pop

    t = time.perf_counter()
    compiled = jax.jit(year_jax).lower(pj, jnp.asarray(eps)).compile()
    t_compile = time.perf_counter() - t
    out_j, pop_j = compiled(pj, jnp.asarray(eps))
    out_n, pop_n = year_np(prm, eps)
    worst = {
        k: rel(out_j[k], out_n[k])
        for k in ("food", "ratio", "kf", "granary", "surplus", "shares", "labour", "exports")
    }
    worst["population"] = rel(pop_j, pop_n)
    print(
        "1. equivalence (max relative difference per output):",
        ", ".join(f"{k} {v:.1e}" for k, v in worst.items()),
    )
    t_np = best(lambda: year_np(prm, eps))
    eps_d = jnp.asarray(eps)
    t_jit = best(lambda: jax.block_until_ready(compiled(pj, eps_d)), 20)
    print(
        f"   per year: numpy {t_np * 1e3:.1f} ms, jit {t_jit * 1e3:.1f} ms "
        f"({t_np / t_jit:.1f}x); compile {t_compile:.2f} s"
    )

    # -- 2. ensembles -------------------------------------------------------------------
    rng = np.random.default_rng(7)
    eps_m = np.stack(
        [kn.harvest_factors(rec, np.random.default_rng(1000 + i), 1)[0] for i in range(MEMBERS)]
    )
    prm_m = {k: np.full(MEMBERS, v) for k, v in prm.items()}
    prm_m["yield_max"] = prm["yield_max"] * rng.uniform(0.9, 1.1, MEMBERS)
    prm_m["theta"] = prm["theta"] * rng.uniform(0.9, 1.1, MEMBERS)
    prm_m["offtake"] = prm["offtake"] * rng.uniform(0.9, 1.1, MEMBERS)
    pj_m = {k: jnp.asarray(v) for k, v in prm_m.items()}
    eps_md = jnp.asarray(eps_m)
    member = 5
    pm = {k: float(v[member]) for k, v in prm_m.items()}
    _, pop_ref = year_np(pm, eps_m[member])

    def sequential() -> None:
        for i in range(MEMBERS):
            jax.block_until_ready(compiled({k: v[i] for k, v in pj_m.items()}, eps_md[i]))

    t_seq = best(sequential, 3)
    print(
        f"2. {MEMBERS} members, one year: {MEMBERS} jit calls {t_seq * 1e3:.0f} ms, "
        f"{MEMBERS} numpy calls ~{MEMBERS * t_np * 1e3:.0f} ms"
    )
    for loop in ("cond", "while"):
        kj.STIFF_LOOP = loop

        def member_year(prm: dict[str, Any], eps: Any, _loop: str = loop) -> Any:
            return year_jax(prm, eps)

        t = time.perf_counter()
        vm = jax.jit(jax.vmap(member_year)).lower(pj_m, eps_md).compile()
        t_vcompile = time.perf_counter() - t
        out_v, pop_v = vm(pj_m, eps_md)
        t_vmap = best(lambda vm=vm: jax.block_until_ready(vm(pj_m, eps_md)), 5)
        print(
            f"   vmap ({loop} substeps): {t_vmap * 1e3:.0f} ms "
            f"({t_vmap / MEMBERS * 1e3:.1f} ms/member; compile {t_vcompile:.2f} s); "
            f"member {member} vs numpy {rel(pop_v[member], pop_ref):.1e}; largest substeps "
            f"{np.asarray(out_v['substeps']).max():.0f}, overflow "
            f"{bool(np.asarray(out_v['overflow']).any())}"
        )
    kj.STIFF_LOOP = "cond"

    # -- 3. gradients through 50 years ----------------------------------------------------
    eps_y = kn.harvest_factors(rec, np.random.default_rng(42), YEARS)
    eps_yd = jnp.asarray(eps_y)

    def total(theta3: Any) -> Any:
        p = dict(pj)
        for k, v in zip(GRAD, theta3, strict=True):
            p[k] = v
        pop, _ = kj.rollout(c, p, eps_yd)
        return pop.sum()

    x0 = jnp.array([prm[k] for k in GRAD])
    fwd = jax.jit(total)
    t = time.perf_counter()
    jax.block_until_ready(fwd(x0))
    t_fc = time.perf_counter() - t
    t_f = best(lambda: jax.block_until_ready(fwd(x0)), 3)
    g = jax.jit(jax.grad(total))
    t = time.perf_counter()
    grad = np.asarray(g(x0))
    t_gc = time.perf_counter() - t
    t_g = best(lambda: jax.block_until_ready(g(x0)), 3)
    _, overflow = jax.jit(lambda: kj.rollout(c, pj, eps_yd))()
    t = time.perf_counter()
    pop_np, _, _ = kn.rollout(rec, prm, eps_y)
    t_roll_np = time.perf_counter() - t
    print(
        f"3. {YEARS}-year rollout: numpy {t_roll_np:.2f} s, jit {t_f:.2f} s (first {t_fc:.1f} s);"
        f" grad {t_g:.2f} s (first {t_gc:.1f} s); total vs numpy "
        f"{rel(fwd(x0), pop_np.sum()):.1e}; overflow {bool(overflow)}"
    )
    print(f"   total population after {YEARS} years: {float(pop_np.sum()) / 1e6:.4f} M")
    for i, k in enumerate(GRAD):
        row = [f"   d total / d {k} ({prm[k]:.4g}): jax.grad {grad[i]:.6e}"]
        for h_rel in (1e-3, 1e-5):
            h = prm[k] * h_rel
            up, dn = dict(prm), dict(prm)
            up[k] += h
            dn[k] -= h
            fd = (kn.rollout(rec, up, eps_y)[0].sum() - kn.rollout(rec, dn, eps_y)[0].sum()) / (
                2 * h
            )
            row.append(f"FD(h={h_rel:g}) {fd:.6e} ({(grad[i] - fd) / abs(fd):+.1e})")
        print(", ".join(row))


if __name__ == "__main__":
    main()
