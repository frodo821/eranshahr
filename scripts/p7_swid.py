"""Swidden extent diagnosis (``docs/p7-swid.md`` §3). Read-only on finished P7 window runs;
nothing tuned, no model code.

    uv run python scripts/p7_swid.py <out.json> <run> [<run> ...]

``<run>`` is a run name under ``data/cache/runs/<run>/out/runs/<run>`` (e.g.
``p7width-modal-width``). Per band (tropical South America, tropical Africa, Sunda, New
Guinea; latitude -20° to 12° unless noted) and snapshot: the land ``Ω``, the population,
the system land ``c = Σ (P + F)``, the cropped ``P`` and fallow ``F`` shares of ``Ω``, the
density per land / system land / cropped land, the share of land in swidden-dominated nodes,
and in those nodes the intensity ``A₀``, the burning's ``θ`` (``s_b θ``), its share
``θ/b`` (``b = κ δ_c``), the labour-only intensity ``√(k² m / J(R))``, the settlement
territory and radius ``R``, the land cleared per farm person, and the walking floor of the
density ``m / (0.9 π d_max²)``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402

TIMES = (-4200.0, -2200.0, -700.0, -200.0)
FARM = 0.9
"""Farm persons per person (``p7_width.FARM``)."""
SETTLEMENT = 100.0
"""``m`` (``p7_cap.INFIELD_VARIANTS['infield-g']``)."""
TERRITORY_KM = 5.0
"""``d_max`` (km)."""
REACH_KM = 1.0
"""``d₀`` (km)."""
K2 = 2.5e-3
"""``k²`` (km², ``p7_cap.A2_PER_DENSITY``)."""
B = 1.0 / 25.0
"""``b = κ δ_c = 1 / τ_s`` (1/yr)."""
TAU_P = 2.0
"""``τ_p`` of roots and milpa (``p7_burn.TAU_P``)."""
SWIDDEN = ("roots", "milpa")


def big_j(r_km: np.ndarray) -> np.ndarray:
    """``J(R) = ∫ ds / (1 + d/d₀)²`` over a disc of radius ``R`` (km², continuous)."""
    x = np.asarray(r_km, dtype=np.float64) / REACH_KM
    out: np.ndarray = 2.0 * np.pi * REACH_KM**2 * (np.log1p(x) + 1.0 / (1.0 + x) - 1.0)
    return out


def _q(x: np.ndarray, m: np.ndarray) -> list[float] | None:
    if not m.any():
        return None
    return [float(v) for v in np.percentile(x[m], [10, 50, 90])]


def band_rows(run: Path) -> dict[str, Any]:
    from eranshahr.systems.livelihoods_world import WORLD_LIVELIHOODS
    from p7_win_extra import geometry

    regions, lat, lon = geometry()
    names = [lv.name for lv in WORLD_LIVELIHOODS]
    crops = [i for i, lv in enumerate(WORLD_LIVELIHOODS) if lv.labour_days is not None]
    cn = [names[i] for i in crops]
    sw = [cn.index(c) for c in SWIDDEN]
    snap = np.load(run / "run" / "snapshots.npz")
    km2 = np.asarray(np.load(run / "mass.npy"), dtype=np.float64) / 1e6
    n = len(km2)

    def band(region: str, lo: float, hi: float) -> np.ndarray:
        m = np.zeros(n, bool)
        m[regions[region]] = True
        return m & (lat >= lo) & (lat < hi)

    groups = {
        "tropical_south_america": band("americas", -20.0, 12.0),
        "tropical_africa": band("africa", -20.0, 12.0),
        "sunda": band("sunda", -20.0, 12.0),
        "new_guinea": band("sahul", -11.0, 0.0) & (lon > 130.0),
    }
    floor = SETTLEMENT / (FARM * np.pi * TERRITORY_KM**2)
    out: dict[str, Any] = {"walking_floor_per_km2": float(floor)}
    for t in TIMES:
        k = f"{t:.1f}"
        if f"cropped_land@{k}" not in snap:
            continue
        pop = np.asarray(snap[f"population@{k}"], dtype=np.float64)
        om = np.asarray(snap[f"intensity_land@{k}"], dtype=np.float64)
        pc = np.asarray(snap[f"cropped_land@{k}"], dtype=np.float64)
        fc = np.asarray(snap[f"fallow_land@{k}"], dtype=np.float64)
        a0 = np.asarray(snap[f"cultivation_intensity@{k}"], dtype=np.float64)
        theta = np.asarray(snap[f"burn_fertility@{k}"], dtype=np.float64) * np.asarray(
            snap[f"burn_share@{k}"], dtype=np.float64
        )
        terr = np.asarray(snap[f"infield_territory@{k}"], dtype=np.float64) * (
            np.pi * TERRITORY_KM**2
        )
        sh = np.asarray(snap[f"labour_shares@{k}"], dtype=np.float64)[:, crops]
        land = om * km2
        c = pc.sum(axis=1) + fc.sum(axis=1)
        cl = sh.sum(axis=1)
        swdom = (cl > 0.05) & (sh[:, sw].sum(axis=1) > 0.5 * cl)
        r_km = np.sqrt(terr / np.pi)
        a_lab = np.sqrt(K2 * SETTLEMENT / np.maximum(big_j(r_km), 1e-12))
        dens = np.where(land > 0, pop / np.where(land > 0, land, 1.0), 0.0)
        farm = FARM * pop
        cleared = pc[:, sw].sum(axis=1) * land * 100.0 / TAU_P  # ha/yr
        row: dict[str, Any] = {}
        for g, m in groups.items():
            big_l = float(land[m].sum())
            if big_l <= 0:
                continue
            s = m & swdom
            order = np.argsort(-dens[m])
            cum_l = np.cumsum(land[m][order]) / big_l
            cum_p = np.cumsum(pop[m][order]) / max(float(pop[m].sum()), 1e-12)
            row[g] = {
                "land_km2": big_l,
                "population": float(pop[m].sum()),
                "density_per_land": float(pop[m].sum() / big_l),
                "system_share": float((c * land)[m].sum() / big_l),
                "cropped_share": float((pc.sum(axis=1) * land)[m].sum() / big_l),
                "fallow_share": float((fc.sum(axis=1) * land)[m].sum() / big_l),
                "density_per_system": float(pop[m].sum() / max(float((c * land)[m].sum()), 1e-12)),
                "density_per_cropped": float(
                    pop[m].sum() / max(float((pc.sum(axis=1) * land)[m].sum()), 1e-12)
                ),
                "land_share_swidden_dominated": float(land[s].sum() / big_l),
                "land_share_nodes_system_gt_0.05": float(land[m & (c > 0.05)].sum() / big_l),
                "pop_share_in_densest_10pct_land": float(np.interp(0.1, cum_l, cum_p)),
                "swidden_nodes": {
                    "system_share_p10_50_90": _q(c, s),
                    "density_p10_50_90": _q(dens, s),
                    "A0_p10_50_90": _q(a0, s),
                    "theta_p10_50_90": _q(theta, s),
                    "theta_over_b_p10_50_90": _q(theta / B, s),
                    "A_labour_only_p10_50_90": _q(a_lab, s),
                    "territory_km2_p10_50_90": _q(terr, s),
                    "radius_km_p10_50_90": _q(r_km, s),
                    "land_share_territory_below_walking_disc": float(
                        land[s & (terr < 0.999 * np.pi * TERRITORY_KM**2)].sum()
                        / max(float(land[s].sum()), 1e-12)
                    ),
                    "cleared_ha_per_farm_person_yr": float(
                        cleared[s].sum() / max(float(farm[s].sum()), 1e-12)
                    ),
                    "cropped_ha_per_farm_person": float(
                        (pc[:, sw].sum(axis=1) * land * 100.0)[s].sum()
                        / max(float(farm[s].sum()), 1e-12)
                    ),
                },
            }
        out[k] = row
    return out


def main() -> None:
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    res = {}
    for name in sys.argv[2:]:
        run = ROOT / "data" / "cache" / "runs" / name / "out" / "runs" / name
        res[name] = band_rows(run)
    Path(sys.argv[1]).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
