"""Fallow and burning on the combined window (``docs/p7-burn.md``). Diagnostics, nothing
tuned.

    uv run python scripts/p7_burn.py window <out> --variant <v> [--seed 0]
    uv run python scripts/p7_burn.py metrics <out.json> <run> [<run> ...]

**window**: ``p7_win.py``'s window of the p7-win ``main`` (the infield profile, ``d₀`` 1 km,
the p7-win main vital rates ``η`` 0.13/0.12) with the variant's fallow, burning and
per-crop width (:mod:`eranshahr.systems.fallow`), plus snapshots of ``P``, ``F``, ``x`` and
``θ`` every 500 years.

**metrics**: ``p7_win.py``'s metrics plus the swidden and limit diagnostics of
``docs/p7-burn.md`` §4.
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402

# -- the pre-registered values (docs/p7-burn.md §3; set before any run) --------------------

SWIDDEN = ("roots", "milpa")
"""The crops with the fallow equation (yields per planted ha; the owner's decision
2026-12-19): the others have ``τ_f = 0`` (their yields include the fallow, or they are
cropped every year)."""
TAU_P: dict[str, float] = {"roots": 2.0, "milpa": 2.0}
"""``τ_p`` (years cropped), docs/p7-burn.md §3.1."""
X0 = 0.10
"""``x_0``: the live biomass at the end of cropping over the mature forest's, §3.2."""
XT = 0.40
"""``x_t``: the biomass of the fallow when it is cleared again over the mature forest's, §3.2."""
CHI: dict[str, float] = {"roots": float(np.log(XT * (1 - X0) / (X0 * (1 - XT)))),
                         "milpa": float(np.log(XT * (1 - X0) / (X0 * (1 - XT))))}  # fmt: skip
"""``χ_i`` (``τ_f = χ_i / ρ``), docs/p7-burn.md §3.2."""
FALLOW_YEARS: dict[str, float] = {"roots": 20.0, "milpa": 20.0}
"""The comparison: a constant ``τ_f`` (years), docs/p7-burn.md §3.1."""
REGROWTH: dict[str, Any] = {
    "rate": float((np.log(0.9 / 0.1) - np.log(X0 / (1 - X0))) / 66.0),
    "precip": (1000.0, 2000.0),
    "dry": 1.0,
    "temp": (0.0, 20.0),
    "cold": 1.0,
}
"""``ρ(env)`` (:class:`~eranshahr.systems.fallow.RegrowthParams`), docs/p7-burn.md §3.3."""
BURNED = ("roots", "milpa")
"""The crop systems whose new land and returning fallow are burned, docs/p7-burn.md §3.4."""
EPSILON = 1.0
"""``ε`` (【仮置】), docs/p7-burn.md §3.5; the band ×0.1 and ×10."""

VARIANTS: dict[str, dict[str, Any]] = {
    "base": {},
    "fallow": {"fallow": True},
    "fallow-const": {"fallow": "const"},
    "burn": {"burn": EPSILON},
    "both": {"fallow": True, "burn": EPSILON},
    "both-e01": {"fallow": True, "burn": EPSILON * 0.1},
    "both-e10": {"fallow": True, "burn": EPSILON * 10.0},
    "both-h": {"fallow": True, "burn": EPSILON, "width": True},
}
"""docs/p7-burn.md §2."""
EXTRA = ("cropped_land", "fallow_land", "vegetation", "burn_fertility", "intensity_land")


def intensity_options(spec: dict[str, Any]) -> dict[str, Any]:
    from eranshahr.systems.fallow import BurnParams, FallowParams, RegrowthParams

    rho = RegrowthParams(**REGROWTH)
    out: dict[str, Any] = {}
    if spec.get("fallow"):
        const = spec["fallow"] == "const"
        out["fallow"] = FallowParams(
            cropping_years=dict(TAU_P),
            chi=dict(CHI),
            fallow_years=dict(FALLOW_YEARS) if const else None,
            regrowth=rho,
        )
    if spec.get("burn") is not None:
        out["burn"] = BurnParams(conversion=float(spec["burn"]), burned=BURNED, regrowth=rho)
    if spec.get("width"):
        out["width"] = True
    return out


def _win_scenario() -> Any:
    import p7_win

    return p7_win.scenario


_WIN_SCENARIO = _win_scenario()


def scenario(variant: str) -> tuple[Any, dict[str, Any]]:
    import p7_win

    base, changes = _WIN_SCENARIO("infield-g", p7_win.ETA_MAIN)
    spec = VARIANTS[variant]
    opts = intensity_options(spec)
    if not opts:
        return base, changes
    changes = {**changes, "burn_variant": variant, "extra_snapshots": EXTRA}
    o = base.options
    ip = dataclasses.replace(o.cropland.intensity, **opts)
    new_opts = dataclasses.replace(o, cropland=dataclasses.replace(o.cropland, intensity=ip))

    class Burn(base):  # type: ignore[misc,valid-type]
        options = new_opts

    return Burn, changes


def cmd_window(args: argparse.Namespace) -> None:
    import p7_win

    variant = args.variant
    p7_win.VARIANTS = {variant: ("infield-g", p7_win.ETA_MAIN)}
    p7_win.scenario = lambda cap, vital: scenario(variant)
    p7_win.cmd_window(args)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("window")
    w.add_argument("out")
    w.add_argument("--variant", choices=tuple(VARIANTS), required=True)
    w.add_argument("--seed", type=int, default=0)
    w.add_argument("--t0", type=float, default=-7200.0)
    w.add_argument("--t1", type=float, default=0.0)
    args = ap.parse_args()
    if args.cmd == "window":
        cmd_window(args)


if __name__ == "__main__":
    main()
