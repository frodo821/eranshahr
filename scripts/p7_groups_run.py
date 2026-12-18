"""P7-5 observation (``docs/p7-groups.md``): the population groups and the organisation
degree ``O`` as a diagnostic on the existing runs, with the 【仮置】 values of
``docs/p7-design.md`` §8.11. Nothing is judged or tuned; the run is the same as without
the groups system (it only records; checked with ``compare``).

    uv run python scripts/p7_groups_run.py run world <out>       # WorldModelled seed 0, 0-200
    uv run python scripts/p7_groups_run.py run region <out>      # ModelledOnset seed 0, 200-700
    uv run python scripts/p7_groups_run.py analyse <run dir> [--summary PATH]
    uv run python scripts/p7_groups_run.py compare <a> <b>       # identity, groups' tables aside

``WorldModelledGroups`` and ``ModelledOnsetGroups`` (on ``ModelledOnsetTraced``) are the two
scenarios with the groups system added and the demography's ``vital`` record on
(``DemographyParams.vital_state``).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import re
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, ClassVar

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT, ROOT / "scripts"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import numpy as np  # noqa: E402
from numpy.typing import NDArray  # noqa: E402

from eranshahr.engine.system import System  # noqa: E402
from eranshahr.scenario.dsl import Params  # noqa: E402
from eranshahr.systems import GroupsParams, GroupsSystem  # noqa: E402
from p6d_dist_trace import ModelledOnsetTraced  # noqa: E402
from scenarios.world_model import WorldModelled  # noqa: E402

GROUP_TABLES = ("groups.parquet", "groups_year.parquet", "group_events.parquet")
HIGH_O_QUANTILE = 0.9
"""High-O groups for the polity comparison: the top decile of ``O`` in each year (a
description, not a threshold of the model)."""
DOMINANT = 0.5
"""A group's livelihood class is the one with at least this share of its farm labour
(else ``mixed``)."""


class WorldModelledGroups(WorldModelled):
    """``WorldModelled`` with the groups system (P7-5) as a diagnostic."""

    groups_params: ClassVar[GroupsParams] = GroupsParams()

    def system_params(self, p: Params) -> dict[str, Any]:
        sp = super().system_params(p)
        sp["demography"] = dataclasses.replace(sp["demography"], vital_state=True)
        return sp

    def systems(self, p: Params) -> Sequence[System | str]:
        return (*super().systems(p), GroupsSystem(type(self).groups_params))


class WorldModelledGroupsL100(WorldModelledGroups):
    """The sensitivity ``L`` = 100 km (``docs/p7-design.md`` §8.11; D, not judged)."""

    groups_params: ClassVar[GroupsParams] = GroupsParams(length=100_000.0)


class WorldModelledGroupsL300(WorldModelledGroups):
    """The sensitivity ``L`` = 300 km."""

    groups_params: ClassVar[GroupsParams] = GroupsParams(length=300_000.0)


class WorldModelledGroupsPolityW(WorldModelledGroups):
    """``W`` with neighbouring polities (``GroupsParams.polity_neighbours``, the owner's
    remark of 2026-12-18; ``docs/p7-groups.md`` §14)."""

    groups_params: ClassVar[GroupsParams] = GroupsParams(polity_neighbours=True)


VARIANTS: dict[str, type[WorldModelledGroups]] = {
    "default": WorldModelledGroups,
    "L100": WorldModelledGroupsL100,
    "L300": WorldModelledGroupsL300,
    "Wpol": WorldModelledGroupsPolityW,
}


class ModelledOnsetGroups(ModelledOnsetTraced):
    """The regional ``ModelledOnset`` with the groups system (P7-5) as a diagnostic (on the
    traced variant of ``scripts/g4_identity.py``, which only adds the border model's
    diagnostic tables, so that the identity compares the same tables)."""

    def system_params(self, p: Params) -> dict[str, Any]:
        sp = super().system_params(p)
        sp["demography"] = dataclasses.replace(sp["demography"], vital_state=True)
        return sp

    def systems(self, p: Params) -> Sequence[System | str]:
        return (*super().systems(p), GroupsSystem(GroupsParams()))


def run(which: str, out: Path, seed: int = 0, variant: str = "default") -> None:
    t = time.perf_counter()
    if which == "world":
        from scenarios.world import WorldMembers

        sim = WorldMembers(VARIANTS[variant], 0.0, 200.0)(seed)
    else:
        from scenarios.sasanian import Members

        sim = Members(ModelledOnsetGroups, 200.0, 700.0)(seed)
    sim.run()
    sim.write(out)
    print(f"{which}: {time.perf_counter() - t:.1f}s; {sim.timings_text()}", flush=True)


# -- analysis ----------------------------------------------------------------------------


def _cols(path: Path) -> dict[str, NDArray[Any]]:
    import pyarrow.parquet as pq

    tab = pq.read_table(path)
    return {c: np.asarray(tab.column(c).to_pylist()) for c in tab.column_names}


def _q(x: NDArray[Any], qs: Sequence[float] = (0.1, 0.25, 0.5, 0.75, 0.9)) -> dict[str, float]:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if not len(x):
        return {}
    out = {f"p{int(q * 100)}": float(np.quantile(x, q)) for q in qs}
    out |= {"mean": float(x.mean()), "min": float(x.min()), "max": float(x.max()), "n": len(x)}
    return out


def _classes(g: dict[str, NDArray[Any]]) -> NDArray[Any]:
    names = ("farming", "herding", "hunting", "fishing")
    shares = np.stack([np.nan_to_num(g[c].astype(float)) for c in names], axis=1)
    best = np.argmax(shares, axis=1)
    top = shares[np.arange(len(best)), best]
    out = np.array([names[b] for b in best], dtype=object)
    out[top < DOMINANT] = "mixed"
    out[shares.sum(axis=1) == 0] = "none"
    return out


def analyse(d: Path, tau: float = 1_000.0) -> dict[str, Any]:
    g = _cols(d / "groups.parquet")
    y = _cols(d / "groups_year.parquet")
    ev = _cols(d / "group_events.parquet")
    t = g["t"]
    adv = ~np.isnan(g["draw"].astype(float))
    out: dict[str, Any] = {"run": str(d)}
    years = np.unique(t)
    t_first, t_last = float(years[0]), float(years[-1])
    pick = [t_first, float(years[len(years) // 2]), t_last]
    out["years"] = [t_first, t_last]
    out["per_year"] = {
        "groups": _q(y["groups"]),
        "raw_basins": _q(y["raw_basins"]),
        "in_groups_share": _q(y["in_groups"] / y["population"]),
        "uninhabited_share": _q(y["uninhabited"] / y["population"]),
        "off_land_share": _q(y["off_land"] / y["population"]),
        "mass_error_max": float(np.max(y["mass_error"])),
        "operator_builds": int(np.sum(y["operator_built"])),
        "negative_weights": int(np.max(y["negative_weights"])),
        "land_nodes": int(y["land_nodes"][0]),
        "would_births": _q(y["would_births"]),
        "would_births_total": int(np.sum(y["would_births"])),
    }
    out["events"] = {k: int(np.sum(ev["kind"] == k)) for k in ("split", "merge", "new", "end")}
    out["events_per_year"] = {k: v / max(len(years) - 1, 1) for k, v in out["events"].items()}
    out["at"] = {}
    cls = _classes(g)
    for tt in pick:
        s = t == tt
        out["at"][f"{tt:g}"] = {
            "groups": int(s.sum()),
            "N": _q(g["N"][s]),
            "O_end": _q(g["O_end"][s]),
            "O_star": _q(g["O_star"][s]),
            "classes": {c: int(np.sum(cls[s] == c)) for c in np.unique(cls[s])},
            "largest_N": float(np.max(g["N"][s])),
            "N_share_top10": float(np.sort(g["N"][s])[-10:].sum() / g["N"][s].sum()),
        }
    # O and would-be births by livelihood class (advanced group-years)
    by: dict[str, Any] = {}
    for c in ("farming", "herding", "hunting", "fishing", "mixed", "none"):
        s = adv & (cls == c)
        if not s.any():
            continue
        n_gy = int(s.sum())
        prob = g["prob"][s].astype(float)
        by[c] = {
            "group_years": n_gy,
            "O": _q(g["O_end"][s]),
            "O_star": _q(g["O_star"][s]),
            "N": _q(g["N"][s]),
            "S_over_N": _q(g["S"][s] / g["N"][s]),
            "W_over_N": _q(g["W"][s] / g["N"][s]),
            "inflow_over_N": _q(g["inflow"][s] / g["N"][s]),
            "expected_births": float(prob.sum()),
            "would_births": int(np.sum(g["would_birth"][s])),
            "would_births_unowned": int(np.sum(g["would_birth_unowned"][s])),
            "births_per_1e5_group_years": float(prob.sum() / n_gy * 1e5),
            "births_per_1e5_group_years_unowned": float(g["prob_unowned"][s].sum() / n_gy * 1e5),
        }
    out["by_livelihood"] = by
    # the design's prediction (§8.4 4): hunting groups, O* ≈ φ(W/N)/(φ(W/N) + δb), births
    # T_HG O*/τ over 10⁵ years
    s = adv & (cls == "hunting")
    if s.any():
        wn = np.median(g["W"][s] / g["N"][s])
        bn = np.median(np.maximum(g["inflow"][s], 0) / g["N"][s])
        out["prediction_8_4"] = {
            "design": {
                "O_star": 0.004 / (0.004 + 0.04),
                "births_per_1e5_yr": 1e5 * (0.004 / 0.044) / tau,
            },
            "observed_hunting_median_O_star": float(np.median(g["O_star"][s])),
            "observed_hunting_mean_O": float(np.mean(g["O_end"][s])),
            "observed_births_per_1e5_yr_from_mean_O": float(1e5 * np.mean(g["O_end"][s]) / tau),
            "observed_births_per_1e5_group_years_from_prob": float(
                g["prob"][s].sum() / s.sum() * 1e5
            ),
            "median_W_over_N": float(wn),
            "median_inflow_over_N": float(bn),
            "formula_with_observed_ratios": float(0.004 * wn / (0.004 * wn + bn))
            if (0.004 * wn + bn) > 0
            else None,
            "group_years": int(s.sum()),
            "groups": len(np.unique(g["group"][s])),
        }
    # polity-held vs unowned among the high-O groups
    hi = np.zeros(len(t), dtype=bool)
    for tt in years:
        s = adv & (t == tt)
        if s.any():
            cut = np.quantile(g["O_end"][s], HIGH_O_QUANTILE)
            hi |= s & (g["O_end"] >= cut)
    u = g["unowned_share"].astype(float)
    n = g["N"].astype(float)
    if np.isfinite(u).any():
        out["unowned"] = {
            "all_groups_pop_weighted": float(np.nansum(u[adv] * n[adv]) / np.sum(n[adv])),
            "high_O_pop_weighted": float(np.nansum(u[hi] * n[hi]) / np.sum(n[hi])),
            "high_O_group_mean": float(np.nanmean(u[hi])),
            "all_group_mean": float(np.nanmean(u[adv])),
            "high_O_groups_mostly_unowned": float(np.mean(u[hi] > 0.5)),
            "high_O_classes": {c: int(np.sum(cls[hi] == c)) for c in np.unique(cls[hi])},
        }
    # basins against polities (descriptive)
    pol = g["polity"]
    pol_cmp: dict[str, Any] = {}
    for tt in pick:
        s = (t == tt) & (pol != "")
        if not s.any():
            continue
        names, counts = np.unique(pol[s], return_counts=True)
        big = np.argsort(-counts)[:8]
        pol_cmp[f"{tt:g}"] = {
            "polities_with_groups": len(names),
            "groups_per_polity": _q(counts),
            "most_groups": {str(names[k]): int(counts[k]) for k in big},
            "plurality_share": _q(g["polity_share"][s]),
            "groups_in_several_polities": float(np.mean(g["n_polities"][s] > 1)),
            "groups_with_no_polity": int(np.sum((t == tt) & (pol == ""))),
        }
    out["polities"] = pol_cmp
    return out


# -- identity ------------------------------------------------------------------------------


def compare(a: Path, b: Path) -> bool:
    """``scripts/g4_identity.py compare`` with the groups' own tables (and this script's
    ``summary.json``) left out, the ``run.json`` keys that list the systems and name the
    scenario (``systems``, ``order``, ``scenario``, ``files``) ignored, and the scenario's
    class name in the provenance strings of ``border_versions`` (``override:<scenario>
    (initial borders)``) replaced by a placeholder: everything else must be equal."""
    import g4_identity as gi

    gi._SKIP |= {"systems", "order", "scenario", "files"}
    return bool(gi.compare(_filtered(a), _filtered(b)))


_SCENARIO = re.compile(r"override:[\w.]+ \(")


def _filtered(d: Path) -> Path:
    import tempfile

    import pyarrow as pa
    import pyarrow.parquet as pq

    out = Path(tempfile.mkdtemp(prefix="p7g-cmp-"))
    for p in d.iterdir():
        if p.name in (*GROUP_TABLES, "summary.json"):
            continue
        if p.name == "border_versions.parquet":
            tab = pq.read_table(p)
            src = [
                _SCENARIO.sub("override:<scenario> (", x) for x in tab.column("source").to_pylist()
            ]
            tab = tab.set_column(tab.column_names.index("source"), "source", pa.array(src))
            pq.write_table(tab, out / p.name)
            continue
        (out / p.name).symlink_to(p.resolve())
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("which", choices=("world", "region"))
    r.add_argument("out", type=Path)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--variant", default="default", help=f"world only: one of {sorted(VARIANTS)}")
    a = sub.add_parser("analyse")
    a.add_argument("dir", type=Path)
    a.add_argument("--summary", type=Path)
    c = sub.add_parser("compare")
    c.add_argument("a", type=Path)
    c.add_argument("b", type=Path)
    args = ap.parse_args()
    if args.cmd == "run":
        run(args.which, args.out, args.seed, args.variant)
        return 0
    if args.cmd == "analyse":
        res = analyse(args.dir)
        text = json.dumps(res, indent=1, default=float)
        if args.summary:
            args.summary.write_text(text + "\n")
        print(text)
        return 0
    ok = compare(args.a, args.b)
    print("IDENTICAL" if ok else "DIFFERENT")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
