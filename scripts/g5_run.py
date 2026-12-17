# ruff: noqa: E501  (report tables and figure panels: long format strings)
"""G5 validation (``docs/global.md`` §6 G5): the historical mode on the globe, 0-200 CE.
Nothing is tuned to HYDE or to history: the run asks whether anything is *obviously
wrong*.

    uv run python scripts/g5_run.py [--n 8] [--workers 4] [--out data/cache/runs/g5]
    uv run python scripts/g5_run.py --analyse-only

1. **Units and timeline**: the global units (``scenarios.world_borders.world_units``),
   the Cliopatria timeline (raw and corrected), the time to build them.
2. **Ensemble** of ``--n`` members (``WorldMembers(WorldHistorical)``), 0 -> 200, the
   time of each member.
3. **Validation** (as P6c): ownership of every member against the corrected timeline at
   every break; the representation-error floor (IoU of each polity's units against its
   Cliopatria polygons, measured on land on a 15' grid: each cell goes to its nearest
   node's unit); area and population per polity against HYDE 3.5 (over the polity's
   units) and the literature (Rome, Han).
4. **Plausibility checklist** (``docs/global.md`` §6 G5), pass / fail with numbers.
5. Figures ``data/cache/figures/g5_*.png``.

Writes ``summary.json`` to ``--out``.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import shapely  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402
from numpy.typing import NDArray  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

from eranshahr.analysis import run_ensemble  # noqa: E402
from eranshahr.data import DataPaths  # noqa: E402
from eranshahr.data.sources.base import load_raster  # noqa: E402
from eranshahr.data.world import build_global_products  # noqa: E402
from eranshahr.data.world_area import POPULATION_LOWER, POPULATION_UPPER  # noqa: E402
from eranshahr.engine.output import read_snapshots  # noqa: E402
from eranshahr.mesh.assembly import lumped_mass_vector  # noqa: E402
from eranshahr.space.sphere import lonlat_to_unit  # noqa: E402
from eranshahr.state.borders import UNOWNED  # noqa: E402
from eranshahr.viz import equal_earth  # noqa: E402
from scenarios.world import WorldMembers, world_inputs  # noqa: E402
from scenarios.world_borders import (  # noqa: E402
    HAN,
    WorldHistorical,
    _land,
    world_history,
)

ROME = "polity:roman_empire"
YEARS = (1.0, 100.0, 200.0)
SNAP = (0.5, 100.5, 200.5)
SNAP_VARS = ("population", "food_ratio")
LITERATURE = {
    # polity: (year, low, high, source)
    ROME: (14.0, 45e6, 60e6, "Scheidel 2007 (c. 45 M, 14 CE); Frier 2000 (45.5 M, 14 CE); range 45-60 M"),
    str(HAN): (2.0, 57.7e6, 59.6e6, "Hanshu 28 census of 2 CE: 59,594,978 persons (Bielenstein 1947: 57.7 M registered)"),
}  # fmt: skip


def say_factory(t0: float) -> Callable[[str], None]:
    def say(text: str) -> None:
        print(f"[{time.perf_counter() - t0:7.1f}s] {text}", flush=True)

    return say


# ----------------------------------------------------------------------------- sampling


def land_cells(
    paths: DataPaths, factor: int = 3
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Cell centres (lon, lat) and land areas (m²) of the Natural Earth land fraction
    (5') block-averaged by ``factor`` (15'), land cells only."""
    from eranshahr.data.world_area import WORLD

    prod = build_global_products(paths, WORLD.data_config(), missing="skip").products[
        "land_fraction"
    ]
    r = load_raster(prod)
    g = r.grid
    v = np.nan_to_num(np.asarray(r.values[0], dtype=np.float64))
    ny, nx = (g.ny // factor) * factor, (g.nx // factor) * factor
    v = v[:ny, :nx].reshape(ny // factor, factor, nx // factor, factor).mean(axis=(1, 3))
    dlon, dlat = g.dlon * factor, g.dlat * factor
    lon = g.west + (np.arange(nx // factor) + 0.5) * dlon
    lat = g.south + (np.arange(ny // factor) + 0.5) * dlat
    lon2, lat2 = np.meshgrid(lon, lat)
    r_earth = 6_371_007.2
    cell = (
        (r_earth**2)
        * np.radians(dlon)
        * (np.sin(np.radians(lat2 + dlat / 2)) - np.sin(np.radians(lat2 - dlat / 2)))
    )
    keep = v > 0
    return np.column_stack([lon2[keep], lat2[keep]]), (cell * v)[keep]


# ----------------------------------------------------------------------------- analysis


def owners_from_table(path: Path) -> dict[float, dict[str, str]]:
    t = pq.read_table(path, columns=["t", "unit", "owner"]).to_pydict()
    out: dict[float, dict[str, str]] = {}
    for tt, u, o in zip(t["t"], t["unit"], t["owner"], strict=True):
        out.setdefault(float(tt), {})[u] = o
    return out


def polity_table(path: Path) -> dict[tuple[float, str], dict[str, float]]:
    t = pq.read_table(path).to_pylist()
    return {(float(r["t"]), str(r["polity"])): r for r in t}


def components(units: Any, members: set[Any], through: set[Any]) -> list[set[Any]]:
    """Connected pieces of ``members`` over the unit adjacency, passing also through
    ``through`` (pieces reported without the ``through`` units)."""
    adj = units.adjacency()
    allowed = members | through
    seen: set[Any] = set()
    out = []
    for u in sorted(members, key=str):
        if u in seen:
            continue
        stack, comp = [u], set()
        seen.add(u)
        while stack:
            x = stack.pop()
            comp.add(x)
            for y in adj[x]:
                if y in allowed and y not in seen:
                    seen.add(y)
                    stack.append(y)
        out.append(comp & members)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--analyse-only", action="store_true")
    ap.add_argument(
        "--no-plague",
        type=Path,
        default=None,
        help="a run directory of the same seeds without the Antonine plague (the effect at 200)",
    )
    args = ap.parse_args()
    paths = DataPaths.default()
    out = args.out or paths.cache_dir("runs", "g5")
    out.mkdir(parents=True, exist_ok=True)
    figs = paths.cache_dir("figures")
    figs.mkdir(parents=True, exist_ok=True)
    say = say_factory(time.perf_counter())
    summary_path = out / "summary.json"
    summary: dict[str, Any] = json.loads(summary_path.read_text()) if summary_path.exists() else {}

    t = time.perf_counter()
    inputs = world_inputs()
    t_inputs = time.perf_counter() - t
    t = time.perf_counter()
    hist = world_history(inputs)
    t_hist = time.perf_counter() - t
    area = inputs.area
    mesh = area.mesh
    units = hist.units
    tl = hist.timeline
    say(f"inputs {t_inputs:.0f}s, units and timeline {t_hist:.0f}s")
    land_ids = [u for u in units.ids if not units.properties(u).get("water")]
    {str(u): units.area(u) for u in units.ids}
    land = _land(inputs, 0.0)
    mass = lumped_mass_vector(mesh)
    land_m2 = mass * land
    unit_land = {str(u): float(land_m2[units.nodes_of(u)].sum()) for u in units.ids}
    nn = np.array([len(units.nodes_of(u)) for u in land_ids])
    la = np.array([unit_land[str(u)] for u in land_ids]) / 1e6
    summary["units"] = {
        "total": len(units.ids), "land": len(land_ids), "water": len(units.ids) - len(land_ids),
        "pieces": sum("." in str(u) for u in units.ids),
        "nodes_per_unit": {"p10": float(np.percentile(nn, 10)), "median": float(np.median(nn)), "p90": float(np.percentile(nn, 90))},
        "land_km2": {"p10": float(np.percentile(la, 10)), "median": float(np.median(la)), "p90": float(np.percentile(la, 90))},
        "single_node_units": int((nn == 1).sum()),
    }  # fmt: skip
    summary["timeline"] = {
        "breaks_raw": len(hist.raw.breaks), "breaks": list(tl.breaks),
        "changes": len(hist.plan_base.changes()), "polities_named": len([v for v in set(hist.crosswalk.values()) if v]),
        "polities_holding": len(tl.polities()),
        "relations": [f"{r.kind} {r.a} {r.b} {r.start:g}-{r.end:g}" for r in hist.relations],
        "seconds_inputs": t_inputs, "seconds_units_timeline": t_hist,
    }  # fmt: skip

    # -- ensemble ------------------------------------------------------------------------
    if not args.analyse_only:
        factory = WorldMembers(WorldHistorical, snapshot_times=SNAP, snapshot_variables=SNAP_VARS)
        secs: dict[int, float] = {}

        def progress(seed: int, s: float) -> None:
            secs[seed] = s
            say(f"member {seed} done in {s:.1f}s")

        t = time.perf_counter()
        run_ensemble(
            factory, range(args.n), out / "members", workers=args.workers, progress=progress
        )
        summary["ensemble"] = {"members": args.n, "workers": args.workers,
                               "wall_seconds": time.perf_counter() - t, "member_seconds": secs}  # fmt: skip
    member_dirs = sorted((out / "members" / "members").glob("seed-*"))
    say(f"{len(member_dirs)} members")

    # -- 1. ownership against the timeline at every break ---------------------------------
    mismatch: dict[str, int] = {}
    tables = []
    for d in member_dirs:
        owners = owners_from_table(d / "borders.parquet")
        tables.append(owners)
        bad = 0
        for k, b in enumerate(tl.breaks):
            row = owners.get(float(b))
            ref = tl.owners[k]
            if row is None:
                bad += len(ref)
                continue
            bad += sum(row[str(u)] != str(ref[u]) for u in tl.units)
        mismatch[d.name] = bad
    summary["replay"] = {"breaks": len(tl.breaks), "mismatched_unit_breaks": mismatch}
    say(f"ownership vs timeline: {mismatch}")

    # -- 2. IoU on a 15' land grid ---------------------------------------------------------
    cells, cell_w = land_cells(paths)
    _, cell_node = cKDTree(mesh.nodes).query(lonlat_to_unit(cells))
    cell_unit = units.labels[cell_node]
    rows = hist.rows
    polity_cells_cache: dict[tuple[str, float], NDArray[np.bool_]] = {}

    def polygon_cells(pid: str, year: float) -> NDArray[np.bool_]:
        key = (pid, year)
        if key not in polity_cells_cache:
            geoms = [r.geometry for r in rows if str(r.polity) == pid and r.valid_in(year)]
            m = np.zeros(len(cells), dtype=bool)
            if geoms:
                g = shapely.union_all(geoms)
                x0, y0, x1, y1 = g.bounds
                box = (
                    (cells[:, 0] >= x0)
                    & (cells[:, 0] <= x1)
                    & (cells[:, 1] >= y0)
                    & (cells[:, 1] <= y1)
                )
                idx = np.flatnonzero(box)
                shapely.prepare(g)
                m[idx[shapely.contains_xy(g, cells[idx, 0], cells[idx, 1])]] = True
            polity_cells_cache[key] = m
        return polity_cells_cache[key]

    {u: k for k, u in enumerate(units.ids)}
    iou: dict[str, dict[str, float]] = {}
    poly_area: dict[str, dict[str, float]] = {}
    for b in tl.breaks:
        own = hist.raw.owner_at(b)  # the floor: the dataset's own majority, before curated events
        owner_of_unit = np.array([str(own[u]) for u in units.ids], dtype=object)
        cell_owner = owner_of_unit[cell_unit]
        names = {str(r.polity) for r in rows if r.valid_in(b)} | {
            str(p) for p in set(own.values()) - {UNOWNED}
        }
        for pid in sorted(names):
            in_units = cell_owner == pid
            in_poly = polygon_cells(pid, b)
            union = float(cell_w[in_units | in_poly].sum())
            poly_area.setdefault(pid, {})[f"{b:g}"] = float(cell_w[in_poly].sum())
            if union > 0:
                iou.setdefault(pid, {})[f"{b:g}"] = float(cell_w[in_units & in_poly].sum()) / union
    summary["iou"] = iou
    say("IoU done")

    # -- 3. area and population per polity -------------------------------------------------
    hyde = {}
    for variant, layer in (
        ("base", "population_density"),
        ("lower", POPULATION_LOWER),
        ("upper", POPULATION_UPPER),
    ):
        for y in (0.0, 100.0, 200.0):
            rho = np.clip(
                np.nan_to_num(np.asarray(area.layers[layer].values(y, mesh.nodes))), 0, None
            )
            hyde[(variant, y)] = rho * mass
    ptabs = [polity_table(d / "polity.parquet") for d in member_dirs]
    per_polity: dict[str, Any] = {}
    for y in YEARS:
        own = tl.owner_at(y)
        hy = 0.0 if y < 50 else (100.0 if y < 150 else 200.0)
        by: dict[str, list[Any]] = {}
        for u in units.ids:
            p = str(own[u])
            if p != str(UNOWNED):
                by.setdefault(p, []).append(u)
        for p, us in by.items():
            nodes = np.concatenate([units.nodes_of(u) for u in us])
            pops = [pt[(y, p)]["population"] for pt in ptabs if (y, p) in pt]
            sold = [pt[(y, p)]["soldiers"] for pt in ptabs if (y, p) in pt]
            capped = [
                abs(pt[(y, p)]["soldiers"] - 0.01 * pt[(y, p)]["population"])
                < 1e-6 * max(1.0, pt[(y, p)]["soldiers"])
                for pt in ptabs
                if (y, p) in pt
            ]
            prow: dict[str, Any] = {
                "units": len(us),
                "unit_land_km2": float(land_m2[nodes].sum() / 1e6),
                "polygon_land_km2": poly_area.get(p, {}).get(
                    f"{max(b for b in tl.breaks if b <= y):g}", 0.0
                )
                / 1e6,
                "model_pop_median": float(np.median(pops)) if pops else float("nan"),
                "model_pop_p5_p95": [float(np.percentile(pops, 5)), float(np.percentile(pops, 95))]
                if pops
                else [],
                "hyde_year": hy,
                "hyde_base": float(hyde[("base", hy)][nodes].sum()),
                "hyde_lower": float(hyde[("lower", hy)][nodes].sum()),
                "hyde_upper": float(hyde[("upper", hy)][nodes].sum()),
                "soldiers_median": float(np.median(sold)) if sold else 0.0,
                "mobilisation_cap_binds": float(np.mean(capped)) if capped else float("nan"),
            }
            prow["density_per_land_km2"] = prow["model_pop_median"] / max(
                prow["unit_land_km2"], 1e-9
            )
            prow["ratio_hyde"] = prow["model_pop_median"] / max(prow["hyde_base"], 1.0)
            per_polity.setdefault(f"{y:g}", {})[p] = prow
    summary["polities"] = per_polity
    lit: dict[str, dict[str, Any]] = {}
    for p, (y, lo, hi, src) in LITERATURE.items():
        pops = [pt[(y, p)]["population"] for pt in ptabs if (y, p) in pt]
        med = float(np.median(pops)) if pops else float("nan")
        lit[p] = {"year": y, "model_median": med, "low": lo, "high": hi, "source": src,
                  "ratio_to_range": [med / hi, med / lo]}  # fmt: skip
    summary["literature"] = lit

    # -- the Antonine plague: drawn mortality, deaths, effect at 200 --------------------------
    plague: dict[str, Any] = {}
    for d in member_dirs:
        run = json.loads((d / "run.json").read_text())
        m = run.get("params", {}).get("antonine_mortality")
        dem = pq.read_table(d / "demography.parquet", columns=["t", "epidemic_deaths"]).to_pydict()
        pt = polity_table(d / "polity.parquet")
        snap = read_snapshots(d / "snapshots.npz")
        prec: dict[str, Any] = {
            "mortality_drawn": m,
            "epidemic_deaths": float(np.sum(dem["epidemic_deaths"])),
            "rome": {
                f"{t:g}": pt[(t, ROME)]["population"]
                for t in (164.0, 180.0, 200.0)
                if (t, ROME) in pt
            },
            "world_200": float(snap[("population", 200.5)].sum()),
        }
        if args.no_plague is not None:
            other = args.no_plague / "members" / "members" / d.name
            if other.exists():
                so = read_snapshots(other / "snapshots.npz")
                po = polity_table(other / "polity.parquet")
                prec["same_before_165"] = bool(
                    np.array_equal(snap[("population", 100.5)], so[("population", 100.5)])
                )
                prec["world_200_no_plague"] = float(so[("population", 200.5)].sum())
                prec["rome_200_no_plague"] = po[(200.0, ROME)]["population"]
                prec["world_200_change"] = prec["world_200"] / prec["world_200_no_plague"] - 1.0
                prec["rome_200_change"] = prec["rome"]["200"] / prec["rome_200_no_plague"] - 1.0
        plague[d.name] = prec
    summary["antonine_plague"] = plague

    # -- 4. checklist -----------------------------------------------------------------------
    items: list[dict[str, Any]] = []

    def item(
        group: str, name: str, criterion: str, value: Any, ok: bool | None, note: str = ""
    ) -> None:
        items.append(
            {
                "group": group,
                "item": name,
                "criterion": criterion,
                "value": value,
                "pass": ok,
                "note": note,
            }
        )

    # zero or absurd area
    named = sorted({str(r.polity) for r in rows})
    holding = {str(p) for p in tl.polities()}
    zero = []
    for p in named:
        if p in holding:
            continue
        a = max(poly_area.get(p, {"0": 0.0}).values()) / 1e6
        zero.append((p, round(a)))
    zero.sort(key=lambda x: -x[1])
    unit_median = float(np.median(la))
    big_zero = [z for z in zero if z[1] > 2 * unit_median]
    item(
        "area",
        "polities with no unit",
        f"none whose largest polygon land area exceeds 2 median units ({2 * unit_median:,.0f} km²)",
        {"count": len(zero), "of": len(named), "largest": zero[:8], "above_2_units": big_zero},
        not big_zero,
        "the representation floor: a polity under about one unit cannot hold a majority",
    )
    absurd = []
    for yk, tab in per_polity.items():
        for p, r in tab.items():
            if r["polygon_land_km2"] >= 3 * unit_median:
                q = r["unit_land_km2"] / max(r["polygon_land_km2"], 1.0)
                if not 0.5 <= q <= 2.0:
                    absurd.append((yk, p, round(q, 2)))
    item(
        "area",
        "unit area / polygon land area",
        "0.5-2 for polities over 3 median units",
        absurd or "all within",
        not absurd,
    )

    # polygon coverage of a unit (fraction of its nodes inside a polity's polygons)
    lonlat = hist.lonlat
    union_cache: dict[tuple[str, float], Any] = {}

    def polygon(pid: str, year: float) -> Any:
        key = (pid, year)
        if key not in union_cache:
            geoms = [r.geometry for r in rows if str(r.polity) == pid and r.valid_in(year)]
            union_cache[key] = shapely.union_all(geoms) if geoms else None
            if union_cache[key] is not None:
                shapely.prepare(union_cache[key])
        return union_cache[key]

    def coverage(pid: str, year: float, u: Any) -> float:
        g = polygon(pid, year)
        if g is None:
            return 0.0
        n = units.nodes_of(u)
        return float(shapely.contains_xy(g, lonlat[n, 0], lonlat[n, 1]).mean())

    # flicker: A -> B -> A within 20 years in the timeline. A flip is the dataset's own
    # back-and-forth when A's polygon coverage of the unit itself drops and comes back
    # (by 0.1 or more); otherwise the majority alone flipped (threshold flicker).
    flips, threshold_flips, changes_per_unit = [], [], []
    for u in tl.units:
        seq = [(b, tl.owners[k][u]) for k, b in enumerate(tl.breaks)]
        ch = [i for i in range(1, len(seq)) if seq[i][1] != seq[i - 1][1]]
        changes_per_unit.append(len(ch))
        for i, j in itertools.pairwise(ch):
            if seq[j][1] == seq[i - 1][1] and seq[j][0] - seq[i][0] <= 20:
                pa = str(seq[i - 1][1])
                rec = (str(u), pa, str(seq[i][1]), seq[i][0], seq[j][0])
                flips.append(rec)
                if pa == str(UNOWNED):
                    continue  # the polity B came and went: its polygon did
                c0, c1, c2 = (coverage(pa, seq[x][0], u) for x in (i - 1, i, j))
                if not (c0 - c1 >= 0.1 and c2 - c1 >= 0.1):
                    curated = any(
                        tl.owners[x][u] != hist.raw.owner_at(seq[x][0])[u] for x in (i - 1, i, j)
                    )
                    if not curated:
                        threshold_flips.append((*rec, round(c0, 2), round(c1, 2), round(c2, 2)))
    cpu = np.array(changes_per_unit)
    flip_kinds: dict[str, int] = {}
    for _, fa, bb, _, _ in flips:
        key = f"{fa} -> {bb}"
        flip_kinds[key] = flip_kinds.get(key, 0) + 1
    item(
        "flicker",
        "A -> B -> A within 20 years (timeline)",
        "every one is the dataset's own back-and-forth (A's polygon leaves the unit and comes back)",
        {
            "count": len(flips),
            "threshold only": threshold_flips,
            "by pair": dict(sorted(flip_kinds.items(), key=lambda kv: -kv[1])[:10]),
            "units changing owner >= 3 times": int((cpu >= 3).sum()),
            "max changes": int(cpu.max()),
        },
        len(threshold_flips) == 0,
    )
    run_flicker = 0
    for owners in tables:
        ts = sorted(owners)
        for a, b in itertools.pairwise(ts):
            if not any(a < x <= b for x in tl.breaks):
                run_flicker += sum(owners[a][k] != owners[b][k] for k in owners[a])
    item("flicker", "owner changes between breaks (run)", "0", run_flicker, run_flicker == 0)

    # exclaves: pieces of a polity's units apart from its largest piece, explained by
    # water between them, by separate parts of its polygon, by a corridor of the polygon
    # narrower than a unit (the pieces join through units the polygon touches but does
    # not hold by majority), or by a curated event (the units differ from the dataset)
    water_units = {u for u in units.ids if units.properties(u).get("water")}
    unexplained: list[Any] = []
    why = {
        "across water": 0,
        "separate polygon part": 0,
        "corridor narrower than a unit": 0,
        "curated event": 0,
    }
    for k, b in enumerate(tl.breaks):
        own = tl.owners[k]
        raw = hist.raw.owner_at(b)
        held: dict[Any, set[Any]] = {}
        for u, p in own.items():
            if p != UNOWNED:
                held.setdefault(p, set()).add(u)
        for p, held_us in held.items():
            pieces = sorted(
                components(units, held_us, set()), key=lambda c: (-len(c), sorted(map(str, c)))
            )
            if len(pieces) < 2:
                continue
            via_water = components(units, held_us, water_units)
            g = polygon(str(p), b)
            parts = list(shapely.get_parts(g)) if g is not None else []
            touched = {
                u
                for u in units.ids
                if u not in held_us and g is not None and coverage(str(p), b, u) > 0
            }
            via_corridor = components(units, held_us, touched)

            def part_of(c: set[Any], parts: list[Any] = parts) -> int:
                nodes = np.concatenate([units.nodes_of(u) for u in c])
                votes = [
                    int(shapely.contains_xy(q, lonlat[nodes, 0], lonlat[nodes, 1]).sum())
                    for q in parts
                ]
                return int(np.argmax(votes)) if votes and max(votes) > 0 else -1

            main_part = part_of(pieces[0])
            for c in pieces[1:]:
                if any(own[u] != raw[u] for u in c):
                    why["curated event"] += 1
                elif any(c <= v and pieces[0] <= v for v in via_water):
                    why["across water"] += 1
                elif part_of(c) != main_part:
                    why["separate polygon part"] += 1
                elif any(c <= v and pieces[0] <= v for v in via_corridor):
                    why["corridor narrower than a unit"] += 1
                else:
                    unexplained.append(
                        (f"{b:g}", str(p), len(c), [str(u) for u in sorted(c, key=str)][:3])
                    )
    item(
        "exclaves",
        "pieces of a polity apart from its main piece",
        "explained (water, a separate polygon part, a corridor narrower than a unit, a curated event)",
        {
            **why,
            "unexplained": len(unexplained),
            "unexplained (break, polity, units)": unexplained[:12],
        },
        len(unexplained) == 0,
    )

    # artefacts
    lon, lat = hist.lonlat[:, 0], hist.lonlat[:, 1]
    span = [u for u in units.ids if np.ptp(lon[units.nodes_of(u)]) > 180]
    owned_ever = {u for o in tl.owners for u, p in o.items() if p != UNOWNED}
    dl = [str(u) for u in owned_ever if (np.abs(lon[units.nodes_of(u)]) > 170).any()]
    polar = [str(u) for u in owned_ever if (np.abs(lat[units.nodes_of(u)]) > 66).any()]
    item(
        "artefacts",
        "date line (|lon| > 170)",
        "no owned unit, units crossing it are whole",
        {"units crossing": len(span), "owned units there": dl},
        not dl,
    )
    item(
        "artefacts",
        "poles (|lat| > 66)",
        "no owned unit (no polity reaches there in Cliopatria)",
        polar,
        not polar,
    )
    item("artefacts", "chart seams", "-", "node-set units: no chart, no cut integral", None)

    # population orders of magnitude
    odd = []
    for yk, tab in per_polity.items():
        for p, r in tab.items():
            d = r["density_per_land_km2"]
            if not 0.05 <= d <= 300 or not 0.2 <= r["ratio_hyde"] <= 5:
                odd.append((yk, p, round(d, 2), round(r["ratio_hyde"], 2)))
    item(
        "population",
        "density 0.05-300 /km² and model/HYDE 0.2-5 per polity",
        "all",
        odd or "all within",
        not odd,
    )
    for p, r in lit.items():
        ok = 0.5 * r["low"] <= r["model_median"] <= 2 * r["high"]
        item(
            "population",
            f"{p} at {r['year']:g} vs literature",
            "0.5 x low - 2 x high",
            {k: r[k] for k in ("model_median", "low", "high")},
            ok,
            r["source"],
        )

    # caps and clamps
    caps = {
        y: sorted(p for p, r in tab.items() if r["mobilisation_cap_binds"] > 0.5)
        for y, tab in per_polity.items()
    }
    item(
        "clamps",
        "mobilisation cap (1 % of the population) binds",
        "diagnostic",
        caps,
        None,
        "the other bound is the tax grain / soldier cost (1,500 kg)",
    )
    marg = [
        tl.share[k][u]
        for k in range(len(tl.breaks))
        for u in tl.units
        if tl.owners[k][u] != UNOWNED and np.isfinite(tl.share[k][u])
    ]
    marg_a = np.array(marg)
    item(
        "clamps",
        "owned units won by a narrow majority (coverage 0.5-0.6)",
        "diagnostic",
        {"share": float(((marg_a >= 0.5) & (marg_a < 0.6)).mean())},
        None,
    )
    fr = []
    for d in member_dirs:
        s = read_snapshots(d / "snapshots.npz")
        pop, ratio = s[("population", 200.5)], s[("food_ratio", 200.5)]
        w = pop / pop.sum()
        fr.append((float(w[ratio >= 1.5].sum()), float(w[ratio <= 0.2].sum())))
    fr_a = np.array(fr)
    item(
        "clamps",
        "food ratio at saturation (1.5) / floor (0.2), year 200",
        "< 10 % / < 1 % of people",
        {"saturation": float(fr_a[:, 0].max()), "floor": float(fr_a[:, 1].max())},
        bool(fr_a[:, 0].max() < 0.1 and fr_a[:, 1].max() < 0.01),
    )
    summary["checklist"] = items

    # -- 5. figures ---------------------------------------------------------------------------
    summary["figures"] = figures(figs, mesh, units, tl, hist, iou, poly_area, unit_median, say)
    summary["figures"].append(
        plague_figure(figs, member_dirs, args.no_plague, summary["antonine_plague"], say)
    )
    summary_path.write_text(json.dumps(summary, indent=1, sort_keys=True, default=str) + "\n")

    print("\nunits", json.dumps(summary["units"]))
    print("timeline", {k: v for k, v in summary["timeline"].items() if k != "breaks"})
    if "ensemble" in summary:
        ms = summary["ensemble"]["member_seconds"]
        print(
            "ensemble wall",
            round(summary["ensemble"]["wall_seconds"]),
            "member s",
            {k: round(v) for k, v in ms.items()},
        )
    print("replay", summary["replay"])
    print(
        "\npolities (year: units, unit km², polygon km², model M [p5-p95], HYDE M [lower-upper], IoU)"
    )
    for yk, tab in per_polity.items():
        for p, r in sorted(tab.items(), key=lambda kv: -kv[1]["model_pop_median"]):
            if r["unit_land_km2"] < 2e5:
                continue
            b = max(bb for bb in tl.breaks if bb <= float(yk))
            print(
                f"  {yk:>3} {p:<42} {r['units']:4d} {r['unit_land_km2'] / 1e3:7.0f}k {r['polygon_land_km2'] / 1e3:7.0f}k "
                f"{r['model_pop_median'] / 1e6:6.2f} [{r['model_pop_p5_p95'][0] / 1e6:5.2f}-{r['model_pop_p5_p95'][1] / 1e6:5.2f}] "
                f"{r['hyde_base'] / 1e6:6.2f} [{r['hyde_lower'] / 1e6:5.2f}-{r['hyde_upper'] / 1e6:5.2f}] "
                f"IoU {iou.get(p, {}).get(f'{b:g}', float('nan')):.2f}"
            )
    print("\nliterature", json.dumps(lit, default=str))
    print(
        "\nAntonine plague (seed: mortality drawn, epidemic deaths M, Rome 164/180/200 M, change at 200 vs no plague: Rome, world)"
    )
    for k, r in summary["antonine_plague"].items():
        rome = r["rome"]
        print(
            f"  {k}: {r['mortality_drawn']:.3f}  {r['epidemic_deaths'] / 1e6:5.2f}  "
            f"{rome.get('164', np.nan) / 1e6:5.1f} {rome.get('180', np.nan) / 1e6:5.1f} {rome.get('200', np.nan) / 1e6:5.1f}  "
            f"{r.get('rome_200_change', np.nan):+.3f} {r.get('world_200_change', np.nan):+.4f}  same before: {r.get('same_before_165')}"
        )
    print("\nchecklist")
    for it in items:
        mark = {True: "PASS", False: "FAIL", None: "diag"}[it["pass"]]
        print(
            f"  [{mark}] {it['group']}: {it['item']}: {json.dumps(it['value'], default=str)[:400]}"
        )
    print(f"\nwrote {summary_path}")
    return 0


# ----------------------------------------------------------------------------- figures


def _dual_cells(mesh: Any) -> tuple[NDArray[np.float64], NDArray[np.intp]]:
    """The median-dual quads (node, edge midpoint, centroid, edge midpoint) as unit
    vectors ``(3M, 4, 3)`` and their nodes."""
    x = mesh.nodes
    tri = np.asarray(mesh.triangles)
    c = x[tri].mean(axis=1)
    quads, owner = [], []
    for k in range(3):
        a, b, d = tri[:, k], tri[:, (k + 1) % 3], tri[:, (k + 2) % 3]
        q = np.stack([x[a], 0.5 * (x[a] + x[b]), c, 0.5 * (x[a] + x[d])], axis=1)
        quads.append(q)
        owner.append(a)
    q = np.concatenate(quads)
    q /= np.linalg.norm(q, axis=2, keepdims=True)
    return q, np.concatenate(owner)


def _project_quads(
    q: NDArray[np.float64], radius: float
) -> tuple[list[NDArray[np.float64]], NDArray[np.intp]]:
    """Equal Earth polygons (km) of the quads; a quad across the antimeridian is drawn
    twice, shifted by ±2π (clipped to the map outline later). Returns the polygons and
    the index of the quad each came from."""
    m = q.shape[0]
    lon = np.arctan2(q[..., 1], q[..., 0])
    cross = lon.max(axis=1) - lon.min(axis=1) > np.pi
    flat = q.reshape(-1, 3)
    xy = (equal_earth(flat, radius=radius) / 1e3).reshape(m, 4, 2)
    polys = list(xy[~cross])
    idx = list(np.flatnonzero(~cross))
    for i in np.flatnonzero(cross):
        for sign in (1.0, -1.0):
            shift = np.where(lon[i] * sign < 0, sign * 2 * np.pi, 0.0)
            polys.append(equal_earth(q[i], radius=radius, lon_shift=shift) / 1e3)
            idx.append(i)
    return polys, np.asarray(idx, dtype=np.intp)


def _outline(radius: float) -> NDArray[np.float64]:
    beta = np.linspace(-np.pi / 2, np.pi / 2, 181)
    right = np.column_stack(
        [np.cos(beta) * np.cos(np.pi - 1e-9), np.cos(beta) * np.sin(np.pi - 1e-9), np.sin(beta)]
    )
    left = right.copy()
    left[:, 1] *= -1
    r = equal_earth(right, radius=radius) / 1e3
    lft = equal_earth(left, radius=radius) / 1e3
    return np.concatenate([r, lft[::-1]])


def _rings(geom: Any, radius: float) -> list[NDArray[np.float64]]:
    out = []
    for part in shapely.get_parts(geom):
        for ring in [part.exterior, *part.interiors]:
            c = np.asarray(shapely.get_coordinates(shapely.segmentize(ring, 0.5)))
            if len(c) < 2:
                continue
            xy = equal_earth(lonlat_to_unit(c), radius=radius) / 1e3
            jump = np.flatnonzero(np.abs(np.diff(c[:, 0])) > 180.0) + 1
            out += np.split(xy, jump)
    return out


COLOURS: dict[str, str] = {
    "polity:roman_empire": "#c2549b",
    "polity:parthian_empire": "#1aa3a3",
    "polity:han_dynasty": "#d1495b",
    "polity:xin_dynasty": "#d1495b",
    "polity:xiongnu": "#b5651d",
    "polity:xianbei": "#2a78b5",
    "polity:kushan_empire": "#7b5ea7",
    "polity:satavahana_dynasty": "#5a6e2a",
    "polity:indo_scythians": "#e3a32b",
    "polity:indo_parthians": "#3a9e5f",
    "polity:western_satraps": "#a83c3c",
    "polity:protectorate_of_the_western_regions": "#3a9e5f",
    "polity:yuezhi": "#4d6fa8",
    "polity:funan": "#4d6fa8",
}
"""Fixed colours of the large polities (neighbours apart); every other polity is a light
neutral with its outline and a direct label."""
OTHER, NONE, WATER = "#b9b9b9", "#ececec", "#ffffff"


def _box_limits(
    radius: float, west: float, east: float, south: float, north: float
) -> tuple[float, float, float, float]:
    lon, lat = np.meshgrid(np.linspace(west, east, 60), np.linspace(south, north, 30))
    xy = (
        equal_earth(lonlat_to_unit(np.column_stack([lon.ravel(), lat.ravel()])), radius=radius)
        / 1e3
    )
    return xy[:, 0].min(), xy[:, 0].max(), xy[:, 1].min(), xy[:, 1].max()


def _draw_owners(
    ax: Any, polys: list[Any], fc: list[str], hist: Any, y: float, radius: float, lw: float = 0.4
) -> None:
    ax.add_collection(PolyCollection(polys, facecolors=fc, edgecolors=fc, linewidths=0.15))
    for r in hist.rows:
        if r.valid_in(y):
            for seg in _rings(r.geometry, radius):
                ax.plot(seg[:, 0], seg[:, 1], color="black", lw=lw)


def _labels(
    ax: Any,
    mesh: Any,
    units: Any,
    own: Mapping[Any, Any],
    min_units: int,
    box: tuple[float, float, float, float],
    clients: Mapping[str, str] | None = None,
) -> None:
    """Direct labels at each polity's centre, largest first; a label that would overlap
    one already placed (or leave the panel) is dropped. ``clients``: polity -> overlord
    (the label says so)."""
    fig = ax.figure
    renderer = fig.canvas.get_renderer()
    placed: list[Any] = []
    by: dict[str, list[Any]] = {}
    for u in units.ids:
        if own[u] != UNOWNED:
            by.setdefault(str(own[u]), []).append(u)
    for p, us in sorted(by.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        if len(us) < min_units:
            continue
        nodes = np.concatenate([units.nodes_of(u) for u in us])
        v = mesh.nodes[nodes].mean(axis=0)
        x, yy = equal_earth((v / np.linalg.norm(v))[None], radius=mesh.radius)[0] / 1e3
        if not (box[0] < x < box[1] and box[2] < yy < box[3]):
            continue
        name = p.split(":")[1].replace("_", " ")
        if clients and p in clients:
            name += f"\n(client of {clients[p].split(':')[1].replace('_', ' ')})"
        t = ax.text(x, yy, name, fontsize=7, ha="center", va="center", color="#1a1a1a",
                    bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": "none", "alpha": 0.75})  # fmt: skip
        bb = t.get_window_extent(renderer).expanded(1.05, 1.15)
        if any(bb.overlaps(q) for q in placed):
            t.remove()
        else:
            placed.append(bb)


def figures(figs: Path, mesh: Any, units: Any, tl: Any, hist: Any, iou: Mapping[str, Any],
            poly_area: Mapping[str, Mapping[str, float]], unit_median: float,
            say: Callable[[str], None]) -> list[str]:  # fmt: skip
    from matplotlib.collections import LineCollection

    made = []
    radius = mesh.radius
    q, qnode = _dual_cells(mesh)
    polys, qidx = _project_quads(q, radius)
    lab = units.labels[qnode[qidx]]
    water = np.array([bool(units.properties(u).get("water")) for u in units.ids])

    def colours(y: float) -> list[str]:
        own = tl.owner_at(y)
        owner = [str(own[u]) for u in units.ids]
        per_unit = [WATER if water[k] else (NONE if owner[k] == str(UNOWNED) else COLOURS.get(owner[k], OTHER))
                    for k in range(len(owner))]  # fmt: skip
        return [per_unit[k] for k in lab]

    # 1. the polities at 1, 100, 200 (Old World; Mesoamerica inset; no polity elsewhere)
    old = _box_limits(radius, -18.0, 150.0, -12.0, 62.0)
    meso = _box_limits(radius, -106.0, -84.0, 10.0, 24.0)
    w_km, h_km = old[1] - old[0], old[3] - old[2]
    fig, axes = plt.subplots(3, 1, figsize=(13, 3 * 13 * h_km / w_km + 1.2), layout="constrained")
    for ax, y in zip(axes, YEARS, strict=True):
        own = tl.owner_at(y)
        fc = colours(y)
        _draw_owners(ax, polys, fc, hist, y, radius)
        ax.set_xlim(old[0], old[1])
        ax.set_ylim(old[2], old[3])
        ax.set_aspect("equal")
        ax.set_axis_off()
        clients = {str(r.a): str(r.b) for r in hist.relations if r.kind == "client" and r.active(y)}
        _labels(ax, mesh, units, own, 3, old, clients)
        n_pol = len({p for p in own.values()} - {UNOWNED})
        ax.set_title(f"year {y:g}: {n_pol} polities hold units", fontsize=10, loc="left")
        ins = ax.inset_axes((0.0, 0.0, 0.17, 0.25))
        _draw_owners(ins, polys, fc, hist, y, radius, lw=0.5)
        ins.set_xlim(meso[0], meso[1])
        ins.set_ylim(meso[2], meso[3])
        ins.set_aspect("equal")
        ins.set_xticks([])
        ins.set_yticks([])
        for sp in ins.spines.values():
            sp.set_color("#888888")
        ins.set_title("Mesoamerica", fontsize=7)
        _labels(ins, mesh, units, own, 1, meso)
    fig.suptitle("G5: units coloured by owner (Cliopatria v0.2.2 majority, corrected); black: Cliopatria polygons; "
                 "light grey: no polity. Nothing is owned outside these two windows.", fontsize=9)  # fmt: skip
    fig.savefig(figs / "g5_polities.png", dpi=150)
    plt.close(fig)
    made.append(str(figs / "g5_polities.png"))
    say("figure g5_polities.png")

    # 2. zoom on the Old World at year 100 with the unit borders
    fig, ax = plt.subplots(figsize=(14, 14 * h_km / w_km + 0.5), layout="constrained")
    y = 100.0
    _draw_owners(ax, polys, colours(y), hist, y, radius, lw=0.5)
    node_unit = units.labels
    e = np.asarray(mesh.edges)
    et = np.asarray(mesh.edge_triangles)
    cen = mesh.nodes[np.asarray(mesh.triangles)].mean(axis=1)
    diff = (
        (node_unit[e[:, 0]] != node_unit[e[:, 1]])
        & ~water[node_unit[e[:, 0]]]
        & ~water[node_unit[e[:, 1]]]
    )
    segs = []
    for side in (0, 1):
        sel = diff & (et[:, side] >= 0)
        mid = 0.5 * (mesh.nodes[e[sel, 0]] + mesh.nodes[e[sel, 1]])
        c = cen[et[sel, side]]
        pts = np.stack([mid, c], axis=1)
        pts /= np.linalg.norm(pts, axis=2, keepdims=True)
        xy = (equal_earth(pts.reshape(-1, 3), radius=radius) / 1e3).reshape(-1, 2, 2)
        segs += list(xy[np.abs(xy[:, 0, 0] - xy[:, 1, 0]) < 2000])
    ax.add_collection(LineCollection(segs, colors="#555555", linewidths=0.2))
    ax.set_xlim(old[0], old[1])
    ax.set_ylim(old[2], old[3])
    ax.set_aspect("equal")
    ax.set_axis_off()
    _labels(ax, mesh, units, tl.owner_at(y), 3, old,
            {str(r.a): str(r.b) for r in hist.relations if r.kind == "client" and r.active(y)})  # fmt: skip
    ax.set_title(
        "year 100: units (thin grey borders) coloured by owner; Cliopatria polygons in black",
        fontsize=10,
    )
    fig.savefig(figs / "g5_polities_zoom.png", dpi=150)
    plt.close(fig)
    made.append(str(figs / "g5_polities_zoom.png"))
    say("figure g5_polities_zoom.png")

    # 3. the representation-error floor: IoU per polity and against polygon size
    bks = [max(b for b in tl.breaks if b <= y) for y in YEARS]
    size = {p: max(v.values()) / 1e6 for p, v in poly_area.items() if max(v.values()) > 0}
    pols = sorted(
        (p for p in size if any(f"{b:g}" in iou.get(p, {}) for b in bks)), key=lambda p: -size[p]
    )
    tones = ("#9ecae1", "#4292c6", "#08306b")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 0.22 * len(pols) + 1.6), layout="constrained",
                                 gridspec_kw={"width_ratios": (1.1, 1.0)})  # fmt: skip
    yy = np.arange(len(pols))[::-1]
    for k, (y, b) in enumerate(zip(YEARS, bks, strict=True)):
        v = np.array([iou[p].get(f"{b:g}", np.nan) for p in pols])
        a1.scatter(v, yy, s=26, color=tones[k], label=f"year {y:g} (break {b:g})", zorder=3,
                   edgecolors="white", linewidths=0.6)  # fmt: skip
    a1.set_yticks(
        yy,
        [f"{p.split(':')[1].replace('_', ' ')}  ({size[p] / unit_median:.1f})" for p in pols],
        fontsize=7,
    )
    a1.set_xlim(-0.02, 1.0)
    a1.set_ylim(-0.7, len(pols) - 0.3)
    a1.set_xlabel("IoU of the polity's units with its Cliopatria polygons (land)")
    a1.grid(axis="x", color="#e5e5e5", lw=0.6)
    a1.set_axisbelow(True)
    a1.legend(fontsize=7, frameon=False, loc="lower right")
    a1.set_title(
        "per polity (in brackets: largest polygon, in median units)", fontsize=9, loc="left"
    )
    for sp in ("top", "right"):
        a1.spines[sp].set_visible(False)
    xs, ys = [], []
    for p, v in iou.items():
        for b, val in v.items():
            area = poly_area.get(p, {}).get(b, 0.0) / 1e6
            if area > 0:
                xs.append(area / unit_median)
                ys.append(val)
    a2.scatter(xs, ys, s=12, color="#4292c6", alpha=0.6, edgecolors="none")
    a2.axvline(1.0, color="#888888", lw=0.8, ls="--")
    a2.text(1.05, 0.97, "one median unit", fontsize=7, color="#555555", va="top")
    a2.set_xscale("log")
    a2.set_ylim(-0.02, 1.0)
    a2.set_xlabel("polygon land area / median unit land area")
    a2.set_ylabel("IoU")
    a2.grid(color="#e5e5e5", lw=0.6)
    a2.set_axisbelow(True)
    a2.set_title(
        f"every polity at every break ({len(xs)} points, dataset majority)",
        fontsize=9,
        loc="left",
    )
    for sp in ("top", "right"):
        a2.spines[sp].set_visible(False)
    fig.suptitle(
        f"G5 representation-error floor: node-set units (median {unit_median:,.0f} km² of land) against Cliopatria",
        fontsize=10,
    )
    fig.savefig(figs / "g5_iou.png", dpi=140)
    plt.close(fig)
    made.append(str(figs / "g5_iou.png"))
    say("figure g5_iou.png")
    return made


def plague_figure(figs: Path, member_dirs: list[Path], no_plague: Path | None,
                  plague: Mapping[str, Any], say: Callable[[str], None]) -> str:  # fmt: skip
    """The Roman Empire's population per member, 100-200, with the Antonine plague (and
    without, the same seeds, if a run without it is given)."""
    fig, ax = plt.subplots(figsize=(9, 4.8), layout="constrained")

    def series(d: Path) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        t = pq.read_table(d / "polity.parquet", columns=["t", "polity", "population"]).to_pydict()
        pts = sorted((tt, pop) for tt, pp, pop in zip(t["t"], t["polity"], t["population"], strict=True)
                     if pp == ROME and 100 <= tt <= 200)  # fmt: skip
        return np.array([a for a, _ in pts]), np.array([b for _, b in pts]) / 1e6

    ends: list[tuple[float, str]] = []
    for k, d in enumerate(member_dirs):
        if no_plague is not None and (no_plague / "members" / "members" / d.name).exists():
            x, y = series(no_plague / "members" / "members" / d.name)
            ax.plot(x, y, color="#9a9a9a", lw=1.0, label="without the plague" if k == 0 else None)
        x, y = series(d)
        ax.plot(
            x,
            y,
            color="#c2549b",
            lw=1.2,
            label="with the plague (one line per member)" if k == 0 else None,
        )
        ends.append((float(y[-1]), f"{plague[d.name]['mortality_drawn']:.1%}"))
    last = -np.inf
    for yv, text in sorted(ends):  # end labels, nudged apart
        yv = max(yv, last + 0.17)
        ax.text(201, yv, text, fontsize=6.5, va="center", color="#555555")
        last = yv
    ax.axvspan(165, 180, color="#f2d7e6", zorder=0)
    ax.text(
        172.5,
        ax.get_ylim()[1],
        "Antonine plague 165-180",
        ha="center",
        va="top",
        fontsize=8,
        color="#555555",
    )
    ax.set_xlim(100, 210)
    ax.set_xlabel("year CE")
    ax.set_ylabel("Roman Empire, population (M)")
    ax.grid(color="#e5e5e5", lw=0.6)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(fontsize=8, frameon=False, loc="lower left")
    ax.set_title("cumulative mortality drawn per member from U(0.07, 0.20) (line ends); before 165 the lines coincide; steps: Cliopatria borders",
                 fontsize=9, loc="left")  # fmt: skip
    out = figs / "g5_plague.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    say("figure g5_plague.png")
    return str(out)


if __name__ == "__main__":
    sys.exit(main())
