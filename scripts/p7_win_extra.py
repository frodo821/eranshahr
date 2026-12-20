"""Extra observations of the combined window asked by the owner after the runs
(``docs/p7-win.md`` §8): region x crop x time tables, the swidden crops' intensity and
density in dense nodes, Australia versus New Guinea. Analysis only; no values changed.

    uv run python scripts/p7_win_extra.py <out.json> <run> [<run> ...]
    uv run python scripts/p7_win_extra.py --markdown <out.md> <in.json> [<in.json> ...]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402

TIMES = (-4200.0, -2200.0, -700.0)
"""The snapshots nearest to the asked -4,200, -2,000 and 0 (snapshots every 500 years
from -7,200; -2,000 is not one, -2,200 is used; the run ends at 0 with no snapshot there,
the last is -700; at 0 the regional totals and the world's crops come from
``series.json``)."""
FARM = 0.9
"""Crop persons = labour share x 0.9 x population (as ``p7_cap.py`` / ``p7_crop.observe``)."""
SWIDDEN = ("roots", "milpa")
NEW_GUINEA_LAT = -10.7
"""Sahul nodes north of this latitude (Torres Strait) and east of 130° E: New Guinea."""


def geometry() -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    from eranshahr.data import DataPaths
    from eranshahr.systems.arrival import region_nodes
    from p7_forage import load_inputs

    mesh = load_inputs(DataPaths.default()).mesh
    xyz = np.asarray(mesh.nodes, dtype=np.float64)
    lat = np.degrees(np.arcsin(np.clip(xyz[:, 2], -1.0, 1.0)))
    lon = np.degrees(np.arctan2(xyz[:, 1], xyz[:, 0]))
    return region_nodes(mesh), lat, lon


def run_tables(run: Path, regions: dict[str, np.ndarray], lat: np.ndarray, lon: np.ndarray
               ) -> dict[str, Any]:  # fmt: skip
    from eranshahr.systems.livelihoods_world import WORLD_LIVELIHOODS

    names = [lv.name for lv in WORLD_LIVELIHOODS]
    crops = [i for i, lv in enumerate(WORLD_LIVELIHOODS) if lv.labour_days is not None]
    snap = np.load(run / "run" / "snapshots.npz")
    mass = np.asarray(np.load(run / "mass.npy"), dtype=np.float64)
    km2 = mass / 1e6
    sahul = regions["sahul"]
    ng = sahul[(lat[sahul] > NEW_GUINEA_LAT) & (lon[sahul] > 130.0)]
    au = np.setdiff1d(sahul, ng)
    parts = {**regions, "sahul_new_guinea": ng, "sahul_australia": au}
    out: dict[str, Any] = {}
    for t in TIMES:
        key = f"population@{t:.1f}"
        if key not in snap:
            continue
        pop = snap[key]
        sh = snap[f"labour_shares@{t:.1f}"]
        crop = snap[f"cropland@{t:.1f}"]
        persons = sh * FARM * pop[:, None]
        table: dict[str, Any] = {}
        for r, n in parts.items():
            row: dict[str, Any] = {
                "population": float(pop[n].sum()),
                "cropland_km2": float((crop[n] * km2[n]).sum()),
                "crop_persons": {
                    names[k]: float(persons[n, k].sum()) for k in crops if persons[n, k].sum() > 0
                },
                "herders_hunters": float(
                    persons[n][:, [i for i in range(len(names)) if i not in crops]].sum()
                ),
            }
            table[r] = row
        # the swidden crops' nodes: their share of the crop labour > 0.9, dense = top decile
        sw = [names.index(c) for c in SWIDDEN]
        cl = sh[:, crops].sum(axis=1)
        swid = (cl > 0.05) & (sh[:, sw].sum(axis=1) > 0.9 * cl)
        dens = pop / np.where(km2 > 0, km2, np.inf)
        res: dict[str, Any] = {"nodes": int(swid.sum())}
        if swid.any():
            cut = np.quantile(dens[swid], 0.9)
            dense = swid & (dens >= cut)
            a_key = f"cultivation_intensity@{t:.1f}"
            in_key = f"infield_cropland@{t:.1f}"
            res.update({
                "density_median": float(np.median(dens[swid])),
                "density_p90": float(cut),
                "density_max": float(dens[swid].max()),
                "dense_nodes": int(dense.sum()),
                "dense_cropland_share_median": float(np.median(crop[dense])),
                "dense_crop_persons_per_km2_cropland_median": float(np.median(
                    persons[dense][:, crops].sum(axis=1)
                    / np.maximum(crop[dense] * km2[dense], 1e-12))),
            })  # fmt: skip
            if a_key in snap:
                a0 = snap[a_key]
                res["A0_dense_median"] = float(np.median(a0[dense]))
                res["A0_dense_p90"] = float(np.quantile(a0[dense], 0.9))
                res["A0_all_swidden_median"] = float(np.median(a0[swid]))
            if in_key in snap:
                res["dense_infield_share_of_cropland_median"] = float(
                    np.median(snap[in_key][dense] / np.maximum(crop[dense], 1e-12))
                )
            for r, n in (("americas", regions["americas"]), ("sahul_new_guinea", ng),
                         ("sahul_australia", au)):  # fmt: skip
                m = np.zeros(len(pop), bool)
                m[n] = True
                m &= swid
                if m.any():
                    res[f"{r}_density_median"] = float(np.median(dens[m]))
                    res[f"{r}_density_p90"] = float(np.quantile(dens[m], 0.9))
        out[f"{t:g}"] = {"regions": table, "swidden": res}
    last = json.loads((run / "series.json").read_text())["0"]
    out["0_series"] = {"by_crop_persons": last["by_crop_persons"], "regions": last["regions"]}
    return out


CROPS = ("rain", "stream", "millet", "paddy", "canal", "qanat", "dates", "andean", "roots", "milpa")
ORDER = (
    "americas",
    "sahul",
    "sahul_new_guinea",
    "sahul_australia",
    "sunda",
    "wallacea",
    "south_asia",
    "east_asia",
    "japan",
    "europe",
    "anatolia",
    "levant",
    "arabia",
    "africa",
    "north_asia",
    "beringia",
)


def _m(x: float) -> str:
    """Millions: two decimals below 10M, none above; under 5,000 persons is 0."""
    if x < 5e3:
        return "0"
    return f"{x / 1e6:.2f}" if x < 1e7 else f"{x / 1e6:.0f}"


def markdown(data: dict[str, Any]) -> str:
    """The region x crop x time tables of ``docs/p7-win-tables.md`` (millions of persons)."""
    lines: list[str] = []
    head = "| region | year | population | cropland km2 | " + " | ".join(CROPS) + " |"
    for run, v in data.items():
        lines += [
            "",
            f"## `{run.removeprefix('p7win-')}`",
            "",
            head,
            "|" + "---|" * (4 + len(CROPS)),
        ]
        regs = [r for r in ORDER if r in v["-4200"]["regions"]]
        for r in regs:
            for t in ("-4200", "-2200", "-700"):
                g = v[t]["regions"].get(r)
                if g is not None:
                    cp = g["crop_persons"]
                    lines.append(
                        f"| {r} | {t} | {_m(g['population'])} | {g['cropland_km2']:.0f} | "
                        + " | ".join(_m(cp.get(c, 0.0)) for c in CROPS)
                        + " |"
                    )
            z = v["0_series"]["regions"].get(r)
            if z is not None:
                lines.append(
                    f"| {r} | 0 | {_m(z['population'])} | {z['cropland_km2']:.0f} | "
                    f"all crops {_m(z['farm_crop_persons'])} |" + " |" * (len(CROPS) - 1)
                )
        bc = v["0_series"]["by_crop_persons"]
        lines += [
            "",
            "World crop persons at 0 (millions): "
            + ", ".join(f"{c} {_m(bc.get(c, 0.0))}" for c in CROPS),
        ]
    return "\n".join(lines) + "\n"


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "--markdown":
        data: dict[str, Any] = {}
        for f in sys.argv[3:]:
            data.update(json.loads(Path(f).read_text()))
        Path(sys.argv[2]).write_text(markdown(data))
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("runs", nargs="+")
    args = ap.parse_args()
    from eranshahr.data import DataPaths

    root = DataPaths.default().cache_dir("runs")
    regions, lat, lon = geometry()
    res = {Path(r).name: run_tables(root / Path(r).name, regions, lat, lon) for r in args.runs}
    Path(args.out).write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
