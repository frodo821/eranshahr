"""P7 width: the metrics and the judgement of docs/p7-width.md.

    uv run python scripts/p7_width.py metrics <out.json> <runs...> --paddy-from <base run>
    uv run python scripts/p7_width.py judge <metrics.json> <prefix> --out <judge.json>

Run dirs are full paths (the Modal ``out/runs/<name>``) or names under ``data/cache/runs``.
The thresholds are the registered ones (docs/p7-width.md §6); they are not tuned here.
"""

from __future__ import annotations

import argparse
import json
import sys
from itertools import pairwise
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402

PERCAP_TIMES = (-4200.0, -2200.0, -700.0, -200.0)
"""The snapshots of the per-capita planted area (``-200``: the last one before 0 CE)."""
FARMING = 0.05
"""A node farms when its crop labour share is above this (as ``p7_win.py``)."""
FARM = 0.9
"""Farm persons per person (``1 - σ_nf``, as ``p7_burn.burn_metrics``)."""
OLD_WORLD_RAIN = ("rain", "stream")
"""The winter-cereal crops of the Old World group (dominant crop labour, outside the
Americas): the g = 0.33 crops the coordinator's diagnostic is about."""
GROUP_REGIONS = ("europe", "anatolia", "levant", "south_asia", "east_asia", "africa",
                 "sunda", "sahul", "americas")  # fmt: skip


def _resolve(r: str) -> Path:
    from eranshahr.data import DataPaths

    return DataPaths.default().cache_dir("runs") / r


def percap_metrics(run: Path, times: tuple[float, ...] = PERCAP_TIMES) -> dict[str, Any]:
    """Per group of farming nodes (crop labour > :data:`FARMING`): persons, farm persons
    (``0.9 P``), crop-labour persons (``0.9 P Σ_crops s``), the pastoral share, and the
    planted area: cropped (``Σ P_i``, fallow excluded) and system (``Σ (P_i + F_i)``) ha per
    farm person and per crop-labour person (docs/p7-width.md §6)."""
    from eranshahr.data import DataPaths
    from eranshahr.space.sphere import unit_to_lonlat
    from eranshahr.systems.arrival import region_nodes
    from eranshahr.systems.livelihoods_world import WORLD_LIVELIHOODS
    from p7_forage import load_inputs

    mesh = load_inputs(DataPaths.default()).mesh
    lat = unit_to_lonlat(np.asarray(mesh.nodes))[:, 1]
    regions = region_nodes(mesh)
    names = [lv.name for lv in WORLD_LIVELIHOODS]
    crops = [i for i, lv in enumerate(WORLD_LIVELIHOODS) if lv.labour_days is not None]
    cn = [names[i] for i in crops]
    ipast = names.index("pastoral")
    snap = np.load(run / "run" / "snapshots.npz")
    km2 = np.asarray(np.load(run / "mass.npy"), dtype=np.float64) / 1e6
    n = len(km2)
    am = np.zeros(n, bool)
    am[regions["americas"]] = True
    out: dict[str, Any] = {}
    for t in times:
        k = f"{t:.1f}"
        if f"cropped_land@{k}" not in snap:
            continue
        pop = np.asarray(snap[f"population@{k}"], dtype=np.float64)
        sh = np.asarray(snap[f"labour_shares@{k}"], dtype=np.float64)
        om = np.asarray(snap[f"intensity_land@{k}"], dtype=np.float64)
        pc = np.asarray(snap[f"cropped_land@{k}"], dtype=np.float64)
        fc = np.asarray(snap[f"fallow_land@{k}"], dtype=np.float64)
        cropped = pc * (om * km2 * 100.0)[:, None]  # ha, (N, K_crops)
        system = (pc + fc) * (om * km2 * 100.0)[:, None]
        cl = sh[:, crops].sum(axis=1)
        farming = cl > FARMING
        farm = FARM * pop
        dom = np.array(cn)[np.argmax(sh[:, crops], axis=1)]
        groups: dict[str, np.ndarray] = {"all": farming}
        groups["old_world_rain"] = farming & ~am & np.isin(dom, OLD_WORLD_RAIN)
        for r in GROUP_REGIONS:
            m = np.zeros(n, bool)
            m[regions[r]] = True
            groups[f"region:{r}"] = farming & m
        groups["band:tropical_south"] = farming & am & (lat >= -20.0) & (lat < 12.0)
        groups["band:north"] = farming & am & (lat >= 12.0)
        for crop in cn:
            groups[f"dom:{crop}"] = farming & (dom == crop)
        row: dict[str, Any] = {}
        for gname, m in groups.items():
            f = float(farm[m].sum())
            if f <= 0:
                continue
            c = float((farm[m] * cl[m]).sum())
            ha = float(cropped[m].sum())
            sy = float(system[m].sum())
            row[gname] = {
                "nodes": int(m.sum()),
                "population": float(pop[m].sum()),
                "crop_share": c / f,
                "pastoral_share": float((farm[m] * sh[m, ipast]).sum()) / f,
                "cropped_ha_per_farm": ha / f,
                "cropped_ha_per_crop_labour": ha / c if c > 0 else None,
                "system_ha_per_farm": sy / f,
                "system_ha_per_crop_labour": sy / c if c > 0 else None,
            }
        out[f"{t:g}"] = row
    return out


def cmd_metrics(args: argparse.Namespace) -> None:
    import p7_burn
    import p7_choice
    import p7_yield

    only = p7_choice.paddy_only_nodes(_resolve(args.paddy_from))
    res: dict[str, Any] = {}
    for r in args.runs:
        run = _resolve(r)
        res[run.name] = {
            "series": p7_yield.series_metrics(run),
            "burn": p7_burn.burn_metrics(run, None, (-700.0,)),
            "choice": p7_choice.choice_metrics(run, only),
            "americas": p7_yield.americas_breakdown(run),
            "percap": percap_metrics(run),
        }
    Path(args.out).write_text(json.dumps(res, indent=1, default=float) + "\n")


def _band(x: float | None, lo: float, hi: float) -> dict[str, Any]:
    return {"value": x, "band": [lo, hi], "pass": x is not None and lo <= x <= hi}


def _where(x: float | None, lo: float, hi: float) -> str:
    if x is None:
        return "none"
    return "below" if x < lo else ("above" if x > hi else "inside")


def judge(metrics: dict[str, Any], prefix: str) -> dict[str, Any]:
    """§6 as registered (before any run)."""
    m = {k.removeprefix(prefix): v for k, v in metrics.items()}

    def pop(v: str, where: str = "world", t: str = "0") -> float:
        row = m[v]["series"][t]
        return float(row["world"] if where == "world" else row["regions"][where])

    def pc(v: str, group: str, key: str, t: str = "-200") -> float | None:
        row = m[v]["percap"].get(t, {}).get(group)
        return None if row is None else row[key]

    def r(a: float, b: float) -> float:
        return a / b if b else float("inf")

    q: dict[str, Any] = {}
    w = "width"
    ow, ha_f, ha_c = "old_world_rain", "cropped_ha_per_farm", "cropped_ha_per_crop_labour"
    # width vs yield
    q["W1"] = _band(r(pop(w), pop("yield")), *BANDS["W1"])
    q["W2"] = _band(r(pop(w, "americas"), pop("yield", "americas")), *BANDS["W2"])
    q["W3"] = _band(pc(w, ow, ha_f), *BANDS["W3"])
    q["W4"] = _band(r(pop(w, "europe"), pop("yield", "europe")), *BANDS["W4"])

    def persons(v: str, crop: str, t: str = "0") -> float:
        return float(m[v]["series"][t]["by_crop_persons"].get(crop, 0.0))

    dn = "paddy_only_paddy_dominant"
    q["W12"] = _band(r(persons(w, "paddy"), persons("yield", "paddy")), *BANDS["W12"])
    q["W13"] = _band(r(pop(w, "east_asia"), pop("yield", "east_asia")), *BANDS["W13"])
    d14 = m[w]["choice"][dn] - m["yield"]["choice"][dn]
    q["W14"] = {"value": d14, "pass": d14 > 0.0}
    # the k² sweep (width on)
    sweep = [w, "width-k2x2", "width-k2x4", "width-k2x6.4"]
    have = [v for v in sweep if v in m]
    if len(have) == len(sweep):
        haf = [pc(v, ow, ha_f) or 0.0 for v in sweep]
        q["W5"] = {"values": dict(zip(sweep, haf, strict=True)),
                   "pass": all(b > a for a, b in pairwise(haf))}  # fmt: skip
        q["W6"] = _band(r(haf[-1], haf[0]), *BANDS["W6"])
        q["W7"] = _band(pc("width-k2x6.4", ow, ha_f), *BANDS["W7"])
        q["W8"] = _band(r(pop("width-k2x6.4", "americas"), pop(w, "americas")), *BANDS["W8"])
        q["W9"] = _band(r(pop("width-k2x6.4"), pop(w)), *BANDS["W9"])
        cs = [pc(v, ow, "crop_share") or 0.0 for v in sweep]
        q["W10"] = {"values": dict(zip(sweep, cs, strict=True)),
                    "pass": all(b > a for a, b in pairwise(cs))}  # fmt: skip
        q["W11"] = _band(r(pop("width-k2x6.4", "europe"), pop(w, "europe")), *BANDS["W11"])
        ea = r(pop("width-k2x6.4", "east_asia"), pop(w, "east_asia"))
        eu = r(pop("width-k2x6.4", "europe"), pop(w, "europe"))
        q["W15"] = {"east_asia": ea, "europe": eu, "pass": ea > eu}
    for v in [x for x in m if x.startswith("width-roots")]:
        q[f"R1:{v}"] = _band(r(pop(v, "americas"), pop(w, "americas")), *BANDS["R1"])
        q[f"R2:{v}"] = _band(r(pop(v), pop(w)), *BANDS["R2"])
        d3 = m[v]["choice"][dn] - m[w]["choice"][dn]
        q[f"R3:{v}"] = {"value": d3, "pass": d3 < 0.0}
    # the comparison with the owner-approved values (inside / below / above; no pass/fail)
    comp: dict[str, Any] = {}
    for v in m:
        row: dict[str, Any] = {}
        for t in ("-700", "-200"):
            for basis, key in (("farm", ha_f), ("crop_labour", ha_c)):
                x = pc(v, ow, key, t)
                row[f"{t}/{basis}"] = {
                    "value": x,
                    **{name: _where(x, lo, hi) for name, (lo, hi) in COMPARE.items()},
                }
        comp[v] = row
    q["compare"] = comp
    q["report_percap"] = {v: m[v]["percap"] for v in m}
    q["report_population"] = {v: m[v]["series"] for v in m}
    q["report_americas"] = {v: m[v]["americas"] for v in m}
    q["report_choice"] = {v: m[v]["choice"] for v in m}
    q["report_dense"] = {v: m[v]["burn"]["-700"].get("swidden") for v in m}
    return q


COMPARE: dict[str, tuple[float, float]] = {
    "bogaard_2004": (0.2, 0.4),  # 1-2 ha per household, about 0.2-0.4 ha a person (p7-cap §5.6)
    "pingali_hoe": (0.45, 0.55),  # Pingali, Bigot & Binswanger 1987, ha a person, hoe
    "pingali_ox": (0.58, 0.68),  # the same, ox plough
    "luning": (0.5, 0.75),  # 2.5-3.75 ha per household (plough, secondary), 5 persons as Bogaard
}
"""The owner-approved comparison values (docs/p7-cap.md §4.4, §5.6, §2n.1): compared, not
fitted. The per-person values of the households use 5 persons a household (the reading of
docs/p7-cap.md §5.6: 1-2 ha a household, about 0.2-0.4 ha a person)."""
BANDS: dict[str, tuple[float, float]] = {
    "W1": (1.00, 1.20),  # world 0 CE, width / yield
    "W2": (0.97, 1.06),  # Americas 0 CE, width / yield
    "W3": (0.17, 0.21),  # old_world_rain cropped ha per farm person, -200, width
    "W4": (1.00, 1.50),  # Europe 0 CE, width / yield
    "W6": (3.5, 4.8),  # old_world_rain cropped ha per farm person, -200, k2x6.4 / width
    "W7": (0.65, 0.90),  # the same, k2x6.4, ha
    "W8": (1.30, 2.10),  # Americas 0 CE, k2x6.4 / width
    "W9": (1.5, 6.0),  # world 0 CE, k2x6.4 / width
    "W11": (1.5, 5.0),  # Europe 0 CE, k2x6.4 / width
    "W12": (1.2, 3.0),  # paddy crop persons (world) 0 CE, width / yield
    "W13": (1.05, 1.70),  # East Asia 0 CE, width / yield
    "R1": (1.40, 2.60),  # Americas 0 CE, width-roots2 / width
    "R2": (1.25, 2.40),  # world 0 CE, width-roots2 / width
}
"""§6 (registered before any run; not changed after)."""


def cmd_judge(args: argparse.Namespace) -> None:
    metrics = json.loads(Path(args.metrics).read_text())
    res = judge(metrics, args.prefix)
    Path(args.out).write_text(json.dumps(res, indent=1, default=float) + "\n")
    for k, v in res.items():
        if isinstance(v, dict) and "pass" in v:
            print(k, "PASS" if v["pass"] else "FAIL")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("metrics")
    m.add_argument("out")
    m.add_argument("runs", nargs="+")
    m.add_argument("--paddy-from", required=True)
    j = sub.add_parser("judge")
    j.add_argument("metrics")
    j.add_argument("prefix")
    j.add_argument("--out", required=True)
    args = ap.parse_args()
    {"metrics": cmd_metrics, "judge": cmd_judge}[args.cmd](args)


if __name__ == "__main__":
    main()
