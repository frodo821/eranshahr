"""P7 yield: the metrics and the judgement of docs/p7-yield.md.

    uv run python scripts/p7_yield.py metrics <out.json> <runs...> --paddy-from <base run>
    uv run python scripts/p7_yield.py judge <metrics.json> <prefix> --out <judge.json>

Run dirs are full paths (the Modal ``out/runs/<name>``) or names under ``data/cache/runs``.
``--paddy-from``: the run whose ``-700`` labour defines the paddy-only nodes (registered:
p7-choice's ``base-diag``, a fixed node set; docs/p7-yield.md §6). The thresholds are the
registered ones (§6); they are not tuned here.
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

T = -700.0
"""The snapshot of the node metrics (as docs/p7-choice.md)."""
TRAJECTORY = ("-6200", "-5200", "-4200", "-3200", "-2200", "-1200", "-700", "0")
"""The times of the maize and Americas trajectory (``series.json``)."""
REGIONS = ("africa", "europe", "anatolia", "levant", "arabia", "south_asia", "east_asia",
           "japan", "sunda", "wallacea", "sahul", "north_asia", "americas")  # fmt: skip


def _resolve(r: str) -> Path:
    from eranshahr.data import DataPaths

    return DataPaths.default().cache_dir("runs") / r


def series_metrics(run: Path) -> dict[str, Any]:
    s = json.loads((run / "series.json").read_text())
    out: dict[str, Any] = {}
    for t in sorted(set(TRAJECTORY) | {"-4200", "-2200", "0"}, key=float):
        row = s[t]
        out[t] = {
            "world": float(row["population"]),
            "regions": {r: float(row["regions"][r]["population"]) for r in REGIONS},
            "by_crop_persons": {k: float(v) for k, v in row["by_crop_persons"].items()},
            "known_nodes": dict(row["known_nodes"]),
        }
    return out


AMERICAS_TIMES = (-6700.0, -6200.0, -5200.0, -4200.0, -3200.0, -2200.0, -1200.0, -700.0, -200.0)
"""The snapshots of the Americas breakdown (the coordinator's request of 2026-12-22)."""
LAT_BANDS = {"tropical_south": (-20.0, 12.0), "north": (12.0, 90.0), "south": (-90.0, -20.0)}
"""Latitude bands of the Americas (``[lo, hi)``, degrees): tropical South America
(-20° to 12°), Mesoamerica and North America (≥ 12°), the rest of South America."""


def americas_breakdown(run: Path) -> dict[str, Any]:
    """Population and crop persons (roots, milpa: 0.9 × labour share × population) of the
    Americas' latitude bands at the snapshots, and the year the Americas first reach half
    of their 0 CE population (``series.json``, linear between its 100-year points)."""
    import numpy as np

    from eranshahr.data import DataPaths
    from eranshahr.space.sphere import unit_to_lonlat
    from eranshahr.systems.arrival import region_nodes
    from eranshahr.systems.livelihoods_world import WORLD_LIVELIHOODS
    from p7_forage import load_inputs

    mesh = load_inputs(DataPaths.default()).mesh
    lat = unit_to_lonlat(np.asarray(mesh.nodes))[:, 1]
    am = np.zeros(len(lat), bool)
    am[region_nodes(mesh)["americas"]] = True
    names = [lv.name for lv in WORLD_LIVELIHOODS]
    snap = np.load(run / "run" / "snapshots.npz")
    out: dict[str, Any] = {}
    for t in AMERICAS_TIMES:
        k = f"{t:.1f}"
        pop = snap[f"population@{k}"]
        sh = snap[f"labour_shares@{k}"]
        row: dict[str, Any] = {}
        for b, (lo, hi) in LAT_BANDS.items():
            m = am & (lat >= lo) & (lat < hi)
            row[b] = {"population": float(pop[m].sum())}
            for c in ("roots", "milpa"):
                row[b][c] = float((0.9 * sh[m, names.index(c)] * pop[m]).sum())
        out[f"{t:g}"] = row
    s = json.loads((run / "series.json").read_text())
    ts = sorted((float(t) for t in s), key=float)
    ys = [float(s[f"{t:g}"]["regions"]["americas"]["population"]) for t in ts]
    half = 0.5 * ys[-1]
    when = None
    for i, y in enumerate(ys):
        if y >= half:
            when = ts[i] if i == 0 else ts[i - 1] + (half - ys[i - 1]) / (y - ys[i - 1]) * 100.0
            break
    return {"bands": out, "half_year": when, "half_population": half}


def cmd_metrics(args: argparse.Namespace) -> None:
    import p7_burn
    import p7_choice

    only = p7_choice.paddy_only_nodes(_resolve(args.paddy_from))
    res: dict[str, Any] = {}
    for r in args.runs:
        run = _resolve(r)
        res[run.name] = {
            "series": series_metrics(run),
            "burn": p7_burn.burn_metrics(run, None, (T,)),
            "choice": p7_choice.choice_metrics(run, only),
            "americas": americas_breakdown(run),
        }
    Path(args.out).write_text(json.dumps(res, indent=1, default=float) + "\n")


def _band(x: float | None, lo: float, hi: float) -> dict[str, Any]:
    return {"value": x, "band": [lo, hi], "pass": x is not None and lo <= x <= hi}


def judge(metrics: dict[str, Any], prefix: str) -> dict[str, Any]:
    """§6 as registered (before any run)."""
    m = {k.removeprefix(prefix): v for k, v in metrics.items()}
    ref = "theta-both"

    def pop(v: str, where: str = "world", t: str = "0") -> float:
        row = m[v]["series"][t]
        return float(row["world"] if where == "world" else row["regions"][where])

    def milpa(v: str, t: str) -> float:
        return float(m[v]["series"][t]["by_crop_persons"].get("milpa", 0.0))

    def dense(v: str) -> float:
        return float(m[v]["burn"]["-700"]["swidden"]["dense_density_median"])

    def c(v: str, key: str) -> Any:
        return m[v]["choice"][key]

    def r(a: float, b: float) -> float:
        return a / b if b else float("inf")

    q: dict[str, Any] = {}
    y = "yield"
    q["Y1"] = _band(r(pop(y), pop(ref)), *BANDS["Y1"])
    q["Y2"] = _band(r(pop(y, "americas"), pop(ref, "americas")), *BANDS["Y2"])
    q["Y3"] = _band(r(pop(y, "americas", "-2200"), pop(ref, "americas", "-2200")), *BANDS["Y3"])
    q["Y4"] = _band(r(milpa(y, "0"), milpa(ref, "0")), *BANDS["Y4"])
    q["Y5"] = _band(r(milpa(y, "-2200"), milpa(ref, "-2200")), *BANDS["Y5"])
    old = [r(pop(y, reg), pop(ref, reg)) for reg in OLD_WORLD]
    q["Y6"] = {"ratios": dict(zip(OLD_WORLD, old, strict=True)), "band": list(BANDS["Y6"]),
               "pass": all(BANDS["Y6"][0] <= x <= BANDS["Y6"][1] for x in old)}  # fmt: skip
    q["Y7"] = _band(r(dense(y), dense(ref)), *BANDS["Y7"])
    sw = "paddy_only_swidden_share_median"
    q["Y8"] = {"value": c(y, sw), "ref": c(ref, sw), "pass": c(y, sw) > 0.9}
    dn = "paddy_only_paddy_dominant"
    q["Y9"] = _band(c(y, dn) - c(ref, dn), *BANDS["Y9"])
    q["Y10"] = _band(r(pop(y, "world", "-4200"), pop(ref, "world", "-4200")), *BANDS["Y10"])
    if "yield-lo" in m:
        q["Y11"] = _band(r(pop("yield-lo"), pop(y)), *BANDS["Y11"])

    def band(v: str, t: str, b: str, key: str = "population") -> float:
        return float(m[v]["americas"]["bands"][t][b][key])

    q["Y12"] = _band(r(band(y, "-200", "tropical_south"), band(ref, "-200", "tropical_south")),
                     *BANDS["Y12"])  # fmt: skip
    q["Y13"] = _band(r(band(y, "-2200", "north"), band(ref, "-2200", "north")), *BANDS["Y13"])
    q["Y14"] = _band(r(band(y, "-200", "north"), band(ref, "-200", "north")), *BANDS["Y14"])
    q["Y15"] = _band(r(band(y, "-2200", "north", "milpa"), band(ref, "-2200", "north", "milpa")),
                     *BANDS["Y15"])  # fmt: skip
    q["Y16"] = _band(m[y]["americas"]["half_year"], *BANDS["Y16"])
    am = m[y]["americas"]["bands"]["-200"]
    roots = sum(am[b]["roots"] for b in am)
    q["Y17"] = _band(roots / max(roots + sum(am[b]["milpa"] for b in am), 1e-300), *BANDS["Y17"])
    if "yield-lo" in m:
        lo, mn = m["yield-lo"]["americas"]["half_year"], m[y]["americas"]["half_year"]
        q["Y18"] = {"lo": lo, "main": mn, "pass": lo is not None and mn is not None and lo > mn}
    q["report_population"] = {v: m[v]["series"] for v in m}
    q["report_choice"] = {v: m[v]["choice"] for v in m}
    q["report_dense"] = {v: m[v]["burn"]["-700"]["swidden"] for v in m}
    return q


OLD_WORLD = ("africa", "europe", "south_asia", "east_asia", "sahul")
"""Y6: the regions whose 0 CE population should not move (no ramp left at 0 CE)."""
BANDS: dict[str, tuple[float, float]] = {
    "Y1": (0.93, 1.02),  # world 0 CE, yield / theta-both
    "Y2": (0.85, 1.02),  # Americas 0 CE
    "Y3": (0.72, 0.92),  # Americas -2200
    "Y4": (0.50, 0.95),  # milpa persons 0 CE
    "Y5": (0.0, 0.25),  # milpa persons -2200
    "Y6": (0.90, 1.10),  # each Old World region (OLD_WORLD) 0 CE
    "Y7": (0.90, 1.10),  # dense swidden density median -700
    "Y9": (-0.08, 0.08),  # paddy-only nodes' paddy-dominant share, yield - theta-both
    "Y10": (0.70, 0.92),  # world -4200
    "Y11": (0.95, 1.05),  # world 0 CE, yield-lo / yield
    "Y12": (0.95, 1.05),  # tropical South America population -200
    "Y13": (0.25, 0.70),  # Americas >= 12° population -2200
    "Y14": (0.70, 0.95),  # Americas >= 12° population -200
    "Y15": (0.0, 0.25),  # Americas >= 12° milpa persons -2200
    "Y16": (-6400.0, -5700.0),  # the year the Americas reach half their 0 CE population
    "Y17": (0.75, 1.0),  # roots / (roots + milpa) crop persons in the Americas, -200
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
