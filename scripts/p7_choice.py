"""P7 choice: the metrics and the judgement of docs/p7-choice.md.

    uv run python scripts/p7_choice.py metrics <out.json> <runs...> --paddy-from <base run> \
        --omega-from <a run with Ω>
    uv run python scripts/p7_choice.py judge <metrics.json> <prefix> --out <judge.json>

Run dirs are full paths (the Modal ``out/runs/<name>``) or names under ``data/cache/runs``.
The thresholds are the registered ones (§6); they are not tuned here.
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

T = -700.0
"""The snapshot of the node metrics (as docs/p7-theta.md)."""
FARMING = 0.05
PADDY_ONLY = 0.9
"""§6: a paddy-only node: farming and paddy above this share of the crop labour in
``base-diag`` (the same commit) at -700."""
SWIDDEN = ("roots", "milpa")


def _resolve(r: str) -> Path:
    from eranshahr.data import DataPaths

    return DataPaths.default().cache_dir("runs") / r


def _crops() -> tuple[list[int], list[str]]:
    from eranshahr.systems.livelihoods_world import WORLD_LIVELIHOODS

    crops = [i for i, lv in enumerate(WORLD_LIVELIHOODS) if lv.labour_days is not None]
    return crops, [WORLD_LIVELIHOODS[i].name for i in crops]


def paddy_only_nodes(base: Path) -> np.ndarray:
    crops, cnames = _crops()
    k = f"{T:.1f}"
    sh = np.load(base / "run" / "snapshots.npz")[f"labour_shares@{k}"]
    cl = sh[:, crops].sum(axis=1)
    ip = crops[cnames.index("paddy")]
    out: np.ndarray = (cl > FARMING) & (sh[:, ip] > PADDY_ONLY * cl)
    return out


def choice_metrics(run: Path, only: np.ndarray) -> dict[str, Any]:
    """§6: the paddy persons and nodes, the swidden share at the paddy-only nodes, ``s_b``."""
    crops, cnames = _crops()
    k = f"{T:.1f}"
    snap = np.load(run / "run" / "snapshots.npz")
    pop = snap[f"population@{k}"]
    sh = snap[f"labour_shares@{k}"]
    cl = sh[:, crops].sum(axis=1)
    farming = cl > FARMING
    ip = crops[cnames.index("paddy")]
    sw = [crops[cnames.index(c)] for c in SWIDDEN]
    dom = np.array(cnames)[np.argmax(sh[:, crops], axis=1)]
    rm = sh[:, sw].sum(axis=1) / np.where(cl > 0, cl, np.inf)
    w = pop[only]
    out: dict[str, Any] = {
        "paddy_persons": float((0.9 * sh[:, ip] * pop).sum()),
        "paddy_dominant_nodes": int((farming & (dom == "paddy")).sum()),
        "paddy_only_nodes": int(only.sum()),
        "paddy_only_swidden_share_median": float(np.median(rm[only])),
        "paddy_only_swidden_share_persons": float((rm[only] * w).sum() / w.sum()),
        "paddy_only_paddy_dominant": float((dom[only] == "paddy").mean()),
        "paddy_only_A0_median": float(np.median(snap[f"cultivation_intensity@{k}"][only])),
        "paddy_only_population": float(w.sum()),
    }
    if f"burn_share@{k}" in snap:
        sb = snap[f"burn_share@{k}"]
        swid = farming & (sh[:, sw].sum(axis=1) > 0.9 * cl)
        out["burn_share_median_swidden"] = float(np.median(sb[swid])) if swid.any() else None
        out["burn_share_median_paddy_dominant"] = (
            float(np.median(sb[farming & (dom == "paddy")]))
            if (farming & (dom == "paddy")).any() else None
        )  # fmt: skip
    return out


def cmd_metrics(args: argparse.Namespace) -> None:
    import p7_burn
    import p7_theta

    only = paddy_only_nodes(_resolve(args.paddy_from))
    res: dict[str, Any] = {}
    for r in args.runs:
        run = _resolve(r)
        own = f"intensity_land@{T:.1f}" in np.load(run / "run" / "snapshots.npz")
        omega = None if own else _resolve(args.omega_from)
        s = json.loads((run / "series.json").read_text())
        res[run.name] = {
            "population": {
                t: {
                    "world": float(s[t]["population"]),
                    "americas": float(s[t]["regions"]["americas"]["population"]),
                    "sahul": float(s[t]["regions"]["sahul"]["population"]),
                }
                for t in ("-4200", "-2200", "0")
            },
            "burn": p7_burn.burn_metrics(run, omega, (T,)),
            "theta": p7_theta.theta_metrics(run),
            "choice": choice_metrics(run, only),
        }
    Path(args.out).write_text(json.dumps(res, indent=1, default=float) + "\n")


def _band(x: float | None, lo: float, hi: float) -> dict[str, Any]:
    return {"value": x, "band": [lo, hi], "pass": x is not None and lo <= x <= hi}


def judge(metrics: dict[str, Any], prefix: str) -> dict[str, Any]:
    """§6 as registered (before any run)."""
    m = {k.removeprefix(prefix): v for k, v in metrics.items()}

    def c(v: str, key: str) -> Any:
        return m[v]["choice"][key]

    def pop(v: str, where: str, t: str = "0") -> float:
        return float(m[v]["population"][t][where])

    def dense(v: str) -> float:
        return float(m[v]["burn"]["-700"]["swidden"]["dense_density_median"])

    def lrow(v: str, key: str = "swidden") -> dict[str, Any]:
        out: dict[str, Any] = m[v]["theta"]["-700"]["L"][key]
        return out

    def r(a: float, b: float) -> float:
        return a / b if b else float("inf")

    q: dict[str, Any] = {}
    dn = "paddy_dominant_nodes"
    q["C1"] = _band(r(c("fallow-phi", dn), c("fallow-diag", dn)), 1.4, 2.6)
    q["C2"] = _band(r(c("theta-phi", dn), c("theta", dn)), 1.0, 1.5)
    q["C3"] = _band(r(c("theta-both", dn), c("theta", dn)), 1.1, 1.7)
    q["C4"] = _band(r(c("theta-bo", dn), c("theta", dn)), 0.9, 1.3)
    pp = "paddy_persons"
    q["C5"] = _band(r(c("fallow-phi", pp), c("fallow-diag", pp)), 1.2, 2.5)
    q["C6"] = _band(r(c("theta-bo", pp), c("theta", pp)), 0.4, 0.9)
    c7 = r(c("theta-both", pp), c("theta", pp))
    c7f = r(c("theta-both", pp), c("fallow-diag", pp))
    q["C7"] = {"vs_theta": c7, "vs_fallow": c7f, "pass": 0.45 <= c7 <= 1.0 and c7f > 1.3}
    med = {v: c(v, "paddy_only_swidden_share_median")
           for v in ("fallow-phi", "theta-phi", "theta-both")}  # fmt: skip
    dom = {v: c(v, "paddy_only_paddy_dominant")
           for v in ("fallow-phi", "theta-both", "theta-both-e10")}  # fmt: skip
    q["C8"] = {
        "swidden_share_median": med,
        "paddy_dominant_share": dom,
        "pass": all(x > 0.9 for x in med.values())
        and 0.20 <= dom["fallow-phi"] <= 0.45
        and 0.20 <= dom["theta-both"] <= 0.45
        and dom["theta-both-e10"] > 0.8,
    }
    pairs = (("theta-bo", "theta"), ("theta-phi", "theta"), ("theta-both", "theta"),
             ("fallow-phi", "fallow-diag"))  # fmt: skip
    am = {f"{a}/{b}": r(pop(a, "americas"), pop(b, "americas")) for a, b in pairs}
    q["C9"] = {"ratios": am, "pass": all(0.9 <= x <= 1.1 for x in am.values())}
    w = {f"{a}/{b}": r(pop(a, "world"), pop(b, "world")) for a, b in pairs}
    q["C10"] = {
        "ratios": w,
        "bands": {"theta-bo/theta": [0.70, 0.95], "theta-both/theta": [0.70, 0.95],
                  "theta-phi/theta": [0.95, 1.15], "fallow-phi/fallow-diag": [1.0, 1.2]},
        "pass": 0.70 <= w["theta-bo/theta"] <= 0.95
        and 0.70 <= w["theta-both/theta"] <= 0.95
        and 0.95 <= w["theta-phi/theta"] <= 1.15
        and 1.0 <= w["fallow-phi/fallow-diag"] <= 1.2,
    }  # fmt: skip
    d = {f"{a}/{b}": r(dense(a), dense(b)) for a, b in pairs}
    q["C11"] = {"ratios": d, "pass": all(0.9 <= x <= 1.1 for x in d.values())}
    variants = ("fallow-diag", "theta", "theta-bo", "theta-phi", "theta-both", "fallow-phi")
    lw = {v: lrow(v)["land"]["person_share"] + lrow(v)["walk"]["person_share"] for v in variants}
    land = {v: lrow(v)["land"]["person_share"] for v in variants}
    q["C12"] = {
        "land_plus_walk": lw,
        "land": land,
        "pass": all(x >= 0.9 for x in lw.values())
        and all(land[v] >= 0.85 for v in ("theta-bo", "theta-phi", "theta-both"))
        and abs(land["fallow-phi"] - land["fallow-diag"]) <= 0.15,
    }
    sb = {v: c(v, "burn_share_median_swidden") for v in ("theta-bo", "theta-both")}
    q["C13"] = {"burn_share": sb, "pass": all(x is not None and x >= 0.95 for x in sb.values())}

    def a0(v: str) -> float:
        return float(m[v]["theta"]["-700"]["swidden_A0_median"])

    q["C14"] = _band(r(a0("theta-bo"), a0("theta")), 0.95, 1.05)
    e10 = "theta-both-e10"
    q["C15"] = {
        "paddy_dominant_nodes": c(e10, dn),
        "americas_vs_theta_both": r(pop(e10, "americas"), pop("theta-both", "americas")),
        "pass": 1000 <= c(e10, dn) <= 1800
        and 3.0 <= r(pop(e10, "americas"), pop("theta-both", "americas")) <= 10.0,
    }
    q["report_population"] = {v: m[v]["population"] for v in m}
    q["report_L"] = {
        v: {k: lrow(v, k) for k in ("swidden", "crop:paddy", "crop:millet", "region:americas")}
        for v in m
        if "L" in m[v]["theta"]["-700"]
    }
    q["report_choice"] = {v: m[v]["choice"] for v in m}
    return q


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
    m.add_argument("--omega-from", required=True)
    j = sub.add_parser("judge")
    j.add_argument("metrics")
    j.add_argument("prefix")
    j.add_argument("--out", required=True)
    args = ap.parse_args()
    {"metrics": cmd_metrics, "judge": cmd_judge}[args.cmd](args)


if __name__ == "__main__":
    main()
