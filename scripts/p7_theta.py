"""P7 theta: the metrics, the judgement and the paddy diagnosis of docs/p7-theta.md.

    uv run python scripts/p7_theta.py metrics <out.json> <run dirs...>
    uv run python scripts/p7_theta.py judge <metrics.json> <prefix> --runs <runs...> [--out j]
    uv run python scripts/p7_theta.py paddy <base run> <fallow run> [--out p.json]

Run dirs are full paths (the Modal ``out/runs/<name>``) or names under ``data/cache/runs``.
The thresholds are the registered ones (§5, §6); they are not tuned here.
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

SWIDDEN = ("roots", "milpa")
TIMES = (-2200.0, -700.0)
FARMING = 0.05
STEADY = 5e-4
FULL = 0.999
"""§5.1: the disc is the whole territory / the territory is the whole walking disc."""
THETA_PRIME = 1.0 / (2.0 + 26.9)
"""§4: ``θ' = ε/(τ_p + τ_f)`` at ``ε`` = 1 (per year)."""
MIXED = 0.2
"""§6: a node is mixed when roots + milpa are more than this share of the crop labour."""


def _resolve(r: str) -> Path:
    from eranshahr.data import DataPaths

    return DataPaths.default().cache_dir("runs") / r


def _crops() -> tuple[list[int], list[str]]:
    from eranshahr.systems.livelihoods_world import WORLD_LIVELIHOODS

    crops = [i for i, lv in enumerate(WORLD_LIVELIHOODS) if lv.labour_days is not None]
    return crops, [WORLD_LIVELIHOODS[i].name for i in crops]


def _shares(m: np.ndarray, pop: np.ndarray, cls: np.ndarray) -> dict[str, Any]:
    nn = int(m.sum())
    w = pop[m]
    tot = float(w.sum())
    out: dict[str, Any] = {"nodes": nn, "persons": tot}
    for c in ("land", "walk", "labour", "moving"):
        sel = cls[m] == c
        out[c] = {
            "node_share": float(sel.mean()) if nn else 0.0,
            "person_share": float(w[sel].sum() / tot) if tot > 0 else 0.0,
        }
    return out


def theta_metrics(run: Path) -> dict[str, Any]:
    """§5: ``A₀``, ``θ/c`` and the land classes L at the swidden and farming nodes."""
    from eranshahr.data import DataPaths
    from eranshahr.systems.arrival import region_nodes
    from p7_forage import load_inputs

    crops, cnames = _crops()
    sw = [crops[cnames.index(c)] for c in SWIDDEN]
    snap = np.load(run / "run" / "snapshots.npz")
    z = np.load(run / "trace.npz")
    tt, tpop = z["t"], z["population"]
    regions = region_nodes(load_inputs(DataPaths.default()).mesh)
    out: dict[str, Any] = {}
    for t in TIMES:
        k = f"{t:.1f}"
        pop = snap[f"population@{k}"]
        sh = snap[f"labour_shares@{k}"]
        cl = sh[:, crops].sum(axis=1)
        farming = cl > FARMING
        swid = farming & (sh[:, sw].sum(axis=1) > 0.9 * cl)
        a0 = snap[f"cultivation_intensity@{k}"]
        res: dict[str, Any] = {
            "swidden_nodes": int(swid.sum()),
            "swidden_A0_median": float(np.median(a0[swid])) if swid.any() else None,
        }
        if f"burn_fertility@{k}" in snap and swid.any():
            res["swidden_theta_median"] = float(np.median(snap[f"burn_fertility@{k}"][swid]))
        if f"infield_edge@{k}" in snap:
            edge = snap[f"infield_edge@{k}"]
            terr = snap[f"infield_territory@{k}"]
            i1 = int(np.argmin(np.abs(tt - t)))
            i0 = int(np.argmin(np.abs(tt - (t - 100.0))))
            with np.errstate(divide="ignore", invalid="ignore"):
                rate = np.abs(np.log(tpop[i1] / tpop[i0])) / (tt[i1] - tt[i0])
            moving = np.nan_to_num(rate, nan=np.inf) >= STEADY
            full = edge >= FULL
            cls = np.where(
                full & (terr < FULL),
                "land",
                np.where(full, "walk", np.where(moving, "moving", "labour")),
            )
            dom = np.array(cnames)[np.argmax(sh[:, crops], axis=1)]
            lim: dict[str, Any] = {"all": _shares(farming, pop, cls)}
            lim["swidden"] = _shares(farming & np.isin(dom, SWIDDEN), pop, cls)
            for r, nodes in regions.items():
                m = np.zeros(len(pop), bool)
                m[nodes] = True
                lim[f"region:{r}"] = _shares(m & farming, pop, cls)
            for c in cnames:
                lim[f"crop:{c}"] = _shares(farming & (dom == c), pop, cls)
            res["L"] = lim
            res["edge_median_swidden"] = float(np.median(edge[swid])) if swid.any() else None
            res["territory_median_swidden"] = float(np.median(terr[swid])) if swid.any() else None
        out[f"{t:g}"] = res
    return out


def cmd_metrics(args: argparse.Namespace) -> None:
    import p7_burn
    from p7_win_extra import geometry, run_tables

    regions, lat, lon = geometry()
    res: dict[str, Any] = {}
    for r in args.runs:
        run = _resolve(r)
        try:
            tables = run_tables(run, regions, lat, lon)
        except KeyError:  # a window that does not reach 0 (the smoke runs)
            tables = None
        own = "intensity_land@-700.0" in np.load(run / "run" / "snapshots.npz")
        omega = None if own or args.omega_from is None else _resolve(args.omega_from)
        res[run.name] = {
            "tables": tables,
            "burn": p7_burn.burn_metrics(run, omega, TIMES),
            "theta": theta_metrics(run),
        }
    Path(args.out).write_text(json.dumps(res, indent=1, default=float) + "\n")


def judge(metrics: dict[str, Any], prefix: str, runs: dict[str, Path]) -> dict[str, Any]:
    """§5.2 as registered."""
    m = {k.removeprefix(prefix): v for k, v in metrics.items()}
    s = {v: json.loads((p / "series.json").read_text()) for v, p in runs.items()}

    def am(v: str, t: str = "0") -> float:
        return float(s[v][t]["regions"]["americas"]["population"])

    def th(v: str, key: str) -> Any:
        return m[v]["theta"]["-700"].get(key)

    def lsum(v: str) -> float:
        row = m[v]["theta"]["-700"]["L"]["swidden"]
        return float(row["land"]["person_share"] + row["walk"]["person_share"])

    a_f = th("fallow-diag", "swidden_A0_median")
    q: dict[str, Any] = {}
    d1 = th("theta", "swidden_A0_median") - a_f
    q["T1"] = {"dA0": d1, "pass": 0.55 <= d1 <= 0.95}
    d2 = th("theta-e01", "swidden_A0_median") - a_f
    q["T2"] = {"dA0": d2, "pass": 0.03 <= d2 <= 0.10}
    a3 = th("theta-e10", "swidden_A0_median")
    q["T3"] = {"A0": a3, "pass": 7.8 <= a3 <= 9.5}
    r4 = am("theta") / am("fallow-diag")
    q["T4"] = {"ratio": r4, "pass": 2.0 <= r4 <= 6.0}
    r5 = am("theta-e01") / am("fallow-diag")
    q["T5"] = {"ratio": r5, "pass": 1.05 <= r5 <= 1.6}
    q["T6"] = {"e10": am("theta-e10"), "theta": am("theta"), "pass": am("theta-e10") > am("theta")}
    d_t = m["theta"]["burn"]["-700"]["swidden"]["dense_density_median"]
    d_f = m["fallow-diag"]["burn"]["-700"]["swidden"]["dense_density_median"]
    q["T7"] = {"theta": d_t, "fallow-diag": d_f, "ratio": d_t / d_f, "pass": d_t / d_f > 1.5}
    t8 = th("theta", "swidden_theta_median")
    q["T8"] = {"theta_over_c": t8, "pass": t8 is not None and abs(t8 / THETA_PRIME - 1) <= 0.3}
    q["L1"] = {"base-diag": lsum("base-diag"), "pass": lsum("base-diag") < 0.5}
    q["L2"] = {
        "fallow-diag": lsum("fallow-diag"),
        "base-diag": lsum("base-diag"),
        "pass": lsum("fallow-diag") <= lsum("base-diag"),
    }
    q["L3"] = {"theta-e10": lsum("theta-e10"), "pass": lsum("theta-e10") > 0.5}
    q["report_L_theta"] = m["theta"]["theta"]["-700"]["L"]["swidden"]
    q["report_population"] = {
        v: {
            t: {
                "world": float(s[v][t]["population"]),
                "americas": am(v, t),
                "sahul": float(s[v][t]["regions"]["sahul"]["population"]),
            }
            for t in ("-4200", "-2200", "0")
        }
        for v in s
    }
    return q


def cmd_judge(args: argparse.Namespace) -> None:
    metrics = json.loads(Path(args.metrics).read_text())
    runs = {_resolve(r).name.removeprefix(args.prefix): _resolve(r) for r in args.runs}
    res = judge(metrics, args.prefix, runs)
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=1, default=float) + "\n")
    for k, v in res.items():
        if isinstance(v, dict) and "pass" in v:
            print(k, "PASS" if v["pass"] else "FAIL")


def paddy(base: Path, fallow: Path, t: float = -700.0) -> dict[str, Any]:
    """§6: where the paddy persons of ``fallow`` went, by the registered rules."""
    crops, cnames = _crops()
    k = f"{t:.1f}"
    ip = crops[cnames.index("paddy")]
    sw = [crops[cnames.index(c)] for c in SWIDDEN]
    sb, sf = np.load(base / "run" / "snapshots.npz"), np.load(fallow / "run" / "snapshots.npz")
    kb, kf = np.load(base / "known.npz"), np.load(fallow / "known.npz")
    keys = [str(x) for x in kb["keys"]]
    rice = keys.index("rice")
    know_b = kb[f"known@{t:g}"][:, rice] > 0
    know_f = kf[f"known@{t:g}"][:, rice] > 0
    nb, nf = sb[f"population@{k}"], sf[f"population@{k}"]
    shb, shf = sb[f"labour_shares@{k}"], sf[f"labour_shares@{k}"]
    s_b, s_f = 0.9 * shb[:, ip], 0.9 * shf[:, ip]
    pb, pf = s_b * nb, s_f * nf
    crop_b = shb[:, crops].sum(axis=1)
    mixed_b = shb[:, sw].sum(axis=1) > MIXED * np.where(crop_b > 0, crop_b, np.inf)
    groups = {
        "K": know_b & ~know_f,
        "M": know_b & know_f & mixed_b,
        "O": know_b & know_f & ~mixed_b,
    }
    d_total = float((pb - pf).sum())
    out: dict[str, Any] = {
        "paddy_persons": {"base": float(pb.sum()), "fallow": float(pf.sum())},
        "drop": d_total,
        "rice_known_nodes": {"base": int(know_b.sum()), "fallow": int(know_f.sum())},
        "unexplained_nodes_drop": float(
            (pb - pf)[~(groups["K"] | groups["M"] | groups["O"])].sum()
        ),
    }
    for g, sel in groups.items():
        d = float((pb - pf)[sel].sum())
        s_bar, n_bar = 0.5 * (s_b + s_f), 0.5 * (nb + nf)
        row: dict[str, Any] = {"nodes": int(sel.sum()), "drop": d, "share": d / d_total}
        if g != "K":
            row["share_term"] = float(((s_b - s_f) * n_bar)[sel].sum())
            row["population_term"] = float((s_bar * (nb - nf))[sel].sum())
            row["roots_milpa_share_of_crop_base"] = float(
                np.median(shb[sel][:, sw].sum(axis=1) / np.maximum(crop_b[sel], 1e-12))
            ) if sel.any() else None  # fmt: skip
            row["roots_milpa_share_of_crop_fallow"] = float(
                np.median(shf[sel][:, sw].sum(axis=1)
                          / np.maximum(shf[sel][:, crops].sum(axis=1), 1e-12))
            ) if sel.any() else None  # fmt: skip
        out[g] = row
    m_row = out["M"]
    verdict = []
    if m_row["share"] > 0.5 and m_row["population_term"] > m_row["share_term"]:
        verdict.append("mixed-node (supported)")
    if out["K"]["share"] > 0.5:
        verdict.append("knowledge (supported)")
    if m_row["share_term"] > m_row["population_term"]:
        verdict.append("share shift (supported)")
    out["verdict"] = verdict or ["undecided"]
    return out


def cmd_paddy(args: argparse.Namespace) -> None:
    res = paddy(_resolve(args.base), _resolve(args.fallow))
    text = json.dumps(res, indent=1, default=float)
    if args.out:
        Path(args.out).write_text(text + "\n")
    print(text)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("metrics")
    m.add_argument("out")
    m.add_argument("runs", nargs="+")
    m.add_argument("--omega-from", default=None)
    j = sub.add_parser("judge")
    j.add_argument("metrics")
    j.add_argument("prefix")
    j.add_argument("--runs", nargs="+", required=True)
    j.add_argument("--out", default=None)
    p = sub.add_parser("paddy")
    p.add_argument("base")
    p.add_argument("fallow")
    p.add_argument("--out", default=None)
    args = ap.parse_args()
    {"metrics": cmd_metrics, "judge": cmd_judge, "paddy": cmd_paddy}[args.cmd](args)


if __name__ == "__main__":
    main()
