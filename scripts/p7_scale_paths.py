"""p7-scale step 4 (``docs/p7-scale.md`` §11): the four paths of ``docs/p7-returns-design.md``
§4 (neither, the winter crop, the herd, both; and the crop at the share it has after the herd,
for the order) held every year and moved in year 0 only, on the Near-East judgements of -7049
of the R2 + R3 window, with the area rule S2 (and S2 with the herds' low-input cap).
Diagnostics: no new behaviour in ``src/`` outside the options named in the document (off by
default), nothing tuned.

    uv run python scripts/p7_scale_paths.py diag <out> [--limit N]
    uv run python scripts/p7_scale_paths.py check <diag run>
    uv run python scripts/p7_scale_paths.py analyze <out.json> <diag run>

**diag**: the R2 + R3 window (``acct-h-entry-batch-open-rep-herd``, as ``p7rep-diag-herd``) from
-7200 to -7048 with read-only hooks: at -7049 the window's own crop and herd judgements are kept
(P1) and every Near-East crop judgement gets the paths of :data:`PATHS` under each of
:data:`CONFIGS` (batched meshes). Writes ``paths_diag.json``. **check**: §11.4. **analyze**:
§11.3.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402

import p7_scale as sc  # noqa: E402

PREREG: dict[str, tuple[str, str, float, float]] = {}
"""No global run (``docs/p7-scale.md`` §4)."""


def run_metrics(run: Path, g: dict[str, Any] | None = None) -> dict[str, Any]:
    return {}


VARIANT = "acct-h-entry-batch-open-rep-herd"
FIXED_FROM = "p7rep-diag-herd"
T_JUDGE = -7049.0
HERDS = ("pastoral", "transhumant")
CONFIGS: dict[str, sc.Config] = {
    "S2": sc.Config(True, "settlements"),
    **{f"herd{int(r)}": sc.Config(True, "settlements", cap=tuple((h, r) for h in HERDS))
       for r in (1.0, 10.0, 100.0, 1000.0)},
}  # fmt: skip
"""§11.2: S2 (main) and S2 with the herds' cap (sensitivity)."""
SHARE_MIN = 0.1
"""The carrier threshold (``KnowledgeParams.share_min``, the run's value)."""
UPDATES = 10
"""§11.3: the share after this many labour updates (the start of year 10)."""


def saved_sets(run: Path) -> dict[str, Any]:
    """The saved -7049 Near-East judgements of ``p7rep-diag-herd``: crop and herd decisions by
    node (``budget_diag.json``)."""
    d = json.loads((run / "budget_diag.json").read_text())
    crop = {int(x["node"]): x for x in d["decisions"]
            if x["t"] == T_JUDGE and "ne" in x["sets"]}  # fmt: skip
    herd = {int(x["node"]): x for x in d["herd_decisions"]
            if x["t"] == T_JUDGE and "ne" in x["sets"]}  # fmt: skip
    return {"crop": crop, "herd": herd}


def best_candidate(g: Mapping[str, Mapping[str, Mapping[str, float]]], row: int | None) -> Any:
    """The (row, ratio) with the largest ``G(β = 1)`` (within ``row`` if given)."""
    best: tuple[float, int, str] | None = None
    for k, per in g.items():
        if row is not None and int(k) != row:
            continue
        for ratio, by_b in per.items():
            v = float(by_b["1.0"])
            if best is None or v > best[0]:
                best = (v, int(k), str(ratio))
    return None if best is None else (best[1], best[2])


# -- the paths ---------------------------------------------------------------------------------


def path_specs(v: Any, crop: tuple[int, str], herds: Sequence[int]) -> list[tuple[str, Any]]:
    """The paths of one settlement: ``(name, move)``; ``0`` has none, ``C'`` the crop moved at
    ``δ (1 - δ)``, ``L@h``/``CL@h`` per herd candidate."""
    from eranshahr.systems.entry import candidate_moves

    moves = {(k, r): mv for k, r, mv in candidate_moves(v, [crop[0], *herds])}
    c = moves[crop]
    d = float(c[3])
    c_low = (c[0], c[1], c[2], d * (1.0 - d))
    out: list[tuple[str, Any]] = [("0", None), ("C", c), ("C'", c_low)]
    for h in herds:
        hm = next(mv for (k, _), mv in moves.items() if k == h)
        out += [(f"L@{h}", hm), (f"CL@{h}", [c, hm])]
    return out


def run_four(
    system: Any,
    ctx: Any,
    items: Sequence[tuple[Any, Any, Any, tuple[int, str], Sequence[int]]],
    horizon: int,
    blocks: int = 512,
) -> list[dict[str, Any]]:
    """For each ``(view, representative, state, crop, herd rows)``: every path of
    :func:`path_specs` held every year (``held``: the move on the ``0`` path's allocation each
    year) and moved in year 0 only (``once``): outputs per year and the start-of-year (worked)
    shares of every row."""
    from eranshahr.engine.system import param
    from eranshahr.systems.clearing import LAND_SPLIT
    from eranshahr.systems.common import LABOUR_SHARES
    from eranshahr.systems.entry import Batch, apply_move

    reach = float(param(system.params.transhumance_range))
    out: list[dict[str, Any]] = []
    chunk: list[int] = []
    size = 0

    def specs(i: int) -> list[tuple[str, Any, str]]:
        v, _, _, crop, herds = items[i]
        res = [("0", None, "held")]
        for name, mv in path_specs(v, crop, herds)[1:]:
            res += [(name, mv, "held"), (name, mv, "once")]
        return res

    def flush() -> None:
        if not chunk:
            return
        reps = [items[i][1] for i in chunk]
        states = [items[i][2] for i in chunk]
        owner: list[int] = []
        paths: list[tuple[int, str, Any, str]] = []
        base: list[int] = []
        for j, i in enumerate(chunk):
            base.append(len(owner))
            for name, mv, mode in specs(i):
                owner.append(j)
                paths.append((j, name, mv, mode))
        batch = Batch(reps, states, owner, reach)
        cur = dict(batch.state)
        ys: list[list[float]] = [[] for _ in paths]
        sh: list[list[list[float]]] = [[] for _ in paths]
        t = float(ctx.t)
        for yr in range(horizon):
            shares = np.array(cur[LABOUR_SHARES], dtype=np.float64)
            split = np.array(cur[LAND_SPLIT], dtype=np.float64)
            for b, (j, _, mv, mode) in enumerate(paths):
                if mv is None or (mode == "once" and yr > 0):
                    continue
                at = batch.nodes[b if yr == 0 else base[j]][0]
                s, sp = apply_move(shares[at], split[at], mv)
                idx = batch.nodes[b]
                shares[idx] = s
                split[idx] = sp
            cur[LABOUR_SHARES], cur[LAND_SPLIT] = shares, split
            for b in range(len(paths)):
                sh[b].append(shares[batch.nodes[b][0]].tolist())
            cur, y = batch.step(cur, t + yr)
            for b, v in enumerate(y):
                ys[b].append(v)
        for j in range(len(chunk)):
            rec: dict[str, Any] = {}
            for b, (o, name, _, mode) in enumerate(paths):
                if o == j:
                    rec.setdefault(name, {})[mode] = {"y": ys[b], "shares": sh[b]}
            out.append(rec)

    for i in range(len(items)):
        need = len(specs(i))
        if chunk and size + need > blocks:
            flush()
            chunk, size = [], 0
        chunk.append(i)
        size += need
    flush()
    return out


def four_paths(
    system: Any, ctx: Any, asks: Sequence[tuple[int, float, float, tuple[int, str], list[int]]]
) -> dict[str, list[dict[str, Any]]]:
    """Every ask under every configuration of :data:`CONFIGS` (one batch per configuration)."""
    from eranshahr.systems.entry import candidate_moves, decision, representative

    ep = system.params.cropland.intensity.budget.entry
    res: dict[str, list[dict[str, Any]]] = {}
    for name, cfg in CONFIGS.items():
        v = sc.view(system, cfg)
        items = []
        for node, farm, arable, crop, herds in asks:
            rep, st = representative(v, ctx, int(node), float(farm), float(arable))
            items.append((v, rep, st, crop, herds))
        done = run_four(system, ctx, items, ep.horizon)
        rows = []
        for (v_, rep, _, crop, _), paths in zip(items, done, strict=True):
            # the S2 judgement of the crop candidate from the same held paths (§11.4)
            y_c = paths["C"]["held"]["y"]
            ys = {(k, r): y_c for k, r, _ in candidate_moves(v_, [crop[0]])}
            dec = decision(v_, [crop[0]], paths["0"]["held"]["y"], ys, rep.farm)
            rows.append({"z": rep.z, "farm_rep": rep.farm, "paths": paths,
                         "decision_C": sc._jsonable(dec)})  # fmt: skip
        res[name] = rows
    return res


# -- the hooked window -------------------------------------------------------------------------


def _herd_g(r: Mapping[str, Any]) -> dict[str, dict[str, float]]:
    """A herd decision's ``G`` as ``p7_budget`` saved it (row -> β -> G)."""
    return {str(k): {str(b): float(g) for b, g in per["herd"].items()} for k, per in r["G"].items()}


def install(rec: dict[str, Any], saved: Mapping[str, Any], limit: int | None) -> Callable[[], None]:
    from eranshahr.systems.production import ProductionSystem

    (orig,) = (getattr(ProductionSystem, m) for m in ("_entry",))
    rec.setdefault("judged", [])

    def entry(self: Any, ctx: Any, shares: Any, next_shares: Any, full_gross: Any, farm: Any,
              arable: Any) -> Any:  # fmt: skip
        res = orig(self, ctx, shares, next_shares, full_gross, farm, arable)
        if abs(float(ctx.t) - T_JUDGE) > 1e-9:
            return res
        crop_rec = {int(k): v for k, v in self.entry_record.items()}
        herd_rec = {int(k): v for k, v in self.entry_herd_record.items()}
        rec["P1"] = {
            "crop_saved": len(saved["crop"]),
            "crop_same": sum(json.dumps(sc._jsonable(crop_rec[n]["G"]), sort_keys=True)
                             == json.dumps(x["G"], sort_keys=True)
                             for n, x in saved["crop"].items() if n in crop_rec),
            "herd_saved": len(saved["herd"]),
            "herd_same": sum(json.dumps(_herd_g(herd_rec[n]), sort_keys=True)
                             == json.dumps(x["G"], sort_keys=True)
                             for n, x in saved["herd"].items() if n in herd_rec),
        }  # fmt: skip
        nodes = sorted(saved["crop"])
        if limit is not None:
            nodes = nodes[:limit]
        names = [lv.name for lv in self.table]
        asks, meta = [], []
        for n in nodes:
            r = crop_rec[n]
            g = sc._jsonable(r["G"])
            crop = best_candidate(g, None if r["crop"] is None else int(r["crop"]))
            h = herd_rec.get(n)
            if h is None:
                herds: list[int] = []
                h_acc = None
            elif h["crop"] is not None:
                herds = [int(h["crop"])]
                h_acc = int(h["crop"])
            else:
                herds = sorted(int(k) for k in h["G"])
                h_acc = None
            asks.append((n, float(farm[n]), float(arable[n]), crop, herds))
            meta.append({"node": n, "farm": float(farm[n]), "crop": list(crop),
                         "crop_accepted": r["crop"] is not None, "herds": herds,
                         "herd_accepted": h_acc,
                         "herd_judged": h is not None,
                         "herd_names": [names[k] for k in herds]})  # fmt: skip
        done = four_paths(self, ctx, asks)
        for j, m in enumerate(meta):
            rec["judged"].append({**m, "configs": {c: v[j] for c, v in done.items()}})
        rec["names"] = names
        rec["keys"] = [lv.crop for lv in self.table]
        rec["work_days"] = float(self.params.work_days)
        return res

    setattr(ProductionSystem, "_entry", entry)  # noqa: B010

    def remove() -> None:
        setattr(ProductionSystem, "_entry", orig)  # noqa: B010

    return remove


def cmd_diag(args: argparse.Namespace) -> None:
    import p7_burn
    import p7_trig
    from eranshahr.data import DataPaths

    out = DataPaths.default().cache_dir("runs", args.out)
    saved = saved_sets(p7_trig.run_dir(FIXED_FROM))
    cfgs = {k: dataclasses.asdict(v) for k, v in CONFIGS.items()}
    rec: dict[str, Any] = {"variant": VARIANT, "fixed_from": FIXED_FROM, "limit": args.limit,
                           "configs": cfgs}  # fmt: skip
    remove = install(rec, saved, args.limit)
    ns = argparse.Namespace(out=args.out, variant=VARIANT, seed=0, t0=-7200.0, t1=args.t1,
                            snap_at=None)  # fmt: skip
    try:
        p7_burn.cmd_window(ns)
    finally:
        remove()
    (out / "paths_diag.json").write_text(json.dumps(rec, default=float) + "\n")


# -- check and analysis (§11.3, §11.4) --------------------------------------------------------

BETAS = (1.0, 0.97, 0.95)


def q_of(y: Any, beta: float) -> float:
    a = np.asarray(y, dtype=np.float64)
    return float((a * beta ** np.arange(len(a))).sum())


def site_gains(x: Mapping[str, Any], cfg: str, names: Sequence[str], keys: Sequence[Any],
               work: float) -> dict[str, Any]:  # fmt: skip
    """§11.3 for one site under ``cfg``: per herd candidate the gains, ``J`` both ways, ``G``
    per day and the once-path shares; the herd row chosen (§11.1)."""
    from eranshahr.systems import returns as rt

    c = x["configs"][cfg]
    pp = c["paths"]
    farm = float(c["farm_rep"])
    crop_row = int(x["crop"][0])
    crop_key = keys[crop_row]
    carriers = [i for i, k in enumerate(keys) if k == crop_key]
    out: dict[str, Any] = {"crop_row": crop_row, "herds": {}}

    def q(name: str, mode: str, b: float) -> float:
        return q_of(pp[name][mode]["y"], b)

    def share(name: str, mode: str, rows: Sequence[int]) -> list[float]:
        return [float(np.sum(np.asarray(s)[list(rows)])) for s in pp[name][mode]["shares"]]

    def days(name: str, ref: str, mode: str, rows: Sequence[int]) -> list[float]:
        a, b_ = share(name, mode, rows), share(ref, "held", rows)
        return [work * farm * (u - v) for u, v in zip(a, b_, strict=True)]

    def once_stats(name: str, rows: Sequence[int], carry: Sequence[int]) -> dict[str, Any]:
        s = share(name, "once", rows)
        cs = share(name, "once", carry)
        held_c = share(name, "held", carry)
        return {"share10": s[UPDATES] if len(s) > UPDATES else None,
                "min_after_first": float(min(s[1:])) if len(s) > 1 else None,
                "first_carrier_once": next((i for i, v in enumerate(cs) if v >= SHARE_MIN), None),
                "first_carrier_held": next((i for i, v in enumerate(held_c) if v >= SHARE_MIN),
                                           None)}  # fmt: skip

    out["C|0"] = {str(b): q("C", "held", b) - q("0", "held", b) for b in BETAS}
    out["C|0_once"] = {str(b): q("C", "once", b) - q("0", "held", b) for b in BETAS}
    out["C_once"] = once_stats("C", [crop_row], carriers)
    out["G_C|0"] = {str(b): rt.gain_per_day(out["C|0"][str(b)],
                                             days("C", "0", "held", [crop_row]), b)
                    for b in BETAS}  # fmt: skip
    out["G_C|0_decision"] = x["configs"][cfg]["decision_C"]["G"]
    for h in x["herds"]:
        herd_key = keys[h]
        h_carry = [i for i, k in enumerate(keys) if k == herd_key]
        qs = {b: {p: q(p, "held", b) for p in ("C",)} for b in BETAS}
        r: dict[str, Any] = {}
        for b in BETAS:
            qq = {"0": q("0", "held", b), "C": qs[b]["C"], "L": q(f"L@{h}", "held", b),
                  "CL": q(f"CL@{h}", "held", b)}  # fmt: skip
            g = rt.path_gains(qq)
            g["C'|0"] = q("C'", "held", b) - qq["0"]
            g["C'|0 - C|L"] = g["C'|0"] - g["C|L"]
            qo = {"0": qq["0"], "C": q("C", "once", b), "L": q(f"L@{h}", "once", b),
                  "CL": q(f"CL@{h}", "once", b)}  # fmt: skip
            g_once = rt.path_gains(qo)
            r[str(b)] = {"held": g, "once": g_once,
                         "J_rel_diff": abs(g["J_crop"] - g["J_herd"])
                         / max(abs(g["J_crop"]), abs(qq["0"]) * 1e-12, 1e-300),
                         "G_C|L": rt.gain_per_day(g["C|L"], days(f"CL@{h}", f"L@{h}", "held",
                                                                  [crop_row]), b),
                         "G_L|0": rt.gain_per_day(g["L|0"], days(f"L@{h}", "0", "held", [h]), b),
                         "G_L|C": rt.gain_per_day(g["L|C"], days(f"CL@{h}", "C", "held", [h]),
                                                  b)}  # fmt: skip
        r["CL_once_crop"] = once_stats(f"CL@{h}", [crop_row], carriers)
        r["CL_once_herd"] = once_stats(f"CL@{h}", [h], h_carry)
        r["L_once_herd"] = once_stats(f"L@{h}", [h], h_carry)
        sums = [abs(float(np.sum(s)) - 1.0) for p in pp.values() for m in p.values()
                for s in m["shares"]]  # fmt: skip
        r["share_sum_err"] = max(sums)
        out["herds"][names[h]] = r
    # the herd row of §11.1: the accepted one, else the larger Q_L(β = 1)
    if x["herds"]:
        if x["herd_accepted"] is not None:
            out["herd_row"] = names[int(x["herd_accepted"])]
        else:
            out["herd_row"] = max(x["herds"], key=lambda h: q(f"L@{h}", "held", 1.0))
            out["herd_row"] = names[int(out["herd_row"])]
    else:
        out["herd_row"] = None
    return out


def cmd_check(args: argparse.Namespace) -> None:
    import p7_trig

    rec = json.loads((p7_trig.run_dir(args.run) / "paths_diag.json").read_text())
    names, keys, work = rec["names"], rec["keys"], rec["work_days"]
    bad, j_max, sum_max, g_err = 0, 0.0, 0.0, 0.0
    for x in rec["judged"]:
        for c in CONFIGS:
            for p in x["configs"][c]["paths"].values():
                for m in p.values():
                    if not np.isfinite(m["y"]).all():
                        bad += 1
            s = site_gains(x, c, names, keys, work)
            for h in s["herds"].values():
                j_max = max(j_max, max(h[str(b)]["J_rel_diff"] for b in BETAS))
                sum_max = max(sum_max, h["share_sum_err"])
            dec = s["G_C|0_decision"]
            row, ratio = str(x["crop"][0]), x["crop"][1]
            for b in BETAS:
                g_dec = float(dec[row][ratio][str(b)])
                g_mine = s["G_C|0"][str(b)][0]
                if g_mine is None:
                    bad += 1
                    continue
                g_err = max(g_err, abs(g_mine - g_dec) / max(abs(g_dec), 1e-300))
    print(json.dumps({"P1": rec.get("P1"), "judged": len(rec["judged"]), "problems": bad,
                      "J_rel_diff_max": j_max, "share_sum_err_max": sum_max,
                      "G_initial_vs_decision_max": g_err}))  # fmt: skip


def _f84(x: Mapping[str, Any]) -> bool:
    """F84: the crop and the herd both accepted at -7049."""
    return bool(x["crop_accepted"] and x["herd_accepted"] is not None)


def _frac(v: Sequence[bool]) -> float | None:
    return float(np.mean(v)) if len(v) else None


def cmd_analyze(args: argparse.Namespace) -> None:
    import p7_trig

    out = Path(args.out)
    if out.exists():
        raise FileExistsError(out)
    rec = json.loads((p7_trig.run_dir(args.run) / "paths_diag.json").read_text())
    names, keys, work = rec["names"], rec["keys"], rec["work_days"]
    res: dict[str, Any] = {"P1": rec.get("P1"), "n": len(rec["judged"])}
    m = 100.0
    for c in CONFIGS:
        part: dict[str, Any] = {}
        for set_name in ("F84", "A"):
            xs = [x for x in rec["judged"] if set_name == "A" or _f84(x)]
            gs = [site_gains(x, c, names, keys, work) for x in xs]
            with_h = [(x, g) for x, g in zip(xs, gs, strict=True) if g["herd_row"] is not None]
            hr = [g["herds"][g["herd_row"]] for _, g in with_h]
            all_pos = [all(g["C|0"][str(b)] > 0 for b in BETAS) for g in gs]
            p: dict[str, Any] = {
                "n": len(xs), "with_herd": len(with_h),
                "no_herd_reason": sorted({("not judged for herds" if not x["herd_judged"]
                                           else "no herd row") for x in xs if not x["herds"]}),
                "C|0_entry": int(sum(all_pos)),
                "C|0_skip": int(sum(all(g["C|0"][str(b)] <= 0 for b in BETAS) for g in gs)),
                "C|0_once_positive_b1": int(sum(g["C|0_once"]["1.0"] > 0 for g in gs)),
                "C|L_entry": int(sum(all(h[str(b)]["held"]["C|L"] > 0 for b in BETAS) for h in hr)),
                "C|L_skip": int(sum(all(h[str(b)]["held"]["C|L"] <= 0 for b in BETAS) for h in hr)),
                "L|0_entry": int(sum(all(h[str(b)]["held"]["L|0"] > 0 for b in BETAS) for h in hr)),
                "J_negative_b1": int(sum(h["1.0"]["held"]["J_crop"] < 0 for h in hr)),
                "J_once_negative_b1": int(sum(h["1.0"]["once"]["J_crop"] < 0 for h in hr)),
                "J_over_C|0_median_b1": _med([h["1.0"]["held"]["J_crop"] / abs(g["C|0"]["1.0"])
                                              for (_, g), h in zip(with_h, hr, strict=True)
                                              if g["C|0"]["1.0"] != 0]),
                "order_C'|0_minus_C|L_median_b1": _med(
                    [h["1.0"]["held"]["C'|0 - C|L"] for h in hr]
                ),
                "C|0_median_b1": _med([g["C|0"]["1.0"] for g in gs]),
                "C|L_median_b1": _med([h["1.0"]["held"]["C|L"] for h in hr]),
                "L|0_median_b1": _med([h["1.0"]["held"]["L|0"] for h in hr]),
                "G_initial_C|0_median_b1": _med([g["G_C|0"]["1.0"][0] for g in gs]),
                "G_day_C|0_median_b1": _med([g["G_C|0"]["1.0"][1] for g in gs]),
                "G_initial_C|L_median_b1": _med([h["1.0"]["G_C|L"][0] for h in hr]),
                "G_day_C|L_median_b1": _med([h["1.0"]["G_C|L"][1] for h in hr]),
                "G_initial_L|0_median_b1": _med([h["1.0"]["G_L|0"][0] for h in hr]),
                "G_day_L|0_median_b1": _med([h["1.0"]["G_L|0"][1] for h in hr]),
                "C_once_share10_below_1m": _frac([g["C_once"]["share10"] < 1.0 / m for g in gs]),
                "C_once_share10_median": _med([g["C_once"]["share10"] for g in gs]),
                "C_once_min_median": _med([g["C_once"]["min_after_first"] for g in gs]),
                "C_once_carrier_reached": int(sum(g["C_once"]["first_carrier_once"] is not None
                                                  for g in gs)),
                "C_held_carrier_reached": int(sum(g["C_once"]["first_carrier_held"] is not None
                                                  for g in gs)),
                "CL_once_crop_share10_median": _med([h["CL_once_crop"]["share10"] for h in hr]),
                "CL_once_crop_carrier_reached": int(sum(h["CL_once_crop"]["first_carrier_once"]
                                                        is not None for h in hr)),
                "CL_once_herd_share10_median": _med([h["CL_once_herd"]["share10"] for h in hr]),
                "CL_once_herd_carrier_reached": int(sum(h["CL_once_herd"]["first_carrier_once"]
                                                        is not None for h in hr)),
                "L_once_herd_share10_median": _med([h["L_once_herd"]["share10"] for h in hr]),
                "J_rel_diff_max": max((h[str(b)]["J_rel_diff"] for h in hr for b in BETAS),
                                      default=None),
                "herd_rows": {nm: sum(g["herd_row"] == nm for _, g in with_h)
                              for nm in ("pastoral", "transhumant")},
            }  # fmt: skip
            p["AB"] = ab_table(xs, c, names, keys)
            part[set_name] = p
        res[c] = part
    res["knowledge_arrival"] = knowledge_arrival(p7_trig.run_dir(FIXED_FROM))
    out.write_text(json.dumps(res, indent=1, default=float) + "\n")


PERSIST_AT = (0, 1, 5, 10, 28)
"""``docs/p7-scale-review.md`` §2.1: the updates at which the winter-crop share is read."""


def ab_table(xs: Sequence[Mapping[str, Any]], cfg: str, names: Sequence[str],
             keys: Sequence[Any]) -> dict[str, Any]:  # fmt: skip
    """``docs/p7-scale-review.md`` §2: per allocation mode (``held``: moved every year;
    ``once``: the first year only) and β, ``A = Q(C) - Q(0)``, ``B = Q(CL) - Q(L)`` and ``J/A``
    (per site, then the median) at the sites with a herd row (the accepted one, else the larger
    ``Q_L``), also for the first year alone and for the settled-pastoral sites; the winter-crop
    total (every row with the key ``winter_cereals``) of the once paths C, C' and CL after
    :data:`PERSIST_AT` updates, the sites reaching ``SHARE_MIN`` in 29 years, the ratio CL/C'
    after 10 updates and the sites below ``1/m`` after 10 updates (the selected row and the
    total)."""
    winter = [i for i, k in enumerate(keys) if k == "winter_cereals"]
    rows: list[tuple[Mapping[str, Any], int]] = []
    for x in xs:
        if not x["herds"]:
            continue
        pp = x["configs"][cfg]["paths"]
        if x["herd_accepted"] is not None:
            h = int(x["herd_accepted"])
        else:
            h = int(max(x["herds"], key=lambda r: q_of(pp[f"L@{r}"]["held"]["y"], 1.0)))
        rows.append((x, h))

    def path(x: Mapping[str, Any], name: str, mode: str) -> Mapping[str, Any]:
        pp = x["configs"][cfg]["paths"]
        got: Mapping[str, Any] = pp[name]["held" if name == "0" else mode]
        return got

    out: dict[str, Any] = {"n": len(rows)}
    for mode in ("held", "once"):
        for b in BETAS:
            a_v, b_v, a1, b1, j_p = [], [], [], [], []
            for x, h in rows:
                y = {
                    k: np.asarray(path(x, nm, mode)["y"], dtype=np.float64)
                    for k, nm in (("0", "0"), ("C", "C"), ("L", f"L@{h}"), ("CL", f"CL@{h}"))
                }
                aa = q_of(y["C"], b) - q_of(y["0"], b)
                bb = q_of(y["CL"], b) - q_of(y["L"], b)
                a_v.append(aa)
                b_v.append(bb)
                a1.append(float(y["C"][0] - y["0"][0]))
                b1.append(float(y["CL"][0] - y["L"][0]))
                if names[h] == "pastoral" and aa != 0:
                    j_p.append((bb - aa) / aa)
            a_arr, b_arr = np.asarray(a_v), np.asarray(b_v)
            ratio = np.where(a_arr != 0, (b_arr - a_arr) / np.where(a_arr != 0, a_arr, 1.0), np.nan)
            out[f"{mode}_{b}"] = {
                "A_median": _med(list(a_arr)), "B_median": _med(list(b_arr)),
                "J_over_A_median": _med(list(ratio)), "B_positive": int((b_arr > 0).sum()),
                "A_positive": int((a_arr > 0).sum()),
                "J_over_A_median_pastoral": _med(j_p), "n_pastoral": len(j_p),
                "first_year_A_median": _med(a1), "first_year_B_median": _med(b1),
                "first_year_A_positive": int(sum(v > 0 for v in a1)),
                "first_year_B_positive": int(sum(v > 0 for v in b1)),
            }  # fmt: skip
    m = 100.0
    per: dict[str, Any] = {}
    w10: dict[str, np.ndarray] = {}
    for nm in ("C", "C'", "CL"):
        ws = []
        for x, h in rows:
            name = f"CL@{h}" if nm == "CL" else nm
            sh = np.asarray(path(x, name, "once")["shares"], dtype=np.float64)
            ws.append(sh[:, winter].sum(axis=1))
        w = np.asarray(ws)
        w10[nm] = w[:, 10]
        per[nm] = {
            "winter_total_median_pct": {str(i): 100.0 * float(np.median(w[:, i]))
                                        for i in PERSIST_AT},
            "reach_share_min": int((w.max(axis=1) >= SHARE_MIN).sum()),
            "below_1m_at_10": int((w[:, 10] < 1.0 / m).sum()),
            "fell_by_10": int((w[:, 10] < w[:, 0]).sum()),
        }  # fmt: skip
    sel = []
    for x, _ in rows:
        r = int(x["crop"][0])
        sh = np.asarray(path(x, "C", "once")["shares"], dtype=np.float64)
        sel.append(sh[10, r])
    per["C"]["selected_row_below_1m_at_10"] = int((np.asarray(sel) < 1.0 / m).sum())
    ratio10 = w10["CL"] / np.where(w10["C'"] > 0, w10["C'"], np.nan)
    per["CL_over_C'_at_10_median"] = float(np.nanmedian(ratio10))
    per["CL_below_C'_at_10"] = int((w10["CL"] < w10["C'"]).sum())
    out["persistence"] = per
    return out


def knowledge_arrival(run: Path) -> dict[str, Any]:
    """§11.3: the Near-East nodes whose winter cereals arrived after -7049 up to -6900 in the
    saved R2 + R3 window (knowledge is not lost there)."""
    z = np.load(run / "final_knowledge.npz")
    keys = [str(k) for k in z["crop_keys"]]
    since = np.asarray(z["crop_since"], dtype=np.float64)[:, keys.index("winter_cereals")]
    known = np.isfinite(since)
    later = known & (since > T_JUDGE) & (since <= -6900.0)
    return {"by_-7049": int((known & (since <= T_JUDGE)).sum()),
            "after_-7049_to_-6900": int(later.sum())}  # fmt: skip


def _med(v: Sequence[float | None]) -> float | None:
    a = [float(x) for x in v if x is not None and np.isfinite(x)]
    return float(np.median(a)) if a else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("diag")
    d.add_argument("out")
    d.add_argument("--t1", type=float, default=-7048.0)
    d.add_argument("--limit", type=int, default=None)
    c = sub.add_parser("check")
    c.add_argument("run")
    a = sub.add_parser("analyze")
    a.add_argument("out")
    a.add_argument("run")
    args = ap.parse_args()
    {"diag": cmd_diag, "check": cmd_check, "analyze": cmd_analyze}[args.cmd](args)


if __name__ == "__main__":
    main()
