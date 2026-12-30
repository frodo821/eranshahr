"""p7-scale (``docs/p7-scale.md``): the representative settlement scaled to the node
(``docs/p7-returns-design.md`` §2.1), the seed field per settlement (§2.2), on the fixed
judgements of the R2 diagnostic window. Diagnostics: no new behaviour in ``src/`` outside the
options named in the document (off by default), nothing tuned.

    uv run python scripts/p7_scale.py diag <out> [--t1 -6900] [--limit N]
    uv run python scripts/p7_scale.py check <diag run>
    uv run python scripts/p7_scale.py analyze <out.json> <diag run>

**diag**: the R2 variant's window (``acct-h-entry-batch-open-rep``, as ``p7rep-diag-rep``) with
read-only hooks: at every year the R2 entry judges a node of the fixed sets (the node-years of
``p7rep-diag-rep``'s ``budget_diag.json``), the node is judged again from the same state
under each configuration of :data:`CONFIGS` (all paths of a year on batched meshes): staying
out, each candidate (crop x ratio) held every year and moved in year 0 only (the forced
trial, also where the judgement said no). The R2 judgement's own record, the batched and the
one-by-one judgements of ``S1`` (:data:`SEPARATE`) and the node's own livelihoods every year
are kept too. Writes ``scale_diag.json`` next to the run.

**check**: every value ``analyze`` reads is in the record and finite (``docs/p7-scale.md`` §4).
**analyze**: ``docs/p7-scale.md`` §2.2 and §3: I1, I2, A1, A2, the counts and the continuity.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import math
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402

# -- the pre-registration (docs/p7-scale.md §4: no band on a global run) --------------------

PREREG: dict[str, tuple[str, str, float, float]] = {}
"""No global run in this stage (``docs/p7-returns-design.md`` §5.3 5): the stage's checks
read the hooked window's record (:func:`check`)."""


def run_metrics(run: Path, g: dict[str, Any] | None = None) -> dict[str, Any]:
    return {}


# -- the configurations (docs/p7-scale.md §2.1, §5) -------------------------------------------

VARIANT = "acct-h-entry-batch-open-rep"
FIXED_FROM = "p7rep-diag-rep"
"""The R2 diagnostic window whose judgements (node, year) are the fixed sets."""
SETS = ("ne", "roots")


@dataclasses.dataclass(frozen=True)
class Config:
    scale: bool
    rule: str = "fixed"
    z: float | None = None
    pure: bool | None = None
    cap: tuple[tuple[str, float], ...] | None = None
    """``ProductionParams.labour_cap`` (``docs/p7-scale.md`` step 3; ``None``: off)."""


CONFIGS: dict[str, Config] = {
    "R2": Config(False),
    "R2p": Config(False, pure=True),
    "S1": Config(True),
    "N1": Config(True, z=1.0),
    "S2": Config(True, "settlements"),
    "N2": Config(True, "settlements", z=1.0),
}
"""``R2``: as the window judges; ``R2p``: R2 with its land the whole of its mesh nodes (no
water part, ``docs/p7-scale.md`` §5); ``S1``: §2.1; ``N1``: the node itself (``z = 1``) on the
settlement mesh, seed field ``B_0``; ``S2``: §2.2; ``N2``: the node, ``B_0 N_f/m``."""
SEPARATE = {"ne_entered": 6, "ne_first_out": 10, "roots_first": 10}
"""I2: the node-years of ``S1`` also judged one by one (:func:`~eranshahr.systems.entry.judge`)."""


def view(system: Any, cfg: Config) -> Any:
    """The production system with the configuration's entry scale and seed rule."""
    p = system.params
    ip = p.cropland.intensity
    bud = ip.budget
    ep = dataclasses.replace(bud.entry, scale=cfg.scale)
    ip = dataclasses.replace(ip, budget=dataclasses.replace(bud, entry=ep))
    cl = dataclasses.replace(p.cropland, intensity=ip, seed_rule=cfg.rule)
    out = copy.copy(system)
    if cfg.cap is None:
        out.params = dataclasses.replace(p, cropland=cl)
    else:
        out.params = dataclasses.replace(p, cropland=cl, labour_cap=dict(cfg.cap))
    return out


def seed_ha(rep: Any) -> float:
    """The settlement's seed field target (ha)."""
    from eranshahr.engine.system import param

    cp = rep.params.cropland
    b = float(param(cp.seed_area))
    if cp.seed_rule == "settlements":
        b *= rep.farm / float(cp.intensity.infield.settlement)
    if "seed_scale" in rep.world.data:
        b *= float(np.asarray(rep.world.data["seed_scale"])[0])
    return b / 1e4


# -- the batched paths ------------------------------------------------------------------------


def _year0(live: Any, node: int) -> dict[str, list[float]]:
    return {
        "labour": np.asarray(live.labour, dtype=np.float64)[:, node].tolist(),
        "output": np.asarray(live.output, dtype=np.float64)[:, node].tolist(),
        "potential": np.asarray(live.potential, dtype=np.float64)[:, node].tolist(),
        "reference": np.asarray(live.reference, dtype=np.float64)[:, node].tolist(),
        "wage": float(np.asarray(live.wage, dtype=np.float64)[node]),
    }


def run_paths(
    system: Any,
    ctx: Any,
    items: Sequence[tuple[Any, Any, Any, Sequence[int]]],
    horizon: int,
    blocks: int = 512,
) -> list[dict[str, Any]]:
    """For each ``(view, representative, state, crops)`` … the paths of one settlement:
    ``"out"`` and per candidate ``"k|ratio"`` the held (``"held"``) and the year-0 only
    (``"once"``) paths: outputs per year, the candidate's share at the start of each year,
    and year 0's livelihoods (node 0). The settlements share batched meshes (blocks of whole
    settlements, at most ``blocks`` paths each; the blocks are independent)."""
    from eranshahr.engine.system import param
    from eranshahr.systems.clearing import LAND_SPLIT
    from eranshahr.systems.common import LABOUR_SHARES, LIVELIHOODS
    from eranshahr.systems.entry import Batch, apply_move, candidate_moves

    reach = float(param(system.params.transhumance_range))
    out: list[dict[str, Any]] = []
    chunk: list[int] = []
    size = 0

    def flush() -> None:
        if not chunk:
            return
        reps = [items[i][1] for i in chunk]
        states = [items[i][2] for i in chunk]
        owner: list[int] = []
        paths: list[tuple[int, str, Any, str, int | None]] = []  # (j, key, move, mode, row)
        base: list[int] = []
        for j, i in enumerate(chunk):
            v, _, _, crops = items[i]
            base.append(len(owner))
            owner.append(j)
            paths.append((j, "out", None, "out", None))
            for k, ratio, move in candidate_moves(v, crops):
                for mode in ("held", "once"):
                    owner.append(j)
                    paths.append((j, f"{k}|{ratio}", move, mode, k))
        # the settlements of a chunk share one inner parameter set (same seed rule)
        batch = Batch(reps, states, owner, reach)
        cur = dict(batch.state)
        ys: list[list[float]] = [[] for _ in paths]
        sh: list[list[float]] = [[] for _ in paths]
        y0: list[Any] = [None] * len(paths)
        t = float(ctx.t)
        for yr in range(horizon):
            shares = np.array(cur[LABOUR_SHARES], dtype=np.float64)
            split = np.array(cur[LAND_SPLIT], dtype=np.float64)
            for b, (j, _, move, mode, _) in enumerate(paths):
                if move is None or (mode == "once" and yr > 0):
                    continue
                at = batch.nodes[b if yr == 0 else base[j]][0]
                s, sp = apply_move(shares[at], split[at], move)
                idx = batch.nodes[b]
                shares[idx] = s
                split[idx] = sp
            cur[LABOUR_SHARES], cur[LAND_SPLIT] = shares, split
            for b, (_, _, _, _, row) in enumerate(paths):
                if row is not None:
                    sh[b].append(float(shares[batch.nodes[b][0], row]))
            cur, y = batch.step(cur, t + yr)
            if yr == 0:
                live = cur[LIVELIHOODS]
                for b, (_, _, _, mode, _) in enumerate(paths):
                    if mode != "once":
                        y0[b] = _year0(live, int(batch.nodes[b][0]))
            for b, v in enumerate(y):
                ys[b].append(v)
        for j in range(len(chunk)):
            rec: dict[str, Any] = {}
            for b, (o, key, _, mode, _) in enumerate(paths):
                if o != j:
                    continue
                if key == "out":
                    rec["out"] = {"y": ys[b], "year0": y0[b]}
                else:
                    r = rec.setdefault(key, {})
                    r[mode] = {"y": ys[b], "share": sh[b]}
                    if mode == "held":
                        r["year0"] = y0[b]
            out.append(rec)

    for i, (v, _, _, crops) in enumerate(items):
        need = 1 + 2 * len(candidate_moves(v, crops))
        if chunk and size + need > blocks:
            flush()
            chunk, size = [], 0
        chunk.append(i)
        size += need
    flush()
    return out


def judge_configs(
    system: Any,
    ctx: Any,
    asks: Sequence[tuple[int, float, float, Sequence[int]]],
    configs: Mapping[str, Config] = CONFIGS,
) -> dict[str, list[dict[str, Any]]]:
    """Every ask under every configuration: the settlement, the decision (as
    :func:`~eranshahr.systems.entry.decision`, ``G`` per the person-days moved with the
    scale) and the paths (:func:`run_paths`); the configurations with one seed rule share
    meshes."""
    from eranshahr.systems.entry import decision, representative

    ep = system.params.cropland.intensity.budget.entry
    res: dict[str, list[dict[str, Any]]] = {c: [] for c in configs}
    groups = sorted({(c.rule, c.cap) for c in configs.values()}, key=repr)
    for rule, cap in groups:
        names = [c for c, cfg in configs.items() if (cfg.rule, cfg.cap) == (rule, cap)]
        items: list[tuple[Any, Any, Any, Sequence[int]]] = []
        where: list[tuple[str, int]] = []
        for name in names:
            cfg = configs[name]
            v = view(system, cfg)
            for j, (node, farm, arable, crops) in enumerate(asks):
                rep, st = representative(v, ctx, int(node), float(farm), float(arable), z=cfg.z,
                                         pure_land=cfg.pure)  # fmt: skip
                items.append((v, rep, st, crops))
                where.append((name, j))
        done = run_paths(system, ctx, items, ep.horizon)
        for (name, _j), (v, rep, _, crops), paths in zip(where, items, done, strict=True):
            ys = {(int(k.split("|")[0]), k.split("|")[1]): r["held"]["y"]
                  for k, r in paths.items() if k != "out"}  # fmt: skip
            dec = decision(v, crops, paths["out"]["y"], ys, rep.farm if rep.scaled else None)
            res[name].append({
                "z": rep.z, "farm_rep": rep.farm, "land_km2": rep.land_km2, "seed_ha": seed_ha(rep),
                "scaled": rep.scaled, "decision": _jsonable(dec), "paths": paths,
            })  # fmt: skip
    # the order of the asks within each configuration
    return res


def _jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    return x


# -- the hooked window ------------------------------------------------------------------------


def fixed_sets(run: Path) -> dict[str, dict[tuple[float, int], dict[str, Any]]]:
    """The R2 judgements of the fixed sets: set -> (year, node) -> the saved decision."""
    d = json.loads((run / "budget_diag.json").read_text())
    out: dict[str, dict[tuple[float, int], dict[str, Any]]] = {s: {} for s in SETS}
    for x in d["decisions"]:
        for s in x["sets"]:
            out[s][float(x["t"]), int(x["node"])] = x
    return out


def install(rec: dict[str, Any], fixed: Mapping[str, Mapping[tuple[float, int], Any]],
            limit: int | None, configs: Mapping[str, Config] = CONFIGS,
            s1_checks: bool = True) -> Callable[[], None]:  # fmt: skip
    """Read-only hooks on ``ProductionSystem.run`` (the fixed nodes' livelihoods every year)
    and ``ProductionSystem._entry`` (the configurations at the fixed judgements)."""
    from eranshahr.systems.common import LABOUR_SHARES, LIVELIHOODS
    from eranshahr.systems.entry import judge, judge_batch
    from eranshahr.systems.production import ProductionSystem

    orig_run = ProductionSystem.run
    (orig_entry,) = (getattr(ProductionSystem, m) for m in ("_entry",))
    nodes = sorted({n for s in fixed.values() for (_, n) in s})
    want = {s: dict(v) for s, v in fixed.items()}
    if limit is not None:  # the smoke window: the first nodes of each set
        want = {s: dict(sorted(v.items())[:limit]) for s, v in want.items()}
    ne = sorted(want["ne"].items())
    sep = {
        "ne": {k for k, x in ne if x["crop"] is not None}
        | set([k for k, x in ne if x["crop"] is None][: SEPARATE["ne_first_out"]]),
        "roots": set(sorted(want["roots"])[: SEPARATE["roots_first"]]),
    }
    years = {round(t + d, 6) for s in want.values() for (t, _) in s for d in (0.0, 1.0)}
    rec.setdefault("frames", [])
    rec.setdefault("judged", [])
    rec["nodes"] = nodes
    depth = [0]

    def run(self: Any, ctx: Any) -> Any:
        if depth[0]:
            return orig_run(self, ctx)
        depth[0] += 1
        try:
            out = orig_run(self, ctx)
        finally:
            depth[0] -= 1
        if round(float(ctx.t), 6) not in years:
            return out
        live = getattr(out[LIVELIHOODS], "value", out[LIVELIHOODS])
        nxt = getattr(out[LABOUR_SHARES], "value", out[LABOUR_SHARES])
        nd = np.array(nodes, dtype=np.intp)
        fr: dict[str, Any] = {"t": float(ctx.t)}
        for k in ("potential", "reference", "labour", "output"):
            fr[k] = np.asarray(getattr(live, k), dtype=np.float64)[:, nd].tolist()
        fr["wage"] = np.asarray(live.wage, dtype=np.float64)[nd].tolist()
        fr["next_shares"] = np.asarray(nxt, dtype=np.float64)[nd].tolist()
        if rec["frames"] and abs(rec["frames"][-1]["t"] - fr["t"]) < 1e-9:
            rec["frames"].pop()
        rec["frames"].append(fr)
        return out

    def entry(self: Any, ctx: Any, shares: Any, next_shares: Any, full_gross: Any, farm: Any,
              arable: Any) -> Any:  # fmt: skip
        res = orig_entry(self, ctx, shares, next_shares, full_gross, farm, arable)
        t = float(ctx.t)
        asks, tags = [], []
        for s in SETS:
            keys = {n for (tt, n) in want[s] if abs(tt - t) < 1e-9}
            if not keys:
                continue
            for node in sorted(keys):
                r = self.entry_record.get(node)
                if r is None:
                    raise RuntimeError(f"fixed node {node} at {t} not judged by R2 here")
                crops = [int(k) for k in r["G"]]
                asks.append((node, float(farm[node]), float(arable[node]), crops))
                tags.append((s, node, r))
        all_judged = {(t, n) for s in SETS for (tt, n) in fixed[s] if abs(tt - t) < 1e-9}
        if limit is None:
            got = {(t, int(n)) for n in self.entry_record}
            if not all_judged <= got:
                raise RuntimeError(f"R2 judged a different set at {t}")
        if not asks:
            return res
        judged = judge_configs(self, ctx, [a for a in asks], configs)
        batched: list[Any] = [None] * len(asks)
        one = {}
        if s1_checks:
            s1 = view(self, CONFIGS["S1"])
            batched = judge_batch(s1, ctx, asks)
            for a, (s, node, _) in zip(asks, tags, strict=True):
                if (t, node) in sep[s]:
                    one[node] = judge(s1, ctx, *a)
        lf = np.asarray(ctx.values("land_fraction")) if ctx.has_layer("land_fraction") else None
        mass = np.asarray(ctx.mass, dtype=np.float64)
        for j, (a, (s, node, r)) in enumerate(zip(asks, tags, strict=True)):
            rec["judged"].append({
                "set": s, "t": t, "node": node, "farm": a[1], "arable": a[2], "crops": a[3],
                "node_km2": (1.0 if lf is None else float(lf[node])) * float(mass[node]) / 1e6,
                "R2_record": _jsonable(r), "saved": _jsonable(fixed[s][t, node]),
                "S1_batch": _jsonable(batched[j]),
                "S1_one": None if node not in one else _jsonable(one[node]),
                "configs": {c: v[j] for c, v in judged.items()},
            })  # fmt: skip
        return res

    patches = [(ProductionSystem, "run", run), (ProductionSystem, "_entry", entry)]
    originals = [(obj, name, getattr(obj, name)) for obj, name, _ in patches]
    for obj, name, fn in patches:
        setattr(obj, name, fn)

    def remove() -> None:
        for obj, name, fn in originals:
            setattr(obj, name, fn)

    return remove


def cmd_diag(args: argparse.Namespace) -> None:
    import p7_burn
    import p7_trig
    from eranshahr.data import DataPaths

    out = DataPaths.default().cache_dir("runs", args.out)
    fixed = fixed_sets(p7_trig.run_dir(FIXED_FROM))
    cfgs = {k: dataclasses.asdict(v) for k, v in CONFIGS.items()}
    rec: dict[str, Any] = {"variant": VARIANT, "fixed_from": FIXED_FROM, "limit": args.limit,
                           "configs": cfgs}  # fmt: skip
    remove = install(rec, fixed, args.limit)
    ns = argparse.Namespace(out=args.out, variant=VARIANT, seed=0, t0=args.t0, t1=args.t1,
                            snap_at=None)  # fmt: skip
    try:
        p7_burn.cmd_window(ns)
    finally:
        remove()
    (out / "scale_diag.json").write_text(json.dumps(rec, default=float) + "\n")


# -- the check and the analysis (docs/p7-scale.md §2.2, §3, §4) ------------------------------

BETAS = (1.0, 0.97, 0.95)
HORIZON = 29
TINY = 1e-9
"""A1/A2: ``|ΔQ_N| < TINY Q_out,N`` is left out of the sign comparison (listed)."""
CONTINUITY_BAND = (0.5, 2.0)
"""The p7-rep §3.2 band of ``ρ`` (reference)."""
DELTA = 0.01


def q_value(y: Sequence[float], beta: float) -> float:
    ys = np.asarray(y[:HORIZON], dtype=np.float64)
    return float((ys * beta ** np.arange(len(ys))).sum())


def _mp(y0: Mapping[str, Any], alpha: np.ndarray, k: int) -> float | None:
    lab, out = float(y0["labour"][k]), float(y0["output"][k])
    return (1.0 - float(alpha[k])) * out / lab if lab > 0 else None


def _alpha() -> np.ndarray:
    import p7_ret
    from eranshahr.systems import ProductionSystem
    from eranshahr.systems.clearing import BudgetParams

    prod = ProductionSystem(p7_ret.production_params(BudgetParams(land_share=p7_ret.LAND_SHARE)))
    return np.asarray(prod.alpha, dtype=np.float64)


def candidate_values(c: Mapping[str, Any], alpha: np.ndarray) -> dict[str, Any]:
    """Per candidate of one configuration: ``ΔQ`` by β (held and once), year 0's crop MP and
    ``w̄``, the share ten years on (once)."""
    out: dict[str, Any] = {}
    y_out = c["paths"]["out"]["y"]
    for key, r in c["paths"].items():
        if key == "out":
            continue
        k = int(key.split("|")[0])
        out[key] = {
            "dq_held": {b: q_value(r["held"]["y"], b) - q_value(y_out, b) for b in BETAS},
            "dq_once": {b: q_value(r["once"]["y"], b) - q_value(y_out, b) for b in BETAS},
            "q_out": q_value(y_out, 1.0),
            "mp": _mp(r["year0"], alpha, k),
            "wage": float(r["year0"]["wage"]),
            "share10_once": r["once"]["share"][10] if len(r["once"]["share"]) > 10 else None,
        }
    return out


def scale_law(rows: list[dict[str, Any]], rep: str, node: str, alpha: np.ndarray) -> dict[str, Any]:
    """A1/A2: the settlement ``rep`` against the node ``node`` (``ΔQ_N = z ΔQ_R``, ``MP``)."""
    n_cmp = n_opp = n_tiny = 0
    e_q: list[float] = []
    e_mp: list[float] = []
    opp: list[dict[str, Any]] = []
    verdict_same = verdict_n = 0
    for x in rows:
        cr, cn = x["configs"][rep], x["configs"][node]
        vr, vn = candidate_values(cr, alpha), candidate_values(cn, alpha)
        z = float(cr["z"])
        for key in vr:
            for mode in ("dq_held", "dq_once"):
                for b in BETAS:
                    dn, dr = vn[key][mode][b], vr[key][mode][b]
                    if abs(dn) < TINY * abs(vn[key]["q_out"]):
                        n_tiny += 1
                        continue
                    n_cmp += 1
                    e_q.append(abs(dn - z * dr) / abs(dn))
                    if np.sign(dn) != np.sign(dr):
                        n_opp += 1
                        opp.append({"set": x["set"], "node": x["node"], "t": x["t"],
                                    "key": key, "mode": mode, "beta": b, "dq_node": dn,
                                    "z_dq_rep": z * dr})  # fmt: skip
            a, b_ = vr[key]["mp"], vn[key]["mp"]
            if a is not None and b_ is not None and b_ != 0:
                e_mp.append(abs(a / b_ - 1.0))
        verdict_n += 1
        verdict_same += cr["decision"]["crop"] == cn["decision"]["crop"]
    return {
        "compared": n_cmp, "opposite": n_opp, "tiny": n_tiny, "opposite_rows": opp[:50],
        "e_q_max": max(e_q) if e_q else None, "e_q_median": float(np.median(e_q)) if e_q else None,
        "e_mp_max": max(e_mp) if e_mp else None,
        "e_mp_median": float(np.median(e_mp)) if e_mp else None,
        "decision_same": verdict_same, "decisions": verdict_n,
    }  # fmt: skip


def counts(rows: list[dict[str, Any]], cfg: str, m: float = 100.0) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for part, sel in (("all", lambda x: True), ("farm<m", lambda x: x["farm"] < m),
                      ("farm>=m", lambda x: x["farm"] >= m)):  # fmt: skip
        rs = [x for x in rows if sel(x)]
        dec = [x["configs"][cfg]["decision"] for x in rs]
        best = []
        for d in dec:
            k = d["ratio"]
            g = [d["G"][kk][k[kk]]["1.0"] for kk in d["G"]]
            best.append(max(g) if g else None)
        verdicts = [
            "entry" if d["crop"] is not None
            else ("undecided" if "undecided" in d["verdict"].values() else "no entry")
            for d in dec
        ]  # fmt: skip
        out[part] = {
            "n": len(rs), "entry": verdicts.count("entry"), "no_entry": verdicts.count("no entry"),
            "undecided": verdicts.count("undecided"),
            "G_best_q10_50_90": (np.percentile([g for g in best if g is not None], [10, 50, 90])
                                 .tolist() if any(g is not None for g in best) else None),
            "entered": sorted(int(x["node"]) for x, d in zip(rs, dec, strict=True)
                              if d["crop"] is not None),
        }  # fmt: skip
    return out


def forced(rows: list[dict[str, Any]], cfg: str, alpha: np.ndarray) -> dict[str, Any]:
    """The forced trial (year 0 only) of each node's best candidate (β = 1 held ``G`` of the
    configuration): the share ten years on against ``1/m``, by the judgement's verdict."""
    out: dict[str, Any] = {"entered": [], "not": []}
    for x in rows:
        c = x["configs"][cfg]
        d = c["decision"]
        best = max(((d["G"][k][d["ratio"][k]]["1.0"], f"{k}|{d['ratio'][k]}") for k in d["G"]),
                   default=None)  # fmt: skip
        if best is None:
            continue
        r = c["paths"][best[1]]
        s10 = r["once"]["share"][10] if len(r["once"]["share"]) > 10 else None
        dq = q_value(r["once"]["y"], 1.0) - q_value(c["paths"]["out"]["y"], 1.0)
        out["entered" if d["crop"] is not None else "not"].append(
            {"node": x["node"], "key": best[1], "share10": s10, "dq_once": dq,
             "G_held": best[0]})  # fmt: skip
    for k in ("entered", "not"):
        v = [r["share10"] for r in out[k] if r["share10"] is not None]
        out[f"{k}_n"] = len(out[k])
        out[f"{k}_above_1m"] = int(sum(s > DELTA for s in v))
        out[f"{k}_share10_median"] = float(np.median(v)) if v else None
        dqs = [r["dq_once"] for r in out[k]]
        out[f"{k}_dq_once_positive"] = int(sum(d > 0 for d in dqs))
        del out[k]
    return out


def _g_equal(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
    return json.dumps(a["G"], sort_keys=True) == json.dumps(b["G"], sort_keys=True) and (
        a["crop"] == b["crop"]
    )


def continuity(rows: list[dict[str, Any]], frames: list[dict[str, Any]], nodes: list[int],
               alpha: np.ndarray, cfg: str) -> list[dict[str, Any]]:  # fmt: skip
    """p7-rep §3.2's ``ρ`` for the R2-entered ``ne`` nodes: the configuration's year-0 crop
    ``MP/w̄`` (held, the R2 entry's candidate) over the node's year after the entry."""
    by_t = {round(f["t"], 6): f for f in frames}
    out = []
    for x in rows:
        r2 = x["R2_record"]
        if x["set"] != "ne" or r2["crop"] is None:
            continue
        k = int(r2["crop"])
        ratio = r2["ratio"][str(k)]
        c = x["configs"][cfg]["paths"][f"{k}|{ratio}"]
        mp_r = _mp(c["year0"], alpha, k)
        w_r = float(c["year0"]["wage"])
        f = by_t.get(round(x["t"] + 1.0, 6))
        j = nodes.index(int(x["node"]))
        if f is None or mp_r is None:
            continue
        lab = float(f["labour"][k][j])
        mp_n = (1.0 - alpha[k]) * float(f["output"][k][j]) / lab if lab > 0 else None
        w_n = float(f["wage"][j])
        rho = (mp_r / w_r) / (mp_n / w_n) if mp_n and w_n and w_r else None
        lo, hi = CONTINUITY_BAND
        out.append({"node": x["node"], "rho": rho, "mp_rep": mp_r, "mp_node": mp_n,
                    "in_band": rho is not None and lo <= rho <= hi})  # fmt: skip
    return out


def boundary(rows: list[dict[str, Any]], frames: list[dict[str, Any]], nodes: list[int],
             names: list[str]) -> dict[str, Any]:  # fmt: skip
    """The node's own year (the global mesh: its real upstream, sea and neighbouring pasture)
    against N1's year 0 staying out (the settlement mesh with the node's values): ``Λ`` and
    ``H°`` by livelihood, the ratio's median and range over the nodes that have both."""
    by_t = {round(f["t"], 6): f for f in frames}
    ratios: dict[str, dict[str, list[float]]] = {}
    for x in rows:
        f = by_t.get(round(x["t"], 6))
        if f is None:
            continue
        j = nodes.index(int(x["node"]))
        y0 = x["configs"]["N1"]["paths"]["out"]["year0"]
        for key in ("potential", "reference"):
            for i, nm in enumerate(names):
                a, b = float(f[key][i][j]), float(y0[key][i])
                if a > 0 or b > 0:
                    ratios.setdefault(nm, {}).setdefault(key, []).append(
                        b / a if a > 0 else math.inf
                    )
    out: dict[str, Any] = {}
    for nm, d in ratios.items():
        out[nm] = {k: {"n": len(v), "median": float(np.median(v)), "min": float(np.min(v)),
                       "max": float(np.max(v))} for k, v in d.items()}  # fmt: skip
    return out


def load(run: Path) -> dict[str, Any]:
    out: dict[str, Any] = json.loads((run / "scale_diag.json").read_text())
    return out


def cmd_check(args: argparse.Namespace) -> None:
    """Every value the analysis reads is recorded and finite (docs/p7-scale.md §4)."""
    import p7_trig

    rec = load(p7_trig.run_dir(args.run))
    bad: list[str] = []
    if not rec["judged"]:
        bad.append("no judged node")
    alpha = _alpha()
    for x in rec["judged"]:
        for c in CONFIGS:
            cfg = x["configs"].get(c)
            if cfg is None:
                bad.append(f"{x['node']}: no {c}")
                continue
            for k in ("z", "farm_rep", "land_km2", "seed_ha"):
                if not math.isfinite(float(cfg[k])):
                    bad.append(f"{x['node']} {c} {k}")
            vals = candidate_values(cfg, alpha)
            if not vals:
                bad.append(f"{x['node']} {c}: no candidate")
            for key, v in vals.items():
                for mode in ("dq_held", "dq_once"):
                    if not all(math.isfinite(d) for d in v[mode].values()):
                        bad.append(f"{x['node']} {c} {key} {mode}")
                if v["share10_once"] is None:
                    bad.append(f"{x['node']} {c} {key} share10")
            if len(cfg["paths"]["out"]["y"]) != HORIZON:
                bad.append(f"{x['node']} {c} horizon")
        if x["S1_batch"] is None:
            bad.append(f"{x['node']} S1_batch")
    if not rec["frames"]:
        bad.append("no frames")
    print(f"judged {len(rec['judged'])}, frames {len(rec['frames'])}, problems {len(bad)}")
    for b in bad[:40]:
        print(" ", b)
    sys.exit(1 if bad else 0)


def cmd_analyze(args: argparse.Namespace) -> None:
    import p7_ret
    import p7_trig

    out = Path(args.out)
    if out.exists():
        raise FileExistsError(out)
    rec = load(p7_trig.run_dir(args.run))
    alpha = _alpha()
    names = list(p7_ret.NAMES)
    rows = rec["judged"]
    res: dict[str, Any] = {"n": len(rows)}
    # I1: the hooks' R2 against the window's own judgement and the saved R2 window
    res["I1"] = {
        "same_as_record": sum(
            _g_equal(x["configs"]["R2"]["decision"], x["R2_record"]) for x in rows
        ),
        "record_same_as_saved": sum(
            json.dumps(x["R2_record"]["G"], sort_keys=True) == json.dumps(
                {k: {r: {b: g for b, g in v.items()} for r, v in per.items()}
                 for k, per in x["saved"]["G"].items()}, sort_keys=True)
            for x in rows),
        "n": len(rows),
    }  # fmt: skip
    one = [x for x in rows if x["S1_one"] is not None]
    res["I2"] = {
        "batch_vs_one": sum(_g_equal(x["S1_batch"], x["S1_one"]) for x in one), "n_one": len(one),
        "hook_vs_batch": sum(_g_equal(x["configs"]["S1"]["decision"], x["S1_batch"]) for x in rows),
        "n": len(rows),
    }  # fmt: skip
    for s in SETS:
        rs = [x for x in rows if x["set"] == s]
        res[s] = {
            "A1_S1_vs_N1": scale_law(rs, "S1", "N1", alpha),
            "A2_S2_vs_N2": scale_law(rs, "S2", "N2", alpha),
            "ref_R2_vs_N1": scale_law(rs, "R2", "N1", alpha),
            "ref_R2p_vs_N1": scale_law(rs, "R2p", "N1", alpha),
            "counts": {c: counts(rs, c) for c in CONFIGS},
            "forced": {c: forced(rs, c, alpha) for c in ("R2", "S1", "S2", "N1", "N2")},
            "changed": {
                f"{a}->{b}": sorted(
                    (int(x["node"]), x["configs"][a]["decision"]["crop"],
                     x["configs"][b]["decision"]["crop"])
                    for x in rs if x["configs"][a]["decision"]["crop"]
                    != x["configs"][b]["decision"]["crop"])
                for a, b in (("R2", "R2p"), ("R2p", "S1"), ("R2", "S1"), ("S1", "S2"), ("R2", "S2"))
            },
            "boundary_node_vs_N1": boundary(rs, rec["frames"], rec["nodes"], names),
            "z": {"q10_50_90": np.percentile([x["configs"]["S1"]["z"] for x in rs],
                                             [10, 50, 90]).tolist()},
        }  # fmt: skip
    ne = [x for x in rows if x["set"] == "ne"]
    res["continuity"] = {c: continuity(ne, rec["frames"], rec["nodes"], alpha, c)
                         for c in ("R2", "S1", "S2")}  # fmt: skip
    out.write_text(json.dumps(_jsonable(res), indent=1, default=float) + "\n")
    print(json.dumps({k: res[k] for k in ("n", "I1", "I2")}, default=float))
    for s in SETS:
        print(s, {k: (v["opposite"], v["compared"], v["e_q_max"], v["e_mp_max"])
                  for k, v in res[s].items() if k.startswith(("A", "ref"))})  # fmt: skip
        print(s, {c: (v["all"]["entry"], v["all"]["no_entry"], v["all"]["undecided"])
                  for c, v in res[s]["counts"].items()})  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("diag")
    d.add_argument("out")
    d.add_argument("--t0", type=float, default=-7200.0)
    d.add_argument("--t1", type=float, default=-6900.0)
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
