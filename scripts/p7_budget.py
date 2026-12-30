"""p7-budget (``docs/p7-budget.md``): the budget alone vs the budget with the entry, and
where the entry run's population goes. Diagnostics: no new pass/fail criterion, nothing
tuned, no new behaviour in ``src/`` unless stated in the document (as an option, off).

    uv run python scripts/p7_budget.py saved <out.json> --entry <run> --ref <run> [--budget <run>]
    uv run python scripts/p7_budget.py diag-window <out> [--variant acct-h-entry-batch]
        [--t0 -7200 --t1 -6900]
    uv run python scripts/p7_budget.py diag-analyze <out.json> <diag run>

**saved**: what the saved outputs of the runs say (``docs/p7-budget.md`` §1, §4): the crop
share of the nodes after they first farm (``trace.npz``, every 25 years), the crop knowledge
by crop over time (``run/crop_knowledge.parquet``), the labour of the crop centres' nodes
(``run/snapshots.npz``) and the world population split by node class (farming in both runs,
in one only, in neither).

**diag-window**: ``p7_burn.py window`` of the variant with read-only hooks on the production
system (``docs/p7-budget.md`` §3): every year it copies, for a fixed node set, the year's
livelihoods (``Λ``, ``H°``, ``H``, ``Y``, the wage), the realised and next labour shares, the
land split, the budget ledger, the crops' system and cropped land and the entry decisions.
Writes ``budget_diag.npz`` and ``budget_diag.json`` next to the run. The hooks only copy:
the run is checked against the saved run of the same variant (bit-identical files).
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402

# -- the pre-registration (docs/p7-budget.md §2; bands unchanged, read as references) ------


def _budget_bands() -> dict[str, tuple[str, str, float, float]]:
    import p7_trig

    bands = p7_trig.band_table()
    out = {k: ("modal-budget", path, lo, hi) for k, (path, lo, hi) in bands.items()}
    # docs/p7-budget.md §6 (registered after §2): the same bands on the open-land entry run
    out.update({f"{k}@open": ("modal-open", path, lo, hi) for k, (path, lo, hi) in bands.items()})
    return out


PREREG: dict[str, tuple[str, str, float, float]] = _budget_bands()
"""``docs/p7-budget.md`` §2 and §6: the existing bands ``p7_trig.band_table`` (unchanged) on
the budget-only run ``p7budget-modal-budget`` and (``@open``) on the open-land entry run
``p7budget-modal-open``, read as references (no new criteria)."""
PRECHECK_VARIANTS: dict[str, str] = {
    "modal-budget": "acct-h-budget",
    "modal-open": "acct-h-entry-batch-open",
}
PRECHECK_NONE_OK: tuple[str, ...] = ("/takeoff",)
"""A Near-East take-off that never happens is a value here."""


def run_metrics(run: Path, g: dict[str, Any] | None = None) -> dict[str, Any]:
    """p7_swida's record of one run (the paths of :data:`PREREG`)."""
    import p7_swida

    out: dict[str, Any] = p7_swida.run_metrics(run, g)
    return out


def precheck_variant(suffix: str) -> str:
    return PRECHECK_VARIANTS[suffix]


# -- saved outputs (docs/p7-budget.md §1, §4) ------------------------------------------------

LAGS = (0, 1, 2, 4, 8, 20)
"""Trace steps (25 years each) after a node first farms."""
KNOW_YEARS = (-7000.0, -6500.0, -6000.0, -5000.0, -4000.0, -3000.0, -2000.0, -1000.0, 0.0)
SNAP_YEARS = (-6700.0, -5200.0, -2200.0, -200.0)
CLASS_YEARS = (-6000.0, -4000.0, -2200.0, 0.0)
CENTRE_CROPS = ("winter_cereals", "rice", "millet", "roots", "potato", "maize")
FARMING = 0.01
"""A node "farms" in the node classes when its crop share is at least this."""


def run_dir(name: str) -> Path:
    import p7_trig

    return p7_trig.run_dir(name)


def _trace(run: Path) -> dict[str, np.ndarray]:
    z = np.load(run / "trace.npz")
    return {k: np.asarray(z[k]) for k in ("t", "crop_share", "population")}


def after_first(run: Path) -> dict[str, Any]:
    """The crop share of the nodes ``LAGS`` trace steps after the step they first have a
    crop share > 0."""
    tr = _trace(run)
    cs = tr["crop_share"]
    ever = (cs > 0).any(axis=0)
    first = np.where(ever, (cs > 0).argmax(axis=0), -1)
    nodes = np.flatnonzero(ever)
    out: dict[str, Any] = {"nodes_ever": int(ever.sum())}
    for lag in LAGS:
        idx = first[nodes] + lag
        ok = idx < len(tr["t"])
        v = cs[idx[ok], nodes[ok]]
        out[f"{25 * lag}"] = {
            "n": int(ok.sum()),
            "q10_50_90": [float(x) for x in np.percentile(v, [10, 50, 90])] if v.size else None,
            "share_ge_0.1": float(np.mean(v >= 0.1)) if v.size else None,
            "share_zero": float(np.mean(v == 0)) if v.size else None,
        }
    return out


def knowledge_counts(run: Path) -> dict[str, list[int]]:
    """Nodes knowing each crop key at :data:`KNOW_YEARS` (the last record at or before)."""
    import pyarrow.parquet as pq

    t = pq.read_table(run / "run" / "crop_knowledge.parquet").to_pydict()
    rows: dict[str, list[tuple[float, float]]] = collections.defaultdict(list)
    for tt, c, k in zip(t["t"], t["crop"], t["known"], strict=True):
        rows[str(c)].append((float(tt), float(k)))
    out: dict[str, list[int]] = {}
    for c, r in sorted(rows.items()):
        r.sort()
        vals = []
        for y in KNOW_YEARS:
            v = [k for tt, k in r if tt <= y]
            vals.append(int(v[-1]) if v else 0)
        out[c] = vals
    return out


def centre_labour(run: Path, nodes: np.ndarray) -> dict[str, Any]:
    """The farm persons by livelihood (top five) and the nodes with a crop share >= 0.1 of
    a node set at :data:`SNAP_YEARS` (``labour_shares`` x 0.9 x population)."""
    from eranshahr.systems.livelihoods_world import WORLD_LIVELIHOODS

    names = [lv.name for lv in WORLD_LIVELIHOODS]
    crop = np.array([lv.labour_days is not None for lv in WORLD_LIVELIHOODS])
    z = np.load(run / "run" / "snapshots.npz")
    out: dict[str, Any] = {}
    for y in SNAP_YEARS:
        k = f"{y:.1f}"
        sh = np.asarray(z[f"labour_shares@{k}"], dtype=np.float64)[nodes]
        pop = np.asarray(z[f"population@{k}"], dtype=np.float64)[nodes]
        per = (sh * (0.9 * pop)[:, None]).sum(axis=0)
        out[f"{y:g}"] = {
            "population": float(pop.sum()),
            "persons": {names[i]: float(per[i]) for i in range(len(names)) if per[i] > 0},
            "crop_persons": float(per[crop].sum()),
            "nodes_crop_ge_0.1": int((sh[:, crop].sum(axis=1) >= 0.1).sum()),
        }
    return out


def centre_trace(run: Path, nodes: np.ndarray) -> dict[str, Any]:
    """A node set's crop share over time (``trace.npz``): nodes with a share > 0 and the
    largest share."""
    tr = _trace(run)
    out: dict[str, Any] = {}
    for y in (-7175.0, -7000.0, -6900.0, -6800.0, -6500.0, -6000.0, -5000.0, -3000.0,
              -1000.0, 0.0):  # fmt: skip
        i = int(np.searchsorted(tr["t"], y))
        cs = tr["crop_share"][i, nodes]
        out[f"{y:g}"] = {"farming": int((cs > 0).sum()), "max": float(cs.max())}
    return out


def node_classes(ref: Path, run: Path) -> dict[str, Any]:
    """World population at :data:`CLASS_YEARS` by node class: farming (crop share >=
    :data:`FARMING`) in both runs, in ``ref`` only, in ``run`` only, in neither."""
    a, b = _trace(ref), _trace(run)
    out: dict[str, Any] = {}
    for y in CLASS_YEARS:
        i = int(np.searchsorted(a["t"], y))
        j = int(np.searchsorted(b["t"], y))
        fa, fb = a["crop_share"][i] >= FARMING, b["crop_share"][j] >= FARMING
        pa, pb = a["population"][i], b["population"][j]
        row: dict[str, Any] = {}
        for name, sel in (("both", fa & fb), ("ref_only", fa & ~fb), ("run_only", ~fa & fb),
                          ("neither", ~fa & ~fb)):  # fmt: skip
            row[name] = {"nodes": int(sel.sum()), "ref_pop": float(pa[sel].sum()),
                         "run_pop": float(pb[sel].sum()),
                         "ref_crop_persons": float((0.9 * pa * a["crop_share"][i])[sel].sum()),
                         "run_crop_persons":
                             float((0.9 * pb * b["crop_share"][j])[sel].sum())}  # fmt: skip
        row["total"] = {"ref_pop": float(pa.sum()), "run_pop": float(pb.sum())}
        out[f"{y:g}"] = row
    return out


def centre_nodes(run: Path, key: str) -> np.ndarray:
    """The nodes that know ``key`` at the end of ``run``."""
    z = np.load(run / "final_knowledge.npz")
    keys = [str(k) for k in z["crop_keys"]]
    return np.flatnonzero(np.asarray(z["crop_known"], dtype=bool)[:, keys.index(key)])


def cmd_saved(args: argparse.Namespace) -> None:
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(out)
    runs = {"entry": run_dir(args.entry), "ref": run_dir(args.ref)}
    if args.budget:
        runs["budget"] = run_dir(args.budget)
    res: dict[str, Any] = {"runs": {k: str(v) for k, v in runs.items()}}
    res["after_first"] = {k: after_first(v) for k, v in runs.items()}
    res["knowledge"] = {k: knowledge_counts(v) for k, v in runs.items()}
    centres: dict[str, Any] = {}
    for key in CENTRE_CROPS:  # the node sets from the entry run (its centres mostly)
        nodes = centre_nodes(runs["entry"], key)
        centres[key] = {"nodes": len(nodes),
                        "labour": {k: centre_labour(v, nodes) for k, v in runs.items()},
                        "trace": {k: centre_trace(v, nodes) for k, v in runs.items()}}  # fmt: skip
    res["centres"] = centres
    res["classes"] = {k: node_classes(runs["ref"], v) for k, v in runs.items() if k != "ref"}
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({"after_first": res["after_first"], "knowledge": res["knowledge"]},
                     indent=1))  # fmt: skip


# -- the diagnostic window (docs/p7-budget.md §3; fixed before the run) -----------------------

DIAG_UNTIL = -6900.0
"""The node sets are taken from the saved entry run: the nodes knowing a key by this year."""
DIAG_KEYS = ("winter_cereals", "roots")
"""``ne``: the winter cereals' nodes (the Near-East centre); ``roots``: the roots' nodes."""
CF_NODES = 6
"""Per node set, the first nodes entered in the window that also get the counterfactual
paths of the representative settlement (out, entry held, entry then the replicator)."""


def diag_nodes(entry_run: Path, until: float = DIAG_UNTIL) -> dict[str, np.ndarray]:
    """The node sets (:data:`DIAG_KEYS`): the nodes whose knowledge of the key arrived at or
    before ``until`` in ``entry_run`` (``final_knowledge.npz``; knowledge is not lost there)."""
    z = np.load(entry_run / "final_knowledge.npz")
    keys = [str(k) for k in z["crop_keys"]]
    since = np.asarray(z["crop_since"], dtype=np.float64)
    out = {}
    for name, key in zip(("ne", "roots"), DIAG_KEYS, strict=True):
        s = since[:, keys.index(key)]
        out[name] = np.flatnonzero(np.isfinite(s) & (s <= until))
    return out


class DiagRecorder:
    """The read-only hooks of :func:`install_diag_hooks` and what they copied."""

    def __init__(self, nodes: dict[str, np.ndarray]) -> None:
        self.nodes = nodes
        self.all = np.unique(np.concatenate(list(nodes.values())))
        self.frames: list[dict[str, Any]] = []
        self.decisions: list[dict[str, Any]] = []
        self.herd_decisions: list[dict[str, Any]] = []  # docs/p7-rep.md R3
        self.cf: list[dict[str, Any]] = []
        self.cf_done: dict[str, int] = {k: 0 for k in nodes}
        self.alpha: np.ndarray | None = None
        self.names: list[str] = []
        self.depth = 0


def _copy(x: Any, nd: np.ndarray, axis: int) -> np.ndarray:
    a = np.asarray(getattr(x, "value", x), dtype=np.float64)
    return np.array(np.take(a, nd, axis=axis), dtype=np.float64, copy=True)


def counterfactual(system: Any, ctx: Any, node: int, farm: float, arable: float,
                   res: dict[str, Any]) -> dict[str, Any]:  # fmt: skip
    """The representative settlement of ``node`` (as the judgement) over ``T`` years: the
    outputs and crop shares of staying out, of the entry held (the judgement's path) and of
    the entry in year 0 followed by the model's labour transition (what the global node
    does after the commit: the share is not held)."""
    from eranshahr.engine.system import param
    from eranshahr.systems.clearing import LAND_SPLIT
    from eranshahr.systems.common import LABOUR_SHARES, LIVELIHOODS
    from eranshahr.systems.entry import moved_allocation, representative

    ep = system.params.cropland.intensity.budget.entry
    m = float(system.params.cropland.intensity.infield.settlement)
    work = float(param(system.params.work_days))
    crop_row = np.array([lv.labour_days is not None for lv in system.table])
    k = int(res["crop"])
    move = (crop_row, k, tuple(res["q"]), 1.0 / m)
    t = float(ctx.t)
    rep, st = representative(system, ctx, node, farm, arable)
    y_out, plan = rep.path(st, t, ep.horizon)
    y_held, al_held = rep.path(st, t, ep.horizon, plan, move)
    s0, sp0 = moved_allocation(np.asarray(st[LABOUR_SHARES])[0], np.asarray(st[LAND_SPLIT])[0],
                               *move)  # fmt: skip
    cur = dict(st)
    cur[LABOUR_SHARES] = np.tile(s0, (rep.n, 1))
    cur[LAND_SPLIT] = np.tile(sp0, (rep.n, 1))
    y_rep, al_rep = rep.path(cur, t, ep.horizon)
    unit = work  # Δ = δ m persons x D days = one person's year (as the judgement)
    # T5 (added after the smoke window, docs/p7-budget.md §3.2): the settlement's year 0 of
    # the path with the entry (marginal products, wage) and its land against the node's
    new, _ = rep.step(cur, t)
    live = new[LIVELIHOODS]
    lab = np.asarray(live.labour, dtype=np.float64)[:, 0]
    yy = np.asarray(live.output, dtype=np.float64)[:, 0]
    a_k = np.asarray(live.alpha, dtype=np.float64)
    mp = np.where(lab > 0, (1.0 - a_k) * yy / np.where(lab > 0, lab, 1.0), np.nan)
    lf = float(ctx.values("land_fraction")[node]) if ctx.has_layer("land_fraction") else 1.0
    node_km2 = lf * float(np.asarray(ctx.mass)[node]) / 1e6
    # docs/p7-rep.md: the settlement's own land (R2: the node's per settlement)
    settle_km2 = rep.land_km2
    names = [lv.name for lv in system.table]

    def g(y: list[float]) -> float:
        return float((np.sum(y) - np.sum(y_out)) / unit)

    return {
        "node": node, "t": t, "crop": k, "q": list(res["q"]),
        "y_out": list(map(float, y_out)), "y_held": list(map(float, y_held)),
        "y_rep": list(map(float, y_rep)),
        "share_held": [float(a[0][k]) for a in al_held],
        "share_rep": [float(a[0][k]) for a in al_rep],
        "G_held": g(y_held), "G_rep": g(y_rep),
        "rep_year0": {"wage": float(np.asarray(live.wage)[0]),
                      "mp": {names[i]: (None if np.isnan(mp[i]) else float(mp[i]))
                             for i in range(len(names))},
                      "labour": {names[i]: float(lab[i]) for i in range(len(names))}},
        "farm": farm, "node_km2": node_km2, "settlement_km2": settle_km2,
    }  # fmt: skip


def install_diag_hooks(rec: DiagRecorder) -> Callable[[], None]:
    """Wrap ``ProductionSystem.run`` and ``ProductionSystem._entry`` so that every year the
    node sets' arrays are copied into ``rec`` (the originals are called with the same
    arguments and their results returned unchanged). Returns the function that removes the
    hooks."""
    from eranshahr.systems.clearing import BUDGET_LEDGER, LAND_SPLIT
    from eranshahr.systems.common import LABOUR_SHARES, LIVELIHOODS, POPULATION
    from eranshahr.systems.fallow import CROPPED, FALLOW, VEGETATION
    from eranshahr.systems.production import ProductionSystem

    orig_run = ProductionSystem.run
    # the private method by name (scripts use only the public API: tests/examples)
    (orig_entry,) = (getattr(ProductionSystem, m) for m in ("_entry",))
    nd = rec.all

    def run(self: Any, ctx: Any) -> Any:
        if rec.depth:  # a settlement of the judgement inside the world's year: not recorded
            return orig_run(self, ctx)
        rec.depth += 1
        try:
            return record(self, ctx)
        finally:
            rec.depth -= 1

    def record(self: Any, ctx: Any) -> Any:
        t = float(ctx.t)
        fr: dict[str, Any] = {"t": t}
        if LABOUR_SHARES in ctx.state:
            fr["shares_in"] = _copy(ctx.state[LABOUR_SHARES], nd, 0)
        if LAND_SPLIT in ctx.state:
            fr["split_in"] = _copy(ctx.state[LAND_SPLIT], nd, 0)
        fr["population"] = _copy(ctx.state[POPULATION], nd, 0)
        out = orig_run(self, ctx)
        live = out[LIVELIHOODS]
        if rec.alpha is None:
            rec.alpha = np.array(live.alpha, dtype=np.float64)
            rec.names = [lv.name for lv in self.table]
        for key in ("potential", "reference", "labour", "output"):
            fr[key] = _copy(getattr(live, key), nd, 1)
        fr["wage"] = _copy(live.wage, nd, 0)
        fr["next_shares"] = _copy(out[LABOUR_SHARES], nd, 0)
        for key in (LAND_SPLIT, BUDGET_LEDGER, CROPPED, FALLOW, VEGETATION):
            if key in out:
                fr[key] = _copy(out[key], nd, 0)
        if rec.frames and abs(rec.frames[-1]["t"] - t) < 1e-9:
            rec.frames.pop()  # a second call at the same time (the start): keep the last
        rec.frames.append(fr)
        return out

    def entry(self: Any, ctx: Any, shares: Any, next_shares: Any, full_gross: Any, farm: Any,
              arable: Any) -> Any:  # fmt: skip
        res = orig_entry(self, ctx, shares, next_shares, full_gross, farm, arable)
        t = float(ctx.t)
        sets = {k: set(int(x) for x in v) for k, v in rec.nodes.items()}
        for node, r in sorted(self.entry_record.items()):
            which = [k for k, v in sets.items() if node in v]
            if not which:
                continue
            rec.decisions.append({
                "t": t, "node": int(node), "sets": which,
                "crop": None if r["crop"] is None else int(r["crop"]),
                "q": None if r["q"] is None else list(r["q"]),
                "verdict": {str(k): v for k, v in r["verdict"].items()},
                "G": {str(k): {ra: {str(b): float(g) for b, g in gg.items()}
                               for ra, gg in per.items()} for k, per in r["G"].items()},
            })  # fmt: skip
            if r["crop"] is None:
                continue
            for k in which:
                if rec.cf_done[k] < CF_NODES:
                    rec.cf_done[k] += 1
                    cf = counterfactual(self, ctx, int(node), float(farm[node]),
                                        float(arable[node]), r)  # fmt: skip
                    rec.cf.append({"set": k, **cf})
                    break
        for node, r in sorted(getattr(self, "entry_herd_record", {}).items()):  # R3
            which = [k for k, v in sets.items() if node in v]
            if which:
                rec.herd_decisions.append({
                    "t": t, "node": int(node), "sets": which,
                    "row": None if r["crop"] is None else int(r["crop"]),
                    "G": {str(k): {str(b): float(g) for b, g in per["herd"].items()}
                          for k, per in r["G"].items()},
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


def cmd_diag_window(args: argparse.Namespace) -> None:
    import p7_burn
    from eranshahr.data import DataPaths

    out = DataPaths.default().cache_dir("runs", args.out)
    nodes = diag_nodes(run_dir(args.nodes_from))
    rec = DiagRecorder(nodes)
    remove = install_diag_hooks(rec)
    try:
        p7_burn.cmd_window(args)
    finally:
        remove()
    arrays: dict[str, Any] = {"nodes": rec.all, **{f"set/{k}": v for k, v in nodes.items()}}
    if rec.alpha is not None:
        arrays["alpha"] = rec.alpha
    names = sorted({k for f in rec.frames for k in f})
    for name in names:
        vals = [f.get(name) for f in rec.frames]
        if any(v is None for v in vals):
            vals = [np.full_like(next(x for x in vals if x is not None), np.nan) if v is None
                    else v for v in vals]  # fmt: skip
        arrays[f"f/{name}"] = np.stack([np.asarray(v) for v in vals])
    np.savez_compressed(out / "budget_diag.npz", **arrays)
    (out / "budget_diag.json").write_text(json.dumps({
        "names": rec.names, "sets": {k: len(v) for k, v in nodes.items()},
        "nodes_from": args.nodes_from, "frames": len(rec.frames),
        "decisions": rec.decisions, "counterfactual": rec.cf,
        "herd_decisions": rec.herd_decisions,
    }, indent=1) + "\n")  # fmt: skip


# -- the tests (docs/p7-budget.md §3.2; fixed before the run) --------------------------------

MP_YEARS = (1, 10)
"""T1/T2: the years after the commit (the first year with the crop's days is 1)."""
DAY_YEARS = (1, 25)
"""T4: the years of the person-day split."""
LATE_YEARS = (100, 150)
"""T5: the later years after the commit (added after the smoke window)."""
DAY_COLUMNS = ("clear_spent", "clear_idle", "maint", "cult", "cult_idle")
"""T4: the ledger's columns of the crop enterprise's days."""
CF_NEED = 4
"""T3: of the :data:`CF_NODES` counterfactual nodes of a set, at least this many."""


def _median(v: list[float]) -> float | None:
    return float(np.median(v)) if v else None


def diag_tests(z: Any, info: dict[str, Any]) -> dict[str, Any]:
    """T1-T4 of ``docs/p7-budget.md`` §3.2 from ``budget_diag.npz`` (``z``) and
    ``budget_diag.json`` (``info``)."""
    from eranshahr.engine.system import param
    from eranshahr.systems.clearing import LEDGER_COLUMNS
    from eranshahr.systems.livelihoods_world import WORLD_LIVELIHOODS
    from eranshahr.systems.production import ProductionParams

    work = float(param(ProductionParams().work_days))
    alpha = np.asarray(z["alpha"], dtype=np.float64)
    names = info["names"]
    crop_row = np.array([lv.labour_days is not None for lv in WORLD_LIVELIHOODS])
    nodes = np.asarray(z["nodes"])
    t = np.asarray(z["f/t"], dtype=np.float64)
    col = {c: i for i, c in enumerate(LEDGER_COLUMNS)}
    m = 100.0  # IntensityParams.infield.settlement of the P7 runs (1/m the entry's share)
    delta = 1.0 / m
    out: dict[str, Any] = {}
    for name in ("ne", "roots"):
        members = set(int(x) for x in np.asarray(z[f"set/{name}"]))
        entered = [d for d in info["decisions"] if d["crop"] is not None and d["node"] in members]
        verdicts = [d for d in info["decisions"] if d["node"] in members]
        per_node: list[dict[str, Any]] = []
        for d in entered:
            j = int(np.searchsorted(nodes, d["node"]))
            k = int(d["crop"])
            rows: dict[str, list[float]] = {"mp_w": [], "mp_w_full": [], "share": []}
            # T5 (added after the smoke window): the wage against the hunters' and the herds'
            # marginal products in years MP_YEARS, and the crop's MP/w̄ in LATE_YEARS
            t5: dict[str, list[float]] = {"w_over_mp_hunter": [], "mp_herd_over_w": [],
                                          "mp_w_late": []}  # fmt: skip
            for y in range(LATE_YEARS[0], LATE_YEARS[1] + 1):
                i = int(np.searchsorted(t, d["t"] + y))
                if i >= len(t) or abs(t[i] - (d["t"] + y)) > 1e-6:
                    continue
                h = float(z["f/labour"][i, k, j])
                w = float(z["f/wage"][i, j])
                if h > 0 and w > 0:
                    t5["mp_w_late"].append((1.0 - alpha[k]) * float(z["f/output"][i, k, j]) / h / w)
            for y in range(MP_YEARS[0], MP_YEARS[1] + 1):
                i = int(np.searchsorted(t, d["t"] + y))
                if i >= len(t) or abs(t[i] - (d["t"] + y)) > 1e-6:
                    continue
                lab = np.asarray(z["f/labour"][i, :, j], dtype=np.float64)
                yy = np.asarray(z["f/output"][i, :, j], dtype=np.float64)
                mp_all = np.where(lab > 0, (1.0 - alpha) * yy / np.where(lab > 0, lab, 1.0), np.nan)
                w = float(z["f/wage"][i, j])
                hu = mp_all[names.index("hunter")]
                if np.isfinite(hu) and hu > 0:
                    t5["w_over_mp_hunter"].append(w / hu)
                herd = np.nanmax([mp_all[names.index(x)] for x in ("pastoral", "transhumant")]
                                 + [np.nan])  # fmt: skip
                if np.isfinite(herd) and w > 0:
                    t5["mp_herd_over_w"].append(herd / w)
            for y in range(MP_YEARS[0], DAY_YEARS[1] + 1):
                i = int(np.searchsorted(t, d["t"] + y))
                if i >= len(t) or abs(t[i] - (d["t"] + y)) > 1e-6:
                    continue
                h = float(z["f/labour"][i, k, j])
                yk = float(z["f/output"][i, k, j])
                w = float(z["f/wage"][i, j])
                sp = np.asarray(z["f/split_in"][i, j], dtype=np.float64)
                c = max(1.0 - float(sp.sum()), 0.0)
                rows["share"].append(float(z["f/shares_in"][i, j, k]))
                if y <= MP_YEARS[1] and h > 0 and w > 0:
                    mp = (1.0 - alpha[k]) * yk / h
                    rows["mp_w"].append(mp / w)
                    if c > 0:
                        rows["mp_w_full"].append(mp / (c ** (1.0 - alpha[k]) * w))
            # T4: the crop enterprise's days, years DAY_YEARS after the commit
            sel = [
                int(np.searchsorted(t, d["t"] + y)) for y in range(DAY_YEARS[0], DAY_YEARS[1] + 1)
            ]
            sel = [i for i in sel if i < len(t)]
            led = np.asarray(z["f/budget_ledger"], dtype=np.float64)[sel, j]
            crop_days = (led[:, col["clear_chosen"]] + led[:, col["maint"]] + led[:, col["cult"]]
                         + led[:, col["cult_idle"]]).sum()  # fmt: skip
            days = {c: float(led[:, col[c]].sum()) for c in ("clear_spent", "clear_idle", "maint",
                                                             "cult", "cult_idle")}  # fmt: skip
            y_crop = float(np.asarray(z["f/output"])[sel][:, crop_row, j].sum())
            per_node.append({
                "node": d["node"], "t": d["t"], "crop": names[k], "q": d["q"],
                "mp_w_median": _median(rows["mp_w"]),
                "mp_w_full_median": _median(rows["mp_w_full"]),
                "share_after": rows["share"][:: 5],
                "days_share": {c: (v / crop_days if crop_days > 0 else None)
                               for c, v in days.items()},
                "kg_per_crop_day": (y_crop / crop_days if crop_days > 0 else None),
                "wage_kg_per_day": _median([float(z["f/wage"][i, j]) / work for i in sel]),
                "mp_w_year1": rows["mp_w"][0] if rows["mp_w"] else None,
                **{f"{key}_median": _median(v) for key, v in t5.items()},
            })  # fmt: skip
        t1 = _median([r["mp_w_median"] for r in per_node if r["mp_w_median"] is not None])
        t2 = _median([r["mp_w_full_median"] for r in per_node
                      if r["mp_w_full_median"] is not None])  # fmt: skip
        cf = [c for c in info["counterfactual"] if c["set"] == name]
        t3_ne = sum(1 for c in cf if c["G_held"] > 0 and c["share_rep"][-1] < delta)
        t3_roots = sum(1 for c in cf if c["share_rep"][-1] > delta)
        crops: dict[str, int] = collections.Counter(r["crop"] for r in per_node)
        days_med = {c: _median([r["days_share"][c] for r in per_node
                                if r["days_share"][c] is not None])
                    for c in DAY_COLUMNS}  # fmt: skip
        out[name] = {
            "set_nodes": len(members), "judged": len(verdicts), "entered": len(entered),
            "entered_crops": dict(crops),
            "ratios": dict(collections.Counter(str(r["q"]) for r in per_node)),
            "T1_mp_over_w_median": t1,
            "T1_supported": None if t1 is None else bool(t1 < 1.0),
            "T2_mp_over_cw_median": t2,
            "T2_split_explains": None if t2 is None or t1 is None or t1 >= 1 else bool(t2 >= 1.0),
            "T3_counterfactual": [{k: c[k] for k in ("node", "t", "crop", "q", "G_held", "G_rep")}
                                  | {"share_rep_end": c["share_rep"][-1],
                                     "share_held_end": c["share_held"][-1]} for c in cf],
            "T3_count": t3_ne if name == "ne" else t3_roots,
            "T3_supported": bool((t3_ne if name == "ne" else t3_roots) >= CF_NEED) if cf else None,
            "T4_days_share_median": days_med,
            "T4_kg_per_crop_day_median": _median([r["kg_per_crop_day"] for r in per_node
                                                  if r["kg_per_crop_day"] is not None]),
            "T4_wage_kg_per_day_median": _median([r["wage_kg_per_day"] for r in per_node
                                                  if r["wage_kg_per_day"] is not None]),
            "T5_w_over_mp_hunter_median": _median([r["w_over_mp_hunter_median"] for r in per_node
                                                   if r["w_over_mp_hunter_median"] is not None]),
            "T5_mp_herd_over_w_median": _median([r["mp_herd_over_w_median"] for r in per_node
                                                 if r["mp_herd_over_w_median"] is not None]),
            "T5_mp_w_late_median": _median([r["mp_w_late_median"] for r in per_node
                                            if r["mp_w_late_median"] is not None]),
            "T5_rep_vs_node": [t5_rep(c, per_node) for c in cf],
            "nodes": per_node,
        }  # fmt: skip
    return out


def t5_rep(c: dict[str, Any], per_node: list[dict[str, Any]]) -> dict[str, Any]:
    """T5 (b): the settlement's year 0 (path iii) against the global node's first year with
    the crop: the crop's MP/w̄, the hunters' MP, and the land per settlement."""
    from eranshahr.systems.livelihoods_world import WORLD_LIVELIHOODS

    names = [lv.name for lv in WORLD_LIVELIHOODS]
    crop = names[c["crop"]]
    r0 = c.get("rep_year0") or {}
    mp = r0.get("mp", {})
    w = r0.get("wage")
    node = next((r for r in per_node if r["node"] == c["node"]), None)
    m = 100.0
    return {
        "node": c["node"], "crop": crop,
        "rep_mp_crop_over_w": (mp.get(crop) / w) if mp.get(crop) and w else None,
        "node_mp_crop_over_w_year1": None if node is None else node["mp_w_year1"],
        "rep_mp_hunter": mp.get("hunter"), "rep_wage": w,
        "rep_share_10": c["share_rep"][10] if len(c["share_rep"]) > 10 else None,
        "node_share_10": None if node is None or len(node["share_after"]) < 3
        else node["share_after"][2],
        "settlement_km2": c.get("settlement_km2"),
        "node_km2_per_settlement": (c["node_km2"] / max(c["farm"] / m, 1.0))
        if c.get("node_km2") is not None else None,
        "farm": c.get("farm"),
    }  # fmt: skip


def identity_files(a: Path, b: Path) -> dict[str, Any]:
    """The byte identity of the window files (``docs/p7-budget.md`` §3.1) and the entry
    log's counts by year."""
    import hashlib

    res: dict[str, Any] = {}
    for f in ("trace.npz", "run/snapshots.npz", "final_knowledge.npz", "series.json"):
        ha = hashlib.sha256((a / f).read_bytes()).hexdigest()
        hb = hashlib.sha256((b / f).read_bytes()).hexdigest()
        res[f] = ha == hb
    la = json.loads((a / "entry_log.json").read_text())
    lb = json.loads((b / "entry_log.json").read_text())
    keys = ("t", "candidates", "judged", "entered")
    res["entry_log_counts"] = len(la) == len(lb) and all(
        all(x[k] == y[k] for k in keys) for x, y in zip(la, lb, strict=True)
    )
    res["identical"] = all(res.values())
    return res


def cmd_diag_analyze(args: argparse.Namespace) -> None:
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(out)
    run = run_dir(args.diag)
    with np.load(run / "budget_diag.npz") as npz:  # decompress each array once
        z = {k: np.asarray(npz[k]) for k in npz.files}
    info = json.loads((run / "budget_diag.json").read_text())
    res: dict[str, Any] = {"run": str(run), "tests": diag_tests(z, info)}
    if args.ref:
        res["identity"] = identity_files(run, run_dir(args.ref))
    out.write_text(json.dumps(res, indent=1) + "\n")
    summ = {k: {kk: vv for kk, vv in v.items() if kk != "nodes"} for k, v in res["tests"].items()}
    print(json.dumps({"identity": res.get("identity"), "tests": summ}, indent=1))


# -- the 3-way split (docs/p7-budget.md §2.4; fixed before the run) --------------------------

SPLIT_YEARS = ("-6000", "-4000", "-2200", "-200", "0")


def cmd_split3(args: argparse.Namespace) -> None:
    """The budget's effect ``P_B - P_A`` and the entry's ``P_E - P_B`` (population, crop
    persons, cropland; world and regions) at :data:`SPLIT_YEARS` (``series.json``)."""
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(out)
    runs = {"A": run_dir(args.a), "B": run_dir(args.b), "E": run_dir(args.e)}
    ser = {k: json.loads((v / "series.json").read_text()) for k, v in runs.items()}
    res: dict[str, Any] = {"runs": {k: str(v) for k, v in runs.items()}, "years": {}}
    for y in SPLIT_YEARS:
        rows = {k: ser[k].get(y) for k in runs}
        if any(r is None for r in rows.values()):
            continue
        row: dict[str, Any] = {}
        for q in ("population", "farm_crop_persons", "cropland_km2"):
            a_, b_, e_ = (float(rows[k][q]) for k in ("A", "B", "E"))
            row[q] = {"A": a_, "B": b_, "E": e_, "budget": b_ - a_, "entry": e_ - b_}
        reg: dict[str, Any] = {}
        for r in rows["A"]["regions"]:
            a_, b_, e_ = (float(rows[k]["regions"][r]["population"]) for k in ("A", "B", "E"))
            reg[r] = {"A": a_, "B": b_, "E": e_, "budget": b_ - a_, "entry": e_ - b_}
        row["regions_population"] = reg
        res["years"][y] = row
    out.write_text(json.dumps(res, indent=1) + "\n")
    for y, row in res["years"].items():
        p_ = row["population"]
        m = {k: v / 1e6 for k, v in p_.items()}
        print(f"{y:>6s} A {m['A']:7.1f} B {m['B']:7.1f} E {m['E']:7.1f}"
              f"  budget {m['budget']:+7.1f}  entry {m['entry']:+7.1f} M")  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("saved")
    s.add_argument("out")
    s.add_argument("--entry", required=True)
    s.add_argument("--ref", required=True)
    s.add_argument("--budget", default=None)
    w = sub.add_parser("diag-window")
    w.add_argument("out")
    w.add_argument("--variant", default="acct-h-entry-batch")
    w.add_argument("--nodes-from", default="p7alloc-modal-entry/out/runs/acct-h-entry-batch")
    w.add_argument("--seed", type=int, default=0)
    w.add_argument("--t0", type=float, default=-7200.0)
    w.add_argument("--t1", type=float, default=-6900.0)
    w.add_argument("--snap-at", type=float, nargs="+", default=None)
    a = sub.add_parser("diag-analyze")
    a.add_argument("out")
    a.add_argument("diag")
    a.add_argument("--ref", default="p7alloc-entry-win-batch2")
    t3 = sub.add_parser("split3")
    t3.add_argument("out")
    t3.add_argument("--a", default="p7trig-modal-acct-h")
    t3.add_argument("--b", default="p7budget-modal-budget")
    t3.add_argument("--e", default="p7alloc-modal-entry/out/runs/acct-h-entry-batch")
    args = ap.parse_args()
    if args.cmd == "split3":
        cmd_split3(args)
    if args.cmd == "diag-analyze":
        cmd_diag_analyze(args)
    if args.cmd == "saved":
        cmd_saved(args)
    elif args.cmd == "diag-window":
        cmd_diag_window(args)


if __name__ == "__main__":
    main()
