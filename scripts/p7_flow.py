"""p7-flow (``docs/p7-flow.md``): the winter crop's continuation taken apart on the -7049
Near-East judgements of the R2 + R3 window (the state of ``docs/p7-scale.md`` §11), area rule S2
and S2 with the herds' cap ``b/q = 10``. Diagnostics only: nothing in ``src/`` changes behaviour
(the ``labour_transition`` options ``recorder`` and ``substep_factor`` are off by default).

    uv run python scripts/p7_flow.py held-once <out.json>
    uv run python scripts/p7_flow.py diag <out> [--limit N]
    uv run python scripts/p7_flow.py check <diag run>
    uv run python scripts/p7_flow.py analyze <out.json> <diag run>

**held-once** (§1): the saved ``p7scale-paths`` re-aggregated (no run). **diag**: the window
from -7200 to -7048 with read-only hooks; at -7049 every F84 site gets, under each of
:data:`CONFIGS`, the standard paths (0, C, C', L, CL; held and once; with the labour flows of
§3), the curve paths C(δ) and CL(δ) of :data:`DELTAS` (§2) and the standard paths with the
substeps doubled (§4). Writes ``flow_diag.json`` and ``flow_arrays.npz``.
"""

from __future__ import annotations

import argparse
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
import p7_scale_paths as sp  # noqa: E402

PREREG: dict[str, tuple[str, str, float, float]] = {}
"""No global run (``docs/p7-flow.md``)."""


def run_metrics(run: Path, g: dict[str, Any] | None = None) -> dict[str, Any]:
    return {}


CONFIGS: dict[str, sc.Config] = {"S2": sp.CONFIGS["S2"], "herd10": sp.CONFIGS["herd10"]}
"""§0: S2 first, then herd10."""
DELTAS = (1e-4, 2.5e-4, 5e-4, 1e-3, 2e-3, 3e-3, 5e-3, 7.5e-3, 9e-3, 9.9e-3, 1e-2, 1.01e-2,
          1.1e-2, 1.5e-2, 2e-2)  # fmt: skip
"""§2: the crop's ``δ_c`` (0 is the path ``0``, or ``L`` for CL)."""
KEEP_ALL_YEARS = (9e-3, 9.9e-3, 1e-2, 1.01e-2, 1.1e-2)
"""§2: the curve paths whose livelihoods are kept every year (the others: year 0)."""
GROUPS: dict[str, tuple[str, ...]] = {
    "rain": ("rain",), "canal": ("canal",), "stream": ("stream",),
    "other_crops": ("qanat", "paddy", "millet", "roots", "milpa", "andean", "dates"),
    "pastoral": ("pastoral",), "transhumant": ("transhumant",), "hunter": ("hunter",),
    "fish": ("fish",),
}  # fmt: skip
"""§3: the rows kept apart."""
HERDS = ("pastoral", "transhumant")
BETAS = (1.0, 0.97, 0.95)
SHARE_MIN = sp.SHARE_MIN
HALF = 2
"""§4: the substep factor (the time step halved)."""


# -- the labour transition's recorder (§3, §4) ------------------------------------------------

CTRL: dict[str, Any] = {"recorder": None, "factor": 1}


class Recorder:
    """Integrates the pairwise flows, entry terms and round-off of ``labour_transition`` at the
    ``nodes`` (``(N,)`` mesh indices of the batch); per call (one per year) :meth:`take`."""

    def __init__(self, n: int, nodes: Sequence[int], k: int) -> None:
        self.mask = np.zeros(n, dtype=bool)
        self.nodes = np.asarray(nodes, dtype=np.intp)
        self.mask[self.nodes] = True
        self.slot = np.full(n, -1, dtype=np.intp)
        self.slot[self.nodes] = np.arange(len(self.nodes))
        self.k = k
        self.kink: np.ndarray | None = None
        self.reset()

    def reset(self) -> None:
        s, k = len(self.nodes), self.k
        self.calls = 0
        self.given = np.zeros((s, k))
        self.start = np.zeros((s, k))
        self.flow = np.zeros((s, k, k))
        self.ein = np.zeros((s, k))
        self.eout = np.zeros((s, k))
        self.clip = np.zeros((s, k))
        self.renorm = np.zeros((s, k))
        self.subs = np.zeros(s)
        self.below = np.zeros((s, k))  # substeps with the share below the cap's kink

    def begin(self, shares: Any, s: Any) -> None:
        self.calls += 1
        self.given = np.asarray(shares, dtype=np.float64)[:, self.nodes].T.copy()
        self.start = np.asarray(s, dtype=np.float64)[:, self.nodes].T.copy()

    def substep(self, nodes: Any, h: float, stages: Any, x_new: Any, x_clip: Any) -> None:
        j = self.slot[np.asarray(nodes, dtype=np.intp)]
        for w, (f, ei, eo) in zip((1 / 6, 1 / 6, 2 / 3), stages, strict=True):
            self.flow[j] += h * w * f
            self.ein[j] += h * w * ei
            self.eout[j] += h * w * eo
        self.clip[j] += x_clip - x_new
        self.subs[j] += 1
        if self.kink is not None:
            self.below[j] += x_clip < self.kink[:, nodes].T

    def end(self, raw: Any, out: Any) -> None:
        self.renorm = (np.asarray(out) - np.asarray(raw))[:, self.nodes].T.copy()

    def take(self) -> dict[str, np.ndarray]:
        fields = ("given", "start", "flow", "ein", "eout", "clip", "renorm", "subs", "below")
        out = {k: getattr(self, k).copy() for k in fields}
        out["calls"] = np.full(len(self.nodes), self.calls)
        self.reset()
        return out


def install_transition() -> Callable[[], None]:
    """Route ``labour_transition`` through :data:`CTRL` (the recorder and the substep factor);
    with neither set, the call is the original's (bit-identical)."""
    import eranshahr.systems.production as prod

    orig = prod.labour_transition

    def wrapped(*a: Any, **kw: Any) -> Any:
        rec = CTRL["recorder"]
        if rec is not None:
            kw["recorder"] = rec
            low = kw.get("low")
            if low is not None:  # the herds' kink share x* = r* H° / h, r* = (q / b)^(1/a)
                lam, ref, alpha, h = (np.asarray(a[i], dtype=np.float64) for i in (1, 2, 3, 4))
                with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                    q = lam / ref
                    r_star = (q / np.asarray(low)) ** (1.0 / alpha[:, None])
                    rec.kink = np.where(np.isfinite(low) & (ref > 0), r_star * ref / h[None, :],
                                        -np.inf)  # fmt: skip
            else:
                rec.kink = None
        if CTRL["factor"] != 1:
            kw["substep_factor"] = CTRL["factor"]
        return orig(*a, **kw)

    setattr(prod, "labour_transition", wrapped)  # noqa: B010

    def remove() -> None:
        setattr(prod, "labour_transition", orig)  # noqa: B010

    return remove


# -- the paths ---------------------------------------------------------------------------------


def crop_move(c: Any, d: float) -> Any:
    return (c[0], c[1], c[2], float(d))


def specs_of(v: Any, crop: tuple[int, str], herd: int, kind: str) -> list[tuple[str, Any, str]]:
    """``(name, move, mode)`` of one site: ``standard`` (0, C, C', L, CL) or ``curve`` (0, then
    C(δ) and CL(δ) of :data:`DELTAS`); the ``0`` path first (the held moves are made on its
    allocation)."""
    std = sp.path_specs(v, crop, [herd])
    moves = dict(std)
    out: list[tuple[str, Any, str]] = [("0", None, "held")]
    if kind == "standard":
        for name, mv in std[1:]:
            out += [(name, mv, "held"), (name, mv, "once")]
        return out
    c, hm = moves["C"], moves[f"L@{herd}"]
    out += [(f"L@{herd}", hm, "held"), (f"L@{herd}", hm, "once")]
    for d in DELTAS:
        for mode in ("held", "once"):
            out.append((f"C@{d:g}", crop_move(c, d), mode))
            out.append((f"CL@{d:g}", [crop_move(c, d), hm], mode))
    return out


def run_paths(
    system: Any,
    ctx: Any,
    items: Sequence[tuple[Any, Any, list[tuple[str, Any, str]]]],
    horizon: int,
    *,
    record: Callable[[str], bool],
    keep: Callable[[str], bool],
    factor: int = 1,
    blocks: int = 512,
) -> list[dict[str, Any]]:
    """For each ``(representative, state, specs)``: per path the outputs ``y`` per year, the
    start-of-year shares, the next shares the year left, the flows (``record(name)``) and the
    node-0 livelihoods (every year where ``keep(name)``, else year 0)."""
    from eranshahr.engine.system import param
    from eranshahr.systems.clearing import BUDGET_LEDGER, LAND_SPLIT
    from eranshahr.systems.common import LABOUR_SHARES, LIVELIHOODS
    from eranshahr.systems.entry import Batch, apply_move

    reach = float(param(system.params.transhumance_range))
    k = len(system.table)
    out: list[dict[str, Any]] = []
    chunk: list[int] = []
    size = 0

    def flush() -> None:
        if not chunk:
            return
        reps = [items[i][0] for i in chunk]
        states = [items[i][1] for i in chunk]
        owner: list[int] = []
        paths: list[tuple[int, str, Any, str]] = []
        base: list[int] = []
        for j, i in enumerate(chunk):
            base.append(len(owner))
            for name, mv, mode in items[i][2]:
                owner.append(j)
                paths.append((j, name, mv, mode))
        batch = Batch(reps, states, owner, reach)
        rec_paths = [b for b, (_, name, _, _) in enumerate(paths) if record(name)]
        rec = Recorder(batch.n, [batch.nodes[b][0] for b in rec_paths], k)
        rec_slot = {b: s for s, b in enumerate(rec_paths)}
        cur = dict(batch.state)
        res: list[dict[str, Any]] = [{"y": [], "shares": [], "next": [], "liv": [], "flows": [],
                                      "ledger": []} for _ in paths]  # fmt: skip
        t = float(ctx.t)
        for yr in range(horizon):
            shares = np.array(cur[LABOUR_SHARES], dtype=np.float64)
            split = np.array(cur[LAND_SPLIT], dtype=np.float64)
            for b, (j, _, mv, mode) in enumerate(paths):
                if mv is None or (mode == "once" and yr > 0):
                    continue
                at = batch.nodes[b if yr == 0 else base[j]][0]
                s, sp_ = apply_move(shares[at], split[at], mv)
                idx = batch.nodes[b]
                shares[idx] = s
                split[idx] = sp_
            cur[LABOUR_SHARES], cur[LAND_SPLIT] = shares, split
            for b in range(len(paths)):
                res[b]["shares"].append(shares[batch.nodes[b][0]].copy())
            CTRL["recorder"] = rec if rec_paths else None
            CTRL["factor"] = factor
            try:
                cur, y = batch.step(cur, t + yr)
            finally:
                CTRL["recorder"], CTRL["factor"] = None, 1
            got = rec.take() if rec_paths else None
            liv = cur[LIVELIHOODS]
            nxt = np.asarray(cur[LABOUR_SHARES], dtype=np.float64)
            led = np.asarray(cur[BUDGET_LEDGER], dtype=np.float64) if BUDGET_LEDGER in cur else None
            for b, (_, name, _, _) in enumerate(paths):
                n0 = batch.nodes[b][0]
                res[b]["y"].append(y[b])
                res[b]["next"].append(nxt[n0].copy())
                if yr == 0 or keep(name):
                    res[b]["liv"].append(np.stack([np.asarray(liv.potential)[:, n0],
                                                   np.asarray(liv.reference)[:, n0],
                                                   np.asarray(liv.labour)[:, n0],
                                                   np.asarray(liv.output)[:, n0]]))  # fmt: skip
                    if led is not None:
                        res[b]["ledger"].append(led[n0].copy())
                if got is not None and b in rec_slot:
                    s_ = rec_slot[b]
                    res[b]["flows"].append({kk: vv[s_] for kk, vv in got.items()})
        for j in range(len(chunk)):
            one: dict[str, Any] = {}
            for b, (o, name, _, mode) in enumerate(paths):
                if o == j:
                    one.setdefault(name, {})[mode] = res[b]
            out.append(one)

    for i in range(len(items)):
        need = len(items[i][2])
        if chunk and size + need > blocks:
            flush()
            chunk, size = [], 0
        chunk.append(i)
        size += need
    flush()
    return out


def _std(name: str) -> bool:
    return name in ("0", "C", "C'") or name.startswith(("L@", "CL@"))


def _keep(name: str) -> bool:
    if _std(name):
        return True
    return any(name.endswith(f"@{d:g}") for d in KEEP_ALL_YEARS)


def site_paths(system: Any, ctx: Any, asks: Sequence[tuple[int, float, float, tuple[int, str], int]]
               ) -> dict[str, dict[str, list[dict[str, Any]]]]:  # fmt: skip
    """Every ask under every configuration: ``standard`` (with the flows), ``curve`` and
    ``half`` (the standard paths 0, C, L, CL with the substeps doubled, with the flows)."""
    from eranshahr.systems.entry import representative

    ep = system.params.cropland.intensity.budget.entry
    res: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for cname, cfg in CONFIGS.items():
        v = sc.view(system, cfg)
        reps = [representative(v, ctx, int(n), float(f), float(ar)) for n, f, ar, _, _ in asks]
        std = [(r, st, specs_of(v, crop, h, "standard"))
               for (r, st), (_, _, _, crop, h) in zip(reps, asks, strict=True)]  # fmt: skip
        cur = [(r, st, specs_of(v, crop, h, "curve"))
               for (r, st), (_, _, _, crop, h) in zip(reps, asks, strict=True)]  # fmt: skip
        half = [(r, st, [x for x in s if x[0] != "C'"]) for r, st, s in std]
        res[cname] = {
            "standard": run_paths(v, ctx, std, ep.horizon, record=_std, keep=_keep),
            "curve": run_paths(v, ctx, cur, ep.horizon, record=lambda _: False, keep=_keep),
            "half": run_paths(v, ctx, half, ep.horizon, record=_std, keep=_keep, factor=HALF),
        }
    return res


# -- the hooked window -------------------------------------------------------------------------


def install(rec: dict[str, Any], saved: Mapping[str, Any], limit: int | None,
            arrays: dict[str, Any]) -> Callable[[], None]:  # fmt: skip
    from eranshahr.systems.production import ProductionSystem

    (orig,) = (getattr(ProductionSystem, m) for m in ("_entry",))
    remove_lt = install_transition()

    def entry(self: Any, ctx: Any, shares: Any, next_shares: Any, full_gross: Any, farm: Any,
              arable: Any) -> Any:  # fmt: skip
        res = orig(self, ctx, shares, next_shares, full_gross, farm, arable)
        if abs(float(ctx.t) - sp.T_JUDGE) > 1e-9:
            return res
        crop_rec = {int(k): v for k, v in self.entry_record.items()}
        herd_rec = {int(k): v for k, v in self.entry_herd_record.items()}
        rec["P1"] = {
            "crop_saved": len(saved["crop"]),
            "crop_same": sum(json.dumps(sc._jsonable(crop_rec[n]["G"]), sort_keys=True)
                             == json.dumps(x["G"], sort_keys=True)
                             for n, x in saved["crop"].items() if n in crop_rec),
            "herd_saved": len(saved["herd"]),
            "herd_same": sum(json.dumps(sp._herd_g(herd_rec[n]), sort_keys=True)
                             == json.dumps(x["G"], sort_keys=True)
                             for n, x in saved["herd"].items() if n in herd_rec),
        }  # fmt: skip
        nodes = []
        for n in sorted(saved["crop"]):
            r, h = crop_rec[n], herd_rec.get(n)
            if r["crop"] is not None and h is not None and h["crop"] is not None:  # F84
                nodes.append(n)
        if limit is not None:
            nodes = nodes[:limit]
        asks, meta = [], []
        for n in nodes:
            r, h = crop_rec[n], herd_rec[n]
            crop = sp.best_candidate(sc._jsonable(r["G"]), int(r["crop"]))
            asks.append((n, float(farm[n]), float(arable[n]), crop, int(h["crop"])))
            meta.append({"node": n, "farm": float(farm[n]), "crop": list(crop),
                         "herd": int(h["crop"])})  # fmt: skip
        done = site_paths(self, ctx, asks)
        rec["sites"] = meta
        rec["names"] = [lv.name for lv in self.table]
        rec["keys"] = [lv.crop for lv in self.table]
        rec["alpha"] = [float(a) for a in np.asarray(self.alpha)]
        rec["work_days"] = float(self.params.work_days)
        arrays["done"] = done
        return res

    setattr(ProductionSystem, "_entry", entry)  # noqa: B010

    def remove() -> None:
        setattr(ProductionSystem, "_entry", orig)  # noqa: B010
        remove_lt()

    return remove


def _pack(done: Mapping[str, Any]) -> dict[str, np.ndarray]:
    """``flow_arrays.npz``: per ``config/kind/site/path/mode/field`` an array."""
    out: dict[str, np.ndarray] = {}
    for c, kinds in done.items():
        for kind, sites in kinds.items():
            for i, paths in enumerate(sites):
                for name, modes in paths.items():
                    for mode, r in modes.items():
                        key = f"{c}/{kind}/{i}/{name}/{mode}"
                        out[f"{key}/y"] = np.asarray(r["y"], dtype=np.float64)
                        out[f"{key}/shares"] = np.asarray(r["shares"], dtype=np.float64)
                        out[f"{key}/next"] = np.asarray(r["next"], dtype=np.float64)
                        out[f"{key}/liv"] = np.asarray(r["liv"], dtype=np.float64)
                        if r["ledger"]:
                            out[f"{key}/ledger"] = np.asarray(r["ledger"], dtype=np.float64)
                        if r["flows"]:
                            for fk in r["flows"][0]:
                                out[f"{key}/flow_{fk}"] = np.stack([f[fk] for f in r["flows"]])
    return out


def cmd_diag(args: argparse.Namespace) -> None:
    import p7_burn
    import p7_trig
    from eranshahr.data import DataPaths

    out = DataPaths.default().cache_dir("runs", args.out)
    saved = sp.saved_sets(p7_trig.run_dir(sp.FIXED_FROM))
    rec: dict[str, Any] = {"variant": sp.VARIANT, "fixed_from": sp.FIXED_FROM, "limit": args.limit,
                           "deltas": list(DELTAS), "half": HALF}  # fmt: skip
    arrays: dict[str, Any] = {}
    remove = install(rec, saved, args.limit, arrays)
    ns = argparse.Namespace(out=args.out, variant=sp.VARIANT, seed=0, t0=-7200.0, t1=-7048.0,
                            snap_at=None)  # fmt: skip
    try:
        p7_burn.cmd_window(ns)
    finally:
        remove()
    save: Any = np.savez_compressed
    save(out / "flow_arrays.npz", **_pack(arrays["done"]))
    (out / "flow_diag.json").write_text(json.dumps(rec, default=float) + "\n")


# -- reading the arrays ------------------------------------------------------------------------


class Arrays:
    def __init__(self, run: Path) -> None:
        self.rec = json.loads((run / "flow_diag.json").read_text())
        self.z = np.load(run / "flow_arrays.npz")
        self.names: list[str] = self.rec["names"]
        self.keys: list[Any] = self.rec["keys"]
        self.alpha = np.asarray(self.rec["alpha"], dtype=np.float64)
        self.sites: list[dict[str, Any]] = self.rec["sites"]

    def get(self, c: str, kind: str, i: int, name: str, mode: str, field: str) -> np.ndarray:
        if name == "0":
            mode = "held"
        return np.asarray(self.z[f"{c}/{kind}/{i}/{name}/{mode}/{field}"])

    def has(self, c: str, kind: str, i: int, name: str, mode: str, field: str) -> bool:
        return f"{c}/{kind}/{i}/{name}/{'held' if name == '0' else mode}/{field}" in self.z


def _q(y: Any, beta: float) -> float:
    a = np.asarray(y, dtype=np.float64)
    return float((a * beta ** np.arange(len(a))).sum())


def _med(v: Sequence[float | None]) -> float | None:
    a = np.asarray([x for x in v if x is not None and np.isfinite(x)], dtype=np.float64)
    return float(np.median(a)) if len(a) else None


def flow_residual(ar: Arrays, c: str, kind: str, i: int, name: str, mode: str) -> float:
    """F1: ``next - start`` against the sum of the recorded terms (every year, every row)."""

    def g(f: str) -> np.ndarray:
        return ar.get(c, kind, i, name, mode, f)

    shares, nxt = g("shares"), g("next")
    fl = g("flow_flow")
    net = fl.sum(axis=1) - fl.sum(axis=2) + g("flow_ein") - g("flow_eout") + g("flow_clip")
    net = net + g("flow_renorm") + (g("flow_start") - g("flow_given")) + (g("flow_given") - shares)
    return float(np.abs(nxt - shares - net).max())


# -- check -------------------------------------------------------------------------------------


def cmd_check(args: argparse.Namespace) -> None:
    import p7_trig

    run = p7_trig.run_dir(args.run)
    ar = Arrays(run)
    ref_run = p7_trig.run_dir("p7scale-paths")
    w1 = {f: (run / f).read_bytes() == (ref_run / f).read_bytes()
          for f in ("trace.npz", "series.json", "mass.npy", "final_knowledge.npz")
          if (ref_run / f).exists()}  # fmt: skip
    saved = json.loads((ref_run / "paths_diag.json").read_text())
    by_node = {int(x["node"]): x for x in saved["judged"]}
    p2_same = p2_n = 0
    curve_same = curve_n = 0
    bad = 0
    f1 = 0.0
    calls_bad = 0
    for c in CONFIGS:
        for i, site in enumerate(ar.sites):
            x = by_node[int(site["node"])]
            pp = x["configs"][c]["paths"]
            h = int(site["herd"])
            for name in ("0", "C", "C'", f"L@{h}", f"CL@{h}"):
                for mode in ("held",) if name == "0" else ("held", "once"):
                    y = ar.get(c, "standard", i, name, mode, "y")
                    s = ar.get(c, "standard", i, name, mode, "shares")
                    old = pp[name][mode]
                    p2_n += 1
                    p2_same += bool(np.array_equal(y, np.asarray(old["y"]))
                                    and np.array_equal(s, np.asarray(old["shares"])))  # fmt: skip
                    bad += int(not np.isfinite(y).all())
                    for kind in ("standard", "half"):
                        if name == "C'" and kind == "half":
                            continue
                        f1 = max(f1, flow_residual(ar, c, kind, i, name, mode))
                        calls_bad += int((ar.get(c, kind, i, name, mode, "flow_calls") != 1).any())
            for mode in ("held", "once"):
                curve_n += 1
                y_c = ar.get(c, "curve", i, "C@0.01", mode, "y")
                curve_same += bool(np.array_equal(y_c, ar.get(c, "standard", i, "C", mode, "y")))
    print(json.dumps({"P1": ar.rec.get("P1"), "sites": len(ar.sites), "W1": w1,
                      "P2": [p2_same, p2_n], "curve_C@0.01_is_C": [curve_same, curve_n],
                      "nonfinite": bad, "F1_max": f1, "calls_not_one": calls_bad}))  # fmt: skip


# -- §1: held and once from the saved paths ----------------------------------------------------


def cmd_held_once(args: argparse.Namespace) -> None:
    import p7_trig

    out = Path(args.out)
    if out.exists():
        raise FileExistsError(out)
    r = json.loads((p7_trig.run_dir("p7scale-paths") / "paths_diag.json").read_text())
    keys = r["keys"]
    winter = [i for i, k in enumerate(keys) if k == "winter_cereals"]
    sites = [x for x in r["judged"] if x["crop_accepted"] and x["herd_accepted"] is not None]
    res: dict[str, Any] = {"n": len(sites), "configs": {}}
    for c in r["configs"]:
        part: dict[str, Any] = {}
        for mode in ("held", "once"):
            per: dict[str, Any] = {}

            def path(x: Mapping[str, Any], name: str, mode: str = mode, c: str = c
                     ) -> Mapping[str, Any]:  # fmt: skip
                h = x["herd_accepted"]
                nm = name if name in ("0", "C", "C'") else f"{name}@{h}"
                pp = x["configs"][c]["paths"][nm]
                got: Mapping[str, Any] = pp["held" if nm == "0" else mode]
                return got

            for name in ("0", "C", "C'", "L", "CL"):
                ys = np.array([path(x, name)["y"] for x in sites])
                sh = np.array([path(x, name)["shares"] for x in sites])
                sel = np.array([sh[j, :, int(x["crop"][0])] for j, x in enumerate(sites)])
                per[name] = {
                    "y_median": [float(v) for v in np.median(ys, axis=0)],
                    "winter_total_median": [float(v) for v in
                                            np.median(sh[:, :, winter].sum(axis=2), axis=0)],
                    "selected_row_median": [float(v) for v in np.median(sel, axis=0)],
                }  # fmt: skip
            # the per-year differences A_t and B_t (medians)
            y = {nm: np.array([path(x, nm)["y"] for x in sites]) for nm in ("0", "C", "L", "CL")}
            per["A_t_median"] = [float(v) for v in np.median(y["C"] - y["0"], axis=0)]
            per["B_t_median"] = [float(v) for v in np.median(y["CL"] - y["L"], axis=0)]
            for b in BETAS:
                q = {nm: np.array([_q(v, b) for v in y[nm]]) for nm in y}
                a_, b_ = q["C"] - q["0"], q["CL"] - q["L"]
                per[f"beta_{b}"] = {"A_median": float(np.median(a_)),
                                    "B_median": float(np.median(b_)),
                                    "J_over_A_median": float(np.median((b_ - a_) / a_)),
                                    "B_positive": int((b_ > 0).sum())}  # fmt: skip
            part[mode] = per
        res["configs"][c] = part
    out.write_text(json.dumps(res, indent=1) + "\n")
    s2 = res["configs"]["S2"]
    print(json.dumps({"H1_once_J/A_b1": s2["once"]["beta_1.0"]["J_over_A_median"],
                      "H1_held_J/A_b1": s2["held"]["beta_1.0"]["J_over_A_median"]}))  # fmt: skip


# -- analysis (§2, §3, §4) ---------------------------------------------------------------------


def _group_matrix(names: Sequence[str]) -> np.ndarray:
    a = np.zeros((len(names), len(GROUPS)))
    for g, (_, rows) in enumerate(GROUPS.items()):
        for r in rows:
            a[names.index(r), g] = 1.0
    return a


def curve_stats(
    ar: Arrays, c: str, i: int, low_ratio: Mapping[str, float] | None
) -> dict[str, Any]:
    """§2 for one site: ΔQ(δ) of C (from 0) and CL (from L), held and once, 1 year and 29
    years by β; the average from zero, the marginal at 1 %, the fixed-area marginal; the year-0
    split of the change into the crop rows and the others."""
    from eranshahr.systems.production import low_cap, output

    h = int(ar.sites[i]["herd"])
    crop_rows = np.array([lv is not None and k is not None and str(k) not in ("livestock",)
                          for lv, k in zip(ar.names, ar.keys, strict=True)])  # fmt: skip
    crop_rows[[ar.names.index(n) for n in ("pastoral", "transhumant")]] = False
    ratio = None
    if low_ratio is not None:
        ratio = np.array([low_ratio.get(n, np.inf) for n in ar.names])
    out: dict[str, Any] = {}
    for fam, base in (("C", "0"), ("CL", f"L@{h}")):
        for mode in ("held", "once"):
            y0 = ar.get(c, "standard", i, base, mode, "y")

            def y_of(d: float, fam: str = fam, mode: str = mode) -> np.ndarray:
                return ar.get(c, "curve", i, f"{fam}@{d:g}", mode, "y")

            rec: dict[str, Any] = {}
            for hz, betas in (("1y", (1.0,)), ("29y", BETAS)):
                for b in betas:

                    def qq(y: Any, hz: str = hz, b: float = b) -> float:
                        return float(y[0]) if hz == "1y" else _q(y, b)

                    dq = {d: qq(y_of(d)) - qq(y0) for d in DELTAS}
                    lo, hi = y_of(9.9e-3), y_of(1.01e-2)
                    feas = (qq(hi) - qq(lo)) / 2e-4
                    # fixed area: this year's potentials of the 1 % path, the labour of ±
                    liv_c = ar.get(c, "curve", i, f"{fam}@0.01", mode, "liv")
                    liv_lo = ar.get(c, "curve", i, f"{fam}@0.0099", mode, "liv")
                    liv_hi = ar.get(c, "curve", i, f"{fam}@0.0101", mode, "liv")
                    years = 1 if hz == "1y" else len(liv_c)
                    fix = 0.0
                    for t in range(years):
                        lam, ref = liv_c[t, 0][:, None], liv_c[t, 1][:, None]
                        low = None if ratio is None else low_cap(lam, ref, ratio)
                        y_hi = output(lam, ref, ar.alpha, liv_hi[t, 2][:, None], low=low).sum()
                        y_lo = output(lam, ref, ar.alpha, liv_lo[t, 2][:, None], low=low).sum()
                        fix += (b**t) * (y_hi - y_lo) / 2e-4
                    rec[f"{hz}_{b}"] = {
                        "dQ": {f"{d:g}": v for d, v in dq.items()},
                        "slope_G_over_s": dq[1e-2] / 1e-2,
                        "marginal_1pct": feas,
                        "left_1pct": (qq(y_of(1e-2)) - qq(lo)) / 1e-4,
                        "right_1pct": (qq(hi) - qq(y_of(1e-2))) / 1e-4,
                        "marginal_1pct_wide": (qq(y_of(1.1e-2)) - qq(y_of(9e-3))) / 2e-3,
                        "fixed_area_marginal_1pct": fix,
                    }  # fmt: skip
            # year 0: the change split into the crop rows and each other group
            liv0 = ar.get(c, "standard", i, base, mode, "liv")[0]
            liv1 = ar.get(c, "curve", i, f"{fam}@0.01", mode, "liv")[0]
            dy = liv1[3] - liv0[3]
            split = {"crop_rows": float(dy[crop_rows].sum())}
            for g, rows in GROUPS.items():
                split[g] = float(sum(dy[ar.names.index(r)] for r in rows))
            rec["year0_split_1pct"] = split
            # year 0: the marginal (±1e-4 around 1 %) split the same way
            lo0 = ar.get(c, "curve", i, f"{fam}@0.0099", mode, "liv")[0]
            hi0 = ar.get(c, "curve", i, f"{fam}@0.0101", mode, "liv")[0]
            dm = (hi0[3] - lo0[3]) / 2e-4
            msplit = {"crop_rows": float(dm[crop_rows].sum())}
            for g, rows in GROUPS.items():
                msplit[g] = float(sum(dm[ar.names.index(r)] for r in rows))
            rec["year0_marginal_split_1pct"] = msplit
            # the consistency of the kept livelihoods: output() of them equals their output
            lam, ref = liv1[0][:, None], liv1[1][:, None]
            low = None if ratio is None else low_cap(lam, ref, ratio)
            rec["liv_consistency"] = float(
                abs(output(lam, ref, ar.alpha, liv1[2][:, None], low=low).sum() - liv1[3].sum())
            )
            out[f"{fam}/{mode}"] = rec
    return out


def flow_stats(ar: Arrays, c: str, kind: str, i: int, name: str, mode: str) -> dict[str, Any]:
    """§3: per year the grouped pairwise flows (``G x G``), entry in and out, the start-of-year
    redistribution, round-off; the substeps; the share below the herds' kink."""
    a = _group_matrix(ar.names)

    def g(f: str) -> np.ndarray:
        return ar.get(c, kind, i, name, mode, f)

    fl = g("flow_flow")
    grouped = np.einsum("tjk,jg,kh->tgh", fl, a, a)
    return {
        "pair": grouped,
        "ein": g("flow_ein") @ a, "eout": g("flow_eout") @ a,
        "redistribute": (g("flow_start") - g("flow_given")) @ a,
        "given_vs_state": (g("flow_given") - g("shares")) @ a,
        "clip": g("flow_clip") @ a, "renorm": g("flow_renorm") @ a,
        "subs": g("flow_subs"), "below": g("flow_below"),
        "shares": g("shares") @ a,
    }  # fmt: skip


def cmd_analyze(args: argparse.Namespace) -> None:
    import p7_trig

    out = Path(args.out)
    if out.exists():
        raise FileExistsError(out)
    ar = Arrays(p7_trig.run_dir(args.run))
    gnames = list(GROUPS)
    res: dict[str, Any] = {"n": len(ar.sites), "groups": gnames}
    for c, cfg in CONFIGS.items():
        ratio = None if cfg.cap is None else dict(cfg.cap)
        part: dict[str, Any] = {}
        # §2
        cs = [curve_stats(ar, c, i, ratio) for i in range(len(ar.sites))]
        curve: dict[str, Any] = {}
        for key in cs[0]:
            per: dict[str, Any] = {}
            for hz in cs[0][key]:
                if hz in ("year0_split_1pct", "year0_marginal_split_1pct", "liv_consistency"):
                    continue
                v = [x[key][hz] for x in cs]
                per[hz] = {
                    "dQ_median": {d: _med([w["dQ"][d] for w in v]) for d in v[0]["dQ"]},
                    "dQ_over_dQ1pct_median": {d: _med([w["dQ"][d] / w["dQ"]["0.01"] for w in v])
                                              for d in v[0]["dQ"]},
                    **{m: _med([w[m] for w in v]) for m in
                       ("slope_G_over_s", "marginal_1pct", "left_1pct", "right_1pct",
                        "marginal_1pct_wide", "fixed_area_marginal_1pct")},
                    "marginal_over_slope_median": _med([w["marginal_1pct"] / w["slope_G_over_s"]
                                                          for w in v]),
                    "fixed_over_feasible_median": _med([w["fixed_area_marginal_1pct"]
                                                        / w["marginal_1pct"] for w in v]),
                    "marginal_positive": int(sum(w["marginal_1pct"] > 0 for w in v)),
                    "slope_positive": int(sum(w["slope_G_over_s"] > 0 for w in v)),
                    "concave_sites": int(sum(w["marginal_1pct"] < w["slope_G_over_s"] for w in v)),
                }  # fmt: skip
            per["year0_split_1pct_median"] = {
                k: _med([x[key]["year0_split_1pct"][k] for x in cs])
                for k in cs[0][key]["year0_split_1pct"]
            }
            per["year0_marginal_split_1pct_median"] = {
                k: _med([x[key]["year0_marginal_split_1pct"][k] for x in cs])
                for k in cs[0][key]["year0_marginal_split_1pct"]
            }
            per["liv_consistency_max"] = max(x[key]["liv_consistency"] for x in cs)
            curve[key] = per
        part["curve"] = curve
        part["ledger"] = ledger_stats(ar, c)
        part["gains"] = gain_stats(ar, c)
        part["cl_minus_l"] = cl_minus_l(ar, c)
        part["outflow"] = outflow_stats(ar, c)
        # §3 and §4
        flows: dict[str, Any] = {}
        for kind in ("standard", "half"):
            for nm in ("C", "C'", "L", "CL"):
                if nm == "C'" and kind == "half":
                    continue
                for mode in ("held", "once"):
                    st = []
                    for i, site in enumerate(ar.sites):
                        h = int(site["herd"])
                        name = nm if nm in ("C", "C'") else f"{nm}@{h}"
                        st.append(flow_stats(ar, c, kind, i, name, mode))
                    pair = np.median(np.stack([s["pair"] for s in st]), axis=0)  # (T, G, G)
                    w = [gnames.index(x) for x in ("rain", "canal", "stream")]
                    to_w = np.stack([s["pair"][:, :, w].sum(axis=2) for s in st])  # (S, T, G)
                    from_w = np.stack([s["pair"][:, w, :].sum(axis=1) for s in st])
                    years = (0, 1, 2, 5, 9, 28)
                    flows[f"{kind}/{nm}/{mode}"] = {
                        "winter_in_from_median": {gnames[g]: [float(np.median(to_w[:, t, g]))
                                                              for t in years]
                                                  for g in range(len(gnames))},
                        "winter_out_to_median": {gnames[g]: [float(np.median(from_w[:, t, g]))
                                                             for t in years]
                                                 for g in range(len(gnames))},
                        "winter_out_to_sum10_median": {gnames[g]: float(np.median(
                            from_w[:, :10, g].sum(axis=1))) for g in range(len(gnames))},
                        "winter_in_from_sum10_median": {gnames[g]: float(np.median(
                            to_w[:, :10, g].sum(axis=1))) for g in range(len(gnames))},
                        "winter_entry_in_sum10_median": float(np.median(
                            [s["ein"][:10, w].sum() for s in st])),
                        "winter_entry_out_sum10_median": float(np.median(
                            [s["eout"][:10, w].sum() for s in st])),
                        "winter_share_median": [float(np.median([s["shares"][t, w].sum()
                                                                 for s in st])) for t in years],
                        "redistribute_abs_max": float(max(np.abs(s["redistribute"]).max()
                                                          for s in st)),
                        "given_vs_state_abs_max": float(max(np.abs(s["given_vs_state"]).max()
                                                            for s in st)),
                        "clip_abs_max": float(max(np.abs(s["clip"]).max() for s in st)),
                        "renorm_abs_max": float(max(np.abs(s["renorm"]).max() for s in st)),
                        "subs_median": [float(np.median([s["subs"][t] for s in st]))
                                        for t in years],
                        "herd_below_kink_frac_median": {
                            hn: [float(np.median([s["below"][t, ar.names.index(hn)]
                                                  / max(s["subs"][t], 1) for s in st]))
                                 for t in years] for hn in HERDS},
                        "pair_median_years": {str(t): pair[t].tolist() for t in years},
                        "years": list(years),
                    }  # fmt: skip
        part["flows"] = flows
        # §4: B with the substeps doubled, and the herds at the kink
        b_cmp: dict[str, Any] = {}
        for kind in ("standard", "half"):
            for mode in ("held", "once"):
                for b in BETAS:
                    bs, as_ = [], []
                    for i, site in enumerate(ar.sites):
                        h = int(site["herd"])
                        q = {nm: _q(ar.get(c, kind, i, f"{nm}@{h}" if "L" in nm else nm, mode,
                                           "y"), b) for nm in ("0", "C", "L", "CL")}  # fmt: skip
                        bs.append(q["CL"] - q["L"])
                        as_.append(q["C"] - q["0"])
                    b_cmp[f"{kind}/{mode}/{b}"] = {"B_median": _med(bs), "A_median": _med(as_),
                                                   "B_positive": int(sum(v > 0 for v in bs)),
                                                   "B": bs}  # fmt: skip
        part["B_substeps"] = {k: {kk: vv for kk, vv in v.items() if kk != "B"}
                              for k, v in b_cmp.items()}  # fmt: skip
        for mode in ("held", "once"):
            x, y = (
                np.asarray(b_cmp[f"standard/{mode}/1.0"]["B"]),
                np.asarray(b_cmp[f"half/{mode}/1.0"]["B"]),
            )
            part["B_substeps"][f"sign_same/{mode}"] = int((np.sign(x) == np.sign(y)).sum())
            part["B_substeps"][f"rel_change_median/{mode}"] = _med(list(np.abs(y - x) / np.abs(x)))
        if ratio is not None:
            part["kink"] = kink_stats(ar, c, ratio)
        res[c] = part
    out.write_text(json.dumps(res, indent=1, default=float) + "\n")


def ledger_stats(ar: Arrays, c: str) -> dict[str, Any]:
    """§2: the person-days of the crop's moves (``BUDGET_LEDGER`` of node 0, medians over the
    sites): year 0 per δ (C, held), and by year for C(1 %) held and once."""
    from eranshahr.systems.clearing import LEDGER_COLUMNS

    cols = ("clear_chosen", "clear_spent", "clear_idle", "maint", "cult", "cult_idle", "other",
            "seed_paid_ha", "seed_free_ha")  # fmt: skip
    ix = [LEDGER_COLUMNS.index(x) for x in cols]
    out: dict[str, Any] = {"columns": list(cols), "year0_by_delta": {}}
    base = np.stack([ar.get(c, "standard", i, "0", "held", "ledger")[0] for i in
                     range(len(ar.sites))])  # fmt: skip
    out["year0_by_delta"]["0"] = [float(v) for v in np.median(base[:, ix], axis=0)]
    for d in DELTAS:
        a = np.stack([ar.get(c, "curve", i, f"C@{d:g}", "held", "ledger")[0]
                      for i in range(len(ar.sites))])  # fmt: skip
        out["year0_by_delta"][f"{d:g}"] = [float(v) for v in np.median(a[:, ix], axis=0)]
    for mode in ("held", "once"):
        a = np.stack([ar.get(c, "curve", i, "C@0.01", mode, "ledger")
                      for i in range(len(ar.sites))])  # fmt: skip
        out[f"C@0.01/{mode}/by_year"] = {
            str(t): [float(v) for v in np.median(a[:, t, ix], axis=0)] for t in (0, 1, 2, 5, 9, 28)
        }
    return out


def gain_stats(ar: Arrays, c: str) -> dict[str, Any]:
    """p7-flow-review §2: the net gain ``G_T(s) = Q_T(s) - Q_T(0)`` itself (C from 0, CL from L;
    β = 1), kept apart from the per-share slope ``G_T(s) / s``: per ``s`` the median and the
    positive count; ``G_1(1 %) / max_s G_1(s)``; where the maximum lies; the winter total
    (rain, canal, stream) at the start of the year after 10 and 28 updates."""
    w = [ar.names.index(x) for x in ("rain", "canal", "stream")]
    out: dict[str, Any] = {}
    for fam in ("C", "CL"):
        for mode in ("held", "once"):
            g: dict[int, list[np.ndarray]] = {1: [], 29: []}
            win: list[np.ndarray] = []
            for i, site in enumerate(ar.sites):
                base = "0" if fam == "C" else f"L@{int(site['herd'])}"
                y0 = ar.get(c, "standard", i, base, mode, "y")
                ys = [ar.get(c, "curve", i, f"{fam}@{d:g}", mode, "y") for d in DELTAS]
                for t in g:
                    g[t].append(np.array([(y[:t] - y0[:t]).sum() for y in ys]))
                win.append(np.array([ar.get(c, "curve", i, f"{fam}@{d:g}", mode, "shares")[:, w]
                                     .sum(axis=1) for d in DELTAS]))  # fmt: skip
            rec: dict[str, Any] = {"deltas": [f"{d:g}" for d in DELTAS]}
            j1 = DELTAS.index(1e-2)
            for t, v in g.items():
                a = np.stack(v)  # (S, D)
                rec[f"G{t}_median"] = [float(x) for x in np.median(a, axis=0)]
                rec[f"G{t}_positive"] = [int(x) for x in (a > 0).sum(axis=0)]
                rec[f"G{t}_over_s_median"] = [float(x) for x in
                                              np.median(a / np.array(DELTAS), axis=0)]  # fmt: skip
                best = a.max(axis=1)
                ratio_best = a[:, j1] / np.where(best > 0, best, np.nan)
                rec[f"G{t}_1pct_over_max_median"] = _med(list(ratio_best))
                arg = np.array(DELTAS)[a.argmax(axis=1)]
                rec[f"G{t}_argmax_counts"] = {f"{d:g}": int((arg == d).sum()) for d in DELTAS
                                              if (arg == d).any()}  # fmt: skip
            ws = np.stack(win)  # (S, D, T): the 29 start-of-year records, the last after 28
            rec["winter_after_updates_median"] = {
                f"{d:g}": {str(u): float(np.median(ws[:, k, u])) for u in (0, 1, 10, 28)}
                for k, d in enumerate(DELTAS)
            }
            out[f"{fam}/{mode}"] = rec
    return out


def cl_minus_l(ar: Arrays, c: str) -> dict[str, Any]:
    """p7-flow-review §2.3: the 29-year CL - L per site split by livelihood (the winter rows,
    both herd rows, hunting, the rest, all), medians of each column (they do not add up);
    the B > 0 nodes."""
    w = [ar.names.index(x) for x in ("rain", "canal", "stream")]
    hd = [ar.names.index(x) for x in HERDS]
    hu = [ar.names.index("hunter")]
    out: dict[str, Any] = {}
    for mode in ("held", "once"):
        cols: dict[str, list[float]] = {"winter": [], "herds": [], "hunter": [], "rest": [],
                                        "all": []}  # fmt: skip
        pos: list[int] = []
        for i, site in enumerate(ar.sites):
            h = int(site["herd"])
            d = (ar.get(c, "standard", i, f"CL@{h}", mode, "liv")[:, 3]
                 - ar.get(c, "standard", i, f"L@{h}", mode, "liv")[:, 3]).sum(axis=0)  # fmt: skip
            cols["winter"].append(float(d[w].sum()))
            cols["herds"].append(float(d[hd].sum()))
            cols["hunter"].append(float(d[hu].sum()))
            cols["rest"].append(float(d.sum() - d[w + hd + hu].sum()))
            b = float((ar.get(c, "standard", i, f"CL@{h}", mode, "y")
                       - ar.get(c, "standard", i, f"L@{h}", mode, "y")).sum())  # fmt: skip
            cols["all"].append(b)
            if b > 0:
                pos.append(int(site["node"]))
        out[mode] = {**{k: _med(v) for k, v in cols.items()}, "B_positive_nodes": pos}
    return out


def outflow_stats(ar: Arrays, c: str) -> dict[str, Any]:
    """p7-flow-review §2.2: the 29-year flow out of the winter rows to the other rows, the share
    going to the selected herd row and to both herd rows (the knowledge key ``livestock``),
    per site, medians."""
    w = [ar.names.index(x) for x in ("rain", "canal", "stream")]
    hd = [ar.names.index(x) for x in HERDS]
    out: dict[str, Any] = {}
    for nm in ("C", "CL"):
        for mode in ("held", "once"):
            sel, both = [], []
            for i, site in enumerate(ar.sites):
                h = int(site["herd"])
                name = nm if nm == "C" else f"CL@{h}"
                f = ar.get(c, "standard", i, name, mode, "flow_flow")[:, w, :].sum(axis=(0, 1))
                f[w] = 0.0
                tot = f.sum()
                sel.append(float(f[h] / tot) if tot > 0 else None)
                both.append(float(f[hd].sum() / tot) if tot > 0 else None)
            out[f"{nm}/{mode}"] = {"to_selected_herd_row_median": _med(sel),
                                   "to_both_herd_rows_median": _med(both)}  # fmt: skip
    return out


def kink_stats(ar: Arrays, c: str, ratio: Mapping[str, float]) -> dict[str, Any]:
    """§4: per year of L and CL (held, once) the selected herd row's r (the year's labour, i.e.
    at the start of the year), r*, the years below r* (the cap's linear side), both one-sided
    MPs at the kink (b and (1 - a) b) and the free side at r ((1 - a) q r^-a)."""
    out: dict[str, Any] = {}
    for nm in ("L", "CL"):
        for mode in ("held", "once"):
            rs, below, mp_l, mp_r, bb = [], [], [], [], []
            for i, site in enumerate(ar.sites):
                h = int(site["herd"])
                liv = ar.get(c, "standard", i, f"{nm}@{h}", mode, "liv")  # (T, 4, K)
                lam, ref, lab = liv[:, 0, h], liv[:, 1, h], liv[:, 2, h]
                a = ar.alpha[h]
                q = lam / ref
                b = ratio[ar.names[h]] * q
                r = lab / ref
                r_star = (q / b) ** (1.0 / a)
                rs.append(r / r_star)
                below.append(r < r_star)
                mp_l.append(b)
                with np.errstate(divide="ignore"):
                    mp_r.append((1.0 - a) * q * np.where(r > 0, r, np.nan) ** (-a))
                bb.append(b)
            rs_a, below_a = np.asarray(rs), np.asarray(below)
            out[f"{nm}/{mode}"] = {
                "r_over_rstar_median": [float(v) for v in np.nanmedian(rs_a, axis=0)],
                "below_sites_per_year": [int(v) for v in below_a.sum(axis=0)],
                "first_year_above_median": _med([float(np.argmax(~x)) if (~x).any() else None
                                                 for x in below_a]),
                "never_at_or_above_sites": int(below_a.all(axis=1).sum()),
                "ever_at_or_above_nodes": [int(ar.sites[j]["node"]) for j in
                                           np.flatnonzero(~below_a.all(axis=1))],
                "linear_site_years": [int(below_a.sum()), int(below_a.size)],
                "mp_linear_b_median": float(np.median(np.asarray(mp_l)[:, 0])),
                "mp_free_side_at_kink_median": float(np.median(
                    (1.0 - ar.alpha[[int(x["herd"]) for x in ar.sites]])
                    * np.asarray(mp_l)[:, 0])),
                "mp_free_median_by_year": [float(v) for v in np.nanmedian(np.asarray(mp_r),
                                                                          axis=0)],
            }  # fmt: skip
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    h = sub.add_parser("held-once")
    h.add_argument("out")
    d = sub.add_parser("diag")
    d.add_argument("out")
    d.add_argument("--limit", type=int, default=None)
    c = sub.add_parser("check")
    c.add_argument("run")
    a = sub.add_parser("analyze")
    a.add_argument("out")
    a.add_argument("run")
    args = ap.parse_args()
    {"held-once": cmd_held_once, "diag": cmd_diag, "check": cmd_check,
     "analyze": cmd_analyze}[args.cmd](args)  # fmt: skip


if __name__ == "__main__":
    main()
