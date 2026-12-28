"""p7-alloc (``docs/p7-alloc.md``): the paddy -> roots/millet shift of the slope layers, the
batched entry judgement and the full-period window with the entry. Diagnostics: nothing
tuned, no new behaviour in ``src/``.

    uv run python scripts/p7_alloc.py diag-window <out> [--variant acct-h] [--t0 -7200 --t1 0]
    uv run python scripts/p7_alloc.py diag-analyze <out.json> <diag run> --off <run> --on <run>

**diag-window**: ``p7_burn.py window`` of the variant with read-only hooks on the production
system (``docs/p7-alloc.md`` §3): at the recorded years it copies the year's livelihoods
(net potential ``Λ``, reference labour ``H°``, labour ``H``, output ``Y``, the wage), the
crops' system land and cropped land, the crop choice factor ``φ``, the land classes' pairs
(food per m², planted shares) and the next labour shares, for three node sets (all nodes,
the Asian rice regions, a few tracer nodes; :data:`DIAG_KINDS`). Writes
``alloc_diag.npz`` next to the run. The hooks only copy arrays: the run is the variant's
run (checked against the saved run of the same variant and backend, §3.2).

**diag-analyze**: the tests of ``docs/p7-alloc.md`` §3.3 from a diagnostic run and the
saved off/on runs.
"""

from __future__ import annotations

import argparse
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

# -- the diagnostic run (docs/p7-alloc.md §3.1; fixed before the run) -----------------------

DIAG_REGIONS = ("sunda", "south_asia", "east_asia", "wallacea")
"""The node set ``asia``: the regions where the slope layers moved the paddies (p7-trig §4.3)."""
TRACERS = (
    2964, 3655, 4288, 4459, 4471, 5978, 5989, 6325, 6371, 6378, 6578, 6633, 6671, 6687, 6717,
    6928, 7013, 7026, 7044, 7254, 7286, 7531, 7835, 8192, 8514, 9860, 9979, 10951, 11547,
    11603, 11861, 12381, 13317,
)  # fmt: skip
"""The tracer nodes: per region of :data:`DIAG_REGIONS` the nodes with the largest and the
smallest population difference "node" - off at -200 (saved runs ``p7trig-modal-acct-h``,
``-slope``), and node 7013 (the largest fall of the off run's Sunda nodes whose paddy share
rose by more than 0.05 from -700 to -200)."""
FULL_YEARS = tuple(float(t) for t in range(-3000, 1, 500))
"""``all``: every node at these years."""
ASIA_FROM, ASIA_EVERY = -2500.0, 50.0
"""``asia``: the nodes of :data:`DIAG_REGIONS` every 50 years from -2,500."""
TRACER_FROM = -2500.0
"""``tracer``: the :data:`TRACERS` every year from -2,500."""


def diag_kinds(
    t0: float, t1: float, full: tuple[float, ...] = FULL_YEARS, asia: tuple[float, float] =
    (ASIA_FROM, ASIA_EVERY), tracer_from: float = TRACER_FROM,
) -> dict[str, Callable[[float], bool]]:  # fmt: skip
    """The recorded years of each node set."""
    return {
        "all": lambda t: any(abs(t - x) < 1e-6 for x in full),
        "asia": lambda t: t >= asia[0] - 1e-6 and abs((t - asia[0]) % asia[1]) < 1e-6,
        "tracer": lambda t: t >= tracer_from - 1e-6,
    }


class Recorder:
    """The read-only hooks of :func:`install_hooks` and what they copied."""

    def __init__(self, kinds: dict[str, Callable[[float], bool]], nodes: dict[str, Any]):
        self.kinds = kinds
        self.nodes = nodes
        self.frames: dict[str, list[dict[str, Any]]] = {k: [] for k in kinds}
        self.cur: dict[str, Any] | None = None
        self.alpha: np.ndarray | None = None

    def want(self, t: float) -> list[str]:
        return [k for k, f in self.kinds.items() if f(t)]


def _f32(x: Any) -> np.ndarray:
    return np.array(x, dtype=np.float32, copy=True)


def install_hooks(rec: Recorder) -> Callable[[], None]:
    """Wrap :class:`~eranshahr.systems.production.ProductionSystem` methods and
    :func:`~eranshahr.systems.cropland.infield_plant` so that the recorded years' arrays are
    copied into ``rec`` (the originals are called with the same arguments and their results
    returned as they are). Returns the function that removes the hooks."""
    import eranshahr.systems.cropland as cropland
    from eranshahr.systems.common import LABOUR_SHARES, LIVELIHOODS
    from eranshahr.systems.production import SUMMER_SHARES, ProductionSystem

    # the private methods by name (scripts use only the public API: tests/examples)
    orig_run = ProductionSystem.run
    orig_once, orig_phi, orig_fb = (
        getattr(ProductionSystem, m) for m in ("_infield_once", "_choice_factor", "_fallow_burn")
    )
    orig_plant = cropland.infield_plant

    def run(self: Any, ctx: Any) -> Any:
        t = float(ctx.t)
        kinds = rec.want(t)
        rec.cur = {} if kinds else None
        out = orig_run(self, ctx)
        cur, rec.cur = rec.cur, None
        if not kinds or cur is None:
            return out
        live = out[LIVELIHOODS]
        rec.alpha = np.array(live.alpha, dtype=np.float64)
        cur["potential"] = live.potential
        cur["reference"] = live.reference
        cur["labour"] = live.labour
        cur["output"] = live.output
        cur["wage"] = live.wage
        cur["food_capacity"] = live.food_capacity
        cur["next_shares"] = np.asarray(out[LABOUR_SHARES].value).T
        if SUMMER_SHARES in out:
            cur["summer_nodes"] = np.asarray(out[SUMMER_SHARES].value).sum(axis=1) > 0
        for key in ("vegetation", "burn_fertility", "fallow_land"):
            if key in out:
                v = np.asarray(getattr(out[key], "value", out[key]))
                cur[key] = v.T if v.ndim == 2 else v
        for k in kinds:
            nd = rec.nodes[k]
            fr: dict[str, Any] = {"t": t}
            if rec.frames[k] and abs(rec.frames[k][-1]["t"] - t) < 1e-9:
                rec.frames[k].pop()  # a second call at the same time (the start): keep the last
            for name, v in cur.items():
                a = np.asarray(v)
                if name in ("pair_crop", "pair_cls"):
                    fr[name] = np.array(a, copy=True)
                elif a.ndim == 1:
                    fr[name] = _f32(a[nd])
                else:
                    fr[name] = _f32(a[:, nd])
            rec.frames[k].append(fr)
        return out

    def once(self: Any, ctx: Any, lam: Any, ref: Any, gross: Any, farm: Any, workers: Any,
             arable: Any, *rest: Any) -> Any:  # fmt: skip
        cur = rec.cur
        if cur is not None:
            rows_k = [k for k, lv in enumerate(self.table) if lv.labour_days is not None]
            parts = self._full_parts or {}
            pc: list[int] = []
            for ci, k in enumerate(rows_k):
                pc.extend([ci] * max(len(parts.get(self.table[k].name) or ()), 1))
            cur["pair_crop"] = np.array(pc, dtype=np.int64)
            cur["farm"] = np.asarray(farm)
            cur["workers"] = np.asarray(workers)
            cur["arable"] = np.asarray(arable)
            cur["omega_m2"] = np.asarray(arable) * np.asarray(ctx.mass)
            cur["_in_once"] = True
        try:
            res = orig_once(self, ctx, lam, ref, gross, farm, workers, arable, *rest)
        finally:
            if cur is not None:
                cur.pop("_in_once", None)
        if cur is not None:
            cur["a_now"] = res[4]
        return res

    def phi(self: Any, ctx: Any, names: Any, n: Any) -> Any:
        out = orig_phi(self, ctx, names, n)
        if rec.cur is not None and out is not None:
            rec.cur["phi"] = out
        return out

    def fb(self: Any, ctx: Any, system: Any, names: Any) -> Any:
        out = orig_fb(self, ctx, system, names)
        if rec.cur is not None:
            rec.cur["system_land"] = system
            rec.cur["cropped_land"] = out
        return out

    def plant(*args: Any, **kw: Any) -> Any:
        out = orig_plant(*args, **kw)
        cur = rec.cur
        if cur is not None and cur.get("_in_once") and "pair_food" not in cur:
            cur["pair_food"] = args[2]
            cur["pair_cls"] = np.asarray(kw["classes"], dtype=np.int64)
            cur["class_share"] = kw["class_share"]
            cur["pair_planted"] = out[0]
        return out

    patches = [(ProductionSystem, "run", run), (ProductionSystem, "_infield_once", once),
               (ProductionSystem, "_choice_factor", phi), (ProductionSystem, "_fallow_burn", fb),
               (cropland, "infield_plant", plant)]  # fmt: skip
    originals = [(obj, name, getattr(obj, name)) for obj, name, _ in patches]
    for obj, name, fn in patches:
        setattr(obj, name, fn)

    def remove() -> None:
        for obj, name, fn in originals:
            setattr(obj, name, fn)

    return remove


def _stack(frames: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    """``field -> (F, ...)`` (pair arrays padded with 0 / -1 to the most pairs)."""
    out: dict[str, np.ndarray] = {"t": np.array([f["t"] for f in frames])}
    names = sorted({k for f in frames for k in f if k != "t"})
    for name in names:
        vals = [f.get(name) for f in frames]
        shapes = {np.shape(v) for v in vals if v is not None}
        if len(shapes) == 1 and all(v is not None for v in vals):
            out[name] = np.stack([np.asarray(v) for v in vals])
            continue
        ref = max((np.shape(v) for v in vals if v is not None), key=lambda s: s[0] if s else 0)
        fill = -1 if name in ("pair_crop", "pair_cls") else 0
        dtype = next(np.asarray(v).dtype for v in vals if v is not None)
        pad = []
        for v in vals:
            a = np.full(ref, fill, dtype=dtype)
            if v is not None:
                v = np.asarray(v)
                a[tuple(slice(0, s) for s in v.shape)] = v
            pad.append(a)
        out[name] = np.stack(pad)
    return out


def cmd_diag_window(args: argparse.Namespace) -> None:
    import p7_burn
    import p7_swida
    from eranshahr.data import DataPaths

    out = DataPaths.default().cache_dir("runs", args.out)
    g = p7_swida._geo()
    asia = np.unique(np.concatenate([np.asarray(g["regions"][r]) for r in DIAG_REGIONS]))
    nodes = {"all": slice(None), "asia": asia, "tracer": np.array(TRACERS, dtype=np.int64)}
    full = tuple(args.full_years) if args.full_years else FULL_YEARS
    kinds = diag_kinds(args.t0, args.t1, full, (args.asia_from, ASIA_EVERY), args.tracer_from)
    rec = Recorder(kinds, nodes)
    remove = install_hooks(rec)
    try:
        p7_burn.cmd_window(args)
    finally:
        remove()
    arrays: dict[str, Any] = {"asia_nodes": asia, "tracer_nodes": nodes["tracer"]}
    if rec.alpha is not None:
        arrays["alpha"] = rec.alpha
    for kind, frames in rec.frames.items():
        if frames:
            for k, v in _stack(frames).items():
                arrays[f"{kind}/{k}"] = v
    np.savez_compressed(out / "alloc_diag.npz", **arrays)
    (out / "alloc_diag.json").write_text(json.dumps({
        "regions": list(DIAG_REGIONS), "tracers": list(TRACERS), "full_years": list(full),
        "asia_from": args.asia_from, "asia_every": ASIA_EVERY, "tracer_from": args.tracer_from,
        "frames": {k: len(v) for k, v in rec.frames.items()},
    }, indent=1) + "\n")  # fmt: skip


# -- the tests (docs/p7-alloc.md §3.3; fixed before the run) ---------------------------------

TEST_YEARS = (-2200.0, -1200.0, -700.0, -200.0)
"""The years of the tests (``asia`` frames; the saved runs' snapshots)."""
RAINFED = ("rain", "paddy", "millet", "roots", "milpa", "andean")
"""The crops whose system land the static counterfactual pools (the rain-fed class's crops;
paddy's and milpa's irrigated part is pooled with it: the share is reported)."""
ACTIVE_SHARE = 0.05
"""T2: a livelihood counts at a node when its labour share is above this."""
MP_TOL = 0.05
"""T2: the replicator equalises the marginal products when the labour-weighted median of
``|MP_k / w̄ - 1|`` over the active crops is below this."""
MP_DEFECT = 0.10
"""D1: a replicator defect if paddy's median ``MP / w̄ - 1`` is below ``-MP_DEFECT``."""
GAIN_DEFECT = 0.05
"""D2: a land-rule defect if the optimum's crop output beats the model's by this share."""
LAND_DEFECT = 0.5
"""D2: ... and the optimum gives paddy less than this share of its model land."""
BLOCKED_SHARE = 1e-3
"""D3/T4: a crop is out at a node when its labour share is below this."""
OMEGA_GRID = np.logspace(-2.0, 10.0, 6001)
"""T3: the factor-price ratios ``ω = w / ρ`` (m² per person) of the dual."""


ALPHA: np.ndarray | None = None
"""The run's land elasticities (``alloc_diag.npz`` ``alpha``; set by the analysis)."""


def livelihood_table() -> tuple[list[str], np.ndarray, list[int]]:
    from eranshahr.engine.system import param
    from eranshahr.systems.livelihoods_world import WORLD_LIVELIHOODS

    names = [lv.name for lv in WORLD_LIVELIHOODS]
    alpha = (np.array([float(param(lv.elasticity)) for lv in WORLD_LIVELIHOODS])
             if ALPHA is None else ALPHA)  # fmt: skip
    crops = [i for i, lv in enumerate(WORLD_LIVELIHOODS) if lv.labour_days is not None]
    return names, alpha, crops


def cd_coefficients(
    lam: np.ndarray, ref: np.ndarray, land: np.ndarray, alpha: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """``c_k = y_k r_k^(a_k - 1)`` with ``y = Λ / A`` (kg per m² of system land) and ``r = H° /
    A`` (persons per m²), so that ``Y_k = c_k A_k^a_k H_k^(1 - a_k)`` (the model's ``Y = Λ (H /
    H°)^(1 - a)`` with ``Λ, H° ∝ A``); 0 where a crop has no land, potential or reference."""
    ok = (land > 0) & (lam > 0) & (ref > 0)
    a = alpha[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        y = np.where(ok, lam / np.where(ok, land, 1.0), 0.0)
        r = np.where(ok, ref / np.where(ok, land, 1.0), 1.0)
        c = np.where(ok, y * np.power(r, a - 1.0), 0.0)
    return c, ok


def cd_output(c: np.ndarray, land: np.ndarray, lab: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    a = alpha[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        y = c * np.power(np.clip(land, 0, None), a) * np.power(np.clip(lab, 0, None), 1.0 - a)
    out: np.ndarray = np.nan_to_num(y).sum(axis=0)
    return out


def best_output(
    c: np.ndarray, alpha: np.ndarray, land: np.ndarray, lab: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The largest ``Σ_k c_k A_k^a_k H_k^(1-a_k)`` with ``Σ A_k = land``, ``Σ H_k = lab``
    (``(N,)`` totals; ``c`` ``(K, N)``), by the dual ``min_ω s(ω) (A + ω H)``, ``s(ω) = max_k
    c_k / u_k(ω)``, ``u_k(ω) = a_k^-a_k (ω / (1 - a_k))^(1 - a_k)`` on :data:`OMEGA_GRID`
    (constant returns: at most two crops are used). Returns the output, the minimising ``ω``
    and the optimum's land ``(K, N)``."""
    k_n, n = c.shape
    a = alpha[:, None]
    best = np.full(n, np.inf)
    arg = np.zeros(n)
    for lo in range(0, len(OMEGA_GRID), 500):
        om = OMEGA_GRID[lo : lo + 500]
        u = np.power(a, -a)[:, :, None] * np.power(
            om[None, None, :] / (1.0 - a)[:, :, None], (1.0 - a)[:, :, None]
        )  # (K, 1, G)
        s = (c[:, :, None] / u).max(axis=0)  # (N, G)
        obj = s * (land[:, None] + om[None, :] * lab[:, None])
        j = obj.argmin(axis=1)
        v = obj[np.arange(n), j]
        better = v < best
        best = np.where(better, v, best)
        arg = np.where(better, om[j], arg)
    best = np.where((land > 0) & (lab > 0) & (c > 0).any(axis=0), best, 0.0)
    # the optimum's land: the crops at the max of c/u (within 1e-9), factor ratios A/H =
    # a ω / (1 - a); one crop takes all, two solve the two totals
    u = np.power(a, -a) * np.power(arg[None, :] / (1.0 - a), 1.0 - a)
    ratio = c / u
    top = ratio.max(axis=0)
    act = (ratio >= top[None, :] * (1 - 1e-9)) & (c > 0)
    kap = a * arg[None, :] / (1.0 - a)  # A/H of each crop
    land_opt = np.zeros((k_n, n))
    for i in range(n):
        ks = np.flatnonzero(act[:, i])
        if len(ks) == 0 or land[i] <= 0 or lab[i] <= 0:
            continue
        if len(ks) == 1:
            land_opt[ks[0], i] = land[i]
            continue
        hi, lo_ = max(ks, key=lambda k: kap[k, i]), min(ks, key=lambda k: kap[k, i])
        if kap[hi, i] == kap[lo_, i]:
            land_opt[hi, i] = land[i]
            continue
        # H_hi + H_lo = H, kap_hi H_hi + kap_lo H_lo = A
        h_hi = (land[i] - kap[lo_, i] * lab[i]) / (kap[hi, i] - kap[lo_, i])
        h_hi = min(max(h_hi, 0.0), lab[i])
        land_opt[hi, i] = kap[hi, i] * h_hi
        land_opt[lo_, i] = land[i] - land_opt[hi, i]
    return best, arg, land_opt


def mp_output(c: np.ndarray, alpha: np.ndarray, land: np.ndarray, lab: np.ndarray) -> np.ndarray:
    """The crop output with the land as it is and the labour at equal marginal products:
    ``H_k(w) = A_k ((1 - a_k) c_k / w)^(1/a_k)``, ``Σ H_k = H`` by bisection in ``log w``."""
    a = alpha[:, None]
    ok = (c > 0) & (land > 0)
    lo = np.full(land.shape[1], -30.0)
    hi = np.full(land.shape[1], 30.0)
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            h = np.where(ok, land * np.power((1.0 - a) * c / np.exp(mid)[None, :], 1.0 / a), 0.0)
        tot = np.nan_to_num(h, posinf=1e300).sum(axis=0)
        more = tot > lab
        lo = np.where(more, mid, lo)
        hi = np.where(more, hi, mid)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        h = np.where(ok, land * np.power((1.0 - a) * c / np.exp(0.5 * (lo + hi))[None, :],
                                         1.0 / a), 0.0)  # fmt: skip
    return cd_output(c, land, h, alpha)


def _frame(z: Any, kind: str, t: float) -> dict[str, np.ndarray] | None:
    ts = z[f"{kind}/t"]
    j = np.flatnonzero(np.abs(ts - t) < 1e-6)
    if not len(j):
        return None
    pre = f"{kind}/"
    return {k[len(pre):]: np.asarray(z[k][j[-1]], dtype=np.float64)
            for k in z.files if k.startswith(pre) and k != pre + "t"}  # fmt: skip


def frame_tests(fr: dict[str, np.ndarray], sel: np.ndarray) -> dict[str, Any]:
    """T1-T3 of one frame over the nodes ``sel`` (a mask of the frame's nodes)."""
    names, alpha, crops = livelihood_table()
    cn = [names[i] for i in crops]
    lam, ref, lab, y = fr["potential"], fr["reference"], fr["labour"], fr["output"]
    wage = fr["wage"]
    season = fr.get("summer_nodes", np.zeros(lab.shape[1])) > 0
    sel = sel & ~season  # the two-season nodes' outputs are not one production function
    out: dict[str, Any] = {"nodes": int(sel.sum()), "season_nodes_left_out": int(season.sum())}
    # T1: output per worker by crop (labour-weighted over the nodes)
    ap: dict[str, Any] = {}
    for c in ("paddy", "millet", "roots", "rain", "hunter", "fish", "pastoral"):
        i = names.index(c)
        h = lab[i, sel].sum()
        ap[c] = {"labour": float(h), "output": float(y[i, sel].sum()),
                 "per_worker": float(y[i, sel].sum() / h) if h > 0 else None}  # fmt: skip
    pw = {k: v["per_worker"] for k, v in ap.items()}
    out["T1"] = {"by_crop": ap,
                 "paddy_over_roots": pw["paddy"] / pw["roots"] if pw["paddy"] and pw["roots"]
                 else None,
                 "paddy_over_millet": pw["paddy"] / pw["millet"] if pw["paddy"] and pw["millet"]
                 else None}  # fmt: skip
    # T2: marginal products against the wage w̄ (labour-weighted over node and livelihood)
    farm = lab.sum(axis=0)
    share = np.where(farm[None, :] > 0, lab / np.where(farm > 0, farm, 1.0)[None, :], 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        mp = np.where(lab > 0, (1.0 - alpha)[:, None] * y / np.where(lab > 0, lab, 1.0), np.nan)
        dev = mp / wage[None, :] - 1.0
    act = (share > ACTIVE_SHARE) & sel[None, :] & np.isfinite(dev) & (wage[None, :] > 0)
    crop_rows = np.zeros(len(names), dtype=bool)
    crop_rows[crops] = True

    def wmed(v: np.ndarray, w: np.ndarray) -> float | None:
        if not len(v):
            return None
        o = np.argsort(v)
        cw = np.cumsum(w[o])
        return float(v[o][np.searchsorted(cw, 0.5 * cw[-1])])

    m_c = act & crop_rows[:, None]
    out["T2"] = {
        "abs_dev_median_crops": wmed(np.abs(dev[m_c]), lab[m_c]),
        "by": {c: wmed(dev[names.index(c)][act[names.index(c)]],
                       lab[names.index(c)][act[names.index(c)]])
               for c in ("paddy", "millet", "roots", "hunter", "fish", "pastoral")},
    }  # fmt: skip
    out["T2"]["equalised"] = (
        None if out["T2"]["abs_dev_median_crops"] is None
        else bool(out["T2"]["abs_dev_median_crops"] < MP_TOL)
    )  # fmt: skip
    # T3: the static counterfactual on the rain-fed crops' pooled system land
    rows = [crops[cn.index(c)] for c in RAINFED]
    jr = [cn.index(c) for c in RAINFED]
    land = fr["system_land"][jr] * fr["omega_m2"][None, :]  # m² of system land
    c_k, ok = cd_coefficients(lam[rows], ref[rows], land, alpha[rows])
    h_k = np.where(ok, lab[rows], 0.0)
    a_r = alpha[rows]
    paddy = RAINFED.index("paddy")
    has = sel & ok[paddy] & (h_k[paddy] > 0)
    a_tot, h_tot = land.sum(axis=0) * ok.any(axis=0), h_k.sum(axis=0)
    y_model = cd_output(c_k, land, h_k, a_r)
    y_rec = np.where(ok, y[rows], 0.0).sum(axis=0)
    y_opt, _, land_opt = best_output(c_k, a_r, np.where(has, a_tot, 0.0), np.where(has, h_tot, 0.0))
    c_np = c_k.copy()
    c_np[paddy] = 0.0
    y_np, _, _ = best_output(c_np, a_r, np.where(has, a_tot, 0.0), np.where(has, h_tot, 0.0))
    y_mp = mp_output(c_k, a_r, np.where(has[None, :], land, 0.0), np.where(has, h_tot, 0.0))
    irr = None
    if "pair_planted" in fr and "pair_crop" in fr:
        pc, pl = fr["pair_crop"].astype(int), fr["pair_cls"].astype(int)
        pp = cn.index("paddy")
        rows_p = pc == pp
        tot_p = fr["pair_planted"][rows_p][:, has].sum()
        irr_p = fr["pair_planted"][rows_p & (pl == 1)][:, has].sum()
        irr = float(irr_p / tot_p) if tot_p > 0 else None
    ym = y_model[has].sum()
    out["T3"] = {
        "paddy_nodes": int(has.sum()),
        "model_output_check": float(ym / y_rec[has].sum()) if y_rec[has].sum() > 0 else None,
        "gain_opt": float(y_opt[has].sum() / ym - 1.0) if ym > 0 else None,
        "gain_no_paddy": float(y_np[has].sum() / ym - 1.0) if ym > 0 else None,
        "gain_labour_mp": float(y_mp[has].sum() / ym - 1.0) if ym > 0 else None,
        "nodes_no_paddy_better": int((y_np[has] > y_model[has] * (1 + 1e-9)).sum()),
        "paddy_land_model": float(land[paddy, has].sum()),
        "paddy_land_opt": float(land_opt[paddy, has].sum()),
        "paddy_land_opt_over_model": float(land_opt[paddy, has].sum() / land[paddy, has].sum())
        if land[paddy, has].sum() > 0 else None,
        "land_model_by_crop": {c: float(land[i, has].sum()) for i, c in enumerate(RAINFED)},
        "land_opt_by_crop": {c: float(land_opt[i, has].sum()) for i, c in enumerate(RAINFED)},
        "paddy_irrigated_share": irr,
    }  # fmt: skip
    return out


def tracer_tests(z: Any) -> dict[str, Any]:
    """T4: at each tracer node, the years paddy's share first passed 0.5 after -2,500, the
    roots' smallest share after it, and the roots' marginal product over the wage then."""
    names, alpha, _ = livelihood_table()
    ts = z["tracer/t"]
    lab = z["tracer/labour"].astype(np.float64)
    y = z["tracer/output"].astype(np.float64)
    lam = z["tracer/potential"].astype(np.float64)
    wage = z["tracer/wage"].astype(np.float64)
    nxt = z["tracer/next_shares"].astype(np.float64)
    veg = z["tracer/vegetation"].astype(np.float64) if "tracer/vegetation" in z.files else None
    ip, ir, im = names.index("paddy"), names.index("roots"), names.index("millet")
    out: dict[str, Any] = {}
    for j, node in enumerate(z["tracer_nodes"]):
        farm = lab[:, :, j].sum(axis=1)
        sh = np.where(farm[:, None] > 0, lab[:, :, j] / np.where(farm > 0, farm, 1)[:, None], 0)
        over = np.flatnonzero(sh[:, ip] > 0.5)
        rec: dict[str, Any] = {
            "paddy_over_half": float(ts[over[0]]) if len(over) else None,
            "peak_farm": float(farm.max()),
            "farm_last": float(farm[-1]),
        }
        roots_max = int(np.argmax(sh[:, ir]))
        rec["roots_peak"] = {"t": float(ts[roots_max]), "share": float(sh[roots_max, ir])}
        if len(over):
            k = over[0]
            after = slice(k, None)
            rmin = int(k + np.argmin(nxt[after, ir, j]))
            with np.errstate(divide="ignore", invalid="ignore"):
                mp_r = (1 - alpha[ir]) * y[:, ir, j] / lab[:, ir, j]
            rec["roots_after"] = {
                "min_next_share": float(nxt[rmin, ir, j]), "t_min": float(ts[rmin]),
                "share_last": float(nxt[-1, ir, j]),
                "potential_last": float(lam[-1, ir, j]),
                "mp_over_wage_last": float(mp_r[-1] / wage[-1, j])
                if lab[-1, ir, j] > 0 and wage[-1, j] > 0 else None,
                "out_last": bool(nxt[-1, ir, j] < BLOCKED_SHARE),
            }  # fmt: skip
            rec["before"] = {"t": float(ts[max(k - 50, 0)]),
                             "shares": {names[i]: float(sh[max(k - 50, 0), i])
                                        for i in (ip, ir, im)}}  # fmt: skip
            if veg is not None:
                w = slice(max(k - 100, 0), k + 1)
                rec["vegetation_min_before"] = float(veg[w, j].min())
                rec["vegetation_last"] = float(veg[-1, j])
        out[str(int(node))] = rec
    return out


def saved_decomposition(off: Path, on: Path, g: dict[str, Any]) -> dict[str, Any]:
    """Region tables of the saved off/on runs (labour by crop, system land, population, the
    food capacity) and the Sunda-type split of nodes by their paddy share change."""
    names, _, crops = livelihood_table()
    cn = [names[i] for i in crops]
    runs = {"off": off, "on": on}
    out: dict[str, Any] = {}
    data = {k: (np.load(r / "run" / "snapshots.npz"), np.load(r / "trace.npz"),
                np.load(r / "mass.npy")) for k, r in runs.items()}  # fmt: skip
    for t in TEST_YEARS:
        key = f"{t:.1f}"
        row: dict[str, Any] = {}
        for reg in (*DIAG_REGIONS, "world"):
            nodes = slice(None) if reg == "world" else np.asarray(g["regions"][reg])
            cell: dict[str, Any] = {}
            for k, (s, tr, mass) in data.items():
                pop = s[f"population@{key}"]
                sh = s[f"labour_shares@{key}"]
                km = s[f"cropped_land@{key}"] * (s[f"intensity_land@{key}"] * mass / 1e6)[:, None]
                it = int(np.argmin(np.abs(tr["t"] - t)))
                lab = sh * (0.9 * pop)[:, None]
                cell[k] = {"population": float(pop[nodes].sum()),
                           "food_capacity": float(tr["food_capacity"][it][nodes].sum()),
                           "labour": {c: float(lab[nodes, names.index(c)].sum())
                                      for c in ("paddy", "millet", "roots", "hunter", "fish",
                                                "pastoral")},
                           "cropped_km2": {c: float(km[nodes, cn.index(c)].sum())
                                           for c in ("paddy", "millet", "roots")}}  # fmt: skip
            d_p = cell["on"]["labour"]["paddy"] - cell["off"]["labour"]["paddy"]
            d_mr = sum(cell["on"]["labour"][c] - cell["off"]["labour"][c]
                       for c in ("millet", "roots"))  # fmt: skip
            cell["offset_millet_roots_over_paddy_loss"] = float(-d_mr / d_p) if d_p < 0 else None
            row[reg] = cell
        out[f"{t:g}"] = row
    split: dict[str, Any] = {}
    ip = names.index("paddy")
    for k, (s, _, _) in data.items():
        rows: dict[str, Any] = {}
        for reg in DIAG_REGIONS:
            nodes = np.asarray(g["regions"][reg])
            d = s["labour_shares@-200.0"][nodes, ip] - s["labour_shares@-700.0"][nodes, ip]
            for lab_, m in (("paddy_up", d > 0.05), ("paddy_down", d < -0.05),
                            ("other", np.abs(d) <= 0.05)):  # fmt: skip
                rows[f"{reg}/{lab_}"] = {
                    "nodes": int(m.sum()),
                    "pop_-700": float(s["population@-700.0"][nodes][m].sum()),
                    "pop_-200": float(s["population@-200.0"][nodes][m].sum()),
                }
        split[k] = rows
    out["paddy_share_split_-700_-200"] = split
    return out


def _same_array(a: np.ndarray, b: np.ndarray) -> bool:
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    if a.dtype.kind == "f":
        return bool(np.array_equal(a, b, equal_nan=True))
    return bool(np.array_equal(a, b))


def identity_check(a: Path, b: Path) -> dict[str, Any]:
    """Whether the diagnostic run's records equal the saved run's (array by array)."""
    res: dict[str, Any] = {}
    for f in ("trace.npz", "run/snapshots.npz", "final_knowledge.npz", "known.npz"):
        if not (a / f).exists() or not (b / f).exists():
            res[f] = None
            continue
        za, zb = np.load(a / f), np.load(b / f)
        same = set(za.files) == set(zb.files) and all(_same_array(za[k], zb[k]) for k in za.files)
        res[f] = bool(same)
    res["series.json"] = (a / "series.json").read_text() == (b / "series.json").read_text()
    return res


def cmd_diag_analyze(args: argparse.Namespace) -> None:
    import p7_swida
    import p7_trig

    out = Path(args.out)
    if out.exists():
        raise FileExistsError(out)
    diag = p7_trig.run_dir(args.diag)
    z = np.load(diag / "alloc_diag.npz")
    global ALPHA
    ALPHA = np.asarray(z["alpha"], dtype=np.float64) if "alpha" in z.files else None
    g = p7_swida._geo()
    asia = z["asia_nodes"]
    res: dict[str, Any] = {"diag": str(diag), "identity_vs_off": None, "frames": {}}
    if args.off:
        res["identity_vs_off"] = identity_check(diag, p7_trig.run_dir(args.off))
    years = tuple(args.years) if args.years else TEST_YEARS
    for t in years:
        fr = _frame(z, "asia", t)
        if fr is None:
            continue
        row: dict[str, Any] = {}
        for reg in (*DIAG_REGIONS, "asia"):
            sel = (np.ones(len(asia), dtype=bool) if reg == "asia"
                   else np.isin(asia, np.asarray(g["regions"][reg])))  # fmt: skip
            row[reg] = frame_tests(fr, sel)
        res["frames"][f"{t:g}"] = row
    res["T4"] = tracer_tests(z) if "tracer/t" in z.files else None
    if args.off and args.on:
        res["saved"] = saved_decomposition(p7_trig.run_dir(args.off), p7_trig.run_dir(args.on), g)
    res["decisions"] = decisions(res)
    out.write_text(json.dumps(res, indent=1, default=float) + "\n")
    print(json.dumps(res["decisions"], indent=1, default=float))


def decisions(res: dict[str, Any]) -> dict[str, Any]:
    """D1-D3 (``docs/p7-alloc.md`` §3.3) at -200 over the ``asia`` nodes."""
    fr = res["frames"].get("-200", {}).get("asia")
    out: dict[str, Any] = {}
    if fr is None:
        return {"note": "no -200 frame"}
    mp_p = fr["T2"]["by"].get("paddy")
    out["D1_replicator"] = None if mp_p is None else bool(mp_p < -MP_DEFECT)
    out["D1_paddy_mp_dev"] = mp_p
    t3 = fr["T3"]
    g_opt, l_ratio = t3["gain_opt"], t3["paddy_land_opt_over_model"]
    out["D2_land_rule"] = (None if g_opt is None or l_ratio is None
                           else bool(g_opt > GAIN_DEFECT and l_ratio < LAND_DEFECT))  # fmt: skip
    out["D2_gain_opt"], out["D2_paddy_land_ratio"] = g_opt, l_ratio
    t4 = res.get("T4") or {}
    taken = [r for r in t4.values() if r.get("paddy_over_half") is not None and "roots_after" in r]
    out["D3_tracers_taken_over"] = len(taken)
    out["D3_roots_out_last"] = sum(bool(r["roots_after"]["out_last"]) for r in taken)
    out["D3_roots_out_and_pays"] = sum(
        bool(r["roots_after"]["out_last"]) and (r["roots_after"]["mp_over_wage_last"] or 0) > 1
        for r in taken
    )
    return out


# -- docs/p7-alloc.md §5: the full run with the entry (bands as references) -------------------


def _entry_bands() -> dict[str, tuple[str, str, float, float]]:
    import p7_trig

    return {k: ("modal-entry", path, lo, hi) for k, (path, lo, hi) in p7_trig.band_table().items()}


PREREG: dict[str, tuple[str, str, float, float]] = _entry_bands()
"""``docs/p7-alloc.md`` §5: the existing bands ``p7_trig.band_table`` (unchanged) on the
entry run ``p7alloc-modal-entry``, read as references (no new criteria)."""
PRECHECK_NONE_OK: tuple[str, ...] = ("/takeoff",)
"""A Near-East take-off that never happens is a value here (the entry may delay it past 0)."""


def run_metrics(run: Path, g: dict[str, Any] | None = None) -> dict[str, Any]:
    """p7_swida's record of one run (the paths of :data:`PREREG`)."""
    import p7_swida

    out: dict[str, Any] = p7_swida.run_metrics(run, g)
    return out


def precheck_variant(suffix: str) -> str:
    del suffix
    return "acct-h-entry-batch"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    an = sub.add_parser("diag-analyze")
    an.add_argument("out")
    an.add_argument("diag")
    an.add_argument("--off", default=None)
    an.add_argument("--on", default=None)
    an.add_argument("--years", type=float, nargs="+", default=None,
                    help="the frames (default TEST_YEARS; a pre-check window)")  # fmt: skip
    w = sub.add_parser("diag-window")
    w.add_argument("out")
    w.add_argument("--variant", default="acct-h")
    w.add_argument("--seed", type=int, default=0)
    w.add_argument("--t0", type=float, default=-7200.0)
    w.add_argument("--t1", type=float, default=0.0)
    w.add_argument("--snap-at", type=float, nargs="+", default=None)
    w.add_argument("--full-years", type=float, nargs="+", default=None,
                   help="the 'all' years (default FULL_YEARS; a pre-check window)")  # fmt: skip
    w.add_argument("--asia-from", type=float, default=ASIA_FROM)
    w.add_argument("--tracer-from", type=float, default=TRACER_FROM)
    args = ap.parse_args()
    if args.cmd == "diag-window":
        cmd_diag_window(args)
    elif args.cmd == "diag-analyze":
        cmd_diag_analyze(args)


if __name__ == "__main__":
    main()
