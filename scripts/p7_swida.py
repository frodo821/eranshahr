"""Swidden stage A (``docs/p7-swidA.md``): the options of the variants (used by
``p7_burn.py``), the node layers they read, the metrics and the judge. Diagnostics,
nothing tuned.

    uv run python scripts/p7_burn.py window <out> --variant <v>     # a run (p7_burn)
    uv run python scripts/p7_swida.py metrics <out.json> <run> [...]
    uv run python scripts/p7_swida.py judge <metrics.json> <out.json>
    uv run python scripts/p7_swida.py settle <out.json>             # the first ten years

The values are the pre-registered ones of ``docs/p7-swidA.md`` §2 (set before any run).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402

# -- the pre-registered values (docs/p7-swidA.md §2) --------------------------------------

LAND_SHARE: dict[str, float] = {
    "roots": 0.15, "milpa": 0.15, "dates": 0.0,
    **dict.fromkeys(("rain", "canal", "stream", "qanat", "paddy", "millet", "andean"), 0.20),
}  # fmt: skip
"""``s_land,i`` (roots: Cramb 1988 supported; milpa and the permanent fields: range only;
dates 【仮置】)."""
PIONEER = True
"""``LabourSplitParams.pioneer`` of the split variants (docs/p7-swidA.md: the first settlement)."""
USE_RADIUS_KM = 300.0
"""``D_u`` (【仮置】): can-use within this distance of a maker (R1)."""
FOREST_EASY_RADIUS_KM = 10.0
"""``r_b`` (range only): the river band of the easy land (the layer's ``easy_share``)."""
FLOOR = 100.0 / (0.9 * np.pi * 25.0)
"""The walking floor (persons/km²) of a settlement of 100 on its 5 km disc (``p7_swid``)."""
GANGES = "Central Ganga plain and eastern Vindhyas (Malhar)"
"""The Ganges iron centre (``METAL_CENTRES``) whose year the ``-gan`` variant moves."""


def intensity_options(spec: dict[str, Any]) -> dict[str, Any]:
    """The ``IntensityParams`` options of ``docs/p7-swidA.md`` in a variant ``spec``."""
    from eranshahr.systems.clearing import ClearingParams, EasyLandParams, LabourSplitParams

    out: dict[str, Any] = {}
    if spec.get("split"):
        out["labour_split"] = LabourSplitParams(
            land_share=dict(LAND_SHARE), pioneer=bool(spec.get("pioneer", PIONEER))
        )
    if spec.get("clearing"):
        from eranshahr.systems.clearing import OPEN_SHARE

        out["clearing"] = ClearingParams(
            all_crops=bool(spec.get("all_crops", True)),
            open_layer=OPEN_SHARE,  # owner decision 2026-12-23: v (1 - s_open)
            open_required=bool(spec.get("open_layers", False)),  # docs/p7-rep.md
        )
    if spec.get("easy") is not None:
        out["easy"] = EasyLandParams(mode=str(spec["easy"]))
    if spec.get("hunt") is not None:
        out["forage_fallow"] = float(spec["hunt"])
    return out


def tool_options(spec: dict[str, Any]) -> dict[str, Any]:
    """The tool knowledge's options: R1 + R2 (``use``) and the Ganges centre's year
    (``ganges_bp``, cal BP)."""
    out: dict[str, Any] = {}
    if spec.get("use"):
        out["use_radius_km"] = USE_RADIUS_KM
        out["make_spread"] = "migration"
    if spec.get("ganges_bp") is not None:
        from eranshahr.data.metallurgy import METAL_CENTRES

        bp = float(spec["ganges_bp"])
        centres = []
        for c in METAL_CENTRES:
            if c.name == GANGES:
                old, young = c.tools_range
                c = dataclasses.replace(c, tools=bp, tools_range=(max(old, bp), min(young, bp)))
            centres.append(c)
        if not any(c.name == GANGES for c in METAL_CENTRES):
            raise KeyError(GANGES)
        out["centres"] = tuple(centres)
    return out


def needs_layers(spec: dict[str, Any]) -> bool:
    """The variant loads the swidA layers. ``open_layers`` (``docs/p7-rep.md``): the clearing
    variants without ``non_farm`` or ``easy`` (``swA``, ``swA-burnt``, ``swA-snap``) did not,
    so their ``ClearingParams.open_layer`` found no layer (``docs/p7-budget.md`` §4.3)."""
    return (
        bool(spec.get("non_farm")) or spec.get("easy") is not None or bool(spec.get("open_layers"))
    )


class NodeArrayLayer:
    """A layer of per-node values (``(N,)``, or ``(T, N)`` at ``times``, linear in time
    between them and constant outside), for the static swidA layers."""

    def __new__(cls, name: str, values: np.ndarray, times: np.ndarray | None = None) -> Any:
        from eranshahr.core.provenance import Provenance, Source, SourceKind
        from eranshahr.layers.base import Layer, Sample

        vals = np.asarray(values, dtype=np.float64)
        tt = None if times is None else np.asarray(times, dtype=np.float64)
        prov = Provenance.of(Source(SourceKind.MODEL, f"swida:{name}"))

        class _L(Layer):
            def sample(self, t: float, points: Any) -> Any:
                n = len(np.asarray(points))
                if tt is None:
                    v = vals
                else:
                    j = int(np.clip(np.searchsorted(tt, t), 1, len(tt) - 1))
                    w = float(np.clip((t - tt[j - 1]) / (tt[j] - tt[j - 1]), 0.0, 1.0))
                    v = (1.0 - w) * vals[j - 1] + w * vals[j]
                if len(v) != n:
                    raise ValueError(f"{name}: {len(v)} node values for {n} points")
                return Sample.uniform(np.array(v, dtype=np.float64), prov)

        return _L(name)


def swida_layers() -> list[Any]:
    """The layers of ``docs/p7-swidA.md`` (``p7_swida_layers.py``'s cache file)."""
    import p7_swida_layers
    from eranshahr.systems.clearing import (
        BAND_SHARE,
        EASY_SHARE,
        NU_SALT,
        NU_WATER,
        NU_WET,
        OPEN_SHARE,
    )

    z = p7_swida_layers.load_layers()
    radii = list(np.asarray(z["band_radii_km"], dtype=np.float64))
    band = np.asarray(z["band_share"])[:, radii.index(FOREST_EASY_RADIUS_KM)]
    times = np.asarray(z["beyer_times"], dtype=np.float64)
    order = np.argsort(times)
    return [
        NodeArrayLayer(NU_WATER, z["nu_water"]),
        NodeArrayLayer(NU_WET, z["nu_wet"]),
        NodeArrayLayer(NU_SALT, z["nu_salt"]),
        NodeArrayLayer(BAND_SHARE, band),
        NodeArrayLayer(EASY_SHARE, np.asarray(z["easy_share"])[order], times[order]),
        NodeArrayLayer(OPEN_SHARE, np.asarray(z["open_share"])[order], times[order]),
    ]


def with_swida(cls: Any, changes: dict[str, Any], spec: dict[str, Any]) -> tuple[Any, Any]:
    """The scenario ``cls`` with the non-farm land (``CroplandParams.non_farm``) and the
    swidA layers where the variant needs them."""
    keys = ("split", "clearing", "veg_split", "transfer", "easy", "hunt", "non_farm", "use",
            "ganges_bp", "all_crops", "open_layers")  # fmt: skip
    mine = {k: spec[k] for k in keys if k in spec}
    if not mine:
        return cls, changes
    out_changes = {**changes, "swida": mine}
    opts = cls.options
    if spec.get("non_farm"):
        from eranshahr.systems.clearing import NonFarmParams

        opts = dataclasses.replace(
            opts, cropland=dataclasses.replace(opts.cropland, non_farm=NonFarmParams())
        )
    if not needs_layers(spec):

        class Swida0(cls):  # type: ignore[misc]
            options = opts

        return Swida0, out_changes

    class Swida(cls):  # type: ignore[misc]
        options = opts

        def layers(self, base: Any, p: Any) -> Any:
            out = super().layers(base, p)
            for layer in swida_layers():
                out = out.with_layer(layer)
            return out

    return Swida, out_changes


# -- metrics (docs/p7-swidA.md §4) ---------------------------------------------------------

BOXES: dict[str, tuple[float, float, float, float]] = {
    "trop_s_america": (-82.0, -20.0, -34.0, 12.0),
    "trop_africa": (-18.0, -20.0, 52.0, 12.0),
    "sunda": (95.0, -11.0, 120.0, 8.0),
    "new_guinea": (130.0, -11.0, 151.0, 0.0),
    "wallacea": (118.0, -11.0, 130.0, 2.0),
    "europe": (-10.0, 36.0, 40.0, 60.0),
}
"""The boxes (lon_w, lat_s, lon_e, lat_n) of the regional numbers (as the layer checks)."""
REGIONS = ("africa", "sahul")
"""The model's regions (``region_nodes``) also reported."""
WINTER = ("rain",)
"""The winter-crop nodes: crop labour mostly winter cereals."""
TIMES = (-2200.0, -700.0, -200.0)


def _geo() -> dict[str, Any]:
    from eranshahr.data import DataPaths
    from eranshahr.systems.arrival import region_nodes
    from p7_forage import load_inputs

    inputs = load_inputs(DataPaths.default())
    mesh = inputs.mesh
    xyz = np.asarray(mesh.nodes, dtype=np.float64)
    lat = np.degrees(np.arcsin(np.clip(xyz[:, 2], -1, 1)))
    lon = np.degrees(np.arctan2(xyz[:, 1], xyz[:, 0]))
    return {"lat": lat, "lon": lon, "regions": region_nodes(mesh), "n": len(lat)}


def _box(g: dict[str, Any], b: tuple[float, float, float, float]) -> np.ndarray:
    w, s, e, n = b
    m: np.ndarray = (g["lon"] >= w) & (g["lon"] < e) & (g["lat"] >= s) & (g["lat"] < n)
    return m


def swida_metrics(run: Path, g: dict[str, Any]) -> dict[str, Any]:
    """The swidA metrics of one run (``docs/p7-swidA.md`` §4)."""
    from eranshahr.systems.livelihoods_world import WORLD_LIVELIHOODS

    names = [lv.name for lv in WORLD_LIVELIHOODS]
    crops = [i for i, lv in enumerate(WORLD_LIVELIHOODS) if lv.labour_days is not None]
    cn = [names[i] for i in crops]
    sw = [cn.index("roots"), cn.index("milpa")]
    snap = np.load(run / "run" / "snapshots.npz")
    mass = np.asarray(np.load(run / "mass.npy"), dtype=np.float64)
    km2 = mass / 1e6
    out: dict[str, Any] = {}
    for t in TIMES:
        k = f"{t:.1f}"
        if f"population@{k}" not in snap:
            continue
        pop = np.asarray(snap[f"population@{k}"], dtype=np.float64)
        sh = np.asarray(snap[f"labour_shares@{k}"], dtype=np.float64)
        dens = pop / np.where(km2 > 0, km2, np.inf)
        cl = sh[:, crops].sum(axis=1)
        farming = cl > 0.05
        row: dict[str, Any] = {"world_pop": float(pop.sum())}
        # the share of the people on the densest 10 % of the land
        land = km2 * np.where(pop >= 0, 1.0, 0.0)
        order = np.argsort(-dens)
        cum = np.cumsum(land[order]) / max(land.sum(), 1e-12)
        top = order[cum <= 0.10]
        row["top10_land_people_share"] = float(pop[top].sum() / max(pop.sum(), 1e-12))
        # the first settlement's floor binds where the crop persons are below min(m, persons)
        # (persons as the farm persons' proxy: a diagnostic of docs/p7-swidA.md §3.10)
        crop_p = cl * pop
        anyc = cl > 0
        binds = anyc & (crop_p < np.minimum(100.0, pop))
        row["pioneer"] = {
            "node_share": float(binds.sum() / max(int(anyc.sum()), 1)),
            "pop_share": float(pop[binds].sum() / max(float(pop[anyc].sum()), 1e-12)),
        }
        regs: dict[str, Any] = {}
        for name, b in BOXES.items():
            m = _box(g, b)
            regs[name] = float(pop[m].sum())
        for r in REGIONS:
            m = np.zeros(g["n"], bool)
            m[g["regions"][r]] = True
            regs[r] = float(pop[m].sum())
        wint = farming & (sh[:, [crops[cn.index(c)] for c in WINTER]].sum(axis=1) > 0.5 * cl)
        regs["winter_crop_nodes_pop"] = float(pop[wint].sum())
        row["regions"] = regs
        # tropical S. America: the swidden nodes' system land and the density decomposition
        tsa = _box(g, BOXES["trop_s_america"])
        swid = farming & (sh[:, [crops[j] for j in sw]].sum(axis=1) > 0.9 * cl)
        if f"cropped_land@{k}" in snap and f"intensity_land@{k}" in snap:
            pc = np.asarray(snap[f"cropped_land@{k}"], dtype=np.float64)
            fc = np.asarray(snap[f"fallow_land@{k}"], dtype=np.float64)
            om = np.asarray(snap[f"intensity_land@{k}"], dtype=np.float64)
            c_sw = (pc + fc)[:, sw].sum(axis=1) * om  # share of the node
            m = tsa & swid
            land_tsa = float(km2[tsa].sum())
            row["tsa"] = {
                "swidden_nodes": int(m.sum()),
                "system_land_share": float((c_sw * km2)[m].sum() / max(land_tsa, 1e-12)),
                "density_median": float(np.median(dens[m])) if m.any() else None,
                "pop": float(pop[tsa].sum()),
                "swidden_pop": float(pop[m].sum()),
                # density = persons / system land x system land / node land
                "persons_per_km2_system_land_median": float(np.median(
                    pop[m] / np.maximum(c_sw[m] * km2[m], 1e-12))) if m.any() else None,
                "system_land_share_of_node_median": float(np.median(c_sw[m])) if m.any()
                else None,
                # S3: the swidden land below the walking floor m/(0.9 π d_max²) = 1.41
                "below_floor_land_share": float(
                    km2[m & (pop / np.maximum(om * km2, 1e-12) < FLOOR)].sum()
                    / max(float(km2[m].sum()), 1e-12)
                ),
            }  # fmt: skip
        extra: dict[str, Any] = {}
        for key in ("land_work_share", "clearing_share", "clearing_labour", "cleared_new"):
            sk = f"{key}@{k}"
            if sk in snap:
                v = np.asarray(snap[sk], dtype=np.float64)
                extra[key] = {
                    "farming_median": float(np.median(v[farming])) if farming.any() else None,
                    "farming_p10": float(np.quantile(v[farming], 0.1)) if farming.any() else None,
                    "farming_p90": float(np.quantile(v[farming], 0.9)) if farming.any() else None,
                }
                if key == "land_work_share":
                    perm = [cn.index(c) for c in ("rain", "paddy", "canal", "millet")]
                    for nm, rows in (("roots_only", [cn.index("roots")]), ("permanent", perm)):
                        sel = farming & (sh[:, [crops[j] for j in rows]].sum(axis=1) > 0.9 * cl)
                        extra[key][nm] = float(np.median(v[sel])) if sel.any() else None
        row["swida"] = extra
        out[f"{t:g}"] = row
    return out


NEAR_EAST = (34.0, 30.0, 48.0, 38.0)
"""The Near-East box (W, S, E, N) of the winter-crop start (docs/p7-swidA.md §6)."""
TAKEOFF_PERSONS = 1e4
"""The take-off: the first trace year with this many crop persons in :data:`NEAR_EAST`."""


_BASIS: dict[str, dict[str, Any]] = {}


def labour_basis(variant: str) -> dict[str, Any]:
    """The farm labour per person and the winter crops of ``variant``'s production
    (``p7_burn.scenario``; p7-fix2, review §3.1). ``ProductionSystem`` sets the farm
    labour ``H = σ_pu min(P, Ū) + (1 - σ_nf)(P - min(P, Ū))``; P7's world has no features
    (``scenarios.p7.simulate``: ``features={}``), so no cities (``Ū = 0``) and ``H = (1 -
    rural_nonfarm) P``. ``winter``: the crops of season ``"winter"``."""
    if variant not in _BASIS:
        import p7_burn
        from eranshahr.engine.system import param

        sc, _ = p7_burn.scenario(variant)
        # P7's system_params reads only the class's options (not the inputs)
        prod = sc.system_params(sc.__new__(sc), None)["production"]
        crops = {lv.name for lv in prod.livelihoods if lv.labour_days is not None}
        seasons = prod.seasons or {}
        _BASIS[variant] = {
            "farm_share": 1.0 - float(param(prod.rural_nonfarm)),
            "winter": tuple(k for k, v in seasons.items() if v == "winter" and k in crops),
        }
    return _BASIS[variant]


def near_east_metrics(run: Path, g: dict[str, Any]) -> dict[str, Any]:
    """The Near-East winter-crop start in :data:`NEAR_EAST` over the trace: the crop
    persons (crop labour share x the farm persons, the labour the production uses:
    :func:`labour_basis`) and the take-off year (``None``: never). p7-fix2 (review §3.1):
    before, the share multiplied every person; that count is kept as
    ``*_all_persons`` (the registered basis of p7-swidA NE1-NE3 and p7-fix1 F4). The share
    is the trace's state at each year (the allocation after that year), not the labour the
    year used. ``winter_crop_persons@<t>``: the winter crops alone (their rows of the
    merged labour shares x the farm persons) at the snapshot years."""
    from eranshahr.systems.livelihoods_world import WORLD_LIVELIHOODS

    variant = str(json.loads((run / "meta.json").read_text())["variant"])
    basis = labour_basis(variant)
    z = np.load(run / "trace.npz")
    t = np.asarray(z["t"], dtype=np.float64)
    m = _box(g, NEAR_EAST)
    every = (np.asarray(z["crop_share"])[:, m] * np.asarray(z["population"])[:, m]).sum(axis=1)
    cp = basis["farm_share"] * every
    out: dict[str, Any] = {"farm_share": basis["farm_share"], "variant": variant}
    for key, x in (("", cp), ("_all_persons", every)):
        hit = np.flatnonzero(x >= TAKEOFF_PERSONS)
        out[f"takeoff{key}"] = float(t[hit[0]]) if len(hit) else None
        for tt in (-7000.0, -6500.0, -6000.0, -5000.0, -2200.0, -200.0):
            j = int(np.argmin(np.abs(t - tt)))
            out[f"crop_persons{key}@{tt:g}"] = float(x[j])
    snap = np.load(run / "run" / "snapshots.npz")
    if basis["winter"] and "population.times" in snap:
        names = [lv.name for lv in WORLD_LIVELIHOODS]
        rows = [names.index(c) for c in basis["winter"]]
        for ts in np.asarray(snap["population.times"], dtype=np.float64):
            k = f"{ts:.1f}"
            if f"labour_shares@{k}" not in snap:
                continue
            pop = np.asarray(snap[f"population@{k}"], dtype=np.float64)[m]
            sh = np.asarray(snap[f"labour_shares@{k}"], dtype=np.float64)[m][:, rows]
            out[f"winter_crop_persons@{ts:g}"] = float(
                basis["farm_share"] * (sh.sum(axis=1) * pop).sum()
            )
    return out


def run_metrics(run: Path, g: dict[str, Any] | None = None) -> dict[str, Any]:
    """The record of one run that the bands' metric paths index (:data:`PREREG`)."""
    import p7_burn
    import p7_know
    import p7_swid

    g = _geo() if g is None else g
    return {
        "swida": swida_metrics(run, g),
        "burn": p7_burn.burn_metrics(run, None, TIMES),
        "band": p7_swid.band_rows(run),
        "tools": p7_know.tool_metrics(run),
        "near_east": near_east_metrics(run, g),
    }


PRECHECK_NONE_OK = ("/takeoff",)
"""Metric paths whose ``None`` is a value (a take-off that never happened), for
``scripts/prereg_check.py``."""


def cmd_metrics(args: argparse.Namespace) -> None:
    from eranshahr.data import DataPaths

    root = DataPaths.default().cache_dir("runs")
    g = _geo()
    res: dict[str, Any] = {}
    for r in args.runs:
        run = root / r
        res[run.name] = run_metrics(run, g)
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(out)
    out.write_text(json.dumps(res, indent=1, default=float) + "\n")


# -- the judge (docs/p7-swidA.md §5: the bands set before the runs) -------------------------

BANDS: dict[str, tuple[str, str, float, float]] = {}
"""name -> (run, metric path, low, high), filled by :func:`bands` from the pre-registration."""


def bands() -> dict[str, tuple[str, str, float, float]]:
    """The pre-registered bands (``docs/p7-swidA.md`` §5); a metric path is
    ``section/key/...`` of :func:`cmd_metrics`'s record."""
    return dict(PREREG)


_T = "swida/-200/tsa/"
PREREG: dict[str, tuple[str, str, float, float]] = {
    "S1": ("modal-swA", _T + "system_land_share", 0.0, 0.056),
    "S2": ("modal-swB1", _T + "system_land_share", 0.0, 0.056),
    "S3": ("modal-swAB1", _T + "below_floor_land_share", 0.10, 1.0),
    "S4": ("modal-swAB1", _T + "density_median", 0.3, 2.6),
    "S5": ("modal-swAB2", _T + "below_floor_land_share", 0.0, 0.10),
    "S6": ("modal-swAB1-use-NH", "swida/-200/regions/trop_s_america", 0.9e7, 3.4e7),
    "S7": ("modal-swAB1-use-NH", "swida/-200/world_pop", 0.8e8, 1.9e8),
    "E1": ("modal-swA", "swida/-2200/regions/europe", 0.0, 8.07e6),
    "E2": ("modal-swA-burnt", "swida/-2200/regions/europe", 8.07e6, 9.86e6),
    "E3": ("modal-swA-burnt", "swida/-2200/regions/winter_crop_nodes_pop", 8.28e6, 11.2e6),
    "W1": ("modal-swS", "swida/-200/swida/land_work_share/roots_only", 0.35, 0.65),
    "W2": ("modal-swS", "swida/-200/swida/land_work_share/permanent", 0.50, 0.85),
    "W3": ("modal-swA", "swida/-200/swida/land_work_share/roots_only", 0.35, 0.70),
    "H1": ("modal-swH", "swida/-200/regions/trop_s_america", 3.60e7, 4.7e7),
    "N1": ("modal-swN", "swida/-200/world_pop", 1.55e8, 1.75e8),
    "V1": ("modal-swV", "swida/-200/world_pop", 1.63e8, 1.80e8),
    "C1": ("modal-acct", "swida/-200/world_pop", 1.7157e8, 1.7160e8),
    "NE1": ("modal-swS", "near_east/takeoff", -6600.0, 0.0),
    "NE2": ("modal-swAB1-use-NH", "near_east/takeoff", -6600.0, 0.0),
    "NE3": ("modal-swAB1-use-NH", "near_east/crop_persons@-2200", 0.0, 0.9e5),
}  # fmt: skip
"""docs/p7-swidA.md §6, copied verbatim before any run: name -> (run suffix, metric path, low,
high)."""


def judge(
    res: dict[str, Any],
    bands_: dict[str, tuple[str, str, float, float]],
    none_ok: tuple[str, ...] = ("/takeoff",),
) -> dict[str, Any]:
    """The verdict of each band on the metrics ``res`` (run name -> record): a take-off
    recorded as ``None`` (never, by year 0) is later than the band's start and passes; an
    absent path, a non-finite value or a missing run is not judged (``pass`` ``None``;
    p7-fix2, review §3.4: before, an absent path ending in ``/takeoff`` passed)."""
    from prereg_check import band_verdict

    out: dict[str, Any] = {}
    for name, (run, path, lo, hi) in bands_.items():
        key = next((r for r in res if r.endswith(run)), None)  # run names end in "modal-<v>"
        v = band_verdict(None if key is None else res[key], path, lo, hi, none_ok)
        out[name] = {"run": run, "path": path, "band": [lo, hi], **v}
    return out


def cmd_judge(args: argparse.Namespace) -> None:
    res = json.loads(Path(args.metrics).read_text())
    out = judge(res, bands(), PRECHECK_NONE_OK)
    p = Path(args.out)
    if p.exists():
        raise FileExistsError(p)
    p.write_text(json.dumps(out, indent=1) + "\n")
    for k, v in out.items():
        print(f"{k:28s} {v['value']!s:>24s} {v['band']} {v['pass']} {v['status']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("metrics")
    m.add_argument("out")
    m.add_argument("runs", nargs="+")
    j = sub.add_parser("judge")
    j.add_argument("metrics")
    j.add_argument("out")
    args = ap.parse_args()
    {"metrics": cmd_metrics, "judge": cmd_judge}[args.cmd](args)


if __name__ == "__main__":
    main()
