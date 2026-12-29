"""p7-rep (``docs/p7-rep.md``): the representative settlement on the node's land per settlement
(R2), the herds' entry like the crops' (R3), and the open land priced as forest (the budget
variants, the swA references). Diagnostics and references: no new behaviour in ``src/``
outside the options named in the document (off by default), nothing tuned.

    uv run python scripts/p7_rep.py agree <out.json> <diag-analyze.json> [...]
    uv run python scripts/p7_rep.py swa <out.json>        # the swA references, old and new

**agree**: the pre-registered agreement of the judgement's settlement with the global node
(``docs/p7-rep.md`` §3.2) from ``p7_budget.py diag-analyze`` outputs (``T5_rep_vs_node``).
**swa**: ``p7_swida`` metrics of the old swA references (``p7swida-modal-*``, read from
``metrics-all.json``) and of the new runs (``p7rep-modal-swA*``), their bands and differences.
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

# -- the pre-registration (docs/p7-rep.md §2-§4; existing bands, read as references) ---------

SWA_BANDS: dict[str, tuple[str, ...]] = {
    "S1": ("swA", "swA-open"),
    "E1": ("swA", "swA-open"),
    "E2": ("swA-burnt", "swA-burnt-open"),
    "E3": ("swA-burnt", "swA-burnt-open"),
    "W3": ("swA-snap", "swA-snap-open"),
}
"""The swidA bands (``p7_swida.PREREG``, values unchanged) read on the new swA runs: the
control at this commit and the run with the open share layer (``W3`` needs the ``-snap``
snapshots)."""


def _bands() -> dict[str, tuple[str, str, float, float]]:
    import p7_swida
    import p7_trig

    out: dict[str, tuple[str, str, float, float]] = {}
    for suffix, tag in (("modal-rep", "rep"), ("modal-rep-herd", "herd")):
        for k, (path, lo, hi) in p7_trig.band_table().items():
            out[f"{k}@{tag}"] = (suffix, path, lo, hi)
    for k, variants in SWA_BANDS.items():
        _, path, lo, hi = p7_swida.PREREG[k]
        for v in variants:
            out[f"{k}@{v}"] = (f"modal-{v}", path, lo, hi)
    return out


PREREG: dict[str, tuple[str, str, float, float]] = _bands()
"""``docs/p7-rep.md`` §2.4 and §4.3: name -> (run suffix, metric path, low, high). The
existing bands of ``p7_trig.band_table`` on the R2 and R2 + R3 runs and of
``p7_swida.PREREG`` (S1, E1-E3, W3) on the new swA runs, unchanged, read as references (no
new pass/fail criteria)."""
PRECHECK_VARIANTS: dict[str, str] = {
    "modal-rep": "acct-h-entry-batch-open-rep",
    "modal-rep-herd": "acct-h-entry-batch-open-rep-herd",
    **{f"modal-{v}": v for vs in SWA_BANDS.values() for v in vs},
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


# -- the agreement of the judgement with the node (docs/p7-rep.md §3.2; fixed before the run)

RATIO_BAND = (0.5, 2.0)
"""A settlement's year-0 crop ``MP/w̄`` agrees with the node's year-1 value within this ratio."""
AGREE_NEED = 4
"""Of the (at most 6) counterfactual nodes of a set, at least this many must agree."""
DELTA = 0.01
"""``1/m``: the entry's share (the direction test: above or below it about ten years on)."""


def agreement(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """The test of ``docs/p7-rep.md`` §3.2 on one set's ``T5_rep_vs_node`` rows."""
    ratios: list[float] = []
    same_dir: list[bool] = []
    for r in rows:
        a, b = r.get("rep_mp_crop_over_w"), r.get("node_mp_crop_over_w_year1")
        if a is not None and b is not None and b > 0:
            ratios.append(float(a) / float(b))
        s_rep, s_node = r.get("rep_share_10"), r.get("node_share_10")
        if s_rep is not None and s_node is not None:
            same_dir.append(bool((s_rep > DELTA) == (s_node > DELTA)))
    lo, hi = RATIO_BAND
    n_ratio = sum(lo <= x <= hi for x in ratios)
    n_dir = sum(same_dir)
    measurable = len(ratios) >= AGREE_NEED and len(same_dir) >= AGREE_NEED
    return {
        "nodes": len(rows),
        "ratios": ratios,
        "log10_ratio_median": float(np.median(np.log10(ratios))) if ratios else None,
        "within_band": n_ratio,
        "same_direction": n_dir,
        "measurable": measurable,
        "agree": (n_ratio >= AGREE_NEED and n_dir >= AGREE_NEED) if measurable else None,
    }


def cmd_agree(args: argparse.Namespace) -> None:
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(out)
    res: dict[str, Any] = {}
    for f in args.analyses:
        tests = json.loads(Path(f).read_text())["tests"]
        res[f] = {s: agreement(tests[s]["T5_rep_vs_node"]) for s in ("ne", "roots")}
        res[f]["summary"] = {
            s: {k: tests[s].get(k) for k in ("judged", "entered", "entered_crops",
                                             "T1_mp_over_w_median", "T5_w_over_mp_hunter_median",
                                             "T5_mp_herd_over_w_median", "T5_mp_w_late_median")}
            for s in ("ne", "roots")
        }  # fmt: skip
    out.write_text(json.dumps(res, indent=1) + "\n")
    for f, r in res.items():
        for s in ("ne", "roots"):
            a = r[s]
            print(f"{Path(f).name} {s:5s} n={a['nodes']} band={a['within_band']} "
                  f"dir={a['same_direction']} log10ρ={a['log10_ratio_median']} "
                  f"agree={a['agree']}")  # fmt: skip


# -- the swA references (docs/p7-rep.md §4) ----------------------------------------------------

SWA_OLD = "p7swida-modal-logs/metrics-all.json"
SWA_RUNS = ("swA", "swA-burnt", "swA-snap", "swA-open", "swA-burnt-open", "swA-snap-open")
SWA_PATHS = {
    "world_pop@-200": "swida/-200/world_pop",
    "trop_s_america@-200": "swida/-200/regions/trop_s_america",
    "europe@-2200": "swida/-2200/regions/europe",
    "winter_crop_nodes_pop@-2200": "swida/-2200/regions/winter_crop_nodes_pop",
    "tsa_system_land_share@-200": "swida/-200/tsa/system_land_share",
    "roots_only_a@-200": "swida/-200/swida/land_work_share/roots_only",
    "ne_takeoff": "near_east/takeoff",
    "ne_crop_persons@-2200": "near_east/crop_persons@-2200",
}
"""The values compared (``p7_swida`` metric paths)."""


def cmd_swa(args: argparse.Namespace) -> None:
    import p7_swida
    import p7_trig

    out = Path(args.out)
    if out.exists():
        raise FileExistsError(out)
    from eranshahr.data import DataPaths

    root = DataPaths.default().cache_dir("runs")
    old = json.loads((root / SWA_OLD).read_text())
    g = p7_swida._geo()
    new = {}
    for v in SWA_RUNS:
        run = p7_trig.run_dir(f"p7rep-modal-{v}")
        if (run / "series.json").exists():
            new[f"p7rep-modal-{v}"] = run_metrics(run, g)
    rows: dict[str, Any] = {}
    for v in SWA_RUNS:
        rec = new.get(f"p7rep-modal-{v}")
        base = v.removesuffix("-open")
        ref = old.get(f"p7swida-modal-{base}")
        rows[v] = {
            k: {"old": None if ref is None else p7_trig.get_path(ref, path),
                "new": None if rec is None else p7_trig.get_path(rec, path)}
            for k, path in SWA_PATHS.items()
        }  # fmt: skip
    for v in SWA_RUNS:  # the open layer's effect at this commit: -open against the control
        if not v.endswith("-open"):
            continue
        ctl = rows[v.removesuffix("-open")]
        for k, r in rows[v].items():
            a, b = ctl[k]["new"], r["new"]
            r["control"] = a
            r["delta"] = (b - a) if isinstance(a, float) and isinstance(b, float) else None
    bands = {k: v for k, v in PREREG.items() if not k.endswith(("@rep", "@herd"))}
    judged = p7_swida.judge(new, bands, PRECHECK_NONE_OK)
    out.write_text(json.dumps({"rows": rows, "bands": judged, "metrics": new}, indent=1,
                              default=float) + "\n")  # fmt: skip
    for v, r in rows.items():
        print(v, {k: (x["old"], x["new"], x.get("delta")) for k, x in r.items()})
    for k, v in judged.items():
        print(f"{k:24s} {v['value']!s:>24s} {v['band']} {v['pass']}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("agree")
    a.add_argument("out")
    a.add_argument("analyses", nargs="+")
    s = sub.add_parser("swa")
    s.add_argument("out")
    args = ap.parse_args()
    {"agree": cmd_agree, "swa": cmd_swa}[args.cmd](args)


if __name__ == "__main__":
    main()
