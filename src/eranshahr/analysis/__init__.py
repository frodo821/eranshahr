"""Analysis of runs: ensembles (parallel, stored, resumable), their summaries, paired
scenario comparisons, and why events happened (P5, ``docs/p5-analysis.md``); the P4
seed sweep and two-run differences."""

from eranshahr.analysis.compare import Comparison, PairedSeries, compare, difference_stats
from eranshahr.analysis.diff import SeriesDiff, series_difference, snapshot_difference
from eranshahr.analysis.ensemble import (
    QUANTILES,
    Ensemble,
    MemberFactory,
    Series,
    code_version,
    ensemble_directory,
    ensemble_id,
    field_stats,
    run_ensemble,
)
from eranshahr.analysis.runs import Sweep, seed_sweep
from eranshahr.analysis.why import Attribution, MemberAttribution, attribution

__all__ = [
    "QUANTILES",
    "Attribution",
    "Comparison",
    "Ensemble",
    "MemberAttribution",
    "MemberFactory",
    "PairedSeries",
    "Series",
    "SeriesDiff",
    "Sweep",
    "attribution",
    "code_version",
    "compare",
    "difference_stats",
    "ensemble_directory",
    "ensemble_id",
    "field_stats",
    "run_ensemble",
    "seed_sweep",
    "series_difference",
    "snapshot_difference",
]
