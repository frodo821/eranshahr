"""Seed sweeps: the same scenario run with several seeds, summarised by quantiles.

The minimal ensemble support P4 needs (P5 adds parameter sweeps, parallel runs and
storage): :func:`seed_sweep` builds and runs one simulation per seed with a caller's
factory and keeps, per run, a few named series (e.g. total population per year) from a
caller's extractor; :class:`Sweep` gives their quantiles across seeds.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from eranshahr.engine.simulation import Simulation

__all__ = ["Sweep", "seed_sweep"]


@dataclass(frozen=True, eq=False)
class Sweep:
    """Per seed, named series sampled at common ``times``: ``values[name]`` is
    ``(n_seeds, n_times)``; ``timings`` the wall time of each run (s)."""

    seeds: tuple[int, ...]
    times: NDArray[np.float64]
    values: Mapping[str, NDArray[np.float64]]
    timings: tuple[float, ...] = ()

    def quantiles(self, name: str, qs: Sequence[float] = (0.05, 0.5, 0.95)) -> NDArray[np.float64]:
        """``(len(qs), n_times)`` quantiles of series ``name`` across seeds."""
        out: NDArray[np.float64] = np.quantile(self.values[name], list(qs), axis=0)
        return out

    def rows(self, name: str, qs: Sequence[float] = (0.05, 0.5, 0.95)) -> list[dict[str, float]]:
        """One row per time with the quantiles of ``name`` (keys ``t``, ``q05``, ...)."""
        q = self.quantiles(name, qs)
        return [
            {"t": float(t), **{f"q{round(100 * a):02d}": float(q[k, i]) for k, a in enumerate(qs)}}
            for i, t in enumerate(self.times.tolist())
        ]


def seed_sweep(
    make: Callable[[int], Simulation],
    seeds: Iterable[int],
    extract: Callable[[Simulation], tuple[Sequence[float], Mapping[str, Sequence[float]]]],
) -> Sweep:
    """Run ``make(seed)`` for each seed and keep ``extract(sim) -> (times, {name:
    values})`` (every run must give the same times and names)."""
    import time

    seeds_t = tuple(int(s) for s in seeds)
    if not seeds_t:
        raise ValueError("no seeds")
    times: NDArray[np.float64] | None = None
    collected: dict[str, list[NDArray[np.float64]]] = {}
    timings: list[float] = []
    for seed in seeds_t:
        start = time.perf_counter()
        sim = make(seed)
        sim.run()
        timings.append(time.perf_counter() - start)
        t, series = extract(sim)
        tt = np.asarray(t, dtype=np.float64)
        if times is None:
            times = tt
            collected = {name: [] for name in sorted(series)}
        elif not np.array_equal(times, tt) or sorted(series) != sorted(collected):
            raise ValueError(f"seed {seed}: different times or series than the first run")
        for name in collected:
            collected[name].append(np.asarray(series[name], dtype=np.float64))
    assert times is not None
    values: dict[str, Any] = {name: np.vstack(v) for name, v in collected.items()}
    return Sweep(seeds_t, times, values, tuple(timings))
