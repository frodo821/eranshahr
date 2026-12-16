"""Comparing two ensembles member by member (common random numbers).

Members with the same seed in two ensembles draw the same uncertain parameters (by name)
and the same random streams (by system), so ``other - base`` for one seed is the effect
of the scenarios' difference with the noise held: the paired differences of
:func:`compare` vary far less than the difference of two independent samples. Only seeds
in both ensembles are paired.

For a time series (:meth:`Comparison.series`) or a snapshot (:meth:`Comparison.field`)
the result holds the differences per member and their statistics: ``mean``, the
quantiles (``q05``, ``q50``, ``q95``), and ``p_neg`` / ``p_pos``, the share of the
pairs where the difference is negative / positive (an empirical probability over the
members; a difference of exactly 0 counts in neither). :meth:`Comparison.by_region`
sums a snapshot over the nodes of each region label first.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from eranshahr.analysis.ensemble import QUANTILES, Ensemble, _index, _matrix, field_stats

__all__ = ["Comparison", "PairedSeries", "compare", "difference_stats"]


def difference_stats(
    diff: NDArray[np.float64], qs: Sequence[float] = QUANTILES
) -> dict[str, NDArray[np.float64]]:
    """:func:`~eranshahr.analysis.ensemble.field_stats` of the paired differences plus
    ``p_neg`` and ``p_pos`` (shares of the members with a negative / positive
    difference, among those with a value)."""
    d = np.asarray(diff, dtype=np.float64)
    out = field_stats(d, qs)
    n = np.maximum(out["n"], 1.0)
    with np.errstate(invalid="ignore"):
        out["p_neg"] = np.sum(d < 0, axis=0) / n
        out["p_pos"] = np.sum(d > 0, axis=0) / n
    return out


@dataclass(frozen=True, eq=False)
class PairedSeries:
    """A series of both ensembles on the paired seeds and the union of their keys:
    ``base``, ``other`` and ``diff = other - base`` (``(pairs, rows)``)."""

    keys: tuple[str, ...]
    index: tuple[tuple[Any, ...], ...]
    seeds: tuple[int, ...]
    base: NDArray[np.float64]
    other: NDArray[np.float64]

    @property
    def diff(self) -> NDArray[np.float64]:
        out: NDArray[np.float64] = self.other - self.base
        return out

    def stats(self, qs: Sequence[float] = QUANTILES) -> dict[str, NDArray[np.float64]]:
        return difference_stats(self.diff, qs)

    def rows(self, qs: Sequence[float] = QUANTILES) -> list[dict[str, Any]]:
        """One row per key: the medians of base and other and the difference's
        statistics."""
        st = self.stats(qs)
        with np.errstate(invalid="ignore"):
            mb = np.nanmedian(self.base, axis=0)
            mo = np.nanmedian(self.other, axis=0)
        return [
            {
                **dict(zip(self.keys, k, strict=True)),
                "base_q50": float(mb[i]),
                "other_q50": float(mo[i]),
                **{
                    f"diff_{n}" if n not in ("p_neg", "p_pos", "n") else n: float(v[i])
                    for n, v in st.items()
                },
            }
            for i, k in enumerate(self.index)
        ]


@dataclass(frozen=True, eq=False)
class Comparison:
    """``other`` against ``base`` on their common seeds (see the module docstring)."""

    base: Ensemble
    other: Ensemble
    seeds: tuple[int, ...]

    def series(
        self,
        table: str,
        value: str,
        *,
        keys: Sequence[str] = ("t",),
        where: Mapping[str, Any] | None = None,
    ) -> PairedSeries:
        """``value`` of ``table`` per pair and key (:meth:`Ensemble.series`), over the
        union of both ensembles' keys: a key a member lacks is 0 if ``value`` is
        zero-filled in the table's spec (a sparse table: no row is no flow), else NaN
        (that pair is left out of the key's statistics)."""
        zero = value in self.base.spec(table).zero or value in self.other.spec(table).zero
        dirs = [self.base.member(s) for s in self.seeds] + [
            self.other.member(s) for s in self.seeds
        ]
        uniq, vals = _matrix(dirs, table, value, keys, where, zero)
        n = len(self.seeds)
        return PairedSeries(tuple(keys), _index(uniq), self.seeds, vals[:n], vals[n:])

    def fields(self, variable: str, t: float) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """The snapshots of both ensembles on the paired seeds, ``(pairs, nodes)`` each."""
        ia = [self.base.seeds.index(s) for s in self.seeds]
        ib = [self.other.seeds.index(s) for s in self.seeds]
        return self.base.field(variable, t)[ia], self.other.field(variable, t)[ib]

    def field(
        self, variable: str, t: float, qs: Sequence[float] = QUANTILES
    ) -> dict[str, NDArray[np.float64]]:
        """Per node: the statistics of ``other - base`` (:func:`difference_stats`), plus
        ``base_q50`` and ``other_q50``."""
        a, b = self.fields(variable, t)
        out = difference_stats(b - a, qs)
        out["base_q50"] = np.median(a, axis=0)
        out["other_q50"] = np.median(b, axis=0)
        return out

    def by_region(
        self, variable: str, t: float, labels: ArrayLike, qs: Sequence[float] = QUANTILES
    ) -> list[dict[str, Any]]:
        """The snapshot summed over the nodes of each label (``labels``: one per node;
        e.g. a region name), per pair; one row per label (sorted) with the medians of
        base and other and the difference's statistics."""
        lab = np.asarray(labels)
        a, b = self.fields(variable, t)
        if lab.shape != (a.shape[1],):
            raise ValueError(f"need one label per node ({a.shape[1]}), got {lab.shape}")
        rows = []
        for name in sorted({str(x) for x in lab.tolist()}):
            sel = np.asarray([str(x) == name for x in lab.tolist()])
            sa, sb = a[:, sel].sum(axis=1), b[:, sel].sum(axis=1)
            st = difference_stats((sb - sa)[:, None], qs)
            rows.append(
                {
                    "region": name,
                    "nodes": int(sel.sum()),
                    "base_q50": float(np.median(sa)),
                    "other_q50": float(np.median(sb)),
                    **{
                        (f"diff_{n}" if n not in ("p_neg", "p_pos", "n") else n): float(v[0])
                        for n, v in st.items()
                    },
                }
            )
        return rows


def compare(base: Ensemble, other: Ensemble) -> Comparison:
    """Pair ``other`` with ``base`` on the seeds both hold (``ValueError`` if none, or
    if the meshes of any pair differ). Fields are compared node by node, so the meshes
    must be the same: the same nodes in the same order, triangles, geometry and CRS
    (``Mesh.fingerprint`` in ``run.json``). Runs written before the fingerprint
    (2026-12-17) are checked by their node and triangle counts only."""
    seeds = tuple(sorted(set(base.seeds) & set(other.seeds)))
    if not seeds:
        raise ValueError("the ensembles share no seed")
    for seed in seeds:
        ma = base.run_info(seed).get("mesh", {})
        mb = other.run_info(seed).get("mesh", {})
        if "fingerprint" in ma and "fingerprint" in mb:
            if ma["fingerprint"] != mb["fingerprint"]:
                raise ValueError(
                    f"seed {seed}: the ensembles have different meshes (node order, "
                    f"coordinates, triangles or CRS: {ma['fingerprint']} and "
                    f"{mb['fingerprint']}); fields cannot be compared node by node"
                )
            continue
        ca = (ma.get("nodes"), ma.get("triangles"))
        cb = (mb.get("nodes"), mb.get("triangles"))
        if ca != cb:
            raise ValueError(
                f"seed {seed}: the ensembles have different meshes ({ca[0]} and {cb[0]} "
                f"nodes, {ca[1]} and {cb[1]} triangles)"
            )
    return Comparison(base, other, seeds)
