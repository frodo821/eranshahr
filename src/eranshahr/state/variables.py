"""State variables of a run: values plus where they came from.

A simulation's state is a set of named :class:`StateVar` values (node arrays, tables,
scalars). Each carries, besides its value, the time and the system that last wrote it
and its provenance: a single :class:`~eranshahr.core.provenance.Provenance` for the
whole value, or a :class:`NodalProvenance` (one provenance per element, stored like
:class:`~eranshahr.layers.base.Sample`: an index per element into a table of distinct
histories).

Provenance of state is **bounded**: a history is a deduplicated chain of sources (the
origin, then every distinct source that has touched the value since, in the order they
first did). A population started from HYDE and updated by the demography system every
year reads ``historical:hyde35 -> model:demography -> model:local_exchange``, not one
entry per year; after an intervention at some nodes, those nodes also show
``intervention:<name>`` from then on. :func:`merge` combines histories (a system can
pass the provenance of the layer samples it used, so a carrying capacity computed from
an overridden precipitation keeps ``override:drought``).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
from numpy.typing import ArrayLike, NDArray

from eranshahr.core.provenance import Provenance, Source, SourceKind
from eranshahr.layers.base import Sample

__all__ = [
    "ASSUMPTION_KINDS",
    "NodalProvenance",
    "StateVar",
    "assumptions",
    "merge",
    "merge_nodal",
    "readonly",
    "sources_of",
    "with_assumptions_of",
]


def readonly(value: Any) -> Any:
    """``value`` with numpy arrays copied and made read-only (other values unchanged)."""
    if isinstance(value, np.ndarray):
        out = np.array(value)
        out.setflags(write=False)
        return out
    return value


def merge(a: Provenance, b: Provenance) -> Provenance:
    """``a``'s chain followed by the sources of ``b`` not already in it (order of first
    appearance; ``a``'s origin stays the origin)."""
    seen = set(a.chain)
    extra: list[Source] = []
    for s in b.chain:
        if s not in seen:
            seen.add(s)
            extra.append(s)
    return a if not extra else Provenance((*a.chain, *extra))


def _with_source(p: Provenance, source: Source) -> Provenance:
    return p if source in p.chain else p.then(source)


@dataclass(frozen=True, eq=False)
class NodalProvenance:
    """One provenance per element: ``provenances[index[k]]`` is element ``k``'s history.
    ``index`` is read-only; ``provenances`` holds distinct histories."""

    index: NDArray[np.intp]
    provenances: tuple[Provenance, ...]

    def __post_init__(self) -> None:
        idx = np.array(self.index, dtype=np.intp).reshape(-1)
        if len(idx) and (idx.min() < 0 or idx.max() >= len(self.provenances)):
            raise ValueError("provenance index out of range")
        idx.setflags(write=False)
        object.__setattr__(self, "index", idx)

    @classmethod
    def uniform(cls, n: int, provenance: Provenance) -> NodalProvenance:
        return cls(np.zeros(n, dtype=np.intp), (provenance,))

    @classmethod
    def of_sample(cls, sample: Sample) -> NodalProvenance:
        """The provenance of a layer sample (values dropped)."""
        return cls(sample.provenance_index, sample.provenances).compact()

    def __len__(self) -> int:
        return len(self.index)

    def at(self, k: int) -> Provenance:
        return self.provenances[int(self.index[k])]

    def distinct(self, where: ArrayLike | None = None) -> tuple[Provenance, ...]:
        """The distinct histories among the elements ``where`` (indices or a mask; all
        if ``None``), in table order."""
        idx = self.index if where is None else self.index[np.asarray(where)]
        return tuple(self.provenances[int(k)] for k in np.unique(idx))

    def compact(self) -> NodalProvenance:
        """Drop unused and duplicate histories (the table in first-use order)."""
        if not len(self.index):
            return NodalProvenance(self.index, self.provenances[:1] or self.provenances)
        keys: dict[Provenance, int] = {}
        remap = np.empty(len(self.provenances), dtype=np.intp)
        used = np.unique(self.index)
        for k in used.tolist():
            remap[k] = keys.setdefault(self.provenances[k], len(keys))
        return NodalProvenance(remap[self.index], tuple(keys))

    def with_source(self, source: Source, where: ArrayLike | None = None) -> NodalProvenance:
        """``source`` appended (once) to the histories of the elements ``where`` (all if
        ``None``)."""
        if where is None:
            return NodalProvenance(
                self.index, tuple(_with_source(p, source) for p in self.provenances)
            ).compact()
        mask = np.zeros(len(self.index), dtype=bool)
        mask[np.asarray(where)] = True
        if not mask.any():
            return self
        table = list(self.provenances)
        index = self.index.copy()
        for old in np.unique(self.index[mask]).tolist():
            table.append(_with_source(table[old], source))
            index[mask & (self.index == old)] = len(table) - 1
        return NodalProvenance(index, tuple(table)).compact()


ASSUMPTION_KINDS: Final = frozenset({SourceKind.OVERRIDE, SourceKind.INTERVENTION})
"""Source kinds that are assumptions (scenario overrides, runtime interventions)."""


def assumptions(p: Provenance) -> tuple[Source, ...]:
    """The assumption sources (:data:`ASSUMPTION_KINDS`) of a history, in order."""
    return tuple(s for s in p.chain if s.kind in ASSUMPTION_KINDS)


def with_assumptions_of(base: NodalProvenance, other: NodalProvenance) -> NodalProvenance:
    """``base`` with, per element, the assumption sources of ``other`` appended (once):
    what a value computed from ``other`` inherits of its *why* without copying its whole
    data lineage (a population grown under an overridden climate shows the override)."""
    if len(base) != len(other):
        raise ValueError(f"{len(base)} and {len(other)} elements")
    extra = [assumptions(p) for p in other.provenances]
    if not any(extra):
        return base
    pair = base.index.astype(np.int64) * len(other.provenances) + other.index
    combos, inverse = np.unique(pair, return_inverse=True)
    table = []
    for c in combos.tolist():
        p = base.provenances[c // len(other.provenances)]
        for s in extra[c % len(other.provenances)]:
            p = _with_source(p, s)
        table.append(p)
    return NodalProvenance(np.asarray(inverse, dtype=np.intp).reshape(-1), tuple(table)).compact()


def merge_nodal(parts: Sequence[NodalProvenance | Provenance], n: int) -> NodalProvenance:
    """Element-wise :func:`merge` of several provenances (each nodal with ``n`` elements
    or one history for all), the first part's histories first."""
    if not parts:
        raise ValueError("nothing to merge")
    nodal = [p if isinstance(p, NodalProvenance) else NodalProvenance.uniform(n, p) for p in parts]
    for p in nodal:
        if len(p) != n:
            raise ValueError(f"nodal provenance of {len(p)} elements, expected {n}")
    result = nodal[0]
    for nxt in nodal[1:]:
        pair = result.index.astype(np.int64) * len(nxt.provenances) + nxt.index
        combos, inverse = np.unique(pair, return_inverse=True)
        table = tuple(
            merge(
                result.provenances[int(c) // len(nxt.provenances)],
                nxt.provenances[int(c) % len(nxt.provenances)],
            )
            for c in combos.tolist()
        )
        result = NodalProvenance(np.asarray(inverse, dtype=np.intp).reshape(-1), table)
    return result.compact()


@dataclass(frozen=True, eq=False)
class StateVar:
    """One state variable: its ``value`` (arrays are read-only), the time ``t`` and the
    ``writer`` (a system name, ``"initial"`` or an intervention) of its last update, and
    its ``provenance`` (one for the whole value, one per element, or ``None`` when not
    tracked, e.g. for tables)."""

    name: str
    value: Any
    t: float
    writer: str
    provenance: Provenance | NodalProvenance | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "value", readonly(self.value))
        if isinstance(self.provenance, NodalProvenance):
            size = np.shape(self.value)[0] if np.ndim(self.value) else 1
            if len(self.provenance) != size:
                raise ValueError(
                    f"state {self.name!r}: {len(self.provenance)} provenances for {size} values"
                )

    def provenance_at(self, k: int) -> Provenance | None:
        """Element ``k``'s history (the variable's if not per element)."""
        if isinstance(self.provenance, NodalProvenance):
            return self.provenance.at(k)
        return self.provenance

    def histories(self, where: ArrayLike | None = None) -> tuple[Provenance, ...]:
        """The distinct histories of the elements ``where`` (all if ``None``)."""
        if isinstance(self.provenance, NodalProvenance):
            return self.provenance.distinct(where)
        return () if self.provenance is None else (self.provenance,)


def sources_of(histories: Iterable[Provenance]) -> tuple[Source, ...]:
    """Distinct sources over several histories, in order of first appearance."""
    out: dict[Source, None] = {}
    for h in histories:
        for s in h.chain:
            out.setdefault(s, None)
    return tuple(out)
