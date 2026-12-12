"""Licences of the datasets behind layers and feature layers, and export checks.

Every dataset a :class:`~eranshahr.data.source.DataSource` reads has a :class:`Licence`:
its SPDX identifier, the attribution and citation it requires, and a coarse
:class:`Redistribution` class saying what may be done with *derived* artefacts (a cached
crop, a projected mesh field, a river layer):

- ``free``: no conditions (public domain, CC0);
- ``attribution``: redistribute with the attribution (CC BY);
- ``share-alike``: redistribute with attribution and under the same licence (CC BY-SA);
- ``restricted``: redistribution is limited by custom terms (e.g. HydroSHEDS: only inside
  a derivative work, never stand-alone). Exporting such data needs a human decision.

Layers and feature layers built from data carry their licences (the :class:`Licensed`
protocol: a ``licences`` attribute) and write them into the provenance ``Source.detail``
(:meth:`Licence.detail`). :func:`licences_of` collects the licences behind any object
(a layer, overridden layers, a ``LayerSet``, a ``StudyArea``, a mapping of them), and
:func:`licence_report` / :func:`check_export` summarise them and warn (or raise) when an
export would include restricted data.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol, runtime_checkable

__all__ = [
    "Licence",
    "LicenceReport",
    "Licensed",
    "Redistribution",
    "RestrictedDataError",
    "RestrictedDataWarning",
    "check_export",
    "licence_report",
    "licences_of",
]


class Redistribution(StrEnum):
    """What may be done with artefacts derived from a dataset (most to least free)."""

    FREE = "free"
    """No conditions (public domain, CC0)."""
    ATTRIBUTION = "attribution"
    """Redistribution with the required attribution (CC BY)."""
    SHARE_ALIKE = "share-alike"
    """Redistribution with attribution, under the same licence (CC BY-SA)."""
    RESTRICTED = "restricted"
    """Custom terms limit redistribution; check them before sharing anything derived."""


_ORDER = {r: i for i, r in enumerate(Redistribution)}


@dataclass(frozen=True, slots=True)
class Licence:
    """The terms of one dataset.

    ``spdx``: an SPDX licence identifier, or ``LicenseRef-<name>`` for custom terms.
    ``attribution``: the text to show wherever derived data is shown or shared.
    ``citation``: the reference(s) to cite (with DOIs). ``redistribution``: the class of
    what may be done with derived artefacts. ``url``: where the terms are. ``notes``:
    anything a user must know (ambiguities, restrictions).
    """

    spdx: str
    attribution: str
    citation: str
    redistribution: Redistribution
    url: str = ""
    notes: str = ""

    def __post_init__(self) -> None:
        if not self.spdx or self.spdx != self.spdx.strip() or " " in self.spdx:
            raise ValueError(f"invalid SPDX identifier {self.spdx!r}")
        if not self.attribution:
            raise ValueError(f"licence {self.spdx}: attribution text is required")
        object.__setattr__(self, "redistribution", Redistribution(self.redistribution))

    @property
    def restricted(self) -> bool:
        return self.redistribution is Redistribution.RESTRICTED

    def detail(self) -> str:
        """One line for a provenance ``Source.detail``: ``licence <spdx> (<class>)``."""
        return f"licence {self.spdx} ({self.redistribution})"

    def __str__(self) -> str:
        return f"{self.spdx} ({self.redistribution}): {self.attribution}"


@runtime_checkable
class Licensed(Protocol):
    """Anything derived from datasets that knows their licences."""

    @property
    def licences(self) -> tuple[Licence, ...]: ...


def licences_of(obj: object) -> tuple[Licence, ...]:
    """The licences behind ``obj``, deduplicated, ordered by (redistribution class from
    most to least restrictive, SPDX id, attribution).

    Understood: :class:`Licensed` objects; layers with overrides on top (followed through
    their ``base``); mappings (e.g. a ``LayerSet`` or a dict of feature data) and other
    iterables of these. Objects without licences (synthetic layers, plain feature
    layers) contribute nothing.
    """
    found: set[Licence] = set()
    _collect(obj, found, set())
    return _sorted(found)


def _collect(obj: object, found: set[Licence], seen: set[int]) -> None:
    if id(obj) in seen or obj is None or isinstance(obj, str | bytes):
        return
    seen.add(id(obj))
    if isinstance(obj, Licence):
        found.add(obj)
        return
    if isinstance(obj, Licensed):
        found.update(obj.licences)
    base = getattr(obj, "base", None)
    if base is not None:
        _collect(base, found, seen)
    if isinstance(obj, Mapping):
        for value in obj.values():
            _collect(value, found, seen)
    elif isinstance(obj, list | tuple | set | frozenset):
        for value in obj:
            _collect(value, found, seen)


def _sorted(licences: Iterable[Licence]) -> tuple[Licence, ...]:
    return tuple(
        sorted(
            licences,
            key=lambda lic: (-_ORDER[lic.redistribution], lic.spdx, lic.attribution),
        )
    )


@dataclass(frozen=True, slots=True)
class LicenceReport:
    """Which licences apply to which named items of an export."""

    items: tuple[tuple[str, tuple[Licence, ...]], ...]
    """``(name, licences)`` per item, sorted by name."""

    @property
    def licences(self) -> tuple[Licence, ...]:
        """Every licence involved (ordered as by :func:`licences_of`)."""
        return _sorted({lic for _, lics in self.items for lic in lics})

    @property
    def redistribution(self) -> Redistribution:
        """The most restrictive class involved (``free`` if nothing is licensed)."""
        lics = self.licences
        return lics[0].redistribution if lics else Redistribution.FREE

    @property
    def restricted(self) -> tuple[str, ...]:
        """Names of the items that include restricted data."""
        return tuple(name for name, lics in self.items if any(lic.restricted for lic in lics))

    def text(self) -> str:
        """A human-readable summary: attributions to show, then per-item licences."""
        lines = ["Data licences (most restrictive first):"]
        for lic in self.licences:
            lines.append(f"- {lic.spdx} [{lic.redistribution}] {lic.attribution}")
            if lic.notes:
                lines.append(f"    note: {lic.notes}")
        lines.append("Items:")
        for name, lics in self.items:
            spdx = ", ".join(lic.spdx for lic in lics) or "(no licensed data)"
            lines.append(f"- {name}: {spdx}")
        return "\n".join(lines)


class RestrictedDataWarning(UserWarning):
    """An export includes data whose licence restricts redistribution."""


class RestrictedDataError(ValueError):
    """An export includes restricted data and the caller asked for a strict check."""


def licence_report(items: Mapping[str, object]) -> LicenceReport:
    """The licences behind each named item (a layer, a ``LayerSet``, feature data...)."""
    return LicenceReport(tuple((name, licences_of(items[name])) for name in sorted(items)))


def check_export(items: Mapping[str, object], *, strict: bool = False) -> LicenceReport:
    """Check that ``items`` may be exported (written out and shared).

    Returns the :func:`licence_report`. If any item includes data with a ``restricted``
    licence, warns with :class:`RestrictedDataWarning` naming the items and the terms, or
    raises :class:`RestrictedDataError` if ``strict``.
    """
    report = licence_report(items)
    if report.restricted:
        terms = "; ".join(
            f"{lic.spdx}: {lic.notes or lic.url}" for lic in report.licences if lic.restricted
        )
        message = (
            f"export includes redistribution-restricted data in {list(report.restricted)} ({terms})"
        )
        if strict:
            raise RestrictedDataError(message)
        warnings.warn(message, RestrictedDataWarning, stacklevel=2)
    return report
