"""Where a value came from: its origin and every assumption applied on top of it."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class SourceKind(StrEnum):
    HISTORICAL = "historical"
    """Loaded from a historical dataset."""
    SYNTHETIC = "synthetic"
    """Defined in code as a base value (a constant, an analytic function)."""
    OVERRIDE = "override"
    """Replaced by a scenario's assumption."""
    INTERVENTION = "intervention"
    """Replaced at run time by an intervention."""
    MODEL = "model"
    """Computed by a system (a model) during a run, e.g. a border moved by a war model."""


@dataclass(frozen=True, slots=True)
class Source:
    kind: SourceKind
    name: str
    detail: str = ""

    def __str__(self) -> str:
        text = f"{self.kind}:{self.name}"
        return f"{text} ({self.detail})" if self.detail else text


@dataclass(frozen=True, slots=True)
class Provenance:
    """An origin followed by the modifications applied to it, oldest first."""

    chain: tuple[Source, ...]

    def __post_init__(self) -> None:
        if not self.chain:
            raise ValueError("a provenance needs at least an origin")

    @classmethod
    def of(cls, source: Source) -> Provenance:
        return cls((source,))

    def then(self, source: Source) -> Provenance:
        return Provenance((*self.chain, source))

    @property
    def origin(self) -> Source:
        return self.chain[0]

    @property
    def latest(self) -> Source:
        return self.chain[-1]

    @property
    def is_modified(self) -> bool:
        return len(self.chain) > 1

    def __str__(self) -> str:
        return " -> ".join(str(s) for s in self.chain)
