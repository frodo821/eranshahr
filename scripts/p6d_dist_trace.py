"""Diagnostic tables for ``scripts/p6d_dist.py``: :class:`ModelledOnset` traced.

The border model of :class:`ModelledOnsetTraced` only *records* more than the model's own
tables; it changes nothing it computes (checked by ``scripts/p6d_dist.py --check``: the
traced members' borders equal the stored ``ModelledOnset`` members'):

- ``war_trace`` (``t``, ``war``): for each war checked for peace in a year, its sides,
  the war score ``s`` of side a (§13.2), each side's material exhaustion ``X`` (the
  polity's, §13.19) and the political weariness of this war (``war_weariness``);
- ``unit_people`` (``t``, ``unit``): last year's population of each unit (the units ceded
  at a peace are weighed by it).
"""

from __future__ import annotations

from collections.abc import Sequence
from types import MappingProxyType
from typing import Any

from eranshahr.engine.output import TableSpec
from eranshahr.engine.system import SystemContext
from eranshahr.state.borders import PolityState
from eranshahr.state.polity import War
from eranshahr.systems.border_model import BorderModel
from eranshahr.systems.common import POPULATION
from scenarios.sasanian_borders import (
    ModelledOnset,
    ModelledOnsetWearyFull,
    ModelledOnsetWearyStake,
    ModelledOnsetWearyTerms,
)

__all__ = [
    "ModelledOnsetTraced",
    "ModelledOnsetWearyFullTraced",
    "ModelledOnsetWearyStakeTraced",
    "ModelledOnsetWearyTermsTraced",
    "TracedBorderModel",
]


class TracedBorderModel(BorderModel):
    """:class:`BorderModel` with the ``war_trace`` and ``unit_people`` tables."""

    tables = MappingProxyType(
        {
            **BorderModel.tables,
            "war_trace": TableSpec(("t", "war")),
            "unit_people": TableSpec(("t", "unit")),
        }
    )

    def model_changes(self, ctx: SystemContext, state: PolityState) -> list[Any]:
        for u, n in self._unit_totals(ctx, state, POPULATION).items():
            ctx.record("unit_people", unit=str(u), people=n)
        return super().model_changes(ctx, state)

    def _early_peace(self, ctx: SystemContext, w: War, state: PolityState) -> Any:
        if w.active(ctx.t) and set(w.sides) <= set(state.active):
            a, b = w.sides
            ctx.record(
                "war_trace",
                war=w.name,
                a=str(a),
                b=str(b),
                score=self._war_score(ctx, state, w)[0],
                material_a=self.exhaustion(a),
                material_b=self.exhaustion(b),
                political_a=self.war_exhaustion(a, w.name),
                political_b=self.war_exhaustion(b, w.name),
            )
        return super()._early_peace(ctx, w, state)


class ModelledOnsetTraced(ModelledOnset):
    """:class:`ModelledOnset` whose border model records the diagnostic tables."""

    def systems(self, p: Any) -> Sequence[Any]:
        out = list(super().systems(p))
        if self.area is None:
            return out
        assert isinstance(out[0], BorderModel)
        out[0] = TracedBorderModel(
            self.border_params(p),
            plan=self.history().plan(p),
            until=self.until,
            suppress=self.suppress,
        )
        return out


class ModelledOnsetWearyTermsTraced(ModelledOnsetTraced):
    """:class:`~scenarios.sasanian_borders.ModelledOnsetWearyTerms` traced (§13.21)."""

    model_params = ModelledOnsetWearyTerms.model_params


class ModelledOnsetWearyStakeTraced(ModelledOnsetTraced):
    """:class:`~scenarios.sasanian_borders.ModelledOnsetWearyStake` traced (§13.23)."""

    model_params = ModelledOnsetWearyStake.model_params


class ModelledOnsetWearyFullTraced(ModelledOnsetTraced):
    """:class:`~scenarios.sasanian_borders.ModelledOnsetWearyFull` traced (§13.24)."""

    model_params = ModelledOnsetWearyFull.model_params
