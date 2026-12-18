"""The global model mode's parameters (G6, no data): the distance fixes (G6 fix 1,
``docs/g6-expansion-diagnosis.md`` §11) are on in ``WorldModelled`` only, each selectable;
the regional scenarios keep the P6d.2 rules."""

from __future__ import annotations


def test_the_distance_fixes_are_on_in_the_world_model_only() -> None:
    from scenarios.sasanian_borders import ONSET_PARAMS
    from scenarios.world_model import WORLD_ONSET_PARAMS, WorldModelled, world_model_params

    m = WorldModelled.model_params
    assert m.front_balance
    assert m.supply_integration
    assert m == world_model_params()
    for key in ("front_balance", "supply_integration", "integration_years"):
        assert key not in ONSET_PARAMS
        assert key not in WORLD_ONSET_PARAMS
    a = world_model_params(supply_integration=False)
    b = world_model_params(front_balance=False)
    assert a.front_balance
    assert not a.supply_integration
    assert b.supply_integration
    assert not b.front_balance
    none = world_model_params(False, False)
    assert not none.front_balance
    assert not none.supply_integration
    assert world_model_params(integration_years=10.0).integration_years == 10.0
    for key in ("holding_capacity", "holding_resistance"):
        assert key not in ONSET_PARAMS
        assert key not in WORLD_ONSET_PARAMS


def test_herder_mobilisation_is_on_in_the_world_model_only() -> None:
    """G6 fix 2 (§14): ``WorldModelled`` turns on herder mobilisation through the polity
    system's parameters; the default ``PolityParams`` (regional scenarios, G5) is off."""
    from eranshahr.systems import PolityParams, PolitySystem
    from eranshahr.systems.common import LIVELIHOODS, MILITARY_GRAIN
    from scenarios.world_model import WORLD_HERDER_PARAMS, WorldModelled

    assert PolityParams().herder_mobilization is None
    off = PolitySystem()
    assert LIVELIHOODS not in off.optional
    assert MILITARY_GRAIN not in off.outputs
    assert {k: WorldModelled.herder_params[k] for k in WORLD_HERDER_PARAMS} == WORLD_HERDER_PARAMS
    on = PolitySystem(PolityParams(**WORLD_HERDER_PARAMS))
    assert on.params.herder_mobilization == 0.1
    assert LIVELIHOODS in on.optional
    assert MILITARY_GRAIN in on.outputs


def test_holding_b3x_is_the_world_model_default() -> None:
    """G6 fix 3 (owner's decision 2026-12-18): ``WorldModelled`` holds new land in the form
    B3' (``WORLD_HOLDING_PARAMS``, with its diagnostic tables and the polity system's
    ``mobilizable``), the costs off; ``WorldModelledPreHolding`` and
    ``world_model_params(holding=False)`` are the model before; the regional defaults are
    off."""
    import dataclasses

    from eranshahr.systems import BorderModelParams, PolityParams
    from scenarios.world_model import (
        WORLD_HERDER_PARAMS,
        WORLD_HOLDING_PARAMS,
        WORLD_HOLDING_POLITY_PARAMS,
        WORLD_ONSET_PARAMS,
        WorldModelled,
        WorldModelledPreHolding,
        world_model_params,
    )

    m = WorldModelled.model_params
    for key in WORLD_HOLDING_PARAMS:
        assert getattr(m, key) is True
        assert getattr(BorderModelParams(), key) is False
    assert m.holding_record
    assert not m.holding_taxation
    assert not m.holding_garrison
    assert not m.holding_mobilization
    assert WorldModelled.herder_params == {**WORLD_HERDER_PARAMS, **WORLD_HOLDING_POLITY_PARAMS}
    assert not PolityParams().mobilizable
    off = world_model_params(holding=False)
    assert off == BorderModelParams(
        **{**WORLD_ONSET_PARAMS, "front_balance": True, "supply_integration": True}
    )
    assert WorldModelledPreHolding.model_params == off
    assert WorldModelledPreHolding.herder_params == WORLD_HERDER_PARAMS
    assert dataclasses.replace(off, **WORLD_HOLDING_PARAMS, holding_record=True) == m


def test_saved_variants_pin_their_models() -> None:
    """Every ``scripts/g6_run.py`` variant from before 2026-12-18 keeps its model: the old
    default (``ab+herd``) is the model without holding, ``hold-b3x`` is the new default."""
    import sys
    from pathlib import Path

    scripts = str(Path(__file__).resolve().parents[2] / "scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    import g6_run
    from scenarios.world_model import WorldModelled, WorldModelledPreHolding

    v = g6_run.VARIANTS
    assert v["default"] is WorldModelled
    assert v["ab+herd"] is WorldModelledPreHolding
    assert v["hold-b3x"].model_params == WorldModelled.model_params
    assert v["hold-b3x"].herder_params == WorldModelled.herder_params
    for key, cls in v.items():
        if key == "default":
            continue
        assert issubclass(cls, WorldModelledPreHolding), key
    assert not v["hold-base"].model_params.holding_resistance
    assert "mobilizable" not in v["hold-base"].herder_params
    assert not v["ab"].model_params.holding_capacity
    assert not v["ab+herd+area"].model_params.holding_capacity
