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
    assert WorldModelled.herder_params == WORLD_HERDER_PARAMS
    on = PolitySystem(PolityParams(**WORLD_HERDER_PARAMS))
    assert on.params.herder_mobilization == 0.1
    assert LIVELIHOODS in on.optional
    assert MILITARY_GRAIN in on.outputs
