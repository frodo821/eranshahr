from typing import ClassVar

import numpy as np

from eranshahr.core.provenance import SourceKind
from eranshahr.core.time import Interval, ce
from eranshahr.core.uncertain import Param, Uniform
from eranshahr.layers import ConstantLayer, LayerSet, Override
from eranshahr.layers.base import Points
from eranshahr.scenario import Params, Scenario

POINTS = np.array([[-1.0, 0.0], [1.0, 0.0]])


def base_layers() -> LayerSet:
    return LayerSet.of(
        ConstantLayer("precipitation", 300.0, kind=SourceKind.HISTORICAL, source="CHELSA"),
        ConstantLayer("soil", 1.0),
    )


def west(_t: float, p: Points) -> np.ndarray:
    return p[:, 0] < 0


class Baseline(Scenario):
    params: ClassVar[dict[str, Param]] = {"drought_factor": 1.0, "yield_bonus": 0.0}


class Drought(Baseline):
    params: ClassVar[dict[str, Param]] = {"drought_factor": Uniform(0.6, 0.9)}

    def layers(self, base: LayerSet, p: Params) -> LayerSet:
        return (
            super()
            .layers(base, p)
            .override(
                "precipitation",
                Override.scale(
                    "drought", p["drought_factor"], where=west, when=Interval(ce(300), ce(330))
                ),
            )
        )


class DroughtAndBetterSoil(Drought):
    def layers(self, base: LayerSet, p: Params) -> LayerSet:
        return super().layers(base, p).override("soil", Override.set("irrigation", 1.5))


def test_params_merge_along_inheritance() -> None:
    merged = Drought.all_params()
    assert merged["yield_bonus"] == 0.0
    assert merged["drought_factor"] == Uniform(0.6, 0.9)


def test_baseline_leaves_layers_untouched() -> None:
    run = Baseline().realize(base_layers(), seed=0)
    np.testing.assert_allclose(run.layers["precipitation"].values(ce(310), POINTS), [300, 300])


def test_variant_states_only_its_difference() -> None:
    run = Drought().realize(base_layers(), seed=0)
    factor = run.params["drought_factor"]
    assert 0.6 <= factor < 0.9

    s = run.layers["precipitation"].sample(ce(310), POINTS)
    np.testing.assert_allclose(s.values, [300 * factor, 300])
    assert [src.name for src in s.provenance_at(0).chain] == ["CHELSA", "drought"]


def test_inherited_overrides_stack() -> None:
    run = DroughtAndBetterSoil().realize(base_layers(), seed=0)
    assert run.layers["soil"].values(ce(310), POINTS)[0] == 1.5
    assert run.layers["precipitation"].values(ce(310), POINTS)[0] < 300


def test_realization_is_reproducible_and_seed_dependent() -> None:
    a = Drought().realize(base_layers(), seed=11)
    b = Drought().realize(base_layers(), seed=11)
    assert a.params == b.params
    factors = {Drought().realize(base_layers(), seed=s).params["drought_factor"] for s in range(10)}
    assert len(factors) > 1


def test_adding_a_parameter_does_not_change_other_draws() -> None:
    class DroughtWithMore(Drought):
        params: ClassVar[dict[str, Param]] = {"plague_severity": Uniform(0, 1)}

    before = Drought().realize(base_layers(), seed=5).params["drought_factor"]
    after = DroughtWithMore().realize(base_layers(), seed=5).params["drought_factor"]
    assert before == after


def test_fingerprint_identifies_the_assumptions() -> None:
    assert Drought.fingerprint() == Drought.fingerprint()
    assert Drought.fingerprint() != Baseline.fingerprint()
    assert DroughtAndBetterSoil.fingerprint() != Drought.fingerprint()

    run = Drought().realize(base_layers(), seed=3)
    assert run.fingerprint == Drought.fingerprint()
    assert run.scenario.endswith("Drought")
    assert run.seed == 3
