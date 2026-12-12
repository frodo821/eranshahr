import numpy as np
import pytest

from eranshahr.core.rng import RngStreams
from eranshahr.core.uncertain import (
    Choice,
    LogNormal,
    Normal,
    Triangular,
    Uncertain,
    Uniform,
    realize,
)

DISTRIBUTIONS: list[Uncertain] = [
    Uniform(0.6, 0.9),
    Normal(10.0, 2.0),
    LogNormal(50_000, 0.5),
    Triangular(0.0, 1.0, 3.0),
    Choice((1.0, 2.0, 3.0), (0.2, 0.3, 0.5)),
]


@pytest.mark.parametrize("dist", DISTRIBUTIONS, ids=lambda d: type(d).__name__)
def test_same_seed_draws_the_same_value(dist: Uncertain) -> None:
    a = realize(dist, RngStreams(3).stream("param", "x"))
    b = realize(dist, RngStreams(3).stream("param", "x"))
    assert a == b


@pytest.mark.parametrize("dist", DISTRIBUTIONS, ids=lambda d: type(d).__name__)
def test_seeds_vary_the_draw(dist: Uncertain) -> None:
    draws = {realize(dist, RngStreams(seed).stream("param", "x")) for seed in range(20)}
    assert len(draws) > 1


def test_fixed_values_pass_through() -> None:
    rng = RngStreams(0).stream("p")
    assert realize(3, rng) == 3.0
    assert realize(0.25, rng) == 0.25


def test_uniform_stays_in_bounds() -> None:
    rng = RngStreams(0).stream("p")
    draws = np.array([Uniform(0.6, 0.9).draw(rng) for _ in range(2000)])
    assert draws.min() >= 0.6
    assert draws.max() < 0.9


def test_lognormal_median_matches() -> None:
    rng = RngStreams(0).stream("p")
    draws = np.array([LogNormal(50_000, 0.5).draw(rng) for _ in range(20_000)])
    assert np.median(draws) == pytest.approx(50_000, rel=0.03)


def test_choice_respects_weights() -> None:
    rng = RngStreams(0).stream("p")
    draws = [Choice((1.0, 2.0), (0.0, 1.0)).draw(rng) for _ in range(100)]
    assert set(draws) == {2.0}


@pytest.mark.parametrize(
    "make",
    [
        lambda: Uniform(1, 0),
        lambda: Normal(0, -1),
        lambda: LogNormal(0, 1),
        lambda: LogNormal(1, -1),
        lambda: Triangular(0, 2, 1),
        lambda: Triangular(1, 1, 1),
        lambda: Choice(()),
        lambda: Choice((1.0,), (1.0, 2.0)),
        lambda: Choice((1.0, 2.0), (0.0, 0.0)),
    ],
)
def test_rejects_invalid_parameters(make: object) -> None:
    with pytest.raises(ValueError):  # noqa: PT011 - each case has its own message
        make()  # type: ignore[operator]
