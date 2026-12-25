"""The growing period from monthly climate (``eranshahr.systems.growing``)."""

from __future__ import annotations

import numpy as np
import pytest

from eranshahr.systems.growing import (
    DAYS_IN_MONTH,
    day_length,
    growing_period,
    thornthwaite_pet,
)


def test_day_length() -> None:
    d = day_length([0.0, 60.0])
    assert d.shape == (12, 2)
    np.testing.assert_allclose(d[:, 0], 12.0, atol=1e-9)  # the equator
    assert d[5, 1] > 18.0 > 6.0 > d[11, 1]  # June long, December short at 60°N
    assert day_length([-60.0])[5, 0] == pytest.approx(d[11, 1], abs=0.3)


def test_thornthwaite_constants() -> None:
    """16 (10 T / I)^a mm per 30 days of 12 hours; ``I`` over the months above 0 °C."""
    t = np.full(12, 20.0)
    heat = 12 * (20.0 / 5.0) ** 1.514
    a = 6.75e-7 * heat**3 - 7.71e-5 * heat**2 + 1.792e-2 * heat + 0.49239
    want = 16.0 * (10 * 20.0 / heat) ** a * DAYS_IN_MONTH / 30.0  # equator: 12-hour days
    np.testing.assert_allclose(thornthwaite_pet(t, 0.0)[:, 0], want, rtol=1e-9)
    cold = thornthwaite_pet(np.array([-5.0] * 6 + [10.0] * 6), 50.0)[:, 0]
    assert np.all(cold[:6] == 0.0)
    assert np.all(cold[6:] > 0.0)


def test_growing_period_rule() -> None:
    wet = growing_period(np.full(12, 25.0), np.full(12, 300.0), 0.0)
    assert wet[0] == 365.0
    dry = growing_period(np.full(12, 25.0), np.zeros(12), 0.0)
    assert dry[0] == 0.0
    cold = growing_period(np.full(12, 3.0), np.full(12, 300.0), 0.0)
    assert cold[0] == 0.0  # no month above 5 °C
    # half the year wet: the wet months and the months the stored 100 mm carries
    p = np.array([300.0] * 6 + [0.0] * 6)
    t = np.full(12, 25.0)
    base = growing_period(t, p, 0.0, storage=0.0)[0]
    assert base == DAYS_IN_MONTH[:6].sum()
    assert growing_period(t, p, 0.0)[0] > base
    with pytest.raises(ValueError, match="12"):
        growing_period(np.zeros(11), np.zeros(11), 0.0)
