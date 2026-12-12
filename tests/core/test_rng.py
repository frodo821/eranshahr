import numpy as np
import pytest

from eranshahr.core.rng import RngStreams


def test_same_seed_and_key_give_the_same_sequence() -> None:
    a = RngStreams(42).stream("demography").random(5)
    b = RngStreams(42).stream("demography").random(5)
    np.testing.assert_array_equal(a, b)


def test_different_keys_give_different_sequences() -> None:
    streams = RngStreams(42)
    assert not np.array_equal(
        streams.stream("demography").random(5), streams.stream("trade").random(5)
    )


def test_different_seeds_give_different_sequences() -> None:
    a = RngStreams(1).stream("demography").random(5)
    b = RngStreams(2).stream("demography").random(5)
    assert not np.array_equal(a, b)


def test_a_stream_does_not_depend_on_other_streams_being_used() -> None:
    lone = RngStreams(7).stream("trade").random(5)

    busy = RngStreams(7)
    busy.stream("demography").random(1000)
    busy.stream("param", "x").random(3)
    np.testing.assert_array_equal(busy.stream("trade").random(5), lone)


def test_key_parts_are_not_ambiguous_when_joined() -> None:
    streams = RngStreams(0)
    assert not np.array_equal(
        streams.stream("ab", "c").random(3), streams.stream("a", "bc").random(3)
    )


def test_rejects_bad_arguments() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        RngStreams(-1)
    with pytest.raises(ValueError, match="at least one part"):
        RngStreams(0).stream()
