import pytest

from eranshahr.core.time import Interval, bce, ce, label


def test_astronomical_numbering_has_no_gap_at_the_era_boundary() -> None:
    assert bce(1) == 0
    assert bce(2) == -1
    assert ce(1) == 1
    assert ce(1) - bce(1) == 1


def test_sasanian_span_duration() -> None:
    # Ardashir's victory (224 CE) to the death of Yazdegerd III (651 CE).
    assert ce(651) - ce(224) == 427


@pytest.mark.parametrize(
    ("t", "expected"),
    [(bce(225), "225 BCE"), (bce(1), "1 BCE"), (ce(1), "1 CE"), (ce(651) + 0.5, "651 CE")],
)
def test_label(t: float, expected: str) -> None:
    assert label(t) == expected


def test_label_of_a_fraction_into_a_bce_year() -> None:
    assert label(bce(225) + 0.5) == "225 BCE"


@pytest.mark.parametrize("bad", [0, -3])
def test_era_years_start_at_one(bad: int) -> None:
    with pytest.raises(ValueError, match="start at 1"):
        bce(bad)
    with pytest.raises(ValueError, match="start at 1"):
        ce(bad)


def test_interval_is_half_open() -> None:
    span = Interval(bce(600), bce(500))
    assert bce(600) in span
    assert bce(501) in span
    assert bce(500) not in span
    assert span.duration == 100


def test_interval_rejects_reversed_bounds() -> None:
    with pytest.raises(ValueError, match="after end"):
        Interval(ce(10), ce(5))
