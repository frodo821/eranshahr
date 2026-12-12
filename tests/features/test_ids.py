"""Feature IDs are deterministic, validated, and independent of process state."""

import subprocess
import sys

import pytest

from eranshahr.features.ids import (
    FeatureId,
    derived_id,
    feature_id,
    geometry_salt,
    is_derived,
    key_of,
    namespace_of,
    next_id,
    parse_id,
)


def test_author_ids() -> None:
    assert feature_id("polity", "sasanian") == "polity:sasanian"
    assert feature_id("city", 7) == "city:7"
    fid = feature_id("road", "royal-road.west_1")
    assert namespace_of(fid) == "road"
    assert key_of(fid) == "royal-road.west_1"
    assert not is_derived(fid)


@pytest.mark.parametrize(
    ("namespace", "key"),
    [("Polity", "x"), ("1city", "x"), ("city", ""), ("city", "a:b"), ("city", "a b"), ("city", -1)],
)
def test_invalid_author_ids(namespace: str, key: str | int) -> None:
    with pytest.raises(ValueError, match=r"invalid|non-negative"):
        feature_id(namespace, key)


def test_bool_key_rejected() -> None:
    with pytest.raises(TypeError):
        feature_id("city", True)


def test_derived_ids_are_pure_and_order_independent() -> None:
    a, b = feature_id("polity", "a"), feature_id("polity", "b")
    m1 = derived_id((a, b), "merge")
    assert m1 == derived_id([b, a, a], "merge")
    assert is_derived(m1)
    assert namespace_of(m1) == "polity"
    assert parse_id(m1) == m1
    s0, s1 = derived_id(a, "split", 0), derived_id(a, "split", 1)
    assert len({m1, s0, s1}) == 3
    assert derived_id(a, "split", 0, salt="300.0") != s0
    assert derived_id(a, "split", 0, namespace="province") != s0


def test_derived_ids_are_stable_across_processes() -> None:
    code = (
        "from eranshahr.features.ids import derived_id, feature_id;"
        "print(derived_id((feature_id('polity','a'), feature_id('polity','b')), 'merge'))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout.strip()
    assert out == derived_id((FeatureId("polity:a"), FeatureId("polity:b")), "merge")
    # pinned: changing the derivation would silently break saved label tables and outputs
    assert out == "polity:~68a1302447751ff3"


def test_geometry_salt_is_pinned_and_sign_of_zero_blind() -> None:
    path = [[0.0, 0.0], [1.5, -2.0]]
    assert geometry_salt(path) == "3599e73eab66a0fa"
    assert geometry_salt([[-0.0, 0.0], [1.5, -2.0]]) == geometry_salt(path)
    assert geometry_salt([[0.0, 0.0], [1.5, -2.5]]) != geometry_salt(path)
    a = feature_id("polity", "a")
    assert derived_id(a, "split", 0, salt=geometry_salt(path)) != derived_id(a, "split", 0)
    with pytest.raises(ValueError, match="shape"):
        geometry_salt([1.0, 2.0])


def test_derived_id_validation() -> None:
    a, c = feature_id("polity", "a"), feature_id("city", "c")
    with pytest.raises(ValueError, match="namespace"):
        derived_id((a, c), "merge")
    assert namespace_of(derived_id((a, c), "link", namespace="link")) == "link"
    with pytest.raises(ValueError, match="operation"):
        derived_id(a, "Split")
    with pytest.raises(ValueError, match="parent"):
        derived_id([], "merge")
    with pytest.raises(ValueError, match="invalid feature id"):
        derived_id(FeatureId("nonsense"), "merge")


def test_next_id_fills_the_smallest_gap() -> None:
    taken = {"city:0", "city:1", "city:3", "city:x", "polity:2"}
    assert next_id("city", taken) == "city:2"
    assert next_id("polity", taken) == "polity:0"
    assert next_id("road", []) == "road:0"
