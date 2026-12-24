"""The p7-width variants of ``scripts/p7_burn.py`` (``docs/p7-width.md`` §3): the width
``h_i`` on, ``k²`` scaled through ``upsilon`` only, the earlier variants unchanged."""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import p7_burn  # noqa: E402
from eranshahr.engine.system import param  # noqa: E402


def _stock(variant: str) -> tuple[bool, float, float, float]:
    sc, _ = p7_burn.scenario(variant)
    ip = sc.options.cropland.intensity
    st = ip.stock
    return (
        bool(ip.width),
        float(param(st.efficiency)),
        float(param(st.upkeep)),
        float(param(st.reversion)),
    )


def test_width_variant_is_yield_with_width() -> None:
    w0, e0, d0, r0 = _stock("yield")
    w1, e1, d1, r1 = _stock("width")
    assert (w0, w1) == (False, True)
    assert (e1, d1, r1) == (e0, d0, r0)
    s0 = dict(p7_burn.VARIANTS["yield"])
    s1 = {k: v for k, v in p7_burn.VARIANTS["width"].items() if k != "width"}
    assert s0 == s1


@pytest.mark.parametrize(("variant", "f"), [("width-k2x2", 2.0), ("width-k2x4", 4.0),
                                       ("width-k2x6.4", 6.4)])  # fmt: skip
def test_k2_scales_upsilon_only(variant: str, f: float) -> None:
    _, e0, d0, r0 = _stock("width")
    w, e, d, r = _stock(variant)
    assert w
    assert (d, r) == (d0, r0)  # τ_s = 1/(κ δ_c) unchanged
    assert e == pytest.approx(f * e0, rel=1e-15)
    k2 = e / (r * d**2)
    assert k2 == pytest.approx(f * p7_burn_k2_base(), rel=1e-12)
    _, changes = p7_burn.scenario(variant)
    assert changes["k2_factor"] == f


def p7_burn_k2_base() -> float:
    import p7_cap

    return float(p7_cap.A2_PER_DENSITY)


def test_earlier_variants_unchanged() -> None:
    _, e, d, r = _stock("theta-both")
    assert e / (r * d**2) == pytest.approx(p7_burn_k2_base(), rel=1e-12)
    _, changes = p7_burn.scenario("yield")
    assert "k2_factor" not in changes
    assert "roots_yield" not in changes


def test_roots_variant_sets_the_roots_yield_only(monkeypatch: pytest.MonkeyPatch) -> None:
    from eranshahr.systems.livelihoods_world import WorldLandParams

    real, changes0 = p7_burn._WIN_SCENARIO("infield-g", {})

    class Fake:  # the window scenario without its inputs: only the production params
        options = real.options

        def system_params(self, p: object) -> dict[str, object]:
            return {"production": _Prod(WorldLandParams())}

    monkeypatch.setattr(p7_burn, "_WIN_SCENARIO", lambda cap, vital: (Fake, dict(changes0)))
    sc, changes = p7_burn.scenario("width-roots2")
    base, _ = p7_burn.scenario("width")
    assert changes["roots_yield"] == 0.20
    p = sc().system_params(None)["production"].world
    q = base().system_params(None)["production"].world
    assert float(param(p.roots_yield)) == 0.20
    assert float(param(q.roots_yield)) == 0.12
    assert q.yield_ramp is not None
    assert dataclasses.replace(p, roots_yield=q.roots_yield) == q


@dataclasses.dataclass(frozen=True)
class _Prod:
    world: object


ACCT_KEYS = {"land_once", "inhabited_only", "pooled", "choice_m"}


@pytest.mark.parametrize(
    ("variant", "on"),
    [("acct", {"land_once", "inhabited_only", "pooled"}), ("acct-area", {"land_once"}),
     ("acct-burn", {"inhabited_only", "pooled"}),
     ("acct-m4", {"land_once", "inhabited_only", "pooled", "choice_m"})],
)  # fmt: skip
def test_acct_variants_are_know_with_the_fixes(variant: str, on: set[str]) -> None:
    """docs/p7-acct.md: each acct variant is ``know`` with only its fixes switched on."""
    spec = p7_burn.VARIANTS[variant]
    assert {k: v for k, v in spec.items() if k not in ACCT_KEYS} == p7_burn.VARIANTS["know"]
    assert set(spec) & ACCT_KEYS == on
    ref, _ = p7_burn.scenario("know")
    sc, _ = p7_burn.scenario(variant)
    ip0, ip = ref.options.cropland.intensity, sc.options.cropland.intensity
    assert ip.land_once == ("land_once" in on)
    assert ip.inhabited_only == ("inhabited_only" in on)
    assert ip.fallow.pooled == ("pooled" in on)
    assert float(param(ip.choice_exponent)) == (4.0 if "choice_m" in on else 1.0)
    rest = dataclasses.replace(ip, land_once=False, inhabited_only=False, choice_exponent=1.0,
                               fallow=dataclasses.replace(ip.fallow, pooled=False))  # fmt: skip
    assert rest == ip0
    assert sc.options.crop_knowledge == ref.options.crop_knowledge
    assert sc.options.tool_knowledge == ref.options.tool_knowledge


def test_acct_h_is_acct_with_the_hunters_on_the_fallow() -> None:
    """docs/p7-fix1.md: ``acct-h`` is ``acct`` with ``forage_fallow`` = 1 only (no non-farm
    land: ``nu_s`` = 0 and ``lf_net`` = ``lf``), the same options as swidA's ``swH``."""
    spec = p7_burn.VARIANTS["acct-h"]
    assert spec == {**p7_burn.VARIANTS["acct"], "hunt": 1.0}
    assert spec == p7_burn.VARIANTS["swH"]
    ref, _ = p7_burn.scenario("acct")
    sc, changes = p7_burn.scenario("acct-h")
    ip0, ip = ref.options.cropland.intensity, sc.options.cropland.intensity
    assert ip0.forage_fallow is None
    assert ip.forage_fallow == 1.0
    assert dataclasses.replace(ip, forage_fallow=None) == ip0
    assert sc.options.cropland.non_farm is None
    assert dataclasses.replace(sc.options.cropland, intensity=ip0) == ref.options.cropland
    assert changes["swida"] == {"hunt": 1.0}
