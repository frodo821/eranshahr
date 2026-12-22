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
