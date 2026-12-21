"""The diagnostic overrides of the carrying-capacity study (``docs/p7-cap.md``): the
intensification cap (``ProductionParams.intensity_cap``) and the arable scale
(``CroplandParams.arable_scale``). Both are off by default."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from systems_support import make_world, uniform_population

from eranshahr.engine import Simulation
from eranshahr.layers import ConstantLayer
from eranshahr.mesh.spec import rectangle_mesh
from eranshahr.systems import ProductionParams, ProductionSystem
from eranshahr.systems.common import LIVELIHOODS, POPULATION
from eranshahr.systems.cropland import CROPLAND, CroplandParams
from eranshahr.systems.livelihoods_world import WORLD_LIVELIHOODS, WorldLandParams
from eranshahr.systems.production import (
    factor_shares,
    food_capacity,
    output,
    subsistence_population,
)

H = 100_000.0
NAMES = [lv.name for lv in WORLD_LIVELIHOODS]
CROPS = [i for i, lv in enumerate(WORLD_LIVELIHOODS) if lv.labour_days is not None]
FIXED = tuple(0.5 if n in ("rain", "stream") else 0.0 for n in NAMES)


def world(**values: float) -> Any:
    mesh = rectangle_mesh((0.0, 0.0, 6 * H, 2 * H), 6, 2)
    kw: dict[str, Any] = {"cropland_fraction": 0.0, **values}
    return make_world(mesh, layers=[ConstantLayer("elevation", 200.0)], **kw)


def run(years: float = 3.0, density: float = 200e-6, **kw: Any) -> Simulation:
    opts: dict[str, Any] = {
        "livelihoods": WORLD_LIVELIHOODS,
        "world": WorldLandParams(),
        "cropland": CroplandParams(),
        "labour_shares": FIXED,
    }
    opts.update(kw)
    w = world(land_fraction=0.5)
    sim = Simulation(w, [ProductionSystem(ProductionParams(**opts))], t0=0.0, t1=years, seed=0,
                     initial={POPULATION: uniform_population(w, density)})  # fmt: skip
    return sim.run()


def test_output_and_factor_shares_with_the_cap() -> None:
    lam = np.array([[100.0], [50.0]])
    ref = np.array([[10.0], [10.0]])
    a = np.array([0.5, 0.5])
    lab = np.array([[40.0], [5.0]])
    cap = np.array([2.0, np.inf])
    y = output(lam, ref, a, lab, cap)
    assert y[0, 0] == pytest.approx(100.0 * 2.0**0.5)
    assert y[1, 0] == pytest.approx(output(lam, ref, a, lab)[1, 0])
    sig = factor_shares(lam, ref, a, lab / 45.0, np.array([45.0]), cap)
    assert sig[0, 0] == 0.0
    assert sig[1, 0] == pytest.approx(1.0)


def test_subsistence_and_food_capacity_with_the_cap() -> None:
    """One crop, no other livelihood: with the cap at the reference the food is ``Λ`` and
    feeds ``Λ / need`` (the idle people included); uncapped it is G4's closed form."""
    need, sigma, a = 250.0, 0.1, 0.65
    lam, ref = np.array([[880.0 * 80.0]]), np.array([[80.0]])
    free = subsistence_population(lam, ref, np.array([a]), need, nonfarm=sigma)[0]
    assert free == pytest.approx(ref[0, 0] / 0.9 * (0.9 * 880.0 / need) ** (1 / a), rel=1e-6)
    capped = subsistence_population(lam, ref, np.array([a]), need, nonfarm=sigma,
                                    cap=np.array([1.0]))[0]  # fmt: skip
    assert capped == pytest.approx(lam[0, 0] / need, rel=1e-6)
    kf = food_capacity(lam, ref, np.array([a]), np.array([[1.0]]), np.array([200.0]), need,
                       nonfarm=sigma, steps=8, cap=np.array([1.0]))[0]  # fmt: skip
    assert kf == pytest.approx(lam[0, 0] / need, rel=1e-6)


def test_off_by_default_and_the_cap_in_a_run() -> None:
    base = run()
    again = run(intensity_cap=None)
    for name in ("population", CROPLAND):
        assert np.array_equal(np.asarray(base.state[name].value),
                              np.asarray(again.state[name].value))  # fmt: skip
    capped = run(intensity_cap=1.0)
    live = capped.state[LIVELIHOODS].value
    lam, ref = np.asarray(live.potential)[CROPS], np.asarray(live.reference)[CROPS]
    y = np.asarray(live.output)[CROPS]
    assert (y <= lam * (1.0 + 1e-12)).all()  # no output beyond the reference intensity
    lab = np.asarray(live.labour)[CROPS].sum(0)
    assert (lab > 2.0 * ref.sum(0)).all()  # the labour is there, it earns nothing more


def test_arable_scale() -> None:
    sim = run(cropland=CroplandParams(arable_scale=0.4))
    assert np.asarray(sim.state[CROPLAND].value) == pytest.approx(0.2)
    with pytest.raises(ValueError, match="arable_scale"):
        run(cropland=CroplandParams(arable_scale=1.5), years=1.0)


def test_the_cap_leaves_the_frontier_alone() -> None:
    """Below the arable bound more labour opens more land (not intensification): the cap
    only acts where the cropland is at the bound, so a sparse world grows the same."""
    free = run(years=30.0, density=2e-6, labour_shares=None)
    capped = run(years=30.0, density=2e-6, labour_shares=None, intensity_cap=1.0)
    c0 = np.asarray(free.state[CROPLAND].value)
    c1 = np.asarray(capped.state[CROPLAND].value)
    assert c0.max() < 0.5  # never at the bound
    assert c0.sum() > 0
    assert c1 == pytest.approx(c0, rel=1e-6)


def test_stock_step_relaxes_as_the_owner_equation() -> None:
    """``dA/dt = (upsilon/δ) n/A - κδA``: the equilibrium ``(1/δ) sqrt(upsilon n / κ)``, the exact
    relaxation of ``A²`` at the rate ``2κδ``, and a small explicit step agrees."""
    from eranshahr.systems.cropland import stock_step

    u, d, k = 2.64e-3, 165.0, 1.0 / (165.0 * 25.0)
    n = np.array([0.0, 4.0, 100.0])
    star = np.sqrt(u * n / k) / d
    far = stock_step(np.array([0.3, 0.0, 0.0]), n, u, d, k, dt=5000.0)
    assert far == pytest.approx(star, rel=1e-9, abs=1e-12)
    a0 = np.array([0.05, 0.05, 0.05])
    one = stock_step(a0, n, u, d, k, dt=1e-3)
    explicit = a0 + 1e-3 * ((u / d) * n / a0 - k * d * a0)
    assert one == pytest.approx(explicit, rel=1e-6)


def test_stock_cropland_in_a_run() -> None:
    from eranshahr.systems.cropland import StockParams

    sim = run(years=40.0, density=50e-6, labour_shares=None,
              cropland=CroplandParams(stock=StockParams()))  # fmt: skip
    c = np.asarray(sim.state[CROPLAND].value)
    assert (c > 0).all()
    assert (c <= 0.5 + 1e-12).all()


def test_plant_shares_maximise_the_food() -> None:
    """Equal ``a``: w_i ~ c_i^(1/(1-a)); a non-candidate gets 0; the optimum beats
    nearby feasible shares."""
    from eranshahr.systems.cropland import plant_shares

    c = np.array([[2.0, 1.0], [1.0, 0.0], [3.0, 5.0]])
    log_c = np.log(np.where(c > 0, c, 1.0))
    log_c[1, 1] = -np.inf
    a = np.array([0.5, 0.5, 0.5])
    w = plant_shares(log_c, a)
    closed = np.where(c > 0, c, 0.0) ** 2
    closed /= closed.sum(axis=0)
    assert w == pytest.approx(closed, rel=1e-9)
    a2 = np.array([0.3, 0.6, 0.45])
    w2 = plant_shares(np.log(c[:, :1]), a2)[:, 0]
    best = (c[:, 0] * w2**a2).sum()
    rng = np.random.default_rng(0)
    for _ in range(50):
        v = np.abs(w2 + rng.normal(0, 0.02, 3))
        v /= v.sum()
        assert (c[:, 0] * v**a2).sum() <= best + 1e-12
    assert plant_shares(np.full((2, 1), -np.inf), a[:2])[:, 0].tolist() == [0.0, 0.0]


def test_intensity_cropland_in_a_run() -> None:
    from eranshahr.systems.cropland import INTENSITY, IntensityParams

    ip = IntensityParams(thresholds={"paddy": 0.66})
    sim = run(years=20.0, density=50e-6, labour_shares=None,
              cropland=CroplandParams(intensity=ip))  # fmt: skip
    a = np.asarray(sim.state[INTENSITY].value)
    c = np.asarray(sim.state[CROPLAND].value)
    assert (a > 0).all()
    assert (c > 0).all()
    assert (c <= 0.5 * np.minimum(a, 1.0) + 1e-12).all()  # planted <= arable · clamp(A)


def test_intensity_leaves_the_foragers_their_land() -> None:
    """The crops' potentials come from all the arable land, the other livelihoods' from
    the land outside this year's cropland (as with the default rule)."""
    from eranshahr.systems.cropland import INTENSITY, IntensityParams

    sim = run(years=5.0, density=2e-6, labour_shares=None,
              cropland=CroplandParams(intensity=IntensityParams()))  # fmt: skip
    base = run(years=5.0, density=2e-6, labour_shares=None)
    assert INTENSITY in sim.state
    live, live0 = sim.state[LIVELIHOODS].value, base.state[LIVELIHOODS].value
    other = [i for i, lv in enumerate(WORLD_LIVELIHOODS) if lv.labour_days is None]
    crop, crop0 = np.asarray(sim.state[CROPLAND].value), np.asarray(base.state[CROPLAND].value)
    assert crop.max() < 0.01  # tiny fields in both
    assert crop0.max() < 0.01
    lam, lam0 = np.asarray(live.potential)[other], np.asarray(live0.potential)[other]
    assert lam == pytest.approx(lam0, rel=0.02)


def test_proportional_planting() -> None:
    """The owner's rule: ``w_i = p_i / Σ p`` with ``p_i ~ Λ_i clamp(A - g_i)``; the planted
    share of a node is ``Σ w_i σ_i <= 1`` of its arable land."""
    from eranshahr.systems.cropland import INTENSITY, IntensityParams

    with pytest.raises(ValueError, match="planting"):
        IntensityParams(planting="max")
    ip = IntensityParams(thresholds={"paddy": 0.66}, planting="proportional")
    sim = run(years=20.0, density=50e-6, labour_shares=None,
              cropland=CroplandParams(intensity=ip))  # fmt: skip
    a = np.asarray(sim.state[INTENSITY].value)
    c = np.asarray(sim.state[CROPLAND].value)
    assert (a > 0).all()
    assert (c > 0).all()
    assert (c <= 0.5 * np.minimum(a, 1.0) + 1e-12).all()
    opt = run(
        years=20.0,
        density=50e-6,
        labour_shares=None,
        cropland=CroplandParams(intensity=IntensityParams(thresholds={"paddy": 0.66})),
    )
    assert not np.array_equal(c, np.asarray(opt.state[CROPLAND].value))


def test_intensity_over_the_land() -> None:
    """``over="land"``: Ω is the ice-free land; without a slope layer all of it is gentle,
    so the cropland may reach the land share (0.5) and differs from the arable-part run
    only through Ω (here the same: no slope, no ice)."""
    from eranshahr.systems.cropland import IntensityParams

    with pytest.raises(ValueError, match="over"):
        IntensityParams(over="node")
    kw: dict[str, Any] = {"thresholds": {"paddy": 0.66}, "planting": "proportional"}
    land = run(years=20.0, density=50e-6, labour_shares=None,
               cropland=CroplandParams(intensity=IntensityParams(over="land", **kw)))  # fmt: skip
    arab = run(years=20.0, density=50e-6, labour_shares=None,
               cropland=CroplandParams(intensity=IntensityParams(**kw)))  # fmt: skip
    c, c0 = np.asarray(land.state[CROPLAND].value), np.asarray(arab.state[CROPLAND].value)
    assert c == pytest.approx(c0, rel=1e-12)
    assert (c > 0).all()


def test_upkeep_per_node() -> None:
    """``δ_c(x)``: a node with ``f`` times the upkeep settles at ``1/f`` the intensity."""
    from eranshahr.systems.cropland import IntensityParams, stock_step

    u, d, k = 0.0165, 165.0, 1.0 / (165.0 * 25.0)
    n = np.array([100.0, 100.0])
    far = stock_step(None, n, u, np.array([d, 10.0 * d]), k, dt=5000.0)
    assert far[1] == pytest.approx(far[0] / 10.0, rel=1e-9)
    assert stock_step(None, n, u, np.array([d, d]), k, dt=3.0) == pytest.approx(
        stock_step(None, n, u, d, k, dt=3.0), rel=1e-15
    )
    kw: dict[str, Any] = {"planting": "proportional", "over": "land"}
    a = run(
        years=10.0,
        density=50e-6,
        labour_shares=None,
        cropland=CroplandParams(intensity=IntensityParams(steep_upkeep=5.0, **kw)),
    )
    b = run(years=10.0, density=50e-6, labour_shares=None,
            cropland=CroplandParams(intensity=IntensityParams(steep_shift=0.0, **kw)))  # fmt: skip
    assert np.asarray(a.state[CROPLAND].value) == pytest.approx(
        np.asarray(b.state[CROPLAND].value), rel=1e-12
    )  # no slope layer: all gentle


SEASONS = {"rain": "winter", "stream": "winter", "millet": "summer", "milpa": "summer",
           "andean": "summer"}  # fmt: skip


def test_seasons_without_overlap_change_nothing() -> None:
    """Seasonal labour only acts where a node has both a winter and a summer
    livelihood: with no summer livelihood the run is bit-identical."""
    base = run(years=5.0, labour_shares=None)
    one = run(years=5.0, labour_shares=None, seasons={"rain": "winter", "stream": "winter"})
    for name in ("population", CROPLAND, "labour_shares", "food_capacity", "food"):
        assert np.array_equal(np.asarray(base.state[name].value),
                              np.asarray(one.state[name].value))  # fmt: skip
    from eranshahr.systems.production import SUMMER_SHARES

    assert not np.asarray(one.state[SUMMER_SHARES].value).any()


def test_seasons_with_overlap() -> None:
    """Both seasons: each season's shares sum to 1 and the summer ones are kept; the
    same workforce works both seasons, so the food per person is higher than with one
    budget."""
    from eranshahr.systems.production import SUMMER_SHARES

    base = run(years=5.0, labour_shares=None)
    two = run(years=5.0, labour_shares=None, seasons=SEASONS)
    summer = np.asarray(two.state[SUMMER_SHARES].value)
    assert summer.sum(axis=1) == pytest.approx(1.0)
    summer_rows = [NAMES.index(n) for n in ("millet", "milpa", "andean")]
    assert not summer[:, [NAMES.index(n) for n in ("rain", "stream")]].any()
    merged = np.asarray(two.state["labour_shares"].value)
    assert (merged[:, summer_rows].sum(axis=1) > 0).all()
    y0 = np.asarray(base.state[LIVELIHOODS].value.output).sum(0)
    y1 = np.asarray(two.state[LIVELIHOODS].value.output).sum(0)
    assert (y1 > y0).all()


def test_seasonal_subsistence_closed_form() -> None:
    """One winter and one summer crop, the same ``a`` and ``H°``, no non-farm people:
    ``need P = (L_w + L_s) (P / H°)^(1-a)``."""
    from eranshahr.systems.production import seasonal_subsistence

    lam_w, lam_s, h0, a, need = 5e5, 3e5, 1e3, 0.6, 250.0
    w = np.array([[lam_w], [0.0]])
    s = np.array([[0.0], [lam_s]])
    ref = np.array([[h0], [h0]])
    k = seasonal_subsistence(w, s, ref, np.array([a, a]), need)[0]
    assert k == pytest.approx(((lam_w + lam_s) / need) ** (1 / a) * h0 ** ((a - 1) / a), rel=1e-6)


def test_intensity_driven_by_all_farm_workers() -> None:
    from eranshahr.systems.cropland import INTENSITY, IntensityParams

    with pytest.raises(ValueError, match="workers"):
        IntensityParams(workers="all")
    kw: dict[str, Any] = {"planting": "proportional"}
    crops = run(years=10.0, density=50e-6, labour_shares=None,
                cropland=CroplandParams(intensity=IntensityParams(**kw)))  # fmt: skip
    ip = IntensityParams(workers="farm", **kw)
    farm = run(years=10.0, density=50e-6, labour_shares=None, cropland=CroplandParams(intensity=ip))
    a0, a1 = np.asarray(crops.state[INTENSITY].value), np.asarray(farm.state[INTENSITY].value)
    assert (a1 >= a0 - 1e-12).all()  # all the farm workers are at least the crop labour
    assert (a1 > a0).any()


def test_seasons_without_cropland() -> None:
    """The seasonal state is an output with or without the P7 cropland."""
    sim = run(years=2.0, labour_shares=None, cropland=None, seasons=SEASONS)
    from eranshahr.systems.production import SUMMER_SHARES

    assert SUMMER_SHARES in sim.state


def _stock() -> Any:
    from eranshahr.systems.cropland import StockParams

    return StockParams(efficiency=2.5e-3 * 165.0 / 25.0, upkeep=165.0,
                       reversion=1.0 / (165.0 * 25.0))  # fmt: skip


def _settle(workers: float, g: float, **kw: Any) -> tuple[Any, Any, Any]:
    from eranshahr.systems.cropland import InfieldParams, infield_plant

    ip = InfieldParams(**kw)
    a = None
    for _ in range(400):  # 400 years: the intensity relaxes at 2/τ_s = 0.08 a year
        f, a, inner = infield_plant(np.array([workers]), np.array([1e4]), np.array([[1.0]]),
                                    np.array([g]), np.ones(1), a, _stock(), ip)  # fmt: skip
    return f, a, inner


def test_infield_grows_a_threshold_crop_at_low_density() -> None:
    """50 farm persons on 10,000 km² (0.005/km²): uniform ``A = √(2.5e-3 n)`` = 0.004 is far
    below ``g`` = 0.33, but the settlement's fields near home reach it (§2n)."""
    f, a, inner = _settle(50.0, 0.33)
    assert np.sqrt(2.5e-3 * 50.0 / 1e4) < 0.33
    assert f[0, 0] > 0
    assert a[0] >= 0.66  # the edge is at A = 2g, the centre above it
    assert 0 < inner[0] <= f[0, 0] + 1e-15


def test_infield_closed_form_without_distance_cost() -> None:
    """With a flat upkeep (``d₀`` huge) one crop is worked on ``s_e = k² m / (4 g²)`` at
    ``A = 2g`` and planted on ``k² m / (4 g)`` (one settlement of 100: 0.189 km²)."""
    f, _, _ = _settle(100.0, 0.33, reach_km=1e9, territory_km=1.0)
    assert f[0, 0] * 1e4 == pytest.approx(2.5e-3 * 100.0 / (4 * 0.33), rel=0.03)


def test_infield_distance_cost_shrinks_the_fields() -> None:
    far, _, _ = _settle(400.0, 0.0, settlement=400.0, reach_km=1e9)
    near, _, _ = _settle(400.0, 0.0, settlement=400.0, reach_km=0.5)
    assert 0 < near[0, 0] < far[0, 0]


def test_infield_in_a_run() -> None:
    from eranshahr.systems.cropland import INFIELD, InfieldParams, IntensityParams

    with pytest.raises(ValueError, match="settlement"):
        InfieldParams(settlement=0.0)
    ip = IntensityParams(thresholds={"paddy": 0.66}, planting="proportional", workers="farm",
                         infield=InfieldParams())  # fmt: skip
    sim = run(years=10.0, density=50e-6, labour_shares=None, cropland=CroplandParams(intensity=ip))
    c = np.asarray(sim.state[CROPLAND].value)
    inner = np.asarray(sim.state[INFIELD].value)
    assert (c > 0).all()
    assert (inner >= 0).all()
    assert (inner <= c + 1e-12).all()
    bad = IntensityParams(workers="farm", infield=InfieldParams())
    with pytest.raises(ValueError, match="proportional"):
        run(years=1.0, density=50e-6, labour_shares=None, cropland=CroplandParams(intensity=bad))


def test_fallow_and_burn_in_a_run() -> None:
    """docs/p7-burn.md: with the fallow the food comes from the cropped part ``P`` of the
    system land, ``P + F = c``; burning stores the vegetation and its fertility."""
    from eranshahr.systems.common import FOOD
    from eranshahr.systems.cropland import InfieldParams, IntensityParams
    from eranshahr.systems.fallow import (
        CROPPED,
        FALLOW,
        FERTILITY,
        VEGETATION,
        BurnParams,
        FallowParams,
        RegrowthParams,
    )

    rho = RegrowthParams(rate=0.0666, dry=1.0, cold=1.0)
    kw: dict[str, Any] = {"thresholds": {"paddy": 0.0}, "planting": "proportional",
                          "workers": "farm", "infield": InfieldParams()}  # fmt: skip
    plain = run(years=10.0, density=50e-6, labour_shares=None,
                cropland=CroplandParams(intensity=IntensityParams(**kw)))  # fmt: skip
    crops = [lv.name for lv in WORLD_LIVELIHOODS if lv.labour_days is not None]
    fp = FallowParams(cropping_years=dict.fromkeys(crops, 2.0), chi=dict.fromkeys(crops, 1.79),
                      regrowth=rho)  # fmt: skip
    bp = BurnParams(conversion=1.0, burned=tuple(crops), regrowth=rho)
    ip = IntensityParams(**kw, fallow=fp, burn=bp, width=True)
    sim = run(years=10.0, density=50e-6, labour_shares=None, cropland=CroplandParams(intensity=ip))
    p = np.asarray(sim.state[CROPPED].value)
    f = np.asarray(sim.state[FALLOW].value)
    assert (p >= 0).all()
    assert (f >= 0).all()
    assert f.sum() > 0
    x = np.asarray(sim.state[VEGETATION].value)
    assert (x >= 0).all()
    assert (x <= 1.0 - p.sum(axis=1) + 1e-12).all()
    assert (np.asarray(sim.state[FERTILITY].value) >= 0).all()
    assert np.asarray(sim.state[FOOD].value).sum() < np.asarray(plain.state[FOOD].value).sum()


def test_infield_zero_fertility_follows_the_old_step() -> None:
    from eranshahr.systems.cropland import InfieldParams, infield_plant

    ip = InfieldParams()
    args = (np.array([300.0]), np.array([1e4]), np.array([[1.0]]), np.array([0.33]), np.ones(1))
    f0, a0, _ = infield_plant(*args, np.array([0.5]), _stock(), ip)
    f1, a1, _ = infield_plant(*args, np.array([0.5]), _stock(), ip, fertility=np.zeros(1))
    assert a1[0] == pytest.approx(a0[0], rel=1e-10)
    assert f1[0, 0] == pytest.approx(f0[0, 0], rel=1e-8)
    # settled: the fertility enlarges the planted area
    a_no = a_th = None
    for _ in range(400):
        f_no, a_no, _ = infield_plant(*args, a_no, _stock(), ip)
        f_th, a_th, _ = infield_plant(*args, a_th, _stock(), ip, fertility=np.full(1, 0.01))
    assert f_th[0, 0] > f_no[0, 0]


def test_burn_per_area_divides_by_the_system_land() -> None:
    """docs/p7-theta.md: ``per_area`` stores ``θ/c`` with ``c`` the burned crops' system
    land; in the first year the inputs are the same, so ``θ_area × c = θ``."""
    from eranshahr.systems.cropland import InfieldParams, IntensityParams
    from eranshahr.systems.fallow import (
        CROPPED,
        FALLOW,
        FERTILITY,
        BurnParams,
        FallowParams,
        RegrowthParams,
    )

    rho = RegrowthParams(rate=0.0666, dry=1.0, cold=1.0)
    crops = [lv.name for lv in WORLD_LIVELIHOODS if lv.labour_days is not None]
    fp = FallowParams(cropping_years=dict.fromkeys(crops, 2.0), chi=dict.fromkeys(crops, 1.79),
                      regrowth=rho)  # fmt: skip
    kw: dict[str, Any] = {"thresholds": {"paddy": 0.0}, "planting": "proportional",
                          "workers": "farm", "infield": InfieldParams(), "fallow": fp}  # fmt: skip
    out = []
    for per_area in (False, True):
        bp = BurnParams(conversion=1.0, burned=("roots", "milpa"), regrowth=rho, per_area=per_area)
        ip = IntensityParams(**kw, burn=bp)
        sim = run(years=1.0, density=50e-6, labour_shares=None,
                  cropland=CroplandParams(intensity=ip))  # fmt: skip
        out.append(sim)
    th0 = np.asarray(out[0].state[FERTILITY].value)
    th1 = np.asarray(out[1].state[FERTILITY].value)
    sw = [crops.index("roots"), crops.index("milpa")]
    c = (np.asarray(out[1].state[CROPPED].value) + np.asarray(out[1].state[FALLOW].value))[:, sw]
    c = c.sum(axis=1)
    assert np.allclose(th1 * c, np.where(c > 0, th0, 0.0), rtol=1e-12, atol=0.0)
    assert (th1 >= th0 - 1e-15).all()


def _choice_kw(choice: bool, burnt_only: bool | None, burned: tuple[str, ...]) -> Any:
    from eranshahr.systems.cropland import InfieldParams, IntensityParams
    from eranshahr.systems.fallow import BurnParams, FallowParams, RegrowthParams

    rho = RegrowthParams(rate=0.0666, dry=1.0, cold=1.0)
    fp = FallowParams(cropping_years={"roots": 2.0, "milpa": 2.0},
                      chi={"roots": 1.79, "milpa": 1.79}, regrowth=rho, choice=choice)  # fmt: skip
    bp = None
    if burnt_only is not None:
        bp = BurnParams(conversion=1.0, burned=burned, regrowth=rho, per_area=True,
                        burnt_only=burnt_only)  # fmt: skip
    return IntensityParams(thresholds={"paddy": 0.0}, planting="proportional", workers="farm",
                           infield=InfieldParams(), fallow=fp, burn=bp)  # fmt: skip


def test_choice_shifts_planting_to_crops_without_fallow() -> None:
    """docs/p7-choice.md: with ``φ`` in the weights the fallow crops (roots, milpa) get a
    smaller share of the system land and the crops without fallow a larger one."""
    from eranshahr.systems.fallow import CROPPED, FALLOW

    crops = [lv.name for lv in WORLD_LIVELIHOODS if lv.labour_days is not None]
    sw = [crops.index("roots"), crops.index("milpa")]
    other = [i for i in range(len(crops)) if i not in sw]
    out = []
    for choice in (False, True):
        sim = run(years=1.0, density=50e-6, labour_shares=None,
                  cropland=CroplandParams(intensity=_choice_kw(choice, None, ())))  # fmt: skip
        c = np.asarray(sim.state[CROPPED].value) + np.asarray(sim.state[FALLOW].value)
        out.append(c)
    frac = [c[:, sw].sum(axis=1) / c.sum(axis=1) for c in out]
    assert (out[0][:, sw].sum(axis=1) > 0).all()
    assert (out[0][:, other].sum(axis=1) > 0).all()
    assert (frac[1] < frac[0]).all()


def test_choice_needs_the_proportional_weights_without_infield() -> None:
    import dataclasses

    ip = dataclasses.replace(_choice_kw(True, None, ()), infield=None, planting="optimal")
    with pytest.raises(ValueError, match="proportional"):
        run(years=1.0, density=50e-6, labour_shares=None, cropland=CroplandParams(intensity=ip))


def test_burnt_only_weights_the_fertility_by_the_burned_share() -> None:
    """docs/p7-choice.md: ``burn_share`` is ``Σ_b c_b / Σ c``; the fertility in ``Ȧ`` is
    ``s_b θ``, so the intensity is not larger than with all of ``θ``, and with every crop
    burned the share is 1 where land is planted."""
    from eranshahr.systems.cropland import INTENSITY
    from eranshahr.systems.fallow import BURN_SHARE, CROPPED, FALLOW, FERTILITY

    crops = [lv.name for lv in WORLD_LIVELIHOODS if lv.labour_days is not None]
    sw = [crops.index("roots"), crops.index("milpa")]
    sims = {}
    for b in (False, True):
        ip = _choice_kw(False, b, ("roots", "milpa"))
        sims[b] = run(years=5.0, density=50e-6, labour_shares=None,
                      cropland=CroplandParams(intensity=ip))  # fmt: skip
    assert BURN_SHARE not in sims[False].state
    on = sims[True]
    c = np.asarray(on.state[CROPPED].value) + np.asarray(on.state[FALLOW].value)
    s_b = np.asarray(on.state[BURN_SHARE].value)
    want = np.where(c.sum(axis=1) > 0, c[:, sw].sum(axis=1) / c.sum(axis=1), 0.0)
    assert np.allclose(s_b, want, rtol=1e-12, atol=0.0)
    assert ((s_b > 0) & (s_b < 1)).any()
    assert (np.asarray(on.state[FERTILITY].value) >= 0).all()
    a_on = np.asarray(on.state[INTENSITY].value)
    a_off = np.asarray(sims[False].state[INTENSITY].value)
    assert (a_on <= a_off + 1e-12).all()
    assert (a_on < a_off).any()
    ip_all = _choice_kw(False, True, tuple(crops))
    every = run(years=1.0, density=50e-6, labour_shares=None,
                cropland=CroplandParams(intensity=ip_all))  # fmt: skip
    ce = np.asarray(every.state[CROPPED].value) + np.asarray(every.state[FALLOW].value)
    se = np.asarray(every.state[BURN_SHARE].value)
    assert np.allclose(se[ce.sum(axis=1) > 0], 1.0)


def test_infield_diagnostics_change_nothing() -> None:
    """docs/p7-theta.md: the edge and territory shares are diagnostics only."""
    from eranshahr.systems.cropland import (
        INFIELD_EDGE,
        INFIELD_TERRITORY,
        InfieldParams,
        infield_plant,
    )

    ip = InfieldParams()
    # node 0: few settlements on much land; node 1: many on little land (squeezed)
    args = (np.array([300.0, 1e6]), np.array([1e4, 50.0]), np.ones((1, 2)), np.array([0.33]),
            np.ones(2))  # fmt: skip
    f0, a0, i0 = infield_plant(*args, np.array([0.5, 0.5]), _stock(), ip)
    diag: dict[str, Any] = {}
    f1, a1, i1 = infield_plant(*args, np.array([0.5, 0.5]), _stock(), ip, diagnostics=diag)
    assert np.array_equal(f0, f1)
    assert np.array_equal(a0, a1)
    assert np.array_equal(i0, i1)
    edge, terr = diag[INFIELD_EDGE], diag[INFIELD_TERRITORY]
    assert ((edge > 0) & (edge <= 1)).all()
    assert terr[0] == pytest.approx(1.0)
    assert terr[1] < 1.0


def test_infield_diagnostics_in_a_run() -> None:
    from eranshahr.systems.common import FOOD
    from eranshahr.systems.cropland import (
        INFIELD_EDGE,
        INFIELD_TERRITORY,
        InfieldParams,
        IntensityParams,
    )

    kw: dict[str, Any] = {"thresholds": {"paddy": 0.0}, "planting": "proportional",
                          "workers": "farm", "infield": InfieldParams()}  # fmt: skip
    plain = run(years=5.0, density=50e-6, labour_shares=None,
                cropland=CroplandParams(intensity=IntensityParams(**kw)))  # fmt: skip
    on = CroplandParams(intensity=IntensityParams(**kw, diagnostics=True))
    diag = run(years=5.0, density=50e-6, labour_shares=None, cropland=on)
    assert np.array_equal(np.asarray(plain.state[FOOD].value), np.asarray(diag.state[FOOD].value))
    edge = np.asarray(diag.state[INFIELD_EDGE].value)
    terr = np.asarray(diag.state[INFIELD_TERRITORY].value)
    assert ((edge >= 0) & (edge <= 1)).all()
    assert ((terr > 0) & (terr <= 1 + 1e-12)).all()
    assert INFIELD_EDGE not in plain.state
