"""The border model (P6d, ``docs/p6-borders.md`` §4): who takes which unit in a war.

:class:`BorderModel` is the border system (:class:`~eranshahr.systems.borders.
HistoricalBorders`, so it can replay a historical timeline up to a branch point) with a
model of the wars' outcomes from ``params.start`` on (default: the branch point
``params.until``, else the run's start). The wars themselves stay assumptions
(``state.polity.War``: who fights whom, when); the model decides where the front goes.

**Control potential** (§4.2). Polity ``p``'s strength at a point ``x``::

    S_p(x) = S_p exp(-c_p(x) / λ) + E_p exp(-e_p(x) / λ)

``S_p`` the last ``military_strength`` written (the polity system's, lagged: the border
system runs first in the year), ``E_p`` the polity property ``external_strength`` (an
assumption for polities whose main body lies outside the study area: P6c's Rome and
Rashidun), ``λ`` = ``lambda_logistics``. ``c_p(x)``: the cheapest route cost on the
routing graph from the cities in the units ``p`` controls (its capital at cost 0, the
others at ``garrison_cost``; without cities, the representative points of its units;
with ``supply_integration``, the capital's unit at 0 and every other held unit at a cost
that falls as the years held grow, G6).
``e_p(x)``: from the domain boundary where ``p``'s units (and its ``entries`` units,
below) touch it — the external army comes from outside the area; without such a
boundary, from the entry units' representative points. (The design writes one cost for
both strengths; the two origins differ, so they are kept apart.) Rivers and mountains
are not counted again: the graph's crossing and terrain costs are in ``c``. Costs are
computed once per polity and border state (multi-source Dijkstra).

**Sides.** A war's side is the polity and, with ``clients_fight``, its active clients
(``Relation`` ``client``, ``a`` the client of ``b``): their units can be taken and their
strength adds to the side's. Only the war's own polities occupy.

**Campaigns** (§4.3), each year a war ``w = (A, B)`` is active (``w.start <= t <
w.end``, ``t >= start``) and both sides are polities of the run: for every *front unit*
``u`` of ``B`` (controlled by ``B``'s side and sharing an edge with a unit of ``A``'s
side, or being, or touching, one of ``A``'s entry units), ``A`` takes it with
probability::

    π = q_u S_A(x_u)^g / (S_A(x_u)^g + (D_u S_B(x_u))^g),   q_u = 1 / (1 + F_u (T_siege - 1))

(Tullock's contest, exponent ``g`` = ``gamma``; ``x_u`` the node of the unit's largest
city, else of its representative point; ``F_u`` = 1 if a city in the unit is a fortress
(``fortresses``, or the city property ``fortified`` > 0), else 0; ``D_u = 1 + δ_f F_u``;
``q_u``: a fortress falls on average after ``T_siege`` years). Front units are tried in
the order of ``π`` (largest first; ties by unit id) until ``max_occupations`` fell; each
is drawn from its own stream ``ctx.substream("campaign", w.name, f"{t:g}", u)`` (§6.6:
adding a war, a polity or a unit shifts no other draw). A taken unit is ``Occupy(u, by=A)``, or
``Release`` when ``A``'s side owns it (taking back). Both sides attack in the same year,
from the state at the start of the year. Each is an ``occupation`` event (causes: both
strengths, the route costs, ``D_u``, ``π``, the draw; the war's assumption).

**Treaty** at the first step at or after ``w.end``: each unit the model occupied in
``w`` and still held by the occupier passes to it (``Transfer``, ``cession``) if held
``hold_years`` or more and owned by the other side of ``w`` (its polity or a client),
else goes back (``Release``); units one side controls and the other owns without a
record (e.g. occupied at the branch point) go back too. Only units owned by one of a
war's two sides are front units of that war (a unit a side holds of a third polity,
taken in another war, is not), so a treaty never cedes a third polity's unit. With
``outcomes`` and the war's ``outcome`` set (the historical outcome, §3.5 "outcomes
only"), the winner keeps all it occupied (of the loser's side) and the loser gives all
back (``status_quo``: all back). A ``treaty`` event (caused by the occupations). A
polity of the run that is not ``external`` and holds no unit (as owner or controller)
after a change of the model that took its last (a treaty ceding it or giving back its
last occupation, a reconquest, a secession) ends (``EndPolity``, a ``polity_ended``
event, caused by the step's treaties if they did it). A war with a side that is no
(longer a) polity of the run stops that year (``war_stopped``; its end goes to the state
``wars_ended``, so the war system stops it the same year): no peace, no truce, no second
front for the onset; its occupations go back to their owners (``docs/p6-borders.md``
§13.26).

**External polities** (``external``: ``PolityRecord`` values) that are a side of a war
and not yet in the run are founded (no units) at the war's first year; ``entries`` gives
the units they come in through (an assumption of the scenario, e.g. the units the
historical timeline first gives them).

**Frontier drift** (§4.4, off by default: ``drift_speed = 0``). In years when the owners
on both sides of a frontier edge (not snapped, not on the domain boundary) are at peace,
its interior control points move along the normal toward the weaker side by
``v_d tanh((Φ_A - Φ_B) / s_d)`` metres a year (``Φ = ln S(x)`` at the point's nearest
graph node); the accumulated move is capped at a quarter of the point's distance to the
other edges of the two units. Moves accumulate per edge and are applied as one
``MovePoints`` when the largest reaches ``drift_min_step``; a move that breaks the
topology is tried once at half, then dropped (deterministic). Vertices never move (a unit
cannot eat another). Not done (deviations from §4.4): snapping a drifting edge to a
river, resampling its points.

**P6d.2** (``docs/p6-borders.md`` §13): war exhaustion (``exhaustion``), peace bargaining
(``bargaining``), cohesion and succession crises (``cohesion``: a crisis lowers strength,
raises the will to make peace and can make units secede as a new polity that fights a
civil war with its parent, a war of the model's own), and field armies (``armies``: one
army per side of a war moves on the units toward its objective, fights battles and
lays sieges, and occupation follows the armies instead of the per-unit contests); the
early-peace hazard is one of :data:`PEACE_HAZARDS` (``peace_hazard_form``). With
``"information"`` (§13.8) each side starts a war with a belief about side a's chance in a
contest (the strength ratio, shifted toward itself and with an error: keyed draws);
battles and the falls of fortresses are signals both sides see (Beta updates), peace
comes when a bargaining range opens (``E_a - c_a + d_a <= E_b + c_b - d_b``, ``c`` the
expected cost of another year of war over the stake's value, ``d`` how far the costs
already paid raise the demand, §13.12) and the middle of the range sets the war score of
the cessions.
With ``renewal`` (§13.15) a peace between polities leaves a truce, which fails with a
hazard that rises with the change in the balance of strength since the peace and with
the share of the stake left unsettled and falls with time: a failed truce is a war of
the model's own between the same sides (state ``model_wars``, which the war system turns
into war pressure); a war hook that starts during it takes it over. A truce is drawn
only in a year its two camps (each side with its clients, the onset's heads) touch over
land, as the onset's neighbours do (``docs/p6-borders.md`` §13.27; land contact stands for
military reach); in a year without contact the truce stays and keeps ageing. Each onset
and renewal decision records the contact it saw: ``land`` (the two sides' own units
touch, or a gateway's entry unit is the other side's), ``vassal`` (only through a client),
``none`` or ``same camp`` (no draw; table ``war_renewal`` and the events' cause
``contact``).

All model changes have the source ``MODEL`` (``borders.model``) and empty names (they
cannot be suppressed). Parameters are ``Param`` values drawn per run from
``("param", "borders.<field>")``. Every random draw is keyed by its event, so two runs
with the same seed and the same model inputs make the same changes.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, fields, replace
from types import MappingProxyType
from typing import Any

import numpy as np
import scipy.sparse
import scipy.sparse.csgraph
import shapely
from numpy.typing import NDArray

from eranshahr.core.provenance import Provenance, Source, SourceKind
from eranshahr.core.uncertain import Param
from eranshahr.engine.events import Cause
from eranshahr.engine.output import TableSpec
from eranshahr.engine.system import SystemContext, param
from eranshahr.features.border_ops import displaced
from eranshahr.features.ids import FeatureId, parse_id
from eranshahr.features.topology import TopologyError
from eranshahr.layers.names import IRRIGATED_FRACTION, PRECIPITATION
from eranshahr.space.routing import RoutingGraph
from eranshahr.state.borders import (
    UNOWNED,
    BorderChange,
    EndPolity,
    FoundPolity,
    MovePoints,
    Occupy,
    PolityRecord,
    PolityState,
    Relation,
    Release,
    Suppression,
    Transfer,
    apply_change,
)
from eranshahr.state.polity import War
from eranshahr.systems.borders import BorderParams, ChangePlan, HistoricalBorders
from eranshahr.systems.common import (
    FAMINE_THRESHOLD,
    FOOD_RATIO,
    GARRISON,
    MILITARY_GRAIN,
    MILITARY_STRENGTH,
    MOBILIZABLE,
    MOBILIZATION_WEIGHT,
    MODEL_WARS,
    POLITIES,
    POPULATION,
    SURPLUS,
    WARS_ENDED,
    cached,
    unit_shares,
)

__all__ = [
    "ONSET_TERMS",
    "PEACE_HAZARDS",
    "BorderModel",
    "BorderModelParams",
    "PeaceTerms",
    "capture_probability",
    "information_hazard",
    "product_hazard",
    "supply_costs",
    "weary_limits",
]


def client_index(state: PolityState) -> Mapping[FeatureId, tuple[Relation, ...]]:
    """The vassal index (``docs/global.md`` §4.6 2): overlord -> its client relations
    (``kind == "client"``, in the state's order), once per state version (cached on the
    state, which is immutable). Whether a relation is active at ``t`` and its client
    alive is checked by the caller."""

    def make() -> Mapping[FeatureId, tuple[Relation, ...]]:
        out: dict[FeatureId, list[Relation]] = {}
        for r in state.relations:
            if r.kind == "client":
                out.setdefault(r.b, []).append(r)
        return MappingProxyType({k: tuple(v) for k, v in out.items()})

    idx: Mapping[FeatureId, tuple[Relation, ...]] = cached(state, ("client_index",), make)
    return idx


def _active_set(state: PolityState) -> frozenset[FeatureId]:
    out: frozenset[FeatureId] = cached(state, ("active_set",), lambda: frozenset(state.active))
    return out


@dataclass(frozen=True)
class PeaceTerms:
    """What an early-peace hazard sees of a war in a year (§13.2): each side's
    exhaustion ``x_*`` and willingness ``u_*`` (exhaustion, losing and crises combined),
    the war score of side a, the war's years so far and ``h_peace``; and (§13.8) each
    side's expected share ``expect_*`` of side a (its belief about a's chance in a
    contest; 0.5 without beliefs) and its expected cost of another year of war
    ``cost_*`` in units of the stake (0 without beliefs), and how much its costs already
    paid raise its demand ``sunk_*`` (§13.11; 0 without beliefs)."""

    x_a: float
    x_b: float
    u_a: float
    u_b: float
    score: float
    years: float
    h_peace: float
    expect_a: float = 0.5
    expect_b: float = 0.5
    cost_a: float = 0.0
    cost_b: float = 0.0
    sunk_a: float = 0.0
    sunk_b: float = 0.0
    weary_a: float = 0.0
    weary_b: float = 0.0
    """Each side's political weariness of this war (§13.21, ``war_weariness_terms``): the
    share of its demand it no longer fights for (0: none)."""


def weary_limits(lo: float, hi: float, weary_a: float, weary_b: float) -> tuple[float, float]:
    """The bargaining limits ``(lo, hi)`` of side a's share after each side's political
    weariness of the war (§13.21): a side's own demand ``q`` (side a's ``lo``, side b's
    ``1 - hi``) shrinks to ``(1 - X) q`` where positive; a side that already asks nothing
    is unchanged. ``X = 0`` leaves the limits as they are (exactly)."""
    if weary_a > 0 and lo > 0:
        lo = (1.0 - weary_a) * lo
    if weary_b > 0 and hi < 1:
        hi = 1.0 - (1.0 - weary_b) * (1.0 - hi)
    return lo, hi


def product_hazard(terms: PeaceTerms) -> float:
    """``h = h_peace u_a u_b`` a year: peace needs both sides willing (§13.1, §13.2)."""
    return terms.h_peace * terms.u_a * terms.u_b


def information_hazard(terms: PeaceTerms) -> float:
    """``h = h_peace`` a year when a bargaining range exists, else 0 (§13.8, §13.11;
    Fearon 1995, Slantchev 2003, Powell 2004): side a accepts any share of at least
    ``expect_a - cost_a + sunk_a``, side b gives up to ``expect_b + cost_b - sunk_b``; a
    range exists when the first is no more than the second. Battles and sieges bring the
    beliefs together, the expected cost of fighting on widens the range, the costs already
    paid narrow it (Goemans 2000). With each side's political weariness of the war
    (``weary_*``, §13.21) the demands shrink (:func:`weary_limits`)."""
    lo = terms.expect_a - terms.cost_a + terms.sunk_a
    hi = terms.expect_b + terms.cost_b - terms.sunk_b
    if terms.weary_a > 0 or terms.weary_b > 0:
        lo, hi = weary_limits(lo, hi, terms.weary_a, terms.weary_b)
    return terms.h_peace if lo <= hi else 0.0


PEACE_HAZARDS: Mapping[str, Any] = MappingProxyType(
    {"product": product_hazard, "information": information_hazard}
)
"""The early-peace hazard forms by name (``BorderModelParams.peace_hazard_form``): a
function of :class:`PeaceTerms` giving the yearly hazard. ``"product"`` (both sides
willing) and ``"information"`` (beliefs converge until a bargaining range opens); the
other alternatives of the literature (duration-dependent Weibull hazards, truce and
renewal) are listed in ``docs/p6-borders.md`` §13.8."""

_SOURCE = "borders.model"

CONTACT: tuple[str, ...] = ("land", "vassal")
"""The contacts of two camps at which a war can start or a truce fail (``docs/p6-borders.md``
§13.27; :meth:`BorderModel._contact`)."""

CESSION_PRIORITIES: tuple[str, ...] = ("possession", "older_war")
"""Which peace takes a unit that two peaces of the same year cede
(``BorderModelParams.cession_priority``, ``docs/p6-borders.md`` §13.25): ``"possession"``
the receiver that controls the unit at the peace, then as ``"older_war"``: the war that
started first, then the war's name, then the receiver's id. Either way a unit is ceded
at most once a year and the result does not depend on the order of the wars."""

ONSET_TERMS: frozenset[str] = frozenset(
    {"length", "parity", "shift", "rivalry", "claims", "weakness", "food", "steppe", "fitness"}
)
"""The terms of the onset hazard (§13.16); a term left out of ``onset_terms`` is neutral
(its factor 1; for ``length``, ``L/L_0 = 1``)."""


@dataclass(frozen=True)
class BorderModelParams(BorderParams):
    """:class:`~eranshahr.systems.borders.BorderParams` and the model's (§4.6; the
    defaults are guides, never fitted to a region)."""

    wars: tuple[War, ...] = ()
    """The wars the model fights (assumptions; usually the war system's)."""
    start: float | None = None
    """Model from this time (``None``: ``until``, else the run's start)."""
    outcomes: bool = False
    """The treaty follows ``War.outcome`` where set (§3.5 "outcomes only")."""
    lambda_logistics: Param = 500_000.0
    """``λ_L`` (route cost, m-equivalents): attrition length of an army's supply (要確認:
    an order of magnitude for a pre-modern army's operating radius)."""
    gamma: Param = 1.0
    """Exponent of the contest function (Tullock 1980; 1: neutral)."""
    siege_years: Param = 3.0
    """``T_siege``: mean years until a fortress unit falls (要確認: Nisibis held in 338,
    346 and 350)."""
    fort_defence: Param = 1.0
    """``δ_f``: the defender's extra multiplier in a fortress unit."""
    max_occupations: int = 2
    """Units one side can take in a year."""
    hold_years: Param = 2.0
    """Occupations at least this old are ceded at the peace."""
    garrison_cost: Param = 0.0
    """Extra route cost from a city other than the capital."""
    drift_speed: Param = 0.0
    """``v_d`` (m/yr; 0: no drift)."""
    drift_scale: Param = 1.0
    """``s_d`` (in ``Φ``, natural log units)."""
    drift_min_step: float = 2_000.0
    """Least accumulated move (m) to apply."""
    fortresses: tuple[FeatureId, ...] = ()
    """Fortress cities (besides cities with the property ``fortified`` > 0)."""
    cities: str = "cities"
    """The city feature layer (none: units' representative points only)."""
    external: tuple[PolityRecord, ...] = ()
    """Polities founded at their first war if not in the run."""
    entries: tuple[tuple[FeatureId, tuple[FeatureId, ...]], ...] = ()
    """``(polity, units)``: where an external polity's armies come in."""
    clients_fight: bool = True
    """A war's side includes its active clients."""
    exhaustion: bool = True
    """War exhaustion (§13.1): weariness, its effect on strength and early peace."""
    war_year_weariness: Param = 0.05
    """``w_dur``: weariness per year at war, whatever its costs (P6d.2: 0.05, one unit a
    generation of war). No literature value: war termination is not duration dependent
    once costs and outcomes are counted (Bennett & Stam 1996; the raw hazard falls,
    Slantchev 2004). With ``material_exhaustion`` it enters only the weariness of each war
    (survey range 0-0.01, ``docs/war-weariness-survey.md`` §5.1)."""
    campaign_attrition: Param = 0.1
    """``a``: share of the soldiers lost a year of campaigning against an equal enemy
    (disease, desertion, battle; Landers 2003, 要確認)."""
    casualty_weariness: Param = 1.0
    """``w_cas``: weariness per unit of the year's casualty share (Mueller 1973)."""
    fiscal_weariness: Param = 1.0
    """``w_fis``: weariness per unit of the war's accumulated *extra* burden: the
    soldiers' grain over the surplus, minus the same share in the last year of peace (the
    peace army is paid in peace too: a level, not weariness), summed over the war's years
    and counted where the sum is positive. ``W`` = 1 for one year's surplus spent beyond
    the peace army (§13.6)."""
    occupation_weariness: Param = 1.0
    """``w_occ``: weariness per unit of the own people under enemy occupation a year."""
    recovery_years: Param = 10.0
    """``τ``: e-folding time of the polity's weariness in peace (P6d.2: 10, 要確認). For
    material exhaustion 7 (range 5-10): a defeated state's economy is back on its pre-war
    path in 15-20 years (Organski & Kugler 1977; Davis & Weinstein 2002), read as an
    exponential recovery (``docs/war-weariness-survey.md`` §3.5, §5.2)."""
    peace_hazard: Param = 1.0
    """``h_peace``: early peace a year at ``X_A = X_B = 1``: ``h = h_peace X_A X_B``."""
    collapse_exhaustion: Param = 0.9
    """``x_collapse``: a side this exhausted makes peace at once."""
    collapse_when_losing: bool = False
    """Collapse needs defeat (§13.20): a side at ``x_collapse`` makes peace at once only
    while its war score is negative (it is losing); a side that holds its own fights on
    at the capped strength ``1 - x_collapse`` (590 and 628: the Sasanian collapses
    followed defeats, ``docs/war-weariness-survey.md`` §4.3; Weisiger 2016: peace comes
    with a worsening war). Needs ``bargaining`` (the war score). Off: exhaustion alone
    (the P6d.2 model)."""
    winner_score: bool = False
    """The winner takes the war score too (§13.20; the ``"product"`` hazard): each side's
    willingness is ``u = 1 - (1 - X)(1 - |s|)``, the loser's to concede and the winner's
    to accept the gains the score sets (cessions of ``|s|`` of the front's value; Wagner
    2000, Slantchev 2003, Weisiger 2016: wars end with the battlefield's results). Needs
    ``bargaining``. Off: the score raises the loser's willingness only (§13.2)."""
    bargaining: bool = True
    """Peace bargaining (§13.2): the war score raises the losing side's willingness to
    make peace and sets the cessions (``False``: the P6d hold rule, §4.3)."""
    value_weights: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    """Weights of a unit's value at the peace (§13.2): population and surplus (each over
    the mean of the side's front units), fortress (0 or 1) and the proximity to the
    winner ``exp(-c_winner(x_u)/λ)``."""
    peace_hazard_form: str = "product"
    """The early-peace hazard: a name of :data:`PEACE_HAZARDS`."""
    cession_priority: str = "possession"
    """The rule for a unit two peaces of the same year cede: a name of
    :data:`CESSION_PRIORITIES`."""
    cohesion: bool = True
    """Cohesion and succession crises (§13.3)."""
    loss_stress: Param = 5.0
    """Stress per unit of the year's relative loss of the people of a polity's units
    (famine, epidemic, war, cession): one unit for a fifth lost (要確認)."""
    exhaustion_stress: Param = 0.1
    """Stress a year per unit of war exhaustion ``X`` (要確認)."""
    cohesion_years: Param = 10.0
    """``τ_K``: e-folding time of the stress (要確認)."""
    crisis_rate: Param = 0.02
    """``h_0``: succession crises a year at full cohesion (要確認, Kokkonen & Sundell 2014)."""
    crisis_sensitivity: Param = 2.302585
    """``β``: ``h = h_0 exp(β (1 - K))``; ln 10 (要確認)."""
    crisis_years: Param = 3.0
    """Mean length of a crisis (exponential; 要確認)."""
    crisis_penalty: Param = 0.5
    """``φ_c``: the share of strength a crisis takes, and its added will to make peace."""
    secession_rate: Param = 0.2
    """``q_0``: a unit's yearly secession chance in a crisis at ``K = 0`` and far from the
    capital: ``q = q_0 (1 - K)(1 - exp(-c/λ))`` (要確認)."""
    one_revolt_per_crisis: bool = True
    """A succession crisis raises one rebellion (§13.18): the units that secede during a
    crisis join that crisis's rebels (one pretender, Kokkonen & Sundell 2014: a succession
    conflict is a contest of claimants), and once those rebels are beaten or settled the
    crisis raises no other. ``False``: each crisis year founds a new rebel polity for
    every connected group of seceding units (the P6d.2 model: hundreds of one-unit
    revolts, nearly all crushed within the year, §13.18)."""
    armies: bool = True
    """Field armies, battles and sieges (§13.4) instead of the per-unit contests."""
    army_table: bool = False
    """Diagnostic: record each army's year (unit, condition, trail, siege) in the
    ``armies`` table (with ``table``; for figures and videos). Off by default: the run is
    the same either way, only the table is added."""
    march_range: Param = 1.5e6
    """Route cost (m-equivalent) an army covers in a year's campaign: about 20 km a day
    for 75 days (Engels 1978; 要確認)."""
    battle_loss_loser: Param = 0.15
    """Share of its army the loser of a battle loses killed or captured: most losses of
    a pre-modern battle fall on the beaten side in the rout (Sabin 2000, "The Face of
    Roman Battle"; Bodart 1916; Clodfelter 2017: losers some 10-20 %; 要確認)."""
    battle_loss_winner: Param = 0.05
    """Share of its army the winner of a battle loses killed (Sabin 2000: victors about
    5 %; 要確認)."""
    battle_dispersal: Param = 0.15
    """Share of its army the loser of a battle loses for the year by dispersal in the
    rout: men who scatter and come back by the next campaign (Delbrück; 要確認). Not
    casualties (no weariness)."""
    seek_battle: Param = 0.6
    """An army seeks battle only with a clear advantage: its chance in the contest there
    at least this (Vegetius III.9, III.26; the Strategikon of Maurice, VIII; the Fabian
    strategy). A weaker army declines and withdraws (to a neighbouring unit its side
    holds, or into a fortress) unless it is caught or defends its capital (要確認)."""
    siege_loss: Param = 0.05
    """Share of a besieging army lost to disease in a year of siege (camp disease;
    Landers 2003; 要確認), besides the campaign's attrition."""
    field_share: Param = 1.0
    """``c``: the share of a polity's soldiers it can field against one enemy in a year's
    campaign (projection, §13.17): its army on a front is ``min(c, 1/k)`` of its soldiers
    with ``k`` wars (other frontiers and garrisons hold the rest), and the losses of the
    campaign (attrition, battle, siege) are shares of that army. Contests compare the two
    sides' fielded strengths and a unit's defence is scaled by its defender's ``c``, so
    with equal ``c`` only the costs of a war year change. A polity's ``field_share``
    property overrides it (an era's or a state's capacity). 1: every soldier in the field
    every year (the P6d.2 model). Pre-modern: 0.2 (§13.17: Justinian's army c. 150,000,
    Agathias 5.13; field armies of 20,000-30,000 against Persia, Procopius *Wars* 1.13,
    1.18; 要確認)."""
    war_weariness: bool = False
    """Weariness of the war (§13.17): a side's willingness to make peace in a war
    (``X`` of the peace hazard) counts the weariness of *this* war only: its years, its
    casualties, the people its enemy occupies, its share of the extra spending (Mueller
    1973; Weisiger 2016; Goemans 2000: the costs of the war at hand). The polity's
    weariness from all its wars, decaying in peace, still sets what it can field
    (fitness), its collapse and its cohesion. Off: the polity's weariness in every war
    (the P6d.2 model)."""
    material_exhaustion: bool = False
    """Two exhaustions (§13.19; ``docs/war-weariness-survey.md`` §5.3): the polity's
    weariness is its *material* exhaustion (soldiers, treasury, occupied land and people):
    its casualties, extra spending and occupation, without a war-year term, recovering in
    peace with ``recovery_years``; it sets fitness, collapse and cohesion. The
    *political* weariness is the weariness of each war (needs ``war_weariness``): it
    alone takes ``w_dur`` and sets the will to make peace, and ends with its war (no
    carry-over: Levy & Morgan 1986; Garnham 1986; Pickering 2002). Off: ``w_dur`` enters
    the polity's weariness too (the P6d.2 model)."""
    winter_quarters: bool = False
    """Seasonal campaigns (§13.17): an army that ends a campaign outside its side's own
    land goes back to winter quarters in the nearest unit its side owns, and the next
    year's campaign starts from there (occupied units stay garrisoned). Pre-modern armies
    did not stay in the field between seasons (Lee 1993; Greatrex & Lieu 2002; Engels
    1978 on supply). Off: an army stays where its campaign ended (the P6d.2 model)."""
    army_recovery_years: Param = 2.0
    """Years for a beaten army to recover its full condition (linear; 要確認)."""
    belief_bias: Param = 0.5
    """Each side's optimism at a war's start (``"information"``, §13.8): its prior
    log-odds of winning a contest exceed the strength ratio's by this much (Blainey
    1973; Johnson 2004, *Overconfidence and War*; 要確認)."""
    belief_noise: Param = 0.5
    """Standard deviation of each side's prior error in log-odds (keyed draw; 要確認)."""
    belief_weight: Param = 2.0
    """``n_0``: the prior's weight in battles (Beta pseudo-counts): after ``n_0`` battles
    the record weighs as much as the prior (Smith & Stam 2004; 要確認)."""
    discount_rate: Param = 0.06
    """``r``: the yearly discount rate that makes the stake (the contested units' yearly
    surplus, a flow) a value: a lasting settlement is worth ``v / r`` (Fearon 1995, Powell
    2004). 6 %: the ordinary legal rate of interest in Justinian's Code (C. 4.32.26, 528;
    要確認 for the Sasanians)."""
    sunk_commitment: Param = 0.25
    """``κ``: how far the costs a side has paid in a war raise the least share it accepts:
    ``d = κ (1 - exp(-σ))``, ``σ`` the paid costs over the stake's value; at most ``κ`` of
    the stake (Goemans 2000, *War and Punishment*; Iklé 1971; Fearon 1994; Staw 1976;
    0: off; 要確認). A succession crisis (a new ruler) starts the count again (Goemans
    2000; Croco 2011)."""
    reputation_weight: Param = 1.0
    """``ρ``: the weight of reputation in a side's stake (§13.13): what conceding here
    puts at risk elsewhere (its other frontiers in a war between polities; its units
    prone to secede in a civil war), counted at ``ρ`` of their surplus (Walter 2006;
    Weisiger & Yarhi-Milo 2015; 1: at par with the front, 0: off; 要確認)."""
    siege_signal: Param = 1.0
    """The weight of a fortress's fall as a signal, against a battle's 1 (要確認)."""
    renewal: bool = True
    """Truce and renewal (§13.15): a peace between polities (not a civil war's) after
    the model's start leaves a truce; the two may go to war again, a war of the model's
    own (keyed draws), with the hazard below."""
    renewal_hazard: Param = 0.03
    """``h_r``: the yearly hazard that a truce fails just after the peace, with nothing
    changed and nothing left unsettled. With ``renewal_decay_years`` and an indecisive
    peace, about half of the truces fail within twenty years, as about half of the
    ceasefires of 1946-1998 did (Fortna 2004, *Peace Time*; 要確認)."""
    renewal_shift: Param = 1.0
    """``β_Δ``: the hazard's rise per unit change of the log-odds of the two sides'
    contest since the peace (the strengths fielded, exhaustion and crises included): a
    side grown stronger wants to revise the terms (Werner 1999; Werner & Yuen 2005;
    要確認)."""
    renewal_unsettled: Param = 1.0
    """``β_U``: the hazard's rise with the share of the stake the peace left unsettled,
    ``U = min(1, 1 - |s| + |q - π|)`` (``s`` the war score of the peace, ``q = (1 + s)/2``
    the terms, ``π`` the balance of strength at the peace: an indecisive outcome or terms
    out of line with the balance; Werner 1999; Fortna 2004; 要確認)."""
    renewal_decay_years: Param = 10.0
    """``τ``: the hazard falls as ``exp(-years since the peace / τ)`` (a peace that has
    held is likelier to hold; Fortna 2004; Werner & Yuen 2005; 要確認)."""
    renewal_max_years: Param = 30.0
    """The cap on a renewed war's length (its "hook" end): its peace normally comes
    from the peace hazard first (要確認)."""
    onset: bool = False
    """War onset (§13.16; ``docs/war-onset-survey.md`` §6): each year, two neighbouring
    polities not at war start a war of the model's own with the hazard ``h_ij`` (keyed
    draws), besides the scenario's hooks and the renewed truces (competing risks). Off by
    default: the existing modes are unchanged."""
    onset_terms: frozenset[str] = ONSET_TERMS
    """The terms of the hazard in use (:data:`ONSET_TERMS`; the ablations leave one out)."""
    onset_hazard: Param = 0.01
    """``h_0``: the yearly onset hazard of two balanced polities with a 1,000 km frontier
    and no history, claims, weakness, hunger or steppe frontier (survey §6.2: between
    Bremer 1992's 0.0045 for contiguous modern dyads and Rome-Persia's 0.038; to be set
    once on a global target, never per region; 要確認)."""
    onset_length: Param = 1.0e6
    """``L_0``: the reference frontier length (m)."""
    onset_length_exponent: Param = 1.0
    """``alpha_L``: the hazard grows as ``(L/L_0)^alpha_L`` (attacks per frontier cell: Turchin
    et al. 2013; contiguity: Bremer 1992)."""
    onset_length_cap: Param = 3.0
    """``L_cap``: the length factor is ``min(L/L_0, L_cap)^alpha_L``. A stopgap: scattered
    cessions make frontiers of 6,000-10,000 km between two polities (§13.16), which the
    cession's contiguity should prevent (an open issue)."""
    onset_parity: Param = 0.6
    """``β_P``: ``exp(-β_P |2π - 1|)``, preponderance keeps the peace (Bremer 1992:
    0.61)."""
    onset_shift: Param = 1.0
    """``β_Δ``: ``exp(β_Δ |Δ|)``, ``Δ`` the log-odds of the balance against its moving
    mean (power shifts; Powell 2006; off for a pair with a truce, which counts the shift
    since the peace, §13.15)."""
    onset_shift_years: Param = 20.0
    """``τ_Δ``: the time constant of the balance's moving mean (要確認)."""
    onset_rivalry: Param = 2.93
    """``β_R``: ``exp(β_R R)``, ``R`` in [0, 1] the pair's share of recent years at war,
    weighted ``exp(-(t - s)/τ_R)`` (Goertz & Diehl 1993; Diehl & Goertz 2000). The survey
    wanted about x3 for a rivalry of historical intensity; Rome-Persia spent 35-40 % of
    its years at war, so ``β_R = ln 3 / 0.375`` (§13.16; 要確認)."""
    onset_rivalry_years: Param = 50.0
    """``τ_R`` (要確認)."""
    onset_claims: Param = 1.0
    """``β_C``: ``exp(β_C C)``, ``C`` the value of the units a side ceded to the other at a
    peace and the other still owns, over its front, decayed with ``τ_C`` (Vasquez 1993;
    Hensel 2001; Senese & Vasquez 2008; 要確認)."""
    onset_claims_years: Param = 100.0
    """``τ_C`` (要確認)."""
    onset_weakness: Param = 0.6931471805599453  # ln 2
    """``β_O``: ``exp(β_O (w_i + w_j))``, ``w = 1 - fit`` plus ``1 - 1/(k+1)`` for ``k``
    other wars, at most 1 (Most & Starr 1989; Kokkonen & Sundell 2020; 要確認)."""
    onset_food: Param = 0.13102826240640403  # ln 1.14
    """``β_F``: ``exp(β_F F)``, ``F`` the food shortfall in units of ``onset_food_scale``
    (Hsiang et al. 2013: +14 % per standard deviation)."""
    onset_food_scale: Param = 0.05
    """``σ_F``: the polity's population-weighted famine shortfall that counts as one
    standard deviation (a placement until the global run gives the spread; 要確認)."""
    onset_food_years: Param = 3.0
    """Years over which the shortfall is averaged."""
    onset_famine_threshold: Param = FAMINE_THRESHOLD
    """``φ_f``: the shortfall is ``max(0, 1 - φ/φ_f)`` (demography's famine rule)."""
    onset_steppe: Param = 0.6931471805599453  # ln 2
    """``β_N``: ``exp(β_N N)``, ``N = |p_i - p_j|``, ``p`` the polity's population share on
    pastoral nodes (Turchin et al. 2013; Barfield 1989; 要確認)."""
    onset_steppe_rain: Param = 350.0
    """A node is pastoral below this annual precipitation (mm, CHELSA ``bio12``; 要確認)."""
    onset_steppe_irrigated: Param = 0.01
    """... and with an irrigated fraction below this (HYDE; 要確認)."""
    onset_max_years: Param = 30.0
    """The cap on an onset war's length (its peace normally comes first; 要確認)."""
    onset_history: tuple[War, ...] = ()
    """Wars before the model's start whose years count in the rivalry ``R`` (not fought)."""
    gateways: tuple[tuple[FeatureId, float], ...] = ()
    """External polities that enter the area at a time without a war (their rise is
    outside the model), with the onset's pairs through the exposed edges of their entry
    units while they hold none."""
    war_weariness_terms: bool = False
    """The political weariness of a war sets the terms (§13.21; ``"information"`` hazard,
    needs ``war_weariness``): each side's demand in the bargaining (side a's least share
    ``E_a - c_a + d_a``, side b's ``1 - (E_b + c_b - d_b)``) shrinks to ``(1 - X_w)`` of
    itself, ``X_w`` the side's weariness of this war (its casualties, occupied people and
    extra spending in it; concave in them, Mueller 1971, 1973): a war-weary court, nobility
    and army accept worse terms (Filson & Werner 2002; Slantchev 2003; Weisiger 2016;
    ``docs/war-weariness-survey.md`` §5.3: the political weariness sets the peace). Both
    the opening of the range and its middle (the settlement) move. Off: the information
    form ignores the weariness of the war (the P6d.2 model)."""
    weariness_stake: bool = False
    """The weariness of the war acts on the terms in units of the stake (§13.23; needs
    ``war_weariness_terms``): ``X_w = 1 - exp(-σ_w)``, ``σ_w = r W_w Y / V`` with the
    conversion of the paid costs (``r``: ``discount_rate``, ``Y`` the side's surplus,
    ``V`` its yearly stake: :meth:`BorderModel._war_costs`), not ``1 - exp(-W_w)`` of the
    weariness in years of the side's surplus. The paid costs then count once: as the
    weariness of the war, not also as the sunk commitment (``sunk_commitment`` must be 0;
    Weisiger 2016, Mueller 1971; ``docs/war-weariness-survey.md`` §5.3). Off: the §13.21
    form."""
    whole_polity_shares: bool = False
    """The occupied and fiscal shares of the weariness are of the whole polity (§13.23;
    needs ``exhaustion``): a polity with soldiers outside the area (``external_strength``,
    a boundary input: Rome's, the Rashidun's) has the share ``f = S / (S + E)`` of itself
    in the area (``S`` its soldiers in the area), its occupied share and its extra burden
    count ``f`` times, and its surplus in the conversions to the stake (the cost of war,
    the paid costs) is ``Y / f``, the whole polity's at the area's ratio of soldiers to
    surplus. Off: the shares of the part in the area (the casualties are of all its
    soldiers either way)."""
    fiscal_field: bool = False
    """The fiscal weariness is the field army's extra cost (§13.24; needs ``armies``): each
    war year adds ``w_fis * field_cost * a * L``, ``a`` the polity's field share this year
    (``army_share``) and ``L`` its soldiers' pay over its surplus (both in the area: the
    ratio is the whole polity's too), not the running change of ``L`` over its last peace
    year (which in this model moves only with the harvest and the lost surplus: the
    soldiers do not change with war). Survey §4.2-4.3: a pre-modern war year cost in
    proportion to the force committed (mobilisation and supply). Off: the P6d.2 term."""
    field_cost: Param = 1.0
    """The extra cost of a soldier in the field, as a share of his yearly pay
    (``fiscal_field``; 1: the campaign doubles it, transport and supply over a few hundred
    km of land route: a placeholder, 要確認)."""
    losing_weariness: Param = 0.0
    """``β``: a losing side's weariness of the war grows faster (§13.24; needs
    ``war_weariness``): the year's gain times ``1 + β max(0, -s)``, ``s`` the side's war
    score (Weisiger 2016: peace with a worsening war; survey §5.3, §4.3: the defections
    after defeats, 590, 628). 0: off; the onset scenarios' 1 is a placeholder (the score
    of a side that has lost everything doubles its weariness), no published value."""
    civil_war_pressure: bool = False
    """Civil wars bring war pressure (§13.21): the civil wars of secessions are written to
    the state ``model_wars`` with the renewed and onset wars, so the war system turns their
    frontier into deaths and flight like any other war's. Off: a civil war moves units but
    kills no one (the P6d.2 model)."""
    capital: bool = False
    """Capitals (§13.21): every polity keeps a capital unit. A polity takes the city
    ``capitals`` gives it (from its date, if it holds the city's unit then), else, as a new
    polity (a rebel's, or one gaining its first unit), its most populous unit; a polity
    that no longer holds its capital (occupied, ceded, seceded) moves it to its most
    populous unit it still owns and holds (a ``capital`` event). The capital is the
    origin of the secession cost and of a civil war's reputation stakes, the army of a
    polity not ``external`` forms there, and an army does not abandon it (§13.4). An
    external polity's army still forms at its entry (its main body lies outside the area).
    Off: no capital (the record's ``capital``, unset in the scenarios)."""
    capitals: tuple[tuple[FeatureId, FeatureId, float], ...] = ()
    """``(polity, city, since)``: the capitals of the scenario (needs ``capital``); a later
    entry of a polity replaces the earlier one at its date. ``city`` may also name a unit
    of the run (``unit:...``) where the seat is not among the cities (the globe, G6: a
    seat's unit resolved from its longitude and latitude)."""
    capital_loss_stress: Param = 0.0
    """Stress a polity takes in the year it loses its capital to another polity (§13.21;
    needs ``capital`` and ``cohesion``; 0: none). No literature value for a pre-modern
    state: off."""
    front_balance: bool = False
    """The balance of the peace is the balance *at the front* (G6 fix 1(a),
    ``docs/g6-expansion-diagnosis.md`` §11): the prior of the beliefs (``"information"``
    hazard, §13.8), the truce's balance and the renewal's shift (§13.15) are the mean over
    the war's contested units (both sides' front units, :meth:`BorderModel._pool`) of
    side a's contest chance there, ``S_A(x_u)^g / (S_A(x_u)^g + S_B(x_u)^g)`` with the
    sides' control potentials (each member's strength times its fitness times the
    supply factor ``exp(-c/λ)`` from its supply sources: Boulding 1962's loss-of-strength
    gradient; Bueno de Mesquita 1981; Lemke 1995), in [0.01, 0.99]. The expected share of
    the front each side wins, not a contest of the whole armies wherever they stand. Off:
    the whole strengths (the P6d.2 model)."""
    onset_front_balance: bool = False
    """The onset hazard's balance (its parity and shift terms, §13.16) is the balance at
    the front too (needs ``onset``; as ``front_balance``). Off: the whole strengths (the
    national capabilities of Bremer 1992's preponderance)."""
    supply_integration: bool = False
    """Supply bases grow with the years held (G6 fix 1(b), ``docs/g6-expansion-diagnosis.md``
    §11): a polity's supply sources are its capital (the ``capital`` seat, else the unit of
    its record's ``capital`` city) at cost 0 and every other unit it holds, at its graph
    node, with the capacity ``κ = 1 - exp(-a/τ_I)`` after ``a`` years held without a break
    (``τ_I``: ``integration_years``): a source of capacity ``κ`` is worth ``κ`` of the
    strength, the route cost offset ``garrison_cost - λ ln κ``. Units held when the model
    starts count as integrated (``κ`` = 1). A unit taken this year is no source (``κ`` =
    0); the land of a long conquest is a base only after a generation (Roth 1999 and
    Erdkamp 1998 on supply bases; Dyson 1971 on the first generation after a conquest).
    Off: every held city is a source at once (``garrison_cost``; the P6d.2 model)."""
    integration_years: Param = 25.0
    """``τ_I`` (years): the e-folding time of a held unit's capacity as a supply base
    (``supply_integration``). 【仮置】 one generation (Dyson 1971: native revolts came about
    a generation after the conquest, when Roman rule began to bind; no direct measure of a
    pre-modern supply base's build-up)."""
    cession_area_cap: Param | None = None
    """G6 fix 3, approach (1) (``docs/g6-expansion-diagnosis.md`` §16): the land one peace
    can cede, m² (needs ``bargaining``). The winner takes the loser's front units by value
    as before, but a unit only while the area taken so far plus half the unit's stays
    within the cap (the value rule's half-unit test); the first unit is always allowed
    (the unit is the model's smallest transfer). A collapsed loser's cession is exempt
    unless ``cession_cap_collapse``. ``None``: no cap (the P6d.2 model). 【仮置】 the order
    of one province (``docs/g6-expansion-diagnosis.md`` §16.3)."""
    cession_people_cap: bool = False
    """G6 fix 3, approach (2): the people one peace can cede are at most the winner's
    garrison capacity, ``r_g g S_w`` (``holding_people_per_soldier`` ``r_g``,
    ``holding_garrison_share`` ``g``, ``S_w`` the winner's soldiers the year before:
    ``military_strength``), with the same half-unit test and first-unit rule as
    ``cession_area_cap``; a collapsed loser is exempt unless ``cession_cap_collapse``. A
    cap scaled by the receiver's mobilisation (its army), not by land. Off: the P6d.2
    model."""
    cession_cap_collapse: bool = False
    """The caps of one peace (``cession_area_cap``, ``cession_people_cap``) bind a
    collapsed loser's cession too (all it holds of the loser's front). Off: a collapsed
    loser cedes all the winner holds, uncapped (a great empire's collapse, or a small
    state's end in one war, stays possible)."""
    holding_capacity: bool = False
    """G6 fix 3, approach (3): holding capacity (``docs/g6-expansion-diagnosis.md`` §16):
    conquering is not keeping. Each year a polity's units ceded to it by an interstate
    peace that it still owns and holds, not yet integrated (``κ = 1 - exp(-a/τ_I)``,
    ``a`` the years held, ``τ_I`` = ``integration_years``; not its capital) weigh on its
    garrison: the load ``L = Σ (1 - κ_u) P_u / φ_u`` (``P_u`` the unit's people, ``φ_u =
    exp(-c_u/λ)`` the supply factor at the unit from the polity's supply sources:
    Boulding's loss of strength) against the capacity ``C = r_g g S`` (as
    ``cession_people_cap``). Over capacity (``e = 1 - C/L > 0``), each such unit is lost
    with probability ``1 - exp(-h e (1 - κ_u) dt)`` (``h`` = ``holding_rate``; keyed
    draws): it goes back to the polity that ceded it if that polity is active and owns a
    unit next to it, else the lost units (by connected group) found a new polity (named as
    rebels, with no civil war). The same for an ordinary peace's and a collapse's
    cession. Off: the P6d.2 model (ceded land is kept unless retaken or seceded in a
    crisis)."""
    holding_people_per_soldier: Param = 50.0
    """``r_g``: people one soldier keeps under control in new land (``cession_people_cap``,
    ``holding_capacity``). 【仮置】 the force ratio of contested or newly occupied land,
    20 soldiers per 1,000 people (Quinlivan 1995; the Roman army against the whole
    empire's people, integrated land, is about 1 to 110-200: MacMullen 1980), not a
    pre-modern measure (``docs/g6-expansion-diagnosis.md`` §16.1)."""
    holding_garrison_share: Param = 0.2
    """``g``: the share of a polity's soldiers that can garrison new land
    (``cession_people_cap``, ``holding_capacity``). 【仮置】 the field army's share
    (``field_share``): the army that took the land holds it; the rest guards the old."""
    holding_rate: Param = 0.2
    """``h`` (per year): the hazard of losing a new unit at full overload
    (``holding_capacity``; 0.2: about five years). 【仮置】 no direct measure."""
    holding_resistance: bool = False
    """Holding capacity in soldiers (candidate 4, first half, condition B1 of
    ``docs/g6-expansion-diagnosis.md`` §18; needs ``holding_capacity``): the load is the
    potential resistance of the new land, ``L = Σ (1 - κ_u) R_u / φ_u`` with ``R_u =
    μ_s (P_u - H_u) + μ_h H_u`` (soldier-equivalents: ``μ_s`` the holder's
    ``mobilization``, ``H_u`` the unit's herders and ``μ_h`` their share under arms, as
    the polity system raises its own soldiers; state ``mobilizable``, written by the polity
    system with ``PolityParams.mobilizable``, else ``H_u`` = 0), against ``C = g_s S``
    (``g_s`` = ``holding_soldier_share``). Off: people against ``r_g g S`` (the rule of
    candidate 8 (3))."""
    holding_soldier_share: Param = 0.1
    """``g_s``: the soldiers a polity can set against the potential resistance of its new
    land, per soldier it has (``holding_resistance``). 【仮置】 0.1 = the garrison share
    ``g`` (0.2) over a force ratio of 2 garrison soldiers per potential resister:
    Quinlivan 1995's 20 per 1,000 people of contested land against the model's ``μ_s`` =
    1 % of the settled people under arms. With no herders the overload is then the same
    as the people rule's (``L/C`` unchanged); the herders weigh ``μ_h / μ_s`` (10) times
    as much per person."""
    holding_supply_order: bool = False
    """The units lost depend on how hard they are to supply (condition B2/B3, needs
    ``holding_capacity``): the garrison capacity ``C`` covers the new units in the order
    of their supply cost ``c_u`` (the route cost from the polity's supply sources, as
    ``φ_u``; ties by unit), each taking its load ``ℓ_u = (1 - κ_u) X_u / φ_u``; the share
    of a unit's load left uncovered, ``f_u = clip((Σ_{v ≤ u} ℓ_v - C) / ℓ_u, 0, 1)``, sets
    its hazard: lost with probability ``1 - exp(-h (1 - κ_u) f_u dt)``. The uncovered load
    ``Σ f_u ℓ_u = max(0, L - C)`` is that of the uniform rule (``e L``); the units out of
    reach of any source (``φ_u = 0``) come last, wholly uncovered, and no longer overload
    the rest. Off: each new unit at ``1 - exp(-h e (1 - κ_u) dt)``, ``e = 1 - C/L`` (with
    ``φ_u`` floored at 1e-12)."""
    holding_mobilization: bool = False
    """New land is raised only as far as it is integrated (condition B4, needs
    ``holding_capacity``): the state ``mobilization_weight`` is ``κ_u`` on the nodes of the
    units ceded to their holder by an interstate peace (those ``holding_capacity`` tracks)
    and 1 elsewhere; the polity system with ``PolityParams.integrated_mobilization`` raises
    ``κ_u R_u`` there (the conqueror's available soldiers; the rest, ``(1 - κ_u) R_u``, is
    the resistance the load counts), so no person counts for both. The surplus is still
    taxed whole (the tax efficiency of new land is candidate 4's second half)."""
    holding_exclude_self: bool = False
    """A new unit is no supply source of its own holding (fix of the double count of
    ``κ``, ``docs/g6-expansion-diagnosis.md`` §19; needs ``holding_capacity``): the
    supply factor of the holding load, ``φ_u = exp(-c_u/λ)``, takes ``c_u`` from the
    polity's supply sources other than ``u`` itself (with ``supply_integration`` ``u``'s
    node is otherwise a source at ``garrison_cost - λ ln κ_u``, so ``φ_u ≥ κ_u e^{-g/λ}``
    and ``κ_u`` entered the load twice, through ``1 - κ_u`` and through ``φ_u``; without
    it, ``u``'s cities). Other new units stay sources at their own ``κ``. The order of
    ``holding_supply_order`` uses the same ``c_u``. If no other source is left, the
    polity's other held units at cost 0 (the rule without sources); with none, ``c_u`` =
    ``∞`` (``φ_u`` = 0: wholly uncovered under ``holding_supply_order``, floored at 1e-12
    otherwise). The armies' supply (``_potential``) is unchanged: there ``κ`` enters once.
    Off: ``φ_u`` from all the polity's sources (conditions B1-B4 of §18)."""
    holding_garrison: bool = False
    """Candidate 4, second half (costs; ``docs/g6-expansion-diagnosis.md`` §20; needs
    ``holding_resistance``): the garrison that holds the new land is not free. Each year a
    polity with new land keeps ``G = min(L, C)`` soldier-equivalents there (the load its
    garrison capacity covers: the same ``L`` and ``C`` as the holding), published as the
    state ``garrison``; the polity system with ``PolityParams.garrison_drain`` takes it out
    of the ``military_strength`` the wars read (the garrison cannot also fight elsewhere:
    Liberman 1996, Gilpin 1981). ``C`` itself reads the gross strength (the net plus last
    year's ``G``), so the garrison does not shrink the capacity that sets it. No new
    coefficient. Off: holding is free (B1-B4)."""
    holding_taxation: bool = False
    """Candidate 4, second half (costs; §20; needs ``holding_capacity``): publish the
    state ``mobilization_weight`` (``κ_u`` on the new land, 1 elsewhere, as
    ``holding_mobilization``) for ``PolityParams.integrated_taxation``: new land yields
    its surplus to the tax at ``e_occ + (1 - e_occ) κ_u`` (from the occupier's share to
    the whole as it is integrated). Off: new land is taxed whole from the year it is
    ceded."""
    holding_record: bool = False
    """Diagnostic (needs ``holding_capacity``): the tables ``holding`` (per polity and
    year with new land: load, capacity, units, units out of reach) and ``holding_units``
    (per new unit and year: age, ``κ``, supply cost from the polity's sources and from its
    capital alone in units of ``λ``, people, the measure of the load, its load, the hazard,
    lost; with ``holding_exclude_self`` also ``cost_hold``, the cost without the unit as a
    source, that of the load). The run is the same either way (one more route search per
    polity with new land and year)."""

    def __post_init__(self) -> None:
        if self.max_occupations < 0:
            raise ValueError("max_occupations must be >= 0")
        if self.peace_hazard_form not in PEACE_HAZARDS:
            raise ValueError(
                f"unknown peace_hazard_form {self.peace_hazard_form!r}: {sorted(PEACE_HAZARDS)}"
            )
        if self.cession_priority not in CESSION_PRIORITIES:
            raise ValueError(
                f"unknown cession_priority {self.cession_priority!r}: {list(CESSION_PRIORITIES)}"
            )
        if not self.drift_min_step > 0:
            raise ValueError("drift_min_step must be > 0")
        if (self.collapse_when_losing or self.winner_score) and not self.bargaining:
            raise ValueError("collapse_when_losing and winner_score need bargaining")
        if (
            self.material_exhaustion
            and not self.war_weariness
            and self.peace_hazard_form == "product"
        ):  # the information hazard reads the war's weariness only with war_weariness_terms
            raise ValueError("material_exhaustion needs war_weariness (the political weariness)")
        names = [w.name for w in self.wars]
        if len(set(names)) != len(names):
            raise ValueError(f"war names must be unique: {names}")
        unknown = set(self.onset_terms) - ONSET_TERMS
        if unknown:
            raise ValueError(f"unknown onset terms {sorted(unknown)}: {sorted(ONSET_TERMS)}")
        object.__setattr__(self, "onset_terms", frozenset(self.onset_terms))
        object.__setattr__(
            self, "gateways", tuple((parse_id(g), float(t)) for g, t in self.gateways)
        )
        object.__setattr__(self, "fortresses", tuple(parse_id(f) for f in self.fortresses))
        object.__setattr__(
            self,
            "capitals",
            tuple((parse_id(p), parse_id(c), float(t)) for p, c, t in self.capitals),
        )
        object.__setattr__(
            self,
            "entries",
            tuple((parse_id(p), tuple(parse_id(u) for u in us)) for p, us in self.entries),
        )
        if self.weariness_stake and self.sunk_commitment != 0:
            raise ValueError(
                "weariness_stake counts the paid costs as the weariness of the war: "
                "sunk_commitment must be 0 (the paid costs count once, §13.23)"
            )
        inert = self.inert()
        if inert:
            raise ValueError(
                "parameters set that have no effect here: "
                + "; ".join(f"{', '.join(names)} ({why})" for why, names in inert)
            )

    def inert(self) -> list[tuple[str, list[str]]]:
        """The parameters set away from their default that have no effect under the
        active configuration, grouped by the reason (§13.21: such a setting is an error,
        not silently ignored)."""
        defaults = {f.name: f.default for f in fields(BorderModelParams)}
        info = self.peace_hazard_form == "information"
        groups: tuple[tuple[bool, str, tuple[str, ...]], ...] = (
            (
                not info,
                'only with peace_hazard_form="information"',
                (
                    "belief_bias",
                    "belief_noise",
                    "belief_weight",
                    "discount_rate",
                    "sunk_commitment",
                    "reputation_weight",
                    "siege_signal",
                    "war_weariness_terms",
                ),
            ),
            (info, 'only with peace_hazard_form="product"', ("winner_score",)),
            (
                info and not self.war_weariness_terms,
                "the information hazard reads the war's weariness only with war_weariness_terms",
                ("war_weariness",),
            ),
            (
                not self.war_weariness,
                "needs war_weariness",
                ("war_weariness_terms", "losing_weariness"),
            ),
            (not self.fiscal_field, "needs fiscal_field", ("field_cost",)),
            (
                not self.war_weariness_terms,
                "needs war_weariness_terms",
                ("weariness_stake",),
            ),
            (
                not self.onset,
                "needs onset",
                tuple(n for n in defaults if n.startswith("onset_")),
            ),
            (
                not self.renewal,
                "needs renewal",
                tuple(n for n in defaults if n.startswith("renewal_")),
            ),
            (
                not self.armies,
                "needs armies",
                (
                    "winter_quarters",
                    "army_table",
                    "march_range",
                    "battle_loss_loser",
                    "battle_loss_winner",
                    "battle_dispersal",
                    "seek_battle",
                    "siege_loss",
                    "army_recovery_years",
                    "fiscal_field",
                ),
            ),
            (self.armies, "only without armies", ("max_occupations",)),
            (
                not self.cohesion,
                "needs cohesion",
                (
                    "loss_stress",
                    "exhaustion_stress",
                    "cohesion_years",
                    "crisis_rate",
                    "crisis_sensitivity",
                    "crisis_years",
                    "crisis_penalty",
                    "secession_rate",
                    "one_revolt_per_crisis",
                    "civil_war_pressure",
                    "capital_loss_stress",
                ),
            ),
            (
                not self.exhaustion,
                "needs exhaustion",
                (
                    "war_year_weariness",
                    "campaign_attrition",
                    "casualty_weariness",
                    "fiscal_weariness",
                    "occupation_weariness",
                    "recovery_years",
                    "collapse_exhaustion",
                    "war_weariness",
                    "whole_polity_shares",
                    "fiscal_field",
                ),
            ),
            (not self.bargaining, "needs bargaining", ("value_weights",)),
            (not self.capital, "needs capital", ("capitals", "capital_loss_stress")),
            (
                not info and not self.renewal,
                'needs peace_hazard_form="information" or renewal (the balance it reads)',
                ("front_balance",),
            ),
            (
                not self.supply_integration and not self.holding_capacity,
                "needs supply_integration or holding_capacity",
                ("integration_years",),
            ),
            (
                not self.bargaining,
                "needs bargaining (the peace's cessions)",
                ("cession_area_cap", "cession_people_cap", "cession_cap_collapse"),
            ),
            (
                self.cession_area_cap is None and not self.cession_people_cap,
                "needs cession_area_cap or cession_people_cap",
                ("cession_cap_collapse",),
            ),
            (
                not self.cession_people_cap and not self.holding_capacity,
                "needs cession_people_cap or holding_capacity",
                ("holding_people_per_soldier", "holding_garrison_share"),
            ),
            (
                not self.holding_capacity,
                "needs holding_capacity",
                (
                    "holding_rate",
                    "holding_resistance",
                    "holding_supply_order",
                    "holding_mobilization",
                    "holding_exclude_self",
                    "holding_taxation",
                    "holding_record",
                ),
            ),
            (
                not self.holding_resistance,
                "needs holding_resistance",
                ("holding_soldier_share", "holding_garrison"),
            ),
        )
        out = []
        for idle, why, names in groups:
            if idle:
                changed = [n for n in names if getattr(self, n) != defaults[n]]
                if changed:
                    out.append((why, changed))
        return out


def capture_probability(
    attack: float,
    defence: float,
    *,
    gamma: float = 1.0,
    fortified: bool = False,
    fort_defence: float = 1.0,
    siege_years: float = 3.0,
) -> float:
    """``π = q S_A^g / (S_A^g + (D S_B)^g)`` (module docstring; 0 when neither side has
    any strength there)."""
    f = 1.0 if fortified else 0.0
    q = 1.0 / (1.0 + f * (siege_years - 1.0))
    d = 1.0 + fort_defence * f
    a = attack**gamma if attack > 0 else 0.0
    b = (d * defence) ** gamma if defence > 0 else 0.0
    if not a + b > 0:
        return 0.0
    return q * a / (a + b)


def supply_costs(
    graph: RoutingGraph, sources: Sequence[int], offsets: Sequence[float] | None = None
) -> NDArray[np.float64]:
    """``(graph.n_nodes,)`` the cheapest route cost from any of ``sources`` (graph nodes)
    starting at ``offsets`` (default 0; ``inf`` where unreachable or without sources)."""
    out = np.full(graph.n_nodes, math.inf)
    if not len(sources):
        return out
    src = np.asarray(sources, dtype=np.intp)
    off = np.zeros(len(src)) if offsets is None else np.asarray(offsets, dtype=np.float64)
    csg = graph.to_csgraph()
    for value in np.unique(off):
        group = np.unique(src[off == value])
        d = scipy.sparse.csgraph.dijkstra(csg, directed=True, indices=group, min_only=True)
        out = np.minimum(out, np.asarray(d, dtype=np.float64) + float(value))
    return out


def supply_costs_from(
    graph: RoutingGraph, sources: Sequence[int], offsets: Sequence[float]
) -> NDArray[np.float64]:
    """As :func:`supply_costs`, in one Dijkstra from a virtual node joined to each source
    by an arc of its offset (the least, for a source given twice; ``inf`` offsets are no
    source): for many distinct offsets (``supply_integration``), where
    :func:`supply_costs` runs one search per offset. The values agree with it up to the
    rounding of the sums."""
    csg = graph.to_csgraph()
    n = csg.shape[0]
    src = np.asarray(sources, dtype=np.intp)
    off = np.asarray(offsets, dtype=np.float64)
    keep = np.isfinite(off)
    if not keep.any():
        return np.full(graph.n_nodes, math.inf)
    nodes, inv = np.unique(src[keep], return_inverse=True)
    best = np.full(len(nodes), math.inf)
    np.minimum.at(best, inv, off[keep])
    # a shift of 1 keeps every arc of the virtual node positive (a zero-weight entry of a
    # sparse graph may be read as no arc), taken off again below
    indptr = np.concatenate([csg.indptr, [csg.indptr[-1] + len(nodes)]])
    indices = np.concatenate([csg.indices, nodes]).astype(csg.indices.dtype, copy=False)
    data = np.concatenate([csg.data, best + 1.0])
    big = scipy.sparse.csr_matrix((data, indices, indptr), shape=(n + 1, n + 1))
    d = scipy.sparse.csgraph.dijkstra(big, directed=True, indices=n)
    return np.asarray(d[:n], dtype=np.float64) - 1.0


@dataclass(frozen=True)
class _Places:
    """Per units layer and graph: each unit's representative graph node, whether it holds
    a fortress, its cities' graph nodes, and its domain boundary graph nodes."""

    node: Mapping[FeatureId, int]
    fortified: Mapping[FeatureId, bool]
    cities: Mapping[FeatureId, tuple[tuple[FeatureId, int], ...]]
    boundary: Mapping[FeatureId, tuple[int, ...]]


def _components(
    units: Sequence[FeatureId], adj: Mapping[FeatureId, Iterable[FeatureId]]
) -> list[list[FeatureId]]:
    """The connected groups of ``units`` (by unit adjacency), each sorted, in the order
    of their first unit."""
    left = set(units)
    out = []
    for u in sorted(units, key=str):
        if u not in left:
            continue
        group, todo = [], [u]
        left.discard(u)
        while todo:
            v = todo.pop()
            group.append(v)
            for w in adj.get(v, ()):
                if w in left:
                    left.discard(w)
                    todo.append(w)
        out.append(sorted(group, key=str))
    return out


class _UnitCosts:
    """The route costs between units' graph nodes, ``[i, j]``: row ``i`` (a
    single-source Dijkstra from unit ``i``'s node, the same values as one row of the
    multi-source ``dijkstra(indices=nodes)``) is computed when first read and kept. On the
    globe (2,000 units) the full matrix took 8 s a run for the few hundred rows the armies
    read (G6 profile)."""

    def __init__(self, csgraph: scipy.sparse.csr_matrix, nodes: NDArray[np.intp]) -> None:
        self._g = csgraph
        self._nodes = nodes
        self._rows: dict[int, NDArray[np.float64]] = {}

    def __getitem__(self, key: tuple[int, int]) -> float:
        i, j = key
        row = self._rows.get(i)
        if row is None:
            d = scipy.sparse.csgraph.dijkstra(
                self._g, directed=True, indices=self._nodes[i : i + 1]
            )
            row = self._rows[i] = np.asarray(d, dtype=np.float64)[0, self._nodes]
        return float(row[j])


@dataclass
class _Army:
    unit: FeatureId
    condition: float
    dispersed: float = 0.0
    """The share scattered in a rout this year: back by the next campaign."""
    trail: list[FeatureId] = field(default_factory=list)
    """The units it entered this year, in order (from where it started the year)."""
    besieged: FeatureId | None = None
    """The fortress it besieged this year, if any."""

    def move(self, u: FeatureId) -> None:
        """Go to ``u`` (and add it to the year's trail)."""
        self.unit = u
        if not self.trail or self.trail[-1] != u:
            self.trail.append(u)


@dataclass
class _Beliefs:
    """Both sides' beliefs about side a's chance in a contest (§13.8): Beta pseudo-counts
    of each side's prior (``a_*``, ``b_*``: for and against side a) and the shared record
    of signals won by side a and by side b (weighted)."""

    a_a: float
    b_a: float
    a_b: float
    b_b: float
    won_a: float = 0.0
    won_b: float = 0.0
    paid_from: list[float] = field(default_factory=lambda: [0.0, 0.0])
    """Each side's weariness when its count of costs paid starts (the war's start or its
    last new ruler)."""

    def expect(self, side: int) -> float:
        """Side ``side`` (0: a, 1: b)'s expected chance of side a."""
        al, be = (self.a_a, self.b_a) if side == 0 else (self.a_b, self.b_b)
        return (al + self.won_a) / (al + be + self.won_a + self.won_b)


@dataclass
class _Crisis:
    start: float
    end: float
    event: int


@dataclass
class _Truce:
    """The truce a peace between two polities leaves (§13.15): the war it ended, when,
    the balance of strength then (side a's contest chance), the war score of the peace,
    the share of the stake left unsettled and the treaty's event."""

    war: War
    root: str
    t: float
    balance: float
    score: float
    unsettled: float
    event: int


@dataclass
class _Occupation:
    war: str
    by: FeatureId
    since: float
    event: int


@dataclass
class _Peace:
    """A peace of the year before the events and changes (``BorderModel._treaties``):
    the units it cedes by receiver and gives back, and ``lost``, the units it would cede
    that another peace of the year takes (``cession_priority``)."""

    war: War
    rule: str
    ceded: dict[FeatureId, list[FeatureId]]
    back: list[FeatureId]
    parents: list[int]
    bargained: tuple[Cause, ...]
    reunion: tuple[Cause, ...]
    deal: str
    early: Cause | None
    hold: float
    lost: list[FeatureId] = field(default_factory=list)


@dataclass
class _Caps:
    """The caps of one peace's cession (G6 fix 3 (1), (2)): the area (m²) and the people
    still allowed; a unit is admitted while the amount taken so far plus half its own
    stays within each cap, and the first unit always is."""

    area: float | None
    people: float | None
    unit_area: Mapping[FeatureId, float]
    unit_people: Mapping[FeatureId, float]
    collapsed: bool
    taken_area: float = 0.0
    taken_people: float = 0.0
    refused: int = 0

    def admit(self, u: FeatureId, any_taken: bool) -> bool:
        a, n = self.unit_area.get(u, 0.0), self.unit_people.get(u, 0.0)
        ok = not any_taken or (
            (self.area is None or self.taken_area + 0.5 * a <= self.area)
            and (self.people is None or self.taken_people + 0.5 * n <= self.people)
        )
        if ok:
            self.taken_area += a
            self.taken_people += n
        else:
            self.refused += 1
        return ok

    def causes(self) -> tuple[Cause, ...]:
        out = []
        if self.area is not None:
            out.append(Cause("area cap", self.area, "m2", detail=f"ceded {self.taken_area:.4g}"))
        if self.people is not None:
            out.append(
                Cause("people cap", self.people, "people", detail=f"ceded {self.taken_people:.4g}")
            )
        out.append(Cause("units over the cap", float(self.refused), "units"))
        return tuple(out)


class BorderModel(HistoricalBorders):
    """The border system with the border model (see the module docstring). Arguments as
    :class:`HistoricalBorders` (``changes`` or ``plan`` replayed before ``until``) and
    ``model``: the model's parameters (its :class:`BorderParams` fields are replaced by
    these arguments)."""

    params: BorderModelParams
    tables = MappingProxyType(
        {
            **HistoricalBorders.tables,
            "war_exhaustion": TableSpec(("t", "polity")),
            "cohesion": TableSpec(("t", "polity")),
            "war_beliefs": TableSpec(("t", "war")),
            "armies": TableSpec(("t", "war", "side")),
            "war_onset": TableSpec(("t", "a", "b")),
            "war_renewal": TableSpec(("t", "a", "b")),
            "cessions": TableSpec(("t", "war", "unit"), values=()),
            "holding": TableSpec(("t", "polity")),
            "holding_units": TableSpec(("t", "unit")),
        }
    )

    def __init__(
        self,
        model: BorderModelParams | None = None,
        changes: Iterable[BorderChange] = (),
        *,
        plan: ChangePlan | None = None,
        until: float | None = None,
        suppress: Iterable[str | Suppression] = (),
        layer: str = POLITIES,
        table: bool = True,
        name: str = "borders",
    ) -> None:
        super().__init__(
            changes,
            plan=plan,
            until=until,
            suppress=suppress,
            layer=layer,
            table=table,
            name=name,
        )
        base = {f.name: getattr(self.params, f.name) for f in fields(BorderParams)}
        self.params = replace(model or BorderModelParams(), **base)
        self.optional = (MILITARY_STRENGTH, SURPLUS, POPULATION, MILITARY_GRAIN)
        if self.params.onset:  # the food term reads production's food ratio
            self.optional = (*self.optional, FOOD_RATIO)
        if self.params.holding_resistance:  # the herders the polity system raises
            self.optional = (*self.optional, MOBILIZABLE)
        self.outputs = (*self.outputs, WARS_ENDED, MODEL_WARS)
        if self.params.holding_mobilization or self.params.holding_taxation:
            self.outputs = (*self.outputs, MOBILIZATION_WEIGHT)
        if self.params.holding_garrison:
            self.outputs = (*self.outputs, GARRISON)
        self._reset()

    def _reset(self) -> None:
        self._occupations: dict[FeatureId, _Occupation] = {}
        self._settled: set[str] = set()
        self._pretenders: dict[int, FeatureId] = {}
        """The rebels of each crisis (by its event id), ``one_revolt_per_crisis``."""
        self._drift: dict[int, NDArray[np.float64]] = {}
        self._costs: dict[tuple[Any, ...], tuple[Any, PolityState, NDArray[np.float64]]] = {}
        self._rev: tuple[Any, scipy.sparse.csr_matrix] | None = None
        self._garrison: dict[FeatureId, float] = {}
        """``holding_garrison``: the garrison published last (the polity system took it out
        of the strength the border model reads this year)."""
        self._garrison_new: dict[FeatureId, float] | None = None
        self._treaty_events: list[int] = []
        self._step_treaties: list[int] = []
        self._weariness: dict[FeatureId, float] = {}
        self._peace_burden: dict[FeatureId, float] = {}
        self._enemy_share: dict[FeatureId, dict[str, list[float]]] = {}
        self._fiscal: dict[FeatureId, float] = {}
        self._stress: dict[FeatureId, float] = {}
        self._people: dict[FeatureId, float] = {}
        self._crises: dict[FeatureId, _Crisis] = {}
        self._civil: list[War] = []
        self._crisis_now: float | None = None
        self._armies: dict[tuple[str, FeatureId], _Army] = {}
        self._battle_loss: dict[FeatureId, float] = {}
        self._war_loss: dict[tuple[FeatureId, str], float] = {}
        self._war_weariness: dict[tuple[FeatureId, str], float] = {}
        self._in_area: dict[FeatureId, float] = {}
        self._scores: dict[str, float] = {}
        """The year's war score of each war (``losing_weariness``)."""
        """Each polity's share ``S / (S + E)`` of itself in the area (``whole_polity_shares``)."""
        self._stake_rate: dict[tuple[str, int], float] = {}
        """Each war side's ``r Y / V`` of the last :meth:`_war_costs` (``weariness_stake``)."""
        self._army_share: dict[FeatureId, float] = {}
        self._field: dict[FeatureId, float] = {}
        self._unit_costs: tuple[Any, Any, _UnitCosts] | None = None
        self._rebel_shift: dict[FeatureId, tuple[FeatureId, float]] = {}
        self._ended_early: dict[str, float] = {}
        self._truces: dict[frozenset[FeatureId], _Truce] = {}
        self._renewed: list[War] = []
        self._onsets: list[War] = []
        # the war index (docs/global.md §4.6 3): per kind, the wars not yet settled, in
        # the order of _wars(); a settled war leaves it (its record stays in the events
        # and tables, and in the full lists above)
        self._open: tuple[list[War], list[War], list[War], list[War]] = (
            [w for w in self.params.wars if w.name not in self._settled],
            [],
            [],
            [],
        )
        self._renew_h: dict[frozenset[FeatureId], float] = {}
        self._fronts: tuple[Any, ...] | None = None
        """The year's heads, frontier lengths and direct contacts (:meth:`_contacts`),
        with the state and year they were computed for."""
        self._onset_ready = False
        self._onset_mean: dict[frozenset[FeatureId], float] = {}
        self._rivalry: dict[frozenset[FeatureId], tuple[float, float]] = {}
        self._claims: dict[tuple[FeatureId, FeatureId], list[tuple[FeatureId, float]]] = {}
        self._hunger: dict[FeatureId, list[float]] = {}
        self._pastoral: NDArray[np.bool_] | None = None
        self._pastoral_data = False
        self._beliefs: dict[str, _Beliefs] = {}
        self._gain: dict[FeatureId, float] = {}
        self._far: tuple[float, dict[tuple[FeatureId, int], NDArray[np.float64]]] = (
            math.nan,
            {},
        )
        self._seat: dict[FeatureId, FeatureId] = {}
        """The capital unit of each polity (``capital``, §13.21)."""
        self._seat_given: set[int] = set()
        """The indices of ``capitals`` already taken up (or passed over)."""
        self._seat_lost: set[FeatureId] = set()
        """The polities that lost their capital to another polity this year."""
        self._seat_was: dict[FeatureId, FeatureId] = {}
        """The lost capital of a polity that held no unit to move it to."""
        self._seat_point: dict[FeatureId, tuple[float, float]] = {}
        """A point inside each capital unit of ``_seat`` and ``_seat_was`` (by unit), to
        find it again when a change merges, splits or renames units."""
        self._held_since: dict[FeatureId, tuple[FeatureId, float]] = {}
        """Each held unit's controller and the year it took control (``-inf``: held when
        the model started), ``supply_integration`` (and ``holding_capacity``)."""
        self._holdings_ready = False
        self._acquired: dict[FeatureId, tuple[FeatureId, FeatureId, str]] = {}
        """``holding_capacity``: each unit an interstate peace ceded, by unit: (receiver,
        the polity that ceded it, the war); valid while the receiver owns it."""
        self._mob_weight: NDArray[np.float64] | None = None
        """``holding_mobilization``: the year's ``mobilization_weight`` (published by
        :meth:`run`)."""

    def suppressed(self, *items: str | Suppression) -> BorderModel:
        p = self.params
        sups: tuple[str | Suppression, ...]
        if self.plan is not None:
            sups = (*self.suppressions, *items)
            return BorderModel(
                p, plan=self.plan, until=p.until, suppress=sups, layer=p.layer, name=self.name
            )
        return BorderModel(
            p,
            p.changes,
            until=p.until,
            suppress=(*p.suppress, *items),
            layer=p.layer,
            table=p.table,
            name=self.name,
        )

    def initialize(self, ctx: SystemContext) -> Mapping[str, Any]:
        self._reset()
        out = super().initialize(ctx)
        p = self.params
        self._start = (
            p.start if p.start is not None else (p.until if p.until is not None else ctx.t)
        )
        init: dict[str, Any] = {WARS_ENDED: MappingProxyType({}), MODEL_WARS: MappingProxyType({})}
        if p.holding_mobilization or p.holding_taxation:  # nothing ceded yet: all whole
            init[MOBILIZATION_WEIGHT] = np.ones(ctx.mesh.n_nodes)
        if p.holding_garrison:
            init[GARRISON] = MappingProxyType({})
        return {**out, **init}

    def run(self, ctx: SystemContext) -> Mapping[str, Any]:
        before, started = len(self._ended_early), len(self._model_wars())
        out = super().run(ctx)
        extra: dict[str, Any] = {}
        weigh = self.params.holding_mobilization or self.params.holding_taxation
        if weigh and self._mob_weight is not None:
            extra[MOBILIZATION_WEIGHT] = self._mob_weight
            self._mob_weight = None
        if self.params.holding_garrison and self._garrison_new is not None:
            extra[GARRISON] = MappingProxyType(dict(self._garrison_new))
            self._garrison = self._garrison_new
            self._garrison_new = None
        if len(self._ended_early) != before:
            extra[WARS_ENDED] = MappingProxyType(dict(self._ended_early))
        if len(self._model_wars()) != started:
            extra[MODEL_WARS] = MappingProxyType({w.name: w for w in self._model_wars()})
        return {**out, **extra} if extra else out

    def _model_wars(self) -> tuple[War, ...]:
        """The wars of the model's own the war system turns into pressure (state
        ``model_wars``): the renewed truces and the onsets, and with
        ``civil_war_pressure`` the civil wars of secessions (§13.21)."""
        civil = tuple(self._civil) if self.params.civil_war_pressure else ()
        return (*self._renewed, *self._onsets, *civil)

    # -- places and potentials -------------------------------------------------------

    def _places(self, ctx: SystemContext, state: PolityState) -> _Places:
        units, graph = state.units, ctx.graph
        cities = ctx.world.features.get(self.params.cities)
        forts = set(self.params.fortresses)

        def make() -> _Places:
            if hasattr(units, "central_node"):  # node-set units (G6, the globe)
                return self._node_places(units, cities, forts)
            ids = units.ids
            reps = np.array(
                [shapely.get_coordinates(units.geometry(u).representative_point())[0] for u in ids]
            ).reshape(-1, 2)
            node = dict(zip(ids, graph.nearest_nodes(reps).tolist(), strict=True))
            by_unit: dict[FeatureId, list[tuple[float, FeatureId, int]]] = {u: [] for u in ids}
            fortified = dict.fromkeys(ids, False)
            if cities is not None and len(cities.ids):
                pts = np.array(
                    [
                        shapely.get_coordinates(cities.geometry(c).representative_point())[0]
                        for c in cities.ids
                    ]
                ).reshape(-1, 2)
                where = units.locate(pts)
                cnodes = graph.nearest_nodes(pts).tolist()
                for c, k, gn in zip(cities.ids, where.tolist(), cnodes, strict=True):
                    if k < 0:
                        continue
                    u = ids[k]
                    props = cities.properties(c)
                    by_unit[u].append((-float(props.get("population", 0.0)), c, int(gn)))
                    if c in forts or float(props.get("fortified", 0.0)) > 0:
                        fortified[u] = True
            for u, cs in by_unit.items():
                cs.sort(key=lambda x: (x[0], str(x[1])))
                if cs:
                    node[u] = cs[0][2]
            boundary: dict[FeatureId, set[int]] = {u: set() for u in ids}
            for eid in units.boundary_edges():
                left, right = units.edge_faces(eid)
                for u in (left, right):
                    if u is not None:
                        pts = units.edge_polyline(eid)
                        boundary[u] |= set(graph.nearest_nodes(pts).tolist())
            return _Places(
                node,
                fortified,
                {u: tuple((c, g) for _, c, g in cs) for u, cs in by_unit.items()},
                {u: tuple(sorted(b)) for u, b in boundary.items()},
            )

        deps: tuple[Any, ...] = (units,) if cities is None else (units, cities)
        out: _Places = cached(
            graph, ("border_places", tuple(sorted(map(str, forts)))), make, deps=deps
        )
        return out

    @staticmethod
    def _node_places(units: Any, cities: Any, forts: set[FeatureId]) -> _Places:
        """:class:`_Places` of node-set units (``features.node_units.NodeUnits``, the
        globe, G6): a unit's node is its largest city's node, else its central node (graph
        nodes ``0 .. N - 1`` are the mesh nodes); a city lies in the unit of its nearest
        node; no unit touches a domain boundary (the closed sphere has none)."""
        ids = units.ids
        node = {u: units.central_node(u) for u in ids}
        by_unit: dict[FeatureId, list[tuple[float, FeatureId, int]]] = {u: [] for u in ids}
        fortified = dict.fromkeys(ids, False)
        if cities is not None and len(cities.ids):
            pts = np.array(
                [
                    shapely.get_coordinates(cities.geometry(c).representative_point())[0]
                    for c in cities.ids
                ]
            ).reshape(-1, 2)
            cnodes = units.nearest_nodes(pts)
            for c, gn in zip(cities.ids, cnodes.tolist(), strict=True):
                u = ids[int(units.labels[gn])]
                props = cities.properties(c)
                by_unit[u].append((-float(props.get("population", 0.0)), c, int(gn)))
                if c in forts or float(props.get("fortified", 0.0)) > 0:
                    fortified[u] = True
        for u, cs in by_unit.items():
            cs.sort(key=lambda x: (x[0], str(x[1])))
            if cs:
                node[u] = cs[0][2]
        return _Places(
            node,
            fortified,
            {u: tuple((c, g) for _, c, g in cs) for u, cs in by_unit.items()},
            {u: () for u in ids},
        )

    def _entries(self, polity: FeatureId) -> tuple[FeatureId, ...]:
        for p, units in self.params.entries:
            if p == polity:
                return units
        return ()

    def _cost(
        self, ctx: SystemContext, state: PolityState, polity: FeatureId, kind: str
    ) -> NDArray[np.float64]:
        """Route costs from ``polity``'s cities (``kind="internal"``) or from where its
        external army enters (``"external"``), per graph node; cached per state."""
        key: tuple[Any, ...] = (id(ctx.graph), id(state), polity, kind)
        if self.params.capital:  # the capital may move without a new state
            key = (*key, self._seat.get(polity))
        integrated = self.params.supply_integration and kind == "internal"
        if integrated:  # the bases grow with the years, in the same state too
            key = (*key, ctx.t)
        hit = self._costs.get(key)
        if hit is not None and hit[0] is ctx.graph and hit[1] is state:
            return hit[2]
        places = self._places(ctx, state)
        held = [u for u in state.units.ids if state.controller[u] == polity]
        sources: list[int] = []
        offsets: list[float] = []
        if integrated:
            out = self._integrated_cost(ctx, state, polity, held, places)
        elif kind == "internal":
            sources, offsets, _ = self._city_sources(state, polity, held, places)
        else:
            known = set(state.units.ids)
            entry = [u for u in self._entries(polity) if u in known]
            for u in (*held, *entry):
                sources.extend(places.boundary[u])
            if not sources:
                sources = [places.node[u] for u in entry]
            offsets = [0.0] * len(sources)
        if not integrated:
            out = supply_costs(ctx.graph, sources, offsets)
        if len(self._costs) > 256:
            self._costs.clear()
        self._costs[key] = (ctx.graph, state, out)  # the references keep the ids unique
        return out

    def _integrated_cost(
        self,
        ctx: SystemContext,
        state: PolityState,
        polity: FeatureId,
        held: Sequence[FeatureId],
        places: _Places,
    ) -> NDArray[np.float64]:
        """The internal route costs with ``supply_integration``: from the capital's unit
        at 0 and from every other held unit's node at ``garrison_cost - λ ln κ``, ``κ = 1 -
        exp(-a/τ_I)`` after ``a`` years held (none at ``κ`` = 0); without any source (a
        polity of new land only and no capital), from all its held units at 0 (the rule
        without cities)."""
        sources, offsets, _ = self._integrated_sources(ctx.t, state, polity, held, places)
        if not sources:
            return np.full(ctx.graph.n_nodes, math.inf)
        return supply_costs_from(ctx.graph, sources, offsets)

    def _city_sources(
        self, state: PolityState, polity: FeatureId, held: Sequence[FeatureId], places: _Places
    ) -> tuple[list[int], list[float], list[FeatureId]]:
        """The internal supply sources without ``supply_integration``: the held units'
        cities (the capital's, or the seat's, at 0, the others at ``garrison_cost``), else
        the held units' nodes at 0; graph nodes, offsets and the unit of each."""
        capital = state.polities[polity].capital
        seat = self._seat.get(polity) if self.params.capital else None
        g = param(self.params.garrison_cost)
        sources: list[int] = []
        offsets: list[float] = []
        owners: list[FeatureId] = []
        for u in held:
            for c, node in places.cities[u]:
                sources.append(node)
                offsets.append(0.0 if c == capital or u == seat else g)
                owners.append(u)
        if not sources:
            sources = [places.node[u] for u in held]
            offsets = [0.0] * len(sources)
            owners = list(held)
        return sources, offsets, owners

    def _integrated_sources(
        self,
        t: float,
        state: PolityState,
        polity: FeatureId,
        held: Sequence[FeatureId],
        places: _Places,
    ) -> tuple[list[int], list[float], list[FeatureId]]:
        """The supply sources of :meth:`_integrated_cost`: graph nodes, offsets and the
        unit of each (all held units at 0 if there is none)."""
        p = self.params
        lam, tau = param(p.lambda_logistics), param(p.integration_years)
        g = param(p.garrison_cost)
        seat = self._seat.get(polity) if p.capital else None
        capital = state.polities[polity].capital
        sources: list[int] = []
        offsets: list[float] = []
        owners: list[FeatureId] = []
        for u in held:
            if u == seat or (
                capital is not None and any(c == capital for c, _ in places.cities[u])
            ):
                sources.append(places.node[u])
                offsets.append(0.0)
                owners.append(u)
                continue
            rec = self._held_since.get(u)
            age = t - rec[1] if rec is not None and rec[0] == polity else 0.0
            kappa = 1.0 if math.isinf(age) else -math.expm1(-age / tau)
            if not kappa > 0:
                continue
            sources.append(places.node[u])
            offsets.append(g - lam * math.log(kappa))
            owners.append(u)
        if not sources:
            sources = [places.node[u] for u in held]
            offsets = [0.0] * len(sources)
            owners = list(held)
        return sources, offsets, owners

    def _costs_without_self(
        self,
        ctx: SystemContext,
        state: PolityState,
        polity: FeatureId,
        units: Sequence[FeatureId],
        full: NDArray[np.float64],
        places: _Places,
    ) -> dict[FeatureId, float]:
        """``holding_exclude_self``: each of ``units``' internal supply cost at its node
        from ``polity``'s sources other than the unit itself. ``full`` is the cost from all
        of them (:meth:`_cost`): where it is below the unit's own offsets, its cheapest
        route starts at another source and stays; else one reverse search from the unit's
        node (all such units in one call) gives the least over the other sources."""
        held = [u for u in state.units.ids if state.controller[u] == polity]
        if self.params.supply_integration:
            sources, offsets, owners = self._integrated_sources(ctx.t, state, polity, held, places)
        else:
            sources, offsets, owners = self._city_sources(state, polity, held, places)
        out: dict[FeatureId, float] = {}
        redo: list[FeatureId] = []
        for u in units:
            c = float(full[places.node[u]])
            own = [o for o, w in zip(offsets, owners, strict=True) if w == u]
            if own and not c < min(own) - 1e-9 * max(1.0, abs(min(own))):
                redo.append(u)
            else:
                out[u] = c
        if not redo:
            return out
        src = np.asarray(sources, dtype=np.intp)
        off = np.asarray(offsets, dtype=np.float64)
        who = np.asarray([str(w) for w in owners], dtype=object)
        rev = self._reverse_graph(ctx)
        for k0 in range(0, len(redo), 16):  # rows of n nodes each: in chunks
            chunk = redo[k0 : k0 + 16]
            d = scipy.sparse.csgraph.dijkstra(
                rev, directed=True, indices=[places.node[u] for u in chunk]
            )
            for i, u in enumerate(chunk):
                keep = who != str(u)
                if keep.any():
                    out[u] = float(np.min(off[keep] + d[i, src[keep]]))
                    continue
                rest = [places.node[v] for v in held if v != u]  # no other source
                out[u] = float(np.min(d[i, rest])) if rest else math.inf
        return out

    def _reverse_graph(self, ctx: SystemContext) -> scipy.sparse.csr_matrix:
        """The routing graph with its arcs reversed (row ``i`` of a search from ``x``: the
        cost from ``i`` to ``x``), cached per graph."""
        hit = self._rev
        if hit is not None and hit[0] is ctx.graph:
            return hit[1]
        rev = scipy.sparse.csr_matrix(ctx.graph.to_csgraph().T)
        self._rev = (ctx.graph, rev)
        return rev

    def _update_holdings(self, state: PolityState, t: float) -> None:
        """The year each unit's controller took it (``supply_integration``): units held
        when the model starts count as held since ever."""
        since = -math.inf if not self._holdings_ready else t
        for u in state.units.ids:
            c = state.controller[u]
            if c == UNOWNED:
                self._held_since.pop(u, None)
                continue
            old = self._held_since.get(u)
            if old is None or old[0] != c:
                self._held_since[u] = (c, since)
        self._holdings_ready = True

    def _strengths(self, ctx: SystemContext) -> Mapping[FeatureId, float]:
        out: dict[FeatureId, float] = {}
        if MILITARY_STRENGTH in ctx.state:
            out = {parse_id(k): float(v) for k, v in ctx.state[MILITARY_STRENGTH].items()}
        # a polity born of a secession this year has no strength of last year yet: its
        # share of its parent's (moved from the parent) until the polity system has one
        for rebel, (parent, amount) in list(self._rebel_shift.items()):
            if rebel in out:
                del self._rebel_shift[rebel]
                continue
            out[rebel] = amount
            out[parent] = max(0.0, out.get(parent, 0.0) - amount)
        return out

    def _members(self, state: PolityState, side: FeatureId, t: float) -> tuple[FeatureId, ...]:
        if not self.params.clients_fight:
            return (side,)
        active = _active_set(state)
        clients = sorted(
            {r.a for r in client_index(state).get(side, ()) if r.active(t) and r.a in active},
            key=str,
        )
        return (side, *clients)

    def _potential(
        self,
        ctx: SystemContext,
        state: PolityState,
        members: Sequence[FeatureId],
        nodes: NDArray[np.intp],
        strength: Mapping[FeatureId, float],
    ) -> tuple[NDArray[np.float64], list[Cause]]:
        """``Σ_m S_m(x)`` at graph ``nodes`` over a side's ``members``, and its causes."""
        lam = param(self.params.lambda_logistics)
        total = np.zeros(len(nodes))
        causes: list[Cause] = []
        for m in members:
            fit = self.fitness(m)
            s = strength.get(m, 0.0) * fit
            e = float(state.polities[m].properties.get("external_strength", 0.0)) * fit
            if s > 0:
                total += s * np.exp(-self._cost(ctx, state, m, "internal")[nodes] / lam)
            if e > 0:
                total += e * np.exp(-self._cost(ctx, state, m, "external")[nodes] / lam)
            causes.append(Cause(f"military_strength {m}", s, "soldier-equivalents"))
            if fit < 1.0:
                causes.append(Cause(f"exhaustion {m}", 1.0 - fit))
            if e > 0:
                src = Source(SourceKind.OVERRIDE, f"{m} external_strength", "scenario assumption")
                causes.append(
                    Cause(
                        f"external_strength {m}",
                        e,
                        "soldier-equivalents",
                        provenance=(Provenance.of(src),),
                    )
                )
        return total, causes

    # -- the year's changes ----------------------------------------------------------

    def model_changes(self, ctx: SystemContext, state: PolityState) -> list[BorderChange]:
        """The model's changes of the year, from ``state`` (after the year's scheduled
        changes and interventions)."""
        t = ctx.t
        if t < self._start - 1e-9:
            return []
        out: list[BorderChange] = []
        self._repoint_seats(state)
        track = self.params.supply_integration or self.params.holding_capacity
        if track:
            self._update_holdings(state, t)
        self._step_treaties = []
        self._crisis_now = t

        def apply(work: PolityState, change: BorderChange) -> PolityState:
            # the year a unit's controller took it is the year of the change (§13.26 2)
            work = apply_change(work, change, mesh=ctx.mesh)
            out.append(change)
            if track:
                self._update_holdings(work, t)
            return work

        work = state
        found = self._found(ctx, work)
        if found is not None:
            work = apply(work, found)
        work = self._losses(ctx, work, work, apply, ())
        informed = self.params.peace_hazard_form == "information"
        self._merge_hooks(ctx)
        if informed:
            self._init_beliefs(ctx, work)
        before = work
        for treaty in self._treaties(ctx, work):
            work = apply(work, treaty)
        work = self._losses(ctx, before, work, apply, self._step_treaties)
        self._seat_lost.clear()
        self._update_capitals(ctx, work)
        if self.params.renewal and self._renewals(ctx, work) and informed:
            self._init_beliefs(ctx, work)
        if self.params.onset and self._onset(ctx, work) and informed:
            self._init_beliefs(ctx, work)
        campaign = (
            self._army_campaigns(ctx, work) if self.params.armies else self._campaigns(ctx, work)
        )
        if campaign is not None:
            before = work
            work = apply(work, campaign)
            work = self._losses(ctx, before, work, apply, ())
            self._update_capitals(ctx, work)
        if self.params.exhaustion:
            self._update_weariness(ctx, work)
        else:  # nothing accumulates for a mechanism that is off
            self._enemy_share.clear()
            self._battle_loss.clear()
            self._war_loss.clear()
        if self.params.cohesion:
            secession = self._update_cohesion(ctx, work)
            if secession is not None:
                before = work
                work = apply(work, secession)
                work = self._losses(ctx, before, work, apply, ())
                self._update_capitals(ctx, work)
        if self.params.holding_capacity:
            lost = self._holding(ctx, work)
            if lost is not None:
                before = work
                work = apply(work, lost)
                work = self._losses(ctx, before, work, apply, ())
                self._update_capitals(ctx, work)
            if self.params.holding_mobilization or self.params.holding_taxation:
                self._mob_weight = self._mobilization_weight(ctx, work)
        if informed and self.params.table:
            self._record_beliefs(ctx, work)
        if param(self.params.drift_speed) > 0:
            drift = self._drift_change(ctx, work)
            if drift is not None:
                out.append(drift)
        return out

    def _lose(self, polity: FeatureId, war: str, share: float) -> None:
        """Count a battle's or a siege's loss (a share of the polity's soldiers) for the
        weariness of the war (``war_weariness``)."""
        if self.params.war_weariness:
            key = (polity, war)
            self._war_loss[key] = self._war_loss.get(key, 0.0) + share

    def _war_gain(
        self,
        ctx: SystemContext,
        state: PolityState,
        pol: FeatureId,
        shares: Mapping[str, list[float]],
        people: Mapping[FeatureId, float],
        fiscal: float,
        in_area: float = 1.0,
        war_fiscal: float | None = None,
    ) -> None:
        """Add the year's weariness of each war ``pol`` fights to that war's (§13.17):
        its war year, its casualties (attrition and battle and siege losses in it), the
        people its enemies occupy (times ``in_area``, its share in the area, with
        ``whole_polity_shares``), and an equal share of the polity's extra spending
        ``fiscal`` (``war_fiscal`` given, ``fiscal_field``: each war's own field-army
        cost instead, once, to each war whose sides are all active; §13.25)."""
        p = self.params
        dt = ctx.dt
        wars = [w for w in self._active_wars(ctx.t) if pol in w.sides]
        if not wars:
            return
        owned = [u for u in state.units.ids if state.owner[u] == pol]
        total = sum(people.get(u, 0.0) for u in owned)
        for w in wars:
            enemy = next(s for s in w.sides if s != pol)
            them = set(self._members(state, enemy, ctx.t))
            share = float(np.mean(shares[w.name])) if w.name in shares else 0.0
            cas = param(p.campaign_attrition) * share + self._war_loss.pop((pol, w.name), 0.0)
            occ = (
                sum(people.get(u, 0.0) for u in owned if state.controller[u] in them) / total
                if total > 0
                else 0.0
            )
            if p.whole_polity_shares:
                occ *= in_area
            gain = (
                param(p.war_year_weariness)
                + param(p.casualty_weariness) * cas
                + param(p.occupation_weariness) * occ
            )
            beta = param(p.losing_weariness)
            if beta > 0:  # a losing side tires faster (§13.24; Weisiger 2016)
                sc = self._scores.get(w.name, 0.0)
                losing = max(0.0, -sc) if pol == w.sides[0] else max(0.0, sc)
                gain *= 1.0 + beta * losing
            key = (pol, w.name)
            if war_fiscal is None:
                spent = fiscal / len(wars)
            else:
                spent = war_fiscal if set(w.sides) <= set(state.active) else 0.0
            self._war_weariness[key] = self._war_weariness.get(key, 0.0) + dt * gain + spent

    def war_exhaustion(self, polity: FeatureId, war: str) -> float:
        """``X`` of ``polity`` in the war ``war`` (``war_weariness``): ``1 - exp(-W)`` of
        that war's weariness."""
        return 1.0 - math.exp(-self._war_weariness.get((polity, war), 0.0))

    def _update_weariness(self, ctx: SystemContext, state: PolityState) -> None:
        """Weariness after the year's campaigns (§13.1) and the ``war_exhaustion`` rows."""
        p = self.params
        dt = ctx.dt
        t = ctx.t
        strength = self._strengths(ctx)
        fighting = {
            s for w in self._active_wars(t) if set(w.sides) <= set(state.active) for s in w.sides
        }
        shares, self._enemy_share = self._enemy_share, {}
        surplus = self._totals(ctx, state, SURPLUS)
        people = self._unit_totals(ctx, state, POPULATION)
        # the soldiers' pay where the polity system writes it (herder mobilisation: herders'
        # soldiers cost no grain); else soldier_cost times the soldiers
        paid = (
            {parse_id(k): float(v) for k, v in ctx.state[MILITARY_GRAIN].items()}
            if MILITARY_GRAIN in ctx.state
            else {}
        )
        decay = math.exp(-dt / param(p.recovery_years))
        if param(p.losing_weariness) > 0:  # the scores before this year's weariness
            self._scores = {
                w.name: self._war_score(ctx, state, w)[0]
                for w in self._active_wars(t)
                if set(w.sides) <= set(state.active)
            }
        for pol in state.active:
            rec = state.polities[pol]
            quality = float(rec.properties.get("military_quality", 1.0)) or 1.0
            external = float(rec.properties.get("external_strength", 0.0))
            soldiers = (strength.get(pol, 0.0) + external) / quality
            w0 = self._weariness.get(pol, 0.0)
            cost = float(rec.properties.get("soldier_cost", 0.0))
            own = paid[pol] if pol in paid else strength.get(pol, 0.0) / quality * cost
            measured = pol in strength and surplus.get(pol, 0.0) > 0
            level = own / surplus[pol] if measured else 0.0
            casualties = burden = occupied = 0.0
            war_cost: float | None = None
            in_area = 1.0
            if p.whole_polity_shares:  # the share of the polity in the area (§13.23)
                inside = strength.get(pol, 0.0)
                in_area = inside / (inside + external) if inside + external > 0 else 1.0
                self._in_area[pol] = in_area
            if pol in fighting:
                # per war, the mean over its fronts (each side attacks and defends: two
                # contests of the same armies), summed over the wars the polity fights
                share = sum(float(np.mean(v)) for v in shares.get(pol, {}).values())
                casualties = param(p.campaign_attrition) * soldiers * share
                casualties += self._battle_loss.pop(pol, 0.0) * soldiers
                # the extra burden over the last peace year's (the first war year's if the
                # polity was never at peace in the run)
                if p.fiscal_field:  # the field army's extra cost this year (§13.24)
                    # each war's from its own army (its share of the soldiers), the
                    # polity's the sum over its wars (2026-12-17 owner decision, §13.25)
                    war_cost = param(p.field_cost) * self._army_share.get(pol, 0.0) * level
                    burden = war_cost * sum(
                        1
                        for w in self._active_wars(t)
                        if pol in w.sides and set(w.sides) <= set(state.active)
                    )
                elif measured:
                    burden = level - self._peace_burden.setdefault(pol, level)
                    if p.whole_polity_shares:
                        burden *= in_area
                # the extra spending accumulates over the war and counts when positive
                # (clipping the sum, not each year: a noisy surplus is not weariness)
                f0 = self._fiscal.get(pol, 0.0)
                f1 = f0 + dt * burden
                self._fiscal[pol] = f1
                owned = [u for u in state.units.ids if state.owner[u] == pol]
                total_people = sum(people.get(u, 0.0) for u in owned)
                if total_people > 0:
                    occupied = (
                        sum(people.get(u, 0.0) for u in owned if state.controller[u] != pol)
                        / total_people
                    )
                    if p.whole_polity_shares:
                        occupied *= in_area
                gain = (
                    (0.0 if p.material_exhaustion else param(p.war_year_weariness))
                    + param(p.casualty_weariness) * (casualties / soldiers if soldiers > 0 else 0.0)
                    + param(p.occupation_weariness) * occupied
                )
                fiscal = param(p.fiscal_weariness) * (max(0.0, f1) - max(0.0, f0))
                if p.fiscal_field:  # a cost each war year, not a change of a level
                    fiscal = param(p.fiscal_weariness) * dt * burden
                w1 = w0 + dt * gain + fiscal
                if p.war_weariness:
                    war_fiscal = (
                        None if war_cost is None else param(p.fiscal_weariness) * dt * war_cost
                    )
                    self._war_gain(
                        ctx, state, pol, shares.get(pol, {}), people, fiscal, in_area, war_fiscal
                    )
            else:
                if measured:
                    self._peace_burden[pol] = level
                self._fiscal.pop(pol, None)
                w1 = w0 * decay
            self._weariness[pol] = w1
            if pol in fighting:  # the expected gain of the next war year (§13.11)
                self._gain[pol] = w1 - w0
            else:
                self._gain.pop(pol, None)
            if p.table and (w1 > 0 or pol in fighting):
                ctx.record(
                    "war_exhaustion",
                    polity=str(pol),
                    exhaustion=1.0 - math.exp(-w1),
                    weariness=w1,
                    casualties=casualties,
                    burden=burden,
                    occupied_share=occupied,
                    at_war=pol in fighting,
                )

    def _update_cohesion(self, ctx: SystemContext, state: PolityState) -> BorderChange | None:
        """Stress and cohesion after the year (§13.3), succession crises (keyed draws) and
        the secessions of a crisis year; the ``cohesion`` rows."""
        p = self.params
        t, dt = ctx.t, ctx.dt
        people = self._unit_totals(ctx, state, POPULATION)
        decay = math.exp(-dt / param(p.cohesion_years))
        crises: list[tuple[FeatureId, _Crisis]] = []
        for pol in state.active:
            if state.polities[pol].external:
                continue
            now = sum(people.get(u, 0.0) for u in state.units.ids if state.owner[u] == pol)
            before = self._people.get(pol)
            self._people[pol] = now
            loss = max(0.0, (before - now) / before) if before else 0.0
            s0 = self._stress.get(pol, 0.0)
            s1 = (
                s0 * decay
                + param(p.loss_stress) * loss
                + param(p.exhaustion_stress) * self.exhaustion(pol) * dt
            )
            if pol in self._seat_lost:  # the capital fell this year (§13.21; 0 by default)
                s1 += param(p.capital_loss_stress)
            self._stress[pol] = s1
            k = math.exp(-s1)
            started = False
            c = self._crises.get(pol)
            if c is not None and t >= c.end - 1e-9:
                ctx.log.event(
                    "crisis_end",
                    f"the succession crisis of {pol} ends",
                    region=str(pol),
                    causes=(Cause("crisis since", c.start, "year"),),
                    caused_by=[c.event],
                )
                del self._crises[pol]
                c = None
            if c is None:
                h = param(p.crisis_rate) * math.exp(param(p.crisis_sensitivity) * (1.0 - k))
                rng = ctx.substream("succession", str(pol), f"{t:g}")
                draw = float(rng.random())
                if draw < h * dt:
                    years = float(rng.exponential(param(p.crisis_years)))
                    end = t + max(dt, years)
                    ev = ctx.log.event(
                        "succession_crisis",
                        f"succession crisis in {pol} until {end:.1f} (cohesion {k:.2f})",
                        magnitude=k,
                        unit="cohesion",
                        region=str(pol),
                        causes=(
                            Cause("cohesion", k),
                            Cause("stress", s1),
                            Cause("crisis hazard", h, "per year"),
                            Cause("draw", draw, detail="keyed stream (succession, polity, year)"),
                        ),
                    )
                    c = _Crisis(t, end, ev.id)
                    self._crises[pol] = c
                    started = True
                    for w in self._wars():  # a new ruler is not bound by the paid costs
                        beliefs = self._beliefs.get(w.name)
                        if beliefs is not None and pol in w.sides:
                            k_ = w.sides.index(pol)
                            beliefs.paid_from[k_] = self._weariness.get(pol, 0.0)
            if c is not None:
                crises.append((pol, c))
            if p.table:
                ctx.record(
                    "cohesion",
                    polity=str(pol),
                    cohesion=k,
                    stress=s1,
                    loss=loss,
                    crisis=c is not None,
                    crisis_started=started,
                )
        return self._secessions(ctx, state, crises, people)

    def _secessions(
        self,
        ctx: SystemContext,
        state: PolityState,
        crises: Sequence[tuple[FeatureId, _Crisis]],
        people: Mapping[FeatureId, float],
    ) -> BorderChange | None:
        """Units of polities in crisis that secede this year (keyed draws), founded as new
        polities by connected group, each at civil war with its parent until the crisis
        ends (§13.3)."""
        p = self.params
        t = ctx.t
        lam = param(p.lambda_logistics)
        q0 = param(p.secession_rate)
        places = self._places(ctx, state)
        adj = state.units.adjacency()
        strength = self._strengths(ctx)
        ops: list[Any] = []
        for pol, crisis in crises:
            pretender = self._pretenders.get(crisis.event) if p.one_revolt_per_crisis else None
            if pretender is not None and (
                pretender not in state.active or f"civil war {pretender}" in self._settled
            ):
                continue  # the crisis's rebels are beaten or settled: no other revolt
            k = self.cohesion(pol)
            own = [
                u for u in state.units.ids if state.owner[u] == pol and state.controller[u] == pol
            ]
            if len(own) < 2 or not q0 > 0:
                continue
            far = self._capital_cost(ctx, state, pol)
            leaving = []
            for u in own:
                c = float(far[places.node[u]])
                q = q0 * (1.0 - k) * (1.0 - math.exp(-c / lam)) if math.isfinite(c) else 0.0
                if (
                    q > 0
                    and float(ctx.substream("secession", str(pol), f"{t:g}", str(u)).random())
                    < q * ctx.dt
                ):
                    leaving.append(u)
            if not leaving or len(leaving) == len(own):
                continue
            total = sum(people.get(u, 0.0) for u in own)
            if pretender is not None:  # they join the crisis's rebels
                ops.append(Transfer(tuple(sorted(leaving, key=str)), pretender, kind="secession"))
                share = sum(people.get(u, 0.0) for u in leaving) / total if total > 0 else 0.0
                if pretender in self._rebel_shift:
                    parent, amount = self._rebel_shift[pretender]
                    self._rebel_shift[pretender] = (
                        parent,
                        amount + strength.get(pol, 0.0) * share,
                    )
                ctx.log.event(
                    "secession",
                    f"{len(leaving)} units of {pol} join {pretender}",
                    magnitude=float(len(leaving)),
                    unit="units",
                    region=str(pretender),
                    causes=(
                        Cause("cohesion", k),
                        Cause("secession_rate", q0, "per year"),
                        Cause("population share", share),
                    ),
                    caused_by=[crisis.event],
                )
                continue
            groups = (
                [sorted(leaving, key=str)] if p.one_revolt_per_crisis else _components(leaving, adj)
            )
            for group in groups:
                first = min(group, key=str)
                key = "".join(ch if ch.isalnum() or ch in "_.-" else "_" for ch in str(first))
                rid = parse_id(f"polity:{str(pol).split(':', 1)[1]}-rebels-{t:g}-{key}")
                props = {
                    k_: v
                    for k_, v in state.polities[pol].properties.items()
                    if k_ != "external_strength"
                }
                rec = PolityRecord(rid, props, founded=t, parents=(pol,))
                ops.append(FoundPolity(rec, tuple(group)))
                share = sum(people.get(u, 0.0) for u in group) / total if total > 0 else 0.0
                self._rebel_shift[rid] = (pol, strength.get(pol, 0.0) * share)
                # the rebels' men and grain come from the same tired realm: they start with
                # its weariness (else a fresh rebel "wins" by the exhaustion difference)
                self._weariness[rid] = self._weariness.get(pol, 0.0)
                war = War(f"civil war {rid}", t, max(crisis.end, t + ctx.dt), (pol, rid))
                self._add_war(1, war)
                if p.one_revolt_per_crisis:
                    self._pretenders[crisis.event] = rid
                ctx.log.event(
                    "secession",
                    f"{len(group)} units of {pol} secede as {rid} (civil war until {war.end:.1f})",
                    magnitude=float(len(group)),
                    unit="units",
                    region=str(rid),
                    causes=(
                        Cause("cohesion", k),
                        Cause("secession_rate", q0, "per year"),
                        Cause("population share", share),
                    ),
                    caused_by=[crisis.event],
                )
        if not ops:
            return None
        return BorderChange(
            t,
            tuple(ops),
            self._source("units secede in a succession crisis"),
            "secession",
            detail=", ".join(
                str(op.record.id) if isinstance(op, FoundPolity) else f"{op.to} (joined)"
                for op in ops
            ),
        )

    def _update_capitals(self, ctx: SystemContext, state: PolityState) -> None:
        """Each polity's capital after a change of ``state`` (``capital``, §13.21): the
        scenario's capitals from their dates (if the polity holds the city's unit then);
        a polity without one takes its most populous unit it owns and holds; a polity that
        no longer holds its capital moves it there (``capital`` events)."""
        if not self.params.capital:
            return
        t = ctx.t
        places = self._places(ctx, state)
        unit_of = {c: u for u, cs in places.cities.items() for c, _ in cs}
        unit_ids: set[FeatureId] | None = None
        due: dict[FeatureId, tuple[int, FeatureId]] = {}
        for k, (pol, city, since) in enumerate(self.params.capitals):
            if since <= t + 1e-9 and k not in self._seat_given:
                self._seat_given.add(k)  # an earlier entry of the polity is passed over
                due[pol] = (k, city)
        people: dict[FeatureId, float] | None = None
        for pol in state.active:
            held = [
                u for u in state.units.ids if state.owner[u] == pol and state.controller[u] == pol
            ]
            old = self._seat.get(pol)
            if pol in due:
                _, city = due[pol]
                u = unit_of.get(city)
                if u is None:  # a unit named as the seat (G6)
                    if unit_ids is None:
                        unit_ids = set(state.units.ids)
                    u = city if city in unit_ids else None
                if u is not None and u in held:
                    self._seat[pol] = u
                    self._mark_seat(state, u)
                    if u != old:
                        ctx.log.event(
                            "capital",
                            f"{pol} has its capital at {city} ({u})",
                            region=str(pol),
                            causes=(
                                Cause(
                                    "capital",
                                    None,
                                    detail=f"{city} from {t:g}: a scenario assumption",
                                ),
                            ),
                        )
                    continue
                ctx.log.event(
                    "capital_skipped",
                    f"{pol} does not hold {city}: its capital of {t:g} is not taken up",
                    region=str(pol),
                    causes=(Cause("capital", None, detail="a scenario assumption"),),
                )
            if old is not None and old in held:
                continue
            if old is not None:
                del self._seat[pol]
                self._seat_was[pol] = old
                if state.controller[old] != pol:
                    self._seat_lost.add(pol)
            if not held:
                continue
            old = self._seat_was.pop(pol, None)
            if people is None:
                people = self._unit_totals(ctx, state, POPULATION)
            new = max(held, key=lambda u: (people.get(u, 0.0), str(u)))
            self._seat[pol] = new
            self._mark_seat(state, new)
            why = (
                f"lost {old} (now held by {state.controller[old]})"
                if old is not None
                else "a polity without a capital: its most populous unit"
            )
            ctx.log.event(
                "capital",
                f"{pol} has its capital at {new} ({why})",
                region=str(pol),
                causes=(
                    Cause(
                        "population of the unit",
                        people.get(new, 0.0),
                        "persons",
                        detail=why,
                    ),
                ),
            )

    def _mark_seat(self, state: PolityState, u: FeatureId) -> None:
        pt = state.units.geometry(u).representative_point()
        self._seat_point[u] = (float(pt.x), float(pt.y))

    def _repoint_seats(self, state: PolityState) -> None:
        """Capitals whose unit a border change removed (merged, split, replaced) move to
        the unit that now holds the old unit's point (review 2026-12-17; none there: the
        polity has no capital and takes one in ``_update_capitals``)."""
        ids = set(state.units.ids)
        gone = {u for u in (*self._seat.values(), *self._seat_was.values()) if u not in ids}
        if not gone:
            return
        order = sorted(gone, key=str)
        found = state.units.locate([self._seat_point[u] for u in order])
        to = {
            u: (state.units.ids[int(k)] if k >= 0 else None)
            for u, k in zip(order, found, strict=True)
        }
        for seats in (self._seat, self._seat_was):
            for pol, u in list(seats.items()):
                if u in gone:
                    new = to[u]
                    if new is None:
                        del seats[pol]
                    else:
                        seats[pol] = new
                        self._seat_point[new] = self._seat_point[u]

    def _capital_cost(
        self, ctx: SystemContext, state: PolityState, polity: FeatureId
    ) -> NDArray[np.float64]:
        """Route cost from the polity's capital (else its most populous unit) per node."""
        places = self._places(ctx, state)
        seat = self._seat.get(polity) if self.params.capital else None
        if seat is not None:
            return supply_costs(ctx.graph, [places.node[seat]], [0.0])
        capital = state.polities[polity].capital
        source: int | None = None
        for u in state.units.ids:
            for c, node in places.cities[u]:
                if c == capital:
                    source = node
        if source is None:
            people = self._unit_totals(ctx, state, POPULATION)
            own = [u for u in state.units.ids if state.owner[u] == polity]
            if not own:
                raise ValueError(f"{polity} owns no unit")
            best = max(own, key=lambda u: (people.get(u, 0.0), str(u)))
            source = places.node[best]
        return supply_costs(ctx.graph, [source], [0.0])

    def _totals(self, ctx: SystemContext, state: PolityState, name: str) -> dict[FeatureId, float]:
        """Last year's nodal ``name`` summed per polity (by controller; {} if absent)."""
        if name not in ctx.state:
            return {}
        rows = self._unit_totals(ctx, state, name)
        out: dict[FeatureId, float] = {}
        for u, v in rows.items():
            c = state.controller[u]
            out[c] = out.get(c, 0.0) + v
        return out

    def _unit_totals(
        self, ctx: SystemContext, state: PolityState, name: str
    ) -> dict[FeatureId, float]:
        """Last year's nodal ``name`` summed per unit ({} if absent)."""
        if name not in ctx.state:
            return {}
        values = np.asarray(ctx.state[name], dtype=np.float64)
        per = np.asarray(unit_shares(state.units, ctx.mesh).shares @ values).reshape(-1)
        return dict(zip(state.units.ids, per.tolist(), strict=True))

    def _source(self, detail: str) -> Source:
        return Source(SourceKind.MODEL, _SOURCE, detail)

    def _active_wars(self, t: float) -> list[War]:
        """The wars active at ``t`` and not settled, in the order of :meth:`_wars` (from
        the index of open wars: the same list as filtering every war ever fought)."""
        return [w for w in self._open_wars() if w.active(t)]

    def _open_wars(self) -> tuple[War, ...]:
        """The wars not settled, in the order of :meth:`_wars` (the war index)."""
        hooks, civil, renewed, onsets = self._open
        return (*hooks, *civil, *renewed, *onsets)

    def _add_war(self, kind: int, war: War) -> None:
        """Record a new war of ``kind`` (1 civil, 2 renewed, 3 onset) and index it unless
        its name is settled already."""
        (None, self._civil, self._renewed, self._onsets)[kind].append(war)  # type: ignore[union-attr]
        if war.name not in self._settled:
            self._open[kind].append(war)

    def _settle(self, name: str) -> None:
        """Mark the wars named ``name`` settled and drop them from the war index."""
        self._settled.add(name)
        for lst in self._open:
            if any(w.name == name for w in lst):
                lst[:] = [w for w in lst if w.name != name]

    def _wars(self) -> tuple[War, ...]:
        """The scenario's wars, the civil wars of secessions (§13.3) and the renewed
        truces (§13.15)."""
        return (*self.params.wars, *self._civil, *self._renewed, *self._onsets)

    def _is_civil(self, w: War) -> bool:
        return any(w is c for c in self._civil)

    def cohesion(self, polity: FeatureId) -> float:
        """``K_p = exp(-S_p)`` (1 without the cohesion mechanism)."""
        if not self.params.cohesion:
            return 1.0
        return math.exp(-self._stress.get(polity, 0.0))

    def in_crisis(self, polity: FeatureId, t: float) -> bool:
        """Whether ``polity`` is in a succession crisis at ``t``."""
        c = self._crises.get(polity)
        return c is not None and c.start <= t < c.end

    def exhaustion(self, polity: FeatureId) -> float:
        """``X_p = 1 - exp(-W_p)`` (0 without the exhaustion mechanism)."""
        if not self.params.exhaustion:
            return 0.0
        return 1.0 - math.exp(-self._weariness.get(polity, 0.0))

    def fitness(self, polity: FeatureId) -> float:
        """The share of a polity's strength it can still field: ``1 - min(X_p, x_collapse)``.
        The cap binds only where the date of peace is history's (the outcomes mode): a
        modelled war ends once a side reaches ``x_collapse``."""
        fit = 1.0 - min(self.exhaustion(polity), param(self.params.collapse_exhaustion))
        if self._crisis_now is not None and self.in_crisis(polity, self._crisis_now):
            fit *= 1.0 - param(self.params.crisis_penalty)
        return fit

    def _early_peace(self, ctx: SystemContext, w: War, state: PolityState) -> Cause | None:
        """Whether the active war ``w`` ends this year before its hook's end (§13.1), as
        the cause of the peace; never in the outcomes mode with the war's outcome set."""
        p = self.params
        t = ctx.t
        if not (p.exhaustion or p.cohesion) or not w.active(t):
            return None
        if p.outcomes and w.outcome is not None:
            return None
        if not set(w.sides) <= set(state.active):
            return None
        xa, xb = self.exhaustion(w.sides[0]), self.exhaustion(w.sides[1])
        collapse = param(p.collapse_exhaustion)
        if p.collapse_when_losing:  # only a side that is losing collapses (§13.20)
            if max(xa, xb) >= collapse:
                s0 = self._war_score(ctx, state, w)[0]
                down = [
                    (x, side, sc_)
                    for x, side, sc_ in ((xa, w.sides[0], s0), (xb, w.sides[1], -s0))
                    if x >= collapse and sc_ < 0
                ]
                if down:
                    x, who, sc_ = max(down, key=lambda d: d[0])
                    return Cause(
                        "collapse",
                        x,
                        detail=f"{who} exhausted beyond {collapse:g}, war score {sc_:+.2f}",
                    )
        elif max(xa, xb) >= collapse:
            who = w.sides[0] if xa >= xb else w.sides[1]
            return Cause("collapse", max(xa, xb), detail=f"{who} exhausted beyond {collapse:g}")
        if p.war_weariness:  # the will to make peace: this war's weariness (§13.17)
            xa = self.war_exhaustion(w.sides[0], w.name)
            xb = self.war_exhaustion(w.sides[1], w.name)
        ua, ub, score, sc = xa, xb, "", 0.0
        if p.bargaining:  # a losing side is the more willing: u = 1 - (1 - X)(1 - max(0, -s))
            sc = self._war_score(ctx, state, w)[0]
            la, lb = (abs(sc), abs(sc)) if p.winner_score else (max(0.0, -sc), max(0.0, sc))
            ua = 1.0 - (1.0 - xa) * (1.0 - la)
            ub = 1.0 - (1.0 - xb) * (1.0 - lb)
            score = f"; war score {sc:+.2f}"
        if p.cohesion:  # a polity in a succession crisis seeks peace (§13.3)
            phi = param(p.crisis_penalty)
            if self.in_crisis(w.sides[0], t):
                ua = 1.0 - (1.0 - ua) * (1.0 - phi)
                score += f"; crisis in {w.sides[0]}"
            if self.in_crisis(w.sides[1], t):
                ub = 1.0 - (1.0 - ub) * (1.0 - phi)
                score += f"; crisis in {w.sides[1]}"
        ea = eb = 0.5
        ca = cb = da = db = 0.0
        wa = wb = 0.0
        beliefs = self._beliefs.get(w.name)
        if beliefs is not None:
            ea, eb = beliefs.expect(0), beliefs.expect(1)
            ca, cb, da, db = self._war_costs(ctx, state, w)
            score += (
                f"; beliefs {ea:.2f}, {eb:.2f}; costs {ca:.2f}, {cb:.2f}; paid {da:.2f}, {db:.2f}"
            )
            if p.war_weariness_terms:  # this war's weariness (war_weariness)
                wa, wb = self._terms_weariness(w, 0), self._terms_weariness(w, 1)
                score += f"; weary {wa:.2f}, {wb:.2f}"
        terms = PeaceTerms(
            xa, xb, ua, ub, sc, t - w.start, param(p.peace_hazard), ea, eb, ca, cb, da, db, wa, wb
        )
        h = float(PEACE_HAZARDS[p.peace_hazard_form](terms)) * ctx.dt
        if not h > 0:
            return None
        draw = float(ctx.substream("peace", w.name, f"{t:g}").random())
        if draw < h:
            return Cause(
                "early peace",
                h,
                "probability",
                detail=f"X={xa:.2f}, {xb:.2f}{score}; draw {draw:.3f}",
            )
        return None

    # -- beliefs (§13.8, the "information" peace hazard) -------------------------------

    def _init_beliefs(self, ctx: SystemContext, state: PolityState) -> None:
        """Both sides' priors for each war in its first year (both sides present): the
        contest probability of their whole strengths ``π_0``, each side's log-odds of it
        shifted toward itself by ``belief_bias`` with an error of sd ``belief_noise``
        (keyed draw ``("belief", war, side)``), weighted ``belief_weight`` battles."""
        p = self.params
        t = ctx.t
        active = set(state.active)
        wars = [
            w
            for w in self._active_wars(t)
            if set(w.sides) <= active and w.name not in self._beliefs
        ]
        if not wars:
            return
        strength = self._strengths(ctx)
        n0 = param(p.belief_weight)
        bias, sd = param(p.belief_bias), param(p.belief_noise)
        for w in wars:
            a, b = w.sides
            pi0 = self._balance(ctx, state, a, b, strength, front=p.front_balance)
            lo = math.log(pi0 / (1.0 - pi0))
            ra = float(ctx.substream("belief", w.name, str(a)).normal())
            rb = float(ctx.substream("belief", w.name, str(b)).normal())
            ma = 1.0 / (1.0 + math.exp(-(lo + bias + sd * ra)))
            mb = 1.0 / (1.0 + math.exp(-(lo - bias + sd * rb)))  # b's belief of a's chance
            self._beliefs[w.name] = _Beliefs(
                n0 * ma,
                n0 * (1.0 - ma),
                n0 * mb,
                n0 * (1.0 - mb),
                paid_from=[self._weariness.get(a, 0.0), self._weariness.get(b, 0.0)],
            )

    def _balance(
        self,
        ctx: SystemContext,
        state: PolityState,
        a: FeatureId,
        b: FeatureId,
        strength: Mapping[FeatureId, float],
        front: bool = False,
    ) -> float:
        """Side ``a``'s chance in a contest of the two sides' whole strengths fielded
        (with their clients and external strength, times their fitness), in [0.01,
        0.99]; 0.5 if neither has any. ``front``: at the front instead
        (:meth:`_front_balance`)."""
        t = ctx.t
        if front:
            pi_front = self._front_balance(ctx, state, a, b, strength)
            if pi_front is not None:
                return pi_front

        def total(side: FeatureId) -> float:
            out = 0.0
            for m in self._members(state, side, t):
                ext = float(state.polities[m].properties.get("external_strength", 0.0))
                out += (strength.get(m, 0.0) + ext) * self.fitness(m)
            return out

        ta, tb = total(a), total(b)
        if not ta + tb > 0:
            return 0.5
        pi = capture_probability(ta, tb, gamma=param(self.params.gamma))
        return min(0.99, max(0.01, pi))

    def _front_balance(
        self,
        ctx: SystemContext,
        state: PolityState,
        a: FeatureId,
        b: FeatureId,
        strength: Mapping[FeatureId, float],
    ) -> float | None:
        """Side ``a``'s expected share of the front (``front_balance``): the mean over the
        contested units (both sides' front units against each other) of ``a``'s contest
        chance with the two sides' control potentials there, in [0.01, 0.99]; 0.5 if
        neither side has strength there; ``None`` without a front (the two do not touch:
        the whole strengths)."""
        t = ctx.t
        ma, mb = self._members(state, a, t), self._members(state, b, t)
        sa, sb = set(ma), set(mb)
        units = set(self._pool(state, sa, sb, self._entries(b)))
        units |= set(self._pool(state, sb, sa, self._entries(a)))
        if not units:
            return None
        places = self._places(ctx, state)
        nodes = np.array([places.node[u] for u in sorted(units, key=str)], dtype=np.intp)
        pa = self._potential(ctx, state, ma, nodes, strength)[0]
        pb = self._potential(ctx, state, mb, nodes, strength)[0]
        gamma = param(self.params.gamma)
        chances = [
            capture_probability(float(x), float(y), gamma=gamma)
            for x, y in zip(pa, pb, strict=True)
            if x + y > 0
        ]
        if not chances:
            return 0.5
        return min(0.99, max(0.01, sum(chances) / len(chances)))

    # -- truce and renewal (§13.15) -----------------------------------------------------

    def _truce(
        self,
        ctx: SystemContext,
        state: PolityState,
        w: War,
        causes: Sequence[Cause],
        event: int,
    ) -> None:
        """The truce the peace ending ``w`` (between polities) leaves."""
        a, b = w.sides
        if a not in state.active or b not in state.active:
            self._truces.pop(frozenset(w.sides), None)
            return
        s = next(
            (float(c.value) for c in causes if c.name == "war score" and c.value is not None), None
        )
        if s is None:
            s = self._war_score(ctx, state, w)[0]
        s = max(-1.0, min(1.0, s))
        pi = self._balance(ctx, state, a, b, self._strengths(ctx), front=self.params.front_balance)
        unsettled = min(1.0, 1.0 - abs(s) + abs(0.5 * (1.0 + s) - pi))
        root = w.name.split(" renewal ", 1)[0]
        self._truces[frozenset(w.sides)] = _Truce(w, root, ctx.t, pi, s, unsettled, event)

    def _renewals(self, ctx: SystemContext, state: PolityState) -> bool:
        """Truces that fail this year (keyed draws ``("renewal", root, a, b, year)``):
        each starts a war of the model's own between the same two sides, from this year
        to ``renewal_max_years`` on. Whether any did."""
        p = self.params
        t = ctx.t
        if not self._truces:
            return False
        active = set(state.active)
        at_war = {frozenset(w.sides) for w in self._active_wars(t)}
        strength = self._strengths(ctx)
        h0, b_shift = param(p.renewal_hazard), param(p.renewal_shift)
        b_unsettled, tau = param(p.renewal_unsettled), param(p.renewal_decay_years)
        started = False
        self._renew_h = {}
        for key in list(self._truces):
            tr = self._truces[key]
            a, b = tr.war.sides
            if a not in active or b not in active or key in at_war:
                del self._truces[key]  # a side is gone, or they are at war again (a hook)
                continue
            if t <= tr.t + 1e-9:
                continue
            # no land contact between the two camps: no draw this year; the truce stays
            # and keeps ageing (docs/p6-borders.md §13.27)
            contact = self._contact(state, t, a, b)
            if contact not in CONTACT:
                if p.table:
                    ctx.record(
                        "war_renewal",
                        a=str(a),
                        b=str(b),
                        war=tr.root,
                        truce=tr.t,
                        contact=contact,
                        hazard=math.nan,
                        draw=math.nan,
                        started=False,
                    )
                continue
            pi = self._balance(ctx, state, a, b, strength, front=p.front_balance)
            shift = math.log(pi / (1.0 - pi)) - math.log(tr.balance / (1.0 - tr.balance))
            # the side the shift favours wants to revise (with no shift: the side the
            # terms disfavoured); its exhaustion and a crisis raise its cost of renewal
            rev = a if shift > 0 or (shift == 0 and tr.score < 0) else b
            years = t - tr.t
            h = (
                h0
                * math.exp(b_shift * abs(shift) + b_unsettled * tr.unsettled - years / tau)
                * self.fitness(rev)
            )
            self._renew_h[key] = h
            draw = float(ctx.substream("renewal", tr.root, str(a), str(b), f"{t:g}").random())
            fired = draw < h * ctx.dt
            if p.table:
                ctx.record(
                    "war_renewal",
                    a=str(a),
                    b=str(b),
                    war=tr.root,
                    truce=tr.t,
                    contact=contact,
                    hazard=h,
                    draw=draw,
                    started=fired,
                )
            if not fired:
                continue
            del self._truces[key]
            w = replace(
                tr.war,
                name=f"{tr.root} renewal {t:g}",
                start=t,
                end=t + param(p.renewal_max_years),
                outcome=None,
            )
            self._add_war(2, w)
            src = self._source(f"truce of {tr.t:g} renewed")
            ctx.log.event(
                "war",
                f"{w.name}: {a} against {b} until {w.end:g} (truce of {tr.t:g} renewed by "
                f"{rev}; balance {tr.balance:.2f} -> {pi:.2f}, unsettled {tr.unsettled:.2f})",
                magnitude=h,
                unit="probability",
                region=f"{a}|{b}",
                causes=(
                    Cause(w.name, None, detail="renewal", provenance=(Provenance.of(src),)),
                    Cause("renewal hazard", h, "per year"),
                    Cause("strength shift", shift, "log-odds", detail=f"in favour of {rev}"),
                    Cause("unsettled", tr.unsettled),
                    Cause("years since the peace", years, "years"),
                    Cause(f"fitness {rev}", self.fitness(rev)),
                    Cause("draw", draw, detail="keyed stream (renewal, root, a, b, year)"),
                    Cause("contact", None, detail=contact),
                ),
                caused_by=[tr.event],
            )
            started = True
        return started

    # -- war onset (§13.16) -------------------------------------------------------------

    def _heads(self, state: PolityState, t: float) -> dict[FeatureId, FeatureId]:
        """Each active polity's head: its patron if it is an active client (a client's
        wars are its patron's), else itself."""
        active = set(state.active)
        out = {pol: pol for pol in state.active}
        if self.params.clients_fight:
            for r in state.relations:
                if r.kind == "client" and r.active(t) and r.a in active and r.b in active:
                    out[r.a] = r.b
        return out

    def _edges(
        self, state: PolityState
    ) -> tuple[dict[tuple[FeatureId, FeatureId], float], dict[FeatureId, float]]:
        """The length (m) of the edge each two neighbouring units share (keyed both
        ways) and each unit's perimeter, cached on the units layer."""
        units = state.units

        def make() -> tuple[dict[tuple[FeatureId, FeatureId], float], dict[FeatureId, float]]:
            if hasattr(units, "shared_lengths"):  # node-set units (G6): the dual cells
                lengths: tuple[dict[tuple[FeatureId, FeatureId], float], dict[FeatureId, float]]
                lengths = units.shared_lengths()
                return lengths
            adj = units.adjacency()
            shared: dict[tuple[FeatureId, FeatureId], float] = {}
            perimeter: dict[FeatureId, float] = {}
            for u in units.ids:
                gu = units.geometry(u)
                perimeter[u] = float(gu.length)
                for v in adj.get(u, ()):
                    if (u, v) in shared:
                        continue
                    length = float(gu.boundary.intersection(units.geometry(v).boundary).length)
                    shared[(u, v)] = shared[(v, u)] = length
            return shared, perimeter

        out: tuple[dict[tuple[FeatureId, FeatureId], float], dict[FeatureId, float]] = cached(
            units, ("onset_edges",), make
        )
        return out

    def _frontiers(
        self,
        state: PolityState,
        heads: Mapping[FeatureId, FeatureId],
        direct: set[frozenset[FeatureId]] | None = None,
    ) -> dict[frozenset[FeatureId], float]:
        """The frontier length (m) of each two heads whose units touch (by controller); a
        gateway that holds no unit borders the holders of its entry units along their
        edges not shared with the holder's other units (§13.16). ``direct``: filled with
        the two controllers (not heads) of every such touch."""
        shared, perimeter = self._edges(state)
        none = str(UNOWNED)

        def head(u: FeatureId) -> FeatureId | None:
            h = heads.get(state.controller[u])
            return None if h is None or str(h) == none else h

        out: dict[frozenset[FeatureId], float] = {}
        for (u, v), length in shared.items():
            if str(u) >= str(v):
                continue
            a, b = head(u), head(v)
            if a is None or b is None or a == b:
                continue
            k = frozenset((a, b))
            out[k] = out.get(k, 0.0) + length
            if direct is not None:
                direct.add(frozenset((state.controller[u], state.controller[v])))
        held = {heads.get(state.controller[u]) for u in state.units.ids}
        adj = state.units.adjacency()
        for g, _ in self.params.gateways:
            if g not in heads or heads[g] in held:
                continue
            for u in self._entries(g):
                j = head(u)
                if j is None or j == heads[g]:
                    continue
                inner = sum(shared[(u, v)] for v in adj.get(u, ()) if head(v) == j)
                k = frozenset((heads[g], j))
                out[k] = out.get(k, 0.0) + max(0.0, perimeter[u] - inner)
                if direct is not None:
                    direct.add(frozenset((g, state.controller[u])))
        return out

    def _contacts(
        self, state: PolityState, t: float
    ) -> tuple[
        dict[FeatureId, FeatureId], dict[frozenset[FeatureId], float], set[frozenset[FeatureId]]
    ]:
        """The heads (:meth:`_heads`), the heads' frontier lengths (:meth:`_frontiers`) and
        the controllers in direct contact, of ``state`` at ``t`` (computed once for the
        renewals and the onset of a year)."""
        f = self._fronts
        if f is not None and f[0] is state and f[1] == t:
            return f[2], f[3], f[4]
        heads = self._heads(state, t)
        direct: set[frozenset[FeatureId]] = set()
        lengths = self._frontiers(state, heads, direct)
        self._fronts = (state, t, heads, lengths, direct)
        return heads, lengths, direct

    def _contact(self, state: PolityState, t: float, a: FeatureId, b: FeatureId) -> str:
        """The land contact of ``a``'s and ``b``'s camps (each with its clients, the
        onset's heads) at the decision: ``land`` if the two touch directly (by controller;
        a gateway without units: one of its entry units is the other's), ``vassal`` if the
        camps touch only through a client, ``same camp`` if the two have one head, else
        ``none``. Contact is a frontier of positive length, as the onset's neighbours."""
        heads, lengths, direct = self._contacts(state, t)
        ha, hb = heads.get(a, a), heads.get(b, b)
        if ha == hb:
            return "same camp"
        if not lengths.get(frozenset((ha, hb)), 0.0) > 0.0:
            return "none"
        return "land" if frozenset((a, b)) in direct else "vassal"

    def _onset_shares(
        self,
        ctx: SystemContext,
        state: PolityState,
        heads: Mapping[FeatureId, FeatureId],
    ) -> tuple[dict[FeatureId, float], dict[FeatureId, float], bool]:
        """Each head's food shortfall ``F`` (the population-weighted ``max(0, 1 - φ/φ_f)``
        averaged over ``onset_food_years``, in units of ``onset_food_scale``) and pastoral
        share ``p``; whether the precipitation layer was there (else ``p`` = 0)."""
        p = self.params
        if self._pastoral is None:
            n = ctx.mesh.n_nodes
            if ctx.has_layer(PRECIPITATION.name):
                rain = np.asarray(ctx.sample(PRECIPITATION.name).values, dtype=np.float64)
                irr = (
                    np.asarray(ctx.sample(IRRIGATED_FRACTION.name).values, dtype=np.float64)
                    if ctx.has_layer(IRRIGATED_FRACTION.name)
                    else np.zeros(n)
                )
                self._pastoral = (rain < param(p.onset_steppe_rain)) & (
                    irr < param(p.onset_steppe_irrigated)
                )
                self._pastoral_data = True
            else:
                self._pastoral = np.zeros(n, dtype=bool)
                self._pastoral_data = False
        if POPULATION not in ctx.state:
            return {}, {}, self._pastoral_data
        pop = np.asarray(ctx.state[POPULATION], dtype=np.float64)
        sh = unit_shares(state.units, ctx.mesh).shares
        u_pop = np.asarray(sh @ pop).reshape(-1)
        u_past = np.asarray(sh @ (pop * self._pastoral)).reshape(-1)
        if FOOD_RATIO in ctx.state:
            phi = np.asarray(ctx.state[FOOD_RATIO], dtype=np.float64)
            d = np.maximum(0.0, 1.0 - phi / param(p.onset_famine_threshold))
            u_def = np.asarray(sh @ (pop * d)).reshape(-1)
        else:
            u_def = np.zeros_like(u_pop)
        tot: dict[FeatureId, list[float]] = {}
        index = {u: k for k, u in enumerate(state.units.ids)}
        for u, k in index.items():
            h = heads.get(state.controller[u])
            if h is None:
                continue
            row = tot.setdefault(h, [0.0, 0.0, 0.0])
            row[0] += float(u_pop[k])
            row[1] += float(u_def[k])
            row[2] += float(u_past[k])
        for g, _ in self.params.gateways:  # a gateway without units: its entry units
            if g in heads and heads[g] == g and g not in tot:
                ks = [index[u] for u in self._entries(g) if u in index]
                tot[g] = [
                    float(u_pop[ks].sum()),
                    0.0,
                    float(u_past[ks].sum()),
                ]
        keep = max(1, round(param(p.onset_food_years)))
        scale = param(p.onset_food_scale)
        food: dict[FeatureId, float] = {}
        past: dict[FeatureId, float] = {}
        for h, (n_, d_, s_) in tot.items():
            hist = self._hunger.setdefault(h, [])
            hist.append(d_ / n_ if n_ > 0 else 0.0)
            del hist[:-keep]
            food[h] = (sum(hist) / len(hist)) / scale if scale > 0 else 0.0
            past[h] = s_ / n_ if n_ > 0 else 0.0
        return food, past, self._pastoral_data

    def _claim(self, ctx: SystemContext, state: PolityState, i: FeatureId, j: FeatureId) -> float:
        """``C``: the value to ``i`` of the units it ceded to ``j`` at a peace and ``j``
        still owns, decayed with ``τ_C``, over that and ``i``'s front against ``j``."""
        lost = [(u, tc) for u, tc in self._claims.get((i, j), []) if state.owner[u] == j]
        if not lost:
            return 0.0
        t = ctx.t
        tau = param(self.params.onset_claims_years)
        mine = set(self._members(state, i, t))
        theirs = set(self._members(state, j, t))
        front = set(self._pool(state, mine, theirs, self._entries(j)))
        units = sorted(front | {u for u, _ in lost}, key=str)
        vals = self._values(ctx, state, units, i)
        total = sum(vals.values())
        if not total > 0:
            return 0.0
        decay = {u: math.exp(-(t - tc) / tau) for u, tc in lost}
        return min(1.0, sum(vals[u] * w for u, w in decay.items()) / total)

    @staticmethod
    def _pair_key(key: frozenset[FeatureId]) -> tuple[str, ...]:
        return tuple(sorted(map(str, key)))

    def _onset(self, ctx: SystemContext, state: PolityState) -> bool:
        """Wars that start this year between neighbouring polities not at war (§13.16;
        keyed draws ``("onset", a, b, year)``, ``a < b``), with the hazard of the survey's
        §6.2 and the initiator drawn by the ratio of the directed hazards; the
        ``war_onset`` rows. Whether any did."""
        p = self.params
        t, dt = ctx.t, ctx.dt
        on = p.onset_terms
        tau_r = param(p.onset_rivalry_years)
        if not self._onset_ready:  # the years at war before the start, decayed to it
            self._onset_ready = True
            t0 = self._start
            for w in p.onset_history:
                ws, we = min(w.start, t0), min(w.end, t0)
                k = frozenset(w.sides)
                r0 = self._rivalry.get(k, (0.0, t0))[0]
                share = math.exp(-(t0 - we) / tau_r) - math.exp(-(t0 - ws) / tau_r)
                self._rivalry[k] = (min(1.0, r0 + share), t0)
        heads, lengths, direct = self._contacts(state, t)
        food, past, rain_data = self._onset_shares(ctx, state, heads)
        active = self._active_wars(t)
        fighting: set[frozenset[FeatureId]] = set()
        wars_of: dict[FeatureId, int] = {}
        for w in active:
            a_, b_ = (heads.get(s, s) for s in w.sides)
            fighting.add(frozenset((a_, b_)))
            for s in (a_, b_):
                wars_of[s] = wars_of.get(s, 0) + 1
        strength = self._strengths(ctx)
        h0, l0, alpha = param(p.onset_hazard), param(p.onset_length), param(p.onset_length_exponent)
        b_p, b_d, tau_d = param(p.onset_parity), param(p.onset_shift), param(p.onset_shift_years)
        b_r, l_cap = param(p.onset_rivalry), param(p.onset_length_cap)
        # R: the share of recent years at war (this year's state counts for this year)
        for key in sorted(set(lengths) | fighting | set(self._rivalry), key=self._pair_key):
            r0, t_ref = self._rivalry.get(key, (0.0, t - dt))
            decay = math.exp(-(t - t_ref) / tau_r)
            self._rivalry[key] = (r0 * decay + (1.0 - decay) * (key in fighting), t)
        b_c, b_o = param(p.onset_claims), param(p.onset_weakness)
        b_f, b_n = param(p.onset_food), param(p.onset_steppe)
        keep = 1.0 - math.exp(-dt / tau_d)
        started = False
        for key in sorted(lengths, key=self._pair_key):
            a, b = sorted(key, key=str)
            pi = self._balance(ctx, state, a, b, strength, front=p.onset_front_balance)
            lo = math.log(pi / (1.0 - pi))
            mean = self._onset_mean.get(key, lo)
            self._onset_mean[key] = mean + (lo - mean) * keep
            if key in fighting:
                continue
            truce = key in self._truces
            shift = lo - mean if ("shift" in on and not truce) else 0.0
            length = lengths[key]
            f_len = min(length / l0, l_cap) ** alpha if "length" in on else 1.0
            f_par = math.exp(-b_p * abs(2.0 * pi - 1.0)) if "parity" in on else 1.0
            rivalry = self._rivalry[key][0] if "rivalry" in on else 0.0
            ca = cb = 0.0
            if "claims" in on:
                ca, cb = self._claim(ctx, state, a, b), self._claim(ctx, state, b, a)
            fit = {x: self.fitness(x) for x in (a, b)}
            weak = {x: min(1.0, 1.0 - fit[x] + 1.0 - 1.0 / (wars_of.get(x, 0) + 1)) for x in (a, b)}
            if "weakness" not in on:
                weak = {a: 0.0, b: 0.0}
            fa, fb = (food.get(a, 0.0), food.get(b, 0.0)) if "food" in on else (0.0, 0.0)
            steppe = abs(past.get(a, 0.0) - past.get(b, 0.0)) if "steppe" in on else 0.0
            fits = fit if "fitness" in on else {a: 1.0, b: 1.0}
            base = h0 * f_len * f_par * math.exp(b_r * rivalry + b_n * steppe)
            h = (
                base
                * math.exp(b_d * abs(shift) + b_c * max(ca, cb) + b_o * (weak[a] + weak[b]))
                * math.exp(b_f * max(fa, fb))
                * max(fits[a], fits[b])
            )
            h_ab = (
                base
                * math.exp(b_d * max(0.0, shift) + b_c * ca + b_o * weak[b] + b_f * fa)
                * fits[a]
            )
            h_ba = (
                base
                * math.exp(b_d * max(0.0, -shift) + b_c * cb + b_o * weak[a] + b_f * fb)
                * fits[b]
            )
            contact = "none" if not length > 0 else "land" if key in direct else "vassal"
            rng = ctx.substream("onset", str(a), str(b), f"{t:g}")
            draw = float(rng.random())
            fired = h > 0 and draw < 1.0 - math.exp(-h * dt)
            who: FeatureId | None = None
            if fired:
                share = h_ab / (h_ab + h_ba) if h_ab + h_ba > 0 else 0.5
                who = a if float(rng.random()) < share else b
            if p.table:
                ctx.record(
                    "war_onset",
                    a=str(a),
                    b=str(b),
                    hazard=h,
                    hazard_ab=h_ab,
                    hazard_ba=h_ba,
                    renewal_hazard=self._renew_h.get(key, 0.0),
                    length_km=length / 1e3,
                    balance=pi,
                    shift=shift,
                    truce=truce,
                    rivalry=rivalry,
                    claims_a=ca,
                    claims_b=cb,
                    weakness_a=weak[a],
                    weakness_b=weak[b],
                    food_a=fa,
                    food_b=fb,
                    steppe=steppe,
                    steppe_data=rain_data,
                    fitness_a=fit[a],
                    fitness_b=fit[b],
                    draw=draw,
                    started=fired,
                    initiator=str(who) if who is not None else "",
                    contact=contact,
                )
            if who is None:
                continue
            other = b if who == a else a
            name = f"{str(who).split(':', 1)[-1]}-{str(other).split(':', 1)[-1]} war of {t:g}"
            w = War(name, t, t + param(p.onset_max_years), (who, other))
            self._add_war(3, w)
            fighting.add(key)
            src = self._source("war onset")
            ctx.log.event(
                "war",
                f"{w.name}: {who} against {other} until {w.end:g} (onset, h={h:.3f})",
                magnitude=h,
                unit="probability",
                region=f"{who}|{other}",
                causes=(
                    Cause(w.name, None, detail="onset", provenance=(Provenance.of(src),)),
                    Cause("onset hazard", h, "per year"),
                    Cause("frontier", length / 1e3, "km"),
                    Cause("balance", pi, detail=f"{a}'s contest chance"),
                    Cause("shift", shift, "log-odds", detail=f"in favour of {a}"),
                    Cause("rivalry", rivalry),
                    Cause(f"claims {a}", ca),
                    Cause(f"claims {b}", cb),
                    Cause(f"weakness {a}", weak[a]),
                    Cause(f"weakness {b}", weak[b]),
                    Cause(f"food {a}", fa),
                    Cause(f"food {b}", fb),
                    Cause("steppe", steppe),
                    Cause(f"fitness {a}", fit[a]),
                    Cause(f"fitness {b}", fit[b]),
                    Cause("initiator share", h_ab / (h_ab + h_ba) if h_ab + h_ba > 0 else 0.5),
                    Cause("draw", draw, detail="keyed stream (onset, a, b, year)"),
                    Cause("contact", None, detail=contact),
                ),
                caused_by=[self._truces[key].event] if truce else [],
            )
            started = True
        return started

    def _merge_hooks(self, ctx: SystemContext) -> None:
        """A war hook that starts while a renewed war between the same two sides goes on
        takes it over (§13.15): the renewal ends without a treaty, its occupations,
        armies and beliefs pass to the hook's war; a hook that starts in a truce ends it."""
        t = ctx.t
        for w in self.params.wars:
            if not (w.start <= t < w.start + ctx.dt) or w.name in self._settled:
                continue
            key = frozenset(w.sides)
            self._truces.pop(key, None)
            for r in self._renewed:
                if r.name in self._settled or not r.active(t) or frozenset(r.sides) != key:
                    continue
                self._settle(r.name)
                self._ended_early[r.name] = t
                for o in self._occupations.values():
                    if o.war == r.name:
                        o.war = w.name
                for s_ in r.sides:
                    army = self._armies.pop((r.name, s_), None)
                    if army is not None:
                        self._armies[(w.name, s_)] = army
                beliefs = self._beliefs.pop(r.name, None)
                if beliefs is not None and r.sides == w.sides and w.name not in self._beliefs:
                    self._beliefs[w.name] = beliefs
                ctx.log.event(
                    "war_merged",
                    f"{r.name} goes on as {w.name} (the war hook starts during the renewal)",
                    region="|".join(str(s_) for s_ in w.sides),
                    causes=(Cause(f"war {w.name}", None), Cause(f"war {r.name}", None)),
                )

    def _signal(self, w: War, winner: FeatureId, weight: float) -> None:
        """A battle or a siege won by side ``winner`` of ``w``: both sides see it."""
        beliefs = self._beliefs.get(w.name)
        if beliefs is None or not weight > 0:
            return
        if winner == w.sides[0]:
            beliefs.won_a += weight
        else:
            beliefs.won_b += weight

    def _war_costs(
        self, ctx: SystemContext, state: PolityState, w: War
    ) -> tuple[float, float, float, float]:
        """Each side's expected cost of one more year of war and the raise of its demand
        by the costs it has paid, both in units of the side's stake (§13.8, §13.11-13):
        ``(c_a, c_b, d_a, d_b)``.

        The year's expected weariness gain ``ΔW`` (the last war year's, else the polity's
        war-year term: ``w_dur``, 0 with ``material_exhaustion``) is
        a cost in years of the side's surplus ``Y`` (``W`` = 1: one year's surplus, §13.6);
        it costs more the less capacity is left (over ``fitness``: exhaustion and crisis);
        the side's stake is worth ``V / r`` (``r``: ``discount_rate``), ``V`` the yearly
        surplus of both sides' front units ``v`` plus its reputation ``ρ R`` (§13.13,
        :meth:`_stakes`): ``c = r ΔW Y / (fitness V)``. The paid costs ``σ = r (W - W_0)
        Y / V`` (``W_0``: at the war's start or the side's last new ruler) raise the demand
        by ``d = κ (1 - exp(-σ))``. A side without surplus in the area (an external
        polity) counts its stake as its resources (``Y = V``)."""
        p = self.params
        t = ctx.t
        sa, sb = set(self._members(state, w.sides[0], t)), set(self._members(state, w.sides[1], t))
        stake = set(self._pool(state, sa, sb, self._entries(w.sides[1])))
        stake |= set(self._pool(state, sb, sa, self._entries(w.sides[0])))
        unit_surplus = self._unit_totals(ctx, state, SURPLUS)
        v = sum(unit_surplus.get(u, 0.0) for u in stake)
        if not v > 0:
            return 1.0, 1.0, 0.0, 0.0  # nothing of value is contested: nothing to fight for
        stakes = self._stakes(ctx, state, w, (sa, sb), stake, unit_surplus, v)
        surplus = self._totals(ctx, state, SURPLUS)
        r = param(p.discount_rate)
        kappa = param(p.sunk_commitment)
        beliefs = self._beliefs.get(w.name)
        costs, raises = [], []
        for k, (s_, members) in enumerate(zip(w.sides, (sa, sb), strict=True)):
            big_v = stakes[k]
            first = 0.0 if p.material_exhaustion else param(p.war_year_weariness)
            gain = self._gain.get(s_, first)
            if p.whole_polity_shares:  # the whole polity's surplus (§13.23)
                y = sum(surplus.get(m, 0.0) / (self._in_area.get(m, 1.0) or 1.0) for m in members)
            else:
                y = sum(surplus.get(m, 0.0) for m in members)
            if not y > 0:
                y = big_v
            fit = max(self.fitness(s_), 1e-9)
            costs.append(r * gain * y / (fit * big_v))
            if p.weariness_stake:
                self._stake_rate[(w.name, k)] = r * y / big_v
            paid = self._weariness.get(s_, 0.0) - (beliefs.paid_from[k] if beliefs else 0.0)
            raises.append(kappa * (1.0 - math.exp(-r * max(0.0, paid) * y / big_v)))
        return costs[0], costs[1], raises[0], raises[1]

    def _stakes(
        self,
        ctx: SystemContext,
        state: PolityState,
        w: War,
        sides: tuple[set[FeatureId], set[FeatureId]],
        stake: set[FeatureId],
        unit_surplus: Mapping[FeatureId, float],
        v: float,
    ) -> tuple[float, float]:
        """Each side's yearly stake ``V`` (§13.13): the front ``v`` plus its reputation
        ``ρ R`` (``ρ``: ``reputation_weight``).

        - A civil war (Walter 2006, 2009): the parent's ``R`` is the surplus of its other
          units weighted by their own secession propensity ``1 - exp(-c/λ)`` (``c``: route
          cost from its capital, as the secession hazard, §13.3): conceding invites more
          secessions. The rebels' stake is their whole polity: ``v`` plus the surplus of
          their units off the front (no reputation).
        - A war between polities (Fearon 1995; Powell 2006; Weisiger & Yarhi-Milo 2015):
          a side's ``R`` is the surplus of its units on its other frontiers (next to a
          unit of a polity on neither side), not on this front: conceding here invites
          challenges there."""
        rho = param(self.params.reputation_weight)
        a = w.sides[0]
        sa, sb = sides
        if any(w is c for c in self._civil):
            rebels = sum(
                unit_surplus.get(u, 0.0)
                for u in state.units.ids
                if state.owner[u] in sb and u not in stake
            )
            if not rho > 0:
                return v, v + rebels
            places = self._places(ctx, state)
            if self._far[0] != ctx.t:  # once a year per parent and units layer
                self._far = (ctx.t, {})
            key = (a, id(state.units))
            if self.params.capital:  # the capital may move within the year
                key = (a, hash((id(state.units), self._seat.get(a))))
            if key not in self._far[1]:
                self._far[1][key] = self._capital_cost(ctx, state, a)
            far = self._far[1][key]
            lam = param(self.params.lambda_logistics)
            rep = 0.0
            for u in state.units.ids:
                if u in stake or state.owner[u] not in sa or state.controller[u] not in sa:
                    continue
                c = float(far[places.node[u]])
                if math.isfinite(c):
                    rep += unit_surplus.get(u, 0.0) * (1.0 - math.exp(-c / lam))
            return v + rho * rep, v + rebels
        if not rho > 0:
            return v, v
        adj = state.units.adjacency()
        both = sa | sb
        out = []
        for mine in (sa, sb):
            rep = 0.0
            for u in state.units.ids:
                if u in stake or state.owner[u] not in mine:
                    continue
                if any(
                    state.owner[n] not in both and state.owner[n] != UNOWNED for n in adj.get(u, ())
                ):
                    rep += unit_surplus.get(u, 0.0)
            out.append(v + rho * rep)
        return out[0], out[1]

    def _settlement(
        self, ctx: SystemContext, state: PolityState, w: War
    ) -> tuple[float, tuple[Cause, ...]] | None:
        """The agreed settlement as side a's war score (§13.8, §13.11): the middle of the
        range ``[E_a - c_a + d_a, E_b + c_b - d_b]`` of side a's share ``x`` (the middle of
        the two limits if the range is empty, at the hook's end), ``s = 2x - 1``; ``None``
        without beliefs."""
        beliefs = self._beliefs.get(w.name)
        if beliefs is None:
            return None
        ea, eb = beliefs.expect(0), beliefs.expect(1)
        ca, cb, da, db = self._war_costs(ctx, state, w)
        lo, hi = self._limits(w, ea, eb, ca, cb, da, db)
        x = min(1.0, max(0.0, 0.5 * (lo + hi)))
        weary: tuple[Cause, ...] = ()
        if self.params.war_weariness_terms:
            weary = tuple(
                Cause(f"weariness of the war {s_}", self._terms_weariness(w, k))
                for k, s_ in enumerate(w.sides)
            )
        causes = (
            Cause("settlement", x, detail="side a's share: the middle of the bargaining range"),
            Cause(f"belief {w.sides[0]}", ea, detail="its expected chance of side a"),
            Cause(f"belief {w.sides[1]}", eb, detail="its expected chance of side a"),
            Cause(f"cost of war {w.sides[0]}", ca),
            Cause(f"cost of war {w.sides[1]}", cb),
            Cause(f"costs paid {w.sides[0]}", da, detail="the raise of its demand"),
            Cause(f"costs paid {w.sides[1]}", db, detail="the raise of its demand"),
            Cause("signals", beliefs.won_a + beliefs.won_b, detail="battles and sieges"),
            *weary,
        )
        return 2.0 * x - 1.0, causes

    def _terms_weariness(self, w: War, k: int) -> float:
        """Side ``k``'s weariness of the war ``w`` in the terms (``war_weariness_terms``):
        ``1 - exp(-W_w)``, or with ``weariness_stake`` ``1 - exp(-r W_w Y / V)`` (the rate
        of the last :meth:`_war_costs`, §13.23)."""
        side = w.sides[k]
        if not self.params.weariness_stake:
            return self.war_exhaustion(side, w.name)
        sigma = self._stake_rate.get((w.name, k), 0.0) * self._war_weariness.get(
            (side, w.name), 0.0
        )
        return 1.0 - math.exp(-sigma)

    def _limits(
        self, w: War, ea: float, eb: float, ca: float, cb: float, da: float, db: float
    ) -> tuple[float, float]:
        """The limits ``(lo, hi)`` of side a's share in the bargaining (§13.8, §13.11),
        after each side's weariness of the war with ``war_weariness_terms`` (§13.21)."""
        lo, hi = ea - ca + da, eb + cb - db
        if self.params.war_weariness_terms:
            lo, hi = weary_limits(lo, hi, self._terms_weariness(w, 0), self._terms_weariness(w, 1))
        return lo, hi

    def _record_beliefs(self, ctx: SystemContext, state: PolityState) -> None:
        """The ``war_beliefs`` rows of the wars at war this year."""
        for w in self._active_wars(ctx.t):
            beliefs = self._beliefs.get(w.name)
            if beliefs is None:
                continue
            ea, eb = beliefs.expect(0), beliefs.expect(1)
            ca, cb, da, db = self._war_costs(ctx, state, w)
            lo, hi = self._limits(w, ea, eb, ca, cb, da, db)
            ctx.record(
                "war_beliefs",
                war=w.name,
                expect_a=ea,
                expect_b=eb,
                cost_a=ca,
                cost_b=cb,
                paid_a=da,
                paid_b=db,
                won_a=beliefs.won_a,
                won_b=beliefs.won_b,
                range=hi - lo,
            )

    def _pool(
        self,
        state: PolityState,
        mine: set[FeatureId],
        theirs: set[FeatureId],
        entry: Sequence[FeatureId],
    ) -> list[FeatureId]:
        """The front units of side ``mine`` against ``theirs`` (sorted): owned by
        ``mine``, held by either side, and held by ``theirs`` or next to a unit they hold
        (or in or next to their entry)."""
        adj = state.units.adjacency()
        near = set(entry)
        for e in entry:
            near |= set(adj.get(e, ()))
        out = []
        for u in state.units.ids:
            if state.owner[u] not in mine:
                continue
            c = state.controller[u]
            if c in theirs or (
                c in mine
                and (u in near or any(state.controller[v] in theirs for v in adj.get(u, ())))
            ):
                out.append(u)
        return out

    def _values(
        self,
        ctx: SystemContext,
        state: PolityState,
        units: Sequence[FeatureId],
        winner: FeatureId,
    ) -> dict[FeatureId, float]:
        """Each unit's value to ``winner`` at the peace (§13.2, ``value_weights``)."""
        if not units:
            return {}
        p = self.params
        places = self._places(ctx, state)
        pop = self._unit_totals(ctx, state, POPULATION)
        sur = self._unit_totals(ctx, state, SURPLUS)
        mp = sum(pop.get(u, 0.0) for u in units) / len(units)
        ms = sum(sur.get(u, 0.0) for u in units) / len(units)
        lam = param(p.lambda_logistics)
        near: NDArray[np.float64] | None = None  # per graph node, like the costs
        kinds = []
        if any(state.controller[u] == winner for u in state.units.ids):
            kinds.append("internal")
        if state.polities[winner].external or self._entries(winner):
            kinds.append("external")
        for kind in kinds:
            e = np.exp(-self._cost(ctx, state, winner, kind) / lam)
            near = e if near is None else np.maximum(near, e)
        wp, ws, wf, wc = p.value_weights
        return {
            u: wp * (pop.get(u, 0.0) / mp if mp > 0 else 0.0)
            + ws * (sur.get(u, 0.0) / ms if ms > 0 else 0.0)
            + wf * float(places.fortified[u])
            + wc * (float(near[places.node[u]]) if near is not None else 0.0)
            for u in units
        }

    def _war_score(
        self, ctx: SystemContext, state: PolityState, w: War
    ) -> tuple[float, dict[FeatureId, tuple[list[FeatureId], dict[FeatureId, float]]]]:
        """The war score ``s`` of side ``a`` in [-1, 1] (§13.2): half the value the
        ``a`` side holds of the ``b`` side's front minus the reverse, over the value of
        both fronts, plus half the exhaustion difference ``X_b - X_a``; and each side's
        front units with their values to the other side."""
        a, b = w.sides
        t = ctx.t
        sa, sb = set(self._members(state, a, t)), set(self._members(state, b, t))
        pool_a = self._pool(state, sa, sb, self._entries(b))
        pool_b = self._pool(state, sb, sa, self._entries(a))
        va = self._values(ctx, state, pool_a, b)
        vb = self._values(ctx, state, pool_b, a)
        total = sum(va.values()) + sum(vb.values())
        occ = 0.0
        if total > 0:
            gained = sum(v for u, v in vb.items() if state.controller[u] in sa)
            lost = sum(v for u, v in va.items() if state.controller[u] in sb)
            occ = (gained - lost) / total
        score = 0.5 * (occ + self.exhaustion(b) - self.exhaustion(a))
        return score, {a: (pool_a, va), b: (pool_b, vb)}

    def _bargain(
        self,
        ctx: SystemContext,
        state: PolityState,
        w: War,
        sides: Mapping[FeatureId, set[FeatureId]],
        winner: FeatureId | None,
    ) -> tuple[dict[FeatureId, list[FeatureId]], list[FeatureId], tuple[Cause, ...], str]:
        """The peace's cessions by bargaining (§13.2): the winner (the war score's sign,
        or history's ``winner``) takes front units of the loser, the most valuable first,
        up to ``|s|`` of the value of the loser's front; every other cross-side
        occupation goes back. Returns (ceded by receiver, given back, causes, how)."""
        a, b = w.sides
        score, pools = self._war_score(ctx, state, w)
        settled = self._settlement(ctx, state, w)
        informed: tuple[Cause, ...] = ()
        if settled is not None:  # the bargained settlement sets the score (§13.8)
            score, informed = settled
        win = winner
        if win is None:
            win = a if score > 0 else (b if score < 0 else None)
        ceded: dict[FeatureId, list[FeatureId]] = {}
        target = got = 0.0
        collapsed = False
        caps: _Caps | None = None
        if win is not None:
            lose = b if win == a else a
            units, vals = pools[lose]
            target = abs(score) * sum(vals.values())
            # a collapsed loser cannot bargain: it is spent, or holds none of its front
            collapsed = bool(units) and (
                self.exhaustion(lose) >= param(self.params.collapse_exhaustion)
                or all(state.controller[u] in sides[win] for u in units)
            )
            caps = self._cession_caps(ctx, state, win, collapsed)
            for u in sorted(units, key=lambda u: (-vals[u], str(u))):
                if self._held_elsewhere(u, w):  # not this peace's
                    continue
                c = state.controller[u]
                held = c in sides[win]
                if (collapsed and held) or got + 0.5 * vals[u] <= target:
                    if caps is not None and not caps.admit(u, bool(ceded)):
                        continue
                    ceded.setdefault(c if held else win, []).append(u)
                    got += vals[u]
        # an ended polity receives nothing (its side may have won without it)
        ceded = {to: us for to, us in ceded.items() if to in state.active}
        theirs = self._reunited(state, w, win)
        reunited = bool(theirs)
        if reunited:
            ceded = {a: sorted({*ceded.get(a, []), *theirs}, key=str)}
        given = {u for us in ceded.values() for u in us}
        back = []
        sa, sb = sides[a], sides[b]
        for u in state.units.ids:
            c, o = state.controller[u], state.owner[u]
            if c == o or u in given or self._held_elsewhere(u, w):
                continue
            if (c in sa and o in sb) or (c in sb and o in sa):
                back.append(u)
        causes = (
            Cause("war score", score, detail=f"of {a} against {b}"),
            *informed,
            *((Cause("collapse of the loser", 1.0),) if collapsed else ()),
            *(
                (Cause("rebels reunited", 1.0, detail="a secession stands only if won"),)
                if reunited
                else ()
            ),
            Cause("value target", target, detail="|war score| x the loser's front value"),
            Cause("value ceded", got),
            *(caps.causes() if caps is not None else ()),
        )
        return ceded, back, causes, f"bargaining, war score {score:+.2f}"

    def _cession_caps(
        self, ctx: SystemContext, state: PolityState, win: FeatureId, collapsed: bool
    ) -> _Caps | None:
        """The caps of one peace's cession (G6 fix 3 (1) and (2)): ``None`` if neither is
        on or the loser collapsed and ``cession_cap_collapse`` is off."""
        p = self.params
        if p.cession_area_cap is None and not p.cession_people_cap:
            return None
        if collapsed and not p.cession_cap_collapse:
            return None
        area = people = None
        units_area: Mapping[FeatureId, float] = {}
        units_people: Mapping[FeatureId, float] = {}
        if p.cession_area_cap is not None:
            area = float(param(p.cession_area_cap))
            units_area = self._unit_areas(ctx, state)
        if p.cession_people_cap:
            soldiers = self._strengths(ctx).get(win, 0.0)
            people = (
                param(p.holding_people_per_soldier) * param(p.holding_garrison_share) * soldiers
            )
            units_people = self._unit_totals(ctx, state, POPULATION)
        return _Caps(area, people, units_area, units_people, collapsed)

    def _unit_areas(self, ctx: SystemContext, state: PolityState) -> dict[FeatureId, float]:
        """Each unit's area (m², its nodes' shares of the lumped mass)."""
        mass = np.asarray(ctx.world.mass, dtype=np.float64)
        per = np.asarray(unit_shares(state.units, ctx.mesh).shares @ mass).reshape(-1)
        return dict(zip(state.units.ids, per.tolist(), strict=True))

    def _holding_measure(
        self, ctx: SystemContext, state: PolityState
    ) -> tuple[dict[FeatureId, float], dict[FeatureId, float]]:
        """The units' people and, with ``holding_resistance``, their potential resistance
        ``R_u = μ_s (P_u - H_u) + μ_h H_u`` (soldier-equivalents; ``μ_s`` the controller's
        ``mobilization``; ``H_u`` and ``μ_h`` from the state ``mobilizable``, else none)."""
        people = self._unit_totals(ctx, state, POPULATION)
        if not self.params.holding_resistance:
            return people, people
        herders: dict[FeatureId, float] = {}
        mu_h = 0.0
        mob = ctx.state.get(MOBILIZABLE)
        if mob is not None:
            mu_h = float(mob["mu_h"])
            h = np.asarray(mob["herders"], dtype=np.float64)
            per = np.asarray(unit_shares(state.units, ctx.mesh).shares @ h).reshape(-1)
            herders = dict(zip(state.units.ids, per.tolist(), strict=True))
        out: dict[FeatureId, float] = {}
        for u, pop in people.items():
            c = state.controller[u]
            if c == UNOWNED:
                continue
            h_u = min(herders.get(u, 0.0), pop)
            out[u] = state.property(c, "mobilization") * (pop - h_u) + mu_h * h_u
        return people, out

    def _mobilization_weight(self, ctx: SystemContext, state: PolityState) -> NDArray[np.float64]:
        """``holding_mobilization``: per node, ``κ_u`` on the units an interstate peace
        ceded to the polity that still owns and controls them, else 1."""
        tau = param(self.params.integration_years)
        t = ctx.t
        deficit = np.zeros(len(state.units.ids))
        index = {u: k for k, u in enumerate(state.units.ids)}
        for u, (to, _, _) in self._acquired.items():
            k = index.get(u)
            if k is None or state.owner.get(u) != to or state.controller[u] != to:
                continue
            rec = self._held_since.get(u)
            age = t - rec[1] if rec is not None and rec[0] == to else 0.0
            deficit[k] = math.exp(-age / tau) if math.isfinite(age) else 0.0  # 1 - κ
        shares = unit_shares(state.units, ctx.mesh).shares
        out: NDArray[np.float64] = 1.0 - np.asarray(shares.T @ deficit).reshape(-1)
        return out

    def _holding(self, ctx: SystemContext, state: PolityState) -> BorderChange | None:
        """G6 fix 3 (3), ``holding_capacity``: the units a polity cannot keep this year
        (see the parameter): each over-capacity polity's new units are lost by keyed draws,
        back to the polity that ceded them if it is active and next to them, else as new
        polities by connected group (no civil war). A ``holding_loss`` event per polity.
        ``holding_resistance`` measures the load in soldiers, ``holding_supply_order``
        spreads the hazard by supply cost (the parameters); ``holding_record`` writes the
        ``holding`` tables."""
        p = self.params
        t, dt = ctx.t, ctx.dt
        lam, tau = param(p.lambda_logistics), param(p.integration_years)
        r_g, g = param(p.holding_people_per_soldier), param(p.holding_garrison_share)
        rate = param(p.holding_rate)
        soldiers = p.holding_resistance
        ordered = p.holding_supply_order
        record = p.holding_record and self.params.table
        garrison = p.holding_garrison
        kept: dict[FeatureId, float] = {}
        if garrison:
            self._garrison_new = kept  # filled below; empty if no new land
        for u in [u for u, (to, _, _) in self._acquired.items() if state.owner.get(u) != to]:
            del self._acquired[u]  # retaken, seceded or ceded again since
        if not self._acquired:
            return None
        people, measure = self._holding_measure(ctx, state)
        strength = self._strengths(ctx)
        places = self._places(ctx, state)
        adj = state.units.adjacency()
        by_pol: dict[FeatureId, list[FeatureId]] = {}
        for u in sorted(self._acquired, key=str):
            to = self._acquired[u][0]
            if to in state.active and state.controller[u] == to and u != self._seat.get(to):
                by_pol.setdefault(to, []).append(u)
        ops: list[Any] = []
        for pol in sorted(by_pol, key=str):
            if state.polities[pol].external:
                continue
            new: list[tuple[FeatureId, float]] = []
            for u in by_pol[pol]:
                rec = self._held_since.get(u)
                age = t - rec[1] if rec is not None and rec[0] == pol else 0.0
                w_ = math.exp(-age / tau) if math.isfinite(age) else 0.0  # 1 - κ
                if w_ > 0:
                    new.append((u, w_))
            if not new:
                continue
            cost = self._cost(ctx, state, pol, "internal")
            hold_cost: dict[FeatureId, float] | None = None
            if p.holding_exclude_self:
                hold_cost = self._costs_without_self(
                    ctx, state, pol, [u for u, _ in new], cost, places
                )
            load = 0.0
            terms: list[tuple[FeatureId, float, float, float]] = []  # (u, 1 - κ, c, ℓ)
            for u, w_ in new:
                c = float(cost[places.node[u]]) if hold_cost is None else hold_cost[u]
                phi = math.exp(-c / lam) if math.isfinite(c) else 0.0
                term = w_ * measure.get(u, 0.0) / max(phi, 1e-12)
                if not ordered or math.isfinite(c):
                    load += term
                terms.append((u, w_, c, term))
            gross = strength.get(pol, 0.0) + self._garrison.get(pol, 0.0)  # 0 if off
            cap = param(p.holding_soldier_share) * gross if soldiers else r_g * g * gross
            if garrison:
                kept[pol] = min(load, cap)
            if ordered:  # the garrison covers the units cheapest to supply first
                risk: dict[FeatureId, float] = {}
                left = cap
                for u, w_, c, term in sorted(terms, key=lambda x: (x[2], str(x[0]))):
                    if not math.isfinite(c):
                        f_u = 1.0
                    elif term > 0:
                        f_u = min(1.0, max(0.0, (term - left) / term))
                        left = max(0.0, left - term)
                    else:
                        f_u = 0.0
                    risk[u] = -math.expm1(-rate * w_ * f_u * dt)
                over = 1.0 - cap / load if load > cap else 0.0
                at_risk = any(r > 0 for r in risk.values())
            else:
                over = 1.0 - cap / load if load > cap else 0.0
                risk = {u: -math.expm1(-rate * over * w_ * dt) for u, w_, _, _ in terms}
                at_risk = load > cap
            leaving: list[FeatureId] = []
            if at_risk:
                own = [
                    u
                    for u in state.units.ids
                    if state.owner[u] == pol and state.controller[u] == pol
                ]
                leaving = [
                    u
                    for u, _, _, _ in terms
                    if float(ctx.substream("holding", str(pol), f"{t:g}", str(u)).random())
                    < risk[u]
                ]
                if len(leaving) >= len(own):
                    leaving = []
            if record:
                self._record_holding(
                    ctx,
                    state,
                    pol,
                    terms,
                    people,
                    measure,
                    risk,
                    load,
                    cap,
                    set(leaving),
                    None if hold_cost is None else {u: float(cost[places.node[u]]) for u, _ in new},
                )
            if not leaving:
                continue
            back: dict[FeatureId, list[FeatureId]] = {}
            free: list[FeatureId] = []
            for u in leaving:
                giver = self._acquired[u][1]
                if (
                    giver in state.active
                    and not state.polities[giver].external
                    and any(state.owner[v] == giver for v in adj.get(u, ()))
                ):
                    back.setdefault(giver, []).append(u)
                else:
                    free.append(u)
            founded: list[FeatureId] = []
            for giver, us in sorted(back.items(), key=lambda kv: str(kv[0])):
                ops.append(Transfer(tuple(us), giver, kind="secession"))
            for group in _components(free, adj) if free else []:
                first = min(group, key=str)
                key = "".join(ch if ch.isalnum() or ch in "_.-" else "_" for ch in str(first))
                rid = parse_id(f"polity:{str(pol).split(':', 1)[1]}-rebels-{t:g}-{key}")
                props = {
                    k_: v
                    for k_, v in state.polities[pol].properties.items()
                    if k_ != "external_strength"
                }
                ops.append(
                    FoundPolity(PolityRecord(rid, props, founded=t, parents=(pol,)), tuple(group))
                )
                founded.append(rid)
            for u in leaving:
                del self._acquired[u]
            ctx.log.event(
                "holding_loss",
                f"{pol} cannot hold {len(leaving)} new units: "
                f"{sum(len(v) for v in back.values())} back to their former owners, "
                f"{len(free)} independent",
                magnitude=float(len(leaving)),
                unit="units",
                region=str(pol),
                causes=(
                    *(
                        (
                            Cause("holding load", load, "soldiers", detail="sum (1-kappa) R / phi"),
                            Cause("holding capacity", cap, "soldiers", detail="g_s S"),
                        )
                        if soldiers
                        else (
                            Cause("holding load", load, "people", detail="sum (1-kappa) P / phi"),
                            Cause("holding capacity", cap, "people", detail="r_g g S"),
                        )
                    ),
                    Cause("overload", over),
                    Cause("holding_rate", rate, "per year"),
                    *(Cause(f"back to {gv}", float(len(us)), "units") for gv, us in back.items()),
                    *(Cause(f"independent {r}", None) for r in founded),
                ),
            )
        if not ops:
            return None
        return BorderChange(
            t,
            tuple(ops),
            self._source("new land the holder cannot keep (holding capacity)"),
            "secession",
            detail="holding capacity",
        )

    def _record_holding(
        self,
        ctx: SystemContext,
        state: PolityState,
        pol: FeatureId,
        terms: Sequence[tuple[FeatureId, float, float, float]],
        people: Mapping[FeatureId, float],
        measure: Mapping[FeatureId, float],
        risk: Mapping[FeatureId, float],
        load: float,
        cap: float,
        lost: set[FeatureId],
        full: Mapping[FeatureId, float] | None = None,
    ) -> None:
        """``holding_record``: the ``holding`` row of ``pol`` and the ``holding_units`` rows
        of its new units (no draw; the supply cost from the capital alone is one more route
        search, for the diagnostics of ``supply_integration``). With ``full`` (the costs
        from all the polity's sources, ``holding_exclude_self``), ``cost`` is that and
        ``cost_hold`` the holding's (``terms``), else ``cost`` is the holding's."""
        lam, tau = param(self.params.lambda_logistics), param(self.params.integration_years)
        places = self._places(ctx, state)
        seat = self._seat.get(pol) if self.params.capital else None
        if seat is None or state.controller.get(seat) != pol:
            capital = state.polities[pol].capital
            seat = next(
                (
                    u
                    for u in state.units.ids
                    if state.controller[u] == pol
                    and capital is not None
                    and any(c == capital for c, _ in places.cities[u])
                ),
                None,
            )
        alone = supply_costs(ctx.graph, [places.node[seat]]) if seat is not None else None
        out = sum(1 for _, _, c, _ in terms if not math.isfinite(c))
        ctx.record(
            "holding",
            polity=str(pol),
            load=load,
            capacity=cap,
            units=len(terms),
            unreachable=out,
            lost=len(lost),
            **({"garrison": min(load, cap)} if self.params.holding_garrison else {}),
        )
        for u, w_, c, term in terms:
            ca = float(alone[places.node[u]]) if alone is not None else math.nan
            ctx.record(
                "holding_units",
                unit=str(u),
                polity=str(pol),
                age=-tau * math.log(w_),
                kappa=1.0 - w_,
                cost=(c if full is None else full[u]) / lam,
                **({} if full is None else {"cost_hold": c / lam}),
                cost_capital=ca / lam,
                people=people.get(u, 0.0),
                measure=measure.get(u, 0.0),
                load=term,
                risk=risk.get(u, 0.0),
                lost=u in lost,
            )

    def _held_elsewhere(self, u: FeatureId, w: War) -> bool:
        """Whether ``u`` is occupied in a war other than ``w`` (that war's peace or
        campaigns decide it). The year's peaces all see the occupations as they were
        before any of them, so no peace depends on which war is settled first."""
        o = self._occupations.get(u)
        return o is not None and o.war != w.name

    def _reunited(self, state: PolityState, w: War, win: FeatureId | None) -> list[FeatureId]:
        """The units that go back to the parent at the peace of a civil war (§13.3): a
        secession stands only if the rebels (side b) win; otherwise all their units go back
        to the parent, if it still exists (else the rebels stand). Empty for other wars."""
        a, b = w.sides
        if win == b or a not in state.active or not any(w is c for c in self._civil):
            return []
        return [u for u in state.units.ids if state.owner[u] == b]

    def _found(self, ctx: SystemContext, state: PolityState) -> BorderChange | None:
        sides = {s for w in self._active_wars(ctx.t) for s in w.sides}
        gates = {g for g, since in self.params.gateways if ctx.t >= since - 1e-9}
        ops = [
            FoundPolity(rec)
            for rec in self.params.external
            if (rec.id in sides or rec.id in gates) and rec.id not in state.polities
        ]
        if not ops:
            return None
        names = ", ".join(str(op.record.id) for op in ops)
        for op in ops:
            ctx.log.event(
                "polity_founded",
                f"{op.record.id} enters the area (external)",
                region=str(op.record.id),
                causes=(
                    Cause(
                        "external polity",
                        None,
                        detail="a gateway of the scenario (its rise is outside the model)"
                        if op.record.id in gates and op.record.id not in sides
                        else "a side of a war of the scenario",
                    ),
                ),
            )
        return BorderChange(
            ctx.t, tuple(ops), self._source("external polity of a war"), "found", detail=names
        )

    def _treaties(self, ctx: SystemContext, state: PolityState) -> list[BorderChange]:
        """The peaces of the year, all from ``state`` (the occupations as they were before
        any of them): each war's terms, then the units two peaces cede resolved by
        ``cession_priority`` (a unit is ceded at most once), then the events, claims,
        the ``cessions`` table and the changes from the cessions that remain."""
        t = ctx.t
        out = []
        peaces: list[_Peace] = []
        ended_occupations: list[FeatureId] = []
        for w in self._open_wars():
            if w.name in self._settled:
                continue
            early = None if t >= w.end - 1e-9 else self._early_peace(ctx, w, state)
            if t < w.end - 1e-9 and early is None:
                continue
            self._settle(w.name)
            if early is not None:
                self._ended_early[w.name] = t
            if w.end <= self._start:
                continue
            held = sorted((u for u, o in self._occupations.items() if o.war == w.name), key=str)
            sides = {s: set(self._members(state, s, t)) for s in w.sides}
            winner: FeatureId | None = None
            rule = "hold"
            if self.params.outcomes and w.outcome is not None:
                rule = w.outcome
                winner = {"a": w.sides[0], "b": w.sides[1]}.get(w.outcome)
            hold = param(self.params.hold_years)
            ceded: dict[FeatureId, list[FeatureId]] = {}
            back: list[FeatureId] = []
            parents = []
            bargained: tuple[Cause, ...] = ()
            reunion: tuple[Cause, ...] = ()
            deal = ""
            ended_occupations += held
            if self.params.bargaining and rule != "status_quo":
                records = {u: self._occupations[u] for u in held}
                parents = [o.event for o in records.values()]
                ceded, back, bargained, deal = self._bargain(ctx, state, w, sides, winner)
                # every occupation of this war not ceded ends, whichever side its owner is
                # on now (a client may have left its patron since the occupation)
                given = {u for us in ceded.values() for u in us}
                back += [
                    u
                    for u, o in records.items()
                    if u not in given and u not in back and state.controller.get(u) == o.by
                ]
                held = []
            for u in held:
                o = self._occupations[u]
                parents.append(o.event)
                if state.controller.get(u) != o.by or o.by not in state.active:
                    continue
                other = w.sides[1] if o.by == w.sides[0] else w.sides[0]
                # only the treaty's counterpart cedes; anything else goes back to its owner
                theirs = state.owner[u] in sides[other]
                keep = (o.by == winner) if rule != "hold" else (t - o.since >= hold - 1e-9)
                if keep and theirs:
                    ceded.setdefault(o.by, []).append(u)
                else:
                    back.append(u)
            # units one side controls and the other owns with no occupation record (e.g.
            # held at the branch point) go back to their owners at the peace
            a_side, b_side = sides[w.sides[0]], sides[w.sides[1]]
            for u in state.units.ids if not bargained else ():
                c, o_ = state.controller[u], state.owner[u]
                if c == o_ or u in held or u in self._occupations:
                    continue
                if (c in a_side and o_ in b_side) or (c in b_side and o_ in a_side):
                    back.append(u)
            if not bargained and any(w is c for c in self._civil):
                # the civil-war rule holds without bargaining too (§13.3): the winner by
                # the war score (or history's); if the parent wins, the rebels' units and
                # anything the hold rule gave them go back to it
                win_ = winner
                if win_ is None and rule == "hold":
                    sc_ = self._war_score(ctx, state, w)[0]
                    win_ = w.sides[0] if sc_ > 0 else (w.sides[1] if sc_ < 0 else None)
                rebels = self._reunited(state, w, win_)
                if rebels:
                    back += ceded.pop(w.sides[1], [])
                    back = [u for u in back if u not in rebels]
                    ceded[w.sides[0]] = sorted({*ceded.get(w.sides[0], []), *rebels}, key=str)
                    reunion = (
                        Cause("rebels reunited", 1.0, detail="a secession stands only if won"),
                    )
            # an ended polity receives nothing: a unit held for it goes back to its owner
            for to in [to for to in ceded if to not in state.active]:
                back += [u for u in ceded.pop(to) if state.controller[u] != state.owner[u]]
            peaces.append(
                _Peace(w, rule, ceded, back, parents, bargained, reunion, deal, early, hold)
            )
        for u in ended_occupations:  # this year's peaces end their wars' occupations
            self._occupations.pop(u, None)
        self._resolve_cessions(state, peaces)
        for peace in peaces:
            w, rule, ceded, back = peace.war, peace.rule, peace.ceded, peace.back
            bargained, early, hold = peace.bargained, peace.early, peace.hold
            ops: list[Any] = [
                Transfer(tuple(us), to, kind="cession")
                for to, us in sorted(ceded.items(), key=lambda kv: str(kv[0]))
            ]
            if back:
                ops.append(Release(tuple(back)))
            n_ceded = sum(len(v) for v in ceded.values())
            how = "hold rule" if rule == "hold" else f"historical outcome {rule!r}"
            if bargained:
                how = peace.deal if rule == "hold" else f"{how}, {peace.deal}"
            if early is not None:
                how = f"{early.name} before {w.end:g}, {how}"
            renewed = any(w is r for r in (*self._renewed, *self._onsets))
            war_src = (
                self._source(f"war {w.name}: a war of the model's own")
                if renewed
                else Source(
                    SourceKind.HISTORICAL if rule != "hold" else SourceKind.OVERRIDE,
                    f"war {w.name}",
                    "the war's outcome" if rule != "hold" else "the war is a scenario assumption",
                )
            )
            causes: tuple[Cause, ...] = (
                Cause(f"war {w.name}", None, detail=how, provenance=(Provenance.of(war_src),)),
            )
            if rule == "hold" and not bargained:
                causes = (*causes, Cause("hold_years", hold, "years"))
            causes = (*causes, *bargained, *peace.reunion)
            if peace.lost:
                causes = (
                    *causes,
                    Cause(
                        "ceded in another peace",
                        float(len(peace.lost)),
                        "units",
                        detail=f"cession_priority {self.params.cession_priority!r}",
                    ),
                )
            if early is not None:
                xs = (Cause(f"exhaustion {s}", self.exhaustion(s)) for s in w.sides)
                causes = (*causes, early, *xs)
            ev = ctx.log.event(
                "treaty",
                f"peace ending {w.name}: {n_ceded} units ceded, {len(back)} given back ({how})",
                magnitude=float(n_ceded),
                unit="units",
                region="|".join(str(s) for s in w.sides),
                causes=causes,
                caused_by=peace.parents,
            )
            self._treaty_events.append(ev.id)
            self._step_treaties.append(ev.id)
            if self.params.renewal and not self._is_civil(w):
                self._truce(ctx, state, w, bargained, ev.id)
            for to, us in sorted(ceded.items(), key=lambda kv: str(kv[0])):
                for u in us:
                    frm = state.owner[u]
                    if frm == to:
                        continue
                    if self.params.holding_capacity and not self._is_civil(w):
                        self._acquired[u] = (to, frm, w.name)
                    if self.params.onset:  # the claims (§13.16)
                        self._claims.setdefault((frm, to), []).append((u, t))
                    if self.params.table:
                        ctx.record(
                            "cessions",
                            war=w.name,
                            unit=str(u),
                            owner_before=str(frm),
                            owner_after=str(to),
                            event=ev.id,
                        )
            if ops:
                out.append(
                    BorderChange(
                        t,
                        tuple(ops),
                        self._source(f"treaty ending {w.name} ({how})"),
                        "treaty",
                        detail=f"treaty ending {w.name}",
                        causes=causes,
                    )
                )
        return out

    def _resolve_cessions(self, state: PolityState, peaces: Sequence[_Peace]) -> None:
        """Cede each unit at most once in the year (§13.25): a unit two peaces (or two
        receivers) cede goes to the first by ``cession_priority``; the others drop it
        (``_Peace.lost``). A unit ceded is no longer given back by another peace."""
        rule = self.params.cession_priority
        claims: dict[FeatureId, list[tuple[int, FeatureId]]] = {}
        for k, peace in enumerate(peaces):
            for to, us in peace.ceded.items():
                for u in us:
                    claims.setdefault(u, []).append((k, to))

        def rank(u: FeatureId, claim: tuple[int, FeatureId]) -> tuple[Any, ...]:
            w, to = peaces[claim[0]].war, claim[1]
            first = (w.start, w.name, str(to))
            if rule == "possession":
                return (state.controller[u] != to, *first)
            return first

        for u, cs in claims.items():
            if len(cs) < 2:
                continue
            keep = min(cs, key=lambda c: rank(u, c))
            for c in cs:
                if c != keep:
                    peace = peaces[c[0]]
                    peace.ceded[c[1]].remove(u)
                    if u not in peace.lost:
                        peace.lost.append(u)
        for peace in peaces:
            peace.ceded = {to: us for to, us in peace.ceded.items() if us}
            peace.back = [u for u in peace.back if u not in claims]

    def _losses(
        self,
        ctx: SystemContext,
        before: PolityState,
        work: PolityState,
        apply: Callable[[PolityState, BorderChange], PolityState],
        parents: Sequence[int],
    ) -> PolityState:
        """After a change from ``before`` to ``work``: end the polities it left with no
        unit (:meth:`_ended`), then stop the wars that lost a side (:meth:`_stop_wars`;
        their occupations go back, which can leave an occupier with none: again)."""
        while True:
            ended = self._ended(ctx, before, work, parents)
            if ended is not None:
                work = apply(work, ended)
            stop = self._stop_wars(ctx, work)
            if stop is None:
                return work
            before, parents = work, ()
            work = apply(work, stop)

    def _ended(
        self,
        ctx: SystemContext,
        before: PolityState,
        state: PolityState,
        parents: Sequence[int],
    ) -> BorderChange | None:
        """``EndPolity`` for the polities (not external ones) that held a unit, as owner
        or controller, in ``before`` and hold none in ``state``: a peace ceded their last
        unit or gave back their last occupation, a reconquest or a secession took it
        (``docs/p6-borders.md`` §13.26 3). ``parents``: the events that caused it."""
        if state is before:
            return None

        def holders(s: PolityState) -> set[FeatureId]:
            ids = s.units.ids
            return {s.owner[u] for u in ids} | {s.controller[u] for u in ids}

        active = set(state.active)
        gone = sorted(
            (
                p
                for p in holders(before) - holders(state)
                if p in active and not state.polities[p].external
            ),
            key=str,
        )
        if not gone:
            return None
        for p in gone:
            ctx.log.event(
                "polity_ended",
                f"{p} ends: it lost its last unit in the area",
                region=str(p),
                causes=(Cause("units held", 0.0, "units"),),
                caused_by=list(parents),
            )
        return BorderChange(
            ctx.t,
            tuple(EndPolity(p, "lost its last unit") for p in gone),
            self._source("a polity with no unit left ends"),
            "end",
        )

    def _stop_wars(self, ctx: SystemContext, state: PolityState) -> BorderChange | None:
        """Stop the open wars active now with a side that is no (longer a) polity of the
        run (``docs/p6-borders.md`` §13.26 1), at the same time as the war system's
        ``war_stopped`` (the end goes to the state ``wars_ended``, so the war system and
        trade stop it there too): the war leaves the war index (no peace, no truce, no
        second front or onset weakness from it); a ``war_stopped`` event with the side
        gone and why. The units the war's occupations still hold go back to their
        owners (a ``Release``, returned as the change; ``None`` if there is none)."""
        t = ctx.t
        active = set(state.active)
        back: list[FeatureId] = []
        names: list[str] = []
        for w in self._open_wars():
            if not w.active(t) or set(w.sides) <= active:
                continue
            gone = [s for s in w.sides if s not in active]
            self._settle(w.name)
            self._ended_early[w.name] = t
            names.append(w.name)
            for u in sorted((u for u, o in self._occupations.items() if o.war == w.name), key=str):
                o = self._occupations.pop(u)
                if state.controller.get(u) == o.by and state.owner[u] != o.by:
                    back.append(u)
            why = ", ".join(
                f"{s} ended in {state.polities[s].ended:g}"
                if s in state.polities and state.polities[s].ended is not None
                else f"{s} never was a polity of the run"
                for s in gone
            )
            ctx.log.event(
                "war_stopped",
                f"{w.name} stops: {', '.join(map(str, gone))} is no polity of the run",
                unit="",
                region="|".join(map(str, w.sides)),
                causes=(
                    Cause(f"{gone[0]} gone", None, detail=why),
                    Cause("nominal end", w.end, "year"),
                ),
            )
        if not back:
            return None
        return BorderChange(
            t,
            (Release(tuple(back)),),
            self._source("the occupations of a stopped war end"),
            "stop",
            detail=", ".join(names),
        )

    def _front(
        self,
        state: PolityState,
        attackers: set[FeatureId],
        defenders: set[FeatureId],
        entry: Sequence[FeatureId],
    ) -> list[FeatureId]:
        """Units controlled by ``defenders`` next to a unit of ``attackers`` or in or
        next to an entry unit (sorted). Only units owned by one of the two sides: a unit
        the defenders hold of a third polity (occupied in another war) is not this war's
        to take."""
        adj = state.units.adjacency()
        near = set(entry)
        for e in entry:
            near |= set(adj.get(e, ()))
        out = []
        for u in state.units.ids:
            if state.controller[u] not in defenders:
                continue
            if state.owner[u] not in defenders and state.owner[u] not in attackers:
                continue
            if u in near or any(state.controller[v] in attackers for v in adj.get(u, ())):
                out.append(u)
        return out

    def _campaigns(self, ctx: SystemContext, state: PolityState) -> BorderChange | None:
        t = ctx.t
        p = self.params
        active = set(state.active)
        strength = self._strengths(ctx)
        places = self._places(ctx, state)
        gamma = param(p.gamma)
        siege = param(p.siege_years)
        fort = param(p.fort_defence)
        occupy: list[tuple[FeatureId, FeatureId, _Occupation]] = []
        release: list[FeatureId] = []
        causes_all: list[Cause] = []
        taken: set[FeatureId] = set()
        for w in self._active_wars(t):
            if not set(w.sides) <= active:
                continue
            sides = {s: self._members(state, s, t) for s in w.sides}
            for a, b in (w.sides, w.sides[::-1]):
                att, dfn = set(sides[a]), set(sides[b])
                front = [
                    u for u in self._front(state, att, dfn, self._entries(a)) if u not in taken
                ]
                if not front:
                    continue
                nodes = np.array([places.node[u] for u in front], dtype=np.intp)
                s_a, c_a = self._potential(ctx, state, sides[a], nodes, strength)
                s_b, c_b = self._potential(ctx, state, sides[b], nodes, strength)
                total = float(s_a.mean() + s_b.mean())
                if total > 0:  # Lanchester's linear law: losses follow the enemy's share
                    sa_, sb_ = float(s_a.mean()) / total, float(s_b.mean()) / total
                    self._enemy_share.setdefault(a, {}).setdefault(w.name, []).append(sb_)
                    self._enemy_share.setdefault(b, {}).setdefault(w.name, []).append(sa_)
                pis = [
                    capture_probability(
                        float(s_a[k]),
                        float(s_b[k]),
                        gamma=gamma,
                        fortified=places.fortified[u],
                        fort_defence=fort,
                        siege_years=siege,
                    )
                    for k, u in enumerate(front)
                ]
                order = sorted(range(len(front)), key=lambda k: (-pis[k], str(front[k])))
                fallen = 0
                for k in order:
                    if fallen >= p.max_occupations or not pis[k] > 0:
                        break
                    u = front[k]
                    draw = float(ctx.substream("campaign", w.name, f"{t:g}", str(u)).random())
                    if draw >= pis[k]:
                        continue
                    fallen += 1
                    taken.add(u)
                    if places.fortified[u]:
                        self._signal(w, a, param(p.siege_signal))
                    lam = param(p.lambda_logistics)
                    node = int(nodes[k])
                    causes = (
                        Cause(
                            f"war {w.name}",
                            None,
                            detail=f"{a} against {b}",
                            provenance=(
                                Provenance.of(
                                    Source(
                                        SourceKind.OVERRIDE,
                                        f"war {w.name}",
                                        "a scenario assumption",
                                    )
                                ),
                            ),
                        ),
                        Cause("S_attacker(x_u)", float(s_a[k]), "soldier-equivalents"),
                        Cause("S_defender(x_u)", float(s_b[k]), "soldier-equivalents"),
                        Cause(
                            "c_attacker(x_u)",
                            float(self._cost(ctx, state, a, "internal")[node]),
                            "m",
                        ),
                        Cause("lambda_logistics", lam, "m"),
                        Cause("D_u", 1.0 + fort * float(places.fortified[u])),
                        Cause("pi", pis[k]),
                        Cause("draw", draw, detail="keyed stream (campaign, war, year, unit)"),
                        *c_a,
                        *c_b,
                    )
                    owner = state.owner[u]
                    back = owner in att
                    ev = ctx.log.event(
                        "occupation",
                        f"{a} {'retakes' if back else 'occupies'} {u} ({w.name}, π={pis[k]:.2f})",
                        magnitude=pis[k],
                        unit="probability",
                        region=str(u),
                        causes=causes,
                        caused_by=[o.event for v, o in self._occupations.items() if v == u],
                    )
                    if back:
                        release.append(u)
                        self._occupations.pop(u, None)
                    else:
                        occupy.append((u, a, _Occupation(w.name, a, t, ev.id)))
                    if causes[0].name not in {c.name for c in causes_all}:
                        causes_all.append(causes[0])
        if not occupy and not release:
            return None
        for u, _, o in occupy:
            self._occupations[u] = o
        ops: list[Any] = []
        by: dict[FeatureId, list[FeatureId]] = {}
        for u, a, _ in occupy:
            by.setdefault(a, []).append(u)
        for a, us in sorted(by.items(), key=lambda kv: str(kv[0])):
            ops.append(Occupy(tuple(us), a))
        if release:
            ops.append(Release(tuple(release)))
        n = len(occupy) + len(release)
        return BorderChange(
            t,
            tuple(ops),
            self._source(f"campaigns of {t:g}"),
            "campaign",
            detail=f"{n} units change hands in the campaigns of {t:g}",
            causes=tuple(causes_all),
        )

    # -- field armies (§13.4) ----------------------------------------------------------

    def _unit_cost_matrix(self, ctx: SystemContext, state: PolityState) -> _UnitCosts:
        """Route cost between the units' graph nodes, indexed ``[i, j]`` in
        ``state.units.ids`` order (cached per graph and units layer; each row is computed
        when first read, :class:`_UnitCosts`)."""
        hit = self._unit_costs
        if hit is not None and hit[0] is ctx.graph and hit[1] is state.units:
            return hit[2]
        places = self._places(ctx, state)
        nodes = np.array([places.node[u] for u in state.units.ids], dtype=np.intp)
        out = _UnitCosts(ctx.graph.to_csgraph(), nodes)
        self._unit_costs = (ctx.graph, state.units, out)
        return out

    def _home(self, ctx: SystemContext, state: PolityState, polity: FeatureId) -> FeatureId:
        """Where a side's army forms: its capital's unit, else its entry, else its most
        populous unit. With ``capital`` (§13.21): the capital unit if the polity holds it
        and is not external; an external polity's army forms at its entry (its main body
        comes from outside the area), else at its capital."""
        if self.params.capital:
            seat = self._seat.get(polity)
            held_seat = seat is not None and state.controller.get(seat) == polity
            if held_seat and not state.polities[polity].external:
                assert seat is not None
                return seat
            known = set(state.units.ids)
            entry = [u for u in self._entries(polity) if u in known]
            if entry:
                return entry[0]
            if held_seat:
                assert seat is not None
                return seat
        places = self._places(ctx, state)
        capital = state.polities[polity].capital
        held = [u for u in state.units.ids if state.controller[u] == polity]
        for u in held:
            if any(c == capital for c, _ in places.cities[u]):
                return u
        known = set(state.units.ids)
        entry = [u for u in self._entries(polity) if u in known]
        if entry:
            return entry[0]
        people = self._unit_totals(ctx, state, POPULATION)
        pool = held or [u for u in state.units.ids if state.owner[u] == polity]
        if not pool:
            return state.units.ids[0]
        return max(pool, key=lambda u: (people.get(u, 0.0), str(u)))

    def _field_share(self, state: PolityState, polity: FeatureId) -> float:
        """``c`` of ``polity``: its ``field_share`` property, else the parameter."""
        rec = state.polities.get(polity)
        own = rec.properties.get("field_share") if rec is not None else None
        return float(own) if own is not None else float(param(self.params.field_share))

    def _army_campaigns(self, ctx: SystemContext, state: PolityState) -> BorderChange | None:
        """The year's campaigns by field armies (§13.4): each side's army moves toward its
        objective, fights the enemy army where they meet, takes the units it enters
        (``capture_probability``) and besieges fortresses."""
        t = ctx.t
        p = self.params
        active = set(state.active)
        strength = self._strengths(ctx)
        places = self._places(ctx, state)
        ids = list(state.units.ids)
        index = {u: k for k, u in enumerate(ids)}
        nodes = np.array([places.node[u] for u in ids], dtype=np.intp)
        dist = self._unit_cost_matrix(ctx, state)
        adj = state.units.adjacency()
        gamma = param(p.gamma)
        siege = param(p.siege_years)
        fort = param(p.fort_defence)
        reach = param(p.march_range) * ctx.dt
        recover = ctx.dt / param(p.army_recovery_years)
        occupy: list[tuple[FeatureId, FeatureId, _Occupation]] = []
        release: list[FeatureId] = []
        causes_all: list[Cause] = []
        taken: set[FeatureId] = set()
        fought: set[str] = set()  # at most one battle per war a year
        wars = [w for w in self._active_wars(t) if set(w.sides) <= active]
        live = {(w.name, s_) for w in wars for s_ in w.sides}
        # a polity at war on several fronts splits its strength between its armies
        fronts: dict[FeatureId, int] = {}
        for w in wars:
            for s_ in w.sides:
                fronts[s_] = fronts.get(s_, 0) + 1
        self._field = {s_: self._field_share(state, s_) for s_ in fronts}
        self._army_share = {s_: min(self._field[s_], 1.0 / n) for s_, n in fronts.items()}
        for key in [k for k in self._armies if k not in live]:
            del self._armies[key]
        for w in wars:
            a, b = w.sides
            sides = {s_: self._members(state, s_, t) for s_ in w.sides}
            sets = {s_: set(m) for s_, m in sides.items()}
            pot = {}
            for s_ in w.sides:
                pot[s_] = self._potential(ctx, state, sides[s_], nodes, strength)[0]
            # attrition (exhaustion, §13.1): the enemy's share of the strength at the front,
            # of the army each side fields here (its share of its soldiers, like battle
            # losses), counted for that share of the polity's soldiers
            f = {s_: self._army_share[s_] for s_ in w.sides}
            for x, y in ((a, b), (b, a)):
                front = self._front(state, sets[x], sets[y], self._entries(x))
                if front:
                    k_ = [index[u] for u in front]
                    sx, sy = f[x] * float(pot[x][k_].mean()), f[y] * float(pot[y][k_].mean())
                    if sx + sy > 0:
                        self._enemy_share.setdefault(x, {}).setdefault(w.name, []).append(
                            f[x] * sy / (sx + sy)
                        )
                        self._enemy_share.setdefault(y, {}).setdefault(w.name, []).append(
                            f[y] * sx / (sx + sy)
                        )
            for s_ in w.sides:
                army = self._armies.get((w.name, s_))
                if army is None:
                    army = self._armies[(w.name, s_)] = _Army(self._home(ctx, state, s_), 1.0)
                else:
                    army.condition = min(1.0, army.condition + recover + army.dispersed)
                    army.dispersed = 0.0
                    if p.winter_quarters and state.owner[army.unit] not in sets[s_]:
                        own = [u for u in ids if state.owner[u] in sets[s_]]
                        if own:
                            here_ = index[army.unit]
                            army.unit = min(own, key=lambda u: (dist[here_, index[u]], str(u)))
                army.trail = [army.unit]
                army.besieged = None
            first = float(ctx.substream("armies", w.name, f"{t:g}").random()) < 0.5
            for x, y in ((a, b), (b, a)) if first else ((b, a), (a, b)):
                self._march(
                    ctx,
                    state,
                    w,
                    x,
                    y,
                    sets,
                    pot,
                    index,
                    dist,
                    adj,
                    reach,
                    (gamma, siege, fort),
                    taken,
                    fought,
                    occupy,
                    release,
                    causes_all,
                )
            if p.army_table and p.table:
                for s_ in w.sides:
                    army = self._armies[(w.name, s_)]
                    ctx.record(
                        "armies",
                        war=w.name,
                        side=str(s_),
                        unit=str(army.unit),
                        condition=army.condition,
                        trail=";".join(str(v) for v in army.trail),
                        besieged=str(army.besieged) if army.besieged is not None else "",
                    )
        if not occupy and not release:
            return None
        for u, _, o in occupy:
            self._occupations[u] = o
        ops: list[Any] = []
        by: dict[FeatureId, list[FeatureId]] = {}
        for u, a_, _ in occupy:
            by.setdefault(a_, []).append(u)
        for a_, us in sorted(by.items(), key=lambda kv: str(kv[0])):
            ops.append(Occupy(tuple(us), a_))
        if release:
            ops.append(Release(tuple(release)))
        n = len(occupy) + len(release)
        return BorderChange(
            t,
            tuple(ops),
            self._source(f"campaigns of {t:g}"),
            "campaign",
            detail=f"{n} units change hands in the campaigns of {t:g} (field armies)",
            causes=tuple(causes_all),
        )

    def _march(
        self,
        ctx: SystemContext,
        state: PolityState,
        w: War,
        x: FeatureId,
        y: FeatureId,
        sets: Mapping[FeatureId, set[FeatureId]],
        pot: Mapping[FeatureId, NDArray[np.float64]],
        index: Mapping[FeatureId, int],
        dist: _UnitCosts,
        adj: Mapping[FeatureId, Iterable[FeatureId]],
        reach: float,
        rules: tuple[float, float, float],
        taken: set[FeatureId],
        fought: set[str],
        occupy: list[tuple[FeatureId, FeatureId, _Occupation]],
        release: list[FeatureId],
        causes_all: list[Cause],
    ) -> None:
        """Side ``x``'s army's year: objective, path, battle, captures, siege."""
        t = ctx.t
        gamma, siege, fort = rules
        places = self._places(ctx, state)
        me = self._armies[(w.name, x)]
        them = self._armies[(w.name, y)]
        mine, theirs = sets[x], sets[y]
        both = mine | theirs

        def held_by(u: FeatureId, side: set[FeatureId]) -> bool:
            """Whether ``side`` holds ``u`` now, a unit of the war: owned by one of its
            sides (a unit owned by a third polity is closed to this war's armies)."""
            if state.owner[u] not in both:
                return False
            for v, by, _ in occupy:
                if v == u:
                    return by in side
            if u in release:
                return state.owner[u] in side
            return state.controller[u] in side

        def strength_at(side: FeatureId, army: _Army, u: FeatureId) -> float:
            return army.condition * self._army_share[side] * float(pot[side][index[u]])

        # objective: an enemy army in our land; else the enemy army if within reach and
        # the odds there favour us; else the most valuable enemy-held unit, by distance
        here = index[me.unit]
        seek = param(self.params.seek_battle)

        def odds(u: FeatureId) -> float:
            """``x``'s chance in a battle at ``u`` (0.5 if neither has strength there)."""
            sx_, sy_ = strength_at(x, me, u), strength_at(y, them, u)
            return capture_probability(sx_, sy_, gamma=gamma) if sx_ + sy_ > 0 else 0.5

        goal: FeatureId | None = None
        if odds(them.unit) >= seek and (
            held_by(them.unit, mine) or dist[here, index[them.unit]] <= reach
        ):
            goal = them.unit
        else:
            cands = [u for u in state.units.ids if held_by(u, theirs) and u not in taken]
            if cands:
                vals = self._values(ctx, state, cands, x)
                goal = max(
                    cands,
                    key=lambda u: (vals[u] * math.exp(-dist[here, index[u]] / reach), str(u)),
                )
        if goal is None:
            return
        # path on the units the two sides hold (third parties' are closed)
        open_ = [u for u in state.units.ids if held_by(u, both) or u == me.unit]
        k_open = {u: i for i, u in enumerate(open_)}
        rows, cols, data = [], [], []
        for u in open_:
            for v in adj.get(u, ()):
                if v in k_open:
                    rows.append(k_open[u])
                    cols.append(k_open[v])
                    data.append(max(float(dist[index[u], index[v]]), 1.0))
        if goal not in k_open:
            return
        g = scipy.sparse.csr_matrix((data, (rows, cols)), shape=(len(open_), len(open_)))
        _, pred = scipy.sparse.csgraph.dijkstra(
            g, directed=True, indices=k_open[me.unit], return_predecessors=True
        )
        path = [k_open[goal]]
        while path[-1] != k_open[me.unit]:
            prev = int(pred[path[-1]])
            if prev < 0:
                return
            path.append(prev)
        steps = [open_[k] for k in reversed(path)]  # from the army's unit to the goal
        spent = 0.0
        for i, u in enumerate(steps):
            if i > 0:
                spent += float(dist[index[steps[i - 1]], index[u]])
                if spent > reach:
                    break
            last = False
            if u == them.unit:  # the armies meet (or already share a unit)
                if w.name in fought:  # one battle a war a year; else they face off
                    return
                if odds(u) < seek:  # no clear advantage: no attack, the armies face off
                    return
                # the weaker army declines battle if it can: into a fortress, or back to a
                # neighbouring unit its side holds; not from its capital (§13.4, A)
                refuge = self._refuge(ctx, state, y, them, u, held_by, index)
                if refuge is not None:
                    self._decline(ctx, w, x, y, them, u, refuge, odds(u), causes_all)
                    if refuge != u:
                        them.move(refuge)
                    if i > 0:
                        me.move(u)
                    if not held_by(u, theirs) or u in taken:
                        continue
                    # the unit (or the fortress the army shut itself in) is attacked below
                fought.add(w.name)
                won = (
                    None
                    if refuge is not None
                    else self._battle(
                        ctx, state, w, x, y, me, them, u, pot, index, gamma, held_by, causes_all
                    )
                )
                if won is False:
                    return
                last = won is True  # the victor holds the field and may take the unit
            if i > 0:
                me.move(u)
            if not held_by(u, theirs) or u in taken:
                if last:
                    return
                continue
            fortified = places.fortified[u]
            pi = capture_probability(
                strength_at(x, me, u),
                float(pot[y][index[u]]) * self._field[y] * (1.0 if them.unit == u else 0.5),
                gamma=gamma,
                fortified=fortified,
                fort_defence=fort,
                siege_years=siege,
            )
            draw = float(ctx.substream("campaign", w.name, f"{t:g}", str(u)).random())
            if draw < pi:
                taken.add(u)
                back = state.owner[u] in mine
                if fortified:
                    self._signal(w, x, param(self.params.siege_signal))
                ev = ctx.log.event(
                    "occupation",
                    f"{x} {'retakes' if back else 'occupies'} {u} ({w.name}, army, π={pi:.2f})",
                    magnitude=pi,
                    unit="probability",
                    region=str(u),
                    causes=(
                        Cause(f"war {w.name}", None, detail=f"{x} against {y}"),
                        Cause("army condition", me.condition),
                        Cause("S_attacker(x_u)", strength_at(x, me, u), "soldier-equivalents"),
                        Cause("S_defender(x_u)", float(pot[y][index[u]]), "soldier-equivalents"),
                        Cause("pi", pi),
                        Cause("draw", draw, detail="keyed stream (campaign, war, year, unit)"),
                        *((Cause("siege", siege, "years"),) if fortified else ()),
                    ),
                    caused_by=[o.event for v, o in self._occupations.items() if v == u],
                )
                if back:
                    release.append(u)
                    self._occupations.pop(u, None)
                else:
                    occupy.append((u, x, _Occupation(w.name, x, t, ev.id)))
                if not causes_all or causes_all[-1].name != f"war {w.name}":
                    causes_all.append(Cause(f"war {w.name}", None, detail="field armies"))
            if fortified:  # a year of siege: camp disease (§13.4, A)
                sl = param(self.params.siege_loss)
                f_ = self._army_share[x]
                self._battle_loss[x] = self._battle_loss.get(x, 0.0) + sl * me.condition * f_
                self._lose(x, w.name, sl * me.condition * f_)
                me.condition *= 1.0 - sl
                me.besieged = u
            if fortified or draw >= pi or last:
                return  # a siege, a check or a battle takes the rest of the year

    def _refuge(
        self,
        ctx: SystemContext,
        state: PolityState,
        y: FeatureId,
        them: _Army,
        u: FeatureId,
        held_by: Callable[[FeatureId, set[FeatureId]], bool],
        index: Mapping[FeatureId, int],
    ) -> FeatureId | None:
        """Where side ``y``'s army at ``u`` avoids a battle it would likely lose (§13.4,
        A): ``u`` itself if it holds a fortress there (it shuts itself in: a siege), else
        the neighbouring unit its side holds nearest its home; ``None`` if it cannot
        (caught in the open, or at its capital, which it will not abandon)."""
        home = self._home(ctx, state, y)
        if u == home:
            return None
        if self.params.capital and u == self._seat.get(y):
            return None  # nor its capital, wherever its army formed (§13.21)
        side = set(self._members(state, y, ctx.t))
        if self._places(ctx, state).fortified[u] and held_by(u, side):
            return u
        own = [v for v in state.units.adjacency().get(u, ()) if held_by(v, side)]
        if not own:
            return None
        dist = self._unit_cost_matrix(ctx, state)
        return min(own, key=lambda v: (dist[index[v], index[home]], str(v)))

    def _decline(
        self,
        ctx: SystemContext,
        w: War,
        x: FeatureId,
        y: FeatureId,
        them: _Army,
        u: FeatureId,
        refuge: FeatureId,
        pi: float,
        causes_all: list[Cause],
    ) -> None:
        """The ``battle_declined`` event: ``y``'s army avoids ``x``'s at ``u``."""
        how = "shuts itself in the fortress" if refuge == u else f"withdraws to {refuge}"
        ctx.log.event(
            "battle_declined",
            f"{y} declines battle at {u} and {how} ({w.name}, π={pi:.2f} for {x})",
            magnitude=pi,
            unit="probability",
            region=str(u),
            causes=(
                Cause(f"war {w.name}", None),
                Cause("pi", pi, detail=f"{x}'s chance in a battle there"),
                Cause("seek_battle", param(self.params.seek_battle)),
            ),
        )

    def _battle(
        self,
        ctx: SystemContext,
        state: PolityState,
        w: War,
        x: FeatureId,
        y: FeatureId,
        me: _Army,
        them: _Army,
        u: FeatureId,
        pot: Mapping[FeatureId, NDArray[np.float64]],
        index: Mapping[FeatureId, int],
        gamma: float,
        held_by: Callable[[FeatureId, set[FeatureId]], bool],
        causes_all: list[Cause],
    ) -> bool | None:
        """A battle at ``u`` (§13.4): a contest of the two armies' strengths there; the
        loser loses ``battle_loss_loser`` of its army and falls back toward its home (to
        a neighbouring unit its side holds now; if none, it stays, beaten), the winner
        ``battle_loss_winner`` and holds the field. Whether ``x`` won (``None``: no
        battle, neither army has any strength there)."""
        p = self.params
        fx, fy = self._army_share[x], self._army_share[y]
        sx = me.condition * fx * float(pot[x][index[u]])
        sy = them.condition * fy * float(pot[y][index[u]])
        if not sx + sy > 0:
            return None
        pi = capture_probability(sx, sy, gamma=gamma)
        draw = float(ctx.substream("battle", w.name, f"{ctx.t:g}", str(u)).random())
        won = draw < pi
        win, lose = (me, them) if won else (them, me)
        wp, lp = (x, y) if won else (y, x)
        ll, lw = param(p.battle_loss_loser), param(p.battle_loss_winner)
        ld = param(p.battle_dispersal)
        # the killed as a share of the polity's soldiers (its army is its share of them);
        # the dispersed are out for the year only (no casualties)
        share = {x: fx, y: fy}
        self._battle_loss[lp] = self._battle_loss.get(lp, 0.0) + ll * lose.condition * share[lp]
        self._battle_loss[wp] = self._battle_loss.get(wp, 0.0) + lw * win.condition * share[wp]
        self._lose(lp, w.name, ll * lose.condition * share[lp])
        self._lose(wp, w.name, lw * win.condition * share[wp])
        self._signal(w, wp, 1.0)
        lose.dispersed += ld * lose.condition
        lose.condition *= max(0.0, 1.0 - ll - ld)
        win.condition *= 1.0 - lw
        win.move(u)
        # the loser falls back to the neighbouring unit its side holds nearest its home
        home = self._home(ctx, state, lp)
        dist = self._unit_cost_matrix(ctx, state)
        lp_side = set(self._members(state, lp, ctx.t))
        own = [v for v in state.units.adjacency().get(u, ()) if held_by(v, lp_side)]
        if own:
            lose.move(min(own, key=lambda v: (dist[index[v], index[home]], str(v))))
        ctx.log.event(
            "battle",
            f"{wp} defeats {lp} at {u} ({w.name}, π={pi:.2f} for {x})",
            magnitude=pi,
            unit="probability",
            region=str(u),
            causes=(
                Cause(f"war {w.name}", None),
                Cause(f"army strength {x}", sx, "soldier-equivalents"),
                Cause(f"army strength {y}", sy, "soldier-equivalents"),
                Cause("pi", pi),
                Cause("draw", draw, detail="keyed stream (battle, war, year, unit)"),
                Cause("battle_loss_loser", ll),
                Cause("battle_dispersal", ld),
                Cause("battle_loss_winner", lw),
            ),
        )
        return won

    # -- frontier drift --------------------------------------------------------------

    def _drift_change(self, ctx: SystemContext, state: PolityState) -> BorderChange | None:
        p = self.params
        units = state.units
        t = ctx.t
        at_war = {frozenset(w.sides) for w in self._active_wars(t)}
        strength = self._strengths(ctx)
        v = param(p.drift_speed) * ctx.dt
        s_d = param(p.drift_scale)
        chart = ctx.world.charts.chart_for(ctx.mesh.nodes)
        moves: list[tuple[int, NDArray[np.float64]]] = []
        for eid in sorted(units.edges):
            edge = units.edges[eid]
            left, right = units.edge_faces(eid)
            if edge.snapped is not None or left is None or right is None:
                self._drift.pop(eid, None)
                continue
            a, b = state.owner[left], state.owner[right]
            if a == b or UNOWNED in (a, b) or frozenset((a, b)) in at_war:
                continue
            pts = edge.curve.control_points[1:-1]
            if not len(pts):
                continue
            nodes = ctx.graph.nearest_nodes(pts)
            s_a, _ = self._potential(ctx, state, (a,), nodes, strength)
            s_b, _ = self._potential(ctx, state, (b,), nodes, strength)
            with np.errstate(divide="ignore", invalid="ignore"):
                diff = np.log(s_a) - np.log(s_b)
            diff = np.where(np.isnan(diff), 0.0, diff)
            step = v * np.tanh(diff / s_d)  # > 0: left (a) is stronger: toward the right
            cap = np.full(len(pts), np.inf)
            others = [
                e for e in (*units.faces[left].edge_ids, *units.faces[right].edge_ids) if e != eid
            ]
            if others:
                lines = shapely.multilinestrings(
                    [shapely.linestrings(units.edge_polyline(e)) for e in sorted(set(others))]
                )
                cap = 0.25 * shapely.distance(shapely.points(pts), lines)
            acc = self._drift.get(eid, np.zeros(len(pts)))
            if len(acc) != len(pts):
                acc = np.zeros(len(pts))
            # the cap holds for the accumulated move (the points have not moved yet)
            acc = np.clip(acc + step, -cap, cap)
            self._drift[eid] = acc
            if np.max(np.abs(acc)) >= p.drift_min_step:
                moves.append((eid, acc))
        if not moves:
            return None
        work = state
        ops: list[Any] = []
        for eid, acc in moves:
            self._drift.pop(eid, None)
            for scale in (1.0, 0.5):
                try:
                    layer = displaced(work.units, eid, acc * scale, chart)
                    n = len(layer.edges[eid].curve.control_points)
                    op = MovePoints(
                        eid, tuple(range(1, n - 1)), layer.edges[eid].curve.control_points[1:-1]
                    )
                    trial = BorderChange(t, (op,), self._source("drift"), "drift")
                    work = apply_change(work, trial, mesh=ctx.mesh)
                except (TopologyError, ValueError):
                    continue
                ops.append(op)
                break
        if not ops:
            return None
        ctx.log.event(
            "border_drift",
            f"{len(ops)} frontier edges drift",
            magnitude=float(len(ops)),
            unit="edges",
            causes=(Cause("drift_speed", param(p.drift_speed), "m/yr"),),
        )
        return BorderChange(
            t, tuple(ops), self._source("frontier drift"), "drift", detail=f"{len(ops)} edges"
        )
