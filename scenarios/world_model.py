"""The model mode on the globe (G6, ``docs/global.md`` §6 G6): the G5 historical mode
(:class:`~scenarios.world_borders.WorldHistorical`) until a branch year, then the border
model of the regional ``ModelledOnset`` (``docs/p6-borders.md`` §13.16-13.25) on the global
node-set units, 0-200 CE.

    from scenarios.world import WorldMembers
    from scenarios.world_model import WorldModelled
    sim = WorldMembers(WorldModelled)(seed=0)   # timeline 0 -> 1, the model 1 -> 200
    sim.run()

- **branch** (:data:`BRANCH`, ``WorldModelled(branch=...)``): the Cliopatria timeline (with
  the G5 corrections) is replayed up to and including the branch year (its breaks at the
  branch apply: the 1 CE map); its later changes are dropped
  (``HistoricalBorders(until=...)`` just past the branch) and the model starts at the
  branch (``BorderModelParams.start``). From the branch the borders move only by the
  model: onset, information-form peace, field armies, cohesion and crises (one revolt per
  crisis), truce and renewal, capitals, the review fixes (deterministic cession priority);
  every move is a whole-unit transfer (G5 owner's decision 1: no ``PartitionLayer`` on the
  sphere, no frontier drift);
- **distance** (:data:`WORLD_DISTANCE_PARAMS`, G6 fix 1): the peace's balance at the
  front and supply bases that grow with the years held (off in the regional scenarios;
  :func:`world_model_params` chooses each);
- **herders** (:data:`WORLD_HERDER_PARAMS`, G6 fix 2): a herding people's soldiers are a
  share of its herders, fed by their herds and not by the state's grain
  (``PolityParams.herder_mobilization``; off in the regional scenarios and in G5);
- **holding** (:data:`WORLD_HOLDING_PARAMS`, G6 fix 3, B3', the default from 2026-12-18):
  conquering is not keeping. Land a peace cedes weighs on its new holder until it is
  integrated: its potential resistance, by supply cost, against a tenth of the holder's
  soldiers; uncovered new land is lost, back to the polity that ceded it or independent
  (:data:`WORLD_HOLDING_POLITY_PARAMS`: the polity system writes the herders it raises,
  which the resistance reads). :class:`WorldModelledPreHolding` is the model before (the
  runs up to ``runs/g6-ren-herd`` and the holding variants of ``scripts/g6_run.py``);
- **parameters** (:data:`WORLD_ONSET_PARAMS`): the regional ``ONSET_PARAMS``
  (``scenarios.sasanian_borders``) unchanged (``h_0`` = 0.01, weariness off, no fitting),
  except the two entries that are data of the Sasanian region: ``onset_history`` (the
  Roman-Persian wars before 300) and ``capitals`` (the capitals of 300) are empty;
- **no external strengths** (``docs/global.md`` §4.6 4): the globe is closed, every polity
  is whole. :meth:`WorldModelled.border_params` refuses ``external``, ``entries``,
  ``gateways`` and ``whole_polity_shares``; :func:`~scenarios.world_borders.records`
  already refuses the ``external_strength`` property;
- **capitals** (:data:`WORLD_CAPITALS`, owner's decision 5 of G6): the historical seats
  of the polities of the 1 CE map (Rome, Chang'an, Ctesiphon, ...; longitude and latitude
  with sources, scenario data, not fitted), each resolved to the land unit of the nearest
  land node (:func:`capital_units`; most seats are not among the Reba cities) and given
  to the model from the branch (``BorderModelParams.capitals``). A polity that does not
  hold its seat's unit at the branch (the map gives it to another polity or to none)
  takes no capital from the table (a ``capital_skipped`` event) and, like a polity
  without an entry, takes its most populous unit it owns and holds (the model's rule,
  §13.21); a lost capital moves the same way. ``WorldModelled(capitals=())``: none (the
  first G6 run);
- **wars' pressure**: the war system turns the model's wars (onsets, renewals, civil wars)
  into deaths and flight near the frontier (``WarSystem``, the regional mechanism); no war
  hook is given after the branch (no scripted war or conquest);
- **boundary inputs**: the Antonine plague (165-180, the G5 prior of its mortality) hits
  the nodes of the units the *timeline* gives the Roman Empire in 165
  (:data:`PLAGUE_MAP_YEAR`), whoever holds them in the model (owner's decision 6 of G6:
  the boundary input independent of the model's borders). ``WorldModelled(plague=
  "model")``: the units the model's Rome holds each year (G5's rule, the first G6 run;
  nothing once the model's Rome has fallen). Trade stays off (G5 owner's decision 5).

Not modelled (the scope of the regional model): wars into unowned land (``polity:none``:
the land Cliopatria leaves to no polity stays unowned; polities are born only of
secessions), raids, alliances (the dataset's Han-Xiongnu alliance is kept as a relation
but, as in the region, it does not act), crossing the sea (the onset needs units that share
a mesh edge; where a mesh edge spans a strait, two land units touch across it:
``scripts/g6_run.py`` lists those pairs and the wars fought only across them).
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar, Final

import numpy as np
from numpy.typing import NDArray

from eranshahr.data import DataPaths
from eranshahr.data.borders import Timeline
from eranshahr.engine.system import System
from eranshahr.features.ids import FeatureId, feature_id
from eranshahr.features.node_units import NodeUnits
from eranshahr.scenario.dsl import Params
from eranshahr.space.sphere import lonlat_to_unit
from eranshahr.state.borders import Suppression
from eranshahr.systems import BorderModel, BorderModelParams, PolitySystem, WarParams, WarSystem
from scenarios.sasanian_borders import ONSET_PARAMS
from scenarios.world import WorldBaseline, WorldInputs
from scenarios.world_borders import ANTONINE_SPAN, ROME, UnitParams, WorldHistorical

__all__ = [
    "BRANCH",
    "PLAGUE_MAP_YEAR",
    "PLAGUE_MODES",
    "WORLD_CAPITALS",
    "WORLD_DISTANCE_PARAMS",
    "WORLD_HERDER_PARAMS",
    "WORLD_HOLDING_PARAMS",
    "WORLD_HOLDING_POLITY_PARAMS",
    "WORLD_ONSET_PARAMS",
    "WorldCapital",
    "WorldModelled",
    "WorldModelledNoWarPressure",
    "WorldModelledPreHolding",
    "capital_units",
    "timeline_nodes",
    "world_model_params",
]

BRANCH: Final = 1.0
"""The branch year: Cliopatria's 1 CE (the G5 validation's slice, 44 polities); the
timeline's first break is 0 (``docs/global.md`` §1.2). Override with
``WorldModelled(branch=...)``."""


@dataclass(frozen=True)
class WorldCapital:
    """A polity's seat at the branch (scenario data): the polity, the seat's name, its
    longitude and latitude (degrees; the Pleiades representative point where Pleiades has
    the place), the source, and a note (the alternatives; 【仮置】 or 要確認 where the
    seat at 1 CE is uncertain)."""

    polity: FeatureId
    name: str
    lon: float
    lat: float
    source: str
    note: str = ""


def _p(slug: str) -> FeatureId:
    return feature_id("polity", slug)


WORLD_CAPITALS: Final[tuple[WorldCapital, ...]] = (
    WorldCapital(
        ROME,
        "Roma",
        12.4917,
        41.8899,
        "Pleiades 423025; Talbert (ed.) 2000, Barrington Atlas",
    ),
    WorldCapital(
        _p("han_dynasty"),
        "Chang'an",
        108.88,
        34.31,
        "Hanshu 28A (Dili zhi, Jingzhao yin); Bielenstein 1980, The Bureaucracy of Han "
        "Times; Twitchett & Loewe (eds.) 1986, The Cambridge History of China 1 (the Han "
        "city's ruins north-west of Xi'an, 要確認 the point)",
        "the Western Han's capital (202 BCE - 23 CE); the Eastern Han moved to Luoyang in 25: "
        "not scripted (after the branch the moves are the model's)",
    ),
    WorldCapital(
        _p("parthian_empire"),
        "Ctesiphon",
        44.5812,
        33.0947,
        "Pleiades 893976; Strabo 16.1.16 (the Parthian kings' winter residence); "
        "Bivar 1983, in The Cambridge History of Iran 3(1)",
        "【仮置】 the Arsacid court moved between residences: Ctesiphon (winter), Ecbatana "
        "(summer, Pleiades 903021), earlier Hecatompylos and Mithradatkert/Nisa; Ctesiphon "
        "is the main seat of the 1st century",
    ),
    WorldCapital(
        _p("xiongnu"),
        "Longcheng (approx.)",
        102.8,
        47.2,
        "Shiji 110 and Hanshu 94A (the chanyu's assembly at Longcheng in the fifth month); "
        "Di Cosmo 2002, Ancient China and Its Enemies",
        "【仮置】 location unknown: a point in the upper Orkhon valley (Arkhangai, the core of "
        "the Xiongnu elite cemeteries, Gol Mod and Noyon Uul), ±1°; the chanyu's court moved "
        "seasonally",
    ),
    WorldCapital(
        _p("satavahana_dynasty"),
        "Pratishthana (Paithan)",
        75.3854,
        19.4680,
        "Pleiades 50192 (Paithana); Ptolemy, Geography 7.1 (Baithana, royal seat of "
        "Siroptolemaios); Thapar 2002, Early India",
        "要確認 for 1 CE: Ptolemy's notice is of the 2nd century; the early Satavahana seat "
        "is debated (Junnar, Dhanyakataka/Amaravati later)",
    ),
    WorldCapital(
        _p("indo_scythians"),
        "Mathura",
        77.6788,
        27.4835,
        "Pleiades 59931 (Methora); the Mathura Lion Capital (satraps Rajuvula and Sodasa, "
        "c. 1 CE); Thapar 2002, Early India",
        "【仮置】 the Indo-Scythian kings (Azes) ruled from Taxila (Sirkap) until Gondophares "
        "took it (c. 20-46); the 1 CE map already gives Taxila to the Indo-Parthians, so the "
        "seat of the map's Indo-Scythian lands is the satraps' Mathura",
    ),
    WorldCapital(
        _p("indo_parthians"),
        "Taxila (Sirkap)",
        72.8152,
        33.7457,
        "Pleiades 60083; Marshall 1951, Taxila; Thapar 2002, Early India",
        "【仮置】 Gondophares I (c. 19-46) held Taxila (the Takht-i-Bahi inscription); before "
        "him the Indo-Parthian seat lay in Sistan/Arachosia (unlocated)",
    ),
    WorldCapital(
        _p("yuezhi"),
        "Bactra (approx. Jianshi)",
        66.9011,
        36.7679,
        "Pleiades 961886 (Bactra/Zariaspa); Hanshu 96A (the Da Yuezhi king at Jianshi "
        "cheng); Hulsewé & Loewe 1979, China in Central Asia",
        "【仮置】 the identification of Jianshi (Hou Hanshu: Lanshi) is debated: Bactra, or "
        "Dalverzin Tepe / Khalchayan north of the Oxus",
    ),
    WorldCapital(
        _p("himyarite_kingdom"),
        "Zafar",
        44.40,
        14.21,
        "Periplus Maris Erythraei 23 (Saphar the metropolis, Charibael's seat); Casson 1989, "
        "The Periplus Maris Erythraei",
    ),
    WorldCapital(
        _p("kingdom_of_kush"),
        "Meroe",
        33.7119,
        16.9369,
        "Pleiades 805630; Edwards 2004, The Nubian Past",
    ),
    WorldCapital(
        _p("kingdom_of_armenia"),
        "Artaxata",
        44.5752,
        39.8819,
        "Pleiades 874361; Strabo 11.14.6; Garsoïan 1997, in Hovannisian (ed.), The Armenian "
        "People from Ancient to Modern Times 1",
    ),
    WorldCapital(
        _p("wusun"),
        "Chigu (approx.)",
        78.4,
        42.4,
        "Hanshu 96B (the Kunmi's seat at Chigu, the Red Valley city); Hulsewé & Loewe 1979, "
        "China in Central Asia",
        "【仮置】 location unknown: a point east of Lake Issyk-Kul (Karakol), ±1°",
    ),
    WorldCapital(
        _p("goguryeo"),
        "Jolbon (Wunü Shan)",
        125.41,
        41.32,
        "Samguk sagi 13 (Goguryeo bongi: Jolbon, then Gungnae from 3 CE); Barnes 2001, State "
        "Formation in Korea (要確認)",
        "要確認: the move to Gungnae (Ji'an, 126.18 E, 41.13 N) is dated 3 CE; not scripted",
    ),
    WorldCapital(
        _p("thracian_kingdom"),
        "Bizye",
        27.7653,
        41.5727,
        "Pleiades 511190; Strabo 7 fr. 48; Sullivan 1990, Near Eastern Royalty and Rome (要確認)",
        "要確認: the seat of the Sapaean-Astaean kings (Rhoemetalces I)",
    ),
    WorldCapital(
        _p("zapotec_civilization"),
        "Monte Albán",
        -96.767,
        17.044,
        "Marcus & Flannery 1996, Zapotec Civilization",
    ),
    WorldCapital(
        _p("mauretania"),
        "Iol Caesarea",
        2.1918,
        36.6071,
        "Pleiades 295279; Roller 2003, The World of Juba II and Kleopatra Selene",
        "Volubilis was a second, western royal centre",
    ),
    WorldCapital(
        _p("kingdom_of_cappadocia"),
        "Mazaka (Caesarea)",
        35.4744,
        38.7264,
        "Pleiades 629035; Strabo 12.2.7-9",
    ),
    WorldCapital(
        _p("kingdom_of_axum"),
        "Aksum",
        38.72,
        14.13,
        "Periplus Maris Erythraei 4 (the metropolis of the Axomites); Phillipson 1998, "
        "Ancient Ethiopia",
        "要確認 for 1 CE: the Periplus is of the mid-1st century",
    ),
    WorldCapital(
        _p("kingdom_of_pontus"),
        "Kabeira (Sebaste)",
        37.0201,
        40.5892,
        "Pleiades 857177; Strabo 12.3.31 (Pythodoris' royal residence)",
        "要確認: Amaseia was the older royal city",
    ),
    WorldCapital(
        _p("caucasian_albania"),
        "Kabalaka",
        47.8458,
        40.9814,
        "Pleiades 863768 (Chabala); Pliny, Natural History 6.29",
    ),
    WorldCapital(
        _p("hadhramaut"),
        "Shabwa",
        47.01,
        15.37,
        "Pliny, Natural History 6.155 (Sabota); Periplus Maris Erythraei 27; Pleiades 906027 "
        "(Sabbatha, unlocated; the point is the excavated site)",
    ),
    WorldCapital(
        _p("anuradhapura"),
        "Anuradhapura",
        80.40,
        8.35,
        "Mahavamsa 10; Coningham 1999, Anuradhapura 1 (要確認)",
    ),
    WorldCapital(
        _p("cimmerian_bosporus"),
        "Panticapaeum",
        36.4686,
        45.3510,
        "Pleiades 854719; Strabo 7.4.4",
    ),
    WorldCapital(
        _p("indo_greeks"),
        "Sagala",
        74.5415,
        32.2382,
        "Pleiades 59812 (Euthymedeia/Sangala); Milindapañha 1 (Menander's capital); "
        "Narain 1957, The Indo-Greeks",
        "【仮置】 the last Indo-Greek kings (Strato II, to c. 10 CE) are placed in eastern "
        "Punjab; their seat is not attested",
    ),
    WorldCapital(
        _p("judea"),
        "Jerusalem",
        35.2350,
        31.7772,
        "Pleiades 687928; Josephus, Jewish Antiquities 17",
    ),
    WorldCapital(
        _p("early_cholas"),
        "Uraiyur",
        78.6796,
        10.6873,
        "Pleiades 50020 (Orthoura); Ptolemy, Geography 7.1 (royal seat of Sora)",
        "Kaveripattinam (Puhar) was the Chola port",
    ),
    WorldCapital(
        _p("early_pandyas"),
        "Madurai",
        78.1225,
        9.9084,
        "Pleiades 50138 (Modoura); Ptolemy, Geography 7.1 (royal seat of Pandion)",
    ),
)
"""The capitals at the branch (owner's decision 5 of G6): the seats of the polities of the
1 CE map, from the branch (:class:`WorldModelled` resolves each to a unit with
:func:`capital_units`). 27 of the map's 28 polities: the Maya city-states have no single
seat and take their most populous unit. The seats of the Indo-Scythians, the
Indo-Parthians, the Yuezhi, the Xiongnu, the Wusun, the Parthians and the Indo-Greeks are
【仮置】 (see each note and ``docs/global.md`` G6). Later moves are the model's (no
historical move after the branch is scripted)."""


WORLD_ONSET_PARAMS: Final[Mapping[str, Any]] = {
    **ONSET_PARAMS,
    "onset_history": (),
    "capitals": (),
}
"""The border model's parameters on the globe: the regional ``ONSET_PARAMS`` (onset with
``h_0`` = 0.01, information peace hazard, collapse only when losing, material exhaustion
recovering in 7 years without a war-year term, field share 0.2 with winter quarters,
civil-war pressure, capitals; weariness of each war off) with its two pieces of Sasanian
data emptied: no wars before the branch (the pairs' rivalry ``R`` starts at 0) and none
of the Sasanian capitals (the globe's, :data:`WORLD_CAPITALS`, need the units:
:class:`WorldModelled` resolves them and adds them to these). Not re-tuned."""

WORLD_DISTANCE_PARAMS: Final[Mapping[str, Any]] = {
    "front_balance": True,
    "supply_integration": True,
}
"""G6 fix 1, distance (``docs/g6-expansion-diagnosis.md`` §11; owner-approved): (a)
``front_balance``, the peace's balance (the beliefs' prior, the truce, the renewal) at
the front with the loss of strength over distance; (b) ``supply_integration``, supply
from the capital and from held units whose capacity grows with the years held
(``integration_years`` 25, 【仮置】). On in :class:`WorldModelled` only (the regional
scenarios keep the P6d.2 rules); each can be turned off alone
(:func:`world_model_params`)."""


WORLD_HERDER_PARAMS: Final[Mapping[str, Any]] = {
    "herder_mobilization": 0.1,
    "herder_threshold": 0.5,
}
"""G6 fix 2, herder mobilisation (``docs/g6-expansion-diagnosis.md`` §14): the polity
system's ``PolityParams`` overrides of :class:`WorldModelled`. A tenth of the herders of
the herding communities (nodes where herding is at least half the farm labour) are
soldiers mounted and fed by their herds (【仮置】 0.1: the order of Chinggis Khan's muster of
1206; the Shiji's "every man who can draw a bow" is the upper bound, about a quarter). Off
in the regional scenarios and in G5 (``PolityParams()``); ``WorldModelled.herder_params``
chooses (``{}``: off)."""


WORLD_HOLDING_PARAMS: Final[Mapping[str, Any]] = {
    "holding_capacity": True,
    "holding_resistance": True,
    "holding_supply_order": True,
    "holding_exclude_self": True,
}
"""G6 fix 3, holding capacity in the form B3' (``docs/g6-expansion-diagnosis.md``
§16-§19; owner's decision of 2026-12-18, "保持も入れよう": the default of
:class:`WorldModelled`). Each year a polity's units ceded to it by an interstate peace and
not yet integrated (``κ = 1 - exp(-a/τ_I)``, ``a`` the years held) weigh on its garrison
(``holding_capacity``): the load is their potential resistance in soldier-equivalents,
``Σ (1 - κ_u) R_u / φ_u`` with ``R_u = μ_s (P_u - H_u) + μ_h H_u`` (``holding_resistance``),
against the capacity ``g_s S`` (``holding_soldier_share`` ``g_s`` 0.1, 【仮置】: the field
share 0.2 over two garrison soldiers per potential resister), covered in the order of the
units' supply cost (``holding_supply_order``), the cost read without the unit itself as a
source (``holding_exclude_self``: ``κ`` counted once). An uncovered unit is lost at the
hazard ``h (1 - κ_u) f_u`` (``holding_rate`` ``h`` 0.2 a year, 【仮置】), back to the polity
that ceded it or independent. The other coefficients keep their ``BorderModelParams``
defaults (``integration_years`` 25, 【仮置】, shared with ``supply_integration``). The
costs of holding (tax efficiency of new land, garrisons out of the war strength,
``holding_taxation``/``holding_garrison``, §20) are not adopted: off until a toy model
has checked them (owner's decision of 2026-12-18). Off in the regional scenarios and in
G5; :func:`world_model_params` ``(holding=False)`` and :class:`WorldModelledPreHolding`:
the model before."""

WORLD_HOLDING_POLITY_PARAMS: Final[Mapping[str, Any]] = {"mobilizable": True}
"""The polity system's side of :data:`WORLD_HOLDING_PARAMS`: it writes the state
``mobilizable`` (each node's herders it raises, and ``μ_h``), the ``H_u`` and ``μ_h`` of the
potential resistance (``PolityParams.mobilizable``; a record the run reads only through
``holding_resistance``)."""


def world_model_params(
    front_balance: bool = True,
    supply_integration: bool = True,
    holding: bool = True,
    **kw: Any,
) -> BorderModelParams:
    """:data:`WORLD_ONSET_PARAMS` with the distance fixes chosen one by one (both:
    :class:`WorldModelled`'s default; neither: the model of ``runs/g6-r4``), the holding
    of :data:`WORLD_HOLDING_PARAMS` with its diagnostic tables (``holding_record``; the run
    is the same without them) or none (``holding=False``: the model before 2026-12-18,
    :class:`WorldModelledPreHolding`), and any other override."""
    return BorderModelParams(
        **{
            **WORLD_ONSET_PARAMS,
            "front_balance": front_balance,
            "supply_integration": supply_integration,
            **({**WORLD_HOLDING_PARAMS, "holding_record": True} if holding else {}),
            **kw,
        }
    )


PLAGUE_MAP_YEAR: Final = ANTONINE_SPAN[0]
"""The year of the timeline whose Roman Empire the Antonine plague hits in the model mode
(165, its first year; ``WorldModelled(plague="timeline")``, the default)."""

PLAGUE_MODES: Final = ("timeline", "model")
"""Where the Antonine plague strikes in the model mode: ``"timeline"``, the nodes of the
units the timeline gives the Roman Empire in :data:`PLAGUE_MAP_YEAR` (owner's decision 6
of G6); ``"model"``, the units the model's Rome holds each year (G5's rule; the first G6
run)."""


def capital_units(
    units: NodeUnits, node_xyz: NDArray[np.float64], capitals: Sequence[WorldCapital]
) -> dict[FeatureId, FeatureId]:
    """Each capital's unit (by polity): the unit of the land node nearest its longitude
    and latitude (great circle; the nodes of water units are skipped: at 100 km the node
    nearest a coastal seat, as Rome's or Panticapaeum's, can be a sea node). ``node_xyz``:
    the mesh's nodes on the unit sphere. ``ValueError`` for two capitals of one polity."""
    out: dict[FeatureId, FeatureId] = {}
    if not capitals:
        return out
    land = np.concatenate(
        [units.nodes_of(f) for f in units.ids if not units.properties(f).get("water")]
    )
    xyz = np.asarray(node_xyz, dtype=np.float64)[land]
    pts = np.asarray(lonlat_to_unit(np.array([[c.lon, c.lat] for c in capitals])))
    nearest = land[np.argmax(pts @ xyz.T, axis=1)]
    for c, n in zip(capitals, nearest.tolist(), strict=True):
        if c.polity in out:
            raise ValueError(f"two capitals for {c.polity}")
        out[c.polity] = units.ids[int(units.labels[n])]
    return out


def timeline_nodes(
    units: NodeUnits, timeline: Timeline, polity: FeatureId, t: float
) -> NDArray[np.intp]:
    """The nodes of the units ``timeline`` gives ``polity`` at ``t`` (ascending)."""
    held = [u for u, p in timeline.owner_at(t).items() if p == polity]
    if not held:
        return np.zeros(0, dtype=np.intp)
    return np.sort(np.concatenate([units.nodes_of(u) for u in held])).astype(np.intp)


class WorldModelled(WorldHistorical):
    """The global model mode (module docstring). ``branch``: the branch year (default
    :data:`BRANCH`); ``model``: the border model's parameters (default
    :data:`WORLD_ONSET_PARAMS` with :data:`WORLD_DISTANCE_PARAMS` and
    :data:`WORLD_HOLDING_PARAMS`, :func:`world_model_params`); ``capitals``: the
    seats at the branch (default :data:`WORLD_CAPITALS`; ``()`` for none), added to
    ``model.capitals`` (if
    ``model.capital``); ``plague``: one of :data:`PLAGUE_MODES` (default ``"timeline"``);
    the other arguments as :class:`WorldHistorical`."""

    branch: ClassVar[float] = BRANCH
    model_params: ClassVar[BorderModelParams] = world_model_params()
    world_capitals: ClassVar[tuple[WorldCapital, ...]] = WORLD_CAPITALS
    plague_mode: ClassVar[str] = "timeline"
    war_pressure: ClassVar[bool] = True
    """The war system turns the model's wars into deaths and flight (the regional
    ``ModelledOnset``'s)."""
    war_loss_table: ClassVar[bool] = True
    """The war system's ``war_losses`` diagnostic table (the run is the same either way)."""
    herder_params: ClassVar[Mapping[str, Any]] = {
        **WORLD_HERDER_PARAMS,
        **WORLD_HOLDING_POLITY_PARAMS,
    }
    """``PolityParams`` overrides of the polity system (:data:`WORLD_HERDER_PARAMS` and
    :data:`WORLD_HOLDING_POLITY_PARAMS`; :data:`WORLD_HERDER_PARAMS` alone in
    :class:`WorldModelledPreHolding`; ``{}``: every soldier paid in grain, the model of
    ``runs/g6-dist-ab``)."""
    herding_record: ClassVar[bool] = True
    """The evaluation's G-6 observation (``PolityParams.herding_record`` at the branch): the
    herding nodes of the branch year and each polity's herders, whatever the herder
    mobilisation (a diagnostic; the run is the same either way)."""

    def __init__(
        self,
        inputs: WorldInputs | None = None,
        *,
        branch: float | None = None,
        model: BorderModelParams | None = None,
        capitals: Sequence[WorldCapital] | None = None,
        plague: str | None = None,
        units: UnitParams | None = None,
        suppress: Sequence[str | Suppression] = (),
        properties: Mapping[FeatureId, Mapping[str, float]] | None = None,
        paths: DataPaths | None = None,
    ) -> None:
        b = type(self).branch if branch is None else float(branch)
        # the branch year's own breaks are replayed (the timeline's state *at* the branch:
        # ``until`` drops changes at or after it, so it sits just past ``b``); the model
        # starts at ``b`` (``BorderModelParams.start``)
        super().__init__(
            inputs,
            units=units,
            until=math.nextafter(b, math.inf),
            suppress=suppress,
            properties=properties,
            paths=paths,
        )
        self.branch_year = b
        self.model = model if model is not None else type(self).model_params
        self.capitals = tuple(type(self).world_capitals if capitals is None else capitals)
        self.plague = type(self).plague_mode if plague is None else plague
        if self.plague not in PLAGUE_MODES:
            raise ValueError(f"plague must be one of {PLAGUE_MODES}, got {self.plague!r}")

    def capital_units(self) -> dict[FeatureId, FeatureId]:
        """Each listed capital's unit (:func:`capital_units`), by polity."""
        if self.inputs is None:
            raise ValueError("the capitals' units need the world inputs")
        return capital_units(self.history().units, self.inputs.area.mesh.nodes, self.capitals)

    def border_params(self, p: Params) -> BorderModelParams:
        """The model's parameters, with the capitals (their units, from the branch) and
        the start at the branch; ``ValueError`` if they bring polities from outside the
        map (the globe is closed, ``docs/global.md`` §4.6 4) or war hooks (no scripted war
        after the branch)."""
        m = self.model
        outside = [
            name
            for name, value in (
                ("external", m.external),
                ("entries", m.entries),
                ("gateways", m.gateways),
                ("whole_polity_shares", m.whole_polity_shares),
            )
            if value
        ]
        if outside:
            raise ValueError(
                f"the globe is closed: no polity from outside the map ({', '.join(outside)})"
            )
        if m.wars:
            raise ValueError("no scripted war after the branch (BorderModelParams.wars)")
        change: dict[str, Any] = {}
        if m.start is None:
            change["start"] = self.branch_year
        if self.capitals and m.capital and self.inputs is not None:
            seats = self.capital_units()
            change["capitals"] = (
                *m.capitals,
                *((pol, u, self.branch_year) for pol, u in seats.items()),
            )
        return dataclasses.replace(m, **change) if change else m

    def system_params(self, p: Params) -> dict[str, Any]:
        sp = super().system_params(p)
        sp["war"] = WarParams(loss_table=type(self).war_loss_table)
        if type(self).herder_params:
            sp["polity"] = dataclasses.replace(sp["polity"], **type(self).herder_params)
        if type(self).herding_record:  # G-6's observation (the run is the same either way)
            sp["polity"] = dataclasses.replace(sp["polity"], herding_record=self.branch_year)
        if self.plague == "timeline" and self.inputs is not None:
            d = sp["demography"]
            if any(s.polities == (ROME,) for s in d.shocks):
                h = self.history()
                nodes = timeline_nodes(h.units, h.timeline, ROME, PLAGUE_MAP_YEAR)
                sp["demography"] = dataclasses.replace(
                    d,
                    shocks=tuple(
                        dataclasses.replace(
                            s,
                            polities=(),
                            nodes=tuple(nodes.tolist()),
                            detail=f"{s.detail}; in the timeline's Roman Empire of "
                            f"{PLAGUE_MAP_YEAR:g} ({len(nodes)} nodes), whoever holds them",
                        )
                        if s.polities == (ROME,)
                        else s
                        for s in d.shocks
                    ),
                )
        return sp

    def systems(self, p: Params) -> Sequence[System | str]:
        base = WorldBaseline.systems(self, p)
        if self.inputs is None:
            return base
        sp = self.system_params(p)
        borders = BorderModel(
            self.border_params(p),
            plan=self.history().plan(self.properties),
            until=self.until,
            suppress=self.suppress,
        )
        out: list[System | str] = [borders, *base, PolitySystem(sp["polity"])]
        if type(self).war_pressure:
            out.append(WarSystem(sp["war"]))
        return tuple(out)


class WorldModelledPreHolding(WorldModelled):
    """:class:`WorldModelled` as it was before the holding became its default (2026-12-18):
    the distance fixes and herder mobilisation, no holding (``world_model_params(holding=
    False)``, :data:`WORLD_HERDER_PARAMS` without ``mobilizable``). The model of
    ``runs/g6-ren-herd`` (``scripts/g6_run.py --variant ab+herd``) and the base of the
    earlier variants, which keep reproducing their saved runs."""

    model_params: ClassVar[BorderModelParams] = world_model_params(holding=False)
    herder_params: ClassVar[Mapping[str, Any]] = WORLD_HERDER_PARAMS


class WorldModelledNoWarPressure(WorldModelled):
    """:class:`WorldModelled` without the war system (the wars move borders but kill and
    displace no one): a sensitivity of the economy's response, not a mode."""

    war_pressure: ClassVar[bool] = False
