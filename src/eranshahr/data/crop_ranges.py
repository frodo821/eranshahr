"""Where crops and livestock were known around 1 CE (G4, ``docs/global.md`` §4.2).

The ranges are **input facts** (provenance ``HISTORICAL``, overridable like any layer;
:mod:`eranshahr.data.crops` gives the form), drawn from syntheses of the domestication and
spread of crops, not fitted to any region's numbers. Climate decides *how well* a crop
grows (the potentials of :mod:`eranshahr.systems.livelihoods_world`); these ranges only say
*whether it was there*: around 1 CE the Old World has no maize, potato or cassava, the New
World no wheat, rice or cattle.

Two kinds of limit, kept apart. A **diffusion** limit (a crop or animal had not yet
arrived: the farmers' front in Africa, maize north of the South-West, cattle in Japan) is
a hand-drawn polygon (coarse, 【仮置】, with sources; 1 CE) whose edge
:func:`crop_layers` softens over :data:`SOFT_EDGE`. An **environmental** limit (the tsetse
fly, closed tropical forest, the date palm's dry heat, the aridity that makes qanats
worth digging, the winter cereals' cool wet season, rice's water, the camelids'
highlands) is a smooth rule on the climate layers in the livelihoods, so it follows the
real geography; its polygon here is drawn wide (or is the region where the rule applies:
``tsetse``, ``camelids``). :data:`CROPS_1CE` holds them. :data:`CROPS_1CE_BOXES` keeps the
first ranges (lon/lat boxes with the environmental limits drawn in as boxes) for
comparison.

Crops (the names the global livelihoods read): ``winter_cereals`` (wheat, barley),
``rice`` (Asian rice; African rice in the inner Niger delta), ``millet`` (foxtail and
broomcorn millet, sorghum, pearl and finger millet), ``roots`` (yams, taro, bananas,
manioc and sweet potato), ``maize``, ``potato`` (with quinoa), ``date_palm``, ``qanat``
(the technique), ``inhabited`` (where people lived at all; hard edges, islands),
``livestock`` (cattle, sheep, goats, horses, camels, pigs, water buffalo; in the Andes the
camelids), and the regions of two rules: ``tsetse`` (Africa south of the Sahara) and
``camelids`` (the Andes).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

import numpy as np
import shapely
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from eranshahr.core.provenance import SourceKind
from eranshahr.data.crops import CropPresence, CropRange, crop_presence_layer
from eranshahr.mesh.fields import MeshFieldLayer
from eranshahr.mesh.spec import Mesh

__all__ = ["CROPS_1CE", "CROPS_1CE_BOXES", "CROP_NAMES", "SOFT_EDGE", "crop_layers", "soften"]

_LARSON: Final = "Larson et al. 2014 (PNAS 111:6139)"
_FULLER: Final = "Fuller 2011 (Rice 4:78)"
_PHILLIPSON: Final = "Phillipson 2005 (African Archaeology, 3rd ed.)"
_PIPERNO: Final = "Piperno 2011 (Curr. Anthropol. 52:S453)"
_BELLWOOD: Final = "Bellwood 2005 (First Farmers)"
_PLACEHOLDER: Final = "【仮置】 boxes at the 100 km scale"


def _boxes(*boxes: tuple[float, float, float, float]) -> shapely.MultiPolygon | shapely.Polygon:
    out = shapely.union_all([shapely.box(*b) for b in boxes])
    assert isinstance(out, shapely.Polygon | shapely.MultiPolygon)
    return out


TSETSE: Final = (-18.0, -10.0, 28.0, 10.0)
"""The humid tsetse belt of West and Central Africa (south of 10°N, west of the Great
Lakes): trypanosomiasis kept cattle out (Gifford-Gonzalez 2000; 【仮置】 box)."""
UNINHABITED: Final = (
    (165.0, -53.0, 180.0, -34.0),  # New Zealand and its subantarctic islands
    (-180.0, -48.0, -175.0, -34.0),  # Chatham (across the date line)
    (-179.5, -31.5, -177.5, -29.0),  # Kermadec
    (-169.0, -30.0, -110.0, 15.0),  # remote Polynesia east of Samoa
    (-110.0, -28.0, -108.0, -26.0),  # Rapa Nui
    (-161.0, 18.0, -154.0, 23.0),  # Hawaii
    (158.5, -32.0, 168.5, -28.5),  # Lord Howe, Norfolk
    (140.5, 24.0, 142.5, 28.0),  # Bonin and Volcano islands
    (-25.0, 63.0, -13.0, 67.0),  # Iceland
    (-7.8, 61.3, -6.2, 62.5),  # Faroes (settled about 500-800 CE)
    (-9.5, 70.5, -7.5, 71.3),  # Jan Mayen
    (10.0, 74.0, 35.0, 81.0),  # Svalbard
    (44.0, 79.5, 66.0, 82.0),  # Franz Josef Land
    (-180.0, 70.5, -177.0, 71.7),  # Wrangel
    (43.0, -26.0, 51.0, -11.5),  # Madagascar
    (45.0, -10.5, 56.5, -3.5),  # Seychelles
    (71.0, -7.5, 73.0, -5.0),  # Chagos
    (55.0, -22.0, 58.0, -19.0),  # the Mascarenes
    (63.0, -20.0, 64.0, -19.5),  # Rodrigues
    (37.0, -47.5, 52.5, -46.0),  # Prince Edward, Crozet
    (68.0, -50.0, 71.0, -48.0),  # Kerguelen
    (73.0, -53.5, 74.0, -52.7),  # Heard
    (77.0, -39.0, 78.0, -37.5),  # Amsterdam, St Paul
    (-32.0, 36.0, -24.0, 40.0),  # the Azores
    (-17.5, 29.9, -15.5, 33.3),  # Madeira, the Selvagens
    (-25.5, 14.5, -22.5, 17.5),  # Cape Verde
    (-65.2, 32.0, -64.5, 32.6),  # Bermuda
    (-14.6, -8.1, -14.2, -7.8),  # Ascension
    (-6.0, -16.2, -5.5, -15.8),  # St Helena
    (-13.0, -41.0, -9.5, -37.0),  # Tristan da Cunha, Gough
    (-62.0, -53.0, -57.0, -50.8),  # the Falklands
    (-38.5, -55.0, -35.5, -53.5),  # South Georgia
    (-92.5, -1.5, -89.0, 0.8),  # Galapagos
    (-81.0, -34.0, -78.5, -33.5),  # Juan Fernandez
    (-115.5, 18.0, -110.0, 19.5),  # Revillagigedo
)
"""Lon/lat boxes no one lived in around 1 CE (the ``inhabited`` range's holes)."""


def _range(
    crop: str, region: object, *sources: str, note: str = "", checked: str = _PLACEHOLDER
) -> CropRange:
    text = "; ".join((*sources, checked)) + (f"; {note}" if note else "")
    return CropRange(crop, region, source=text)


CROPS_1CE_BOXES: Final = CropPresence(
    (
        _range(
            "winter_cereals",
            _boxes((-20.0, 20.0, 150.0, 70.0), (33.0, 5.0, 44.0, 20.0)),
            _LARSON,
            note="Europe, North Africa, West, Central, South and East Asia; Ethiopian highlands",
        ),
        _range(
            "rice",
            _boxes((66.0, -11.0, 146.0, 42.0), (-12.0, 10.0, -2.0, 16.0)),
            _FULLER,
            _BELLWOOD,
            note="Asian rice from the Indus to Japan and Java; African rice in the inner "
            "Niger delta (要確認)",
        ),
        _range(
            "millet",
            _boxes((-10.0, 5.0, 145.0, 58.0), (-18.0, -15.0, 52.0, 20.0)),
            _LARSON,
            _PHILLIPSON,
            note="Eurasian millets; sorghum and pearl millet of the Sahel, East Africa and "
            "India; Bantu farmers to about 15°S (要確認)",
        ),
        _range(
            "roots",
            _boxes(
                (-18.0, -15.0, 45.0, 15.0), (90.0, -12.0, 160.0, 25.0), (-110.0, -25.0, -34.0, 23.0)
            ),
            _LARSON,
            _PIPERNO,
            note="yams and oil palm of West and Central Africa; taro, yams and bananas of "
            "South-East Asia and New Guinea; manioc and sweet potato of the tropical Americas",
        ),
        _range(
            "maize",
            _boxes(
                (-118.0, 13.0, -95.0, 37.0), (-95.0, 7.0, -77.0, 23.0), (-82.0, -35.0, -34.0, 12.0)
            ),
            _PIPERNO,
            note="Mesoamerica and the American South-West; South America (spread by 1 CE "
            "要確認); not yet in eastern North America",
        ),
        _range("potato", _boxes((-82.0, -40.0, -62.0, 10.0)), _LARSON, note="the Andes"),
        _range(
            "date_palm",
            _boxes((-18.0, 15.0, 75.0, 38.0)),
            _LARSON,
            note="the Sahara's oases, Arabia, Mesopotamia, Iran, the Indus",
        ),
        _range(
            "qanat",
            _boxes((-20.0, 15.0, 80.0, 45.0)),
            "Wulff 1966 (The Traditional Crafts of Persia)",
            note="Iran, Central Asia, Arabia (falaj), Egypt's western oases (要確認)",
        ),
        _range(
            "livestock",
            _boxes(
                (-30.0, 10.0, 60.0, 71.0),
                (60.0, 10.0, 128.0, 57.0),
                (128.0, 33.0, 132.0, 43.0),
                (-30.0, -10.0, 28.0, 10.0),
                (28.0, -10.0, 52.0, 10.0),
                (52.0, -11.0, 130.0, 10.0),
                (12.0, -35.0, 30.0, -17.0),
                (-80.0, -30.0, -63.0, -5.0),
            ).difference(shapely.box(*TSETSE)),
            _LARSON,
            _PHILLIPSON,
            "Gifford-Gonzalez 2000 (Afr. Archaeol. Rev. 17:95)",
            note="the Old World north of 10°S; north to 71°N west of the Urals, to the "
            "forest-steppe (57°N) east of them (herding in the taiga and of reindeer "
            "later); Korea, not yet Japan (horses and cattle from the 4th-5th century); "
            "not in the humid tsetse belt of West and Central Africa; Khoikhoi herders in "
            "south-western Africa by about 2000 BP (要確認); island South-East Asia to "
            "130°E (pigs in New Guinea 要確認); camelids of the Andes; none in Australia",
        ),
        _range(
            "inhabited",
            shapely.box(-180.0, -60.0, 180.0, 90.0).difference(_boxes(*UNINHABITED)),
            "Kirch 2000 (On the Road of the Winds)",
            "Wilmshurst et al. 2011 (PNAS 108:1815)",
            "Dewar & Wright 1993 (J. World Prehist. 7:417)",
            note="no one around 1 CE in Antarctica, New Zealand, remote Oceania east of "
            "Samoa and Tonga, Hawaii, Iceland, the Faroes, the Arctic islands, Madagascar "
            "(settled about 500 CE; earlier visits 要確認), the islands of the Indian Ocean "
            "east of Africa, the Atlantic islands but the Canaries and the British Isles, "
            "the Falklands, Galapagos",
        ),
    )
)
"""The first ranges of G4: lon/lat boxes, the environmental limits included (the tsetse
belt as a box). Kept for comparison (``scenarios.world.world_inputs(ranges="boxes")``)."""


# -- the ranges of 1 CE: diffusion limits only ---------------------------------------
#
# Each polygon is drawn by hand (lon/lat, coarse) and says where a crop, an animal or a
# technique had arrived by about 1 CE. The first polygons were drawn from memory; on
# 2026-12-17 each was checked against the syntheses named in its docstring and corrected
# where a source disagrees at the 100 km scale (``docs/global.md`` §6 G4, "範囲の照合").
# Where the literature is contested the polygon keeps a reasonable extent and the
# docstring says so. Where the limit is the environment (the tsetse fly, closed tropical
# forest, the date palm's dry heat, the aridity that makes qanats worth digging, the
# winter cereals' cool wet season, rice's water), the polygon is drawn wide and the limit
# is a smooth rule on the climate layers in :mod:`eranshahr.systems.livelihoods_world`.
# The polygons' edges are softened over :data:`SOFT_EDGE` on the mesh (:func:`crop_layers`).

OLD_WORLD: Final = shapely.union_all(
    [
        shapely.box(-30.0, -40.0, 60.0, 82.0),  # Africa, Europe, western Asia
        shapely.box(60.0, -11.0, 180.0, 82.0).difference(shapely.box(112.0, -45.0, 156.0, -10.5)),
    ]
)
"""Afro-Eurasia with island South-East Asia, not Sahul (the sea between)."""

_FRONT_LINE: Final = (
    (12.0, -6.0), (16.0, -5.0), (22.0, -5.0), (27.0, -5.0), (30.0, -5.0), (33.0, -5.0),
    (36.0, -4.0), (40.0, -4.0),
)  # fmt: skip
BANTU_FRONT: Final = shapely.Polygon([(-30.0, 40.0), (-30.0, -6.0), *_FRONT_LINE, (60.0, -4.0),
                                      (60.0, 40.0)])  # fmt: skip
"""Africa (with Arabia) north of the farmers' front of about 1 CE (0-100 CE): the lower
Congo and the inner Congo basin (Imbonga, 400-100 BCE; Seidensticker et al. 2021, Fig. 2-3),
the Great Lakes (Urewe), north-eastern Tanzania and the Kenya coast; not yet northern
Angola (Benfica, about 200 CE; Russell, Silva & Steele 2014, Fig. 1), the Kasai, Zambia,
Malawi, Mozambique or the Transvaal (farmers south of the Zambezi from the 3rd century;
Lander & Russell 2018, Fig. 4-6; Phillipson 2005). The front was patchy and the Kasai
savannas have few dates (absence partly a gap in fieldwork); Grollemund et al. 2015 give
the routes, not a 1 CE line. Also the southern limit of livestock in East Africa: the
Pastoral Neolithic reached Luxmanda (4.3°S; Grillo et al. 2018), not central Tanzania."""

HERDERS_SOUTH: Final = shapely.Polygon(
    [(11.0, -17.0), (22.0, -17.0), (26.0, -19.0), (29.0, -19.0), (30.0, -22.0), (27.0, -24.0),
     (21.0, -29.0), (22.0, -33.0), (25.0, -33.0), (25.0, -34.5), (20.0, -35.0), (17.0, -33.0),
     (14.0, -23.0)]
)  # fmt: skip
"""Herders of sheep (and in northern Botswana cattle) in south-western Africa by about
2000 BP, ahead of the farmers, along two routes (Sadr 2015, Fig. 1, 4): the Atlantic
side to the Cape (Leopard Cave, Namibia, caprines about 2200 BP, Pleurdeau et al. 2012;
Spoegrivier and Blombos, sheep about 2000 BP, Sealy & Yates 1994) and the
Zambezi-Limpopo watershed to the Makgadikgadi and Lake Ngami (Toteng, sheep and cattle
149 BCE-51 CE, Robbins et al. 2005). Not the Karoo interior, Free State or Lesotho.
Contested: Bambata and the middle Limpopo (undated sheep), northern Namibia (little
evidence), the eastern edge on the south coast (25°E)."""

HERDERS_NORTH_ASIA: Final = shapely.Polygon(
    [(60.0, 90.0), (60.0, 58.0), (75.0, 57.0), (90.0, 56.0), (105.0, 54.0), (120.0, 53.0),
     (135.0, 50.0), (180.0, 50.0), (180.0, 90.0)]
)  # fmt: skip
"""Siberia beyond the forest-steppe: horse and cattle herding reached Yakutia with the
Sakha in the 13th-15th century; the Sargat and Transbaikal sites lie south of the line.
Contested: draft reindeer at Ust'-Polui (66.5°N) about 2000 BP (Losey et al. 2021), small
scale; pigs of the lower Amur."""

JAPAN: Final = shapely.box(128.5, 30.0, 146.0, 46.0)
"""Japan: no cattle nor horses in the Wa of the *Wei zhi* (3rd century); horses and cattle
from the 5th century (Yayoi pigs were loosely managed, marginal)."""
RYUKYU: Final = shapely.box(123.0, 24.0, 131.0, 30.0)
"""The Ryukyus: foragers around 1 CE."""

HOKKAIDO: Final = shapely.box(139.0, 41.5, 150.0, 75.0)
"""Hokkaido and Sakhalin: Epi-Jomon foragers, no rice; barley only with the Okhotsk culture
(5th-10th century; Leipe et al. 2017)."""

MONSOON_ASIA: Final = shapely.Polygon(
    [(64.0, 22.0), (67.0, 29.0), (71.0, 33.0), (72.0, 36.0), (76.0, 36.0), (97.0, 35.0),
     (104.0, 38.0), (112.0, 40.0), (118.0, 41.0), (124.0, 42.0), (130.0, 42.0), (140.0, 42.0),
     (142.0, 40.0), (141.0, 35.0), (132.0, 32.0), (128.0, 31.0), (122.0, 26.0), (122.0, 20.0),
     (127.0, 8.0), (127.0, -10.0), (105.0, -9.0), (90.0, -11.0), (70.0, 5.0)]
)  # fmt: skip
"""Asian rice around 1 CE: the Indus and Swat (Barikot), India and Sri Lanka (Kantharodai,
about 300 BCE), China north to the Liao, Korea, Japan to northern Tohoku (Sunazawa,
Tareyanagi), mainland and island South-East Asia (Luzon about 3000 BP, Sulawesi about
3500 BP; Deng et al. 2020); not Hokkaido, the Ryukyus, New Guinea, Bactria, Sogdiana or
the Tarim (the oldest secure Central Asian rice is Khalchayan, 230-416 CE; Spengler et al.
2021, Fig. 1, 3; Fuller 2011). Contested: Java and Timor (weak evidence; the climate rule
decides), Achaemenid-Parthian rice at Susa and in Babylonia (texts; an elite minor crop,
left out)."""

AFRICAN_RICE: Final = shapely.Polygon(
    [(-8.0, 12.0), (-6.0, 15.0), (-3.0, 17.0), (0.0, 16.5), (-1.0, 14.0), (-4.0, 12.5),
     (-7.0, 11.0)]
)  # fmt: skip
"""African rice (O. glaberrima): the inner Niger delta, where it was domesticated and
grown at Dia and Jenne-jeno in the 1st millennium BCE (Cubry et al. 2018; Champion &
Fuller 2018). Contested and left out: Senegambia and the Guinea uplands (a secondary
centre, Linares 2002, but no rice there before the 1st millennium CE)."""

AMERICAN_FARMING: Final = shapely.Polygon(
    [(-118.0, 30.0), (-113.0, 38.0), (-105.0, 38.5), (-104.0, 37.0), (-104.0, 31.0),
     (-106.0, 29.0), (-103.0, 26.0), (-100.0, 24.0), (-98.0, 23.0), (-97.0, 21.0),
     (-87.0, 21.0), (-85.0, 22.5), (-80.0, 23.5), (-75.0, 21.0), (-73.0, 20.5), (-68.0, 19.5),
     (-60.0, 18.0), (-30.0, -3.0), (-38.0, -24.0), (-54.0, -34.0), (-58.0, -34.0),
     (-61.0, -32.0), (-66.0, -32.0), (-69.0, -35.0), (-72.0, -34.0), (-76.0, -20.0),
     (-84.0, -4.0), (-84.0, 6.0), (-92.0, 12.0), (-106.0, 18.0)]
)  # fmt: skip
"""Maize, beans and squash, manioc and sweet potato around 1 CE: the American South-West
(maize from about 4100 cal BP, Merrill et al. 2009; the Fremont of the Sevier valley from
about 100 BCE, so not north of about 39°N), southern New Mexico and north-western
Chihuahua, Mesoamerica, the Caribbean, South America (maize widespread in the lowlands by
about 4000 BP, Kistler et al. 2018; Uruguay, Los Ajos, Iriarte et al. 2004; Piperno 2011)
to central Chile and Mendoza (low-level maize from about 2000 BP). Not the Llano Estacado,
Texas, Coahuila, Florida, the Bahamas, the Pampas or Araucanía (maize there from about
1000 BP; Planella et al. 2015). Not eastern North America: maize there before about 900 CE
is no longer accepted (Simon 2017; Emerson et al. 2020; Hart & Lovis 2013); its native
seed crops (Smith & Yarnell 2009) are not in the model's crops (``docs/global.md`` §6 G4,
問い 5). Contested: Cuba and Hispaniola (Archaic-age low-level cultivation;
Pagán-Jiménez et al. 2015; full farming from about 600 CE), the Paraná delta and the
Atlantic coast of Brazil (foragers at 1 CE; kept, marginal)."""

SOUTH_AMERICA_WEST: Final = shapely.Polygon(
    [(-84.0, 12.0), (-62.0, 12.0), (-62.0, -25.0), (-66.0, -45.0), (-76.0, -45.0), (-84.0, -5.0)]
)
"""Potatoes and quinoa: the Andes and the Pacific side (the climate rules keep them in the
highlands). The potato was domesticated in southern Peru (Spooner et al. 2005); its spread
to the northern Andes by 1 CE is plausible but little attested, and Chiloé's potatoes are
first recorded in 1557 (the elevation and warmth rules leave the lowlands out anyway)."""

ANDEAN_HERDS: Final = SOUTH_AMERICA_WEST.intersection(shapely.box(-90.0, -46.0, -55.0, -2.0))
"""Llamas and alpacas around 1 CE: the Andes south of about 2°S (southern highland Ecuador
in the Formative, Pirincay, Miller & Gill 1990; Wheeler 1995); no reliable pre-Inca herds
in northern Ecuador or Colombia. Contested: the chilihueque of south-central Chile (known at
contact, undated; kept)."""

TROPICAL_PLANTERS: Final = shapely.union_all(
    [
        BANTU_FRONT,
        shapely.box(60.0, -11.0, 180.0, 35.0).difference(shapely.box(112.0, -45.0, 156.0, -10.5)),
        shapely.box(-180.0, -25.0, -169.0, 0.0),  # Samoa, Tonga
        AMERICAN_FARMING,
    ]
)
"""Yams, taro, bananas, manioc and sweet potato (the climate rules keep them tropical)."""

_QANAT_EAST = shapely.Polygon(
    [(28.0, 24.0), (28.0, 31.5), (35.0, 33.5), (36.0, 37.5), (45.0, 40.0), (48.0, 39.0),
     (54.0, 38.0), (58.0, 39.0), (62.0, 38.0), (67.0, 37.0), (71.0, 36.0), (72.0, 30.0),
     (67.0, 24.0), (60.0, 21.0), (57.0, 16.5), (52.0, 15.5), (44.0, 12.5), (42.0, 16.0),
     (38.0, 23.0), (33.0, 26.0)]
)  # fmt: skip
FEZZAN: Final = shapely.box(10.0, 24.5, 15.5, 28.0)
"""The foggaras of the Garamantes: Wadi al-Ajal (most), Wadi ash-Shati, Murzuq, Ghat; in use
from about 400 BCE (radiocarbon on the channels) to about 700 CE (Wilson 2006; Wilson,
Mattingly & Sterry 2020)."""

QANAT_LANDS: Final = shapely.union_all([_QANAT_EAST, FEZZAN])
"""Where the qanat (kārīz, falaj) was known by about 1 CE: Iran (Hyrcania, Polybius
10.28) and Afghanistan, the Kopet Dag's foot, Mesopotamia's margins, the Levant (Roman;
Lightfoot 1996), Arabia (south-eastern aflaj from the Iron Age II, Magee 2005; the
northern oases by about the turn of the era, Lightfoot 2000), Egypt's western oases
(Ayn Manawir in Kharga, 5th century BCE), the Fezzan. Not the Maghreb (Touat, Nefzaoua,
the khettaras are later), Spain, Cyprus, the Punjab, Sogdiana, Ferghana or Khwarazm
(canals), the Caucasus (medieval), Turpan (the oldest karez 790 CE or later). Contested:
Yemen (Sabaean irrigation was by floods; kept, soft) and the Kopet Dag (dates
unestablished)."""

AFRICA_TSETSE: Final = shapely.Polygon(
    [(-20.0, 18.0), (40.0, 18.0), (52.0, 12.0), (52.0, -36.0), (10.0, -36.0), (-20.0, 5.0)]
)
"""Africa south of the Sahara, where tsetse flies live (the climate rule decides where
in it)."""

_SOFT: Final = "soft edge (crop_ranges.SOFT_EDGE)"
_ZHW: Final = "Zohary, Hopf & Weiss 2012 (Domestication of Plants in the Old World, 4th ed.)"
_AFRICA: Final = (
    "Seidensticker et al. 2021 (Sci. Adv. 7:eabd8352)",
    "Russell, Silva & Steele 2014 (PLoS ONE 9:e87854)",
    "Lander & Russell 2018 (PLoS ONE 13:e0198941)",
)
_HERDERS: Final = (
    "Sadr 2015 (PLoS ONE 10:e0134215)",
    "Robbins et al. 2005 (Curr. Anthropol. 46:671)",
    "Grillo et al. 2018 (J. Field Archaeol. 43:102)",
)
_CHECKED: Final = "checked against the sources 2026-12-17 (coarse at the 100 km scale)"

CROPS_1CE: Final = CropPresence(
    (
        _range("winter_cereals", shapely.union_all([
            shapely.box(-30.0, 18.0, 60.0, 82.0),
            shapely.Polygon([(60.0, 5.0), (60.0, 82.0), (150.0, 82.0), (150.0, 30.0),
                             (129.0, 30.0), (120.0, 25.0), (110.0, 21.0), (97.0, 22.0),
                             (97.0, 5.0)]).difference(HOKKAIDO),
            shapely.Polygon([(31.0, 18.0), (32.0, 8.0), (36.0, 3.0), (43.0, 3.0), (45.0, 11.0),
                             (44.0, 18.0)]),
        ]), _ZHW, "Liu et al. 2017 (PLoS ONE 12:e0187405)", "Leipe et al. 2017 (PLoS ONE "
            "12:e0174397)", checked=_CHECKED,
            note="Afro-Eurasia north of the Sahara with the Ethiopian highlands (south of "
            "8°N contested); China (Yunnan included), Korea, Japan south of Hokkaido; not "
            "South-East Asia, the Ryukyus, Hokkaido or beyond 150°E; the winter-rain "
            "climate decides where in it; " + _SOFT),
        _range("rice", shapely.union_all([MONSOON_ASIA, AFRICAN_RICE]), _FULLER,
               "Spengler et al. 2021 (Rice 14:83)", "Deng et al. 2020 (Sci. Rep. 10:10984)",
               "Cubry et al. 2018 (Curr. Biol. 28:2274)", checked=_CHECKED,
               note="Asian rice (MONSOON_ASIA); African rice of the inner Niger delta; " + _SOFT),
        _range("millet", shapely.union_all([
            BANTU_FRONT, shapely.box(60.0, 5.0, 100.0, 75.0),
            shapely.box(100.0, 10.0, 150.0, 75.0).difference(shapely.union_all([HOKKAIDO, RYUKYU])),
            shapely.box(-30.0, 35.0, 60.0, 75.0),
        ]), "Filipović et al. 2020 (Sci. Rep. 10:13698)", _ZHW, *_AFRICA, checked=_CHECKED,
            note="Eurasian millets (Europe, India, China, Korea, Yayoi Japan, Primorye); "
            "sorghum and pearl millet; to the farmers' front in Africa; not island "
            "South-East Asia south of 10°N, the Ryukyus, Hokkaido or Sakhalin; " + _SOFT),
        _range("roots", TROPICAL_PLANTERS, _PIPERNO, *_AFRICA, checked=_CHECKED,
               note="to the farmers' fronts; the warmth rule keeps them tropical; " + _SOFT),
        _range("maize", AMERICAN_FARMING, _PIPERNO, "Merrill et al. 2009 (PNAS 106:21019)",
               "Kistler et al. 2018 (Science 362:1309)", "Simon 2017 (Am. Antiq. 82:140)",
               checked=_CHECKED, note=_SOFT),
        _range("potato", SOUTH_AMERICA_WEST, "Spooner et al. 2005 (PNAS 102:14694)",
               checked=_CHECKED, note=_SOFT),
        _range("date_palm", OLD_WORLD, "Zaid & de Wet 2002 (FAO PPP 156 Rev. 1, ch. IV)",
               checked=_CHECKED,
               note="the Old World; the dry-heat rule decides where in it; " + _SOFT),
        _range("qanat", QANAT_LANDS, "Lightfoot 1996 (J. Arid Environ. 33:321)",
               "Lightfoot 2000 (Geogr. J. 166:215)", "Magee 2005 (Iranica Antiqua 40:217)",
               "Wilson 2006 (in The Libyan Desert, pp. 205-216)",
               "Wilson, Mattingly & Sterry 2020 (Mobile Technologies in the Ancient Sahara, "
               "pp. 68-114)", checked=_CHECKED,
               note="the aridity rule decides where in it; " + _SOFT),
        _range("livestock", shapely.union_all([
            OLD_WORLD.difference(
                shapely.union_all([HERDERS_NORTH_ASIA, JAPAN, RYUKYU,
                                   shapely.Polygon([(-30.0, -6.0), *_FRONT_LINE, (60.0, -4.0),
                                                    (60.0, -40.0), (-30.0, -40.0)])])
            ),
            HERDERS_SOUTH, ANDEAN_HERDS,
        ]), *_HERDERS, "Prendergast et al. 2019 (Science 365:eaaw6275)",
            "Gifford-Gonzalez 2000 (Afr. Archaeol. Rev. 17:95)", "Wheeler 1995 (Biol. J. Linn. "
            "Soc. 54:271)", checked=_CHECKED,
            note="the Old World but Japan, the Ryukyus, the taiga, Africa beyond the herders' "
            "front; the herders of south-western Africa; Andean camelids south of 2°S; the "
            "tsetse and tropical-forest rules decide where in it; " + _SOFT),
        _range("camelids", ANDEAN_HERDS, "Wheeler 1995 (Biol. J. Linn. Soc. 54:271)",
               "Miller & Gill 1990 (J. Field Archaeol. 17:49)",
               "Flannery, Marcus & Reynolds 1989 (The Flocks of the Wamani)", checked=_CHECKED,
               note="the Andean herds; the elevation rule keeps them in the highlands; "
               + _SOFT),
        _range("tsetse", AFRICA_TSETSE,
               "Ford 1971 (The Role of the Trypanosomiases in African Ecology)",
               "Pollock 1982 (FAO Training Manual for Tsetse Control Personnel, vol. 2)",
               checked=_CHECKED,
               note="the continent of the fly; the climate rule decides where in it"),
        CROPS_1CE_BOXES.of("inhabited")[0],
    )
)  # fmt: skip
"""The crop presence around 1 CE (module docstring): the diffusion limits."""

CROP_NAMES: Final = CROPS_1CE.crops
SOFT_EDGE: Final = 300_000.0
"""Width (m) over which a range's edge goes from 0 to 1 on the mesh (the spread of a
crop is a gradient of decades, not a line). ``inhabited`` stays hard (islands)."""
HARD: Final = frozenset({"inhabited"})


def soften(mesh: Mesh, inside: NDArray[np.bool_], width: float) -> NDArray[np.float64]:
    """The 0/1 range ``inside`` averaged over the nodes within ``width`` (m, chord on the
    sphere) with the triangular weight ``1 - d / width``: 0.5 on the line, 0 and 1 about
    ``width`` out and in, smooth across several nodes (a distance to the nearest node on
    the other side would only move the step by a node)."""
    out = inside.astype(np.float64)
    if width <= 0 or inside.all() or not inside.any():
        return out
    pts = np.asarray(mesh.nodes, dtype=np.float64)
    pts = pts / np.linalg.norm(pts, axis=1, keepdims=True)
    r = width / mesh.radius
    tree = cKDTree(pts)
    pairs = tree.sparse_distance_matrix(tree, r, output_type="coo_matrix")
    w = 1.0 - pairs.data / r
    num = np.bincount(pairs.row, weights=w * out[pairs.col], minlength=len(pts))
    den = np.bincount(pairs.row, weights=w, minlength=len(pts))
    num[den <= 0] = out[den <= 0]  # no pair stored (cannot happen: each node pairs itself)
    den[den <= 0] = 1.0
    res: NDArray[np.float64] = np.clip(num / den, 0.0, 1.0)
    return res


def crop_layers(
    mesh: Mesh,
    presence: CropPresence = CROPS_1CE,
    *,
    period: Sequence[float] | None = None,
    crops: Sequence[str] | None = None,
    soft_edge: float = SOFT_EDGE,
) -> tuple[MeshFieldLayer, ...]:
    """The layers ``crop_availability[<crop>]`` of ``presence`` on a sphere mesh, each edge
    softened over ``soft_edge`` m (0: the 0/1 ranges; :data:`HARD` ranges stay 0/1)."""
    names = presence.crops if crops is None else tuple(crops)
    out = []
    for c in names:
        layer = crop_presence_layer(presence, c, mesh, period=period)
        if soft_edge <= 0 or c in HARD:
            out.append(layer)
            continue
        snaps = np.stack([soften(mesh, f.values > 0.5, soft_edge) for f in layer.snapshots])
        out.append(
            MeshFieldLayer(
                layer.name, mesh, layer.times, snaps, kind=SourceKind.HISTORICAL,
                source="crop_availability",
                detail=f"{c}: the range softened over {soft_edge / 1e3:g} km; {layer.provenance}",
                extrapolate="clamp", outside=0.0,
            )
        )  # fmt: skip
    return tuple(out)
