"""Where crops and livestock were known around 1 CE (G4, ``docs/global.md`` §4.2).

The ranges are **input facts** (provenance ``HISTORICAL``, overridable like any layer;
:mod:`eranshahr.data.crops` gives the form): coarse lon/lat boxes drawn from syntheses of
the domestication and spread of crops, not fitted to any region's numbers. Climate decides
*how well* a crop grows (the potentials of :mod:`eranshahr.systems.livelihoods_world`);
these ranges only say *whether it was there*: around 1 CE the Old World has no maize,
potato or cassava, the New World no wheat, rice or cattle.

The boxes are placeholders at the scale of the 100 km mesh (【仮置】): each names its
sources (``docs/references.md``); where the spread by 1 CE is uncertain the box says
so. :data:`CROPS_1CE` holds them; :func:`crop_layers` makes the layers
``crop_availability[<crop>]`` on a mesh.

Crops (the names the global livelihoods read): ``winter_cereals`` (wheat, barley),
``rice`` (Asian rice; African rice in the inner Niger delta), ``millet`` (foxtail and
broomcorn millet, sorghum, pearl and finger millet), ``roots`` (yams, taro, bananas,
manioc and sweet potato), ``maize``, ``potato`` (with quinoa), ``date_palm``, ``qanat``
(the technique), ``inhabited`` (where people lived at all) and ``livestock`` (cattle,
sheep, goats, horses, camels, pigs, water buffalo; in the Andes the camelids).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

import shapely

from eranshahr.data.crops import CropPresence, CropRange, crop_presence_layer
from eranshahr.mesh.fields import MeshFieldLayer
from eranshahr.mesh.spec import Mesh

__all__ = ["CROPS_1CE", "CROP_NAMES", "crop_layers"]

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


def _range(crop: str, region: object, *sources: str, note: str = "") -> CropRange:
    text = "; ".join((*sources, _PLACEHOLDER)) + (f"; {note}" if note else "")
    return CropRange(crop, region, source=text)


CROPS_1CE: Final = CropPresence(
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
"""The crop presence around 1 CE (module docstring)."""

CROP_NAMES: Final = CROPS_1CE.crops


def crop_layers(
    mesh: Mesh,
    presence: CropPresence = CROPS_1CE,
    *,
    period: Sequence[float] | None = None,
    crops: Sequence[str] | None = None,
) -> tuple[MeshFieldLayer, ...]:
    """The layers ``crop_availability[<crop>]`` of ``presence`` on a sphere mesh."""
    names = presence.crops if crops is None else tuple(crops)
    return tuple(crop_presence_layer(presence, c, mesh, period=period) for c in names)
