"""The curated cities of the Sasanian scenario (c. 200-700 CE).

Positions come from Pleiades (place ids below, dump ``20261212``); ``lonlat`` is a
fallback with the same coordinates (rounded) for runs without the Pleiades extract.
Population estimates are **scenario assumptions** by size class
(:data:`eranshahr.data.cities.SIZE_CLASSES`: capital 300,000, major 40,000, regional
15,000, town 8,000), not measurements: order-of-magnitude figures in line with the
usual estimates for late-antique Near-Eastern cities (e.g. Ctesiphon/al-Madain a few
hundred thousand; provincial capitals some tens of thousands). Dates:

- Ctesiphon, Seleucia and Veh Ardashir (Coche) are one conurbation, al-Madain ("the
  cities"); one city at Ctesiphon (Pleiades 893976) stands for all three.
- Hatra: destroyed by Shapur I c. 240/241, then abandoned (``abandoned=241``).
- Dura-Europos: taken by Shapur I in 256 and abandoned (``abandoned=257``).
- Gundeshapur (Veh-Andiyok-Shapur): founded by Shapur I with deportees from Antioch,
  c. 260 (``founded=260``).
- Bishapur (Veh Shapur): founded by Shapur I, c. 266 (``founded=266``).
- Dara (Anastasioupolis): founded by Anastasius I in 505 (Procopius, *Buildings* II.1)
  (``founded=505``).
- Palmyra: sacked by Aurelian in 273; a garrison town afterwards (``regional``).
- al-Hira: the Lakhmid capital; no Pleiades settlement entry, coordinates from the
  archaeological site near Kufa (44.39 E, 31.98 N).
- Babylon is left out (a village by Sasanian times); Merv (62.19 E) is outside the
  study area.

Further towns can be added from Pleiades by rule (``eranshahr.data.cities.auto_cities``).
"""

from __future__ import annotations

from typing import Final

from eranshahr.data.cities import CitySpec

__all__ = ["CITIES"]

C = CitySpec

CITIES: Final[tuple[CitySpec, ...]] = (
    C("ctesiphon", "Ctesiphon (al-Madain)", 893976, "capital", lonlat=(44.581, 33.095)),
    C("gundeshapur", "Gundeshapur", 912873, "major", founded=260, lonlat=(48.518, 32.280)),
    C("istakhr", "Istakhr", 922662, "major", lonlat=(52.909, 29.981)),
    C("bishapur", "Bishapur", 922740, "regional", founded=266, lonlat=(51.571, 29.778)),
    C("ardashir_khurra", "Ardashir-Khurra (Gur)", 922617, "regional", lonlat=(52.533, 28.853)),
    C("ray", "Ray", 903104, "major", lonlat=(51.447, 35.594)),
    C("hamadan", "Hamadan (Ecbatana)", 903021, "major", lonlat=(48.516, 34.806)),
    C("susa", "Susa", 912936, "regional", lonlat=(48.254, 32.190)),
    C("shushtar", "Shushtar", 912941, "regional", lonlat=(48.850, 32.050)),
    C("hormizd_ardashir", "Hormizd-Ardashir (Ahwaz)", 912865, "regional", lonlat=(48.684, 31.317)),
    C("charax", "Spasinou Charax (Karkh Maysan)", 912872, "major", lonlat=(47.563, 30.809)),
    C("ubulla", "Apologos (al-Ubulla)", 912807, "regional", lonlat=(47.833, 30.522)),
    C("hira", "al-Hira", None, "regional", lonlat=(44.39, 31.98)),
    C("anbar", "Peroz-Shapur (Anbar)", 894043, "regional", lonlat=(43.716, 33.379)),
    C("kirkuk", "Karkha de Beth Seluk (Kirkuk)", 893941, "regional", lonlat=(44.396, 35.469)),
    C("arbela", "Arbela", 874341, "regional", lonlat=(44.009, 36.191)),
    C("mosul", "Mosul", 874609, "regional", lonlat=(43.137, 36.336)),
    C("hatra", "Hatra", 894004, "regional", abandoned=241, lonlat=(42.718, 35.588)),
    C("singara", "Singara", 874699, "town", lonlat=(41.862, 36.322)),
    C("nisibis", "Nisibis", 874623, "major", lonlat=(41.215, 37.068)),
    C("dara", "Dara", 874444, "town", founded=505, lonlat=(40.948, 37.180)),
    C("amida", "Amida", 874298, "major", lonlat=(40.233, 37.912)),
    C("martyropolis", "Martyropolis", 874573, "town", lonlat=(41.003, 38.143)),
    C("edessa", "Edessa", 658457, "major", lonlat=(38.787, 37.149)),
    C("carrhae", "Carrhae (Harran)", 658427, "regional", lonlat=(39.031, 36.864)),
    C("resaina", "Resaina", 874662, "town", lonlat=(40.050, 36.833)),
    C("callinicum", "Callinicum", 668318, "town", lonlat=(39.057, 35.950)),
    C("circesium", "Circesium", 893974, "town", lonlat=(40.430, 35.157)),
    C("dura", "Dura-Europos", 893990, "town", abandoned=257, lonlat=(40.730, 34.748)),
    C("palmyra", "Palmyra", 668331, "regional", lonlat=(38.265, 34.553)),
    C("artaxata", "Artaxata", 874361, "regional", lonlat=(44.575, 39.882)),
    C("ganzak", "Ganzak", 884148, "town", lonlat=(46.202, 37.012)),
    C("hulwan", "Hulwan", 903043, "town", lonlat=(45.856, 34.465)),
    C("kermanshah", "Kermanshahan", 903102, "town", lonlat=(47.069, 34.319)),
    C("kangavar", "Kangavar", 903054, "town", lonlat=(47.956, 34.503)),
    C("isfahan", "Aspadana (Isfahan)", 902990, "regional", lonlat=(51.679, 32.651)),
    C("qumis", "Qumis (Hecatompylos)", 942276, "town", lonlat=(54.038, 35.961)),
    C("nishapur", "Nishapur", 952092, "major", lonlat=(58.798, 36.202)),
    C("tus", "Tus", 952108, "town", lonlat=(59.540, 36.465)),
    C("zarang", "Zarang", 29755, "regional", lonlat=(61.626, 30.963)),
    C("sirjan", "Sirjan", 29756, "town", lonlat=(55.669, 29.437)),
    C("siraf", "Siraf", 29762, "town", lonlat=(52.337, 27.670)),
    C("rishahr", "Rishahr", 922711, "town", lonlat=(50.837, 28.912)),
)
"""The curated city list (see the module docstring)."""
