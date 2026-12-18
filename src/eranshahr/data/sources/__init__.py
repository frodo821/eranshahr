"""The built-in data sources (registered in the ``eranshahr.datasources`` plugin group).

====================  =====================================================================
name                  source
====================  =====================================================================
``beyer2020``         :class:`~.beyer.Beyer2020` (Beyer et al. 2020 Late Quaternary climate,
                      0.5°, 120 ka-now, 72 slices; CC BY 4.0 per DataCite)
``chelsa``            :class:`~.chelsa.ChelsaTrace21k` (CHELSA-TraCE21k v1.0: bio01, bio12,
                      bio18, bio19)
``cliopatria``        :class:`~.cliopatria.Cliopatria` (polity borders v0.2.2, CC BY 4.0)
``etopo``             :class:`~.etopo.Etopo2022` (ETOPO 2022 15" tiles; ``"60s"``: global file)
``hyde35``            :class:`~.hyde.Hyde35` (HYDE 3.5, base variant; manual download)
``hydrorivers``       :class:`~.hydrorivers.HydroRivers` (HydroRIVERS v1.0, ``eu`` region;
                      any of the 9 regions)
``glorys12``          :class:`~.glorys.Glorys12Climatology` (GLORYS12V1 monthly climatology of
                      currents, Copernicus Marine; CLI subsets; attribution)
``grwl``              :class:`~.grwl.Grwl` (GRWL v01.01 river widths)
``naturalearth``      :class:`~.naturalearth.NaturalEarth` (Natural Earth 10m coast, land,
                      lakes)
``pleiades``          :class:`~.pleiades.Pleiades` (Pleiades places dump, CC BY 3.0)
``reba2016``          :class:`~.reba.Reba2016` (Reba et al. 2016 city populations; NC-SA:
                      local use only, never redistribute)
``spratt2016``        :class:`~.spratt.SprattLisiecki2016` (Spratt & Lisiecki 2016 sea-level
                      stack, NOAA/WDS; licence not stated: local use until confirmed)
====================  =====================================================================

Every source reads a window across the antimeridian (a bbox with east up to 360, G2).
"""

from eranshahr.data.sources.beyer import Beyer2020
from eranshahr.data.sources.chelsa import ChelsaTrace21k
from eranshahr.data.sources.cliopatria import Cliopatria
from eranshahr.data.sources.etopo import Etopo2022
from eranshahr.data.sources.glorys import Glorys12Climatology
from eranshahr.data.sources.grwl import Grwl
from eranshahr.data.sources.hyde import Hyde35
from eranshahr.data.sources.hydrorivers import HydroRivers
from eranshahr.data.sources.naturalearth import NaturalEarth
from eranshahr.data.sources.pleiades import Pleiades
from eranshahr.data.sources.reba import Reba2016
from eranshahr.data.sources.spratt import SprattLisiecki2016

__all__ = [
    "Beyer2020",
    "ChelsaTrace21k",
    "Cliopatria",
    "Etopo2022",
    "Glorys12Climatology",
    "Grwl",
    "Hyde35",
    "HydroRivers",
    "NaturalEarth",
    "Pleiades",
    "Reba2016",
    "SprattLisiecki2016",
]
