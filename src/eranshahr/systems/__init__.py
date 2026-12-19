"""The built-in MVP systems (plugins of the group ``eranshahr.systems``).

========================  ====================================================  =========
plugin name               class                                                 step (yr)
========================  ====================================================  =========
``production``            :class:`~.production.ProductionSystem`                1
``demography``            :class:`~.demography.DemographySystem`                1
``local_exchange``        :class:`~.movement.LocalExchange`                     1
``migration``             :class:`~.movement.Migration`                         1
``diffusion``             :class:`~.movement.Diffusion` (FEM alternative)       1
``trade``                 :class:`~.trade.TradeSystem`                          5
``polity``                :class:`~.polity.PolitySystem`                        1
``war``                   :class:`~.polity.WarSystem` (war hooks)               1
``borders``               :class:`~.borders.BorderSystem` (border state, P6)    1
``border_model``          :class:`~.border_model.BorderModel` (P6d)             1
``groups``                :class:`~.groups.GroupsSystem` (P7-5, observation)    1
``crop_knowledge``        :class:`~.agriculture.CropKnowledge` (P7-4)           1
========================  ====================================================  =========

The equations and defaults are in each module's docstring and ``docs/p4-engine.md``.
"""

from eranshahr.systems.agriculture import CropKnowledge, CropKnowledgeParams
from eranshahr.systems.border_model import ONSET_TERMS, BorderModel, BorderModelParams
from eranshahr.systems.borders import BorderParams, BorderSystem, HistoricalBorders
from eranshahr.systems.cropland import CroplandParams
from eranshahr.systems.demography import DemographyParams, DemographySystem, MortalityShock
from eranshahr.systems.groups import GroupsParams, GroupsSystem
from eranshahr.systems.movement import (
    Diffusion,
    DiffusionParams,
    LocalExchange,
    LocalExchangeParams,
    Migration,
    MigrationParams,
)
from eranshahr.systems.polity import PolityParams, PolitySystem, WarParams, WarSystem
from eranshahr.systems.production import ProductionParams, ProductionSystem
from eranshahr.systems.trade import TradeParams, TradeSystem

__all__ = [
    "ONSET_TERMS",
    "BorderModel",
    "BorderModelParams",
    "BorderParams",
    "BorderSystem",
    "CropKnowledge",
    "CropKnowledgeParams",
    "CroplandParams",
    "DemographyParams",
    "DemographySystem",
    "Diffusion",
    "DiffusionParams",
    "GroupsParams",
    "GroupsSystem",
    "HistoricalBorders",
    "LocalExchange",
    "LocalExchangeParams",
    "Migration",
    "MigrationParams",
    "MortalityShock",
    "PolityParams",
    "PolitySystem",
    "ProductionParams",
    "ProductionSystem",
    "TradeParams",
    "TradeSystem",
    "WarParams",
    "WarSystem",
]
