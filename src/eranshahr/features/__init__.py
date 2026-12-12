"""Spline feature layers (partition, areas, network), their IDs, histories and effects.

Only the foundational types are re-exported here; import layer kinds from their modules
(``partition``, ``area``, ``network``, ``river``, ``cut``, ``topology``).
"""

from eranshahr.features.base import (
    Change,
    Effect,
    EffectContext,
    EffectOrder,
    EffectOrderError,
    FeatureHistory,
    FeatureKind,
    FeatureLayer,
    FeatureRegion,
    OrderEdge,
    PolygonRegion,
    Properties,
    Region,
    diff_layers,
    effect_order_graph,
    feature_kind,
    load_effects,
    order_effects,
    region_mask,
)
from eranshahr.features.ids import FeatureId, derived_id, feature_id, geometry_salt
from eranshahr.features.spline import CatmullRom, Curve, HermiteCurve, Polyline

__all__ = [
    "CatmullRom",
    "Change",
    "Curve",
    "Effect",
    "EffectContext",
    "EffectOrder",
    "EffectOrderError",
    "FeatureHistory",
    "FeatureId",
    "FeatureKind",
    "FeatureLayer",
    "FeatureRegion",
    "HermiteCurve",
    "OrderEdge",
    "PolygonRegion",
    "Polyline",
    "Properties",
    "Region",
    "derived_id",
    "diff_layers",
    "effect_order_graph",
    "feature_id",
    "feature_kind",
    "geometry_salt",
    "load_effects",
    "order_effects",
    "region_mask",
]
