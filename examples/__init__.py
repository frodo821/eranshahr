"""Extensions written *outside* the core, to prove the extension API (P2c).

``walls.py``, ``dams.py`` and ``canals.py`` add feature kinds and effects using only
eranshahr's public API (``FeatureLayer``, ``FeatureKind``, ``Effect``, ``Override``,
``region_mask``, ``RoutingGraph``, ``eranshahr.plugins``). Nothing in ``src/eranshahr`` may
import from here. Tests live in ``tests/examples`` and import ``examples.<module>`` (the
repository root is on pytest's ``pythonpath``); they register the effects and kinds with
``plugins.registered`` and drive them *by name* through core
(``apply_routing_effects(["roads", "walls"], ...)``, ``feature_kind("wall")``), which is
what proves that the core needs no change.
"""
