"""An immutable, named collection of layers: the world's fields for one run.

Derived layers (:class:`~eranshahr.layers.derived.DerivedLayer`) are bound to the set
they are in whenever a set is built, so they always read the set's own inputs (an
override of an input reaches them)."""

from __future__ import annotations

from collections.abc import Iterator, Mapping

from eranshahr.layers.base import Layer
from eranshahr.layers.derived import DerivedLayer
from eranshahr.layers.override import Override


class LayerSet(Mapping[str, Layer]):
    """Layers by name. Every change returns a new set, so a base set can be shared."""

    def __init__(self, layers: Mapping[str, Layer] | None = None) -> None:
        self._layers: dict[str, Layer] = dict(layers or {})
        for name, layer in self._layers.items():
            if name != layer.name:
                raise ValueError(f"layer {layer.name!r} registered under the name {name!r}")
        for name, layer in list(self._layers.items()):
            if isinstance(layer, DerivedLayer):
                self._layers[name] = layer.bind(self)

    @classmethod
    def of(cls, *layers: Layer) -> LayerSet:
        names = [layer.name for layer in layers]
        duplicates = {n for n in names if names.count(n) > 1}
        if duplicates:
            raise ValueError(f"duplicate layer names: {sorted(duplicates)}")
        return cls({layer.name: layer for layer in layers})

    def __getitem__(self, name: str) -> Layer:
        try:
            return self._layers[name]
        except KeyError:
            raise KeyError(f"no layer named {name!r}; have {sorted(self._layers)}") from None

    def __iter__(self) -> Iterator[str]:
        return iter(self._layers)

    def __len__(self) -> int:
        return len(self._layers)

    def with_layer(self, layer: Layer) -> LayerSet:
        """Add ``layer``, or replace the layer of the same name."""
        return LayerSet({**self._layers, layer.name: layer})

    def override(self, name: str, *overrides: Override) -> LayerSet:
        """Apply ``overrides`` in order on top of the layer ``name``."""
        layer = self[name]
        for ov in overrides:
            layer = layer.override(ov)
        return self.with_layer(layer)
