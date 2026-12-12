"""Deterministic, independently keyed random streams.

Each consumer (a system, an uncertain parameter, ...) asks for its own stream by key.
A stream depends only on the run seed and its key, so adding, removing or reordering
consumers never shifts the random numbers another consumer sees.
"""

from __future__ import annotations

import hashlib

import numpy as np


class RngStreams:
    """Factory of reproducible generators derived from one run seed."""

    def __init__(self, seed: int) -> None:
        if seed < 0:
            raise ValueError(f"seed must be non-negative, got {seed}")
        self.seed = seed

    def stream(self, *key: str) -> np.random.Generator:
        """A fresh generator for ``key``; the same seed and key always give the same sequence.

        Every call returns a new generator at its initial state, so a consumer should
        hold on to the generator it got rather than call this repeatedly.
        """
        if not key:
            raise ValueError("a stream key needs at least one part")
        digest = hashlib.blake2b("\x1f".join(key).encode(), digest_size=16).digest()
        spawn_key = tuple(int(w) for w in np.frombuffer(digest, dtype="<u4"))
        seq = np.random.SeedSequence(entropy=self.seed, spawn_key=spawn_key)
        return np.random.Generator(np.random.PCG64(seq))
