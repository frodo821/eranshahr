"""Several drift settings in one pass (``build_drift_tables``, docs/p7-seafaring.md §16.5
item 4): each setting's table equals the one-setting builder's; batching in spatial order
changes nothing without noise; one noise realization per month and batch."""

from __future__ import annotations

import numpy as np

from eranshahr.ocean.drift import DAY, DriftParams, MaskGrid
from eranshahr.sealevel.drift_arcs import build_drift_table, build_drift_tables

R = 6_371_008.8


def world() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, MaskGrid]:
    # islands on a 0.05° mask, nodes at their centres
    d = 0.05
    water = np.ones((200, 300), dtype=bool)
    centres = [(121.0, 21.0), (122.2, 21.5), (123.5, 22.0), (124.6, 23.2), (126.0, 24.5),
               (121.5, 24.0), (125.0, 21.0)]  # fmt: skip
    lon = 120.0 + (np.arange(300) + 0.5) * d
    lat = 20.0 + (np.arange(200) + 0.5) * d
    lo, la = np.meshgrid(lon, lat)
    for cx, cy in centres:
        water &= np.hypot(lo - cx, la - cy) > 0.25
    nodes = np.array(centres, dtype=np.float64)
    src, dst = [], []
    for i in range(len(centres)):
        for j in range(len(centres)):
            if i != j:
                src.append(i)
                dst.append(j)
    return (np.array(src), np.array(dst), nodes, np.arange(len(centres)),
            MaskGrid(water, 120.0, 20.0, d, periodic=False))  # fmt: skip


def current(month: int):  # type: ignore[no-untyped-def]
    def f(lon: np.ndarray, lat: np.ndarray, t: float) -> tuple[np.ndarray, np.ndarray]:
        return 0.3 * np.cos(np.radians(lat - 20) * 20 + month), np.full(lon.shape, 0.2)

    return f


def test_equals_the_one_setting_builder() -> None:
    src, dst, nodes, land, mask = world()
    settings = [
        (DriftParams(t_store_s=7 * DAY, radius_m=R), ("a",)),
        (DriftParams(t_store_s=7 * DAY, radius_m=R, diffusivity=2000.0), ("b",)),
        (DriftParams(t_store_s=7 * DAY, radius_m=R, paddle_speed=0.25, midpoint=True), ("c",)),
    ]
    for order in (None, 1.0):
        many = build_drift_tables(
            0, src, dst, nodes, land, mask, current, settings, n_particles=20, months=(1, 7),
            batch_tasks=5, order_deg=order,
        )  # fmt: skip
        for (prm, key), (tab, _st) in zip(settings, many, strict=True):
            one, _ = build_drift_table(
                0, src, dst, nodes, land, mask, current, prm, n_particles=20, months=(1, 7),
                key=key, batch_tasks=7,
            )  # fmt: skip
            for name in ("pair", "month", "node", "n2", "n4", "n7", "hours4"):
                assert np.array_equal(getattr(one, name), getattr(tab, name)), name
            assert len(tab.pair) > 0


def test_one_noise_per_month_and_batch_read_per_particle() -> None:
    src, dst, nodes, land, mask = world()
    calls: list[tuple[int, int]] = []
    seen: list[np.ndarray] = []

    def noise(month: int, batch: int):  # type: ignore[no-untyped-def]
        calls.append((month, batch))

        def f(
            lon: np.ndarray, lat: np.ndarray, t: float, k: np.ndarray
        ) -> tuple[np.ndarray, np.ndarray]:
            if t == 0.0:
                seen.append(k.copy())
            # each particle of a task its own drift: the particles spread
            return 0.02 * (k - 4.5), 0.01 * (k % 3)

        return f

    settings = [
        (DriftParams(t_store_s=7 * DAY, radius_m=R), ("a",)),
        (DriftParams(t_store_s=7 * DAY, radius_m=R, windage=0.0, paddle_speed=0.5), ("b",)),
    ]
    out = build_drift_tables(
        0, src, dst, nodes, land, mask, current, settings, n_particles=10, months=(3, 4),
        noise=noise, batch_tasks=10, order_deg=1.0,
    )  # fmt: skip
    nb = -(-len(src) // 10)
    assert calls == [(m, b) for m in (3, 4) for b in range(nb)]
    # the realization of a particle is its index within its task
    assert np.array_equal(seen[0], np.tile(np.arange(10), 10))
    assert len(out) == 2
    # without K, the particles of a task differ only by their realizations
    tab = out[0][0]
    assert np.any((tab.n7 > 0) & (tab.n7 < 10))


def test_chunks_do_not_change_the_tables() -> None:
    src, dst, nodes, land, mask = world()

    def noise(month: int, batch: int):  # type: ignore[no-untyped-def]
        def f(
            lon: np.ndarray, lat: np.ndarray, t: float, k: np.ndarray
        ) -> tuple[np.ndarray, np.ndarray]:
            return 0.02 * (k - 4.5) * np.cos(lat + batch), 0.01 * (k % 3) * np.sin(lon + t)

        return f

    settings = [
        (DriftParams(t_store_s=7 * DAY, radius_m=R, midpoint=True), ("a",)),
        (DriftParams(t_store_s=7 * DAY, radius_m=R, paddle_speed=0.25, midpoint=True), ("b",)),
    ]
    whole, chunked = (
        build_drift_tables(
            0,
            src,
            dst,
            nodes,
            land,
            mask,
            current,
            settings,
            n_particles=10,
            months=(2,),
            noise=noise,
            batch_tasks=20,
            chunk_tasks=ch,
            order_deg=1.0,
        )
        for ch in (None, 3)
    )
    for (a, _sa), (b, _sb) in zip(whole, chunked, strict=True):
        for name in ("pair", "month", "node", "n2", "n4", "n7", "hours4"):
            assert np.array_equal(getattr(a, name), getattr(b, name)), name
        assert len(a.pair) > 0
