"""A data-free smoke job for the executor backends (``docs/p7-modal.md`` §4.3): it reads
nothing from the data directory, so it can run on any backend without uploading inputs.

    uv run python scripts/modal_smoke.py <out> [--years 400] [--nx 120] [--ny 80] [--seed 0]

The kernels are of the kinds the model uses: keyed random streams, ``exp`` and ``log1p``
of a field, a sparse implicit diffusion step (a factorised graph Laplacian on a
triangulated rectangle) and **thresholds** (a node "settles" once its density passes a
value drawn per node, and settled nodes grow faster). A last-bit difference in the
floating point can flip a threshold, as in the model. Writes ``runs/<out>/trace.npz``
(the total every year, the settled count) and ``final.npz`` (the last field and the
settled years).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from eranshahr.core.rng import RngStreams
from eranshahr.data import DataPaths
from eranshahr.mesh.spec import rectangle_mesh


def laplacian(tri: np.ndarray, n: int) -> sp.csr_matrix:
    """The graph Laplacian of the triangle edges (unit weights)."""
    e = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    e = np.unique(np.sort(e, axis=1), axis=0)
    w = np.ones(len(e))
    a = sp.coo_matrix((w, (e[:, 0], e[:, 1])), shape=(n, n))
    a = (a + a.T).tocsr()
    return (sp.diags(np.asarray(a.sum(axis=1)).ravel()) - a).tocsr()


def run(out: Path, years: int, nx: int, ny: int, seed: int) -> dict[str, float]:
    mesh = rectangle_mesh((0.0, 0.0, 1000.0 * nx, 1000.0 * ny), nx, ny)
    n = mesh.n_nodes
    x, y = mesh.nodes[:, 0] / (1000.0 * nx), mesh.nodes[:, 1] / (1000.0 * ny)
    streams = RngStreams(seed)
    rain = 0.5 + 0.5 * np.sin(6.0 * x) * np.cos(4.0 * y) + 0.1 * streams.stream("rain").random(n)
    threshold = 40.0 + 20.0 * streams.stream("threshold").random(n)
    solve = spla.factorized(
        (sp.identity(n, format="csc") + 0.2 * laplacian(mesh.triangles, n)).tocsc()
    )
    pop = np.where(x < 0.1, 10.0, 0.1)
    settled = np.full(n, -1, dtype=np.int64)
    totals, counts = [], []
    for year in range(years):
        z = streams.stream("noise", str(year)).standard_normal(n)
        rate = 0.01 * np.log1p(rain) + 0.02 * (settled >= 0) + 0.005 * z
        pop = pop * np.exp(rate) / (1.0 + pop / 200.0 * np.expm1(rate).clip(0.0))
        pop = solve(pop)
        new = (settled < 0) & (pop > threshold)
        settled[new] = year
        totals.append(float(pop.sum()))
        counts.append(int((settled >= 0).sum()))
    out.mkdir(parents=True)
    np.savez(out / "trace.npz", total=np.array(totals), settled=np.array(counts))
    np.savez(out / "final.npz", population=pop, settled=settled)
    return {"nodes": n, "years": years, "total": totals[-1], "settled": counts[-1]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out")
    ap.add_argument("--years", type=int, default=400)
    ap.add_argument("--nx", type=int, default=120)
    ap.add_argument("--ny", type=int, default=80)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = DataPaths.default().cache_dir("runs", args.out)
    if out.exists():
        raise SystemExit(f"{out} exists (new results go to a new directory)")
    t = time.perf_counter()
    res = run(out, args.years, args.nx, args.ny, args.seed)
    res["seconds"] = time.perf_counter() - t
    (out / "summary.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
