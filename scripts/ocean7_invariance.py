"""Products do not depend on the month order or on what was cached (the global stage,
task 3): compares every product of ``--other`` with the same key in the main product
directory, array by array (the SHA-256 recorded in the sidecars and the arrays read
back).

    uv run python scripts/ocean7_invariance.py --other <dir> [--out data/cache/runs/ocean7-global]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from eranshahr.data import DataPaths  # noqa: E402
from eranshahr.data.cache import read_arrays  # noqa: E402
from eranshahr.ocean.globalfield import global_cache_dir  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--other", required=True)
    ap.add_argument("--out", default="data/cache/runs/ocean7-global")
    a = ap.parse_args()
    main_dir = global_cache_dir(DataPaths.default())
    rows: list[dict[str, Any]] = []
    for side in sorted(Path(a.other).glob("*.json")):
        meta = json.loads(side.read_text())
        ref = main_dir / side.name
        if not ref.is_file():
            rows.append({"product": side.stem, "in_main": False})
            continue
        mref = json.loads(ref.read_text())
        same_sha = meta["arrays"] == mref["arrays"]
        x = read_arrays(side.with_suffix(".npz"))
        y = read_arrays(ref.with_suffix(".npz"))
        same_arrays = set(x) == set(y) and all(
            np.array_equal(x[k], y[k], equal_nan=True) for k in x
        )
        rows.append(
            {"product": side.stem, "in_main": True, "same_sha": same_sha,
             "same_arrays": same_arrays, "spec": meta["spec"].get("kind")}
        )  # fmt: skip
    res = {
        "other": a.other,
        "compared": sum(r["in_main"] for r in rows),
        "all_identical": all(bool(r.get("same_sha")) and bool(r.get("same_arrays")) for r in rows),
        "rows": rows,
    }
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / f"invariance_{Path(a.other).name}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}))


if __name__ == "__main__":
    main()
