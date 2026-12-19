"""ERA5 monthly-mean 10 m winds for the drift tracker (``docs/p7-seafaring.md`` §10.4).

    uv run python scripts/era5_winds.py check          # is the CDS API key there? the size
    uv run --with cdsapi python scripts/era5_winds.py download   # 24 yearly files
    uv run python scripts/era5_winds.py climatology    # 12-month means -> data/cache/p7-sea

The API key is the owner's ``~/.cdsapirc`` (created by the owner on the CDS website);
this script only checks that the file exists and never reads, prints or stores it
(``cdsapi`` reads it itself). Raw files go to ``data/raw/era5`` (a symlink to
``/Volumes/Transcend/eranshahr-data/raw/era5`` when the drive is mounted).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from eranshahr.data import DataPaths  # noqa: E402
from eranshahr.data.cache import cache_key, write_arrays  # noqa: E402
from eranshahr.data.sources.era5 import (  # noqa: E402
    ERA5_DATASET,
    ERA5_LICENCE,
    ERA5_YEARS,
    request,
    size_estimate,
    wind_climatology,
    year_file,
)

EXTERNAL = Path("/Volumes/Transcend/eranshahr-data/raw/era5")
STOP_BYTES = 5e9
"""Stop and report before downloading more than this (repository rule)."""


def raw_dir(paths: DataPaths) -> Path:
    d = paths.raw_dir("era5")
    if not d.exists() and not d.is_symlink():
        if EXTERNAL.parent.is_dir():
            EXTERNAL.mkdir(parents=True, exist_ok=True)
            d.symlink_to(EXTERNAL)
        else:
            d.mkdir(parents=True)
    if not d.resolve().is_dir():
        raise FileNotFoundError(f"{d} -> {d.resolve()}: is the external drive mounted?")
    return d


def key_present() -> bool:
    """Whether the CDS API configuration exists (not read)."""
    return (Path.home() / ".cdsapirc").is_file()


def cmd_check() -> None:
    est = size_estimate()
    print(
        json.dumps(
            {
                "cdsapirc_present": key_present(),
                "dataset": ERA5_DATASET,
                "years": [ERA5_YEARS[0], ERA5_YEARS[-1]],
                "float32_upper_estimate_gb": est["float32_bytes"] / 1e9,
                "fields": est["fields"],
                "attribution": ERA5_LICENCE.attribution,
            },
            indent=1,
        )
    )


def cmd_download(paths: DataPaths) -> None:
    if not key_present():
        raise SystemExit(
            "no ~/.cdsapirc: the owner creates the CDS API key (https://cds.climate.copernicus.eu,"
            " profile page) and accepts the dataset's licence on its download page"
        )
    if size_estimate()["float32_bytes"] > STOP_BYTES:
        raise SystemExit("the estimate exceeds the 5 GB stop line: report first")
    import cdsapi  # type: ignore[import-not-found]

    d = raw_dir(paths)
    client = cdsapi.Client(quiet=True)
    for y in ERA5_YEARS:
        out = year_file(d, y)
        if out.is_file():
            continue
        t0 = time.perf_counter()
        tmp = out.with_suffix(".part")
        client.retrieve(ERA5_DATASET, request(y), str(tmp))
        tmp.rename(out)
        print(
            f"{y}: {out.stat().st_size / 1e6:.1f} MB, {time.perf_counter() - t0:.0f} s", flush=True
        )


def climatology_path(paths: DataPaths) -> Path:
    spec = {
        "kind": "era5-wind-climatology",
        "dataset": ERA5_DATASET,
        "years": [ERA5_YEARS[0], ERA5_YEARS[-1]],
        "files": sorted(
            f"{p.name}:{p.stat().st_size}"
            for p in (year_file(raw_dir(paths), y) for y in ERA5_YEARS)
            if p.is_file()
        ),
    }
    d = paths.cache_dir("p7-sea")
    return d / f"era5-wind-clim-{cache_key(spec)}.npz"


def cmd_climatology(paths: DataPaths) -> None:
    clim = wind_climatology(raw_dir(paths))
    out = climatology_path(paths)
    write_arrays(out, dict(clim))
    speed = np.hypot(clim["u"], clim["v"])
    print(f"wrote {out}: mean |W| {float(np.nanmean(speed)):.2f} m/s")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", choices=("check", "download", "climatology"))
    args = ap.parse_args()
    paths = DataPaths.default()
    if args.cmd == "check":
        cmd_check()
    elif args.cmd == "download":
        cmd_download(paths)
    else:
        cmd_climatology(paths)


if __name__ == "__main__":
    main()
