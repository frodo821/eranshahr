"""The global ETOPO 2022 15" tiles on the external drive (owner approval 2026-12-18:
about 5-9 GB; stop if the real size exceeds about 10 GB).

    uv run python scripts/ocean6_etopo_global.py --dry-run
    uv run python scripts/ocean6_etopo_global.py --download [--workers 2]
    uv run python scripts/ocean6_etopo_global.py --hashes

Layout (``docs/ocean-currents.md`` §5): ``data/raw/etopo/`` stays a real directory with
the tiles fetched so far (never moved or deleted). The full set of 288 tiles goes to
``/Volumes/Transcend/eranshahr-data/raw/etopo-15s-global/``, linked as
``data/raw/etopo-15s-global``; :class:`~eranshahr.data.sources.etopo.Etopo2022` looks
for a 15" tile in ``data/raw/etopo/`` first and then there. Cache keys do not depend on
where a tile is found.

``--dry-run`` sends one ``HEAD`` per tile (generic user agent) and writes the sizes to
``--manifest``; ``--download`` refuses to start if their sum exceeds ``--limit-gb``
(10) and then downloads (resumable, size-checked); ``--hashes`` adds every file's
SHA-256 to the manifest (and compares the tiles also present in ``data/raw/etopo/``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eranshahr.data import DataPaths  # noqa: E402
from eranshahr.data.source import USER_AGENT, RemoteFile, download  # noqa: E402
from eranshahr.data.sources.etopo import (  # noqa: E402
    ETOPO_GLOBAL_DIR,
    ETOPO_URL,
    Etopo2022,
    tiles_for,
)

DRIVE = Path("/Volumes/Transcend/eranshahr-data/raw") / ETOPO_GLOBAL_DIR


def _head(tile: str) -> dict[str, Any]:
    url = ETOPO_URL.format(tile=tile)
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": USER_AGENT})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                size = resp.headers.get("Content-Length")
                return {"tile": tile, "url": url, "status": resp.status, "size": int(size or -1)}
        except urllib.error.HTTPError as exc:
            return {"tile": tile, "url": url, "status": exc.code, "size": -1}
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            time.sleep(2 + 3 * attempt)
    return {"tile": tile, "url": url, "status": -1, "size": -1}


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 22):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--download", action="store_true")
    mode.add_argument("--hashes", action="store_true")
    ap.add_argument("--manifest", default="data/cache/runs/ocean6-etopo/manifest.json")
    ap.add_argument("--limit-gb", type=float, default=10.0)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    manifest = Path(a.manifest)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    tiles = tiles_for((-180.0, -90.0, 180.0, 90.0))
    if a.dry_run:
        with ThreadPoolExecutor(4) as ex:
            rows = list(ex.map(_head, tiles))
        ok = [r for r in rows if r["status"] == 200 and r["size"] > 0]
        total = sum(r["size"] for r in ok)
        out = {
            "tiles": len(tiles),
            "found": len(ok),
            "missing": [r["tile"] for r in rows if r not in ok],
            "total_bytes": total,
            "files": rows,
            "checked": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        manifest.write_text(json.dumps(out, indent=1))
        print(f"{len(ok)}/{len(tiles)} tiles, {total / 1e9:.3f} GB; missing {out['missing']}")
        return
    info = json.loads(manifest.read_text())
    if a.download:
        if info["total_bytes"] > a.limit_gb * 1e9:
            raise SystemExit(f"{info['total_bytes'] / 1e9:.2f} GB exceeds {a.limit_gb} GB: stop")
        if not DRIVE.parent.is_dir():
            raise SystemExit(f"{DRIVE.parent} not found: is the external drive mounted?")
        DRIVE.mkdir(exist_ok=True)
        link = DataPaths.default().raw / ETOPO_GLOBAL_DIR
        if not link.exists():
            link.symlink_to(DRIVE)
        src = Etopo2022()
        files = [
            RemoteFile(r["url"], src.filename(r["tile"]), r["size"])
            for r in info["files"]
            if r["status"] == 200 and r["size"] > 0
        ]
        t0 = time.time()

        def one(f: RemoteFile) -> str:
            for attempt in range(5):
                try:
                    download(f, DRIVE / f.filename, timeout=120)
                    return f.filename
                except OSError as exc:
                    print(f"retry {f.filename}: {exc}", flush=True)
                    time.sleep(5 + 10 * attempt)
            raise SystemExit(f"giving up on {f.filename}")

        with ThreadPoolExecutor(a.workers) as ex:
            for k, name in enumerate(ex.map(one, files), 1):
                if k % 20 == 0 or k == len(files):
                    print(f"{k}/{len(files)} {name} {time.time() - t0:.0f}s", flush=True)
        return
    # hashes
    local = DataPaths.default().raw / "etopo"
    for r in info["files"]:
        if r["size"] <= 0:
            continue
        name = Etopo2022().filename(r["tile"])
        p = DRIVE / name
        r["bytes_on_disk"] = p.stat().st_size
        r["sha256"] = _sha(p)
        if (local / name).is_file():
            r["sha256_local_copy"] = _sha(local / name)
    info["hashed"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    info["total_bytes_on_disk"] = sum(r.get("bytes_on_disk", 0) for r in info["files"])
    manifest.write_text(json.dumps(info, indent=1))
    both = [r for r in info["files"] if "sha256_local_copy" in r]
    same = sum(r["sha256"] == r["sha256_local_copy"] for r in both)
    print(f"hashed; {same}/{len(both)} local copies identical; {info['total_bytes_on_disk']} bytes")


if __name__ == "__main__":
    main()
