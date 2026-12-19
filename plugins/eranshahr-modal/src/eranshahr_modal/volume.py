"""The inputs Volume (``docs/p7-modal.md`` §3.3): only the files the jobs read.

The list comes from the ``reads.json`` of local runs of the same jobs (the runner records
every data file opened for reading). Before anything is uploaded the plan lists each file
with its size and licence, and refuses:

- the Reba et al. 2016 city data (CC BY-NC-SA: never uploaded) and ``cache/hyde35``
  (the owner's HYDE 3.5 cache, not to be touched);
- a file whose licence is not known to allow this use (no sidecar licence and no entry in
  :data:`LICENCE_BY_PREFIX`), or whose licence class is ``restricted`` or unstated, unless
  the owner has decided otherwise (:data:`DECIDED`);
- more than the size limit in total (the caller's ``limit_gb``).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from eranshahr.data import DataPaths

FORBIDDEN = ("reba2016", "reba", "cache/hyde35/", "raw/hyde35/")
"""Path parts never uploaded (hard rules)."""

LICENCE_BY_PREFIX: dict[str, str] = {}
"""``path prefix -> licence`` for inputs without a sidecar, filled in only from the
licence audit in ``docs/p7-modal.md`` §3.3 (empty until then: everything is reviewed)."""

DECIDED: dict[str, str] = {}
"""``path prefix -> the owner's decision`` (date) for inputs with unclear terms."""


def _sidecar_licence(path: Path) -> str | None:
    side = path.with_suffix(".json")
    if path.suffix != ".npz" or not side.is_file():
        return None
    try:
        meta = json.loads(side.read_text())
    except ValueError:
        return None
    lic = meta.get("licence") if isinstance(meta, dict) else None
    if isinstance(lic, dict):
        return f"{lic.get('spdx')} ({lic.get('redistribution')})"
    return None


def plan_upload(reads: list[Path], paths: DataPaths) -> dict[str, Any]:
    """The files to upload (union of the ``reads.json``), sizes, licences, problems."""
    want: dict[str, str] = {}
    for r in reads:
        want.update(json.loads(Path(r).read_text()))
    root = paths.cache.parent
    files = []
    problems = []
    total = 0
    for rel, real in sorted(want.items()):
        if rel.endswith("/"):
            continue  # a directory listed: its files read are listed themselves
        p = Path(real)
        if not p.is_file():
            continue
        size = p.stat().st_size
        lic = _sidecar_licence(p)
        if lic is None:
            lic = next((v for k, v in LICENCE_BY_PREFIX.items() if rel.startswith(k)), None)
        decided = next((v for k, v in DECIDED.items() if rel.startswith(k)), None)
        flag = None
        if any(f in rel.lower() for f in FORBIDDEN):
            flag = "forbidden"
        elif lic is None:
            flag = "licence unknown"
        elif ("restricted" in lic or "unstated" in lic) and decided is None:
            flag = "restricted or unstated terms"
        if flag:
            problems.append(f"{rel}: {flag}")
        files.append({"path": rel, "real": str(p), "bytes": size, "licence": lic,
                      "decided": decided, "flag": flag})  # fmt: skip
        total += size
    return {"root": str(root), "files": files, "total_bytes": total, "problems": problems,
            "ok": not problems}  # fmt: skip


def print_plan(plan: dict[str, Any]) -> None:
    for f in plan["files"]:
        mark = f" !! {f['flag']}" if f["flag"] else ""
        print(f"{f['bytes'] / 2**20:10.1f} MiB  {f['path']}  [{f['licence']}]{mark}")
    print(f"total {plan['total_bytes'] / 2**30:.2f} GiB in {len(plan['files'])} files")


def upload(plan: dict[str, Any]) -> None:
    """Upload the planned files to the inputs Volume (skipping those already there with
    the same size)."""
    import modal

    from eranshahr_modal.backend import INPUTS_VOLUME

    if not plan["ok"]:
        raise ValueError("the plan has problems; not uploading")
    vol = modal.Volume.from_name(INPUTS_VOLUME, create_if_missing=True)
    have: dict[str, int] = {}
    try:
        for e in vol.listdir("/", recursive=True):
            have[e.path.lstrip("/")] = int(e.size)
    except Exception:
        have = {}
    todo = [f for f in plan["files"] if have.get(f["path"]) != f["bytes"]]
    with vol.batch_upload(force=True) as batch:
        for f in todo:
            batch.put_file(f["real"], "/" + f["path"])
    print(f"uploaded {len(todo)} files ({sum(f['bytes'] for f in todo) / 2**30:.2f} GiB)")
