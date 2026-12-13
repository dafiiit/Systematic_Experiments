"""What has been learned about a dataset, with evidence.

One file per dataset (benchmark): ``.sx/knowledge/<dataset>.json``, a list of entries::

    {"id": "k-3", "title": "Partly labelled images help", "status": "established",
     "body": "markdown; run-0123 and sweep-0012 in the text become links",
     "refs": ["sweep-0012", "run-0193", "https://arxiv.org/abs/1711.06753"],
     "created": ..., "updated": ..., "author": "claude"}

Status: established | likely | hypothesis | refuted | open. Refs are run or sweep ids,
URLs, or free text (a paper citation). Agents add entries with ``sx knowledge add``.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

from .store import Store
from .sync import id_suffix

STATUSES = ("established", "likely", "hypothesis", "refuted", "open")
_REF = re.compile(r"\b((?:run|sweep)-\d{4,}(?:-[a-z0-9]{1,12})?)\b")


def _path(store: Store, dataset: str) -> Path:
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", dataset)
    return store.root / "knowledge" / f"{safe}.json"


def load(store: Store, dataset: str) -> list[dict]:
    p = _path(store, dataset)
    return json.loads(p.read_text()) if p.exists() else []


def _save(store: Store, dataset: str, entries: list[dict]) -> None:
    p = _path(store, dataset)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(entries, indent=1))
    tmp.replace(p)


def _clean(e: dict) -> dict:
    status = e.get("status") or "hypothesis"
    if status not in STATUSES:
        raise ValueError(f"status must be one of {STATUSES}")
    refs = [str(r).strip() for r in (e.get("refs") or []) if str(r).strip()]
    for r in _REF.findall(e.get("body") or "") + _REF.findall(e.get("title") or ""):
        if r not in refs:
            refs.append(r)
    return {"title": str(e.get("title") or "").strip() or "(untitled)", "body": e.get("body") or "", "status": status,
            "refs": refs, "tags": [str(t) for t in e.get("tags") or []], "author": e.get("author") or ""}


def add(store: Store, dataset: str, entry: dict) -> dict:
    entries = load(store, dataset)
    n = max([int(x["id"].split("-")[1]) if x.get("id", "").split("-")[1:2] and x["id"].split("-")[1].isdigit() else 0 for x in entries if x.get("id", "").startswith("k-")] + [0]) + 1
    now = time.time()
    e = {"id": f"k-{n}{id_suffix(store)}", **_clean(entry), "created": now, "updated": now}
    entries.append(e)
    _save(store, dataset, entries)
    return e


def update(store: Store, dataset: str, kid: str, entry: dict) -> dict:
    entries = load(store, dataset)
    for i, x in enumerate(entries):
        if x["id"] == kid:
            entries[i] = {**x, **_clean({**x, **entry}), "updated": time.time()}
            _save(store, dataset, entries)
            return entries[i]
    raise KeyError(kid)


def delete(store: Store, dataset: str, kid: str) -> None:
    entries = load(store, dataset)
    kept = [x for x in entries if x["id"] != kid]
    if len(kept) == len(entries):
        raise KeyError(kid)
    _save(store, dataset, kept)


def resolve_refs(store: Store, entries: list[dict]) -> dict:
    """Short facts about referenced runs and sweeps (status, best value), for the app."""
    out: dict[str, dict] = {}
    for e in entries:
        for r in e["refs"]:
            if r in out:
                continue
            if r.startswith("run-"):
                rows = store.query_runs("id=?", (r,))
                if rows:
                    x = rows[0]
                    out[r] = {"kind": "run", "status": x["status"], "best": x.get("best"), "name": x.get("name")}
            elif r.startswith("sweep-"):
                s = store.load_sweep(r)
                if s:
                    out[r] = {"kind": "sweep", "name": s.get("name"), "status": s.get("status")}
    return out
