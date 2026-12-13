"""Experiment proposals written by a person (or an agent) and run from the app.

A proposal is: a base run, a few config changes, the reasoning, and the seeds to run::

    {"id": "p-2", "title": "Rotation ±25° at 300 epochs", "why": "markdown",
     "base": "run-0215", "changes": {"rot": 25, "epochs": 300}, "seeds": [0],
     "status": "proposed|queued|running|done|failed|stopped|rejected", "runs": [...], "author": "you"}

Stored per dataset in ``.sx/proposals/<dataset>.json``. Running one launches the
dataset's training command (``.sx/proposals/<dataset>.settings.json``: ``command``,
``cwd``) once per seed with the base run's config plus the changes, as a background
job the app can stop. Each run records the proposal as its "why this experiment".
"""

from __future__ import annotations

import os
import re
import sys
import time
from pathlib import Path
from typing import Any

from .config import apply_overrides
from .store import Store
from .store import read_json, write_json
from .sync import id_suffix

STATUSES = ("proposed", "queued", "running", "done", "failed", "stopped", "rejected")


def _safe(ds: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", ds)


def _path(store: Store, ds: str) -> Path:
    d = store.root / "proposals"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{_safe(ds)}.json"


def load(store: Store, ds: str) -> list[dict]:
    return read_json(_path(store, ds), []) or []


def _save(store: Store, ds: str, items: list[dict]) -> None:
    write_json(_path(store, ds), items)


def settings(store: Store, ds: str) -> dict:
    s = read_json(_path(store, ds).with_name(f"{_safe(ds)}.settings.json"), None)
    if s:
        return s
    # guess: the script of the most recent finished run on this dataset that was launched as a plain script
    for r in store.query_runs("benchmark=? AND status='finished'", (ds,), limit=50):
        m = store.load_manifest(r["id"]) or {}
        argv = (m.get("command") or {}).get("argv") or []
        script = next((a for a in argv if a.endswith(".py")), None)
        if script and "train" in Path(script).name:
            return {"command": ["python", script], "cwd": (m.get("command") or {}).get("cwd"), "guessed": True}
    return {"command": None, "cwd": None}


def set_settings(store: Store, ds: str, command: list[str] | str, cwd: str | None) -> dict:
    cmd = command.split() if isinstance(command, str) else list(command)
    s = {"command": cmd, "cwd": cwd}
    write_json(_path(store, ds).with_name(f"{_safe(ds)}.settings.json"), s)
    return s


def _get(items: list[dict], pid: str) -> dict:
    for p in items:
        if p["id"] == pid:
            return p
    raise KeyError(pid)


def config_for(store: Store, p: dict) -> dict:
    """The base run's config with the proposal's changes (dotted keys allowed)."""
    base = {}
    if p.get("base"):
        m = store.load_manifest(store.resolve_run(p["base"])) or {}
        base = dict(m.get("config") or {})
    return apply_overrides(base, p.get("changes") or {})


def add(store: Store, ds: str, p: dict) -> dict:
    items = load(store, ds)
    n = max([int(x["id"].split("-")[1]) if x.get("id", "").split("-")[1:2] and x["id"].split("-")[1].isdigit() else 0 for x in items] + [0]) + 1
    seeds = p.get("seeds") or [0]
    item = {"id": f"p-{n}{id_suffix(store)}", "title": (p.get("title") or "").strip() or "(untitled)", "why": p.get("why") or "",
            "base": p.get("base") or None, "changes": dict(p.get("changes") or {}), "seeds": [int(s) for s in seeds],
            "status": "proposed", "runs": [], "author": p.get("author") or "you", "refs": list(p.get("refs") or []),
            "created": time.time(), "updated": time.time()}
    items.append(item)
    _save(store, ds, items)
    return item


def update(store: Store, ds: str, pid: str, fields: dict) -> dict:
    items = load(store, ds)
    p = _get(items, pid)
    for k in ("title", "why", "base", "changes", "seeds", "status", "refs"):
        if k in fields:
            p[k] = fields[k]
    if p["status"] not in STATUSES:
        raise ValueError(f"status must be one of {STATUSES}")
    p["updated"] = time.time()
    _save(store, ds, items)
    return p


def delete(store: Store, ds: str, pid: str) -> None:
    items = load(store, ds)
    _get(items, pid)
    _save(store, ds, [x for x in items if x["id"] != pid])


def job_name(ds: str, pid: str) -> str:
    return f"proposal-{_safe(ds)}-{pid}"


def start(store: Store, ds: str, pid: str) -> dict:
    """Run the proposal in the background (as a job the app can stop)."""
    from . import jobs

    st = settings(store, ds)
    if not st.get("command"):
        raise ValueError(f"no training command for {ds}: set one with `sx propose settings {ds} --command 'python train.py' --cwd DIR`")
    update(store, ds, pid, {"status": "queued"})
    name = job_name(ds, pid)
    jp = store.root / "jobs" / f"{name}.json"
    jp.parent.mkdir(parents=True, exist_ok=True)
    write_json(jp, {"name": name, "argv": [sys.executable, "-m", "sx", "propose", "run", ds, pid], "cwd": st.get("cwd") or os.getcwd(),
                    "status": "stopped", "log": str(jp.with_suffix(".log"))})
    return jobs.start(store, name)


def run(store: Store, ds: str, pid: str) -> dict:
    """Execute a proposal in this process: one launched run per seed (used by the background job)."""
    from . import jobs
    from .launch import launch

    jobs.register(job_name(ds, pid), store=store)
    st = settings(store, ds)
    p = _get(load(store, ds), pid)
    cfg = config_for(store, p)
    update(store, ds, pid, {"status": "running"})
    done = set(p.get("runs") or [])
    finished_seeds = {(store.load_manifest(r) or {}).get("config", {}).get("seed") for r in done
                      if (store.load_manifest(r) or {}).get("status") == "finished"}
    status = "done"
    try:
        for seed in p["seeds"]:
            if seed in finished_seeds:
                continue
            out = launch(store, st["command"], cwd=st.get("cwd"), kind="run", overrides={**cfg, "seed": seed}, seed=seed,
                         benchmark=ds, tags=[f"proposal:{pid}"], name=p["title"][:60], stream=True)
            rid = out["id"]
            m = store.load_manifest(rid)
            if m is not None:
                m["proposal"] = {"method": p.get("author") or "you", "reasoning": p.get("why") or p["title"], "proposal": pid,
                                 "title": p["title"], "base_trial": p.get("base"), "changes": p.get("changes")}
                store.save_manifest(m)
            items = load(store, ds)
            q = _get(items, pid)
            q["runs"] = list(dict.fromkeys((q.get("runs") or []) + [rid]))
            _save(store, ds, items)
            if out.get("status") != "finished":
                status = "failed" if out.get("status") != "killed" else "stopped"
                break
    except (KeyboardInterrupt, SystemExit):
        status = "stopped"
        raise
    finally:
        update(store, ds, pid, {"status": status})
        if status == "done":
            jobs.finished(job_name(ds, pid), store=store)
    return _get(load(store, ds), pid)


def results(store: Store, ds: str, items: list[dict]) -> dict:
    """Outcome of each proposal's runs next to its base: {pid: {runs: [{id, status, value}], base_value}}."""
    from .benchmark import load_benchmark

    try:
        spec = load_benchmark(store, ds)
    except FileNotFoundError:
        spec = {}
    metric, mode = spec.get("metric"), spec.get("mode", "max")

    def value(rid: str) -> Any:
        rows = store.query_runs("id=?", (rid,))
        if not rows:
            return None, None
        s = (rows[0].get("summary") or {})
        key = "final/score" if "final/score" in s else metric
        mm = s.get(key) or {}
        v = mm.get("last") if key and key.startswith("final/") else mm.get("max" if mode == "max" else "min")
        return rows[0]["status"], v

    out = {}
    for p in items:
        runs = [{"id": r, "status": value(r)[0], "value": value(r)[1]} for r in p.get("runs") or []]
        out[p["id"]] = {"runs": runs, "base_value": value(p["base"])[1] if p.get("base") else None}
    return out
