"""Long-running jobs (e.g. experiment loops) that the app can stop and continue.

A job registers itself with the command that restarts it::

    sx.jobs.register("loop-1", [sys.executable, "loop.py", "--group", "loop-1"])

Stop sends SIGTERM: the trial in progress is recorded as "killed" and is not
counted, so continuing re-runs it. Continue starts the same command again in the
background; the job's own code is responsible for picking up where it left off.
"""

from __future__ import annotations

import atexit
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from .store import Store, get_store, read_json, write_json


def _dir(store: Store) -> Path:
    d = store.root / "jobs"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _alive(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def register(name: str, argv: list[str] | None = None, cwd: str | None = None, store: Store | None = None) -> dict:
    """Mark the current process as job ``name``; ``argv`` restarts it."""
    store = store or get_store()
    p = _dir(store) / f"{name}.json"
    job = read_json(p, {}) or {}
    job.update({"name": name, "argv": argv or job.get("argv") or [sys.executable, *sys.argv], "cwd": cwd or job.get("cwd") or os.getcwd(),
                "pid": os.getpid(), "status": "running", "started": time.time(), "ended": None,
                "log": job.get("log") or str(_dir(store) / f"{name}.log")})
    write_json(p, job)

    def done() -> None:
        j = read_json(p, {}) or {}
        if j.get("pid") == os.getpid():
            j.update({"status": "stopped" if j.get("status") == "stopping" else j.get("status_on_exit", "finished"), "ended": time.time()})
            write_json(p, j)

    atexit.register(done)
    return job


def finished(name: str, store: Store | None = None) -> None:
    """Call when the job completed its work (so the app offers no 'continue')."""
    store = store or get_store()
    p = _dir(store) / f"{name}.json"
    j = read_json(p, {}) or {}
    j["status_on_exit"] = "finished"
    j["complete"] = True
    write_json(p, j)


def list_jobs(store: Store) -> list[dict]:
    out = []
    for p in sorted(_dir(store).glob("*.json")):
        j = read_json(p, {}) or {}
        if j.get("status") in ("running", "stopping") and not _alive(j.get("pid")):
            j["status"] = "stopped" if j.get("status") == "stopping" else "interrupted"
            write_json(p, j)
        out.append(j)
    return out


def stop(store: Store, name: str) -> dict:
    p = _dir(store) / f"{name}.json"
    j = read_json(p, None)
    if not j:
        raise KeyError(name)
    if _alive(j.get("pid")):
        j["status"] = "stopping"
        write_json(p, j)
        os.kill(j["pid"], signal.SIGTERM)
    return j


def start(store: Store, name: str) -> dict:
    p = _dir(store) / f"{name}.json"
    j = read_json(p, None)
    if not j:
        raise KeyError(name)
    if _alive(j.get("pid")):
        return j
    log = open(j["log"], "a", encoding="utf-8")
    env = dict(os.environ, SX_DIR=str(store.root), PYTHONUNBUFFERED="1")
    proc = subprocess.Popen(j["argv"], cwd=j["cwd"], stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                            start_new_session=True, env=env)
    j.update({"pid": proc.pid, "status": "running", "started": time.time(), "ended": None})
    j.pop("status_on_exit", None)
    write_json(p, j)
    return j
