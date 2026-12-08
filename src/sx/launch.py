"""Launching runs as subprocesses: ``sx run``, ``rerun``, ``resume``, ``promote``.

Every launch pre-creates a queued run record and passes its id via ``SX_RUN_ID``;
the script's ``sx.init()`` adopts it. A process that dies before (or without)
finishing is still recorded, as ``crashed``/``timeout``.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from .run import TERMINAL, create_queued_run, mark_crashed
from .store import Store


def _tail(path: Path, n: int = 4000) -> str:
    try:
        data = path.read_bytes()
        return data[-n:].decode("utf-8", "replace")
    except FileNotFoundError:
        return ""


def launch(
    store: Store,
    command: list[str],
    *,
    cwd: str | Path | None = None,
    kind: str = "run",
    overrides: dict | None = None,
    seed: int | None = None,
    sweep: str | None = None,
    trial: int | None = None,
    benchmark: str | None = None,
    tags: list[str] | None = None,
    name: str | None = None,
    resume: str | None = None,
    rerun_of: str | None = None,
    timeout: float | None = None,
    stream: bool = True,
    env_extra: dict | None = None,
) -> dict:
    """Run ``command`` as a recorded run and wait for it. Returns the final manifest."""
    cwd = str(Path(cwd or os.getcwd()).resolve())
    command = list(command)
    if command and command[0] in ("python", "python3"):
        command[0] = sys.executable  # run with the same interpreter/venv as sx
    m = create_queued_run(
        store, kind=kind, sweep=sweep, trial=trial, benchmark=benchmark, tags=tags, name=name,
        command={"exec": command, "cwd": cwd}, config=overrides or {},
    )
    run_id = m["id"]
    env = dict(os.environ)
    env.update(
        SX_DIR=str(store.root), SX_RUN_ID=run_id, SX_KIND=kind, SX_OUTPUT_CAPTURED="1", PYTHONUNBUFFERED="1",
    )
    for k in ("SX_SWEEP", "SX_TRIAL", "SX_RESUME", "SX_RERUN_OF", "SX_SEED", "SX_BENCHMARK", "SX_CONFIG_OVERRIDES", "SX_TAGS"):
        env.pop(k, None)
    if overrides:
        env["SX_CONFIG_OVERRIDES"] = json.dumps(overrides)
    if seed is not None:
        env["SX_SEED"] = str(seed)
    if sweep:
        env["SX_SWEEP"] = sweep
        env["SX_TRIAL"] = str(trial)
    if benchmark:
        env["SX_BENCHMARK"] = benchmark
    if resume:
        env["SX_RESUME"] = resume
    if rerun_of:
        env["SX_RERUN_OF"] = rerun_of
    if tags:
        env["SX_TAGS"] = json.dumps(tags)
    env.update(env_extra or {})
    log_path = store.run_dir(run_id) / "output.log"
    with open(log_path, "ab") as logf:
        proc = subprocess.Popen(command, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)

        def pump() -> None:
            assert proc.stdout is not None
            for chunk in iter(lambda: proc.stdout.read1(4096) if hasattr(proc.stdout, "read1") else proc.stdout.read(4096), b""):
                logf.write(chunk)
                logf.flush()
                if stream:
                    sys.stdout.buffer.write(chunk)
                    sys.stdout.flush()

        t = threading.Thread(target=pump, daemon=True)
        t.start()
        status_override = None
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            status_override = "timeout"
        except KeyboardInterrupt:
            proc.terminate()
            proc.wait()
            status_override = "killed"
            t.join(timeout=5)
            _finalize(store, run_id, proc.returncode, status_override, log_path)
            raise
        t.join(timeout=10)
    return _finalize(store, run_id, proc.returncode, status_override, log_path)


def _finalize(store: Store, run_id: str, rc: int | None, status_override: str | None, log_path: Path) -> dict:
    m = store.load_manifest(run_id) or {}
    if status_override in ("timeout", "killed"):
        if m.get("status") not in ("finished",):
            m["status"] = status_override
            m["ended"] = time.time()
            m.setdefault("outcome", {})["error"] = {"type": status_override, "message": f"process {status_override}"}
            store.save_manifest(m)
    elif m.get("status") not in TERMINAL:
        msg = f"process exited with code {rc} before the run finished"
        mark_crashed(store, run_id, "crashed" if rc not in (0, None) else "finished", msg)
        m = store.load_manifest(run_id) or m
        m.setdefault("outcome", {}).setdefault("error", {})["output_tail"] = _tail(log_path)
        store.save_manifest(m)
    elif m.get("status") != "finished" and rc not in (0, None):
        m.setdefault("outcome", {}).setdefault("error", {})["output_tail"] = _tail(log_path)
        store.save_manifest(m)
    return store.load_manifest(run_id) or m


# ---------------------------------------------------------------------- re-runs


def _exec_of(m: dict) -> list[str]:
    cmd = m.get("command") or {}
    if cmd.get("exec"):
        return list(cmd["exec"])
    return [cmd.get("python") or sys.executable, *cmd.get("argv", [])]


def checkout_code(store: Store, m: dict) -> tuple[Path | None, dict]:
    """Return (path mapping root, info). If the current tree differs from the run's
    commit (or the run was dirty), create a git worktree at the recorded commit,
    apply the stored diff and untracked files."""
    code = m.get("code") or {}
    if not code.get("git") or not code.get("commit"):
        return None, {"mode": "in-place", "warning": "run was not in a git repo; re-running current code"}
    root = Path(code["root"])
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True).stdout.strip()
    dirty_now = bool(subprocess.run(["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True).stdout.strip())
    if head == code["commit"] and not code.get("dirty") and not dirty_now:
        return None, {"mode": "in-place"}
    wt = store.root / "worktrees" / f"{code['commit'][:12]}-{m['id']}"
    if wt.exists():
        shutil.rmtree(wt, ignore_errors=True)
        subprocess.run(["git", "worktree", "prune"], cwd=root, capture_output=True)
    r = subprocess.run(["git", "worktree", "add", "--detach", str(wt), code["commit"]], cwd=root, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"git worktree add failed: {r.stderr.strip()}")
    run_dir = store.run_dir(m["id"])
    if code.get("diff") and (run_dir / code["diff"]).exists():
        a = subprocess.run(["git", "apply", "--whitespace=nowarn", str(run_dir / code["diff"])], cwd=wt, capture_output=True, text=True)
        if a.returncode != 0:
            raise RuntimeError(f"could not apply recorded diff: {a.stderr.strip()}")
    ut = run_dir / "code_untracked"
    if ut.exists():
        shutil.copytree(ut, wt, dirs_exist_ok=True)
    return wt, {"mode": "worktree", "path": str(wt), "commit": code["commit"]}


def _remap(args: list[str], old_root: str | None, new_root: Path | None) -> list[str]:
    """Point source paths inside the old checkout at the worktree. Paths that do
    not exist in the worktree (e.g. a venv's python, ignored data) are kept."""
    if not old_root or new_root is None:
        return args
    out = []
    for a in args:
        if isinstance(a, str) and a.startswith(old_root):
            cand = str(new_root) + a[len(old_root):]
            out.append(cand if Path(cand).exists() else a)
        else:
            out.append(a)
    return out


def rerun(store: Store, ref: str, *, seed: int | None = None, keep_seed: bool = True, use_worktree: bool = True,
          stream: bool = True, kind: str | None = None, tags: list[str] | None = None, timeout: float | None = None) -> dict:
    """Re-execute a run from its manifest (same code, config, data refs)."""
    run_id = store.resolve_run(ref)
    m = store.load_manifest(run_id)
    if not m:
        raise KeyError(run_id)
    wt, info = checkout_code(store, m) if use_worktree else (None, {"mode": "in-place"})
    code = m.get("code") or {}
    cmd = _remap(_exec_of(m), code.get("root"), wt)
    cwd = (m.get("command") or {}).get("cwd") or os.getcwd()
    if wt is not None and code.get("root") and str(cwd).startswith(code["root"]):
        cwd = str(wt) + str(cwd)[len(code["root"]):]
    if seed is None and keep_seed:
        seed = (m.get("randomness") or {}).get("seed")
    out = launch(
        store, cmd, cwd=cwd, kind=kind or m.get("kind") or "run", overrides=m.get("config"), seed=seed,
        benchmark=m.get("benchmark"), tags=(tags or []) + [f"rerun-of:{run_id}"], name=m.get("name"),
        rerun_of=run_id, stream=stream, timeout=timeout,
    )
    out.setdefault("_checkout", info)
    return out


def resume(store: Store, ref: str, *, step: int | None = None, overrides: dict | None = None, stream: bool = True,
           use_worktree: bool = False, timeout: float | None = None) -> dict:
    """Continue a run from one of its checkpoints as a new child run (lineage)."""
    run_id = store.resolve_run(ref)
    m = store.load_manifest(run_id)
    if not m:
        raise KeyError(run_id)
    from .run import resolve_checkpoint

    ck = resolve_checkpoint(store, run_id, step)
    wt, _ = checkout_code(store, m) if use_worktree else (None, {})
    code = m.get("code") or {}
    cmd = _remap(_exec_of(m), code.get("root"), wt)
    cfg = dict(m.get("config") or {})
    from .config import apply_overrides

    cfg = apply_overrides(cfg, overrides)
    return launch(
        store, cmd, cwd=(m.get("command") or {}).get("cwd"), kind="run", overrides=cfg,
        seed=(m.get("randomness") or {}).get("seed"), benchmark=m.get("benchmark"),
        tags=[f"resumed-from:{run_id}"], name=m.get("name"), resume=f"{run_id}@{ck['step']}", stream=stream, timeout=timeout,
    )


def run_seeds(store: Store, command: list[str], seeds: list[int], *, parallel: int = 1, stream: bool = True, **kw: Any) -> list[dict]:
    """Same experiment, several seeds (the raw material for L2)."""
    if parallel <= 1:
        return [launch(store, command, seed=s, stream=stream, **kw) for s in seeds]
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(parallel) as ex:
        return list(ex.map(lambda s: launch(store, command, seed=s, stream=False, **kw), seeds))


def promote(store: Store, ref: str, *, seeds: int = 5, parallel: int = 1, stream: bool = True, overrides: dict | None = None) -> list[dict]:
    """Trial → candidate: re-run a trial's exact config over several seeds with
    full checkpointing."""
    run_id = store.resolve_run(ref)
    m = store.load_manifest(run_id)
    if not m:
        raise KeyError(run_id)
    from .config import apply_overrides

    cfg = apply_overrides(dict(m.get("config") or {}), overrides)
    cmd = _exec_of(m)
    return run_seeds(
        store, cmd, list(range(seeds)), parallel=parallel, stream=stream, cwd=(m.get("command") or {}).get("cwd"),
        kind="candidate", overrides=cfg, benchmark=m.get("benchmark"), tags=[f"promoted-from:{run_id}"], name=m.get("name"),
    )
