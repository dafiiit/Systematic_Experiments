"""Storage layer.

Files under the workspace's ``.sx/`` directory are the source of truth. ``sx.db``
(SQLite) is only an index that can always be rebuilt with :meth:`Store.reindex`.
"""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

SX_DIRNAME = ".sx"
SUBDIRS = ("runs", "sweeps", "benchmarks", "devices", "evals", "profiles", "artifacts", "worktrees")


# --------------------------------------------------------------------------- helpers


def sx_home() -> Path:
    """Per-user directory with global config and the workspace registry."""
    return Path(os.environ.get("SX_HOME", Path.home() / ".sx")).expanduser()


def read_json(path: Path, default: Any = None) -> Any:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def write_json(path: Path, data: Any) -> None:
    """Atomic JSON write (tmp file + rename) so readers never see partial files."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=_json_default, allow_nan=True)
    os.replace(tmp, path)


def _json_default(o: Any) -> Any:
    try:
        import numpy as np

        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
    except ImportError:  # pragma: no cover
        pass
    if isinstance(o, Path):
        return str(o)
    if isinstance(o, (set, tuple)):
        return list(o)
    return repr(o)


def dumps(data: Any) -> str:
    return json.dumps(data, default=_json_default, allow_nan=True, separators=(",", ":"))


# ------------------------------------------------------------------ global config


def global_config() -> dict:
    return read_json(sx_home() / "config.json", {}) or {}


def update_global_config(**changes: Any) -> dict:
    cfg = global_config()
    cfg.update(changes)
    write_json(sx_home() / "config.json", cfg)
    return cfg


def register_workspace(root: Path) -> None:
    """Remember a workspace so the app can list it. Also records the Python
    interpreter, which the desktop app uses to start its backend."""
    import sys

    cfg = global_config()
    ws = [w for w in cfg.get("workspaces", []) if Path(w).exists()]
    s = str(root)
    if s in ws:
        ws.remove(s)
    ws.insert(0, s)
    cfg["workspaces"] = ws[:50]
    cfg.setdefault("python", sys.executable)
    if not Path(cfg["python"]).exists():
        cfg["python"] = sys.executable
    write_json(sx_home() / "config.json", cfg)


# ------------------------------------------------------------------- root lookup


def _git_root(start: Path) -> Path | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"], cwd=start, capture_output=True, text=True, timeout=5
        )
        if out.returncode == 0:
            return Path(out.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        pass
    return None


def find_root(start: str | Path | None = None, create: bool = True) -> Path:
    """Locate the ``.sx`` directory.

    Order: ``$SX_DIR`` → nearest ``.sx`` walking up from ``start`` → git root →
    ``start`` itself.
    """
    env = os.environ.get("SX_DIR")
    if env:
        root = Path(env).expanduser().resolve()
        if root.name != SX_DIRNAME and (root / SX_DIRNAME).is_dir():
            root = root / SX_DIRNAME
    else:
        here = Path(start or os.getcwd()).resolve()
        root = None
        for p in (here, *here.parents):
            if (p / SX_DIRNAME).is_dir() and p != Path.home():
                root = p / SX_DIRNAME
                break
        if root is None:
            base = _git_root(here) or here
            root = base / SX_DIRNAME
    if create:
        root.mkdir(parents=True, exist_ok=True)
    return root


# ------------------------------------------------------------------------- schema

SCHEMA = """
CREATE TABLE IF NOT EXISTS counters (name TEXT PRIMARY KEY, value INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY, name TEXT, kind TEXT, status TEXT, benchmark TEXT, sweep TEXT,
    trial INTEGER, parent TEXT, parent_step INTEGER, rerun_of TEXT, group_key TEXT,
    config_hash TEXT, seed INTEGER, device TEXT, device_class TEXT, accelerator TEXT,
    host TEXT, commit_sha TEXT, dirty INTEGER, created REAL, updated REAL, ended REAL,
    tags TEXT, config TEXT, summary TEXT, pid INTEGER, best REAL, best_metric TEXT
);
CREATE INDEX IF NOT EXISTS runs_sweep ON runs(sweep);
CREATE INDEX IF NOT EXISTS runs_benchmark ON runs(benchmark);
CREATE INDEX IF NOT EXISTS runs_parent ON runs(parent);
CREATE INDEX IF NOT EXISTS runs_group ON runs(group_key);
CREATE TABLE IF NOT EXISTS checkpoints (
    run_id TEXT, step INTEGER, path TEXT, size INTEGER, metric REAL, kept INTEGER,
    pinned INTEGER DEFAULT 0, created REAL, PRIMARY KEY (run_id, step)
);
CREATE TABLE IF NOT EXISTS sweeps (
    id TEXT PRIMARY KEY, name TEXT, benchmark TEXT, metric TEXT, mode TEXT, strategy TEXT,
    budget INTEGER, status TEXT, created REAL, spec TEXT
);
CREATE TABLE IF NOT EXISTS evals (
    id TEXT PRIMARY KEY, run_id TEXT, step INTEGER, benchmark TEXT, runtime TEXT,
    device TEXT, device_class TEXT, accelerator TEXT, created REAL, record TEXT
);
CREATE INDEX IF NOT EXISTS evals_run ON evals(run_id);
CREATE INDEX IF NOT EXISTS evals_benchmark ON evals(benchmark);
"""

RUN_COLUMNS = (
    "id", "name", "kind", "status", "benchmark", "sweep", "trial", "parent", "parent_step",
    "rerun_of", "group_key", "config_hash", "seed", "device", "device_class", "accelerator",
    "host", "commit_sha", "dirty", "created", "updated", "ended", "tags", "config", "summary", "pid",
    "best", "best_metric",
)


class Store:
    """A workspace: one ``.sx`` directory plus its SQLite index."""

    def __init__(self, root: str | Path | None = None, create: bool = True):
        if root is None:
            root = find_root(create=create)
        root = Path(root).expanduser().resolve()
        if root.name != SX_DIRNAME and (root / SX_DIRNAME).is_dir():
            root = root / SX_DIRNAME
        self.root = root
        if create:
            for d in SUBDIRS:
                (root / d).mkdir(parents=True, exist_ok=True)
        self.db_path = root / "sx.db"
        self._local = threading.local()
        with self.db() as con:
            con.executescript(SCHEMA)
            cols = {r[1] for r in con.execute("PRAGMA table_info(runs)")}
            for col, typ in (("best", "REAL"), ("best_metric", "TEXT")):
                if col not in cols:
                    con.execute(f"ALTER TABLE runs ADD COLUMN {col} {typ}")

    # ------------------------------------------------------------------ paths
    @property
    def project_dir(self) -> Path:
        return self.root.parent

    def run_dir(self, run_id: str) -> Path:
        return self.root / "runs" / run_id

    def sweep_dir(self, sweep_id: str) -> Path:
        return self.root / "sweeps" / sweep_id

    # --------------------------------------------------------------------- db
    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.db_path, timeout=60, isolation_level=None, check_same_thread=False)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA journal_mode=WAL")
        con.execute("PRAGMA synchronous=NORMAL")
        con.execute("PRAGMA busy_timeout=60000")
        return con

    @contextmanager
    def db(self) -> Iterator[sqlite3.Connection]:
        con = getattr(self._local, "con", None)
        if con is None:
            con = self._connect()
            self._local.con = con
        yield con

    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        """Write transaction that takes the lock immediately (multi-process safe)."""
        with self.db() as con:
            for attempt in range(50):
                try:
                    con.execute("BEGIN IMMEDIATE")
                    break
                except sqlite3.OperationalError:
                    time.sleep(0.05 * (attempt + 1))
            else:  # pragma: no cover
                con.execute("BEGIN IMMEDIATE")
            try:
                yield con
                con.execute("COMMIT")
            except BaseException:
                con.execute("ROLLBACK")
                raise

    def next_id(self, prefix: str) -> str:
        with self.tx() as con:
            row = con.execute("SELECT value FROM counters WHERE name=?", (prefix,)).fetchone()
            value = (row["value"] if row else self._max_existing(prefix)) + 1
            con.execute(
                "INSERT INTO counters(name, value) VALUES(?, ?) "
                "ON CONFLICT(name) DO UPDATE SET value=excluded.value",
                (prefix, value),
            )
        from .sync import id_suffix

        return f"{prefix}-{value:04d}{id_suffix(self)}"

    def _max_existing(self, prefix: str) -> int:
        folder = {"run": "runs", "sweep": "sweeps", "eval": "evals", "profile": "profiles"}.get(prefix)
        best = 0
        if folder and (self.root / folder).exists():
            for p in (self.root / folder).iterdir():
                name = p.stem if p.is_file() else p.name
                if name.startswith(prefix + "-"):
                    try:
                        best = max(best, int(name.split("-")[1]))
                    except ValueError:
                        pass
        return best

    # ------------------------------------------------------------------- runs
    def manifest_path(self, run_id: str) -> Path:
        return self.run_dir(run_id) / "manifest.json"

    def load_manifest(self, run_id: str) -> dict | None:
        return read_json(self.manifest_path(run_id))

    def save_manifest(self, manifest: dict) -> None:
        manifest["updated"] = time.time()
        write_json(self.manifest_path(manifest["id"]), manifest)
        self.index_run(manifest)

    def index_run(self, m: dict) -> None:
        hw = m.get("hardware") or {}
        code = m.get("code") or {}
        parent = m.get("parent") or {}
        row = {
            "id": m["id"],
            "name": m.get("name"),
            "kind": m.get("kind", "run"),
            "status": m.get("status"),
            "benchmark": m.get("benchmark"),
            "sweep": (m.get("sweep") or {}).get("id"),
            "trial": (m.get("sweep") or {}).get("trial"),
            "parent": parent.get("run"),
            "parent_step": parent.get("step"),
            "rerun_of": m.get("rerun_of"),
            "group_key": m.get("group_key"),
            "config_hash": m.get("config_hash"),
            "seed": (m.get("randomness") or {}).get("seed"),
            "device": hw.get("device"),
            "device_class": hw.get("device_class"),
            "accelerator": hw.get("accelerator"),
            "host": hw.get("host"),
            "commit_sha": code.get("commit"),
            "dirty": int(bool(code.get("dirty"))),
            "created": m.get("created"),
            "updated": m.get("updated"),
            "ended": m.get("ended"),
            "tags": dumps(m.get("tags") or []),
            "config": dumps(m.get("config") or {}),
            "summary": dumps(m.get("summary") or {}),
            "pid": m.get("pid"),
            "best": ((m.get("outcome") or {}).get("best") or {}).get("value"),
            "best_metric": ((m.get("outcome") or {}).get("best") or {}).get("metric"),
        }
        cols = ",".join(RUN_COLUMNS)
        qs = ",".join("?" for _ in RUN_COLUMNS)
        upd = ",".join(f"{c}=excluded.{c}" for c in RUN_COLUMNS if c != "id")
        with self.tx() as con:
            con.execute(
                f"INSERT INTO runs({cols}) VALUES({qs}) ON CONFLICT(id) DO UPDATE SET {upd}",
                [row[c] for c in RUN_COLUMNS],
            )

    def query_runs(self, where: str = "", params: tuple = (), order: str = "created DESC", limit: int | None = None) -> list[dict]:
        sql = "SELECT * FROM runs"
        if where:
            sql += " WHERE " + where
        sql += f" ORDER BY {order}"
        if limit:
            sql += f" LIMIT {int(limit)}"
        with self.db() as con:
            rows = con.execute(sql, params).fetchall()
        return [self._row_to_run(r) for r in rows]

    @staticmethod
    def _row_to_run(r: sqlite3.Row) -> dict:
        d = dict(r)
        for k in ("tags", "config", "summary"):
            try:
                d[k] = json.loads(d[k]) if d[k] else ({} if k != "tags" else [])
            except json.JSONDecodeError:
                d[k] = {} if k != "tags" else []
        return d

    def resolve_run(self, ref: str) -> str:
        """Accept 'run-0042', '42', '0042' or a run name."""
        if self.manifest_path(ref).exists():
            return ref
        if ref.isdigit():
            cand = f"run-{int(ref):04d}"
            if self.manifest_path(cand).exists():
                return cand
        rows = self.query_runs("name=?", (ref,), limit=1)
        if rows:
            return rows[0]["id"]
        raise KeyError(f"unknown run: {ref}")

    # ------------------------------------------------------------ checkpoints
    def index_checkpoint(self, run_id: str, step: int, path: str, size: int, metric: float | None, kept: bool = True) -> None:
        with self.tx() as con:
            con.execute(
                "INSERT INTO checkpoints(run_id, step, path, size, metric, kept, created) VALUES(?,?,?,?,?,?,?) "
                "ON CONFLICT(run_id, step) DO UPDATE SET path=excluded.path, size=excluded.size, "
                "metric=excluded.metric, kept=excluded.kept",
                (run_id, step, path, size, metric, int(kept), time.time()),
            )

    def checkpoints(self, run_id: str) -> list[dict]:
        with self.db() as con:
            rows = con.execute("SELECT * FROM checkpoints WHERE run_id=? ORDER BY step", (run_id,)).fetchall()
        return [dict(r) for r in rows]

    # ----------------------------------------------------------------- sweeps
    def save_sweep(self, sweep: dict) -> None:
        write_json(self.sweep_dir(sweep["id"]) / "sweep.json", sweep)
        with self.tx() as con:
            con.execute(
                "INSERT INTO sweeps(id, name, benchmark, metric, mode, strategy, budget, status, created, spec) "
                "VALUES(?,?,?,?,?,?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET name=excluded.name, "
                "benchmark=excluded.benchmark, metric=excluded.metric, mode=excluded.mode, "
                "strategy=excluded.strategy, budget=excluded.budget, status=excluded.status, spec=excluded.spec",
                (
                    sweep["id"], sweep.get("name"), sweep.get("benchmark"), sweep.get("metric"),
                    sweep.get("mode"), sweep.get("strategy"), sweep.get("budget"), sweep.get("status"),
                    sweep.get("created"), dumps(sweep),
                ),
            )

    def load_sweep(self, sweep_id: str) -> dict | None:
        return read_json(self.sweep_dir(sweep_id) / "sweep.json")

    def list_sweeps(self) -> list[dict]:
        with self.db() as con:
            rows = con.execute("SELECT spec FROM sweeps ORDER BY created DESC").fetchall()
        return [json.loads(r["spec"]) for r in rows]

    def resolve_sweep(self, ref: str) -> str:
        if (self.sweep_dir(ref) / "sweep.json").exists():
            return ref
        if ref.isdigit():
            cand = f"sweep-{int(ref):04d}"
            if (self.sweep_dir(cand) / "sweep.json").exists():
                return cand
        for s in self.list_sweeps():
            if s.get("name") == ref:
                return s["id"]
        raise KeyError(f"unknown sweep: {ref}")

    # ------------------------------------------------------------------ evals
    def save_eval(self, rec: dict) -> None:
        write_json(self.root / "evals" / f"{rec['id']}.json", rec)
        with self.tx() as con:
            con.execute(
                "INSERT OR REPLACE INTO evals(id, run_id, step, benchmark, runtime, device, device_class, "
                "accelerator, created, record) VALUES(?,?,?,?,?,?,?,?,?,?)",
                (
                    rec["id"], rec.get("run"), rec.get("step"), rec.get("benchmark"),
                    (rec.get("runtime") or {}).get("name"), rec.get("device"), rec.get("device_class"),
                    (rec.get("runtime") or {}).get("accelerator"), rec.get("created"), dumps(rec),
                ),
            )

    def list_evals(self, where: str = "", params: tuple = ()) -> list[dict]:
        sql = "SELECT record FROM evals" + (f" WHERE {where}" if where else "") + " ORDER BY created DESC"
        with self.db() as con:
            rows = con.execute(sql, params).fetchall()
        return [json.loads(r["record"]) for r in rows]

    # -------------------------------------------------------------- reindex
    def reindex(self) -> dict:
        """Rebuild the SQLite index from the files on disk."""
        counts = {"runs": 0, "sweeps": 0, "evals": 0, "checkpoints": 0}
        with self.tx() as con:
            for t in ("runs", "checkpoints", "sweeps", "evals"):
                con.execute(f"DELETE FROM {t}")
        for d in sorted((self.root / "runs").glob("*/manifest.json")):
            m = read_json(d)
            if not m:
                continue
            self.index_run(m)
            counts["runs"] += 1
            for c in m.get("checkpoints", []):
                p = self.run_dir(m["id"]) / c["path"]
                self.index_checkpoint(m["id"], c["step"], c["path"], c.get("size", 0), c.get("metric"), p.exists())
                counts["checkpoints"] += 1
        for d in sorted((self.root / "sweeps").glob("*/sweep.json")):
            s = read_json(d)
            if s:
                self.save_sweep(s)
                counts["sweeps"] += 1
        for d in sorted((self.root / "evals").glob("*.json")):
            e = read_json(d)
            if e:
                self.save_eval(e)
                counts["evals"] += 1
        return counts


_default_store: Store | None = None
_default_lock = threading.Lock()


def get_store(root: str | Path | None = None) -> Store:
    global _default_store
    if root is not None:
        return Store(root)
    with _default_lock:
        if _default_store is None or (os.environ.get("SX_DIR") and Path(os.environ["SX_DIR"]).resolve() not in (_default_store.root, _default_store.root.parent)):
            _default_store = Store()
        return _default_store
