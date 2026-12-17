"""Share a workspace between machines (and people) through a git remote, e.g. a GitHub repository.

What is shared: run manifests, metrics, samples, notes, findings, sweeps, knowledge,
proposals, benchmarks, devices: everything small and text-like (tens of MB).
What is not: checkpoints (``runs/*/ckpt``), the SQLite index (rebuilt after every pull),
jobs, worktrees and caches. Checkpoints can optionally be mirrored to a folder that some
other service syncs (Google Drive for desktop, Dropbox, a NAS); runs fetch missing ones
from there on demand.

Safety on two machines:
- ids get a device suffix once sync is set up (``run-0244-mba``), so two machines never
  create the same run, sweep, note or proposal id;
- JSON files merge with a three-way, id-aware JSON merge (``sx merge-json``), so both
  machines can edit knowledge notes, proposals and manifests (pins, tags, notes);
- per-run logs (metrics.jsonl, …) are only ever written by the machine that ran the run;
- markdown notes (``runs/*/notes.md``) merge line by line (git's union merge), so notes
  added on two machines to the same run are both kept.

Setup::

    sx sync init --remote git@github.com:me/ex09-experiments.git --device mba   # first machine
    sx sync init --remote git@github.com:me/ex09-experiments.git --device pc    # every other one
    sx sync                                                                     # whenever you like
"""

from __future__ import annotations

import json
import os
import re
import shutil
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any

from .store import Store

LOCAL = "local.json"  # this machine's settings (device tag, checkpoint mirror): never shared
MAX_FILE_MB = 45  # GitHub rejects files over 100 MB and warns above 50 MB

GITIGNORE = """\
# sx sync: machine-local or large files stay out of the shared repository
/sx.db
/sx.db-*
/local.json
/jobs/
/worktrees/
/data_hash_cache.json
/runs/*/ckpt/
*.pt
*.pth
*.ckpt
*.safetensors
*.onnx
.DS_Store
"""

GITATTRIBUTES = """\
*.json merge=sxjson
*.jsonl merge=union
*.md merge=union
"""


# ------------------------------------------------------------------ settings
def local_settings(store: Store) -> dict:
    try:
        return json.loads((store.root / LOCAL).read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def save_local(store: Store, **kw: Any) -> dict:
    s = {**local_settings(store), **{k: v for k, v in kw.items() if v is not None}}
    (store.root / LOCAL).write_text(json.dumps(s, indent=2) + "\n")
    return s


def device_tag(store: Store) -> str | None:
    """Short tag appended to new ids once the workspace is shared, else None (ids stay as before)."""
    return local_settings(store).get("device")


def id_suffix(store: Store) -> str:
    t = device_tag(store)
    return f"-{t}" if t else ""


def default_tag() -> str:
    host = re.sub(r"[^a-z0-9]", "", socket.gethostname().split(".")[0].lower())
    return (host[:6] or "dev") if host else "dev"


ID_RE = r"(?:run|sweep)-\d{4,}(?:-[a-z0-9]{1,12})?"


# ---------------------------------------------------------------------- git
def _git(store: Store, *args: str, check: bool = True, quiet: bool = False) -> subprocess.CompletedProcess:
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    cmd = ["git", "-C", str(store.root)]
    if not _has_identity(store):
        cmd += ["-c", "user.name=sx", "-c", f"user.email=sx@{socket.gethostname()}"]
    r = subprocess.run(cmd + list(args), capture_output=True, text=True, env=env)
    if check and r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed:\n{(r.stderr or r.stdout).strip()}")
    return r


_identity: dict[str, bool] = {}


def _has_identity(store: Store) -> bool:
    k = str(store.root)
    if k not in _identity:
        r = subprocess.run(["git", "-C", k, "config", "user.email"], capture_output=True, text=True)
        _identity[k] = bool(r.stdout.strip())
    return _identity[k]


def is_repo(store: Store) -> bool:
    return (store.root / ".git").exists()


def _remote(store: Store) -> str | None:
    r = _git(store, "remote", "get-url", "origin", check=False)
    return r.stdout.strip() or None if r.returncode == 0 else None


def _remote_has_main(store: Store) -> bool:
    r = _git(store, "ls-remote", "--heads", "origin", "main", check=False)
    if r.returncode != 0:
        raise RuntimeError(f"cannot reach the remote: {(r.stderr or r.stdout).strip()}")
    return bool(r.stdout.strip())


def _configure(store: Store) -> None:
    """Per-clone git settings (merge driver); git does not share these, so every machine sets them.
    Also brings .gitignore/.gitattributes up to date in workspaces shared by an older sx."""
    for name, text in ((".gitignore", GITIGNORE), (".gitattributes", GITATTRIBUTES)):
        f = store.root / name
        if not f.exists() or f.read_text() != text:
            f.write_text(text)
    py = sys.executable.replace(" ", "\\ ")
    _git(store, "config", "merge.sxjson.name", "sx three-way JSON merge")
    _git(store, "config", "merge.sxjson.driver", f"{py} -m sx merge-json %O %A %B")
    _git(store, "config", "pull.rebase", "false")


def init(store: Store, remote: str | None = None, device: str | None = None, checkpoints_dir: str | None = None) -> dict:
    """Make the workspace a shared git repository (idempotent; also how a second machine joins)."""
    device = (device or local_settings(store).get("device") or default_tag()).lower()
    if not re.fullmatch(r"[a-z0-9]{1,12}", device):
        raise ValueError("device tag: 1-12 lowercase letters or digits, e.g. 'mba' or 'pc'")
    store.root.mkdir(parents=True, exist_ok=True)
    fresh = not is_repo(store)
    if fresh:
        _git(store, "init", "-q", "-b", "main")
    _configure(store)
    save_local(store, device=device, checkpoints_dir=checkpoints_dir)
    if remote:
        if _remote(store):
            _git(store, "remote", "set-url", "origin", remote)
        else:
            _git(store, "remote", "add", "origin", remote)
    if not _git(store, "rev-parse", "--verify", "HEAD", check=False).returncode == 0:
        if remote and _remote_has_main(store):
            # joining: take the shared history, then lay this machine's own files on top
            _git(store, "fetch", "-q", "origin", "main")
            _check_join(store)
            _adopt_remote(store)
            _git(store, "branch", "--set-upstream-to=origin/main", "main", check=False)
    return {"device": device, "remote": _remote(store), "root": str(store.root), "created": fresh}


def _adopt_remote(store: Store) -> None:
    """Take origin/main as history, check out its files, keep this machine's own extra files."""
    _git(store, "reset", "-q", "origin/main")
    missing = [f for f in _git(store, "ls-files", "-d", "-z").stdout.split("\0") if f]
    for i in range(0, len(missing), 200):
        _git(store, "checkout", "--", *missing[i:i + 200])


def _check_join(store: Store) -> None:
    """Refuse to join when this machine has its own, different runs under ids the remote already uses."""
    names = _git(store, "ls-tree", "-r", "--name-only", "origin/main", "runs").stdout.split()
    clash = []
    for n in names:
        if n.endswith("/manifest.json"):
            local = store.root / n
            if local.exists():
                theirs = _git(store, "show", f"origin/main:{n}").stdout
                try:
                    same = json.loads(theirs).get("created") == json.loads(local.read_text()).get("created")
                except json.JSONDecodeError:
                    same = False
                if not same:
                    clash.append(n.split("/")[1])
    if clash:
        raise RuntimeError(
            f"this workspace already has {len(clash)} runs whose ids the shared repository uses for other runs "
            f"({', '.join(clash[:5])}…). Join from an empty workspace (move this .sx away first), "
            "or share this one as the first machine to a new, empty repository.")


# --------------------------------------------------------------------- sync
def _oversized(store: Store) -> list[str]:
    """Changed files too big for GitHub: excluded locally (listed in .git/info/exclude)."""
    r = _git(store, "ls-files", "--others", "--modified", "--exclude-standard", "-z")
    big = []
    for rel in filter(None, r.stdout.split("\0")):
        p = store.root / rel
        try:
            if p.is_file() and p.stat().st_size > MAX_FILE_MB * 1024 * 1024:
                big.append(rel)
        except OSError:
            pass
    if big:
        ex = store.root / ".git" / "info" / "exclude"
        ex.parent.mkdir(parents=True, exist_ok=True)
        with ex.open("a") as f:
            f.write("".join(f"/{b}\n" for b in big))
    return big


def _commit(store: Store, message: str) -> bool:
    _git(store, "add", "-A")
    if _git(store, "diff", "--cached", "--quiet", check=False).returncode == 0:
        return False
    _git(store, "commit", "-q", "-m", message)
    return True


def sync(store: Store, push: bool = True) -> dict:
    """Commit local changes, merge the remote's, rebuild the index, push. Safe to run any time
    (also from several processes at once: they take turns)."""
    if not is_repo(store):
        raise RuntimeError("this workspace is not shared yet: run `sx sync init --remote <git url>` first")
    with _sync_lock(store):
        return _sync(store, push)


class _sync_lock:
    """Exclusive lock per workspace (running runs sync on their own, the app or a person may too)."""

    def __init__(self, store: Store):
        self.path = store.root / ".git" / "sx-sync.lock"
        self.f = None

    def __enter__(self) -> "_sync_lock":
        try:
            import fcntl

            self.f = open(self.path, "w")
            fcntl.flock(self.f, fcntl.LOCK_EX)
        except ImportError:  # Windows: no lock
            pass
        return self

    def __exit__(self, *exc: Any) -> None:
        if self.f:
            self.f.close()  # releases the lock


def _sync(store: Store, push: bool) -> dict:
    _configure(store)
    tag = device_tag(store) or "?"
    out: dict[str, Any] = {"device": tag, "skipped_large": _oversized(store), "conflicts": []}
    out["committed"] = _commit(store, f"sx sync from {tag}")
    before = _git(store, "rev-parse", "HEAD", check=False).stdout.strip()
    remote = _remote(store)
    if remote and _remote_has_main(store):
        _git(store, "fetch", "-q", "origin", "main")
        has_head = bool(before)
        if not has_head:
            _adopt_remote(store)
        else:
            m = _git(store, "merge", "--no-edit", "-q", "--allow-unrelated-histories", "origin/main", check=False)
            if m.returncode != 0:
                # JSON merges itself; anything else that both machines changed: keep this machine's version
                files = _git(store, "diff", "--name-only", "--diff-filter=U").stdout.split()
                if not files:
                    _git(store, "merge", "--abort", check=False)
                    raise RuntimeError(f"merge failed:\n{(m.stderr or m.stdout).strip()}")
                for f in files:
                    if _git(store, "checkout", "--ours", "--", f, check=False).returncode != 0:
                        _git(store, "checkout", "--theirs", "--", f, check=False)  # deleted here, changed there
                    _git(store, "add", "--", f, check=False)
                _git(store, "commit", "-q", "--no-edit")
                out["conflicts"] = files
        _git(store, "branch", "--set-upstream-to=origin/main", "main", check=False)
    after = _git(store, "rev-parse", "HEAD", check=False).stdout.strip()
    out["received"] = _changed_runs(store, before, after) if before and after != before else []
    out["reindexed"] = store.reindex()
    if push and remote:
        p = _git(store, "push", "-q", "-u", "origin", "main", check=False)
        if p.returncode != 0:
            raise RuntimeError(f"push failed (local commits are kept; run sync again):\n{(p.stderr or p.stdout).strip()}")
        out["pushed"] = True
    out["checkpoints_mirrored"] = mirror_checkpoints(store)
    return out


def _changed_runs(store: Store, a: str, b: str) -> list[str]:
    r = _git(store, "diff", "--name-only", a, b, check=False)
    return sorted({p.split("/")[1] for p in r.stdout.split() if p.startswith("runs/") and p.count("/") >= 2})


def status(store: Store) -> dict:
    if not is_repo(store):
        return {"shared": False, "device": device_tag(store)}
    ahead = behind = None
    r = _git(store, "rev-list", "--left-right", "--count", "HEAD...@{u}", check=False)
    if r.returncode == 0 and r.stdout.strip():
        ahead, behind = (int(x) for x in r.stdout.split())
    changed = len([x for x in _git(store, "status", "--porcelain").stdout.splitlines() if x.strip()])
    last = _git(store, "log", "-1", "--format=%ct %s", check=False).stdout.strip()
    s = local_settings(store)
    return {"shared": True, "device": s.get("device"), "remote": _remote(store), "local_changes": changed,
            "ahead": ahead, "behind_at_last_fetch": behind, "checkpoints_dir": s.get("checkpoints_dir"),
            "last_commit": {"time": float(last.split(" ", 1)[0]), "message": last.split(" ", 1)[1]} if last else None}


# -------------------------------------------------------------- checkpoints
def _mirror_root(store: Store) -> Path | None:
    d = local_settings(store).get("checkpoints_dir")
    return Path(os.path.expanduser(d)) if d else None


def mirror_checkpoints(store: Store) -> int:
    """Copy local checkpoints missing from the mirror folder (never deletes anything)."""
    root = _mirror_root(store)
    if not root:
        return 0
    n = 0
    for ck in (store.root / "runs").glob("*/ckpt/*"):
        dst = root / ck.relative_to(store.root / "runs")
        if ck.is_file() and not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ck, dst.with_suffix(dst.suffix + ".part"))
            dst.with_suffix(dst.suffix + ".part").rename(dst)
            n += 1
    return n


def fetch_checkpoint(store: Store, run_id: str, rel: str) -> bool:
    """Bring one checkpoint of ``run_id`` from the mirror folder, if it is there."""
    root = _mirror_root(store)
    if not root:
        return False
    src = root / run_id / rel
    dst = store.run_dir(run_id) / rel
    if dst.exists():
        return True
    if not src.is_file():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return True


# ---------------------------------------------------------------- JSON merge
_MISSING = object()


def merge3(base: Any, ours: Any, theirs: Any, prefer_theirs: bool = False) -> Any:
    """Three-way merge of JSON values (``_MISSING`` = absent). Objects merge key by key, lists of
    objects with an "id" merge by id, lists of plain values as a set. A true conflict keeps ours,
    unless the record carries a numeric "updated" and theirs is newer."""
    if ours == theirs or theirs == base:
        return ours
    if ours == base:
        return theirs
    if isinstance(ours, dict) and isinstance(theirs, dict):
        ou, tu = ours.get("updated"), theirs.get("updated")
        if isinstance(ou, (int, float)) and isinstance(tu, (int, float)):
            prefer_theirs = tu > ou
        b = base if isinstance(base, dict) else {}
        out = {}
        for k in list(ours) + [k for k in theirs if k not in ours]:
            v = merge3(b.get(k, _MISSING), ours.get(k, _MISSING), theirs.get(k, _MISSING), prefer_theirs)
            if v is not _MISSING:
                out[k] = v
        return out
    if isinstance(ours, list) and isinstance(theirs, list) and ours and theirs and _keyed(ours) and _keyed(theirs):
        b = {x["id"]: x for x in base} if isinstance(base, list) and _keyed(base) else {}
        o = {x["id"]: x for x in ours}
        t = {x["id"]: x for x in theirs}
        out = []
        for i in list(o) + [i for i in t if i not in o]:
            v = merge3(b.get(i, _MISSING), o.get(i, _MISSING), t.get(i, _MISSING), prefer_theirs)
            if v is not _MISSING:
                out.append(v)
        return out
    if isinstance(ours, list) and isinstance(theirs, list) and all(not isinstance(x, (dict, list)) for x in ours + theirs):
        bl = base if isinstance(base, list) else []
        removed = {json.dumps(x) for x in bl} - ({json.dumps(x) for x in ours} & {json.dumps(x) for x in theirs})
        out, seen = [], set()
        for x in ours + theirs:  # union (tags, pins), minus what either side removed
            k = json.dumps(x)
            if k not in seen and k not in removed:
                seen.add(k)
                out.append(x)
        return out
    if prefer_theirs and theirs is not _MISSING:
        return theirs
    return ours if ours is not _MISSING else theirs


def _keyed(xs: list) -> bool:
    return all(isinstance(x, dict) and "id" in x for x in xs)


def merge_files(base: str, ours: str, theirs: str) -> int:
    """git merge driver: writes the merge of three JSON files into ``ours``. Exit 1 if unparseable."""
    def load(p: str) -> Any:
        try:
            t = Path(p).read_text()
            return json.loads(t) if t.strip() else _MISSING
        except (OSError, json.JSONDecodeError):
            raise ValueError(p)

    try:
        b, o, t = load(base), load(ours), load(theirs)
    except ValueError:
        return 1
    v = merge3(b, o, t)
    if v is _MISSING:
        v = {}
    Path(ours).write_text(json.dumps(v, indent=2, default=str) + "\n")
    return 0
