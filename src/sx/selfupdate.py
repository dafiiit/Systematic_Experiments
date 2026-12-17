"""Update sx itself from its git checkout: check for new commits, pull, rebuild, restart.

sx is installed editable from a git clone, so "the newest version" is the newest commit on the branch
the clone tracks. ``check()`` fetches and counts commits we are behind; ``start_update()`` pulls them in a
background thread and rebuilds what changed (Python deps, the web UI, the macOS app bundle);
``restart()`` brings the running app up on the new code.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
MAC_APP = Path("/Applications/Systematic Experiments.app")
CHECK_TTL = 600  # seconds between `git fetch`es when the UI asks

# how the running process serves the UI: "stdio" (sidecar of the macOS app) or "http" (sx app / sx ui)
mode = {"kind": "http"}

_state: dict = {"status": "idle"}


def _tool_path() -> None:
    """Apps started from the Dock/launcher get a minimal PATH; add where npm, node and cargo usually live."""
    extra = ["/opt/homebrew/bin", "/usr/local/bin", str(Path.home() / ".cargo/bin"), str(Path.home() / ".local/bin")]
    nvm = Path.home() / ".nvm/versions/node"
    if nvm.is_dir():
        extra += [str(d / "bin") for d in sorted(nvm.iterdir(), reverse=True)]
    cur = os.environ.get("PATH", "").split(os.pathsep)
    os.environ["PATH"] = os.pathsep.join(cur + [e for e in extra if e not in cur and Path(e).is_dir()])


_tool_path()
_check: dict = {}
_lock = threading.Lock()


def _git(*args: str, timeout: float = 60) -> str:
    r = subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError((r.stderr or r.stdout).strip() or f"git {' '.join(args)} failed")
    return r.stdout.strip()


def supported() -> bool:
    return (REPO / ".git").exists() and shutil.which("git") is not None


def _upstream() -> str:
    try:
        return _git("rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}")
    except RuntimeError:
        return "origin/main"


def check(fetch: bool = True) -> dict:
    """Commits the tracked branch has that this checkout lacks (fetches at most every CHECK_TTL seconds)."""
    if not supported():
        return {"supported": False, "reason": f"{REPO} is not a git checkout"}
    out: dict = {"supported": True, "repo": str(REPO), "update": _state.get("status")}
    try:
        up = _upstream()
        if fetch and time.time() - _check.get("fetched", 0) > CHECK_TTL and not _check.get("fetching"):
            # in the background: the desktop shell serializes requests, so a slow network must not freeze the UI
            remote = up.split("/", 1)[0] if "/" in up else "origin"

            def fetch_now() -> None:
                try:
                    _git("fetch", "--quiet", remote, timeout=60)
                    _check.pop("fetch_error", None)
                except Exception as e:  # noqa: BLE001
                    _check["fetch_error"] = str(e)
                finally:
                    _check["fetched"] = time.time()
                    _check["fetching"] = False

            _check["fetching"] = True
            threading.Thread(target=fetch_now, daemon=True).start()
        out["fetching"] = bool(_check.get("fetching"))
        if _check.get("fetch_error"):
            out["fetch_error"] = _check["fetch_error"]
        head = _git("rev-parse", "HEAD")
        behind = int(_git("rev-list", "--count", f"HEAD..{up}"))
        ahead = int(_git("rev-list", "--count", f"{up}..HEAD"))
        log = _git("log", "--format=%h %s", f"HEAD..{up}", "-n", "20").splitlines() if behind else []
        dirty = bool(_git("status", "--porcelain", "--untracked-files=no"))
        out.update(branch=_git("rev-parse", "--abbrev-ref", "HEAD"), upstream=up, head=head[:9], behind=behind, ahead=ahead,
                   dirty=dirty, commits=log, checked=_check.get("fetched"),
                   available=behind > 0, can_update=behind > 0 and not dirty)
        if behind and dirty:
            out["reason"] = "the sx checkout has uncommitted changes; commit or stash them first"
        elif behind and ahead:
            out["reason"] = f"this checkout has {ahead} commits the remote lacks; the update will try to rebase them"
    except Exception as e:  # noqa: BLE001
        out.update(error=str(e), available=False)
    return out


def status() -> dict:
    return dict(_state)


def _log(line: str) -> None:
    _state.setdefault("log", []).append(line)


def _run(cmd: list[str], cwd: Path, timeout: float = 1800) -> None:
    _log("$ " + " ".join(cmd))
    p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout)
    tail = (p.stdout + p.stderr).strip().splitlines()[-15:]
    for t in tail:
        _log("  " + t)
    if p.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd[:3])} failed (exit {p.returncode})")


def _work() -> None:
    try:
        old = _git("rev-parse", "HEAD")
        up = _upstream()
        _state["step"] = "pull"
        if int(_git("rev-list", "--count", f"{up}..HEAD")):
            _run(["git", "pull", "--rebase", "--quiet"], REPO, timeout=300)
        else:
            _run(["git", "merge", "--ff-only", "--quiet", up], REPO, timeout=300)
        new = _git("rev-parse", "HEAD")
        changed = _git("diff", "--name-only", old, new).splitlines()
        _state["changed"] = len(changed)
        if any(f in ("pyproject.toml", "requirements.txt") for f in changed):
            _state["step"] = "python"
            _run([sys.executable, "-m", "pip", "install", "--quiet", "-e", str(REPO)], REPO)
        app = REPO / "app"
        ui_changed = any(f.startswith("app/") for f in changed) or not (Path(__file__).parent / "webui" / "index.html").exists()
        npm = shutil.which("npm")
        if ui_changed and npm:
            if any(f in ("app/package.json", "app/package-lock.json") for f in changed) or not (app / "node_modules").exists():
                _state["step"] = "npm install"
                _run([npm, "install", "--no-audit", "--no-fund"], app)
            _state["step"] = "web UI"
            _run([npm, "run", "build"], app)
        elif ui_changed:
            _state.setdefault("warnings", []).append("npm (Node.js 20+) not found: the UI was not rebuilt, so UI changes arrive only after installing Node and updating again")
            _log("npm not found: the web UI was not rebuilt")
        if sys.platform == "darwin" and npm and (ui_changed or not MAC_APP.exists()) and shutil.which("cargo"):
            _state["step"] = "macOS app"
            _run([npm, "run", "tauri", "build", "--", "--bundles", "app"], app, timeout=3600)
            built = app / "src-tauri/target/release/bundle/macos/Systematic Experiments.app"
            if built.exists():
                if MAC_APP.exists():
                    shutil.rmtree(MAC_APP)
                shutil.move(str(built), str(MAC_APP))
                _log(f"installed {MAC_APP}")
        _state.update(status="done", step=None, ended=time.time(), head=new[:9],
                      restart=True)
        _check.pop("fetched", None)
    except Exception as e:  # noqa: BLE001
        _state.update(status="failed", error=str(e), ended=time.time())


def start_update() -> dict:
    with _lock:
        if _state.get("status") == "running":
            return status()
        c = check(fetch=False)
        if not c.get("supported"):
            raise RuntimeError(c.get("reason"))
        if c.get("dirty"):
            raise RuntimeError(c["reason"])
        _state.clear()
        _state.update(status="running", started=time.time(), step="pull", log=[])
        threading.Thread(target=_work, daemon=True).start()
        return status()


def restart() -> dict:
    """Bring the app up on the new code, shortly after this response is sent."""
    if mode["kind"] == "stdio":
        parent = os.getppid()
        if sys.platform == "darwin" and MAC_APP.exists():
            # quit the app (our parent) and open the freshly installed bundle once it is gone
            script = f'while kill -0 {parent} 2>/dev/null; do sleep 0.2; done; open "{MAC_APP}"'
            subprocess.Popen(["/bin/sh", "-c", script], start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            threading.Timer(0.5, lambda: os.kill(parent, 15)).start()
            return {"ok": True, "how": "relaunch"}
        # elsewhere: just exit; the shell respawns its backend on the next request
        threading.Timer(0.3, lambda: os._exit(0)).start()
        return {"ok": True, "how": "backend"}
    # http server (sx app / sx ui): replace this process with a fresh one on the same port, no new window
    def reexec() -> None:
        os.environ["SX_NO_WINDOW"] = "1"
        os.execv(sys.executable, [sys.executable, "-m", "sx", *sys.argv[1:]])

    threading.Timer(0.3, reexec).start()
    return {"ok": True, "how": "reload"}
