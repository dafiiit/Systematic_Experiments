"""Share a run while it trains: in a shared workspace (``sx sync init``) every run syncs on
its own, every few minutes and once when it ends, so other machines see it live.

Each sync is a separate ``sx sync`` process (training never waits for git or the network;
a failed sync is retried at the next tick). Off with ``SX_AUTOSYNC=0``; the interval in
minutes with ``SX_AUTOSYNC=<min>`` (default 3) or ``sx sync --auto-sync <min>``.
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from typing import Any

from .store import Store

DEFAULT_MIN = 3.0


def interval_s(store: Store) -> float:
    """Seconds between syncs of a running run; 0 = off (also when the workspace is not shared)."""
    from .sync import is_repo, local_settings, _remote

    env = os.environ.get("SX_AUTOSYNC")
    try:
        if env is not None:
            return max(0.0, float(env)) * 60
        if not is_repo(store) or not _remote(store):
            return 0.0
        v = local_settings(store).get("auto_sync_min", DEFAULT_MIN)
        return max(0.0, float(v)) * 60
    except Exception:  # noqa: BLE001 - never break a run
        return 0.0


def spawn(store: Store, wait: float | None = None) -> None:
    """Run ``sx sync`` for this workspace in its own process (output to .sx/autosync.log)."""
    try:
        log = open(store.root / "autosync.log", "a", encoding="utf-8")
        log.write(f"--- {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        log.flush()
        env = {**os.environ, "SX_DIR": str(store.root), "SX_AUTOSYNC": "0", "SX_OUTPUT_CAPTURED": "1"}
        p = subprocess.Popen([sys.executable, "-m", "sx", "sync"], stdout=log, stderr=subprocess.STDOUT,
                             stdin=subprocess.DEVNULL, env=env, cwd=str(store.project_dir), start_new_session=True)
        log.close()
        if wait:
            try:
                p.wait(timeout=wait)
            except subprocess.TimeoutExpired:
                pass  # keeps running on its own after we exit
    except Exception:  # noqa: BLE001
        pass


class Ticker:
    def __init__(self, store: Store, every: float):
        self.store, self.every = store, every
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._loop, name="sx-autosync", daemon=True)
        self._t.start()

    def _loop(self) -> None:
        while not self._stop.wait(self.every):
            spawn(self.store)

    def stop(self, final: bool = True) -> None:
        self._stop.set()
        if final:
            spawn(self.store, wait=30)


def start(run: Any) -> Ticker | None:
    every = interval_s(run.store)
    if every <= 0:
        return None
    spawn(run.store)  # the new run shows up elsewhere right away
    return Ticker(run.store, every)
