"""Energy measurement on Apple Silicon without interactive sudo.

Backends, picked automatically (override with ``SX_POWER=macmon|powermetrics|off``):

* ``macmon`` — reads the SoC power counters (IOReport) without root.
  One-time setup: ``brew install macmon``.
* ``powermetrics`` — Apple's tool; needs root. Used only if it can run without a
  password prompt (``sudo -n``), i.e. after a one-time sudoers rule that allows
  exactly ``/usr/bin/powermetrics``.

Measurement: one sampler process covers an idle baseline window followed by a
load window in which the model runs continuously. Reported:

* ``j_per_inference`` — (load power − idle power) × time / inferences: the energy
  the inference itself costs.
* ``j_per_inference_total`` — load power × time / inferences (includes idle draw).

Scope is the SoC (CPU + GPU + ANE), not the whole machine.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import statistics
import subprocess
import threading
import time
from typing import Any, Callable

POWERMETRICS = "/usr/bin/powermetrics"
_backend_cache: str | None | bool = False  # False = not detected yet


def detect_backend(refresh: bool = False) -> str | None:
    global _backend_cache
    if _backend_cache is not False and not refresh:
        return _backend_cache  # type: ignore[return-value]
    forced = os.environ.get("SX_POWER", "").lower()
    if forced in ("off", "none", "0"):
        _backend_cache = None
    elif forced == "macmon" or (not forced and shutil.which("macmon")):
        _backend_cache = "macmon" if shutil.which("macmon") else None
    elif forced in ("", "powermetrics") and os.path.exists(POWERMETRICS) and _sudo_ok():
        _backend_cache = "powermetrics"
    else:
        _backend_cache = None
    return _backend_cache  # type: ignore[return-value]


def _sudo_ok() -> bool:
    """True if powermetrics may run via sudo without a password (never prompts)."""
    try:
        r = subprocess.run(["sudo", "-n", "-l", POWERMETRICS], capture_output=True, text=True, timeout=5)
        return r.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def setup_hint() -> str:
    return (
        "energy not measured: no power backend. One-time setup, either\n"
        "  brew install macmon          (no sudo needed; recommended)\n"
        "or allow passwordless powermetrics:\n"
        f"  echo \"$(whoami) ALL=(root) NOPASSWD: {POWERMETRICS}\" | sudo tee /etc/sudoers.d/sx-powermetrics && sudo chmod 0440 /etc/sudoers.d/sx-powermetrics"
    )


# ------------------------------------------------------------------------ parsing


def _parse_macmon(line: str) -> float | None:
    """macmon pipe → one JSON object per sample, powers in watts."""
    try:
        d = json.loads(line)
    except json.JSONDecodeError:
        return None
    if isinstance(d.get("all_power"), (int, float)):
        return float(d["all_power"])
    parts = [d.get(k) for k in ("cpu_power", "gpu_power", "ane_power")]
    vals = [float(v) for v in parts if isinstance(v, (int, float))]
    return sum(vals) if vals else None


_PM_COMBINED = re.compile(r"Combined Power.*?:\s*([\d.]+)\s*mW")
_PM_PART = re.compile(r"^(CPU|GPU|ANE) Power:\s*([\d.]+)\s*mW")


class _PMParser:
    """powermetrics text output: one block per sample; prefer the combined line."""

    def __init__(self) -> None:
        self.parts: dict[str, float] = {}

    def feed(self, line: str) -> float | None:
        m = _PM_COMBINED.search(line)
        if m:  # Apple Silicon prints "Combined Power (CPU + GPU + ANE): N mW" per sample
            self.parts.clear()
            return float(m.group(1)) / 1000.0
        m = _PM_PART.match(line.strip())
        if m:
            self.parts[m.group(1)] = float(m.group(2)) / 1000.0
            return None
        if line.startswith("*** Sampled system activity") and self.parts:  # no combined line: sum parts
            v = sum(self.parts.values())
            self.parts.clear()
            return v
        return None


# ----------------------------------------------------------------------- sampling


class PowerSampler:
    """Streams power samples (watts) with their arrival time in a background thread."""

    def __init__(self, backend: str, interval_ms: int = 100):
        self.backend = backend
        self.interval_ms = interval_ms
        self.samples: list[tuple[float, float]] = []
        self._proc: subprocess.Popen | None = None
        self._thread: threading.Thread | None = None
        self.error: str | None = None

    def __enter__(self) -> "PowerSampler":
        if self.backend == "macmon":
            cmd = ["macmon", "pipe", "-i", str(self.interval_ms)]
            parse: Any = _parse_macmon
        else:
            cmd = ["sudo", "-n", POWERMETRICS, "--samplers", "cpu_power,gpu_power", "-i", str(self.interval_ms)]
            parse = _PMParser().feed
        self._proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)

        def reader() -> None:
            assert self._proc and self._proc.stdout
            for line in self._proc.stdout:
                v = parse(line)
                if v is not None:
                    self.samples.append((time.perf_counter(), v))

        self._thread = threading.Thread(target=reader, daemon=True)
        self._thread.start()
        return self

    def wait_for_samples(self, n: int, timeout: float = 5.0) -> bool:
        end = time.perf_counter() + timeout
        while len(self.samples) < n and time.perf_counter() < end:
            if self._proc and self._proc.poll() is not None:
                break
            time.sleep(0.02)
        return len(self.samples) >= n

    def __exit__(self, *exc: Any) -> None:
        if self._proc and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        if self._proc and self._proc.returncode not in (0, None, -15) and not self.samples:
            err = self._proc.stderr.read() if self._proc.stderr else ""
            self.error = (err or f"exit code {self._proc.returncode}").strip()[:500]
        if self._thread:
            self._thread.join(timeout=2)

    def mean(self, t0: float, t1: float, lag: float = 0.0) -> float | None:
        """Mean power of samples that arrived within [t0, t1] (shifted by the
        backend's reporting lag: a sample describes the interval before it)."""
        vals = [v for t, v in self.samples if t0 + lag <= t <= t1 + lag]
        return statistics.fmean(vals) if vals else None


def measure_energy(fn: Callable[[], Any], sync: Callable[[], None] | None = None, *, seconds: float = 3.0,
                   idle_seconds: float = 1.0, interval_ms: int = 100, backend: str | None = None,
                   items_per_call: int = 1) -> dict:
    """Run ``fn`` repeatedly for ``seconds`` while sampling SoC power; returns joules
    per inference = per sample (a call processes ``items_per_call`` samples),
    baseline-subtracted and total."""
    backend = backend or detect_backend()
    if not backend:
        return {"j_per_inference": None, "backend": None, "note": setup_hint()}
    sync = sync or (lambda: None)
    lag = interval_ms / 1000.0
    with PowerSampler(backend, interval_ms) as ps:
        if not ps.wait_for_samples(2, timeout=6.0):
            ps.__exit__(None, None, None)
            return {"j_per_inference": None, "backend": backend, "note": f"power sampler produced no data: {ps.error or 'timeout'}"}
        t_idle0 = time.perf_counter()
        time.sleep(idle_seconds)
        t_idle1 = time.perf_counter()
        n = 0
        t0 = time.perf_counter()
        while True:
            fn()
            n += 1
            if n % 8 == 0:
                sync()
                if time.perf_counter() - t0 >= seconds:
                    break
        sync()
        t1 = time.perf_counter()
        time.sleep(lag * 2.5)  # let the last covering samples arrive
    p_idle = ps.mean(t_idle0, t_idle1, lag)
    p_load = ps.mean(t0, t1, lag)
    if p_load is None:
        return {"j_per_inference": None, "backend": backend, "note": "no power samples during the load window"}
    dt = t1 - t0
    items = n * max(1, items_per_call)
    dyn = max(0.0, p_load - (p_idle or 0.0))
    return {
        "j_per_inference": dyn * dt / items,
        "j_per_inference_total": p_load * dt / items,
        "avg_power_w": p_load,
        "idle_power_w": p_idle,
        "calls": n,
        "inferences": items,
        "seconds": dt,
        "samples": len(ps.samples),
        "backend": backend,
        "scope": "SoC (CPU+GPU+ANE)",
    }


def read_power(seconds: float = 2.0, interval_ms: int = 250) -> dict:
    """Current SoC power, for `sx device power` (checks the setup works)."""
    backend = detect_backend(refresh=True)
    if not backend:
        return {"backend": None, "note": setup_hint()}
    with PowerSampler(backend, interval_ms) as ps:
        ps.wait_for_samples(2, timeout=6.0)
        time.sleep(seconds)
    vals = [v for _, v in ps.samples]
    if not vals:
        return {"backend": backend, "note": f"no samples: {ps.error}"}
    return {"backend": backend, "watts_mean": statistics.fmean(vals), "watts_min": min(vals), "watts_max": max(vals), "samples": len(vals)}
