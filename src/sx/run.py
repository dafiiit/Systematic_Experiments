"""The Run: what ``sx.init()`` returns and what ``sx.log()`` writes to.

Everything is recorded automatically at ``init``: code (commit + diff), environment,
hardware, seeds, config and data fingerprints. ``log`` appends metrics; ``checkpoint``
saves resumable state under a retention policy; ``finish`` (called automatically at
exit, with the right status on exceptions) seals the manifest.
"""

from __future__ import annotations

import atexit
import io
import json
import math
import os
import pickle
import random
import signal
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Mapping

from . import capture
from .config import Config, apply_overrides, config_hash, env_overrides, group_key, normalize
from .seeding import get_rng_state, seed_everything, set_rng_state
from .store import Store, get_store, read_json, write_json

TERMINAL = {"finished", "failed", "diverged", "oom", "killed", "crashed", "timeout"}

_current: "Run | None" = None
_context: dict | None = None  # set by in-process sweeps / promote
_hooks_installed = False
_lock = threading.RLock()


class Diverged(RuntimeError):
    """Raised (with ``stop_on_nan=True``) when a logged value becomes NaN/inf."""


from .earlystop import EarlyStopped, EarlyStopper  # noqa: E402


# ----------------------------------------------------------------------- output tee


class _Tee(io.TextIOBase):
    def __init__(self, stream: Any, file: Any):
        self._stream, self._file = stream, file

    def write(self, s: str) -> int:
        try:
            self._file.write(s)
        except ValueError:
            pass
        return self._stream.write(s)

    def flush(self) -> None:
        try:
            self._file.flush()
        except ValueError:
            pass
        self._stream.flush()

    def isatty(self) -> bool:
        return self._stream.isatty()

    def fileno(self) -> int:
        return self._stream.fileno()

    @property
    def encoding(self) -> str:  # type: ignore[override]
        return getattr(self._stream, "encoding", "utf-8")


# ------------------------------------------------------------------------------ Run


class Run:
    def __init__(self, store: Store, manifest: dict, *, stop_on_nan: bool = False, capture_output: bool = True,
                 early_stop: dict | None = None):
        self.store = store
        self.m = manifest
        self.id: str = manifest["id"]
        self.dir: Path = store.run_dir(self.id)
        self._config = Config.wrap(manifest.get("config") or {})
        self._stop_on_nan = stop_on_nan
        self._metrics_path = self.dir / "metrics.jsonl"
        self._buf: list[str] = []
        self._last_flush = 0.0
        self._last_manifest = 0.0
        self._auto_step = 0
        self._finished = False
        self._lock = threading.RLock()
        self._autosync = None
        self._stopper = EarlyStopper(early_stop, manifest.get("monitor")) if early_stop else None
        self._out_file = None
        self._orig_streams = None
        if capture_output and not os.environ.get("SX_OUTPUT_CAPTURED"):
            self._out_file = open(self.dir / "output.log", "a", encoding="utf-8", buffering=1)
            self._orig_streams = (sys.stdout, sys.stderr)
            sys.stdout = _Tee(sys.stdout, self._out_file)  # type: ignore[assignment]
            sys.stderr = _Tee(sys.stderr, self._out_file)  # type: ignore[assignment]

    # ------------------------------------------------------------- properties
    @property
    def config(self) -> Config:
        """The resolved config (your config + sweep/CLI overrides)."""
        return self._config

    @property
    def seed(self) -> int:
        return self.m["randomness"]["seed"]

    @property
    def name(self) -> str:
        return self.m.get("name") or self.id

    @property
    def summary(self) -> dict:
        return self.m["summary"]

    @property
    def parent(self) -> dict | None:
        return self.m.get("parent")

    def __repr__(self) -> str:
        return f"<sx.Run {self.id} {self.m.get('status')}>"

    # ---------------------------------------------------------------- logging
    def log(self, data: Mapping[str, Any] | None = None, step: int | None = None, **kwargs: Any) -> None:
        """Record metrics: ``sx.log({"train/loss": loss}, step=step)`` or ``sx.log(loss=l)``."""
        values: dict[str, Any] = dict(data or {})
        values.update(kwargs)
        if step is None:
            step = self._auto_step
        step = int(step)
        self._auto_step = step + 1
        clean: dict[str, float] = {}
        nan_keys = []
        for k, v in values.items():
            f = _to_float(v)
            if f is None:
                continue
            clean[k] = f
            if not math.isfinite(f):
                nan_keys.append(k)
        if not clean:
            return
        now = time.time()
        with self._lock:
            self._buf.append(json.dumps({"s": step, "t": round(now, 3), "m": clean}, allow_nan=True))
            summ = self.m["summary"]
            for k, f in clean.items():
                e = summ.get(k)
                if e is None:
                    summ[k] = e = {"last": f, "min": f, "max": f, "step": step, "n": 0, "min_step": step, "max_step": step}
                e["last"], e["step"] = f, step
                e["n"] += 1
                if math.isfinite(f):
                    if not math.isfinite(e["min"]) or f < e["min"]:
                        e["min"], e["min_step"] = f, step
                    if not math.isfinite(e["max"]) or f > e["max"]:
                        e["max"], e["max_step"] = f, step
            trig = self._observe_early_stop(step, clean)
            self._update_best()
            if nan_keys and self.m["outcome"].get("nan_step") is None:
                self.m["outcome"]["nan_step"] = step
                self.m["outcome"]["nan_keys"] = nan_keys
            self._flush(now)
        if nan_keys and self._stop_on_nan:
            raise Diverged(f"non-finite value for {nan_keys} at step {step}")
        if trig and self._stopper.cfg["action"] == "raise":
            raise EarlyStopped(f"early stop at step {trig['step']}: {trig['reason']}")

    def _observe_early_stop(self, step: int, clean: dict) -> dict | None:
        st = self._stopper
        if st is None:
            return None
        trig = st.observe(step, clean)
        if st.metric and not self.m.get("monitor"):
            # no monitor given: watch the val loss, so checkpoints carry it and retention keeps the best one
            self.m["monitor"] = {"metric": st.metric, "mode": st.mode, "auto": True}
        if trig:
            self.m["outcome"]["early_stop"] = st.state()
            self._flush(force=True)
        return trig

    # ------------------------------------------------------------ early stop
    def should_stop(self) -> bool:
        """True once early stopping decided that more training will not help (see ``sx.earlystop``)."""
        return bool(self._stopper and self._stopper.should_stop)

    @property
    def early_stop(self) -> dict | None:
        """The early-stopping state: watched metric, best step, and the trigger once it fired."""
        return self._stopper.state() if self._stopper else None

    def restore_best(self, model: Any = None, optimizer: Any = None, scheduler: Any = None, *, map_location: Any = None,
                     strict: bool = True, **objects: Any) -> int | None:
        """Load the best kept checkpoint of this run into the given objects; returns its step.

        "Best" is the best evaluation of the early-stopping metric (else the monitor).
        Checkpoint every evaluation so that exact step exists; retention keeps it.
        Returns None (and leaves the objects alone) when no checkpoint was kept.
        """
        from .retention import _best_step

        self._flush(force=True)
        kept = [c for c in self.m.get("checkpoints", []) if c.get("kept", True) and (self.dir / c["path"]).exists()]
        if not kept:
            print(f"[sx] restore_best: {self.id} has no checkpoints; keeping the current weights", file=sys.stderr)
            return None
        want = (self._stopper.best_step if self._stopper else None)
        if want is None:
            want = ((self.m.get("outcome") or {}).get("best") or {}).get("step")
        c = next((c for c in kept if c["step"] == want), None)
        if c is None:
            b = _best_step(kept, (self.m.get("monitor") or {}).get("mode", "max"))
            c = next((c for c in kept if c["step"] == b), None) or max(kept, key=lambda c: c["step"])
            if want is not None:
                print(f"[sx] restore_best: no checkpoint at the best step {want}; loaded step {c['step']} instead "
                      "(checkpoint every evaluation to keep the best one)", file=sys.stderr)
        state = load_checkpoint(self.dir / c["path"], map_location=map_location)
        objs = {k: v for k, v in (("model", model), ("optimizer", optimizer), ("scheduler", scheduler)) if v is not None}
        objs.update(objects)
        for k, obj in objs.items():
            if k in state["objects"] and hasattr(obj, "load_state_dict"):
                if k == "model":
                    obj.load_state_dict(state["objects"][k], strict=strict)
                else:
                    obj.load_state_dict(state["objects"][k])
        self.m["outcome"]["restored_best"] = c["step"]
        self._flush(force=True)
        return c["step"]

    def _update_best(self) -> None:
        mon = self.m.get("monitor") or {}
        key, mode = mon.get("metric"), mon.get("mode", "max")
        e = self.m["summary"].get(key) if key else None
        if not e or e["n"] == 0:
            return
        val = e["max"] if mode == "max" else e["min"]
        st = e["max_step"] if mode == "max" else e["min_step"]
        if val is not None and math.isfinite(val):
            self.m["outcome"]["best"] = {"metric": key, "mode": mode, "value": val, "step": st}

    def _flush(self, now: float | None = None, force: bool = False) -> None:
        now = now or time.time()
        with self._lock:
            if self._buf and (force or now - self._last_flush > 1.0 or len(self._buf) > 500):
                with open(self._metrics_path, "a", encoding="utf-8") as f:
                    f.write("\n".join(self._buf) + "\n")
                self._buf.clear()
                self._last_flush = now
            if force or now - self._last_manifest > 5.0:
                self.m["heartbeat"] = now
                self.store.save_manifest(self.m)
                self._last_manifest = now

    def note(self, text: str) -> None:
        """Append a markdown note to this run's notes.md."""
        with open(self.dir / "notes.md", "a", encoding="utf-8") as f:
            f.write(text.rstrip() + "\n\n")

    def tag(self, *tags: str) -> None:
        for t in tags:
            if t not in self.m["tags"]:
                self.m["tags"].append(t)
        self._flush(force=True)

    def track_data(self, name: str, ref: str | os.PathLike, mode: str = "auto") -> dict:
        """Fingerprint a dataset (path or ``hf://org/name@rev``) and attach it to the run."""
        info = capture.hash_data(ref, self.store, mode)
        self.m["data"][name] = info
        self.m["group_key"] = group_key(self.m["config"], self.m.get("benchmark"), [d.get("hash") for d in self.m["data"].values()],
                                        set(self.m.get("group_ignore") or []))
        self._flush(force=True)
        return info

    def device(self, prefer: str | None = None) -> Any:
        """Pick the best torch device (cuda > mps > cpu) and record it."""
        import torch

        if prefer:
            dev = prefer
        elif torch.cuda.is_available():
            dev = "cuda"
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            dev = "mps"
        else:
            dev = "cpu"
        self.m["hardware"]["accelerator"] = dev
        self._flush(force=True)
        return torch.device(dev)

    # ------------------------------------------------------------ checkpoints
    def log_samples(self, loss: Any, **kw: Any) -> Path:
        """Per-sample losses (and inputs / predictions / targets) of an evaluation split; see ``sx.samples``."""
        from . import samples

        return samples.save(self.store, self.id, loss, **kw)

    def checkpoint(self, step: int, model: Any = None, optimizer: Any = None, scheduler: Any = None, *, metric: float | None = None, **objects: Any) -> Path:
        """Save resumable state (weights, optimizer, scheduler, RNG) at ``step``.

        Retention is applied afterwards (keep last N, best, every k-th; never delete
        a checkpoint another run was resumed from).
        """
        objs = {k: v for k, v in (("model", model), ("optimizer", optimizer), ("scheduler", scheduler)) if v is not None}
        objs.update(objects)
        if model is not None and hasattr(model, "named_modules") and not (self.dir / "model.json").exists():
            try:
                from . import modelinfo

                modelinfo.save(self.store, self.id, model)
            except Exception:  # noqa: BLE001 - a summary must never break training
                pass
        state = {
            "step": int(step),
            "run": self.id,
            "rng": get_rng_state(),
            "objects": {k: (v.state_dict() if hasattr(v, "state_dict") else v) for k, v in objs.items()},
            "config": dict(self.m["config"]),
        }
        ck_dir = self.dir / "ckpt"
        ck_dir.mkdir(exist_ok=True)
        path = ck_dir / f"step_{int(step):08d}.pt"
        tmp = path.with_suffix(".tmp")
        try:
            import torch

            torch.save(state, tmp)
        except ImportError:
            with open(tmp, "wb") as f:
                pickle.dump(state, f)
        os.replace(tmp, path)
        if metric is None:
            mon = (self.m.get("monitor") or {}).get("metric")
            e = self.m["summary"].get(mon) if mon else None
            metric = e["last"] if e else None
        rec = {"step": int(step), "path": f"ckpt/{path.name}", "size": path.stat().st_size, "metric": metric, "kept": True, "created": time.time()}
        with self._lock:
            self.m["checkpoints"] = [c for c in self.m["checkpoints"] if c["step"] != int(step)] + [rec]
            self.store.index_checkpoint(self.id, int(step), rec["path"], rec["size"], metric, True)
            from .retention import apply_retention

            apply_retention(self.store, self.m)
            self._flush(force=True)
        return path

    def restore(self, model: Any = None, optimizer: Any = None, scheduler: Any = None, *, map_location: Any = None, strict: bool = True, **objects: Any) -> int:
        """If this run continues another run, load its checkpoint into the given
        objects and restore RNG state. Returns the step to continue from (0 for a
        fresh run)."""
        parent = self.m.get("parent")
        if not parent:
            return 0
        path = self.store.run_dir(parent["run"]) / parent["checkpoint"]
        state = load_checkpoint(path, map_location=map_location)
        objs = {k: v for k, v in (("model", model), ("optimizer", optimizer), ("scheduler", scheduler)) if v is not None}
        objs.update(objects)
        for k, obj in objs.items():
            if k not in state["objects"]:
                continue
            if hasattr(obj, "load_state_dict"):
                if k == "model":
                    obj.load_state_dict(state["objects"][k], strict=strict)
                else:
                    obj.load_state_dict(state["objects"][k])
        if state.get("rng"):
            try:
                set_rng_state(state["rng"])
            except Exception:  # noqa: BLE001 - RNG restore is best-effort across devices
                pass
        self._auto_step = state["step"] + 1
        return state["step"] + 1

    # ----------------------------------------------------------------- finish
    def fail(self, reason: str = "failed", message: str | None = None) -> None:
        """Mark the run as failed/diverged explicitly (e.g. on a custom check)."""
        self.finish(status=reason, error={"type": reason, "message": message or reason})

    def finish(self, status: str | None = None, error: dict | None = None) -> None:
        global _current
        with self._lock:
            if self._finished:
                return
            self._finished = True
            if "sx.diagnostics" in sys.modules:
                sys.modules["sx.diagnostics"].close_for_run(self)
            if status is None:
                status = "finished"
            self.m["status"] = status
            self.m["ended"] = time.time()
            self.m["duration_s"] = round(self.m["ended"] - self.m["created"], 3)
            if error:
                self.m["outcome"]["error"] = error
            if self._stopper is not None:
                es = self._stopper.state()
                trig = es.get("trigger")
                if trig:
                    e = self.m["summary"].get(trig["metric"]) or {}
                    es["evals_after"] = max(0, int(e.get("n", 0)) - trig["eval"])
                    es["stopped"] = es["evals_after"] == 0
                self.m["outcome"]["early_stop"] = es
            self._flush(force=True)
            if status != "killed":
                from .findings import on_finish

                on_finish(self)  # findings.json: what went well/badly in this run (never raises)
            if self._orig_streams:
                sys.stdout, sys.stderr = self._orig_streams
                self._orig_streams = None
            if self._out_file:
                self._out_file.close()
                self._out_file = None
            if self._autosync:
                self._autosync.stop(final=True)  # share the finished run (waits ≤ 30 s)
                self._autosync = None
        with _lock:
            if _current is self:
                _current = None

    def __enter__(self) -> "Run":
        return self

    def __exit__(self, et, ev, tb) -> bool:
        if ev is None:
            self.finish()
        else:
            self.finish(status=classify_exception(ev), error=_error_info(ev))
        return False


# -------------------------------------------------------------------- helpers


def _to_float(v: Any) -> float | None:
    if isinstance(v, bool):
        return float(v)
    if isinstance(v, (int, float)):
        return float(v)
    if hasattr(v, "item"):
        try:
            return float(v.item())
        except (TypeError, ValueError, RuntimeError):
            return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def classify_exception(e: BaseException) -> str:
    if isinstance(e, KeyboardInterrupt):
        return "killed"
    if isinstance(e, SystemExit):
        return "finished" if e.code in (0, None) else "failed"
    if isinstance(e, Diverged):
        return "diverged"
    if isinstance(e, EarlyStopped):
        return "finished"
    name = type(e).__name__.lower()
    msg = str(e).lower()
    if "outofmemory" in name or "out of memory" in msg or isinstance(e, MemoryError):
        return "oom"
    return "failed"


def _error_info(e: BaseException) -> dict:
    return {
        "type": type(e).__name__,
        "message": str(e)[:2000],
        "traceback": "".join(traceback.format_exception(type(e), e, e.__traceback__))[-8000:],
    }


def load_checkpoint(path: str | Path, map_location: Any = None) -> dict:
    path = Path(path)
    try:
        import torch

        return torch.load(path, map_location=map_location or "cpu", weights_only=False)
    except ImportError:
        with open(path, "rb") as f:
            return pickle.load(f)


def _install_hooks() -> None:
    global _hooks_installed
    if _hooks_installed:
        return
    _hooks_installed = True
    prev_hook = sys.excepthook

    def excepthook(et, ev, tb):  # type: ignore[no-untyped-def]
        run = _current
        if isinstance(ev, EarlyStopped):
            if run is not None and not run._finished:
                run.finish()
            print(f"[sx] {ev}", file=sys.stderr)
            return
        if run is not None and not run._finished:
            run.finish(status=classify_exception(ev), error=_error_info(ev))
        prev_hook(et, ev, tb)

    sys.excepthook = excepthook

    def at_exit() -> None:
        run = _current
        if run is not None and not run._finished:
            run.finish()

    atexit.register(at_exit)

    if threading.current_thread() is threading.main_thread():
        try:
            if signal.getsignal(signal.SIGTERM) in (signal.SIG_DFL, None):

                def on_term(signum, frame):  # type: ignore[no-untyped-def]
                    run = _current
                    if run is not None and not run._finished:
                        run.finish(status="killed", error={"type": "SIGTERM", "message": "terminated"})
                    raise SystemExit(128 + signum)

                signal.signal(signal.SIGTERM, on_term)
        except (ValueError, OSError):  # pragma: no cover - not in main interpreter
            pass


def _parse_ref(ref: str, store: Store) -> tuple[str, int | None]:
    if "@" in ref:
        r, s = ref.split("@", 1)
        return store.resolve_run(r), int(s)
    return store.resolve_run(ref), None


def resolve_checkpoint(store: Store, run_id: str, step: int | None) -> dict:
    m = store.load_manifest(run_id) or {}
    from .sync import fetch_checkpoint

    kept = [c for c in m.get("checkpoints", []) if (store.run_dir(run_id) / c["path"]).exists() or fetch_checkpoint(store, run_id, c["path"])]
    if not kept:
        raise FileNotFoundError(f"{run_id} has no checkpoints on disk (deleted by retention? pin checkpoints you will reuse: sx pin {run_id})")
    if step is None:
        return max(kept, key=lambda c: c["step"])
    for c in kept:
        if c["step"] == step:
            return c
    raise FileNotFoundError(f"{run_id} has no kept checkpoint at step {step}; available: {[c['step'] for c in kept]}")


def use_checkpoint(ref: str, *, store: Store | None = None, map_location: Any = None) -> dict:
    """Load another run's checkpoint as an input (teacher, ensemble member, init).

    ``ref`` is ``run-0012`` (latest kept) or ``run-0012@500``. The step is pinned, so
    retention and sweep pruning never delete it, and the active run (if any) records
    it under ``depends_on`` in its manifest. Returns the loaded checkpoint dict.
    """
    from .retention import set_pinned

    run = current()
    store = store or (run.store if run else None)
    if store is None:
        from .store import get_store
        store = get_store()
    rid, step = _parse_ref(ref, store)
    c = resolve_checkpoint(store, rid, step)
    set_pinned(store, rid, c["step"], True)
    if run is not None:
        deps = run.m.setdefault("depends_on", [])
        if not any(d["run"] == rid and d["step"] == c["step"] for d in deps):
            deps.append({"run": rid, "step": c["step"]})
            run.store.save_manifest(run.m)
    return load_checkpoint(store.run_dir(rid) / c["path"], map_location=map_location)



def init(
    config: Any = None,
    *,
    name: str | None = None,
    benchmark: str | None = None,
    seed: int | None = None,
    deterministic: bool = False,
    tags: list[str] | None = None,
    notes: str | None = None,
    data: Mapping[str, Any] | str | None = None,
    monitor: str | None = None,
    mode: str | None = None,
    resume: str | None = None,
    keep_last: int = 2,
    keep_every: int | None = None,
    keep_best: bool = True,
    stop_on_nan: bool = False,
    early_stop: bool | str | dict | None = True,
    capture_output: bool = True,
    dir: str | Path | None = None,
    kind: str | None = None,
) -> Run:
    """Start recording a run. This is the one line you add to a training script.

    Everything else (git state, environment, hardware, seeds) is captured
    automatically. ``early_stop`` (on by default, see ``sx.earlystop``) makes
    ``sx.should_stop()`` turn True once val loss rises (overfitting) or the watched
    metric plateaus; ``False`` turns it off, a dict tunes it (patience, min_delta, …).
    Settings injected by ``sx run``/``sx sweep``/``sx resume`` via
    environment variables take precedence over the arguments here.
    """
    global _current
    with _lock:
        if _current is not None and not _current._finished:
            _current.finish()
        store = get_store(dir)
        ctx = dict(_context or {})
        env = os.environ

        # ------------------------------------------------ identity & context
        run_id = ctx.get("run_id") or env.get("SX_RUN_ID")
        pre = store.load_manifest(run_id) if run_id else None
        if pre and pre.get("status") not in (None, "queued"):
            pre, run_id = None, None  # stale env var from a parent process
        if not run_id:
            run_id = store.next_id("run")
        sweep_id = ctx.get("sweep") or env.get("SX_SWEEP")
        trial = ctx.get("trial", env.get("SX_TRIAL"))
        kind = ctx.get("kind") or env.get("SX_KIND") or kind or ("trial" if sweep_id else "run")
        benchmark = ctx.get("benchmark") or env.get("SX_BENCHMARK") or benchmark
        resume = ctx.get("resume") or env.get("SX_RESUME") or resume
        rerun_of = ctx.get("rerun_of") or env.get("SX_RERUN_OF")
        extra_tags = ctx.get("tags") or json.loads(env.get("SX_TAGS", "[]"))
        if env.get("SX_SEED") is not None:
            seed = int(env["SX_SEED"])
        if ctx.get("seed") is not None:
            seed = int(ctx["seed"])

        # ------------------------------------------------------------ config
        cfg = normalize(config)
        overrides = dict(env_overrides())
        overrides.update(ctx.get("overrides") or {})
        cfg = apply_overrides(cfg, overrides)
        if seed is None:
            for k in ("seed", "random_seed"):
                if isinstance(cfg.get(k), int):
                    seed = cfg[k]
                    break
        if seed is None:
            seed = random.SystemRandom().randrange(0, 2**31 - 1)
        if "seed" in cfg and cfg["seed"] != seed:
            cfg["seed"] = seed

        # ---------------------------------------------------------- monitor
        bench = _load_benchmark(store, benchmark) if benchmark else None
        sweep = store.load_sweep(sweep_id) if sweep_id else None
        if monitor is None:
            monitor = (sweep or {}).get("metric") or (bench or {}).get("metric")
        if mode is None:
            mode = (sweep or {}).get("mode") or (bench or {}).get("mode") or ("min" if monitor and "loss" in monitor else "max")

        run_dir = store.run_dir(run_id)
        run_dir.mkdir(parents=True, exist_ok=True)

        # ----------------------------------------------------------- parent
        parent = None
        if resume:
            pid_, pstep = _parse_ref(resume, store)
            ck = resolve_checkpoint(store, pid_, pstep)
            parent = {"run": pid_, "step": ck["step"], "checkpoint": ck["path"]}

        hw = capture.detect_hardware()
        dev = capture.register_device(store, hw)
        randomness = seed_everything(seed, deterministic)
        now = time.time()
        m = dict(pre or {})
        m.update(
            {
                "schema": 1,
                "id": run_id,
                "name": name or m.get("name"),
                "kind": kind,
                "status": "running",
                "created": m.get("created") or now,
                "started": now,
                "ended": None,
                "pid": os.getpid(),
                "benchmark": benchmark,
                "tags": sorted(set((tags or []) + list(extra_tags) + list(m.get("tags") or []))),
                "sweep": {"id": sweep_id, "trial": int(trial) if trial is not None else None} if sweep_id else None,
                "parent": parent,
                "rerun_of": rerun_of,
                "command": {
                    "argv": list(sys.argv),
                    "cwd": os.getcwd(),
                    "python": sys.executable,
                    "exec": [sys.executable, *sys.argv] if sys.argv and sys.argv[0] not in ("", "-c") else None,
                    **{k: v for k, v in (m.get("command") or {}).items() if v},
                },
                "code": capture.capture_code(run_dir),
                "env": capture.capture_env(run_dir, store.project_dir),
                "data": {},
                "config": cfg,
                "config_hash": config_hash(cfg),
                "randomness": randomness,
                "hardware": {
                    "device": hw["device"],
                    "device_class": hw["device_class"],
                    "host": hw["host"],
                    "chip": hw.get("chip"),
                    "os": hw.get("os"),
                    "memory_gb": hw.get("memory_gb"),
                    "gpu": dev.get("gpu"),
                    "accelerators": capture.accelerators(),
                    "accelerator": None,
                },
                "monitor": {"metric": monitor, "mode": mode} if monitor else None,
                "retention": {"keep_last": keep_last, "keep_every": keep_every, "keep_best": keep_best},
                "summary": {},
                "outcome": {},
                "checkpoints": [],
            }
        )
        if isinstance(data, (str, os.PathLike)):
            data = {"train": data}
        for dname, ref in (data or {}).items():
            m["data"][dname] = capture.hash_data(ref, store)
        m["group_ignore"] = sorted((bench or {}).get("ignore_keys") or [])
        m["group_key"] = group_key(cfg, benchmark, [d.get("hash") for d in m["data"].values()], set(m["group_ignore"]))
        if notes:
            (run_dir / "notes.md").write_text(notes.rstrip() + "\n", encoding="utf-8")
        from .earlystop import resolve as _resolve_es

        es_cfg = _resolve_es(early_stop)
        m["early_stop"] = es_cfg
        store.save_manifest(m)
        _register_once(store)
        run = Run(store, m, stop_on_nan=stop_on_nan, capture_output=capture_output, early_stop=es_cfg)
        _current = run
        _install_hooks()
        from . import livesync

        run._autosync = livesync.start(run)  # shared workspace: other machines see the run while it trains
        return run


def _register_once(store: Store) -> None:
    """Make the workspace known to the desktop app (cheap: only writes when new)."""
    from .store import global_config, register_workspace

    try:
        if str(store.root) not in (global_config().get("workspaces") or [])[:1]:
            register_workspace(store.root)
    except OSError:
        pass


def _load_benchmark(store: Store, bid: str) -> dict | None:
    from .benchmark import load_benchmark

    try:
        return load_benchmark(store, bid)
    except FileNotFoundError:
        return None


def current() -> Run | None:
    return _current


def _require() -> Run:
    if _current is None:
        raise RuntimeError("no active run: call sx.init() first")
    return _current


def log(data: Mapping[str, Any] | None = None, step: int | None = None, **kwargs: Any) -> None:
    _require().log(data, step, **kwargs)


def log_histogram(tag: str, values: Any, step: int | None = None, bins: int = 40) -> None:
    """Record the distribution of ``values`` (tensor or array) under ``tag`` at ``step``: the app's Histograms tab."""
    import json as _json

    import numpy as _np

    from .diagnostics import histogram

    run = current()
    if run is None:
        raise RuntimeError("sx.log_histogram() needs an active run (sx.init)")
    if not hasattr(values, "detach"):
        import torch

        values = torch.as_tensor(_np.asarray(values, dtype=_np.float32))
    h = histogram(values, bins=bins)
    if h:
        with open(run.dir / "histograms.jsonl", "a", encoding="utf-8") as f:
            f.write(_json.dumps({"iter": None, "step": step, "h": {tag: h}}) + "\n")


def log_model(model: Any, example_input: Any = None) -> Path:
    """Record the model's structure (and output shapes, given an example input) for the app's Architecture tab."""
    from . import modelinfo

    run = current()
    if run is None:
        raise RuntimeError("sx.log_model() needs an active run (sx.init)")
    return modelinfo.save(run.store, run.id, model, example_input)


def log_samples(loss: Any, **kw: Any) -> Path:
    """Per-sample results of the active run (see ``sx.samples``): which inputs it gets most wrong."""
    run = current()
    if run is None:
        raise RuntimeError("sx.log_samples() needs an active run (sx.init)")
    return run.log_samples(loss, **kw)


def checkpoint(step: int, model: Any = None, optimizer: Any = None, scheduler: Any = None, **kw: Any) -> Path:
    return _require().checkpoint(step, model, optimizer, scheduler, **kw)


def restore(model: Any = None, optimizer: Any = None, scheduler: Any = None, **kw: Any) -> int:
    return _require().restore(model, optimizer, scheduler, **kw)


def should_stop() -> bool:
    """True once early stopping fired for the active run: ``if sx.should_stop(): break``."""
    run = current()
    return bool(run and run.should_stop())


def restore_best(model: Any = None, optimizer: Any = None, scheduler: Any = None, **kw: Any) -> int | None:
    """Load the active run's best checkpoint (see ``Run.restore_best``); returns its step or None."""
    return _require().restore_best(model, optimizer, scheduler, **kw)


def finish(status: str | None = None) -> None:
    if _current is not None:
        _current.finish(status)


def device(prefer: str | None = None) -> Any:
    return _require().device(prefer)


def note(text: str) -> None:
    _require().note(text)


def create_queued_run(store: Store, *, kind: str = "run", sweep: str | None = None, trial: int | None = None,
                      command: dict | None = None, config: dict | None = None, tags: list[str] | None = None,
                      benchmark: str | None = None, name: str | None = None) -> dict:
    """Pre-create a run record before launching a subprocess, so that a process
    that dies before calling ``sx.init`` still leaves a (crashed) record behind."""
    run_id = store.next_id("run")
    store.run_dir(run_id).mkdir(parents=True, exist_ok=True)
    now = time.time()
    m = {
        "schema": 1, "id": run_id, "name": name, "kind": kind, "status": "queued", "created": now,
        "benchmark": benchmark, "tags": tags or [], "sweep": {"id": sweep, "trial": trial} if sweep else None,
        "command": command or {}, "config": config or {}, "summary": {}, "outcome": {}, "checkpoints": [],
        "hardware": {}, "code": {}, "randomness": {},
    }
    store.save_manifest(m)
    return m


def mark_crashed(store: Store, run_id: str, status: str = "crashed", message: str | None = None) -> None:
    m = store.load_manifest(run_id)
    if not m or m.get("status") in TERMINAL:
        return
    m["status"] = status
    m["ended"] = time.time()
    m.setdefault("outcome", {})["error"] = {"type": status, "message": message or status}
    store.save_manifest(m)
