"""Sweeps: hyperparameter searches whose every trial (including failures) is kept
as durable, queryable knowledge about a dataset/benchmark."""

from __future__ import annotations

import itertools
import math
import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

import yaml

from . import run as run_mod
from .config import Config, flatten
from .store import Store, get_store

FAILED = {"failed", "diverged", "oom", "crashed", "timeout", "killed"}


# ------------------------------------------------------------------- search space


def parse_space(space: dict) -> dict[str, dict]:
    """Normalize the search space. Supported forms per parameter::

        lr: {type: float, low: 1e-5, high: 1e-1, log: true}
        layers: {type: int, low: 1, high: 4}
        opt: {type: choice, values: [adam, sgd]}     # or simply: opt: [adam, sgd]
        epochs: 10                                    # fixed
    """
    out = {}
    for k, v in flatten_space(space).items():
        if isinstance(v, list):
            out[k] = {"type": "choice", "values": v}
        elif isinstance(v, dict) and "type" in v:
            t = v["type"]
            if t in ("float", "uniform", "loguniform"):
                out[k] = {"type": "float", "low": float(v["low"]), "high": float(v["high"]), "log": bool(v.get("log", t == "loguniform"))}
                if "values" in v:
                    out[k]["values"] = v["values"]
                if "num" in v:
                    out[k]["num"] = int(v["num"])
            elif t == "int":
                out[k] = {"type": "int", "low": int(v["low"]), "high": int(v["high"]), "log": bool(v.get("log", False)), "step": int(v.get("step", 1))}
            elif t in ("choice", "categorical"):
                out[k] = {"type": "choice", "values": list(v["values"])}
            elif t == "fixed":
                out[k] = {"type": "fixed", "value": v["value"]}
            else:
                raise ValueError(f"unknown parameter type for {k}: {t}")
        else:
            out[k] = {"type": "fixed", "value": v}
    return out


def flatten_space(space: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in space.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict) and "type" not in v:
            out.update(flatten_space(v, key + "."))
        else:
            out[key] = v
    return out


def _grid_values(p: dict) -> list:
    t = p["type"]
    if t == "fixed":
        return [p["value"]]
    if t == "choice":
        return p["values"]
    if t == "int":
        return list(range(p["low"], p["high"] + 1, p.get("step", 1)))
    if "values" in p:
        return p["values"]
    n = p.get("num", 5)
    if p["log"]:
        a, b = math.log10(p["low"]), math.log10(p["high"])
        return [10 ** (a + (b - a) * i / (n - 1)) for i in range(n)]
    return [p["low"] + (p["high"] - p["low"]) * i / (n - 1) for i in range(n)]


def _sample(p: dict, rng: random.Random) -> Any:
    t = p["type"]
    if t == "fixed":
        return p["value"]
    if t == "choice":
        return rng.choice(p["values"])
    if t == "int":
        if p.get("log"):
            return int(round(math.exp(rng.uniform(math.log(p["low"]), math.log(p["high"])))))
        return rng.randrange(p["low"], p["high"] + 1, p.get("step", 1))
    if p["log"]:
        return math.exp(rng.uniform(math.log(p["low"]), math.log(p["high"])))
    return rng.uniform(p["low"], p["high"])


# ---------------------------------------------------------------------- sweep CRUD


def create_sweep(store: Store, spec: dict | str | Path) -> dict:
    if not isinstance(spec, dict):
        spec = yaml.safe_load(Path(spec).read_text())
    spec = dict(spec)
    if not spec.get("space"):
        raise ValueError("sweep spec needs a 'space'")
    space = parse_space(spec["space"])
    if not spec.get("metric") and spec.get("benchmark"):
        from .benchmark import load_benchmark

        b = load_benchmark(store, spec["benchmark"])
        spec.setdefault("metric", b["metric"])
        spec.setdefault("mode", b["mode"])
    if not spec.get("metric"):
        raise ValueError("sweep spec needs a 'metric' (or a benchmark that defines one)")
    sid = store.next_id("sweep")
    cmd = spec.get("command")
    if isinstance(cmd, str):
        import shlex

        cmd = shlex.split(cmd)
    sweep = {
        "id": sid,
        "name": spec.get("name") or sid,
        "benchmark": spec.get("benchmark"),
        "metric": spec["metric"],
        "mode": spec.get("mode", "max"),
        "strategy": spec.get("strategy", "random"),
        "budget": int(spec.get("budget", 20)),
        "parallel": int(spec.get("parallel", 1)),
        "timeout": spec.get("timeout"),
        "keep_checkpoints": int(spec.get("keep_checkpoints", 3)),
        "seed": int(spec.get("seed", 0)),
        "command": cmd,
        "cwd": spec.get("cwd") or os.getcwd(),
        "space": space,
        "warm_start": spec.get("warm_start") or [],
        "description": spec.get("description", ""),
        "status": "created",
        "created": time.time(),
    }
    if sweep["strategy"] == "grid":
        total = math.prod(len(_grid_values(p)) for p in space.values())
        sweep["budget"] = min(sweep["budget"], total) if spec.get("budget") else total
    store.save_sweep(sweep)
    return sweep


def sweep_trials(store: Store, sweep_id: str) -> list[dict]:
    sweep = store.load_sweep(sweep_id) or {}
    metric, mode = sweep.get("metric"), sweep.get("mode", "max")
    out = []
    for r in store.query_runs("sweep=?", (sweep_id,), order="trial ASC, created ASC"):
        e = (r.get("summary") or {}).get(metric) if metric else None
        obj = None
        if e and r.get("status") == "finished":
            v = e.get("max") if mode == "max" else e.get("min")
            obj = v if v is not None and math.isfinite(v) else None
        flat = flatten(r.get("config") or {})
        r["params"] = {k: flat.get(k) for k in (sweep.get("space") or {})}
        r["objective"] = obj
        r["final"] = e.get("last") if e else None
        out.append(r)
    return out


# ----------------------------------------------------------------------- samplers


class _Suggester:
    def __init__(self, store: Store, sweep: dict):
        self.store, self.sweep = store, sweep
        self.space = sweep["space"]
        self.strategy = sweep["strategy"]
        self._lock = threading.Lock()
        self._study = None
        self._pending: dict[int, Any] = {}
        if self.strategy in ("tpe", "optuna", "bayes"):
            self._init_optuna()

    def _dists(self):
        import optuna.distributions as D

        d = {}
        for k, p in self.space.items():
            if p["type"] == "float":
                d[k] = D.FloatDistribution(p["low"], p["high"], log=p["log"])
            elif p["type"] == "int":
                d[k] = D.IntDistribution(p["low"], p["high"], log=p.get("log", False), step=1 if p.get("log") else p.get("step", 1))
            elif p["type"] == "choice":
                d[k] = D.CategoricalDistribution(p["values"])
        return d

    def _init_optuna(self) -> None:
        try:
            import optuna
        except ImportError as e:  # pragma: no cover
            raise RuntimeError("strategy 'tpe' needs optuna: pip install optuna") from e
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        direction = "maximize" if self.sweep.get("mode", "max") == "max" else "minimize"
        self._study = optuna.create_study(direction=direction, sampler=optuna.samplers.TPESampler(seed=self.sweep.get("seed", 0)))
        dists = self._dists()
        # warm start: past trials of this sweep and of the listed sweeps
        for sid in [self.sweep["id"], *self.sweep.get("warm_start", [])]:
            for t in sweep_trials(self.store, sid):
                params = {k: t["params"].get(k) for k in dists}
                if any(v is None for v in params.values()):
                    continue
                try:
                    for k, v in params.items():
                        if not dists[k]._contains(dists[k].to_internal_repr(v)):
                            raise ValueError
                except (ValueError, TypeError):
                    continue
                state = optuna.trial.TrialState.COMPLETE if t["objective"] is not None else optuna.trial.TrialState.FAIL
                if t.get("status") in ("running", "queued"):
                    continue
                self._study.add_trial(optuna.trial.create_trial(params=params, distributions=dists, value=t["objective"], state=state))

    def suggest(self, n: int) -> dict:
        with self._lock:
            if self._study is not None:
                tr = self._study.ask(self._dists())
                self._pending[n] = tr
                params = dict(tr.params)
            elif self.strategy == "grid":
                keys = list(self.space)
                combos = itertools.product(*[_grid_values(self.space[k]) for k in keys])
                params = dict(zip(keys, next(itertools.islice(combos, n, None))))
            else:
                rng = random.Random(f"{self.sweep.get('seed', 0)}-{n}")
                params = {k: _sample(p, rng) for k, p in self.space.items() if p["type"] != "fixed"}
            for k, p in self.space.items():
                if p["type"] == "fixed":
                    params[k] = p["value"]
            return params

    def tell(self, n: int, objective: float | None) -> None:
        if self._study is None:
            return
        import optuna

        with self._lock:
            tr = self._pending.pop(n, None)
            if tr is None:
                return
            if objective is None:
                self._study.tell(tr, state=optuna.trial.TrialState.FAIL)
            else:
                self._study.tell(tr, objective)


# ------------------------------------------------------------------------- runner


def run_sweep(
    store: Store | None,
    sweep_id: str,
    fn: Callable[[Config], Any] | None = None,
    *,
    budget: int | None = None,
    parallel: int | None = None,
    stream: bool = False,
    on_trial: Callable[[dict], None] | None = None,
) -> list[dict]:
    """Execute the remaining trials of a sweep.

    With ``fn`` trials run in-process (``fn(params)`` must call ``sx.init``);
    otherwise the sweep's ``command`` is launched once per trial.
    """
    store = store or get_store()
    sweep = store.load_sweep(sweep_id)
    if not sweep:
        raise KeyError(sweep_id)
    if budget is not None:
        sweep["budget"] = int(budget)
    parallel = int(parallel or sweep.get("parallel", 1))
    existing = sweep_trials(store, sweep_id)
    start = max([t.get("trial") or 0 for t in existing] + [-1]) + 1
    todo = list(range(start, start + max(0, sweep["budget"] - len(existing))))
    if not todo:
        return []
    sug = _Suggester(store, sweep)
    sweep["status"] = "running"
    store.save_sweep(sweep)
    results: list[dict] = []

    def one(n: int) -> dict:
        params = sug.suggest(n)
        if fn is not None:
            m = _run_inprocess(store, sweep, n, params, fn)
        else:
            from .launch import launch

            if not sweep.get("command"):
                raise ValueError("sweep has no command; pass fn= or set command in the spec")
            m = launch(
                store, list(sweep["command"]), cwd=sweep.get("cwd"), kind="trial", overrides=params, sweep=sweep_id,
                trial=n, benchmark=sweep.get("benchmark"), timeout=sweep.get("timeout"), stream=stream,
            )
        obj = _objective(m, sweep)
        sug.tell(n, obj)
        rec = {"id": m["id"], "trial": n, "status": m.get("status"), "objective": obj, "params": params}
        if on_trial:
            on_trial(rec)
        return rec

    try:
        if fn is not None or parallel <= 1:
            for n in todo:
                results.append(one(n))
        else:
            with ThreadPoolExecutor(parallel) as ex:
                results = list(ex.map(one, todo))
    finally:
        sweep = store.load_sweep(sweep_id) or sweep
        sweep["status"] = "finished"
        sweep["finished"] = time.time()
        store.save_sweep(sweep)
        prune_sweep_checkpoints(store, sweep_id)
    return results


def _objective(m: dict, sweep: dict) -> float | None:
    if m.get("status") != "finished":
        return None
    e = (m.get("summary") or {}).get(sweep["metric"])
    if not e:
        return None
    v = e.get("max") if sweep.get("mode", "max") == "max" else e.get("min")
    return v if v is not None and math.isfinite(v) else None


def _run_inprocess(store: Store, sweep: dict, n: int, params: dict, fn: Callable) -> dict:
    q = run_mod.create_queued_run(store, kind="trial", sweep=sweep["id"], trial=n, benchmark=sweep.get("benchmark"), config=params)
    prev = run_mod._context
    run_mod._context = {"run_id": q["id"], "sweep": sweep["id"], "trial": n, "kind": "trial", "overrides": params, "benchmark": sweep.get("benchmark")}
    try:
        fn(Config.wrap(_unflatten(params)))
        cur = run_mod.current()
        if cur is not None and cur.id == q["id"]:
            cur.finish()
    except BaseException as e:  # noqa: BLE001 - every failure is data
        cur = run_mod.current()
        if cur is not None and cur.id == q["id"]:
            cur.finish(status=run_mod.classify_exception(e), error=run_mod._error_info(e))
        else:
            run_mod.mark_crashed(store, q["id"], run_mod.classify_exception(e), f"{type(e).__name__}: {e}")
        if isinstance(e, KeyboardInterrupt):
            raise
    finally:
        run_mod._context = prev
    m = store.load_manifest(q["id"]) or q
    if m.get("status") in ("queued", "running"):
        run_mod.mark_crashed(store, q["id"], "crashed", "trial function returned without calling sx.init()")
        m = store.load_manifest(q["id"]) or m
    return m


def _unflatten(flat: dict) -> dict:
    out: dict = {}
    for k, v in flat.items():
        cur = out
        parts = k.split(".")
        for p in parts[:-1]:
            cur = cur.setdefault(p, {})
        cur[parts[-1]] = v
    return out


def prune_sweep_checkpoints(store: Store, sweep_id: str) -> int:
    from .retention import apply_retention

    sweep = store.load_sweep(sweep_id) or {}
    k = int(sweep.get("keep_checkpoints", 3))
    trials = sweep_trials(store, sweep_id)
    ranked = sorted([t for t in trials if t["objective"] is not None], key=lambda t: t["objective"], reverse=sweep.get("mode", "max") == "max")
    keep = {t["id"] for t in ranked[:k]}
    deleted = 0
    for t in trials:
        if t["id"] in keep:
            continue
        m = store.load_manifest(t["id"])
        if m and m.get("checkpoints") and m.get("status") not in ("running", "queued"):
            steps = apply_retention(store, m, keep_none=True)
            if steps:
                store.save_manifest(m)
                deleted += len(steps)
    return deleted


class Sweep:
    """Python API: ``sx.Sweep(space=..., metric="val/acc").run(train, budget=50)``."""

    def __init__(self, space: dict | None = None, *, metric: str | None = None, mode: str = "max", strategy: str = "random",
                 budget: int = 20, name: str | None = None, benchmark: str | None = None, command: Any = None,
                 keep_checkpoints: int = 3, seed: int = 0, warm_start: list[str] | None = None, id: str | None = None,
                 store: Store | None = None):
        self.store = store or get_store()
        if id:
            self.id = self.store.resolve_sweep(id)
        else:
            spec = dict(space=space, metric=metric, mode=mode, strategy=strategy, budget=budget, name=name, benchmark=benchmark,
                        command=command, keep_checkpoints=keep_checkpoints, seed=seed, warm_start=warm_start or [])
            self.id = create_sweep(self.store, {k: v for k, v in spec.items() if v is not None})["id"]

    def run(self, fn: Callable[[Config], Any] | None = None, budget: int | None = None, parallel: int | None = None) -> list[dict]:
        return run_sweep(self.store, self.id, fn, budget=budget, parallel=parallel)

    def report(self) -> dict:
        return report(self.store, self.id)

    def best(self, k: int = 1) -> list[dict]:
        return self.report()["best"][:k]


# ------------------------------------------------------------------------- report


def _bins(vals: list[float], log: bool, k: int = 5) -> list[tuple[float, float]]:
    xs = sorted(v for v in vals if v is not None and isinstance(v, (int, float)))
    if not xs:
        return []
    lo, hi = xs[0], xs[-1]
    if lo == hi:
        return [(lo, hi)]
    if log and lo > 0:
        a, b = math.log10(lo), math.log10(hi)
        edges = [10 ** (a + (b - a) * i / k) for i in range(k + 1)]
    else:
        edges = [lo + (hi - lo) * i / k for i in range(k + 1)]
    return [(edges[i], edges[i + 1]) for i in range(k)]


def _bin_of(v: Any, bins: list[tuple[float, float]]) -> int | None:
    if not isinstance(v, (int, float)) or isinstance(v, bool):
        return None
    for i, (a, b) in enumerate(bins):
        if a <= v <= b if i == len(bins) - 1 else a <= v < b:
            return i
    return None


def _groups(trials: list[dict], key: str, p: dict) -> tuple[list[str], list[int | None]]:
    if p["type"] in ("float", "int") and len({t["params"].get(key) for t in trials}) > 5:
        bins = _bins([t["params"].get(key) for t in trials], p.get("log", False))
        labels = [f"{_fmt(a)}–{_fmt(b)}" for a, b in bins]
        return labels, [_bin_of(t["params"].get(key), bins) for t in trials]
    values = sorted({repr(t["params"].get(key)) for t in trials})
    return values, [values.index(repr(t["params"].get(key))) for t in trials]


def _fmt(x: float) -> str:
    return f"{x:.3g}"


def _spearman(xs: list[float], ys: list[float]) -> float | None:
    n = len(xs)
    if n < 3:
        return None

    def ranks(v: list[float]) -> list[float]:
        order = sorted(range(n), key=lambda i: v[i])
        r = [0.0] * n
        for rank, i in enumerate(order):
            r[i] = rank
        return r

    rx, ry = ranks(xs), ranks(ys)
    mx, my = sum(rx) / n, sum(ry) / n
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    vx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    vy = math.sqrt(sum((b - my) ** 2 for b in ry))
    return cov / (vx * vy) if vx and vy else None


def report(store: Store, sweep_id: str, top: int = 10) -> dict:
    """What a later user needs: best configs, which params matter, where it fails."""
    sweep = store.load_sweep(sweep_id)
    if not sweep:
        raise KeyError(sweep_id)
    trials = sweep_trials(store, sweep_id)
    space = sweep.get("space") or {}
    tunable = {k: p for k, p in space.items() if p["type"] != "fixed"}
    counts: dict[str, int] = {}
    for t in trials:
        counts[t["status"]] = counts.get(t["status"], 0) + 1
    ok = [t for t in trials if t["objective"] is not None]
    rev = sweep.get("mode", "max") == "max"
    best = sorted(ok, key=lambda t: t["objective"], reverse=rev)[:top]

    # importance: share of objective variance explained by each parameter (eta²)
    importance = {}
    if len(ok) >= 4:
        ys = [t["objective"] for t in ok]
        mean = sum(ys) / len(ys)
        total = sum((y - mean) ** 2 for y in ys) or 1e-12
        for k, p in tunable.items():
            labels, idx = _groups(ok, k, p)
            between = 0.0
            for g in range(len(labels)):
                gy = [y for y, i in zip(ys, idx) if i == g]
                if gy:
                    gm = sum(gy) / len(gy)
                    between += len(gy) * (gm - mean) ** 2
            rho = None
            if p["type"] in ("float", "int"):
                pairs = [(t["params"].get(k), t["objective"]) for t in ok if isinstance(t["params"].get(k), (int, float))]
                if pairs:
                    xs = [math.log10(x) if p.get("log") and x > 0 else x for x, _ in pairs]
                    rho = _spearman(xs, [y for _, y in pairs])
            importance[k] = {"eta2": between / total, "spearman": rho}
        s = sum(v["eta2"] for v in importance.values()) or 1.0
        for v in importance.values():
            v["share"] = v["eta2"] / s

    # failure regions
    failures = []
    nfail_all = sum(1 for t in trials if t["status"] in FAILED)
    base_rate = nfail_all / len(trials) if trials else 0.0
    for k, p in tunable.items():
        done = [t for t in trials if t["status"] not in ("running", "queued")]
        if len(done) < 4:
            break
        labels, idx = _groups(done, k, p)
        for g, lab in enumerate(labels):
            members = [t for t, i in zip(done, idx) if i == g]
            if len(members) < 2:
                continue
            fails = [t for t in members if t["status"] in FAILED]
            rate = len(fails) / len(members)
            if rate >= 0.5 and rate >= base_rate + 0.2:
                kinds: dict[str, int] = {}
                for t in fails:
                    kinds[t["status"]] = kinds.get(t["status"], 0) + 1
                failures.append({"param": k, "range": lab, "failed": len(fails), "total": len(members), "rate": rate, "kinds": kinds,
                                 "text": f"{k} in {lab}: {len(fails)}/{len(members)} trials failed ({', '.join(f'{v} {s}' for s, v in kinds.items())})"})
    failures.sort(key=lambda f: -f["rate"])

    marginals = {
        k: [{"x": t["params"].get(k), "y": t["objective"], "status": t["status"], "id": t["id"]} for t in trials]
        for k in tunable
    }
    return {
        "sweep": sweep,
        "counts": counts,
        "n": len(trials),
        "best": [{"id": t["id"], "trial": t.get("trial"), "objective": t["objective"], "params": t["params"], "duration": (t.get("ended") or 0) - (t.get("created") or 0)} for t in best],
        "importance": dict(sorted(importance.items(), key=lambda kv: -kv[1]["eta2"])),
        "failures": failures,
        "marginals": marginals,
        "trials": [
            {"id": t["id"], "trial": t.get("trial"), "status": t["status"], "objective": t["objective"], "final": t["final"],
             "params": t["params"], "created": t.get("created"), "ended": t.get("ended"), "device": t.get("device"),
             "error": None}
            for t in trials
        ],
    }
