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
        arch: {type: arch, init: <genome or list>, max_params: 5e6, in: [1, 96, 96], out: 30}
        momentum: {type: float, low: 0.8, high: 0.99, when: {opt: sgd}}   # conditional

    ``arch`` is a network genome (sx.arch): proposers mutate and search it like
    any other parameter. ``when`` makes a parameter active only if the named
    parameters take the given value(s); inactive parameters are set to None.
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
            elif t == "arch":
                out[k] = {"type": "arch", **{x: v[x] for x in ("init", "max_params", "in", "out", "types") if x in v}}
                out[k].setdefault("in", [1, 96, 96])
                out[k].setdefault("out", 1)
            else:
                raise ValueError(f"unknown parameter type for {k}: {t}")
        else:
            out[k] = {"type": "fixed", "value": v}
        if isinstance(v, dict) and v.get("when"):
            out[k]["when"] = {c: (w if isinstance(w, list) else [w]) for c, w in v["when"].items()}
    return out


def apply_conditions(space: dict, params: dict) -> dict:
    """Set parameters whose ``when`` condition does not hold to None (inactive)."""
    out = dict(params)
    for _ in range(3):  # conditions may chain
        for k, p in space.items():
            w = p.get("when")
            if w and any(out.get(c) not in vals for c, vals in w.items()):
                out[k] = None
    return out


def _config_value(config: dict, key: str) -> Any:
    """Raw (unflattened) value of a dotted key: arch genomes stay whole dicts."""
    if key in config:
        return config[key]
    cur: Any = config
    for part in key.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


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
    if t == "arch":
        init = p.get("init")
        return list(init) if isinstance(init, list) else [init]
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
    if t == "arch":  # random architecture: a few random edits of a start genome, or a fresh random one
        from . import arch

        if p.get("init") and rng.random() < 0.5:
            g = arch.initial(p, rng)
            for _ in range(rng.randint(1, 3)):
                m = arch.random_mutation(g, rng, p.get("max_params"))
                g = m[0] if m else g
            return g
        return arch.random_genome(rng, arch.spec_of(p))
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
        "keep_checkpoints": _keep_k(spec.get("keep_checkpoints", 3)),
        "seed": int(spec.get("seed", 0)),
        "command": cmd,
        "cwd": spec.get("cwd") or os.getcwd(),
        "space": space,
        "warm_start": spec.get("warm_start") or [],
        "n_init": int(spec.get("n_init", 3)),
        "options": spec.get("options") or {},
        "group": spec.get("group"),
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
        sp = sweep.get("space") or {}
        r["params"] = {k: (_config_value(r.get("config") or {}, k) if sp[k].get("type") == "arch" else flat.get(k)) for k in sp}
        r["objective"] = obj
        r["final"] = e.get("last") if e else None
        out.append(r)
    return out


# ----------------------------------------------------------------------- samplers


class _Suggester:
    """Picks trial parameters: grid enumeration or a proposer (see sx.proposers)."""

    ALIASES = {"optuna": "tpe", "bayes": "gp-ei", "gp": "gp-ei", "ts": "thompson"}

    def __init__(self, store: Store, sweep: dict):
        from .proposers import PROPOSERS

        self.store, self.sweep = store, sweep
        self.space = sweep["space"]
        self.strategy = self.ALIASES.get(sweep["strategy"], sweep["strategy"])
        if self.strategy != "grid" and self.strategy not in PROPOSERS:
            raise ValueError(f"unknown strategy {sweep['strategy']!r}; available: grid, {', '.join(sorted(PROPOSERS))}")
        self._lock = threading.Lock()
        self.info: dict[int, dict] = {}

    def history(self) -> list[dict]:
        hist = []
        for sid in [*self.sweep.get("warm_start", []), self.sweep["id"]]:
            for t in sweep_trials(self.store, sid):
                if t.get("status") == "killed":
                    continue
                hist.append({"id": t["id"], "params": t["params"], "objective": t["objective"], "status": t.get("status"), "sweep": sid})
        return hist

    def suggest(self, n: int) -> dict:
        from .proposers import PROPOSERS, Context

        with self._lock:
            if self.strategy == "grid":
                keys = list(self.space)
                combos = itertools.product(*[_grid_values(self.space[k]) for k in keys])
                params = dict(zip(keys, next(itertools.islice(combos, n, None))))
                info = {"method": "grid"}
            else:
                hist = self.history()
                ctx = Context(
                    space=self.space, history=hist, mode=self.sweep.get("mode", "max"),
                    rng=random.Random(f"{self.sweep.get('seed', 0)}-{self.sweep['id']}-{n}-{self.strategy}"),
                    n_init=int(self.sweep.get("n_init", 3)), options=self.sweep.get("options") or {},
                    store=self.store, seed=int(self.sweep.get("seed", 0)), trial=n,
                )
                params, info = PROPOSERS[self.strategy](ctx)
                params = dict(params)
                info = {**info, "history_size": len([h for h in hist if h.get("status") not in ("running", "queued")])}
            for k, p in self.space.items():
                if p["type"] == "fixed":
                    params[k] = p["value"]
            params = apply_conditions(self.space, params)
            self.info[n] = info
            return params

    def tell(self, n: int, objective: float | None) -> None:  # proposers are stateless
        return None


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
    counted = [t for t in existing if t.get("status") != "killed"]  # interrupted trials are re-run, not counted
    todo = list(range(start, start + max(0, sweep["budget"] - len(counted))))
    if not todo:
        return []
    sug = _Suggester(store, sweep)
    sweep["status"] = "running"
    store.save_sweep(sweep)
    results: list[dict] = []

    def one(n: int) -> dict:
        params = sug.suggest(n)
        info = sug.info.get(n)
        if fn is not None:
            m = _run_inprocess(store, sweep, n, params, fn, proposal=info)
        else:
            from .launch import launch

            if not sweep.get("command"):
                raise ValueError("sweep has no command; pass fn= or set command in the spec")
            m = launch(
                store, list(sweep["command"]), cwd=sweep.get("cwd"), kind="trial", overrides=params, sweep=sweep_id,
                trial=n, benchmark=sweep.get("benchmark"), timeout=sweep.get("timeout"), stream=stream,
            )
        obj = _objective(m, sweep)
        if info is not None:
            m2 = store.load_manifest(m["id"]) or m
            m2["proposal"] = info
            store.save_manifest(m2)
            m = m2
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


def _run_inprocess(store: Store, sweep: dict, n: int, params: dict, fn: Callable, proposal: dict | None = None) -> dict:
    q = run_mod.create_queued_run(store, kind="trial", sweep=sweep["id"], trial=n, benchmark=sweep.get("benchmark"), config=params)
    if proposal is not None:
        q["proposal"] = proposal
        store.save_manifest(q)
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
        if isinstance(e, (KeyboardInterrupt, SystemExit)):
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


def _keep_k(v) -> int | None:
    """Sweep checkpoint retention: top-k trials keep checkpoints; None (or <= 0) keeps every trial's."""
    return None if v is None or int(v) <= 0 else int(v)


def prune_sweep_checkpoints(store: Store, sweep_id: str) -> int:
    from .retention import apply_retention

    sweep = store.load_sweep(sweep_id) or {}
    k = _keep_k(sweep.get("keep_checkpoints", 3))
    if k is None:
        return 0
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
                 keep_checkpoints: int | None = 3, seed: int = 0, warm_start: list[str] | None = None, id: str | None = None,
                 store: Store | None = None, **extra: Any):
        self.store = store or get_store()
        if id:
            self.id = self.store.resolve_sweep(id)
        else:
            spec = dict(space=space, metric=metric, mode=mode, strategy=strategy, budget=budget, name=name, benchmark=benchmark,
                        command=command, keep_checkpoints=keep_checkpoints, seed=seed, warm_start=warm_start or [], **extra)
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
             "error": None, "proposal": (store.load_manifest(t["id"]) or {}).get("proposal")}
            for t in trials
        ],
    }


def compare(store: Store, sweep_ids: list[str]) -> dict:
    """Best-so-far curves of several sweeps (e.g. one per proposer on the same space).

    Trials inherited via ``warm_start`` count as the shared starting point, so the
    x axis is "experiments run in total" and every method starts from the same
    knowledge.
    """
    out = []
    for sid in sweep_ids:
        sw = store.load_sweep(sid)
        if not sw:
            continue
        mode = sw.get("mode", "max")
        better = (lambda a, b: a > b) if mode == "max" else (lambda a, b: a < b)
        seq = []
        for w in sw.get("warm_start") or []:
            seq += [(t, True) for t in sweep_trials(store, w)]
        seq += [(t, False) for t in sweep_trials(store, sid)]
        best = None
        curve = []
        for i, (t, shared) in enumerate(seq):
            if t.get("status") in ("running", "queued", "killed"):
                continue
            o = t["objective"]
            if o is not None and (best is None or better(o, best)):
                best = o
            prop = None if shared else (store.load_manifest(t["id"]) or {}).get("proposal")
            curve.append({"n": len(curve) + 1, "id": t["id"], "objective": o, "best": best, "shared": shared, "status": t.get("status"),
                          "pred_mean": (prop or {}).get("pred_mean"), "pred_low": (prop or {}).get("pred_low"), "pred_high": (prop or {}).get("pred_high")})
        own = [c for c in curve if not c["shared"]]
        pred = [c for c in own if c["pred_mean"] is not None and c["objective"] is not None]
        calib = None
        if pred:
            inside = sum(1 for c in pred if (c["pred_low"] or -math.inf) <= c["objective"] <= (c["pred_high"] or math.inf))
            err = sum(abs(c["pred_mean"] - c["objective"]) for c in pred) / len(pred)
            calib = {"n": len(pred), "mae": err, "coverage_1sd": inside / len(pred)}
        out.append({"id": sid, "name": sw.get("name"), "strategy": sw.get("strategy"), "group": sw.get("group"), "mode": mode,
                    "metric": sw.get("metric"), "status": sw.get("status"), "shared": len(curve) - len(own), "trials": len(own),
                    "best": best, "curve": curve, "calibration": calib})
    return {"sweeps": out}
