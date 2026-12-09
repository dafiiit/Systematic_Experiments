"""Benchmarks: the unit that makes results comparable, and L0–L2 verification."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import yaml

from .store import Store

DEFAULTS: dict[str, Any] = {
    "mode": "max",
    "min_seeds": 5,
    "epsilon": 0.0,
    "confidence": 0.95,
    "description": "",
    "dataset": None,
    "ignore_keys": [],
}

# two-sided 95% t critical values, df = 1..30
_T95 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131,
        2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042]


def benchmark_path(store: Store, bid: str) -> Path:
    return store.root / "benchmarks" / f"{bid}.yaml"


def load_benchmark(store: Store, bid: str) -> dict:
    p = benchmark_path(store, bid)
    if not p.exists():
        raise FileNotFoundError(f"unknown benchmark: {bid} (create it with `sx benchmark create {bid} --metric ...`)")
    spec = {**DEFAULTS, **(yaml.safe_load(p.read_text()) or {})}
    spec["id"] = bid
    return spec


def save_benchmark(store: Store, spec: dict) -> dict:
    spec = {**DEFAULTS, **spec}
    spec.setdefault("created", time.time())
    if not spec.get("metric"):
        raise ValueError("a benchmark needs a main metric, e.g. metric: val/acc")
    benchmark_path(store, spec["id"]).write_text(yaml.safe_dump(spec, sort_keys=False))
    return spec


def list_benchmarks(store: Store) -> list[dict]:
    out = []
    for p in sorted((store.root / "benchmarks").glob("*.yaml")):
        try:
            out.append(load_benchmark(store, p.stem))
        except (yaml.YAMLError, FileNotFoundError):
            continue
    return out


# --------------------------------------------------------------------- statistics


def describe(values: list[float]) -> dict:
    vals = [v for v in values if v is not None and math.isfinite(v)]
    n = len(vals)
    if n == 0:
        return {"n": 0, "mean": None, "std": None, "ci": None, "min": None, "max": None}
    mean = sum(vals) / n
    std = math.sqrt(sum((v - mean) ** 2 for v in vals) / (n - 1)) if n > 1 else 0.0
    t = _T95[min(n - 1, 29) - 1] if n > 1 else float("nan")
    ci = t * std / math.sqrt(n) if n > 1 else None
    return {"n": n, "mean": mean, "std": std, "ci": ci, "min": min(vals), "max": max(vals)}


def run_value(run: dict, metric: str, mode: str) -> float | None:
    e = (run.get("summary") or {}).get(metric)
    if not e:
        return None
    v = e.get("max") if mode == "max" else e.get("min")
    return v if v is not None and math.isfinite(v) else None


def platform_of(run: dict) -> str:
    """A 'platform' is device class + accelerator: Mac MPS and Mac CPU count as two."""
    return f"{run.get('device_class') or 'unknown'}:{run.get('accelerator') or 'default'}"


def verify_group(runs: list[dict], spec: dict) -> dict:
    """Compute the reproducibility level of a group of repetitions of one experiment."""
    metric, mode = spec["metric"], spec.get("mode", "max")
    by_platform: dict[str, list[float]] = {}
    by_seed_platform: dict[tuple, list[float]] = {}
    for r in runs:
        v = run_value(r, metric, mode)
        if v is None:
            continue
        by_platform.setdefault(platform_of(r), []).append(v)
        by_seed_platform.setdefault((platform_of(r), r.get("seed")), []).append(v)
    stats = {p: describe(v) for p, v in by_platform.items()}
    reasons: list[str] = []
    level = "L0"
    total = sum(s["n"] for s in stats.values())
    if total >= 2 or any(r.get("rerun_of") for r in runs):
        level = "L1"
    else:
        reasons.append("re-run the experiment at least once (sx rerun) to reach L1")
    primary = max(stats, key=lambda p: stats[p]["n"]) if stats else None
    min_seeds = int(spec.get("min_seeds", 5))
    eps = float(spec.get("epsilon", 0.0))
    agree: dict[str, bool] = {}
    if primary:
        ps = stats[primary]
        if ps["n"] < min_seeds:
            reasons.append(f"need {min_seeds} seeds on {primary} (have {ps['n']})")
        tol = (ps["ci"] or 0.0) + eps
        for p, s in stats.items():
            if p == primary or s["mean"] is None:
                continue
            agree[p] = abs(s["mean"] - ps["mean"]) <= tol
        if not agree:
            reasons.append("need at least one run on a second platform (other device or accelerator)")
        elif not any(agree.values()):
            reasons.append(f"other platforms disagree beyond ε (tolerance {tol:.4g})")
        if ps["n"] >= min_seeds and any(agree.values()):
            level = "L2"
    bitwise = any(len(v) >= 2 and len(set(v)) == 1 for v in by_seed_platform.values())
    return {"level": level, "platforms": stats, "primary": primary, "agreement": agree, "bitwise_evidence": bitwise, "todo": reasons}


def results(store: Store, bid: str, include_trials: bool = False) -> dict:
    """Leaderboard of experiments (groups of repetitions). One-off sweep trials are
    exploration, not results, so they are hidden unless ``include_trials``."""
    spec = load_benchmark(store, bid)
    metric, mode = spec["metric"], spec.get("mode", "max")
    runs = store.query_runs("benchmark=? AND status='finished'", (bid,))
    groups: dict[str, list[dict]] = {}
    for r in runs:
        groups.setdefault(r.get("group_key") or r["id"], []).append(r)
    out = []
    for gk, rs in groups.items():
        if not include_trials and all((r.get("kind") or "run") == "trial" for r in rs):
            continue
        ver = verify_group(rs, spec)
        prim = ver["platforms"].get(ver["primary"]) if ver["primary"] else None
        rep = max(rs, key=lambda r: r.get("created") or 0)
        names = [r.get("name") for r in rs if r.get("name")]
        label = max(set(names), key=names.count) if names else rep["id"]
        out.append({
            "group": gk,
            "name": label,
            "config": rep.get("config"),
            "runs": [r["id"] for r in rs],
            "kinds": sorted({r.get("kind") or "run" for r in rs}),
            "commits": sorted({(r.get("commit_sha") or "")[:8] for r in rs if r.get("commit_sha")}),
            "mean": prim["mean"] if prim else None,
            "std": prim["std"] if prim else None,
            "ci": prim["ci"] if prim else None,
            "n": sum(s["n"] for s in ver["platforms"].values()),
            **ver,
        })
    rev = mode == "max"
    out.sort(key=lambda g: (g["mean"] is None, -(g["mean"] or 0) if rev else (g["mean"] or 0)))
    return {"benchmark": spec, "groups": out, "pareto": pareto(store, spec)}


def quality_value(rec: dict, spec: dict) -> float | None:
    q = rec.get("quality") or {}
    key = spec.get("eval_metric") or spec["metric"]
    for k in (key, key.split("/")[-1]):
        if k in q and q[k] is not None:
            return float(q[k])
    return None


def pareto(store: Store, spec: dict) -> dict:
    """Quality vs. latency per device class, with the Pareto-optimal points flagged."""
    evals = store.list_evals("benchmark=?", (spec["id"],))
    mode = spec.get("mode", "max")
    per: dict[str, list[dict]] = {}
    for e in evals:
        q = quality_value(e, spec)
        lat = (e.get("speed") or {}).get("latency_ms_p50")
        if q is None or lat is None:
            continue
        per.setdefault(e.get("device_class") or "unknown", []).append({
            "eval": e["id"], "run": e.get("run"), "step": e.get("step"), "quality": q, "latency_ms": lat,
            "runtime": (e.get("runtime") or {}).get("name"), "accelerator": (e.get("runtime") or {}).get("accelerator"),
            "energy_j": (e.get("energy") or {}).get("j_per_inference"), "memory_mb": (e.get("memory") or {}).get("peak_mb"),
            "params": (e.get("model") or {}).get("params"),
        })
    for pts in per.values():
        for p in pts:
            better_q = (lambda a, b: a >= b) if mode == "max" else (lambda a, b: a <= b)
            strictly = (lambda a, b: a > b) if mode == "max" else (lambda a, b: a < b)
            p["pareto"] = not any(
                o is not p and better_q(o["quality"], p["quality"]) and o["latency_ms"] <= p["latency_ms"]
                and (strictly(o["quality"], p["quality"]) or o["latency_ms"] < p["latency_ms"])
                for o in pts
            )
    return per
