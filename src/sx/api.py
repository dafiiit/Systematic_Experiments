"""Transport-independent JSON API.

``handle(method, path, body)`` is used both by the HTTP server (web app) and by the
stdio sidecar that the Tauri desktop app talks to — one implementation, two
transports, no network port needed for the desktop app.
"""

from __future__ import annotations

import json
import math
import os
import re
import socket
import threading
import time
from pathlib import Path
from typing import Any, Callable
from urllib.parse import parse_qs, urlsplit

from . import __version__
from .benchmark import list_benchmarks, results as bench_results, verify_group, load_benchmark
from .config import flatten
from .store import Store, global_config, read_json, register_workspace

_routes: list[tuple[str, re.Pattern, Callable]] = []


class ApiError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def route(method: str, pattern: str) -> Callable:
    rx = re.compile("^" + re.sub(r"\{(\w+)\}", r"(?P<\1>[^/]+)", pattern) + "$")

    def deco(fn: Callable) -> Callable:
        _routes.append((method, rx, fn))
        return fn

    return deco


class Api:
    def __init__(self, store: Store):
        self.store = store
        self._metric_cache: dict[str, dict] = {}
        self._lock = threading.Lock()

    def handle(self, method: str, path: str, body: Any = None) -> tuple[int, Any]:
        parts = urlsplit(path)
        q = {k: v[-1] for k, v in parse_qs(parts.query).items()}
        for m, rx, fn in _routes:
            if m != method:
                continue
            mt = rx.match(parts.path)
            if mt:
                try:
                    return 200, fn(self, q=q, body=body, **mt.groupdict())
                except ApiError as e:
                    return e.status, {"error": str(e)}
                except KeyError as e:
                    return 404, {"error": f"not found: {e}"}
                except FileNotFoundError as e:
                    return 404, {"error": str(e)}
                except Exception as e:  # noqa: BLE001 - surface errors to the UI
                    import traceback

                    return 500, {"error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()[-4000:]}
        return 404, {"error": f"no route for {method} {parts.path}"}

    # ------------------------------------------------------------- helpers
    def refresh_stale(self, runs: list[dict]) -> None:
        """Mark runs whose process died without finishing as crashed."""
        host = socket.gethostname().split(".")[0]
        for r in runs:
            if r.get("status") != "running" or r.get("host") != host or not r.get("pid"):
                continue
            try:
                os.kill(int(r["pid"]), 0)
                alive = True
            except ProcessLookupError:
                alive = False
            except PermissionError:
                alive = True
            if not alive:
                m = self.store.load_manifest(r["id"])
                if m and m.get("status") == "running" and (m.get("heartbeat") or 0) < time.time() - 10:
                    m["status"] = "crashed"
                    m["ended"] = m.get("heartbeat") or time.time()
                    m.setdefault("outcome", {})["error"] = {"type": "crashed", "message": "process ended without finishing the run"}
                    self.store.save_manifest(m)
                    r["status"] = "crashed"

    def metrics(self, run_id: str) -> dict[str, list]:
        """Incrementally parsed metrics.jsonl (cheap to poll for live runs)."""
        path = self.store.run_dir(run_id) / "metrics.jsonl"
        with self._lock:
            c = self._metric_cache.get(run_id)
            if c is None or not path.exists() or path.stat().st_size < c["offset"]:
                c = {"offset": 0, "data": {}}
            if path.exists():
                size = path.stat().st_size
                if size > c["offset"]:
                    with open(path, "rb") as f:
                        f.seek(c["offset"])
                        chunk = f.read()
                    end = chunk.rfind(b"\n") + 1
                    for line in chunk[:end].splitlines():
                        try:
                            rec = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        for k, v in rec["m"].items():
                            c["data"].setdefault(k, []).append((rec["s"], v, rec.get("t")))
                    c["offset"] += end
            self._metric_cache[run_id] = c
            if len(self._metric_cache) > 2000:
                self._metric_cache.pop(next(iter(self._metric_cache)))
            return c["data"]


def lttb(points: list, n: int) -> list:
    """Largest-Triangle-Three-Buckets downsampling (keeps spikes visible)."""
    pts = [p for p in points if p[1] is not None and isinstance(p[1], (int, float)) and math.isfinite(p[1])]
    if n >= len(pts) or n < 3:
        return pts
    out = [pts[0]]
    every = (len(pts) - 2) / (n - 2)
    a = 0
    for i in range(n - 2):
        s, e = int(i * every) + 1, int((i + 1) * every) + 1
        ns, ne = e, min(int((i + 2) * every) + 1, len(pts))
        avg_x = sum(p[0] for p in pts[ns:ne]) / max(1, ne - ns)
        avg_y = sum(p[1] for p in pts[ns:ne]) / max(1, ne - ns)
        ax, ay = pts[a][0], pts[a][1]
        best, best_area = s, -1.0
        for j in range(s, min(e, len(pts))):
            area = abs((ax - avg_x) * (pts[j][1] - ay) - (ax - pts[j][0]) * (avg_y - ay))
            if area > best_area:
                best, best_area = j, area
        out.append(pts[best])
        a = best
    out.append(pts[-1])
    return out


def _light(r: dict) -> dict:
    keys = ("id", "name", "kind", "status", "benchmark", "sweep", "trial", "parent", "parent_step", "rerun_of", "group_key", "seed",
            "device", "device_class", "accelerator", "host", "commit_sha", "dirty", "created", "updated", "ended", "tags", "best", "best_metric")
    out = {k: r.get(k) for k in keys}
    summ = r.get("summary") or {}
    out["metrics"] = {k: {"last": v.get("last"), "min": v.get("min"), "max": v.get("max")} for k, v in summ.items()}
    out["config"] = r.get("config")
    return out


# =========================================================================== routes


@route("GET", "/api/info")
def info(api: Api, q: dict, body: Any) -> dict:
    cfg = global_config()
    return {
        "version": __version__,
        "workspace": str(api.store.root),
        "project": str(api.store.project_dir),
        "project_name": api.store.project_dir.name,
        "workspaces": [w for w in cfg.get("workspaces", []) if Path(w).exists()],
        "host": socket.gethostname().split(".")[0],
    }


@route("POST", "/api/workspace")
def switch_workspace(api: Api, q: dict, body: Any) -> dict:
    path = Path((body or {}).get("path", "")).expanduser()
    if not path.exists():
        raise ApiError(400, f"path does not exist: {path}")
    root = path if path.name == ".sx" else path / ".sx"
    api.store = Store(root)
    api._metric_cache.clear()
    register_workspace(api.store.root)
    return info(api, {}, None)


@route("GET", "/api/overview")
def overview(api: Api, q: dict, body: Any) -> dict:
    ds = q.get("dataset")
    runs = api.store.query_runs("benchmark=?", (ds,)) if ds else api.store.query_runs()
    api.refresh_stale(runs)
    status: dict[str, int] = {}
    kinds: dict[str, int] = {}
    for r in runs:
        status[r["status"]] = status.get(r["status"], 0) + 1
        kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
    benches = []
    for b in list_benchmarks(api.store):
        if ds and b["id"] != ds:
            continue
        try:
            res = bench_results(api.store, b["id"])
            top = res["groups"][0] if res["groups"] else None
            benches.append({"id": b["id"], "metric": b["metric"], "mode": b["mode"], "groups": len(res["groups"]), "best": top and {k: top[k] for k in ("name", "mean", "std", "n", "level")}})
        except Exception:  # noqa: BLE001
            benches.append({"id": b["id"], "metric": b.get("metric")})
    devices = [read_json(p) for p in sorted((api.store.root / "devices").glob("*.json"))]
    return {
        "counts": {"runs": len(runs), "status": status, "kinds": kinds, "sweeps": len(sweeps(api, {"dataset": ds} if ds else {}, None)["sweeps"]),
                   "evals": len(api.store.list_evals()), "checkpoints_bytes": _ckpt_bytes(api.store)},
        "running": [_light(r) for r in runs if r["status"] == "running"][:20],
        "recent": [_light(r) for r in runs[:12]],
        "benchmarks": benches,
        "sweeps": [s for s in sweeps(api, {"dataset": ds} if ds else {}, None)["sweeps"]][:8],
        "devices": devices,
    }


def _ckpt_bytes(store: Store) -> int:
    with store.db() as con:
        row = con.execute("SELECT COALESCE(SUM(size),0) FROM checkpoints WHERE kept=1").fetchone()
    return int(row[0])


@route("GET", "/api/runs")
def list_runs(api: Api, q: dict, body: Any) -> dict:
    where, params = [], []
    for col in ("kind", "status", "sweep", "benchmark", "device", "group_key"):
        if q.get(col):
            vals = q[col].split(",")
            where.append(f"{col} IN ({','.join('?' * len(vals))})")
            params += vals
    if q.get("q"):
        where.append("(id LIKE ? OR name LIKE ? OR tags LIKE ? OR config LIKE ?)")
        params += [f"%{q['q']}%"] * 4
    runs = api.store.query_runs(" AND ".join(where), tuple(params), limit=int(q.get("limit", 2000)))
    api.refresh_stale(runs)
    return {"runs": [_light(r) for r in runs]}


@route("GET", "/api/runs/{rid}")
def get_run(api: Api, q: dict, body: Any, rid: str) -> dict:
    rid = api.store.resolve_run(rid)
    m = api.store.load_manifest(rid)
    if m is None:
        raise KeyError(rid)
    api.refresh_stale([{"id": rid, "status": m.get("status"), "host": (m.get("hardware") or {}).get("host"), "pid": m.get("pid")}])
    m = api.store.load_manifest(rid) or m
    d = api.store.run_dir(rid)
    cks = {c["step"]: c for c in api.store.checkpoints(rid)}
    for c in m.get("checkpoints", []):
        ic = cks.get(c["step"], {})
        c["pinned"] = bool(ic.get("pinned"))
        c["on_disk"] = (d / c["path"]).exists()
    children = api.store.query_runs("parent=?", (rid,))
    reruns = api.store.query_runs("rerun_of=?", (rid,))
    level = None
    if m.get("benchmark") and m.get("group_key"):
        try:
            spec = load_benchmark(api.store, m["benchmark"])
            group = api.store.query_runs("group_key=? AND status='finished'", (m["group_key"],))
            level = verify_group(group, spec) | {"runs": [g["id"] for g in group]}
        except FileNotFoundError:
            pass
    m["files"] = {"layers": (d / "layers.jsonl").exists() or (d / "layers_report.json").exists(),
                  "arch": _find_genome(m.get("config") or {}) is not None or (d / "model.json").exists(),
                  "samples": (d / "samples").is_dir(),
                  "histograms": (d / "histograms.jsonl").exists()}
    return {
        "manifest": m,
        "notes": (d / "notes.md").read_text(encoding="utf-8") if (d / "notes.md").exists() else "",
        "children": [_light(c) for c in children],
        "reruns": [_light(c) for c in reruns],
        "evals": api.store.list_evals("run_id=?", (rid,)),
        "has_output": (d / "output.log").exists(),
        "has_diff": (d / "code.diff").exists(),
        "metric_keys": sorted(api.metrics(rid).keys()),
        "verification": level,
    }


@route("GET", "/api/runs/{rid}/metrics")
def run_metrics(api: Api, q: dict, body: Any, rid: str) -> dict:
    data = api.metrics(rid)
    keys = q["keys"].split(",") if q.get("keys") else list(data)
    n = int(q.get("max_points", 1000))
    return {"run": rid, "series": {k: lttb(data.get(k, []), n) for k in keys}}


@route("GET", "/api/compare")
def compare(api: Api, q: dict, body: Any) -> dict:
    ids = [i for i in q.get("runs", "").split(",") if i]
    n = int(q.get("max_points", 600))
    keys = q["keys"].split(",") if q.get("keys") else None
    runs, series = [], {}
    configs = {}
    for rid in ids:
        m = api.store.load_manifest(rid)
        if not m:
            continue
        runs.append({"id": rid, "name": m.get("name"), "status": m.get("status"), "seed": (m.get("randomness") or {}).get("seed"),
                     "device": (m.get("hardware") or {}).get("device"), "accelerator": (m.get("hardware") or {}).get("accelerator")})
        configs[rid] = flatten(m.get("config") or {})
        data = api.metrics(rid)
        for k in keys or data.keys():
            series.setdefault(k, {})[rid] = lttb(data.get(k, []), n)
    all_keys = sorted({k for c in configs.values() for k in c})
    diff = {k: {r: configs[r].get(k) for r in configs} for k in all_keys if len({json.dumps(configs[r].get(k), default=str) for r in configs}) > 1}
    same = {k: next(iter(configs.values())).get(k) for k in all_keys if k not in diff} if configs else {}
    return {"runs": runs, "series": series, "config_diff": diff, "config_same": same, "arch": _arch_diff(api, [r["id"] for r in runs])}


def _arch_diff(api: Api, ids: list[str]) -> dict | None:
    """Module-by-module differences between the runs' recorded models (leaf modules, aligned by name)."""
    from . import modelinfo

    infos = {rid: modelinfo.load(api.store, rid) for rid in ids}
    if not any(infos.values()):
        return None
    summary = {}
    cells: dict[str, dict] = {}
    order: list[str] = []
    for rid, info in infos.items():
        if not info:
            summary[rid] = None
            continue
        g = _find_genome((api.store.load_manifest(rid) or {}).get("config") or {})
        summary[rid] = {"type": info["type"], "params": info["params"], "modules": len(info["modules"]) - 1,
                        "describe": __import__("sx.arch", fromlist=["describe"]).describe(g[1]) if g else None}
        for r in info["modules"]:
            if not r["leaf"] or not r["name"]:
                continue
            if r["name"] not in cells:
                cells[r["name"]] = {}
                order.append(r["name"])
            cells[r["name"]][rid] = {"type": r["type"], "extra": r["extra"], "params": r["own"], "shape": r["shape"]}
    sig = lambda c: json.dumps([c["type"], c["extra"], c["params"], c["shape"]]) if c else "-"  # noqa: E731
    diff = [{"name": n, "cells": {rid: cells[n].get(rid) for rid in ids}} for n in order
            if len({sig(cells[n].get(rid)) for rid in ids if infos.get(rid)}) > 1]
    return {"summary": summary, "diff": diff, "same": len(order) - len(diff)}


@route("GET", "/api/runs/{rid}/output")
def run_output(api: Api, q: dict, body: Any, rid: str) -> dict:
    p = api.store.run_dir(rid) / "output.log"
    if not p.exists():
        return {"text": ""}
    n = int(q.get("tail", 200_000))
    size = p.stat().st_size
    with open(p, "rb") as f:
        f.seek(max(0, size - n))
        return {"text": f.read().decode("utf-8", "replace"), "truncated": size > n}


@route("GET", "/api/runs/{rid}/diff")
def run_code_diff(api: Api, q: dict, body: Any, rid: str) -> dict:
    p = api.store.run_dir(rid) / "code.diff"
    return {"text": p.read_text(encoding="utf-8", errors="replace") if p.exists() else ""}


@route("PUT", "/api/runs/{rid}/notes")
def put_notes(api: Api, q: dict, body: Any, rid: str) -> dict:
    p = api.store.run_dir(rid) / "notes.md"
    p.write_text((body or {}).get("text", ""), encoding="utf-8")
    return {"ok": True}


@route("PUT", "/api/runs/{rid}/meta")
def put_meta(api: Api, q: dict, body: Any, rid: str) -> dict:
    m = api.store.load_manifest(rid)
    if not m:
        raise KeyError(rid)
    if "tags" in (body or {}):
        m["tags"] = sorted({str(t) for t in body["tags"] if str(t).strip()})
    if "name" in (body or {}):
        m["name"] = body["name"] or None
    api.store.save_manifest(m)
    return {"ok": True, "tags": m["tags"], "name": m.get("name")}


@route("POST", "/api/runs/{rid}/pin")
def pin(api: Api, q: dict, body: Any, rid: str) -> dict:
    from .retention import set_pinned

    set_pinned(api.store, rid, int(body["step"]), bool(body.get("pinned", True)))
    return {"ok": True}


@route("GET", "/api/diff")
def manifest_diff(api: Api, q: dict, body: Any) -> dict:
    a, b = api.store.load_manifest(q["a"]), api.store.load_manifest(q["b"])
    if not a or not b:
        raise KeyError(q.get("a") if not a else q.get("b"))
    out = {}
    for section in ("config", "code", "hardware", "randomness", "data"):
        fa, fb = flatten(a.get(section) or {}), flatten(b.get(section) or {})
        out[section] = {k: [fa.get(k), fb.get(k)] for k in sorted(set(fa) | set(fb)) if fa.get(k) != fb.get(k) and k not in ("argv",)}
    pa, pb = (a.get("env") or {}).get("packages", {}), (b.get("env") or {}).get("packages", {})
    out["packages"] = {k: [pa.get(k), pb.get(k)] for k in sorted(set(pa) | set(pb)) if pa.get(k) != pb.get(k)}
    out["python"] = [(a.get("env") or {}).get("python"), (b.get("env") or {}).get("python")]
    return out


@route("GET", "/api/lineage")
def lineage(api: Api, q: dict, body: Any) -> dict:
    runs = api.store.query_runs("parent IS NOT NULL OR rerun_of IS NOT NULL OR id IN (SELECT parent FROM runs WHERE parent IS NOT NULL) "
                                "OR id IN (SELECT rerun_of FROM runs WHERE rerun_of IS NOT NULL)")
    nodes = [_light(r) for r in runs]
    edges = [{"from": r["parent"], "to": r["id"], "kind": "resume", "step": r.get("parent_step")} for r in runs if r.get("parent")]
    edges += [{"from": r["rerun_of"], "to": r["id"], "kind": "rerun"} for r in runs if r.get("rerun_of")]
    return {"nodes": nodes, "edges": edges}


@route("GET", "/api/runs/{rid}/layers")
def run_layers(api: Api, q: dict, body: Any, rid: str) -> dict:
    from .diagnostics import read_layer_series

    d = api.store.run_dir(rid)
    data = read_layer_series(d / "layers.jsonl")
    series = data["series"]
    n = int(q.get("max_points", 200))
    if len(series) > n:  # keep first/last, thin the middle evenly
        idx = sorted({round(i * (len(series) - 1) / (n - 1)) for i in range(n)})
        series = [series[i] for i in idx]
    rp = d / "layers_report.json"
    report = json.loads(rp.read_text(encoding="utf-8")) if rp.exists() else None
    return {"meta": data["meta"], "series": series, "report": report}


@route("GET", "/api/runs/{rid}/findings")
def run_findings(api: Api, q: dict, body: Any, rid: str) -> dict:
    from . import findings

    rid = api.store.resolve_run(rid)
    if q.get("recompute"):
        return findings.compute_for_run(api.store, rid)
    return findings.load(api.store, rid) or {"findings": []}


@route("GET", "/api/runs/{rid}/histograms")
def run_histograms(api: Api, q: dict, body: Any, rid: str) -> dict:
    """Per-tag distributions over training (weights, biases, activations, gradients, sx.log_histogram)."""
    from .diagnostics import read_histograms

    rid = api.store.resolve_run(rid)
    return {"run": rid, "tags": read_histograms(api.store.run_dir(rid) / "histograms.jsonl", int(q.get("max_slices", 50)))}


@route("GET", "/api/runs/{rid}/samples")
def run_samples(api: Api, q: dict, body: Any, rid: str) -> dict:
    """Per-sample results: loss distribution and the worst (or best, ...) samples with their inputs."""
    from . import samples

    def one(k: str, d: str | None = None) -> str | None:
        v = q.get(k, d)
        return v[0] if isinstance(v, list) else v

    return samples.view(api.store, api.store.resolve_run(rid), split=one("split", "val"), order=one("order", "worst"),
                        n=int(one("n", "24")), offset=int(one("offset", "0")), vs=one("vs") or None)


def _find_genome(d: Any, path: str = "") -> tuple[str, dict] | None:
    """The first config value that is an architecture genome (a dict with a list of typed blocks)."""
    if isinstance(d, dict):
        if isinstance(d.get("blocks"), list) and d["blocks"] and all(isinstance(b, dict) and "t" in b for b in d["blocks"]):
            return path, d
        for k, v in d.items():
            r = _find_genome(v, f"{path}.{k}" if path else k)
            if r:
                return r
    return None


def _module_view(api: Api, rid: str, m: dict) -> dict:
    """Architecture tab for runs without a genome: the recorded module tree, with findings per module."""
    from . import findings, modelinfo

    info = modelinfo.load(api.store, rid)
    if not info:
        return {"genome": None, "modules": None}
    fd = findings.load(api.store, rid, compute_missing=False) or {"findings": []}
    names = [r["name"] for r in info["modules"]]
    per: dict[str, list] = {}
    for f in fd["findings"]:
        layer = f.get("layer") or ""
        if not layer:
            continue
        hit = max((n for n in names if n and (layer == n or layer.endswith("." + n) or layer.startswith(n + ".") or n.endswith("." + layer) or n == layer)), key=len, default=None)
        if hit is not None:
            per.setdefault(hit, []).append({"type": f["type"], "severity": f["severity"], "title": f["title"], "layer": layer})
    for r in info["modules"]:
        r["findings"] = per.get(r["name"], [])
    return {"genome": None, **info}


@route("GET", "/api/runs/{rid}/arch")
def run_arch(api: Api, q: dict, body: Any, rid: str) -> dict:
    """The run's architecture genome (any config value that is one), analyzed per block; else its module tree."""
    from . import arch, findings

    rid = api.store.resolve_run(rid)
    m = api.store.load_manifest(rid) or {}
    find = _find_genome
    hit = find(m.get("config") or {})
    if not hit:
        return _module_view(api, rid, m)
    key, g = hit
    a = arch.analyze(g)
    fd = findings.load(api.store, rid, compute_missing=m.get("status") not in ("running", "queued")) or {"findings": []}
    per_block: dict[int, list] = {}
    for f in fd["findings"]:
        i = arch.block_of(f.get("layer") or "")
        if i is not None:
            per_block.setdefault(i, []).append({"type": f["type"], "severity": f["severity"], "title": f["title"], "layer": f["layer"]})
    rows = [{**r, "block": g["blocks"][r["i"]], "findings": per_block.get(r["i"], [])} for r in a["blocks"]]
    parent = None
    prop = m.get("proposal") or {}
    if prop.get("base_trial"):
        pm = api.store.load_manifest(prop["base_trial"]) or {}
        ph = find(pm.get("config") or {})
        parent = {"run": prop["base_trial"], "describe": arch.describe(ph[1])} if ph else None
    return {"key": key, "genome": g, "describe": arch.describe(g), "params": a["params"], "out_params": a["out_params"],
            "error": a["error"], "blocks": rows, "parent": parent}


@route("GET", "/api/sweeps/{sid}/findings")
def sweep_findings(api: Api, q: dict, body: Any, sid: str) -> dict:
    from .findings import sweep_summary

    return sweep_summary(api.store, api.store.resolve_sweep(sid))


@route("GET", "/api/jobs")
def jobs_list(api: Api, q: dict, body: Any) -> dict:
    from .jobs import list_jobs

    return {"jobs": list_jobs(api.store)}


@route("POST", "/api/jobs/{name}/stop")
def job_stop(api: Api, q: dict, body: Any, name: str) -> dict:
    from .jobs import stop

    return stop(api.store, name)


@route("POST", "/api/jobs/{name}/start")
def job_start(api: Api, q: dict, body: Any, name: str) -> dict:
    from .jobs import start

    return start(api.store, name)


@route("GET", "/api/sweep-compare")
def sweep_compare(api: Api, q: dict, body: Any) -> dict:
    from .sweep import compare as compare_sweeps

    ids = [i for i in q.get("ids", "").split(",") if i]
    if not ids and q.get("group"):
        ids = [s["id"] for s in api.store.list_sweeps() if s.get("group") == q["group"]]
    return compare_sweeps(api.store, sorted(ids))


@route("GET", "/api/sweeps")
def sweeps(api: Api, q: dict, body: Any) -> dict:
    out = []
    for s in api.store.list_sweeps():
        with api.store.db() as con:
            rows = con.execute("SELECT status, COUNT(*) c FROM runs WHERE sweep=? GROUP BY status", (s["id"],)).fetchall()
            if not s.get("benchmark"):
                b = con.execute("SELECT benchmark FROM runs WHERE sweep=? AND benchmark IS NOT NULL LIMIT 1", (s["id"],)).fetchone()
                s["dataset"] = b[0] if b else None
            else:
                s["dataset"] = s["benchmark"]
        s["counts"] = {r["status"]: r["c"] for r in rows}
        if q.get("dataset") and s["dataset"] != q["dataset"]:
            continue
        out.append(s)
    return {"sweeps": out}


@route("GET", "/api/sweeps/{sid}")
def sweep_detail(api: Api, q: dict, body: Any, sid: str) -> dict:
    from .sweep import report

    sid = api.store.resolve_sweep(sid)
    api.refresh_stale(api.store.query_runs("sweep=? AND status='running'", (sid,)))
    return report(api.store, sid, top=int(q.get("top", 10)))


@route("GET", "/api/sweeps/{sid}/curves")
def sweep_curves(api: Api, q: dict, body: Any, sid: str) -> dict:
    s = api.store.load_sweep(sid) or {}
    key = q.get("key") or s.get("metric")
    n = int(q.get("max_points", 120))
    out = {}
    for r in api.store.query_runs("sweep=?", (sid,), order="trial ASC"):
        out[r["id"]] = {"status": r["status"], "trial": r.get("trial"), "points": lttb(api.metrics(r["id"]).get(key, []), n)}
    return {"key": key, "trials": out}


@route("GET", "/api/benchmarks")
def benchmarks(api: Api, q: dict, body: Any) -> dict:
    return {"benchmarks": list_benchmarks(api.store)}


@route("GET", "/api/benchmarks/{bid}")
def benchmark_detail(api: Api, q: dict, body: Any, bid: str) -> dict:
    return bench_results(api.store, bid, include_trials=q.get("trials") in ("1", "true"))


@route("GET", "/api/datasets/{bid}/runs")
def dataset_runs(api: Api, q: dict, body: Any, bid: str) -> dict:
    """Every finished run on a dataset: its value of ``metric``, the config keys that vary, and its curve."""
    runs = api.store.query_runs("benchmark=? AND status='finished'", (bid,))
    counts: dict[str, int] = {}
    for r in runs:
        for k in (r.get("summary") or {}):
            counts[k] = counts.get(k, 0) + 1
    try:
        spec = load_benchmark(api.store, bid)
    except FileNotFoundError:
        spec = {}
    metric = q.get("metric") or spec.get("metric") or (max(counts, key=counts.get) if counts else None)
    mode = q.get("mode") or spec.get("mode") or "max"
    curve_key = q.get("curve") or metric
    if not q.get("curve") and metric and metric.startswith("final/") and "val/" + metric[6:] in counts:
        curve_key = "val/" + metric[6:]  # a final value has no curve; show its per-epoch counterpart
    n = int(q.get("max_points", 80))
    flat = {r["id"]: {k: v for k, v in flatten(r.get("config") or {}).items() if not isinstance(v, (dict, list))} for r in runs}
    keys = sorted({k for f in flat.values() for k in f})
    varying = [k for k in keys if len({json.dumps(f.get(k), default=str) for f in flat.values()}) > 1 and k not in ("seed",)]
    out = []
    for r in runs:
        mm = (r.get("summary") or {}).get(metric) or {}
        val = mm.get("last") if metric and metric.startswith("final/") else (mm.get("max" if mode == "max" else "min") if mm else None)
        out.append({"id": r["id"], "name": r.get("name"), "sweep": r.get("sweep"), "seed": r.get("seed"), "created": r.get("created"),
                    "value": val, "duration": (r.get("ended") or 0) - (r.get("created") or 0) if r.get("ended") else None,
                    "config": {k: flat[r["id"]].get(k) for k in varying},
                    "curve": lttb(api.metrics(r["id"]).get(curve_key, []), n) if q.get("curves", "1") == "1" else None})
    return {"dataset": bid, "metric": metric, "mode": mode, "curve": curve_key, "metrics": sorted(counts, key=lambda k: -counts[k]),
            "varying": varying, "runs": out}


@route("GET", "/api/datasets/{bid}/knowledge")
def knowledge_list(api: Api, q: dict, body: Any, bid: str) -> dict:
    from . import knowledge

    entries = knowledge.load(api.store, bid)
    return {"dataset": bid, "entries": entries, "refs": knowledge.resolve_refs(api.store, entries), "statuses": list(knowledge.STATUSES)}


@route("POST", "/api/datasets/{bid}/knowledge")
def knowledge_add(api: Api, q: dict, body: Any, bid: str) -> dict:
    from . import knowledge

    return knowledge.add(api.store, bid, body or {})


@route("PUT", "/api/datasets/{bid}/knowledge/{kid}")
def knowledge_update(api: Api, q: dict, body: Any, bid: str, kid: str) -> dict:
    from . import knowledge

    return knowledge.update(api.store, bid, kid, body or {})


@route("POST", "/api/datasets/{bid}/knowledge/{kid}/delete")
def knowledge_delete(api: Api, q: dict, body: Any, bid: str, kid: str) -> dict:
    from . import knowledge

    knowledge.delete(api.store, bid, kid)
    return {"ok": True}


@route("GET", "/api/datasets/{bid}/proposals")
def proposals_list(api: Api, q: dict, body: Any, bid: str) -> dict:
    from . import jobs, proposals

    items = proposals.load(api.store, bid)
    running = {j["name"]: j for j in jobs.list_jobs(api.store)}
    for p in items:  # a job that died leaves "running": show it as stopped
        j = running.get(proposals.job_name(bid, p["id"]))
        if p["status"] in ("running", "queued") and j and j.get("status") not in ("running", "stopping"):
            p["status"] = "stopped"
    return {"dataset": bid, "proposals": items, "results": proposals.results(api.store, bid, items),
            "settings": proposals.settings(api.store, bid)}


@route("POST", "/api/datasets/{bid}/proposals")
def proposals_add(api: Api, q: dict, body: Any, bid: str) -> dict:
    from . import proposals

    body = body or {}
    p = proposals.add(api.store, bid, body)
    if body.get("run"):
        proposals.start(api.store, bid, p["id"])
    return p


@route("PUT", "/api/datasets/{bid}/proposals/{pid}")
def proposals_update(api: Api, q: dict, body: Any, bid: str, pid: str) -> dict:
    from . import proposals

    return proposals.update(api.store, bid, pid, body or {})


@route("POST", "/api/datasets/{bid}/proposals/{pid}/run")
def proposals_run(api: Api, q: dict, body: Any, bid: str, pid: str) -> dict:
    from . import proposals

    return proposals.start(api.store, bid, pid)


@route("POST", "/api/datasets/{bid}/proposals/{pid}/stop")
def proposals_stop(api: Api, q: dict, body: Any, bid: str, pid: str) -> dict:
    from . import jobs, proposals

    return jobs.stop(api.store, proposals.job_name(bid, pid))


@route("POST", "/api/datasets/{bid}/proposals/{pid}/delete")
def proposals_delete(api: Api, q: dict, body: Any, bid: str, pid: str) -> dict:
    from . import proposals

    proposals.delete(api.store, bid, pid)
    return {"ok": True}


@route("PUT", "/api/datasets/{bid}/proposal-settings")
def proposals_settings(api: Api, q: dict, body: Any, bid: str) -> dict:
    from . import proposals

    return proposals.set_settings(api.store, bid, body["command"], body.get("cwd"))


@route("GET", "/api/runs/{rid}/config")
def run_config(api: Api, q: dict, body: Any, rid: str) -> dict:
    rid = api.store.resolve_run(rid)
    return {"run": rid, "config": (api.store.load_manifest(rid) or {}).get("config") or {}}


_sync_job: dict = {"status": "idle"}
_sync_lock = threading.Lock()


@route("GET", "/api/sync")
def sync_status(api: Api, q: dict, body: Any) -> dict:
    from . import sync

    return {**sync.status(api.store), "job": dict(_sync_job)}


@route("POST", "/api/sync")
def sync_now(api: Api, q: dict, body: Any) -> dict:
    """Sync now; with {"background": true} return at once and report through GET /api/sync's "job"."""
    from . import sync

    def work() -> dict:
        try:
            r = {"ok": True, **sync.sync(api.store)}
        except Exception as e:  # noqa: BLE001
            import traceback

            r = {"ok": False, "error": f"{type(e).__name__}: {e}" if not isinstance(e, RuntimeError) else str(e)}
            try:  # the desktop app has no console: keep the reason where it can be found
                with open(Path.home() / ".sx" / "sync-errors.log", "a", encoding="utf-8") as f:
                    f.write(f"--- {time.strftime('%Y-%m-%d %H:%M:%S')}\n{traceback.format_exc()}\n")
            except OSError:
                pass
        finally:
            api._metric_cache.clear()
        _sync_job.clear()
        _sync_job.update(status="done" if r["ok"] else "failed", ended=time.time(), result=r)
        return r

    with _sync_lock:
        if _sync_job.get("status") == "running":
            return {"ok": True, "job": dict(_sync_job)}
        _sync_job.clear()
        _sync_job.update(status="running", started=time.time())
    if (body or {}).get("background"):
        threading.Thread(target=work, daemon=True).start()
        return {"ok": True, "job": dict(_sync_job)}
    r = work()
    return {**r, "status": sync.status(api.store)}


@route("GET", "/api/app/update")
def app_update_check(api: Api, q: dict, body: Any) -> dict:
    """Is a newer sx available on the branch this checkout tracks? (fetches at most every 10 min; ?force=1 now)"""
    from . import selfupdate

    if q.get("force"):
        selfupdate._check.pop("fetched", None)
    return {**selfupdate.check(fetch=q.get("fetch", "1") != "0"), "job": selfupdate.status()}


@route("POST", "/api/app/update")
def app_update_start(api: Api, q: dict, body: Any) -> dict:
    from . import selfupdate

    try:
        return {"ok": True, "job": selfupdate.start_update()}
    except RuntimeError as e:
        return {"ok": False, "error": str(e)}


@route("POST", "/api/app/restart")
def app_restart(api: Api, q: dict, body: Any) -> dict:
    from . import selfupdate

    return selfupdate.restart()


_calib: dict = {"status": "idle"}


@route("POST", "/api/devices/calibrate")
def device_calibrate(api: Api, q: dict, body: Any) -> dict:
    """Measure this machine's matmul throughput and memory bandwidth in the background."""
    if _calib.get("status") == "running":
        return _calib

    def work() -> None:
        try:
            from .evaluation import calibrate

            _calib.update(status="done", result=calibrate(api.store), ended=time.time())
        except Exception as e:  # noqa: BLE001
            _calib.update(status="failed", error=f"{type(e).__name__}: {e}", ended=time.time())

    _calib.clear()
    _calib.update(status="running", started=time.time())
    threading.Thread(target=work, daemon=True).start()
    return _calib


@route("GET", "/api/devices/calibrate")
def device_calibrate_status(api: Api, q: dict, body: Any) -> dict:
    return _calib


@route("GET", "/api/evals")
def evals(api: Api, q: dict, body: Any) -> dict:
    where, params = [], []
    for col, key in (("run_id", "run"), ("benchmark", "benchmark"), ("device", "device")):
        if q.get(key):
            where.append(f"{col}=?")
            params.append(q[key])
    return {"evals": api.store.list_evals(" AND ".join(where), tuple(params))}


@route("GET", "/api/profiles/{pid}")
def get_profile(api: Api, q: dict, body: Any, pid: str) -> dict:
    p = read_json(api.store.root / "profiles" / f"{pid}.json")
    if p is None:
        raise KeyError(pid)
    return p


@route("GET", "/api/devices")
def devices(api: Api, q: dict, body: Any) -> dict:
    out = []
    for p in sorted((api.store.root / "devices").glob("*.json")):
        d = read_json(p) or {}
        with api.store.db() as con:
            d["runs"] = con.execute("SELECT COUNT(*) FROM runs WHERE device=?", (d.get("id"),)).fetchone()[0]
            d["evals"] = con.execute("SELECT COUNT(*) FROM evals WHERE device=?", (d.get("id"),)).fetchone()[0]
        out.append(d)
    return {"devices": out}


# Config keys that never change what a run computes (logging toggles) or that are expected to differ between repeats.
_DEVICE_MATCH_IGNORE = {"seed", "watch", "layers", "device", "accelerator"}


def _same_setup(a: dict, b: dict) -> bool:
    """True when two flattened configs agree on every key both have (keys added later with a default are tolerated)."""
    return all(json.dumps(a[k], default=str) == json.dumps(b[k], default=str) for k in a.keys() & b.keys() if k not in _DEVICE_MATCH_IGNORE)


def _median(xs: list[float]) -> float | None:
    xs = sorted(x for x in xs if isinstance(x, (int, float)) and math.isfinite(x))
    if not xs:
        return None
    m = len(xs) // 2
    return xs[m] if len(xs) % 2 else (xs[m - 1] + xs[m]) / 2


@route("GET", "/api/devices/compare")
def devices_compare(api: Api, q: dict, body: Any) -> dict:
    """Side by side: the devices' specs and peaks, plus groups of finished runs that trained the same setup on more than one of them."""
    ids = [i for i in q.get("ids", "").split(",") if i]
    ds = q.get("dataset")
    by_id = {d["id"]: d for d in devices(api, {}, None)["devices"]}
    devs = [by_id[i] for i in ids if i in by_id]
    if len(devs) < 2:
        return {"devices": devs, "groups": [], "matched_runs": 0}
    sel = [d["id"] for d in devs]
    where = f"status='finished' AND device IN ({','.join('?' * len(sel))})" + (" AND benchmark=?" if ds else "")
    runs = api.store.query_runs(where, tuple(sel) + ((ds,) if ds else ()))
    flat = {r["id"]: flatten(r.get("config") or {}) for r in runs}
    per_dev: dict[str, list[dict]] = {i: [] for i in sel}
    for r in runs:
        per_dev[r["device"]].append(r)
    # anchor on the device with the fewest runs: every one of its runs that has a match elsewhere opens a group
    anchor = min((i for i in sel if per_dev[i]), key=lambda i: len(per_dev[i]), default=None)
    groups, seen = [], set()
    for a in per_dev.get(anchor, []) if anchor else []:
        members = [r for r in runs if r["id"] == a["id"] or _same_setup(flat[a["id"]], flat[r["id"]])]
        if len({r["device"] for r in members}) < 2:
            continue
        key = frozenset(r["id"] for r in members)
        if key in seen:
            continue
        seen.add(key)
        groups.append(members)
    limit = int(q.get("limit", 40))
    out_groups = []
    for members in groups[:limit]:
        members = sorted(members, key=lambda r: (sel.index(r["device"]), r["created"] or 0))
        cfgs = [flat[r["id"]] for r in members]
        shared = set.intersection(*(set(c) for c in cfgs))
        partial = sorted(set.union(*(set(c) for c in cfgs)) - shared)
        seeds = sorted({r.get("seed") for r in members if r.get("seed") is not None})
        rows, series = [], {}
        for r in members:
            data = api.metrics(r["id"])
            ep = [p[1] for p in data.get("time/epoch_s", [])]
            summ = r.get("summary") or {}
            total = (summ.get("time/total_s") or {}).get("last")
            if total is None and r.get("ended") and r.get("created"):
                total = r["ended"] - r["created"]
            rows.append({"id": r["id"], "name": r.get("name"), "device": r["device"], "accelerator": r.get("accelerator"), "seed": r.get("seed"),
                         "created": r.get("created"), "epochs": len(ep), "epoch_s_median": _median(ep), "epoch_s_first": ep[0] if ep else None,
                         "total_s": total, "best": r.get("best"), "best_metric": r.get("best_metric"),
                         "last": {k: v.get("last") for k, v in summ.items() if isinstance(v, dict)}})
            for k, pts in data.items():
                series.setdefault(k, {})[r["id"]] = lttb(pts, 400)
        # only curves (more than one point somewhere); single final values are in the table
        series = {k: v for k, v in series.items() if any(len(p) > 1 for p in v.values())}
        c0 = cfgs[0]
        label = c0.get("variant") or members[0].get("name") or ", ".join(f"{k}={c0[k]}" for k in sorted(shared)[:3])
        out_groups.append({"label": str(label), "runs": rows, "series": series, "seeds": seeds,
                           "shared_keys": len(shared), "partial_keys": partial,
                           "config": {k: c0[k] for k in sorted(shared) if k not in _DEVICE_MATCH_IGNORE}})
    out_groups.sort(key=lambda g: -max(r["created"] or 0 for r in g["runs"]))
    return {"devices": devs, "groups": out_groups, "matched_runs": sum(len(g) for g in groups), "total_groups": len(groups)}


@route("GET", "/api/devices/{did}")
def device_detail(api: Api, q: dict, body: Any, did: str) -> dict:
    d = read_json(api.store.root / "devices" / f"{did}.json")
    if d is None:
        raise KeyError(did)
    profiles = [p for p in (read_json(f) for f in sorted((api.store.root / "profiles").glob("*.json"))) if p and p.get("device") == did]
    by_cat: dict[str, float] = {}
    by_cat_acc: dict[str, dict[str, float]] = {}
    ops: dict[str, dict] = {}
    roofline = []
    for p in profiles:
        acc = p.get("accelerator") or "cpu"
        for c, s in (p.get("by_category") or {}).items():
            by_cat[c] = by_cat.get(c, 0.0) + s / len(profiles)
            by_cat_acc.setdefault(acc, {})[c] = by_cat_acc.setdefault(acc, {}).get(c, 0.0) + s
        for o in p.get("ops", []):
            agg = ops.setdefault(o["op"], {"op": o["op"], "category": o["category"], "share": 0.0, "profiles": 0, "bound": {}})
            agg["share"] += o["share"] / len(profiles)
            agg["profiles"] += 1
            if o.get("bound"):
                agg["bound"][o["bound"]] = agg["bound"].get(o["bound"], 0) + 1
            if o.get("intensity") and o.get("achieved_gflops"):
                roofline.append({"op": o["op"], "category": o["category"], "intensity": o["intensity"], "gflops": o["achieved_gflops"],
                                 "accelerator": acc, "profile": p["id"], "share": o["share"]})
    for acc, cats in by_cat_acc.items():
        n = sum(1 for p in profiles if (p.get("accelerator") or "cpu") == acc) or 1
        by_cat_acc[acc] = {c: v / n for c, v in sorted(cats.items(), key=lambda kv: -kv[1])}
    evs = api.store.list_evals("device=?", (did,))
    return {
        "device": d,
        "profiles": [{k: p.get(k) for k in ("id", "created", "run", "eval", "accelerator", "model", "total_us", "by_category", "input_shape")} for p in profiles],
        "workload": {"by_category": dict(sorted(by_cat.items(), key=lambda kv: -kv[1])), "by_accelerator": by_cat_acc,
                     "top_ops": sorted(ops.values(), key=lambda o: -o["share"])[:30], "roofline": roofline[:2000]},
        "evals": evs,
    }


@route("POST", "/api/gc")
def do_gc(api: Api, q: dict, body: Any) -> dict:
    from .retention import gc

    return gc(api.store, dry_run=bool((body or {}).get("dry_run")))


@route("POST", "/api/reindex")
def do_reindex(api: Api, q: dict, body: Any) -> dict:
    api._metric_cache.clear()
    return api.store.reindex()
