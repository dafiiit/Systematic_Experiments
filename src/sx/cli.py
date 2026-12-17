"""``sx`` command line interface."""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from .config import parse_cli_value
from .store import Store, find_root, register_workspace

STATUS_COLOR = {"finished": 32, "running": 36, "queued": 90, "failed": 31, "crashed": 31, "diverged": 35, "oom": 35, "killed": 33, "timeout": 33}


def _c(text: str, code: int | None) -> str:
    if code is None or not sys.stdout.isatty() or os.environ.get("NO_COLOR"):
        return text
    return f"\033[{code}m{text}\033[0m"


def _fmt(v: Any) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        if not math.isfinite(v):
            return str(v)
        return f"{v:.4g}"
    return str(v)


def _table(rows: list[list[Any]], headers: list[str]) -> None:
    srows = [[_fmt(c) for c in r] for r in rows]
    widths = [max(len(h), *(len(r[i]) for r in srows)) if srows else len(h) for i, h in enumerate(headers)]
    print("  ".join(h.ljust(w) for h, w in zip(headers, widths)))
    print("  ".join("─" * w for w in widths))
    for r, raw in zip(srows, rows):
        cells = [c.ljust(w) for c, w in zip(r, widths)]
        if "status" in headers:
            i = headers.index("status")
            cells[i] = _c(cells[i], STATUS_COLOR.get(str(raw[i])))
        print("  ".join(cells))


def _store() -> Store:
    return Store(find_root())


def _overrides(pairs: list[str] | None) -> dict:
    out = {}
    for p in pairs or []:
        if "=" not in p:
            raise SystemExit(f"--set expects key=value, got {p!r}")
        k, v = p.split("=", 1)
        out[k] = parse_cli_value(v)
    return out


def _git_dirty(cwd: str) -> bool:
    r = subprocess.run(["git", "status", "--porcelain"], cwd=cwd, capture_output=True, text=True)
    return r.returncode == 0 and any(l.strip() and ".sx/" not in l for l in r.stdout.splitlines())


def _ago(ts: float | None) -> str:
    if not ts:
        return "-"
    d = time.time() - ts
    for unit, s in (("d", 86400), ("h", 3600), ("m", 60)):
        if d >= s:
            return f"{int(d // s)}{unit} ago"
    return f"{int(d)}s ago"


# ------------------------------------------------------------------------ commands


def cmd_init(a: argparse.Namespace) -> None:
    from .capture import detect_hardware, register_device

    root = Path(a.path or os.getcwd()).resolve() / ".sx"
    store = Store(root)
    register_workspace(store.root)
    dev = register_device(store, detect_hardware())
    gi = store.project_dir / ".gitignore"
    line = ".sx/"
    if a.gitignore and (not gi.exists() or line not in gi.read_text().splitlines()):
        with open(gi, "a") as f:
            f.write(("\n" if gi.exists() and not gi.read_text().endswith("\n") else "") + line + "\n")
    print(f"initialized workspace {store.root}")
    print(f"device: {dev['id']} ({dev.get('chip')}, {dev.get('memory_gb')} GB)")
    print("next: add `import sx; sx.init(config=...)` to your training script, or `sx run -- python train.py`")


def cmd_run(a: argparse.Namespace) -> None:
    from .launch import launch, run_seeds

    store = _store()
    cmd = a.command
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        raise SystemExit("usage: sx run [options] -- python train.py [args]")
    cwd = os.getcwd()
    if not a.allow_dirty and _git_dirty(cwd):
        raise SystemExit("working tree has uncommitted changes. Commit first, or pass --allow-dirty (the diff will be stored with the run).")
    kw = dict(kind=a.kind, overrides=_overrides(a.set) or None, benchmark=a.benchmark, tags=a.tag or None, name=a.name, timeout=a.timeout)
    if a.seeds:
        ms = run_seeds(store, cmd, list(range(a.seed_start, a.seed_start + a.seeds)), parallel=a.parallel, **kw)
    else:
        ms = [launch(store, cmd, seed=a.seed, **kw)]
    print()
    _table([[m["id"], m.get("status"), (m.get("randomness") or {}).get("seed"), ((m.get("outcome") or {}).get("best") or {}).get("value")] for m in ms],
           ["run", "status", "seed", "best"])
    if any(m.get("status") != "finished" for m in ms):
        sys.exit(1)


def cmd_rerun(a: argparse.Namespace) -> None:
    from .launch import rerun

    m = rerun(_store(), a.run, seed=a.seed, use_worktree=not a.no_worktree, timeout=a.timeout)
    print(f"\n{m['id']}: {m.get('status')} (re-run of {m.get('rerun_of')}, checkout: {m.get('_checkout', {}).get('mode')})")


def cmd_resume(a: argparse.Namespace) -> None:
    from .launch import resume

    m = resume(_store(), a.run, step=a.step, overrides=_overrides(a.set) or None, timeout=a.timeout)
    p = m.get("parent") or {}
    print(f"\n{m['id']}: {m.get('status')} (continued {p.get('run')} from step {p.get('step')})")


def cmd_ls(a: argparse.Namespace) -> None:
    store = _store()
    where, params = [], []
    for col in ("kind", "status", "sweep", "benchmark"):
        v = getattr(a, col)
        if v:
            where.append(f"{col}=?")
            params.append(v)
    runs = store.query_runs(" AND ".join(where), tuple(params), limit=a.n)
    from .api import Api

    Api(store).refresh_stale(runs)
    rows = []
    for r in runs:
        best = r.get("best")
        if a.metric:
            e = (r.get("summary") or {}).get(a.metric) or {}
            best = e.get("min") if "loss" in a.metric else e.get("max")
        rows.append([r["id"], r.get("name") or "", r["kind"], r["status"], r.get("sweep") or "", r.get("seed"), r.get("device") or "",
                     r.get("accelerator") or "", (r.get("commit_sha") or "")[:7] + ("*" if r.get("dirty") else ""), best, _ago(r.get("created"))])
    _table(rows, ["id", "name", "kind", "status", "sweep", "seed", "device", "accel", "commit", "best", "created"])


def cmd_show(a: argparse.Namespace) -> None:
    store = _store()
    rid = store.resolve_run(a.run)
    m = store.load_manifest(rid) or {}
    if a.json:
        print(json.dumps(m, indent=2, default=str))
        return
    code, hw = m.get("code") or {}, m.get("hardware") or {}
    print(f"{_c(rid, 1)}  {m.get('name') or ''}  [{_c(m.get('status', '?'), STATUS_COLOR.get(m.get('status')))}]  kind={m.get('kind')}")
    print(f"  created   {datetime.fromtimestamp(m.get('created', 0)):%Y-%m-%d %H:%M:%S}  duration {_fmt(m.get('duration_s'))} s")
    print(f"  code      {code.get('commit', '-')[:12]}{' (dirty, diff stored)' if code.get('dirty') else ''}  {code.get('entrypoint_rel') or code.get('entrypoint') or ''}")
    print(f"  hardware  {hw.get('device')} / {hw.get('chip')} / accel={hw.get('accelerator')}")
    print(f"  seed      {(m.get('randomness') or {}).get('seed')}  deterministic={(m.get('randomness') or {}).get('deterministic')}")
    if m.get("parent"):
        print(f"  parent    {m['parent']['run']} @ step {m['parent']['step']}")
    if m.get("sweep"):
        print(f"  sweep     {m['sweep']['id']} trial {m['sweep']['trial']}")
    if m.get("benchmark"):
        print(f"  benchmark {m['benchmark']}")
    for k, d in (m.get("data") or {}).items():
        print(f"  data      {k}: {d.get('ref')} {(d.get('hash') or '')[:19]}")
    print("  config    " + json.dumps(m.get("config"), default=str))
    best = (m.get("outcome") or {}).get("best")
    if best:
        print(f"  best      {best['metric']} = {_fmt(best['value'])} @ step {best['step']}")
    err = (m.get("outcome") or {}).get("error")
    if err:
        print(f"  error     {err.get('type')}: {err.get('message')}")
    if m.get("summary"):
        print()
        _table([[k, v.get("last"), v.get("min"), v.get("max"), v.get("n")] for k, v in sorted(m["summary"].items())], ["metric", "last", "min", "max", "n"])
    cks = m.get("checkpoints") or []
    if cks:
        print()
        _table([[c["step"], "kept" if c.get("kept", True) else "deleted", c.get("metric"), f"{c.get('size', 0) / 1e6:.1f} MB"] for c in cks], ["ckpt step", "state", "metric", "size"])


def cmd_diff(a: argparse.Namespace) -> None:
    from .api import Api

    store = _store()
    _, d = Api(store).handle("GET", f"/api/diff?a={store.resolve_run(a.a)}&b={store.resolve_run(a.b)}")
    if "error" in d:
        raise SystemExit(d["error"])
    for section, items in d.items():
        if section == "python":
            if items[0] != items[1]:
                print(f"python: {items[0]} → {items[1]}")
            continue
        if items:
            print(_c(section, 1))
            for k, (x, y) in items.items():
                print(f"  {k}: {_fmt(x)} → {_fmt(y)}")


def cmd_sweep(a: argparse.Namespace) -> None:
    from .sweep import create_sweep, report, run_sweep

    store = _store()
    if a.sweep_cmd == "create":
        s = create_sweep(store, a.spec)
        print(f"created {s['id']} ({s['name']}): {s['strategy']}, budget {s['budget']}, metric {s['metric']} ({s['mode']})")
        if a.run:
            a.sweep, a.budget, a.parallel = s["id"], None, None
            a.sweep_cmd = "run"
            return cmd_sweep(a)
    elif a.sweep_cmd == "run":
        sid = store.resolve_sweep(a.sweep)

        def on_trial(t: dict) -> None:
            print(f"  trial {t['trial']:>4}  {t['id']}  {_c(t['status'], STATUS_COLOR.get(t['status'])):<10}  objective={_fmt(t['objective'])}  {json.dumps(t['params'], default=str)}", flush=True)

        run_sweep(store, sid, budget=a.budget, parallel=a.parallel, on_trial=on_trial, stream=a.verbose)
        _print_report(report(store, sid))
    elif a.sweep_cmd == "report":
        r = report(store, store.resolve_sweep(a.sweep))
        if a.json:
            print(json.dumps(r, indent=2, default=str))
        else:
            _print_report(r)
    elif a.sweep_cmd == "ls":
        rows = []
        for s in store.list_sweeps():
            with store.db() as con:
                n = con.execute("SELECT COUNT(*) FROM runs WHERE sweep=?", (s["id"],)).fetchone()[0]
            rows.append([s["id"], s.get("name"), s.get("strategy"), f"{n}/{s.get('budget')}", s.get("metric"), s.get("status"), _ago(s.get("created"))])
        _table(rows, ["id", "name", "strategy", "trials", "metric", "state", "created"])


def _print_report(r: dict) -> None:
    s = r["sweep"]
    print(f"\n{_c(s['id'], 1)} {s.get('name')}  —  {r['n']} trials  " + "  ".join(f"{k}: {v}" for k, v in sorted(r["counts"].items())))
    if r["best"]:
        print(f"\nbest ({s['metric']}, {s['mode']}):")
        _table([[b["id"], b["trial"], b["objective"], json.dumps(b["params"], default=str)] for b in r["best"][:5]], ["run", "trial", "objective", "params"])
    if r["importance"]:
        print("\nparameter importance (share of variance explained):")
        for k, v in r["importance"].items():
            bar = "█" * int(round(v["share"] * 30))
            rho = f"  ρ={v['spearman']:+.2f}" if v.get("spearman") is not None else ""
            print(f"  {k:<24} {bar:<30} {v['share']:.0%}{rho}")
    if r["failures"]:
        print("\nfailure regions:")
        for f in r["failures"]:
            print(f"  ⚠ {f['text']}")


def cmd_ablate(a: argparse.Namespace) -> None:
    from .ablation import ablation_report, fidelity_agreement, format_report

    store = _store()
    abl = [s for s in store.list_sweeps() if (s.get("options") or {}).get("ablation")]
    if a.ab_cmd == "ls":
        _table([[s["id"], s.get("name"), s.get("group") or "", s.get("status"), _ago(s.get("created"))] for s in abl],
               ["id", "name", "group", "state", "created"])
        return
    if a.ab_cmd == "ladder":
        reps = [ablation_report(store, s["id"]) for s in sorted(abl, key=lambda s: s["created"]) if s.get("group") == a.group]
        out = {"rungs": reps, "fidelity": fidelity_agreement(reps)}
        if a.json:
            print(json.dumps(out, indent=2, default=str))
            return
        for r in reps:
            print(format_report(r) + "\n")
        for f in out["fidelity"]:
            rho = "-" if f["spearman"] is None else f"{f['spearman']:+.2f}"
            print(f"{f['from']} → {f['to']}: Spearman {rho} over {f['n']} variants, same best: {f['same_best']}")
        return
    rep = ablation_report(store, store.resolve_sweep(a.sweep))
    print(json.dumps(rep, indent=2, default=str) if a.json else format_report(rep))


def cmd_promote(a: argparse.Namespace) -> None:
    from .launch import promote

    ms = promote(_store(), a.run, seeds=a.seeds, parallel=a.parallel, overrides=_overrides(a.set) or None)
    _table([[m["id"], m.get("status"), (m.get("randomness") or {}).get("seed"), ((m.get("outcome") or {}).get("best") or {}).get("value")] for m in ms],
           ["run", "status", "seed", "best"])


def cmd_benchmark(a: argparse.Namespace) -> None:
    from .benchmark import list_benchmarks, save_benchmark

    store = _store()
    if a.bench_cmd == "create":
        spec = {"id": a.id, "metric": a.metric, "mode": a.mode, "min_seeds": a.min_seeds, "epsilon": a.epsilon,
                "dataset": a.dataset, "description": a.description or "", "eval_metric": a.eval_metric}
        spec = save_benchmark(store, {k: v for k, v in spec.items() if v is not None})
        print(f"created benchmark {spec['id']}: {spec['metric']} ({spec['mode']}), L2 needs {spec['min_seeds']} seeds, ε={spec['epsilon']}")
    else:
        _table([[b["id"], b["metric"], b["mode"], b["min_seeds"], b["epsilon"], b.get("dataset")] for b in list_benchmarks(store)],
               ["id", "metric", "mode", "min_seeds", "epsilon", "dataset"])


def cmd_board(a: argparse.Namespace) -> None:
    from .benchmark import results

    r = results(_store(), a.benchmark, include_trials=a.trials)
    spec = r["benchmark"]
    print(f"{_c(spec['id'], 1)}  {spec['metric']} ({spec['mode']})  L2: ≥{spec['min_seeds']} seeds + 2nd platform within CI+ε (ε={spec['epsilon']})\n")
    rows = []
    for i, g in enumerate(r["groups"], 1):
        ms = f"{g['mean']:.4f} ± {g['std']:.4f}" if g["mean"] is not None else "-"
        rows.append([i, g["name"], ms, g["n"], ", ".join(f"{p}({s['n']})" for p, s in g["platforms"].items()), g["level"], "; ".join(g["todo"][:1])])
    _table(rows, ["#", "experiment", "mean ± std", "n", "platforms", "level", "next step"])
    if r["pareto"]:
        print("\nPareto front (quality vs latency) per device:")
        for dev, pts in r["pareto"].items():
            front = sorted([p for p in pts if p["pareto"]], key=lambda p: p["latency_ms"])
            print(f"  {dev}: " + ", ".join(f"{p['run']}[{p['runtime']}/{p['accelerator']}] {p['quality']:.4f} @ {p['latency_ms']:.3g} ms" for p in front))


def cmd_device(a: argparse.Namespace) -> None:
    from .capture import detect_hardware, register_device

    store = _store()
    if a.device_cmd == "power":
        from .energy import read_power

        r = read_power()
        if r.get("watts_mean") is None:
            raise SystemExit(r.get("note"))
        print(f"backend {r['backend']}: SoC power {r['watts_mean']:.2f} W (min {r['watts_min']:.2f}, max {r['watts_max']:.2f}, {r['samples']} samples)")
        return
    if a.device_cmd == "calibrate":
        from .evaluation import calibrate

        rec = calibrate(store)
        for dev, p in rec.get("peaks", {}).items():
            print(f"  {dev:<5} matmul {p['gflops']:>9.1f} GFLOP/s   copy {p['gbps']:>7.1f} GB/s   ridge {p['gflops'] / p['gbps']:.1f} FLOP/byte")
    else:
        print(json.dumps(register_device(store, detect_hardware()), indent=2, default=str))


def cmd_sync(a: argparse.Namespace) -> None:
    from . import sync

    store = _store()
    if a.auto_sync is not None:
        sync.save_local(store, auto_sync_min=a.auto_sync)
        print(f"running runs sync every {a.auto_sync:g} min" if a.auto_sync > 0 else "running runs no longer sync on their own")
    if a.action == "init":
        r = sync.init(store, remote=a.remote, device=a.device, checkpoints_dir=a.checkpoints_dir)
        print(f"shared workspace {r['root']} as device '{r['device']}'" + (f" with {r['remote']}" if r["remote"] else ""))
        r = sync.sync(store, push=not a.no_push)
    elif a.action == "status":
        print(json.dumps(sync.status(store), indent=2))
        return
    else:
        r = sync.sync(store, push=not a.no_push)
    print(f"committed local changes: {'yes' if r['committed'] else 'none'}; received {len(r['received'])} runs"
          + (f" ({', '.join(r['received'][:8])}{'…' if len(r['received']) > 8 else ''})" if r["received"] else "")
          + f"; index: {r['reindexed']['runs']} runs" + ("; pushed" if r.get("pushed") else ""))
    if r["conflicts"]:
        print(f"kept this machine's version of {len(r['conflicts'])} files both sides changed: {', '.join(r['conflicts'][:6])}")
    if r["skipped_large"]:
        print(f"not shared (over {sync.MAX_FILE_MB} MB): {', '.join(r['skipped_large'])}")
    if r["checkpoints_mirrored"]:
        print(f"mirrored {r['checkpoints_mirrored']} checkpoints")


def cmd_propose(a: argparse.Namespace) -> None:
    from . import proposals
    from .config import parse_cli_value

    store = _store()
    if a.action == "list":
        for p in proposals.load(store, a.dataset):
            print(f"{p['id']:<5} [{p['status']}] {p['title']}  base={p.get('base')} changes={p.get('changes')} runs={p.get('runs')}")
    elif a.action == "settings":
        if a.command:
            print(proposals.set_settings(store, a.dataset, a.command, a.cwd or os.getcwd()))
        else:
            print(proposals.settings(store, a.dataset))
    elif a.action == "add":
        changes = {}
        for kv in a.set:
            k, v = kv.split("=", 1)
            changes[k] = parse_cli_value(v)
        p = proposals.add(store, a.dataset, {"title": a.title, "why": a.why, "base": a.base, "changes": changes,
                                              "seeds": [int(x) for x in a.seeds.split(",")], "author": a.author})
        print(f"{p['id']} [{p['status']}] {p['title']}")
    elif a.action == "start":
        print(proposals.start(store, a.dataset, a.id))
    else:  # run: in this process (what the background job executes)
        p = proposals.run(store, a.dataset, a.id)
        print(f"{p['id']} {p['status']}: {p['runs']}")


def cmd_knowledge(a: argparse.Namespace) -> None:
    from . import knowledge

    store = _store()
    if a.action == "list":
        entries = knowledge.load(store, a.dataset)
        if a.json:
            print(json.dumps(entries, indent=1))
            return
        for e in entries:
            print(f"{e['id']:<6} [{e['status']}] {e['title']}")
            if e["refs"]:
                print(f"       refs: {', '.join(e['refs'])}")
        return
    fields = {k: v for k, v in (("title", a.title), ("body", a.body), ("status", a.status), ("refs", a.ref), ("author", a.author or None)) if v is not None}
    if a.action == "add":
        e = knowledge.add(store, a.dataset, fields)
    elif a.action == "update":
        e = knowledge.update(store, a.dataset, a.id, fields)
    else:
        knowledge.delete(store, a.dataset, a.id)
        print(f"deleted {a.id}")
        return
    print(json.dumps(e, indent=1) if a.json else f"{e['id']} [{e['status']}] {e['title']}")


def cmd_pin(a: argparse.Namespace) -> None:
    from .retention import set_pinned
    from .run import _parse_ref, resolve_checkpoint

    store = _store()
    for ref in a.refs:
        rid, step = _parse_ref(ref, store)
        c = resolve_checkpoint(store, rid, step)
        set_pinned(store, rid, c["step"], not a.unpin)
        print(f"{'unpinned' if a.unpin else 'pinned'} {rid}@{c['step']}")


def cmd_gc(a: argparse.Namespace) -> None:
    from .retention import gc

    r = gc(_store(), dry_run=a.dry_run)
    print(f"deleted {r['deleted_checkpoints']} checkpoints, freed {r['freed_bytes'] / 1e6:.1f} MB")


def cmd_reindex(a: argparse.Namespace) -> None:
    print(_store().reindex())


def cmd_ui(a: argparse.Namespace) -> None:
    from .server import serve_http

    store = _store()
    register_workspace(store.root)
    serve_http(store, host=a.host, port=a.port, open_browser=not a.no_open and os.environ.pop("SX_NO_WINDOW", None) is None)


def cmd_serve(a: argparse.Namespace) -> None:
    from .server import serve_http, serve_stdio

    store = Store(Path(a.workspace)) if a.workspace else _store()
    if a.stdio:
        serve_stdio(store)
    else:
        serve_http(store, host=a.host, port=a.port)


def cmd_findings(a: argparse.Namespace) -> None:
    from . import findings

    store = _store()
    if a.sweep:
        sid = store.resolve_sweep(a.sweep)
        res = findings.sweep_summary(store, sid)
        if a.json:
            print(json.dumps(res, indent=2, default=str))
            return
        print(f"{sid}: {res['trials']} trials, objective {res['metric']} ({res['mode']})")
        _table([[t["type"], t["severity"], f"{t['count']}/{res['trials']}", _fmt(t["mean_with"]), _fmt(t["mean_without"]),
                 _fmt(t["correlation"])] for t in res["types"]], ["finding", "worst", "runs", "mean with", "mean without", "corr"])
        return
    ids = [r["id"] for r in store.query_runs(order="created ASC")] if a.all else [store.resolve_run(r) for r in a.runs]
    for rid in ids:
        m = store.load_manifest(rid) or {}
        if m.get("status") in ("running", "queued", "killed"):
            continue
        res = findings.compute_for_run(store, rid)
        if a.json:
            print(json.dumps(res, indent=2, default=str))
            continue
        fs = res["findings"]
        print(f"{_c(rid, 1)}  [{m.get('status')}]  {len(fs)} finding(s)" + (f"  errors: {res['errors']}" if res.get("errors") else ""))
        if not a.all or a.verbose:
            for f in fs:
                sev = {"bad": 31, "warn": 33, "info": 2}.get(f["severity"], 0)
                print(f"  {_c(f['severity'].ljust(4), sev)}  {f['title']}: {f['explanation']}")
                if f.get("fix"):
                    print(f"        fix: {f['fix']['text']}")


def cmd_note(a: argparse.Namespace) -> None:
    store = _store()
    rid = store.resolve_run(a.run)
    with open(store.run_dir(rid) / "notes.md", "a", encoding="utf-8") as f:
        f.write(" ".join(a.text).rstrip() + "\n\n")
    print(f"note added to {rid}")


def cmd_app(a: argparse.Namespace) -> None:
    if a.install:
        print(f"added {_install_launcher(a.port)} (find it under Apps as Systematic Experiments)")
        return
    candidates = [Path("/Applications/Systematic Experiments.app"), Path.home() / "Applications/Systematic Experiments.app"]
    repo = Path(__file__).resolve().parents[2]
    candidates.append(repo / "app/src-tauri/target/release/bundle/macos/Systematic Experiments.app")
    if sys.platform == "darwin":
        for c in candidates:
            if c.exists():
                register_workspace(_store().root)
                subprocess.run(["open", str(c)])
                return
        raise SystemExit("desktop app not found; build it with `cd app && npm run tauri build`")
    _web_app(a.port)


def _app_store() -> Store:
    """The workspace under the current folder, else the most recently used one (a launcher starts in ~)."""
    here = Path.cwd().resolve()
    if os.environ.get("SX_DIR") or any((p / ".sx").is_dir() and p != Path.home() for p in (here, *here.parents)):
        return _store()
    from .store import global_config

    for w in global_config().get("workspaces", []):
        if Path(w).is_dir():
            return Store(Path(w))
    return _store()


def _web_app(port: int) -> None:
    """Linux/Windows: the web UI in a browser app window (no Tauri build there)."""
    import shutil
    import socket
    import threading

    url = f"http://127.0.0.1:{port}"

    def open_window() -> None:
        for b in ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "microsoft-edge", "brave-browser"):
            exe = shutil.which(b)
            if exe:
                subprocess.Popen([exe, f"--app={url}", "--class=sx-app"], stdout=subprocess.DEVNULL,
                                 stderr=subprocess.DEVNULL, start_new_session=True)
                return
        import webbrowser

        webbrowser.open(url)

    no_window = os.environ.pop("SX_NO_WINDOW", None) is not None  # restarted after an update: the window is still open
    with socket.socket() as sock:
        running = sock.connect_ex(("127.0.0.1", port)) == 0
    if running:  # a server from an earlier launch: just open another window
        open_window()
        return
    from .server import serve_http

    store = _app_store()
    register_workspace(store.root)
    if not no_window:
        threading.Timer(0.5, open_window).start()
    serve_http(store, port=port)


def _install_launcher(port: int) -> Path:
    """Add a desktop entry (freedesktop: GNOME, KDE, …) so the app shows up in the app launcher."""
    import shutil

    data = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share")).expanduser()
    icon = "applications-science"
    src = Path(__file__).resolve().parents[2] / "app/src-tauri/icons/128x128@2x.png"
    if src.exists():
        dst = data / "icons/hicolor/256x256/apps/systematic-experiments.png"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        icon = str(dst)
    entry = data / "applications/systematic-experiments.desktop"
    entry.parent.mkdir(parents=True, exist_ok=True)
    entry.write_text(
        "[Desktop Entry]\nType=Application\nName=Systematic Experiments\nGenericName=ML experiment tracker\n"
        "Comment=Reproducible, shareable ML experiments (sx)\n"
        f'Exec="{sys.executable}" -m sx app --port {port}\nIcon={icon}\nTerminal=false\n'
        "Categories=Development;\nKeywords=sx;experiments;ml;\nStartupWMClass=sx-app\n")
    entry.chmod(0o755)
    if shutil.which("update-desktop-database"):
        subprocess.run(["update-desktop-database", str(entry.parent)], capture_output=True)
    return entry


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="sx", description="Systematic Experiments — reproducible, shareable ML experiments")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("init", help="create a workspace (.sx/) in this project")
    s.add_argument("path", nargs="?")
    s.add_argument("--no-gitignore", dest="gitignore", action="store_false", help="don't add .sx/ to .gitignore")
    s.set_defaults(fn=cmd_init)

    s = sub.add_parser("run", help="run a command as a recorded run: sx run -- python train.py")
    s.add_argument("--seeds", type=int, help="run N seeds (0..N-1) of the same experiment")
    s.add_argument("--seed-start", type=int, default=0)
    s.add_argument("--seed", type=int)
    s.add_argument("--parallel", type=int, default=1)
    s.add_argument("--benchmark")
    s.add_argument("--name")
    s.add_argument("--kind", default="run")
    s.add_argument("--tag", action="append")
    s.add_argument("--set", action="append", metavar="KEY=VALUE", help="config override (dotted keys ok)")
    s.add_argument("--allow-dirty", action="store_true")
    s.add_argument("--timeout", type=float)
    s.add_argument("command", nargs=argparse.REMAINDER)
    s.set_defaults(fn=cmd_run)

    s = sub.add_parser("rerun", help="re-execute a run from its manifest (same commit, config, seed)")
    s.add_argument("run")
    s.add_argument("--seed", type=int)
    s.add_argument("--no-worktree", action="store_true", help="use the current code instead of checking out the recorded commit")
    s.add_argument("--timeout", type=float)
    s.set_defaults(fn=cmd_rerun)

    s = sub.add_parser("resume", help="continue a run from a checkpoint as a new child run")
    s.add_argument("run")
    s.add_argument("--step", type=int)
    s.add_argument("--set", action="append", metavar="KEY=VALUE")
    s.add_argument("--timeout", type=float)
    s.set_defaults(fn=cmd_resume)

    s = sub.add_parser("ls", help="list runs")
    for f in ("kind", "status", "sweep", "benchmark", "metric"):
        s.add_argument(f"--{f}")
    s.add_argument("-n", type=int, default=50)
    s.set_defaults(fn=cmd_ls)

    s = sub.add_parser("show", help="show one run")
    s.add_argument("run")
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_show)

    s = sub.add_parser("diff", help="what differs between two runs (config, code, env, hardware)")
    s.add_argument("a")
    s.add_argument("b")
    s.set_defaults(fn=cmd_diff)

    s = sub.add_parser("sweep", help="hyperparameter sweeps")
    ss = s.add_subparsers(dest="sweep_cmd", required=True)
    x = ss.add_parser("create")
    x.add_argument("spec", help="sweep spec YAML")
    x.add_argument("--run", action="store_true", help="start it right away")
    x.add_argument("-v", "--verbose", action="store_true")
    x = ss.add_parser("run")
    x.add_argument("sweep")
    x.add_argument("--budget", type=int)
    x.add_argument("--parallel", type=int)
    x.add_argument("-v", "--verbose", action="store_true", help="stream trial output")
    x = ss.add_parser("report")
    x.add_argument("sweep")
    x.add_argument("--json", action="store_true")
    ss.add_parser("ls")
    s.set_defaults(fn=cmd_sweep)

    s = sub.add_parser("ablate", help="A/B tests: paired multi-seed comparisons of variants (run them from Python: sx.ablation)")
    ss = s.add_subparsers(dest="ab_cmd", required=True)
    x = ss.add_parser("report")
    x.add_argument("sweep")
    x.add_argument("--json", action="store_true")
    x = ss.add_parser("ladder", help="all rungs of a successive-halving ladder and how well short budgets predicted long ones")
    x.add_argument("group")
    x.add_argument("--json", action="store_true")
    ss.add_parser("ls")
    s.set_defaults(fn=cmd_ablate)

    s = sub.add_parser("promote", help="trial → candidate: re-run a config over several seeds")
    s.add_argument("run")
    s.add_argument("--seeds", type=int, default=5)
    s.add_argument("--parallel", type=int, default=1)
    s.add_argument("--set", action="append", metavar="KEY=VALUE")
    s.set_defaults(fn=cmd_promote)

    s = sub.add_parser("benchmark", help="define benchmarks")
    ss = s.add_subparsers(dest="bench_cmd", required=True)
    x = ss.add_parser("create")
    x.add_argument("id")
    x.add_argument("--metric", required=True)
    x.add_argument("--mode", choices=["max", "min"], default="max")
    x.add_argument("--min-seeds", type=int, default=5)
    x.add_argument("--epsilon", type=float, default=0.0)
    x.add_argument("--dataset")
    x.add_argument("--description")
    x.add_argument("--eval-metric")
    ss.add_parser("ls")
    s.set_defaults(fn=cmd_benchmark)

    s = sub.add_parser("board", help="benchmark results with reproducibility levels and Pareto fronts")
    s.add_argument("benchmark")
    s.add_argument("--trials", action="store_true", help="also list one-off sweep trials")
    s.set_defaults(fn=cmd_board)

    s = sub.add_parser("device", help="this device's profile")
    s.add_argument("device_cmd", nargs="?", choices=["show", "calibrate", "power"], default="show")
    s.set_defaults(fn=cmd_device)

    s = sub.add_parser("gc", help="apply checkpoint retention")
    s.add_argument("--dry-run", action="store_true")
    s.set_defaults(fn=cmd_gc)

    s = sub.add_parser("sync", help="share this workspace with other machines through a git remote (e.g. GitHub)")
    s.add_argument("action", nargs="?", default="now", choices=["now", "init", "status"])
    s.add_argument("--remote", help="init: git URL of an empty repository (first machine) or the shared one (others)")
    s.add_argument("--device", help="init: short tag for this machine, added to new ids (e.g. mba, pc)")
    s.add_argument("--checkpoints-dir", help="init: folder synced by e.g. Google Drive to mirror checkpoints into")
    s.add_argument("--auto-sync", type=float, metavar="MIN",
                   help="minutes between automatic syncs of a running run on this machine (0 = off; default 3)")
    s.add_argument("--no-push", action="store_true")
    s.set_defaults(fn=cmd_sync)

    s = sub.add_parser("merge-json", help=argparse.SUPPRESS)
    s.add_argument("base")
    s.add_argument("ours")
    s.add_argument("theirs")
    s.set_defaults(fn=lambda a: sys.exit(__import__("sx.sync", fromlist=["merge_files"]).merge_files(a.base, a.ours, a.theirs)))

    s = sub.add_parser("propose", help="experiment proposals: a base run + config changes + reasoning, run from the app or here")
    s.add_argument("action", choices=["list", "add", "run", "start", "settings"])
    s.add_argument("dataset")
    s.add_argument("id", nargs="?", help="proposal id (run, start)")
    s.add_argument("--title")
    s.add_argument("--why", default="")
    s.add_argument("--base", help="run whose config is the starting point")
    s.add_argument("--set", action="append", default=[], help="key=value change (repeatable)")
    s.add_argument("--seeds", default="0")
    s.add_argument("--author", default="claude")
    s.add_argument("--command", help="settings: training command, e.g. 'python train.py'")
    s.add_argument("--cwd", help="settings: working directory for the command")
    s.set_defaults(fn=cmd_propose)

    s = sub.add_parser("knowledge", help="what was learned about a dataset, with evidence (runs, sweeps, papers)")
    s.add_argument("action", choices=["list", "add", "update", "delete"])
    s.add_argument("dataset", help="dataset / benchmark id")
    s.add_argument("id", nargs="?", help="entry id (update, delete)")
    s.add_argument("--title")
    s.add_argument("--body", help="markdown; run-0123 / sweep-0004 in it become references")
    s.add_argument("--status", help="established | likely | hypothesis | refuted | open")
    s.add_argument("--ref", action="append", default=None, help="run id, sweep id, URL or citation (repeatable)")
    s.add_argument("--author", default="")
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_knowledge)

    s = sub.add_parser("pin", help="keep checkpoints from retention and sweep pruning (teachers, ensemble members)")
    s.add_argument("refs", nargs="+", help="run-0012 (latest kept checkpoint) or run-0012@500")
    s.add_argument("--unpin", action="store_true")
    s.set_defaults(fn=cmd_pin)

    s = sub.add_parser("reindex", help="rebuild the SQLite index from files")
    s.set_defaults(fn=cmd_reindex)

    s = sub.add_parser("findings", help="(re)compute findings: overfitting, plateaus, init, layers, lr, seeds")
    s.add_argument("runs", nargs="*")
    s.add_argument("--all", action="store_true", help="every ended run in the workspace")
    s.add_argument("--sweep", help="summarize a sweep instead: which findings go with good or bad trials")
    s.add_argument("-v", "--verbose", action="store_true")
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_findings)

    s = sub.add_parser("note", help="append a markdown note to a run")
    s.add_argument("run")
    s.add_argument("text", nargs="+")
    s.set_defaults(fn=cmd_note)

    s = sub.add_parser("ui", help="open the web UI")
    s.add_argument("--port", type=int, default=8765)
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--no-open", action="store_true")
    s.set_defaults(fn=cmd_ui)

    s = sub.add_parser("serve", help="serve the API (http, or --stdio for the desktop app)")
    s.add_argument("--stdio", action="store_true")
    s.add_argument("--workspace")
    s.add_argument("--port", type=int, default=8765)
    s.add_argument("--host", default="127.0.0.1")
    s.set_defaults(fn=cmd_serve)

    s = sub.add_parser("app", help="open the desktop app (Linux: the web UI in an app window)")
    s.add_argument("--port", type=int, default=8765, help="Linux: port of the local web UI")
    s.add_argument("--install", action="store_true", help="Linux: add Systematic Experiments to the app launcher")
    s.set_defaults(fn=cmd_app)

    a = p.parse_args(argv)
    try:
        a.fn(a)
    except KeyError as e:
        raise SystemExit(f"error: {e.args[0] if e.args else e}") from None
    except FileNotFoundError as e:
        raise SystemExit(f"error: {e}") from None


if __name__ == "__main__":
    main()
