"""A/B tests (ablations): does a change help, or is it noise?

An ablation is a base config, a set of named variants (each a small set of
overrides on top of the base) and a list of seeds. Every variant runs on every
seed, interleaved seed-major (seed 0 for all variants, then seed 1, ...), so
machine drift hits all variants alike and a partial ablation is still balanced.
Variant and baseline share seeds, so differences are *paired* by seed.

Stored as a grid sweep (space ``seed × variant``), so it is resumable, shows up
in the app like any sweep, and every trial is a normal run.

Fidelity (how long to train) is a first-class axis: ``ladder`` runs the
variants at a short budget, keeps the best fraction, re-runs those at a longer
budget, ... (successive halving), and reports how well each short budget
predicted the next one (rank correlation). That number says how short future
screens can safely be.

    from sx.ablation import create_ablation, run_ablation, ablation_report
    ab = create_ablation(store, "tta", base=cfg, variants={"tta": {"tta": True}}, seeds=[0, 1, 2])
    run_ablation(store, ab["id"], train)
    print(format_report(ablation_report(store, ab["id"])))
"""

from __future__ import annotations

import math
from typing import Any, Callable

from .config import Config
from .store import Store, get_store
from .sweep import create_sweep, run_sweep, sweep_trials

BASELINE = "base"


# ------------------------------------------------------------------ statistics


def _betacf(a: float, b: float, x: float) -> float:
    qab, qap, qam = a + b, a + 1, a - 1
    c, d = 1.0, 1 - qab * x / qap
    d = 1 / (d if abs(d) > 1e-300 else 1e-300)
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1 + aa * d
        d = 1 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1 + aa / c if abs(1 + aa / c) > 1e-300 else 1e-300
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1 + aa * d
        d = 1 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1 + aa / c if abs(1 + aa / c) > 1e-300 else 1e-300
        de = d * c
        h *= de
        if abs(de - 1) < 1e-12:
            break
    return h


def _betai(a: float, b: float, x: float) -> float:
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    lb = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x)
    if x < (a + 1) / (a + b + 2):
        return math.exp(lb) * _betacf(a, b, x) / a
    return 1 - math.exp(lb) * _betacf(b, a, 1 - x) / b


def t_pvalue(t: float, df: int) -> float:
    """Two-sided p-value of Student's t."""
    if df <= 0 or not math.isfinite(t):
        return float("nan") if not math.isfinite(t) else 1.0
    return _betai(df / 2, 0.5, df / (df + t * t))


def _mean_sd(xs: list[float]) -> tuple[float, float]:
    n = len(xs)
    m = sum(xs) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1)) if n > 1 else float("nan")
    return m, sd


def spearman(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 3:
        return None

    def ranks(v):
        o = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        for k, i in enumerate(o):
            r[i] = float(k)
        return r

    rx, ry = ranks(xs), ranks(ys)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den else None


# ---------------------------------------------------------------------- create


def create_ablation(store: Store | None, name: str, *, base: dict, variants: dict[str, dict], seeds: list[int] | int = 3,
                    metric: str, mode: str = "max", baseline: str = BASELINE, benchmark: str | None = None,
                    group: str | None = None, per_sample: str | None = None, description: str = "",
                    keep_checkpoints: int | None = None) -> dict:
    """Create (or return the existing) ablation called ``name``.

    ``variants`` maps a name to overrides on ``base``; the baseline (``base`` by
    default) is added automatically. ``per_sample``: a file each run writes to its
    run directory with one loss value per evaluation sample (numpy .npy); enables a
    paired test over samples (how much of a difference is val-set luck).
    ``keep_checkpoints``: by default every run keeps its checkpoints, since A/B runs
    are later reused as ensemble members or teachers; pass k to keep only the top k.
    """
    store = store or get_store()
    for s in store.list_sweeps():
        if s.get("name") == name and (s.get("options") or {}).get("ablation"):
            return s
    seeds = list(range(seeds)) if isinstance(seeds, int) else list(seeds)
    variants = {baseline: {}, **{k: v for k, v in variants.items() if k != baseline}}
    return create_sweep(store, {
        "name": name, "strategy": "grid", "metric": metric, "mode": mode, "benchmark": benchmark, "group": group,
        "space": {"seed": seeds, "variant": list(variants)},  # seed-major: every variant gets seed k before seed k+1
        "keep_checkpoints": keep_checkpoints,
        "options": {"ablation": {"base": base, "variants": variants, "baseline": baseline, "per_sample": per_sample}},
        "description": description or f"A/B: {', '.join(v for v in variants if v != baseline)} vs {baseline}",
    })


def variant_config(sweep: dict, variant: str, seed: int) -> dict:
    ab = sweep["options"]["ablation"]
    return {**ab["base"], **ab["variants"][variant], "seed": seed, "variant": variant}


def run_ablation(store: Store | None, sweep_id: str, fn: Callable[[dict], Any], *, on_trial: Callable[[dict], None] | None = None) -> list[dict]:
    """Run the remaining trials in-process; ``fn(config)`` must call ``sx.init``."""
    store = store or get_store()
    sweep = store.load_sweep(sweep_id)

    def wrapped(cfg: Config) -> Any:
        c = dict(cfg)
        return fn(variant_config(sweep, c["variant"], int(c["seed"])))

    return run_sweep(store, sweep_id, wrapped, on_trial=on_trial)


# ---------------------------------------------------------------------- report


def _final(store: Store, t: dict, metric: str) -> float | None:
    e = (t.get("summary") or {}).get(metric)
    if t.get("status") != "finished" or not e:
        return None
    v = e.get("last")
    return v if v is not None and math.isfinite(v) else None


def _per_sample(store: Store, run_id: str, fname: str | None):
    if not fname:
        return None
    p = store.run_dir(run_id) / fname
    if not p.exists():
        return None
    import numpy as np

    return np.load(p)


def ablation_report(store: Store | None, sweep_id: str, *, alpha: float = 0.05) -> dict:
    """Per variant: mean ± sd over seeds, paired difference to the baseline with a
    t-test over seeds, optionally a paired bootstrap over evaluation samples, and a
    verdict (better / worse / likely better / likely worse / inconclusive)."""
    store = store or get_store()
    sweep = store.load_sweep(sweep_id)
    ab = sweep["options"]["ablation"]
    metric, sign = sweep["metric"], (1 if sweep.get("mode", "max") == "max" else -1)
    by: dict[str, dict[int, dict]] = {v: {} for v in ab["variants"]}
    for t in sweep_trials(store, sweep_id):
        p = t.get("params") or {}
        v, s = p.get("variant"), p.get("seed")
        if v in by:
            by[v][int(s)] = t
    base = ab["baseline"]
    rows = []
    base_ps = {s: _per_sample(store, t["id"], ab.get("per_sample")) for s, t in by[base].items()}
    for v, trials in by.items():
        vals = {s: _final(store, t, metric) for s, t in trials.items()}
        ok = {s: x for s, x in vals.items() if x is not None}
        row: dict[str, Any] = {"variant": v, "overrides": ab["variants"][v], "n": len(ok),
                               "failed": sum(1 for t in trials.values() if t.get("status") not in ("finished", "running", "queued")),
                               "running": sum(1 for t in trials.values() if t.get("status") in ("running", "queued")),
                               "runs": [trials[s]["id"] for s in sorted(trials)]}
        if ok:
            row["mean"], row["sd"] = _mean_sd(list(ok.values()))
            row["values"] = {s: ok[s] for s in sorted(ok)}
        if v != base and ok:
            bvals = {s: _final(store, t, metric) for s, t in by[base].items()}
            pairs = [(ok[s], bvals[s]) for s in ok if bvals.get(s) is not None]
            if pairs:
                diffs = [a - b for a, b in pairs]
                md, sdd = _mean_sd(diffs)
                row["diff"] = md
                row["diff_rel"] = md / abs(_mean_sd([b for _, b in pairs])[0])
                row["n_pairs"] = len(diffs)
                if len(diffs) > 1 and sdd > 0:
                    se = sdd / math.sqrt(len(diffs))
                    row["diff_se"] = se
                    row["t"] = md / se
                    row["p"] = t_pvalue(md / se, len(diffs) - 1)
                elif len(diffs) > 1:
                    row["p"] = 0.0 if md != 0 else 1.0
            # paired bootstrap over evaluation samples (seed-averaged per-sample losses)
            vps = [x for x in (_per_sample(store, trials[s]["id"], ab.get("per_sample")) for s in ok) if x is not None]
            bps = [x for x in base_ps.values() if x is not None]
            if vps and bps:
                import numpy as np

                dv = np.mean(vps, 0) - np.mean(bps, 0)  # per-sample loss difference (negative = variant better)
                rng = np.random.default_rng(0)
                boots = dv[rng.integers(0, len(dv), (2000, len(dv)))].mean(1)
                row["sample_loss_diff"] = float(dv.mean())
                row["sample_ci"] = [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))]
                row["sample_win_rate"] = float((dv < 0).mean())
        row["verdict"] = _verdict(row, sign, alpha) if v != base else "baseline"
        rows.append(row)
    rows.sort(key=lambda r: (r["variant"] != base, -sign * r.get("mean", -sign * math.inf)))
    return {"id": sweep_id, "name": sweep["name"], "metric": metric, "mode": sweep.get("mode", "max"), "baseline": base,
            "base": ab["base"], "variants": rows}


def _verdict(row: dict, sign: int, alpha: float) -> str:
    if "diff" not in row:
        return "pending"
    p = row.get("p")
    good = sign * row["diff"] > 0
    if p is None:
        return "pending" if row.get("n_pairs", 0) < 2 else "inconclusive"
    if p < alpha:
        return "better" if good else "worse"
    if p < 4 * alpha:
        return "likely better" if good else "likely worse"
    return "inconclusive"


def format_report(rep: dict) -> str:
    out = [f"{rep['name']} ({rep['id']})  metric {rep['metric']} ({rep['mode']}), paired by seed vs '{rep['baseline']}'"]
    out.append(f"{'variant':24s} {'n':>2s} {'mean':>9s} {'sd':>7s} {'diff':>8s} {'rel':>7s} {'p':>6s}  {'samples: Δloss [95% CI] win':32s} verdict")
    for r in rep["variants"]:
        m = f"{r['mean']:9.1f}" if "mean" in r else f"{'-':>9s}"
        sd = f"{r['sd']:7.1f}" if r.get("sd") == r.get("sd") and "sd" in r else f"{'-':>7s}"
        d = f"{r['diff']:+8.1f}" if "diff" in r else f"{'':8s}"
        rel = f"{100 * r['diff_rel']:+6.1f}%" if "diff_rel" in r else f"{'':7s}"
        p = f"{r['p']:6.3f}" if r.get("p") is not None else f"{'':6s}"
        smp = ""
        if "sample_ci" in r:
            smp = f"{r['sample_loss_diff']:+.2e} [{r['sample_ci'][0]:+.1e},{r['sample_ci'][1]:+.1e}] {100 * r['sample_win_rate']:.0f}%"
        extra = f" ({r['running']} running)" if r.get("running") else ""
        out.append(f"{r['variant']:24s} {r['n']:2d} {m} {sd} {d} {rel} {p}  {smp:32s} {r['verdict']}{extra}")
    return "\n".join(out)


# ---------------------------------------------------------------------- fidelity


def ladder(store: Store | None, name: str, fn: Callable[[dict], Any], *, base: dict, variants: dict[str, dict],
           rungs: list[int], fidelity_key: str = "epochs", keep: float = 0.5, seeds: list[int] | int = 2,
           metric: str, mode: str = "max", baseline: str = BASELINE, **kw: Any) -> dict:
    """Successive halving over a fidelity (default: epochs).

    Rung r runs the surviving variants at ``fidelity_key = rungs[r]``; the best
    ``keep`` fraction (by mean, the baseline always kept) moves on. Each rung is an
    ablation named ``{name}/{fidelity_key}{value}`` in group ``name``. Returns the
    rung reports plus rank correlations between consecutive rungs.
    """
    store = store or get_store()
    alive = dict(variants)
    sign = 1 if mode == "max" else -1
    reports = []
    for i, r in enumerate(rungs):
        ab = create_ablation(store, f"{name}/{fidelity_key}{r}", base={**base, fidelity_key: r}, variants=alive, seeds=seeds,
                             metric=metric, mode=mode, baseline=baseline, group=name, **kw)
        run_ablation(store, ab["id"], fn)
        rep = ablation_report(store, ab["id"])
        reports.append(rep)
        if i == len(rungs) - 1:
            break
        ranked = sorted([v for v in rep["variants"] if v["variant"] != baseline and "mean" in v], key=lambda v: -sign * v["mean"])
        n_keep = max(1, math.ceil(keep * len(ranked)))
        alive = {v["variant"]: variants[v["variant"]] for v in ranked[:n_keep]}
    return {"name": name, "rungs": reports, "fidelity": fidelity_agreement(reports, baseline)}


def fidelity_agreement(reports: list[dict], baseline: str = BASELINE) -> list[dict]:
    """How well did each rung's ranking predict the next rung's? (Spearman over the
    variants present in both; top-1 agreement.)"""
    out = []
    for a, b in zip(reports, reports[1:]):
        ma = {v["variant"]: v["mean"] for v in a["variants"] if "mean" in v}
        mb = {v["variant"]: v["mean"] for v in b["variants"] if "mean" in v}
        common = [v for v in ma if v in mb]
        sign = 1 if a.get("mode", "max") == "max" else -1
        out.append({"from": a["name"], "to": b["name"], "n": len(common),
                    "spearman": spearman([ma[v] for v in common], [mb[v] for v in common]),
                    "same_best": bool(common) and max(common, key=lambda v: sign * ma[v]) == max(common, key=lambda v: sign * mb[v])})
    return out


def probe_agreement(store: Store | None, run_ids: list[str], *, probe_metric: str, final_metric: str) -> dict:
    """Budget probes logged inside runs (probe_metric at several steps) vs the final
    metric: per probe step, the Spearman correlation across runs. High correlation at
    step k means a k-epoch screen ranks configs like the full budget does."""
    store = store or get_store()
    from .api import Api

    api = Api(store)
    finals, probes = {}, {}
    for rid in run_ids:
        m = store.load_manifest(rid) or {}
        e = (m.get("summary") or {}).get(final_metric)
        if not e or m.get("status") != "finished":
            continue
        finals[rid] = e["last"]
        for pt in api.metrics(rid).get(probe_metric, []):
            step, val = pt[0], pt[1]
            probes.setdefault(int(step), {})[rid] = val
    out = {}
    for step, vals in sorted(probes.items()):
        common = [r for r in vals if r in finals]
        out[step] = {"n": len(common), "spearman": spearman([vals[r] for r in common], [finals[r] for r in common])}
    return out
