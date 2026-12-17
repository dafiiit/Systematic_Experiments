"""Findings: structured, explainable diagnoses of a finished run.

A *detector* looks at one run (manifest, logged metrics, the layer dynamics
recorded by ``sx.watch`` and the report from ``sx.analyze_layers``) and returns
findings in one format::

    {
      "type": "overfitting",            # what was found (stable vocabulary)
      "detector": "fit",                # which detector found it
      "severity": "warn",               # info | warn | bad
      "title": "Overfitting",           # short human label
      "explanation": "val loss is 1.9× the train loss at the best epoch …",
      "evidence": {"val/loss@best": 0.012, "train/eval_loss@best": 0.0063, "gap": 1.9},
      "fix": {"text": "more regularization",
              "changes": [{"knob": "dropout", "op": "add", "by": 0.1, "param": "drop_fc"}, …]},
    }

``fix.changes`` uses a small vocabulary of *knobs* (lr, weight_decay, dropout,
epochs, width, augmentation, init, normalization, grad_clip, seeds) so that
proposers can act on findings without knowing the training script; ``param``
is the config key the knob most likely maps to, when one could be guessed.

Detectors are deliberately simple threshold rules over a few numbers: an LLM
(or a person) reads their output, so every finding says what it measured.

Findings are computed when a run finishes (``Run.finish``) and saved to
``findings.json`` in the run directory; ``sx findings`` recomputes them.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Callable

VERSION = 1
SEVERITY_RANK = {"bad": 0, "warn": 1, "info": 2}

DETECTORS: dict[str, Callable[["RunData"], list[dict]]] = {}


def register(name: str) -> Callable:
    def deco(fn: Callable) -> Callable:
        DETECTORS[name] = fn
        fn.detector_name = name  # type: ignore[attr-defined]
        return fn

    return deco


# ----------------------------------------------------------------------- data


class RunData:
    """Everything a detector may look at, loaded lazily from the run directory."""

    def __init__(self, manifest: dict, run_dir: Path | None = None, store: Any = None,
                 metrics: dict[str, list[tuple[int, float]]] | None = None,
                 series: list[dict] | None = None, report: dict | None = None):
        self.m = manifest or {}
        self.dir = Path(run_dir) if run_dir else None
        self.store = store
        self._metrics = metrics
        self._series = series
        self._report = report
        self._report_loaded = report is not None

    @classmethod
    def load(cls, store: Any, run_id: str) -> "RunData":
        return cls(store.load_manifest(run_id) or {}, store.run_dir(run_id), store)

    @property
    def id(self) -> str | None:
        return self.m.get("id")

    @property
    def config(self) -> dict:
        return self.m.get("config") or {}

    @property
    def metrics(self) -> dict[str, list[tuple[int, float]]]:
        """{name: [(step, value), …]} with non-numbers dropped (NaN/inf kept)."""
        if self._metrics is None:
            out: dict[str, list] = {}
            p = self.dir / "metrics.jsonl" if self.dir else None
            if p and p.exists():
                for line in p.read_text(encoding="utf-8").splitlines():
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    for k, v in (rec.get("m") or {}).items():
                        if isinstance(v, (int, float)) and not isinstance(v, bool):
                            out.setdefault(k, []).append((rec.get("s"), float(v)))
                        elif v is None or (isinstance(v, str) and v.lower() in ("nan", "inf", "-inf")):
                            out.setdefault(k, []).append((rec.get("s"), float("nan") if v is None else float(v)))
            self._metrics = out
        return self._metrics

    @property
    def series(self) -> list[dict]:
        if self._series is None:
            self._series = []
            if self.dir and (self.dir / "layers.jsonl").exists():
                from .diagnostics import read_layer_series

                self._series = read_layer_series(self.dir / "layers.jsonl")["series"]
        return self._series

    @property
    def report(self) -> dict | None:
        if not self._report_loaded:
            self._report_loaded = True
            p = self.dir / "layers_report.json" if self.dir else None
            if p and p.exists():
                try:
                    self._report = json.loads(p.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    self._report = None
        return self._report

    def values(self, key: str | None) -> list[float]:
        return [v for _, v in self.metrics.get(key, [])] if key else []

    def objective(self) -> tuple[str | None, str, float | None]:
        best = (self.m.get("outcome") or {}).get("best") or {}
        return best.get("metric"), best.get("mode", "max"), best.get("value")


# ------------------------------------------------------------------ helpers

_LOSS_TRAIN_EVAL = ("train/eval_loss", "train_eval/loss", "train/loss_eval")
_LOSS_TRAIN = ("train/loss", "loss/train", "train_loss", "loss")
_LOSS_VAL = ("val/loss", "valid/loss", "validation/loss", "loss/val", "val_loss", "eval/loss", "test/loss")

# knob → config keys it usually goes by (first match in the run's config wins)
KNOB_KEYS = {
    "lr": ("lr", "learning_rate", "optimizer.lr"),
    "weight_decay": ("wd", "weight_decay", "optimizer.weight_decay"),
    "dropout": ("dropout", "drop_fc", "drop", "p_dropout", "drop_conv"),
    "epochs": ("epochs", "max_epochs", "n_epochs", "steps", "max_steps"),
    "batch_size": ("batch_size", "bs", "batch"),
    "augmentation": ("aug", "augment", "augmentation"),
    "normalization": ("bn", "batch_norm", "norm"),
}


def _pick(metrics: dict, names: tuple[str, ...]) -> str | None:
    for n in names:
        if n in metrics and metrics[n]:
            return n
    return None


def _flat(cfg: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in cfg.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flat(v, key + "."))
        else:
            out[key] = v
    return out


def _param(rd: RunData, knob: str) -> str | None:
    flat = _flat(rd.config)
    for k in KNOB_KEYS.get(knob, ()):
        if k in flat:
            return k
    return None


def change(rd: RunData, knob: str, op: str, by: Any = None, **extra: Any) -> dict:
    """One suggested change; ``param`` is filled in when the config has a matching key."""
    c: dict = {"knob": knob, "op": op}
    if by is not None:
        c["by"] = by
    c.update(extra)
    p = _param(rd, knob)
    if p:
        c["param"] = p
        cur = _flat(rd.config).get(p)
        if cur is not None and not isinstance(cur, bool):
            c["current"] = cur
    return c


def finding(type: str, severity: str, title: str, explanation: str, evidence: dict,
            fix_text: str | None = None, changes: list[dict] | None = None, **extra: Any) -> dict:
    f = {"type": type, "severity": severity, "title": title, "explanation": explanation,
         "evidence": {k: (round(v, 6) if isinstance(v, float) and math.isfinite(v) else v) for k, v in evidence.items()}}
    if fix_text or changes:
        f["fix"] = {"text": fix_text or "", "changes": changes or []}
    f.update(extra)
    return f


def _finite(xs: list[float]) -> list[float]:
    return [x for x in xs if isinstance(x, (int, float)) and math.isfinite(x)]


def _median(xs: list[float]) -> float:
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def _at_step(points: list[tuple[int, float]], step: int) -> float | None:
    best = None
    for s, v in points:
        if s is None:
            continue
        if s <= step:
            best = v
        else:
            break
    return best


# ------------------------------------------------------------------ detectors


@register("fit")
def detect_fit(rd: RunData, overfit_ratio: float = 1.5, under_ratio: float = 1.1) -> list[dict]:
    """Over/underfitting from the train/val loss gap and the val trend."""
    mt = rd.metrics
    tk = _pick(mt, _LOSS_TRAIN_EVAL) or _pick(mt, _LOSS_TRAIN)
    vk = _pick(mt, _LOSS_VAL)
    if not tk or not vk:
        return []
    val = [(s, v) for s, v in mt[vk] if math.isfinite(v)]
    tr = [(s, v) for s, v in mt[tk] if math.isfinite(v)]
    if len(val) < 3 or len(tr) < 3:
        return []
    s_best, v_best = min(val, key=lambda p: p[1])
    t_best = _at_step(tr, s_best) or tr[-1][1]
    v_last, t_last = val[-1][1], tr[-1][1]
    if t_best <= 0:
        return []
    gap = v_best / t_best
    rise = v_last / v_best if v_best > 0 else 1.0
    ev = {f"{vk}@best": v_best, f"{tk}@best": t_best, "best_step": s_best, "gap": gap,
          f"{vk}@last": v_last, f"{tk}@last": t_last, "val_rise_after_best": rise}
    note = "" if tk in _LOSS_TRAIN_EVAL else " (train loss is measured in train mode, with dropout/augmentation, so the gap is understated)"
    out = []
    train_falls = t_last < 0.9 * t_best
    if rise > 1.15 and train_falls:
        out.append(finding(
            "overfitting", "bad" if rise > 1.4 else "warn", "Overfitting (val loss rising)",
            f"val loss rose {rise:.2f}× after its minimum at step {s_best} while the train loss kept falling: the model memorizes the training set{note}.",
            ev, "regularize more or stop at the best epoch",
            [change(rd, "dropout", "add", 0.1), change(rd, "weight_decay", "mul", 3), change(rd, "augmentation", "increase")]))
    elif gap > overfit_ratio:
        out.append(finding(
            "overfitting", "warn", "Overfitting (generalization gap)",
            f"at the best epoch val loss is {gap:.2f}× the train loss{note}.",
            ev, "more regularization or more (augmented) data",
            [change(rd, "dropout", "add", 0.1), change(rd, "weight_decay", "mul", 3), change(rd, "augmentation", "increase")]))
    elif gap < under_ratio:
        n = len(tr)
        t_mid = tr[int(n * 0.7)][1]
        still = t_last < 0.9 * t_mid
        if still:
            out.append(finding(
                "underfitting", "warn", "Underfitting (still improving)",
                f"val ≈ train loss (gap {gap:.2f}) and the train loss fell another {100 * (1 - t_last / t_mid):.0f} % in the last 30 % of training: it stopped before converging.",
                {**ev, f"{tk}@70%": t_mid}, "train longer (or a higher lr), regularization can go down",
                [change(rd, "epochs", "mul", 1.5), change(rd, "dropout", "add", -0.1), change(rd, "weight_decay", "mul", 1 / 3)]))
        else:
            out.append(finding(
                "underfitting", "info", "Underfitting (capacity-limited)",
                f"val ≈ train loss (gap {gap:.2f}) and the train loss has flattened: the model cannot fit the data better, so it is too small or too regularized.",
                {**ev, f"{tk}@70%": t_mid}, "bigger model (see narrow layers) and less regularization",
                [change(rd, "width", "increase"), change(rd, "dropout", "add", -0.1), change(rd, "weight_decay", "mul", 1 / 3)]))
    return out


@register("plateau")
def detect_plateau(rd: RunData) -> list[dict]:
    """Flat loss early on (stuck, e.g. predicting the mean) and late convergence."""
    mt = rd.metrics
    tk = _pick(mt, _LOSS_TRAIN) or _pick(mt, _LOSS_TRAIN_EVAL)
    vk = _pick(mt, _LOSS_VAL)
    out = []
    xs = _finite(rd.values(tk))
    if len(xs) >= 6:
        n = len(xs)
        first, third, last = xs[0], min(xs[: max(2, n // 3)]), min(xs)
        if first > 0 and last > 0.85 * first:
            out.append(finding(
                "plateau", "bad", "Never learned",
                f"{tk} only went from {first:.4g} to {last:.4g} over the whole run ({100 * (1 - last / first):.0f} % better): the model is stuck, typically predicting the mean.",
                {f"{tk}@first": first, f"{tk}@min": last, "points": n},
                "check lr (too low or too high), normalization and initialization",
                [change(rd, "lr", "mul", 3), change(rd, "normalization", "enable"), change(rd, "init", "kaiming")]))
        elif first > 0 and third > 0.9 * first and last < 0.7 * first:
            out.append(finding(
                "plateau", "warn", "Slow start",
                f"{tk} barely moved in the first third of training ({first:.4g} → {third:.4g}) and only improved later: early epochs are wasted.",
                {f"{tk}@first": first, f"{tk}@first_third_min": third, f"{tk}@min": last},
                "warm up faster, raise the initial lr or fix the initialization",
                [change(rd, "lr", "mul", 2), change(rd, "init", "kaiming")]))
    vs = _finite(rd.values(vk))
    if len(vs) >= 8 and not out:
        n = len(vs)
        lo = min(vs)
        reached = next(i for i, v in enumerate(vs) if v <= 1.05 * lo)
        k = max(2, int(n * 0.3))
        before = min(vs[: n - k])
        if reached < 0.4 * n:
            out.append(finding(
                "plateau", "warn", "Stalled early",
                f"{vk} came within 5 % of its minimum {lo:.4g} after {reached + 1} of {n} evaluations and never improved again: training sat on a plateau for {100 * (1 - (reached + 1) / n):.0f} % of the run (often a trivial solution such as predicting the mean, or a too-small lr after warm-up).",
                {f"{vk}@min": lo, "reached_at_eval": reached + 1, "evals": n},
                "raise the lr, add normalization, or change the architecture; more epochs will not help",
                [change(rd, "lr", "mul", 3), change(rd, "normalization", "enable")]))
        elif before > 0 and lo > 0.99 * before:
            out.append(finding(
                "converged", "info", "Converged",
                f"{vk} did not improve in the last {k} of {n} evaluations ({before:.4g} → {lo:.4g}): more epochs alone will not help.",
                {f"{vk}@min_before_last_30%": before, f"{vk}@min": lo, "evals": n},
                "spend compute on architecture or regularization, not longer training",
                [change(rd, "epochs", "mul", 0.7)]))
    return out


@register("stability")
def detect_stability(rd: RunData) -> list[dict]:
    """NaN/inf losses, spikes and oscillation."""
    mt = rd.metrics
    out = []
    keys = [k for k in (_pick(mt, _LOSS_TRAIN), _pick(mt, _LOSS_TRAIN_EVAL), _pick(mt, _LOSS_VAL)) if k]
    for k in dict.fromkeys(keys):
        xs = [v for _, v in mt[k]]
        bad = [i for i, v in enumerate(xs) if not math.isfinite(v)]
        if bad:
            out.append(finding(
                "diverged", "bad", "Diverged (NaN/inf)",
                f"{k} became {xs[bad[0]]} at point {bad[0]} of {len(xs)}: training blew up.",
                {"metric": k, "first_nonfinite_index": bad[0], "nonfinite": len(bad)},
                "lower the lr, clip gradients, check normalization",
                [change(rd, "lr", "mul", 0.3), change(rd, "grad_clip", "set", 1.0)]))
            return out
    if (rd.m.get("status") == "diverged"):
        out.append(finding("diverged", "bad", "Diverged", "the run was stopped as diverged.", {"status": "diverged"},
                           "lower the lr, clip gradients", [change(rd, "lr", "mul", 0.3), change(rd, "grad_clip", "set", 1.0)]))
        return out
    for k in dict.fromkeys(keys):
        xs = _finite([v for _, v in mt[k]])
        if len(xs) < 8:
            continue
        spikes = []
        for i in range(5, len(xs)):
            med = _median(xs[i - 5: i])
            if med > 0 and xs[i] > 3 * med:
                spikes.append((i, xs[i] / med))
        if spikes:
            worst = max(r for _, r in spikes)
            out.append(finding(
                "loss_spikes", "warn" if len(spikes) > 1 or worst > 5 else "info", "Loss spikes",
                f"{k} jumped above 3× its recent median {len(spikes)} time(s), worst {worst:.1f}×: steps are sometimes too large.",
                {"metric": k, "spikes": len(spikes), "worst_ratio": worst, "first_index": spikes[0][0]},
                "lower the peak lr or clip gradients",
                [change(rd, "lr", "mul", 0.5), change(rd, "grad_clip", "set", 1.0)]))
            break
    vk = _pick(mt, _LOSS_VAL)
    vs = _finite(rd.values(vk))
    if len(vs) >= 10:
        half = vs[len(vs) // 2:]
        d = [b - a for a, b in zip(half, half[1:])]
        flips = sum(1 for a, b in zip(d, d[1:]) if a * b < 0)
        amp = _median([abs(x) for x in d]) / (_median(half) or 1)
        frac = flips / max(1, len(d) - 1)
        if frac > 0.6 and amp > 0.08:
            out.append(finding(
                "oscillation", "warn", "Oscillating validation loss",
                f"in the second half {vk} changes direction {100 * frac:.0f} % of the time with typical steps of {100 * amp:.0f} % of its level: the optimizer bounces around the minimum.",
                {"metric": vk, "direction_changes": frac, "relative_step": amp},
                "decay the lr further at the end or use a larger batch",
                [change(rd, "lr", "mul", 0.5), change(rd, "batch_size", "mul", 2)]))
    return out


@register("init")
def detect_init(rd: RunData) -> list[dict]:
    """Signal and gradient scale per layer at the first recorded training step."""
    if not rd.series:
        return []
    first = rd.series[0]
    layers = first.get("layers") or {}
    names = list(layers)
    if len(names) < 2:
        return []
    hidden = names[:-1]  # the output layer's scale is set by the targets
    out = []
    stds = [(n, layers[n].get("act_std")) for n in hidden if layers[n].get("act_std")]
    if len(stds) >= 2:
        r = stds[-1][1] / stds[0][1]
        per = r ** (1 / (len(stds) - 1))
        ev = {"act_std@" + n: s for n, s in stds}
        ev.update({"ratio_last_first": r, "ratio_per_layer": per, "iter": first.get("iter")})
        if r < 0.1:
            out.append(finding(
                "vanishing_signal", "warn" if r > 0.02 else "bad", "Signal shrinks with depth at init",
                f"at the first step the activation scale falls {1 / r:.0f}× from {stds[0][0]} to {stds[-1][0]} (×{per:.2f} per layer): deeper layers start with tiny inputs and learn slowly.",
                ev, "He/Kaiming init for ReLU-like activations, normalization layers or residual connections",
                [change(rd, "init", "kaiming"), change(rd, "normalization", "enable")]))
        elif r > 10:
            out.append(finding(
                "exploding_signal", "warn" if r < 50 else "bad", "Signal grows with depth at init",
                f"at the first step the activation scale grows {r:.0f}× from {stds[0][0]} to {stds[-1][0]} (×{per:.2f} per layer).",
                ev, "smaller init gain or normalization layers",
                [change(rd, "init", "scale_down"), change(rd, "normalization", "enable")]))
    gr = [(n, layers[n].get("g_ratio")) for n in names if layers[n].get("g_ratio")]
    if len(gr) >= 2:
        lo, hi = min(gr, key=lambda t: t[1]), max(gr, key=lambda t: t[1])
        spread = hi[1] / lo[1]
        if spread > 100:
            out.append(finding(
                "gradient_imbalance", "warn", "Gradient scale differs a lot between layers",
                f"at the first step |grad|/|weight| is {spread:.0f}× larger in {hi[0]} than in {lo[0]}: one learning rate cannot suit both.",
                {"g_ratio@" + n: g for n, g in gr} | {"spread": spread},
                "normalization layers, or an adaptive optimizer / per-layer lr",
                [change(rd, "normalization", "enable")]))
    dead = [(n, layers[n].get("dead_frac")) for n in hidden if (layers[n].get("dead_frac") or 0) > 0.3]
    if dead:
        out.append(finding(
            "dead_at_init", "warn", "Dead units at initialization",
            "already at the first step " + ", ".join(f"{n}: {100 * d:.0f} %" for n, d in dead) + " of units are inactive.",
            {"dead_frac@" + n: d for n, d in dead}, "leaky activations, smaller negative bias, normalization",
            [change(rd, "init", "kaiming")]))
    return out


@register("layers")
def detect_layers(rd: RunData) -> list[dict]:
    """Too-narrow, too-wide and dead layers from the layer report (sx.analyze_layers)."""
    rep = rd.report
    if not rep:
        return []
    out = []
    hidden = [l for l in rep.get("layers", []) if not l.get("output_layer")]
    tot = sum(l.get("importance") or 0 for l in hidden) or 1.0
    for i, l in enumerate(hidden):
        kind = "conv" if str(l.get("type", "")).startswith("Conv") else "linear"
        ev = {"layer": l["name"], "type": l.get("type"), "index": i, "kind": kind, "width": l.get("width"),
              "suggested_width": l.get("suggested_width"), "importance_share": (l.get("importance") or 0) / tot,
              "param_share": l.get("param_share"), "dead_frac": l.get("dead_frac"), "reinit_loss_ratio": l.get("reinit_loss_ratio")}
        for p in l.get("prune_curve") or []:
            ev[f"prune{int(p['frac'] * 100)}_loss_ratio"] = p["loss_ratio"]
        reason = "; ".join((l.get("reasons") or [])[:2])
        sug = l.get("suggestion")
        if sug == "grow":
            out.append(finding(
                "layer_too_narrow", "warn", f"{l['name']} is too narrow",
                f"{l['name']} ({l.get('width')} units, {100 * ev['importance_share']:.0f} % of the importance): {reason}.",
                ev, f"widen {l['name']} to about {l.get('suggested_width')}",
                [{"knob": "width", "op": "set", "layer": l["name"], "kind": kind, "index": i, "from": l.get("width"), "to": l.get("suggested_width")}],
                layer=l["name"]))
        elif sug == "shrink":
            out.append(finding(
                "layer_too_wide", "info", f"{l['name']} is wider than needed",
                f"{l['name']} ({l.get('width')} units): {reason}.",
                ev, f"narrow {l['name']} to about {l.get('suggested_width')} to save parameters and compute",
                [{"knob": "width", "op": "set", "layer": l["name"], "kind": kind, "index": i, "from": l.get("width"), "to": l.get("suggested_width")}],
                layer=l["name"]))
        if (l.get("dead_frac") or 0) > 0.3:
            out.append(finding(
                "dead_units", "warn", f"Many dead units in {l['name']}",
                f"{100 * l['dead_frac']:.0f} % of the units in {l['name']} never vary on the evaluation data.",
                ev, "lower lr, leaky activation or better init; or narrow the layer",
                [change(rd, "lr", "mul", 0.5)], layer=l["name"]))
    return out


@register("lr")
def detect_lr(rd: RunData, high: float = 1e-2, low: float = 1e-4) -> list[dict]:
    """Learning rate from the per-step relative weight updates (healthy ≈ 1e-3)."""
    s = rd.series
    if len(s) < 3:
        return []
    late = s[len(s) // 3:]
    ratios = sorted(v["update_ratio"] for rec in late for v in (rec.get("layers") or {}).values() if v.get("update_ratio"))
    if not ratios:
        return []
    med = _median(ratios)
    ev = {"median_update_ratio": med, "p90_update_ratio": ratios[int(0.9 * (len(ratios) - 1))], "records": len(late)}
    if med > high:
        return [finding(
            "lr_too_high", "warn", "Learning rate too high",
            f"weights change by {med:.1e} of their norm per step (healthy ≈ 1e-3): updates are large and noisy.",
            ev, "halve the learning rate", [change(rd, "lr", "mul", 0.5)])]
    if med < low:
        return [finding(
            "lr_too_low", "warn", "Learning rate too low",
            f"weights change by only {med:.1e} of their norm per step (healthy ≈ 1e-3): training crawls.",
            ev, "double the learning rate", [change(rd, "lr", "mul", 2)])]
    return []


@register("seeds")
def detect_seeds(rd: RunData) -> list[dict]:
    """Is the result one lucky seed? Looks for repetitions of the same config."""
    metric, mode, value = rd.objective()
    if value is None or rd.store is None or not rd.m.get("group_key"):
        return []
    sibs = []
    try:
        rows = rd.store.query_runs("group_key=? AND status='finished'", (rd.m["group_key"],))
    except Exception:  # noqa: BLE001 - an index problem must not break findings
        rows = []
    for r in rows:
        e = (r.get("summary") or {}).get(metric) or {}
        v = e.get("max") if mode == "max" else e.get("min")
        if v is not None and math.isfinite(v):
            sibs.append((r["id"], r.get("seed"), v))
    seeds = {s for _, s, _ in sibs}
    if len(seeds) < 2:
        return [finding(
            "single_seed", "info", "Single seed",
            f"{metric} = {value:.4g} comes from one seed only: it may be partly luck.",
            {"metric": metric, "value": value, "seeds": len(seeds) or 1},
            "re-run with 2–3 more seeds before trusting or building on it", [{"knob": "seeds", "op": "add", "by": 2}])]
    vals = [v for _, _, v in sibs]
    mean = sum(vals) / len(vals)
    sd = math.sqrt(sum((v - mean) ** 2 for v in vals) / (len(vals) - 1))
    cv = sd / abs(mean) if mean else 0.0
    ev = {"metric": metric, "n": len(vals), "mean": mean, "std": sd, "cv": cv, "min": min(vals), "max": max(vals),
          "this": value, "z": (value - mean) / sd if sd else 0.0, "runs": [i for i, _, _ in sibs]}
    if cv > 0.05:
        return [finding(
            "seed_noise", "warn", "Large seed-to-seed variation",
            f"{len(vals)} seeds of this config give {metric} {mean:.4g} ± {sd:.3g} ({100 * cv:.0f} %): differences smaller than that between configs are noise.",
            ev, "compare configs on several seeds, or reduce variance (lower lr, longer schedule)", [{"knob": "seeds", "op": "add", "by": 2}])]
    return [finding("seed_stable", "info", "Stable across seeds",
                    f"{len(vals)} seeds give {metric} {mean:.4g} ± {sd:.3g} ({100 * cv:.1f} %).", ev)]


@register("peers")
def detect_peers(rd: RunData) -> list[dict]:
    """Where the result ranks among finished runs of the same benchmark (or sweep group)."""
    metric, mode, value = rd.objective()
    if value is None or rd.store is None:
        return []
    if rd.m.get("benchmark"):
        where, args, scope = "benchmark=? AND status='finished'", (rd.m["benchmark"],), f"benchmark {rd.m['benchmark']}"
    elif rd.m.get("sweep"):
        where, args, scope = "sweep=? AND status='finished'", (rd.m["sweep"]["id"],), f"sweep {rd.m['sweep']['id']}"
    else:
        return []
    try:
        rows = rd.store.query_runs(where, args)
    except Exception:  # noqa: BLE001
        return []
    peers = []
    for r in rows:
        e = (r.get("summary") or {}).get(metric) or {}
        v = e.get("max") if mode == "max" else e.get("min")
        if v is not None and math.isfinite(v):
            peers.append((v, r))
    if len(peers) < 5:
        return []
    better = sum(1 for v, _ in peers if (v > value if mode == "max" else v < value))
    pct = 1 - better / len(peers)  # 1.0 = best
    bv, br = max(peers, key=lambda t: t[0]) if mode == "max" else min(peers, key=lambda t: t[0])
    rel = value / bv if bv else None
    ev = {"metric": metric, "value": value, "rank": better + 1, "of": len(peers), "percentile": pct, "best": bv, "best_run": br["id"],
          "relative_to_best": rel}
    if br["id"] == rd.id:
        return [finding("best_so_far", "info", f"Best of {len(peers)} runs",
                        f"{metric} = {value:.4g} is the best result in {scope}.", ev)]
    if pct > 0.25:
        return []
    mine, theirs = _flat(rd.config), _flat(br.get("config") or {})
    diff = {k: {"this": mine.get(k), "best": theirs.get(k)} for k in sorted(set(mine) | set(theirs))
            if mine.get(k) != theirs.get(k) and k != "seed"}
    return [finding(
        "far_behind_peers", "bad" if rel is not None and mode == "max" and rel < 0.5 else "warn", "Far behind comparable runs",
        f"{metric} = {value:.4g} ranks {better + 1} of {len(peers)} in {scope} (best {bv:.4g} by {br['id']}); the curves can look healthy, but the setup itself is weak. "
        f"It differs from the best run in: {', '.join(list(diff)[:8])}.",
        ev | {"config_diff": diff}, f"move towards {br['id']}'s setup (see config_diff)",
        [{"knob": "config", "op": "set", "param": k, "from": d["this"], "to": d["best"]} for k, d in list(diff.items())[:8]])]


@register("early_stop")
def detect_early_stop(rd: RunData) -> list[dict]:
    """What early stopping (``sx.earlystop``) decided: stopped, or could have stopped."""
    es = (rd.m.get("outcome") or {}).get("early_stop") or {}
    trig = es.get("trigger")
    if not trig:
        return []
    ev = {"rule": trig.get("rule"), "metric": trig.get("metric"), "stop_step": trig.get("step"),
          "best_step": trig.get("best_step"), "best_value": trig.get("best_value"), "evals": trig.get("eval")}
    restored = (rd.m.get("outcome") or {}).get("restored_best")
    if es.get("stopped", True):
        tail = f"; weights restored from step {restored}" if restored is not None else ""
        return [finding(
            "early_stop", "info", "Stopped early",
            f"training stopped at step {trig.get('step')} ({trig.get('rule')}): {trig.get('reason')}. "
            f"Best {trig.get('metric')} {trig.get('best_value'):.4g} at step {trig.get('best_step')}{tail}.",
            {**ev, "restored_step": restored})]
    after = es.get("evals_after") or 0
    total = (trig.get("eval") or 0) + after
    best = (rd.m.get("outcome") or {}).get("best") or {}
    later = (best.get("metric") == trig.get("metric") and best.get("step") is not None
             and trig.get("step") is not None and best["step"] > trig["step"]
             and isinstance(trig.get("best_value"), (int, float)) and isinstance(best.get("value"), (int, float))
             and abs(best["value"] - trig["best_value"]) > (trig.get("settings") or {}).get("min_delta", 0.005) * abs(trig["best_value"]))
    if later:  # it would have stopped too soon
        return [finding(
            "early_stop", "info", "Early stopping too eager",
            f"early stopping fired at step {trig.get('step')} ({trig.get('rule')}), but the run went on and reached "
            f"{best.get('value'):.4g} at step {best.get('step')} (vs {trig.get('best_value'):.4g} at step {trig.get('best_step')}).",
            {**ev, "evals_after": after, "later_best_step": best.get("step"), "later_best_value": best.get("value")},
            "raise early_stop patience or lower min_delta for this setup")]
    return [finding(
        "early_stop", "warn", "Could have stopped early",
        f"early stopping fired at step {trig.get('step')} ({trig.get('rule')}): {trig.get('reason')}. "
        f"The script kept going for {after} more evaluations ({100 * after / max(1, total):.0f} % of the run) "
        f"without beating step {trig.get('best_step')}.",
        {**ev, "evals_after": after},
        "end the epoch loop with `if sx.should_stop(): break`, then `sx.restore_best(model)`")]


# ------------------------------------------------------------------ running


def compute(rd: RunData, detectors: list[str] | None = None) -> dict:
    out, errors = [], {}
    for name in detectors or list(DETECTORS):
        try:
            for f in DETECTORS[name](rd) or []:
                f.setdefault("detector", name)
                out.append(f)
        except Exception as e:  # noqa: BLE001 - one broken detector must not hide the others
            errors[name] = f"{type(e).__name__}: {e}"
    out.sort(key=lambda f: SEVERITY_RANK.get(f["severity"], 3))
    res = {"version": VERSION, "run": rd.id, "created": time.time(), "status": rd.m.get("status"),
           "findings": out, "detectors": detectors or list(DETECTORS)}
    if errors:
        res["errors"] = errors
    rep = rd.report
    if rep:  # architecture context for proposers (widths of every layer, not only flagged ones)
        res["layers"] = [{"name": l["name"], "type": l.get("type"), "width": l.get("width"), "output": bool(l.get("output_layer"))}
                         for l in rep.get("layers", [])]
    return res


def compute_for_run(store: Any, run_id: str, save: bool = True) -> dict:
    rd = RunData.load(store, run_id)
    res = compute(rd)
    if save:
        (store.run_dir(run_id) / "findings.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    return res


def load(store: Any, run_id: str, compute_missing: bool = True) -> dict | None:
    """findings.json of a run; computed (and saved) if missing or outdated and the run has ended."""
    p = store.run_dir(run_id) / "findings.json"
    if p.exists():
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            if d.get("version") == VERSION:
                return d
        except json.JSONDecodeError:
            pass
    if not compute_missing:
        return None
    m = store.load_manifest(run_id) or {}
    if m.get("status") in ("running", "queued"):
        return compute(RunData(m, store.run_dir(run_id), store))  # live preview, not saved
    return compute_for_run(store, run_id)


def on_finish(run: Any) -> None:
    """Called from Run.finish; never raises."""
    try:
        rd = RunData(run.m, run.dir, getattr(run, "store", None))
        (Path(run.dir) / "findings.json").write_text(json.dumps(compute(rd), indent=1, default=str), encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass


# ------------------------------------------------------------------ sweeps


GENERIC_TITLES = {"layer_too_narrow": "A layer is too narrow", "layer_too_wide": "A layer is wider than needed",
                  "dead_units": "Many dead units in a layer", "plateau": "Plateau / stalled", "underfitting": "Underfitting",
                  "overfitting": "Overfitting"}


def sweep_summary(store: Any, sweep_id: str) -> dict:
    """How often each finding type occurs in a sweep's trials and how it goes with the objective."""
    from .sweep import sweep_trials

    sw = next((s for s in store.list_sweeps() if s["id"] == sweep_id), None) or {}
    mode = sw.get("mode", "max")
    trials = [t for t in sweep_trials(store, sweep_id) if t.get("status") not in ("killed", "running", "queued")]
    rows = []
    for t in trials:
        f = load(store, t["id"]) or {"findings": []}
        rows.append((t, {x["type"] for x in f["findings"]}, f["findings"]))
    scored = [(t["objective"], types) for t, types, _ in rows if t.get("objective") is not None]
    by_type: dict[str, dict] = {}
    for t, types, fs in rows:
        for x in fs:
            title = GENERIC_TITLES.get(x["type"], x["title"])
            e = by_type.setdefault(x["type"], {"type": x["type"], "title": title, "detector": x.get("detector"),
                                              "severity": x["severity"], "runs": [], "count": 0})
            if t["id"] not in e["runs"]:
                e["runs"].append(t["id"])
                e["count"] += 1
            if SEVERITY_RANK[x["severity"]] < SEVERITY_RANK[e["severity"]]:
                e["severity"] = x["severity"]
    for typ, e in by_type.items():
        w = [o for o, types in scored if typ in types]
        wo = [o for o, types in scored if typ not in types]
        e["share"] = e["count"] / max(1, len(rows))
        e["mean_with"] = sum(w) / len(w) if w else None
        e["mean_without"] = sum(wo) / len(wo) if wo else None
        e["n_with"], e["n_without"] = len(w), len(wo)
        if w and wo:
            diff = e["mean_with"] - e["mean_without"]
            e["effect"] = diff if mode == "max" else -diff  # > 0: runs with this finding do better
            allv = w + wo
            mu = sum(allv) / len(allv)
            sd = math.sqrt(sum((v - mu) ** 2 for v in allv) / len(allv)) or 1.0
            p = len(w) / len(allv)
            e["correlation"] = (diff / sd) * math.sqrt(p * (1 - p)) * (1 if mode == "max" else -1)  # point-biserial
        else:
            e["effect"] = e["correlation"] = None
    types = sorted(by_type.values(), key=lambda e: (-(abs(e["correlation"]) if e["correlation"] is not None else -1), -e["count"]))
    return {"sweep": sweep_id, "metric": sw.get("metric"), "mode": mode, "trials": len(rows), "types": types,
            "runs": {t["id"]: sorted(types_) for t, types_, _ in rows}}
