"""Layer diagnostics: which layers do the heavy lifting, which are starved or wasted.

Two parts, both one line in a training script:

* ``sx.watch(model, every=50)`` — during training, every ``every`` optimizer
  steps it records per weight layer (Conv/Linear): gradient norm, update size
  relative to the weights, and — measured on what the *next* layer receives,
  i.e. after normalization / activation / pooling — the share of dead units and
  how many units are effectively used. Written to ``layers.jsonl``.

* ``sx.analyze_layers(model, batches, loss_fn)`` — after training, per layer:
    - importance share: first-order Taylor estimate of the loss change when a
      unit is removed, |x · dL/dx| on the next layer's input, summed per unit,
    - re-initialization sensitivity: loss when the layer is reset to its initial
      weights (≈1× → the layer learned little),
    - pruning curve: loss when the 25/50/75 % least important units are
      removed (zeroed at the next layer's input — exactly what deleting them
      does) — direct evidence for "this layer could be narrower",
    - effective width (participation ratio) and dead units,
  and turns them into a per-layer suggestion (shrink / grow / ok) written to
  ``layers_report.json`` (shown in the app's Layers tab).

Successors are found in module order (works for sequential conv/MLP stacks,
including conv → flatten → linear); layers without a recognizable successor
are measured on their own output.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Callable, Iterable

from .store import dumps

_MAX_ROWS = 4096  # activation rows sampled per layer for covariance statistics


def _weight_layers(model: Any) -> list[tuple[str, Any]]:
    import torch.nn as nn

    kinds = (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d)
    return [(n or type(m).__name__, m) for n, m in model.named_modules() if isinstance(m, kinds)]


def _width(mod: Any) -> int:
    return int(mod.weight.shape[0])


def _successors(layers: list[tuple[str, Any]]) -> dict[str, tuple[Any, str, int]]:
    """layer name → (next weight layer, 'conv'|'flat', positions per unit)."""
    import torch.nn as nn

    out = {}
    for (name, mod), (_, nxt) in zip(layers, layers[1:]):
        c = _width(mod)
        if not isinstance(mod, nn.Linear) and not isinstance(nxt, nn.Linear) and nxt.weight.shape[1] * nxt.groups == c:
            out[name] = (nxt, "conv", 1)
        elif isinstance(nxt, nn.Linear) and nxt.in_features % c == 0:
            out[name] = (nxt, "flat", nxt.in_features // c)
    return out


def _unit_view(x: Any, mode: str, per: int, c: int) -> Any:
    """Bring a tensor into (N, C, positions) form for per-unit statistics."""
    if mode == "flat":
        return x.reshape(x.shape[0], c, per)
    return x.reshape(x.shape[0], x.shape[1], -1)


def _rows(u: Any) -> Any:
    """(N, C, P) → (rows, C) float32, subsampled."""
    import torch

    u = u.detach()
    if u.shape[0] > 16:
        u = u[torch.randperm(u.shape[0], device=u.device)[:16]]
    r = u.movedim(1, -1).reshape(-1, u.shape[1])
    if r.shape[0] > _MAX_ROWS:
        r = r[torch.randint(0, r.shape[0], (_MAX_ROWS,), device=r.device)]
    return r.float()


def _unit_stats(rows: Any) -> dict:
    """Statistics of a (rows, C) sample of what the next layer receives from each unit."""
    import torch

    c = rows.shape[1]
    x = rows.cpu()
    std = x.std(0)
    ref = float(std.median()) or float(std.max()) or 1.0
    x = x - x.mean(0, keepdim=True)
    cov = (x.T @ x) / max(1, x.shape[0] - 1)
    try:
        ev = torch.linalg.eigvalsh(cov.double()).clamp_min(0).flip(0)
    except RuntimeError:
        ev = torch.diagonal(cov).double().sort(descending=True).values.clamp_min(0)
    tot = float(ev.sum())
    if tot > 0:
        pr = float(tot**2 / float((ev**2).sum()))
        k90 = int((torch.cumsum(ev, 0) / tot < 0.9).sum()) + 1
    else:
        pr, k90 = 0.0, 0
    return {
        "width": c,
        "dead_frac": float((std < 0.01 * ref).float().mean()),  # units that (almost) never vary: carry no information
        "eff_width": pr,  # participation ratio: ~ number of independent directions in use
        "util": pr / c if c else 0.0,
        "k90": k90,  # directions that explain 90 % of the variance
    }


HIST_BINS = 40


def histogram(t: Any, bins: int = HIST_BINS, max_n: int = 200_000) -> list | None:
    """[lo, hi, counts] of a tensor's values (subsampled to ``max_n``), or None if empty / not finite."""
    import torch

    x = (t.detach() if isinstance(t, torch.Tensor) else torch.as_tensor(__import__("numpy").asarray(t, dtype="float32"))).reshape(-1)
    if x.numel() == 0:
        return None
    if x.numel() > max_n:
        x = x[torch.randint(0, x.numel(), (max_n,), device=x.device)]
    x = x.float().cpu()
    x = x[torch.isfinite(x)]
    if x.numel() == 0:
        return None
    lo, hi = float(x.min()), float(x.max())
    if hi <= lo:
        hi = lo + 1e-12
    counts = torch.histc(x, bins=bins, min=lo, max=hi)
    return [lo, hi, [int(c) for c in counts.tolist()]]


class Watcher:
    """Hooks a model and periodically records per-layer training dynamics."""

    def __init__(self, model: Any, every: int = 50, run: Any = None, path: str | Path | None = None):
        from . import run as run_mod

        self.model = model
        self.every = max(1, int(every))
        self.run = run or run_mod.current()
        if path is None and self.run is None:
            raise RuntimeError("sx.watch needs an active run (call sx.init first) or an explicit path")
        self.path = Path(path) if path else self.run.dir / "layers.jsonl"
        self.hist_path = self.path.with_name("histograms.jsonl")
        self._hist: dict[str, list] = {}
        self.layers = _weight_layers(model)
        self.succ = _successors(self.layers)
        self.iter = 0
        self._armed = False
        self._rec: dict[str, dict] = {}
        self._prev: dict[str, tuple[int, Any]] = {}
        self.initial = {n: {k: v.detach().cpu().clone() for k, v in m.state_dict().items()} for n, m in self.layers}
        self._handles = [model.register_forward_pre_hook(self._on_step)]
        for name, mod in self.layers:
            self._handles.append(mod.register_forward_hook(self._fwd(name)))
            self._handles.append(mod.weight.register_hook(self._grad(name)))
            if name in self.succ:
                nxt, mode, per = self.succ[name]
                self._handles.append(nxt.register_forward_pre_hook(self._units(name, mode, per, _width(mod))))
        self._write_meta()

    def _on_step(self, module: Any, args: Any) -> None:
        if not module.training:
            return
        self._flush()
        self.iter += 1
        self._armed = self.iter == 1 or self.iter % self.every == 0
        if self._armed:
            self._rec = {}
            self._hist = {}
            for name, mod in self.layers:
                w = mod.weight.detach()
                h = histogram(w)
                if h:
                    self._hist[f"{name}/weights"] = h
                if getattr(mod, "bias", None) is not None:
                    hb = histogram(mod.bias)
                    if hb:
                        self._hist[f"{name}/biases"] = hb
                r = self._rec.setdefault(name, {})
                wn = float(w.norm())
                r["w_norm"] = wn
                prev = self._prev.get(name)
                if prev is not None and wn > 0:
                    it0, w0 = prev
                    r["update_ratio"] = float((w - w0).norm()) / wn / max(1, self.iter - it0)
                self._prev[name] = (self.iter, w.clone())

    def _fwd(self, name: str) -> Callable:
        def hook(mod: Any, inp: Any, out: Any) -> None:
            if self._armed and mod.training and hasattr(out, "dim"):
                r = self._rec.setdefault(name, {})
                o = out.detach()
                r["act_mean"], r["act_std"] = float(o.mean()), float(o.float().std())
                h = histogram(o)
                if h:
                    self._hist[f"{name}/activations"] = h
                if name not in self.succ:
                    r.update(_unit_stats(_rows(_unit_view(o, "conv", 1, o.shape[1]))))

        return hook

    def _units(self, name: str, mode: str, per: int, c: int) -> Callable:
        def hook(mod: Any, args: Any) -> None:
            if self._armed and mod.training and args and hasattr(args[0], "dim"):
                self._rec.setdefault(name, {}).update(_unit_stats(_rows(_unit_view(args[0].detach(), mode, per, c))))

        return hook

    def _grad(self, name: str) -> Callable:
        def hook(g: Any) -> None:
            if self._armed:
                r = self._rec.setdefault(name, {})
                gn = float(g.detach().norm())
                r["g_norm"] = gn
                h = histogram(g)
                if h:
                    self._hist[f"{name}/gradients"] = h
                if r.get("w_norm"):
                    r["g_ratio"] = gn / r["w_norm"]

        return hook

    def _write_meta(self) -> None:
        meta = {"kind": "meta", "every": self.every, "layers": [
            {"name": n, "type": type(m).__name__, "shape": list(m.weight.shape), "params": sum(p.numel() for p in m.parameters())}
            for n, m in self.layers
        ]}
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(dumps(meta) + "\n")

    def _flush(self) -> None:
        if self._armed and self._rec:
            step = None
            if self.run is not None and getattr(self.run, "_auto_step", 0) > 0:
                step = self.run._auto_step - 1  # last step passed to sx.log
            line = {"iter": self.iter, "step": step, "t": time.time(), "layers": self._rec}
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(dumps(line) + "\n")
            if self._hist:
                with open(self.hist_path, "a", encoding="utf-8") as f:
                    f.write(dumps({"iter": self.iter, "step": step, "h": self._hist}) + "\n")
        self._hist = {}
        self._armed = False
        self._rec = {}

    def close(self) -> None:
        self._flush()
        for h in self._handles:
            h.remove()
        self._handles = []


_watchers: dict[int, Watcher] = {}


def close_for_run(run: Any) -> None:
    """Called when a run finishes: flush and unhook its watchers."""
    for key, w in list(_watchers.items()):
        if w.run is run:
            w.close()
            _watchers.pop(key, None)


def watch(model: Any, every: int = 50, **kw: Any) -> Watcher:
    """Record per-layer training dynamics every ``every`` steps (see module doc)."""
    old = _watchers.pop(id(model), None)
    if old:
        old.close()
    w = Watcher(model, every=every, **kw)
    _watchers[id(model)] = w
    return w


# --------------------------------------------------------------------- analysis


def _layer_flops(mod: Any, out_shape: tuple) -> float:
    import torch.nn as nn

    w = mod.weight
    if isinstance(mod, nn.Linear):
        return 2.0 * w.shape[0] * w.shape[1]
    return 2.0 * w.shape[1] * math.prod(w.shape[2:]) * math.prod(out_shape[1:])


def analyze_layers(
    model: Any,
    batches: Iterable[tuple[Any, Any]],
    loss_fn: Callable[[Any, Any], Any],
    *,
    initial: dict | None = None,
    prune_fracs: tuple[float, ...] = (0.25, 0.5, 0.75),
    tolerance: float = 0.02,
    save: bool = True,
) -> dict:
    """Per-layer importance, re-init sensitivity, pruning curve and suggestions.

    ``batches``: a few (inputs, targets) pairs on the model's device (validation
    data is best). ``initial``: initial layer weights (taken from ``sx.watch``
    automatically when the model was watched).
    """
    import torch

    from . import run as run_mod

    batches = list(batches)
    layers = _weight_layers(model)
    succ = _successors(layers)
    out_layer = layers[-1][0] if layers else None
    if initial is None and id(model) in _watchers:
        initial = _watchers[id(model)].initial
    was_training = model.training
    model.eval()

    acts: dict[str, list] = {n: [] for n, _ in layers}
    imp: dict[str, Any] = {}
    shapes: dict[str, tuple] = {}
    probes: dict[str, Any] = {}  # name → tensor whose grad gives the Taylor score
    masks: dict[str, Any] = {}

    def own_out(name: str, mod: Any) -> Callable:
        def hook(m: Any, inp: Any, out: Any) -> Any:
            shapes[name] = tuple(out.shape)
            if name in succ:
                return None
            u = _unit_view(out, "conv", 1, out.shape[1])
            if name in masks:
                return out * masks[name].view(1, -1, *([1] * (out.dim() - 2)))
            if out.requires_grad:
                out.retain_grad()
                probes[name] = (out, u.shape)
            return None

        return hook

    def next_in(name: str, mode: str, per: int, c: int) -> Callable:
        def hook(m: Any, args: Any) -> Any:
            x = args[0]
            if name in masks:
                mk = masks[name]
                mk = mk.repeat_interleave(per) if mode == "flat" else mk
                return (x * mk.view(1, -1, *([1] * (x.dim() - 2))),) + tuple(args[1:])
            if x.requires_grad:
                x.retain_grad()
                probes[name] = (x, (x.shape[0], c, -1))
            return None

        return hook

    handles = []
    for name, mod in layers:
        handles.append(mod.register_forward_hook(own_out(name, mod)))
        if name in succ:
            nxt, mode, per = succ[name]
            handles.append(nxt.register_forward_pre_hook(next_in(name, mode, per, _width(mod))))

    def eval_loss() -> float:
        tot, n = 0.0, 0
        with torch.no_grad():
            for x, y in batches:
                tot += float(loss_fn(model(x), y)) * len(x)
                n += len(x)
        return tot / max(1, n)

    try:
        # 1) unit statistics + Taylor importance
        base_tot, base_n = 0.0, 0
        for x, y in batches:
            probes.clear()
            model.zero_grad(set_to_none=True)
            with torch.enable_grad():
                loss = loss_fn(model(x), y)
                loss.backward()
            base_tot += float(loss.detach()) * len(x)
            base_n += len(x)
            for name, (t, shape) in probes.items():
                u = t.detach().reshape(shape)
                acts[name].append(_rows(u))
                if t.grad is not None:
                    s = (u * t.grad.reshape(shape)).sum(-1)  # (N, C): first-order loss change if a unit is removed
                    imp[name] = imp.get(name, 0) + s.abs().mean(0).cpu()
        model.zero_grad(set_to_none=True)
        base = base_tot / max(1, base_n)
        hidden_imp = sum(float(v.sum()) for k, v in imp.items() if k != out_layer) or 1.0

        report_layers = []
        for name, mod in layers:
            is_out = name == out_layer
            rows = torch.cat(acts[name]) if acts[name] else None
            st = _unit_stats(rows) if rows is not None else {"width": _width(mod)}
            unit_imp = imp.get(name)
            rec: dict[str, Any] = {
                "name": name,
                "type": type(mod).__name__,
                "shape": list(mod.weight.shape),
                "params": sum(p.numel() for p in mod.parameters()),
                "flops": _layer_flops(mod, shapes.get(name, (1,))),
                "output_layer": is_out,
                "measured_at": "next layer input" if name in succ else "own output",
                **st,
                "importance": (float(unit_imp.sum()) / hidden_imp) if (unit_imp is not None and not is_out) else None,
            }
            if unit_imp is not None and float(unit_imp.sum()) > 0:
                srt = unit_imp.sort(descending=True).values
                rec["imp_k90"] = int((torch.cumsum(srt, 0) / srt.sum() < 0.9).sum()) + 1
                rec["unit_importance"] = [round(float(v), 6) for v in (unit_imp / unit_imp.sum())]

            # 2) re-initialization sensitivity
            saved = {k: v.detach().clone() for k, v in mod.state_dict().items()}
            try:
                if initial and name in initial:
                    mod.load_state_dict({k: v.to(saved[k].device) for k, v in initial[name].items()})
                elif hasattr(mod, "reset_parameters"):
                    mod.reset_parameters()
                rec["reinit_loss_ratio"] = eval_loss() / base if base > 0 else None
            finally:
                mod.load_state_dict(saved)

            # 3) pruning curve: remove the least important units
            curve = []
            if unit_imp is not None and not is_out:
                order = unit_imp.argsort()
                c = len(order)
                for f in prune_fracs:
                    k = int(round(c * f))
                    if k <= 0 or k >= c:
                        continue
                    mk = torch.ones(c, device=mod.weight.device)
                    mk[order[:k].to(mod.weight.device)] = 0
                    masks[name] = mk
                    try:
                        curve.append({"frac": f, "loss_ratio": eval_loss() / base if base > 0 else None})
                    finally:
                        masks.pop(name, None)
            rec["prune_curve"] = curve
            rec.update({"suggestion": "output", "suggested_width": rec["width"], "reasons": ["output layer: width is fixed by the task"]}
                       if is_out else _suggest(rec, tolerance))
            report_layers.append(rec)
    finally:
        for h in handles:
            h.remove()
        masks.clear()
        model.train(was_training)

    tot_params = sum(r["params"] for r in report_layers) or 1
    tot_flops = sum(r["flops"] for r in report_layers) or 1
    for r in report_layers:
        r["param_share"] = r["params"] / tot_params
        r["flop_share"] = r["flops"] / tot_flops
    report = {"created": time.time(), "base_loss": base, "batches": len(batches), "samples": base_n, "tolerance": tolerance,
              "layers": report_layers}
    cur = run_mod.current()
    if save and cur is not None:
        (cur.dir / "layers_report.json").write_text(dumps(report), encoding="utf-8")
    return report


def _suggest(r: dict, tol: float) -> dict:
    """Turn the measurements of one hidden layer into an actionable suggestion."""
    width = r.get("width") or 0
    reasons = []
    curve = [p for p in r.get("prune_curve", []) if p.get("loss_ratio") is not None]
    safe = [p["frac"] for p in curve if p["loss_ratio"] <= 1 + tol]
    dead = r.get("dead_frac") or 0
    reinit = r.get("reinit_loss_ratio")
    first = curve[0]["loss_ratio"] if curve else None
    if dead > 0.1:
        reasons.append(f"{dead:.0%} of units are dead (constant output)")
    if safe:
        f = max(safe)
        reasons.insert(0, f"removing the {int(f * 100)} % least important units costs ≤ {int(tol * 100)} % loss")
        return {"suggestion": "shrink", "suggested_width": max(1, int(math.ceil(width * (1 - f)))), "reasons": reasons}
    if reinit is not None and reinit < 1 + tol:
        reasons.insert(0, "resetting this layer to its initial weights barely changes the loss: it learned little")
        return {"suggestion": "shrink", "suggested_width": max(1, width // 2), "reasons": reasons}
    if first is not None and first > 1.15:
        reasons.insert(0, f"removing even the 25 % least important units raises the loss {first:.2f}×: every unit is needed")
        return {"suggestion": "grow", "suggested_width": int(math.ceil(width * 1.5)), "reasons": reasons}
    if first is not None:
        reasons.insert(0, f"removing 25 % of units raises the loss {first:.2f}×: width is about right")
    return {"suggestion": "ok", "suggested_width": width, "reasons": reasons}


def read_layer_series(path: Path) -> dict:
    """Parse layers.jsonl → {meta, series: [{iter, step, layers}]}."""
    meta: dict = {}
    series = []
    if not path.exists():
        return {"meta": meta, "series": series}
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        if d.get("kind") == "meta":
            meta = d
        elif "layers" in d:
            series.append(d)
    return {"meta": meta, "series": series}


def read_histograms(path: str | Path, max_slices: int = 60) -> dict:
    """histograms.jsonl → {tag: [{x, lo, hi, counts}]} (x = step if logged, else iteration), thinned to ``max_slices``."""
    import json

    p = Path(path)
    out: dict[str, list] = {}
    if not p.exists():
        return out
    for line in p.read_text().splitlines():
        try:
            d = json.loads(line)
        except ValueError:
            continue
        x = d.get("step") if d.get("step") is not None else d.get("iter")
        for tag, h in d.get("h", {}).items():
            out.setdefault(tag, []).append({"x": x, "lo": h[0], "hi": h[1], "counts": h[2]})
    for tag, sl in out.items():
        if len(sl) > max_slices:
            idx = sorted({round(i * (len(sl) - 1) / (max_slices - 1)) for i in range(max_slices)})
            out[tag] = [sl[i] for i in idx]
    return out
