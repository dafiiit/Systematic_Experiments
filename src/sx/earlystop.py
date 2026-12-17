"""Early stopping: end training once the run's own diagnostics say more epochs won't help.

The rules are the online versions of two findings (see ``sx.findings``):

- **plateau** ("Stalled early" / "Converged"): the watched metric has not improved
  by more than ``min_delta`` (relative) for ``patience`` evaluations, or for
  ``patience_frac`` of the evaluations so far if that is more (a run that needed 60
  epochs to get somewhere gets more slack than one at epoch 12; lr schedules such as
  cosine often improve late).
- **overfit** ("Overfitting (val loss rising)"): the val loss sits more than
  ``overfit`` (relative) above its minimum for ``overfit_patience`` evaluations in
  a row while the train loss fell by another 10 % since that minimum, and the
  watched metric stopped improving too. This fires sooner than the plateau rule:
  memorization does not reverse.

The *watched* metric is the run's monitor (``sx.init(monitor=…)``, the benchmark's or
the sweep's metric) and otherwise the val loss. An *evaluation* is one ``sx.log``
call that contains it, so patience counts epochs when you evaluate once per epoch.

Early stopping is on by default and only *flags*: the training loop decides::

    for epoch in range(start, epochs):
        ...
        sx.log({"train/loss": tl, "val/loss": vl}, step=epoch)
        sx.checkpoint(epoch, model, opt)       # every evaluation: retention keeps last + best
        if sx.should_stop():
            break
    sx.restore_best(model)                     # weights of the best evaluation

A script that never asks still gets the decision recorded (``outcome.early_stop``
and a finding "Could have stopped early"). ``early_stop={"action": "raise"}`` makes
``sx.log`` raise ``sx.EarlyStopped`` instead (the run still ends as ``finished``),
for scripts you don't want to edit; code after the loop is skipped then.

Configure with ``sx.init(early_stop=…)``: ``False`` turns it off, a dict sets any of
:data:`DEFAULTS`. The environment variable ``SX_EARLY_STOP`` (``0``/``off``,
``1``/``on``, ``raise``, or a JSON dict) overrides it, so ``SX_EARLY_STOP=0 sx run …``
trains the full length without touching the script.
"""

from __future__ import annotations

import json
import math
import os
import sys
from typing import Any

DEFAULTS: dict[str, Any] = {
    "metric": None,          # watched metric; None: the run's monitor, else the val loss
    "mode": None,            # "min" | "max"; None: the monitor's mode, else min for losses
    "patience": 10,          # evaluations without a significant improvement → stop (plateau) …
    "patience_frac": 0.25,   # … or this fraction of the evaluations so far, whichever is more
    "min_delta": 0.005,      # significant = better by more than 0.5 % of the best value
    "overfit": 0.15,         # val loss this far (15 %) above its minimum …
    "overfit_patience": 3,   # … for this many evaluations in a row, train loss falling → stop
    "min_evals": 10,         # never stop before this many evaluations (warm-up, noisy start)
    "action": "flag",        # "flag": sx.should_stop() turns True | "raise": sx.log raises EarlyStopped
}

_VAL_LOSS = ("val/loss", "valid/loss", "validation/loss", "loss/val", "val_loss", "eval/loss", "test/loss")
_TRAIN_LOSS = ("train/eval_loss", "train_eval/loss", "train/loss_eval", "train/loss", "loss/train", "train_loss", "loss")


class EarlyStopped(Exception):
    """Raised by ``sx.log`` with ``early_stop={"action": "raise"}``; the run ends as ``finished``."""


def resolve(arg: Any) -> dict | None:
    """Settings from ``sx.init(early_stop=…)`` and ``SX_EARLY_STOP`` (env wins). None = off."""
    cfg: dict | None = dict(DEFAULTS)
    for src in (arg, _env()):
        if src is None:
            continue
        if src is False:
            cfg = None
        elif src is True:
            cfg = cfg or dict(DEFAULTS)
        elif isinstance(src, str):  # action name
            cfg = {**(cfg or DEFAULTS), "action": src}
        elif isinstance(src, dict):
            unknown = set(src) - set(DEFAULTS) - {"enabled"}
            if unknown:
                raise ValueError(f"early_stop: unknown setting(s) {sorted(unknown)}; known: {sorted(DEFAULTS)}")
            if src.get("enabled") is False:
                cfg = None
            else:
                cfg = {**(cfg or DEFAULTS), **{k: v for k, v in src.items() if k != "enabled"}}
    if cfg is not None and cfg.get("action") not in ("flag", "raise"):
        raise ValueError(f"early_stop: action must be 'flag' or 'raise', not {cfg.get('action')!r}")
    return cfg


def _env() -> Any:
    v = os.environ.get("SX_EARLY_STOP")
    if v is None or not v.strip():
        return None
    s = v.strip()
    low = s.lower()
    if low in ("0", "off", "false", "no"):
        return False
    if low in ("1", "on", "true", "yes"):
        return True
    if low in ("flag", "raise"):
        return low
    try:
        d = json.loads(s)
    except json.JSONDecodeError:
        raise ValueError(f"SX_EARLY_STOP={v!r}: use 0, 1, raise or a JSON object") from None
    if not isinstance(d, dict):
        raise ValueError(f"SX_EARLY_STOP={v!r}: use 0, 1, raise or a JSON object")
    return d


class EarlyStopper:
    """Watches the values passed to ``Run.log`` and decides when training should stop."""

    def __init__(self, cfg: dict, monitor: dict | None = None):
        self.cfg = cfg
        self.monitor = monitor or {}
        self.metric: str | None = cfg.get("metric")
        self.mode: str | None = cfg.get("mode")
        self.val_key: str | None = None
        self.train_key: str | None = None
        self.evals = 0
        self.best: float | None = None        # true best of the watched metric
        self.best_step: int | None = None
        self.best_eval = 0
        self.sig_best: float | None = None    # last *significant* best (patience counter)
        self.sig_eval = 0
        self.vl_min: float | None = None
        self.vl_min_step: int | None = None
        self.train_at_vl_min: float | None = None
        self.train_last: float | None = None
        self.over = 0                          # consecutive val evals above the overfit line
        self.triggered: dict | None = None

    # ------------------------------------------------------------- choosing keys
    def _pick_keys(self, values: dict) -> None:
        if self.metric is None:
            mon = self.monitor.get("metric")
            if mon:
                self.metric = mon
            else:
                self.metric = next((k for k in _VAL_LOSS if k in values), None)
        if self.metric and self.mode is None:
            if self.metric == self.monitor.get("metric") and self.monitor.get("mode"):
                self.mode = self.monitor["mode"]
            else:
                self.mode = "min" if "loss" in self.metric.lower() else "max"
        if self.val_key is None:
            self.val_key = next((k for k in _VAL_LOSS if k in values), None)
        if self.train_key is None:
            self.train_key = next((k for k in _TRAIN_LOSS if k in values), None)

    def _better(self, v: float, ref: float | None, delta: float = 0.0) -> bool:
        if ref is None or not math.isfinite(ref):
            return True
        margin = delta * abs(ref)
        return v < ref - margin if self.mode == "min" else v > ref + margin

    # ---------------------------------------------------------------- observing
    def observe(self, step: int, values: dict[str, float]) -> dict | None:
        """Feed one ``sx.log`` call. Returns the decision the first time it triggers."""
        if self.triggered is not None:
            return None
        self._pick_keys(values)
        if self.train_key in values and math.isfinite(values[self.train_key]):
            self.train_last = values[self.train_key]
        if self.val_key in values and math.isfinite(values[self.val_key]):
            vl = values[self.val_key]
            if self.vl_min is None or vl < self.vl_min:
                self.vl_min, self.vl_min_step, self.train_at_vl_min = vl, step, self.train_last
            if self.vl_min > 0 and vl > self.vl_min * (1 + self.cfg["overfit"]):
                self.over += 1
            else:
                self.over = 0
        if not self.metric or self.metric not in values or not math.isfinite(values[self.metric]):
            return None
        v = values[self.metric]
        self.evals += 1
        if self._better(v, self.best):
            self.best, self.best_step, self.best_eval = v, step, self.evals
        if self._better(v, self.sig_best, self.cfg["min_delta"]):
            self.sig_best, self.sig_eval = v, self.evals
        if self.evals < self.cfg["min_evals"]:
            return None
        since_best = self.evals - self.best_eval
        decision = None
        if (self.over >= self.cfg["overfit_patience"] and since_best >= self.cfg["overfit_patience"]
                and self.train_last is not None and self.train_at_vl_min is not None
                and self.train_last < 0.9 * self.train_at_vl_min):
            vl_now = values.get(self.val_key, float("nan"))
            rise = vl_now / self.vl_min if self.vl_min else float("nan")
            decision = {
                "rule": "overfit",
                "reason": (f"{self.val_key} is {rise:.2f}× its minimum (step {self.vl_min_step}) for "
                           f"{self.over} evaluations while {self.train_key} kept falling: the model memorizes the training set"),
                "val_rise": round(rise, 4),
            }
        elif self.evals - self.sig_eval >= max(self.cfg["patience"], math.ceil(self.cfg["patience_frac"] * self.evals)):
            decision = {
                "rule": "plateau",
                "reason": (f"{self.metric} has not improved by more than {100 * self.cfg['min_delta']:.1f} % "
                           f"for {self.evals - self.sig_eval} evaluations"),
            }
        if decision is None:
            return None
        self.triggered = {
            **decision, "step": int(step), "eval": self.evals, "metric": self.metric, "mode": self.mode,
            "best_step": self.best_step, "best_value": self.best,
            "settings": {k: v for k, v in self.cfg.items() if k not in ("metric", "mode")},
        }
        print(f"[sx] early stop at step {step}: {decision['reason']}. Best {self.metric} = {self.best:.6g} "
              f"at step {self.best_step}.", file=sys.stderr)
        return self.triggered

    @property
    def should_stop(self) -> bool:
        return self.triggered is not None

    def state(self) -> dict:
        """What goes into ``outcome.early_stop`` (also while the run is still going)."""
        return {"metric": self.metric, "mode": self.mode, "evals": self.evals,
                "best_step": self.best_step, "best_value": self.best, "trigger": self.triggered}
