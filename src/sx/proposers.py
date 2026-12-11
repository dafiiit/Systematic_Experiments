"""Proposers: methods that pick the next experiment from everything run so far.

Every proposer is a function ``propose(ctx) -> (params, info)``. ``ctx`` holds
the search space, the history of finished/failed trials (including warm-start
sweeps), the optimization direction and a seeded RNG. ``info`` explains the
choice (prediction, uncertainty, acquisition value, reasoning) and is stored in
the trial's manifest, so methods can be compared after the fact: not only "which
found the best model fastest" but also "whose predictions were calibrated".

Built in:

* ``random``    — uniform baseline.
* ``tpe``       — Tree-structured Parzen Estimator (optuna).
* ``gp-ei``     — Gaussian process + expected improvement (exploit/explore trade-off).
* ``gp-ucb``    — Gaussian process + upper confidence bound.
* ``thompson``  — Gaussian process Thompson sampling: draws a plausible objective
                  function and evaluates its optimum, i.e. samples candidates in
                  proportion to the probability of being the optimum (an
                  information-oriented choice).
* ``doctor``    — diagnostics-guided: takes the best model so far, reads its layer
                  report (``sx.analyze_layers``) and training curves, and changes
                  layer widths / regularization / learning rate the way the
                  diagnosis says (shrink unused layers, grow saturated ones,
                  regularize when overfitting).

Register your own with ``@sx.proposers.register("name")``.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, field
from typing import Any, Callable

PROPOSERS: dict[str, Callable[["Context"], tuple[dict, dict]]] = {}


def register(name: str) -> Callable:
    def deco(fn: Callable) -> Callable:
        PROPOSERS[name] = fn
        return fn

    return deco


@dataclass
class Context:
    space: dict  # parsed space (sweep.parse_space)
    history: list[dict]  # [{params, objective (None = failed), status, id, ...}]
    mode: str = "max"
    rng: random.Random = field(default_factory=random.Random)
    n_init: int = 3
    options: dict = field(default_factory=dict)  # sweep spec "proposer" options
    store: Any = None
    seed: int = 0
    trial: int = 0

    @property
    def free(self) -> dict:
        return {k: p for k, p in self.space.items() if p["type"] != "fixed"}

    @property
    def done(self) -> list[dict]:
        return [h for h in self.history if h.get("status") not in ("running", "queued")]

    @property
    def good(self) -> list[dict]:
        return [h for h in self.done if h.get("objective") is not None]

    def best(self) -> dict | None:
        g = self.good
        if not g:
            return None
        return max(g, key=lambda h: h["objective"]) if self.mode == "max" else min(g, key=lambda h: h["objective"])


# ------------------------------------------------------------------ encoding


class Encoder:
    """Maps parameter dicts to points in the unit cube and back (one-hot for choices)."""

    def __init__(self, space: dict):
        self.space = {k: p for k, p in space.items() if p["type"] != "fixed"}
        self.slices: dict[str, tuple[int, int]] = {}
        i = 0
        self.arch_keys = [k for k, p in self.space.items() if p["type"] == "arch"]
        for k, p in self.space.items():
            if p["type"] == "arch":
                from .arch import FEATURE_NAMES

                w = len(FEATURE_NAMES)
            else:
                w = len(p["values"]) if p["type"] == "choice" else 1
            self.slices[k] = (i, i + w)
            i += w
        self.dim = i

    def encode(self, params: dict, only: str | None = None) -> list[float] | None:
        out = [0.0] * self.dim
        for k, p in self.space.items():
            if only is not None and k != only:
                continue
            v = params.get(k)
            a, b = self.slices[k]
            if p["type"] == "arch":
                if not isinstance(v, dict) or not v.get("blocks"):
                    return None
                from .arch import features

                out[a:b] = features(v)
                continue
            if v is None and p.get("when"):  # inactive conditional parameter: neutral position
                if p["type"] != "choice":
                    out[a] = 0.5
                continue
            if p["type"] == "choice":
                if v not in p["values"]:
                    return None
                out[a + p["values"].index(v)] = 1.0
                continue
            if v is None:
                return None
            lo, hi = float(p["low"]), float(p["high"])
            v = float(v)
            if p.get("log"):
                lo, hi, v = math.log(lo), math.log(hi), math.log(max(v, 1e-300))
            out[a] = min(1.0, max(0.0, (v - lo) / (hi - lo) if hi > lo else 0.5))
        return out

    def decode(self, x: list[float]) -> dict:
        params = {}
        for k, p in self.space.items():
            a, b = self.slices[k]
            if p["type"] == "arch":
                continue  # genomes are not decoded from features; candidates carry them
            if p["type"] == "choice":
                seg = list(x[a:b])
                params[k] = p["values"][seg.index(max(seg))]
                continue
            u = min(1.0, max(0.0, float(x[a])))
            lo, hi = float(p["low"]), float(p["high"])
            if p.get("log"):
                v = math.exp(math.log(lo) + u * (math.log(hi) - math.log(lo)))
            else:
                v = lo + u * (hi - lo)
            if p["type"] == "int":
                step = p.get("step", 1) if not p.get("log") else 1
                v = int(round((v - p["low"]) / step) * step + p["low"])
                v = min(p["high"], max(p["low"], v))
            params[k] = v
        return params

    def snap(self, x: list[float]) -> list[float]:
        if not self.arch_keys:
            return self.encode(self.decode(x)) or x
        d = self.decode(x)
        out = list(x)
        for k, p in self.space.items():
            if p["type"] == "arch":
                continue
            a, b = self.slices[k]
            out[a:b] = (self.encode({k: d[k]} | {o: None for o in self.space if o != k}, only=k) or x)[a:b]
        return out

    def names(self) -> list[str]:
        out = []
        for k, p in self.space.items():
            if p["type"] == "choice":
                out += [f"{k}={v}" for v in p["values"]]
            elif p["type"] == "arch":
                from .arch import FEATURE_NAMES

                out += [f"{k}.{n}" for n in FEATURE_NAMES]
            else:
                out.append(k)
        return out


def sample_params(space: dict, rng: random.Random) -> dict:
    from .sweep import _sample

    return {k: _sample(p, rng) for k, p in space.items() if p["type"] != "fixed"}


# ------------------------------------------------------------------ baselines


@register("random")
def propose_random(ctx: Context) -> tuple[dict, dict]:
    return sample_params(ctx.space, ctx.rng), {"method": "random", "explanation": "uniform random sample"}


@register("tpe")
def propose_tpe(ctx: Context) -> tuple[dict, dict]:
    try:
        import optuna
    except ImportError as e:  # pragma: no cover
        raise RuntimeError("proposer 'tpe' needs optuna: pip install optuna") from e
    import optuna.distributions as D

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    dists = {}
    for k, p in ctx.free.items():
        if p["type"] == "arch":
            continue  # TPE has no genome distribution: arch is mutated from the best trial below
        if p["type"] == "float":
            dists[k] = D.FloatDistribution(p["low"], p["high"], log=p["log"])
        elif p["type"] == "int":
            dists[k] = D.IntDistribution(p["low"], p["high"], log=p.get("log", False), step=1 if p.get("log") else p.get("step", 1))
        else:
            dists[k] = D.CategoricalDistribution(p["values"])
    study = optuna.create_study(
        direction="maximize" if ctx.mode == "max" else "minimize",
        sampler=optuna.samplers.TPESampler(seed=ctx.rng.randrange(2**31), n_startup_trials=ctx.n_init),
    )
    used = 0
    for h in ctx.done:
        params = {k: h["params"].get(k) for k in dists}
        try:
            if any(v is None or not dists[k]._contains(dists[k].to_internal_repr(v)) for k, v in params.items()):
                continue
        except (ValueError, TypeError):
            continue
        state = optuna.trial.TrialState.COMPLETE if h.get("objective") is not None else optuna.trial.TrialState.FAIL
        study.add_trial(optuna.trial.create_trial(params=params, distributions=dists, value=h.get("objective"), state=state))
        used += 1
    tr = study.ask(dists)
    params = dict(tr.params)
    info = {"method": "tpe", "history": used, "explanation": f"TPE density ratio over {used} trials"}
    for k, p in ctx.free.items():
        if p["type"] != "arch":
            continue
        from . import arch
        from .sweep import _sample

        best = ctx.best()
        g = best["params"].get(k) if best else None
        if isinstance(g, dict) and len(ctx.good) >= ctx.n_init:
            m = arch.random_mutation(g, ctx.rng, p.get("max_params"))
            params[k] = m[0] if m else g
            info.setdefault("changes", []).append(f"{k}: {m[1] if m else 'unchanged'} (mutation of {best['id']})")
        else:
            params[k] = _sample(p, ctx.rng)
    return params, info


# ------------------------------------------------------------- Gaussian process


def _np():
    import numpy as np

    return np


def _matern52(A: Any, B: Any, ls: Any) -> Any:
    np = _np()
    d = np.sqrt(np.maximum(((A[:, None, :] - B[None, :, :]) / ls) ** 2, 0).sum(-1))
    s5 = math.sqrt(5.0) * d
    return (1 + s5 + 5.0 / 3.0 * d * d) * np.exp(-s5)


class GP:
    """Small exact GP (Matern-5/2, ARD) with hyperparameters chosen by marginal likelihood."""

    def __init__(self, X: Any, y: Any, rng: random.Random):
        np = _np()
        self.X = X
        self.ym, self.ys = float(y.mean()), float(y.std() or 1.0)
        self.y = (y - self.ym) / self.ys
        n, d = X.shape
        r = np.random.default_rng(rng.randrange(2**31))
        best = None
        cands = [(np.full(d, 0.5), 0.05)] + [(np.exp(r.uniform(math.log(0.08), math.log(4.0), d)), float(np.exp(r.uniform(math.log(1e-3), math.log(0.5))))) for _ in range(256)]
        for ls, noise in cands:
            lml = self._lml(ls, noise)
            if lml is not None and (best is None or lml > best[0]):
                best = (lml, ls, noise)
        assert best is not None
        # Random search alone never beats the isotropic start in ~20 dims, which left every
        # lengthscale equal (no ARD). Refine per dimension by coordinate ascent on the LML.
        lml, ls, noise = best
        for _ in range(4):
            improved = False
            for j in list(range(d)) + [-1]:
                for f in (0.25, 0.5, 2.0, 4.0):
                    if j < 0:
                        ls2, n2 = ls, float(min(0.5, max(1e-3, noise * f)))
                    else:
                        ls2, n2 = ls.copy(), noise
                        ls2[j] = min(20.0, max(0.03, ls2[j] * f))
                    v = self._lml(ls2, n2)
                    if v is not None and v > lml + 1e-9:
                        lml, ls, noise, improved = v, ls2, n2, True
            if not improved:
                break
        self.ls, self.noise = ls, noise
        K = _matern52(X, X, self.ls) + (self.noise + 1e-8) * np.eye(n)
        self.L = np.linalg.cholesky(K)
        self.alpha = np.linalg.solve(self.L.T, np.linalg.solve(self.L, self.y))

    def _lml(self, ls: Any, noise: float) -> float | None:
        np = _np()
        n = len(self.y)
        K = _matern52(self.X, self.X, ls) + (noise + 1e-8) * np.eye(n)
        try:
            L = np.linalg.cholesky(K)
        except np.linalg.LinAlgError:
            return None
        a = np.linalg.solve(L.T, np.linalg.solve(L, self.y))
        # weak log-normal prior on lengthscales keeps them sane with few points
        prior = -0.5 * float((np.log(ls / 0.7) ** 2).sum()) / 1.5**2
        return float(-0.5 * self.y @ a - np.log(np.diag(L)).sum() - 0.5 * n * math.log(2 * math.pi)) + prior

    def predict(self, Xs: Any, full_cov: bool = False) -> tuple[Any, Any]:
        np = _np()
        Ks = _matern52(Xs, self.X, self.ls)
        mu = Ks @ self.alpha
        v = np.linalg.solve(self.L, Ks.T)
        if full_cov:
            cov = _matern52(Xs, Xs, self.ls) - v.T @ v
            return mu, cov
        var = np.maximum(1.0 - (v * v).sum(0), 1e-12)
        return mu, var

    def to_obj(self, z: Any) -> Any:
        return z * self.ys + self.ym


def _gp_data(ctx: Context, enc: Encoder) -> tuple[Any, Any, Callable, Callable]:
    """Training data for the GP: objective transformed so that larger is better
    (log for positive heavy-tailed objectives); failed trials get the worst value."""
    np = _np()
    vals = [h["objective"] for h in ctx.good]
    use_log = bool(vals) and min(vals) > 0 and max(vals) / min(vals) > 1.5
    sign = 1.0 if ctx.mode == "max" else -1.0

    def fwd(v: float) -> float:
        return sign * (math.log(v) if use_log else v)

    def inv(z: float) -> float:
        z = sign * z
        return math.exp(z) if use_log else z

    worst = min(fwd(v) for v in vals) if vals else 0.0
    X, y = [], []
    for h in ctx.done:
        x = enc.encode(h["params"])
        if x is None:
            continue
        X.append(x)
        y.append(fwd(h["objective"]) if h.get("objective") is not None else worst)
    return np.array(X, dtype=float), np.array(y, dtype=float), fwd, inv


def _arch_pool(ctx: Context, key: str, n: int = 160) -> list[dict]:
    """Candidate genomes for an arch parameter: edits suggested by the best trial's
    findings, random mutations of the best trials, and fresh random genomes."""
    from . import arch

    p = ctx.space[key]
    budget = p.get("max_params")
    good = sorted(ctx.good, key=lambda h: h["objective"], reverse=ctx.mode == "max")
    parents = [h for h in good if isinstance(h["params"].get(key), dict)][:5]
    pool: list[dict] = []
    if parents:
        fd = _findings(ctx.store, parents[0]["id"])
        g = parents[0]["params"][key]
        for g2, _ in arch.edits_from_findings(g, fd.get("findings") or []):
            g2 = arch.fit_budget(g2, budget) if budget else g2
            if g2:
                pool.append(g2)
    for j, h in enumerate(parents):
        g0 = h["params"][key]
        for _ in range(max(4, n // (2 * (j + 1)) // max(1, len(parents)))):
            g = g0
            for _ in range(ctx.rng.choice([1, 1, 2, 3])):
                m = arch.random_mutation(g, ctx.rng, budget)
                g = m[0] if m else g
            if g != g0:
                pool.append(g)
    while len(pool) < n:
        pool.append(arch.random_genome(ctx.rng, arch.spec_of(p)) if ctx.rng.random() < 0.5 or not p.get("init") else arch.initial(p, ctx.rng))
    return pool


def _candidates(ctx: Context, enc: Encoder, X: Any, y: Any, n_random: int = 2000, n_local: int = 400) -> tuple[Any, list[dict]]:
    """Candidate points (rows of C) and, per row, the genomes of any arch parameters."""
    np = _np()
    r = np.random.default_rng(ctx.rng.randrange(2**31))
    C = [enc.snap(list(r.uniform(0, 1, enc.dim))) for _ in range(n_random)]
    if len(y):
        top = np.argsort(-y)[: min(5, len(y))]
        for i in top:
            for s in (0.05, 0.15):
                for _ in range(n_local // 10):
                    C.append(enc.snap(list(np.clip(X[i] + r.normal(0, s, enc.dim), 0, 1))))
    G: list[dict] = [{} for _ in C]
    if enc.arch_keys:
        from .arch import features

        pools = {k: _arch_pool(ctx, k) for k in enc.arch_keys}
        feats = {k: [features(g) for g in pools[k]] for k in enc.arch_keys}
        for j in range(len(C)):
            for k in enc.arch_keys:
                q = int(r.integers(len(pools[k])))
                a, b = enc.slices[k]
                C[j][a:b] = feats[k][q]
                G[j][k] = pools[k][q]
    C = np.array(C, dtype=float)
    if len(X):
        # drop points that were already evaluated
        dmin = np.sqrt(((C[:, None, :] - X[None, :, :]) ** 2).sum(-1)).min(1)
        keep = dmin > 1e-6
        if keep.any():
            C, G = C[keep], [g for g, k in zip(G, keep) if k]
    return C, G


def _relevance(gp: GP, enc: Encoder) -> dict:
    """1/lengthscale per parameter, normalized: how strongly the GP thinks each matters."""
    out = {k: float((1.0 / gp.ls[a:b]).max()) for k, (a, b) in enc.slices.items()}
    tot = sum(out.values()) or 1.0
    return {k: round(v / tot, 4) for k, v in sorted(out.items(), key=lambda kv: -kv[1])}


def _gp_propose(ctx: Context, method: str) -> tuple[dict, dict]:
    np = _np()
    enc = Encoder(ctx.space)
    if len(ctx.good) < max(2, ctx.n_init) or enc.dim == 0:
        p, _ = propose_random(ctx)
        return p, {"method": method, "explanation": f"initial design: random until {max(2, ctx.n_init)} successful trials"}
    X, y, fwd, inv = _gp_data(ctx, enc)
    gp = GP(X, y, ctx.rng)
    C, G = _candidates(ctx, enc, X, gp.y)
    best_z = float(gp.y.max())
    if method == "thompson":
        perm = np.random.default_rng(ctx.rng.randrange(2**31)).permutation(len(C))[:1200]
        C, G = C[perm], [G[j] for j in perm]
        mu, cov = gp.predict(C, full_cov=True)
        w, V = np.linalg.eigh((cov + cov.T) / 2)
        f = mu + V @ (np.sqrt(np.maximum(w, 0)) * np.random.default_rng(ctx.rng.randrange(2**31)).normal(size=len(w)))
        i = int(np.argmax(f))
        mu_i, var_i = gp.predict(C[i : i + 1])
        acq = float(f[i])
        why = "Thompson sample: argmax of one plausible objective function drawn from the GP posterior"
    else:
        mu, var = gp.predict(C)
        sd = np.sqrt(var)
        if method == "gp-ucb":
            beta = float(ctx.options.get("beta", 2.0))
            a = mu + beta * sd
            why = f"max upper confidence bound (mean + {beta}·sd)"
        else:
            xi = float(ctx.options.get("xi", 0.01))
            z = (mu - best_z - xi) / sd
            Phi = 0.5 * (1 + np.vectorize(math.erf)(z / math.sqrt(2)))
            phi = np.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)
            a = (mu - best_z - xi) * Phi + sd * phi
            why = "max expected improvement over the best trial"
        i = int(np.argmax(a))
        mu_i, var_i = mu[i : i + 1], var[i : i + 1]
        acq = float(a[i])
    params = {**enc.decode(list(C[i])), **G[i]}
    z_mu, z_sd = float(mu_i[0]), float(math.sqrt(max(var_i[0], 0)))
    lo, hi = sorted((inv(gp.to_obj(z_mu - z_sd)), inv(gp.to_obj(z_mu + z_sd))))
    info = {
        "method": method,
        "pred_mean": inv(gp.to_obj(z_mu)),
        "pred_low": lo,
        "pred_high": hi,
        "acq": acq,
        "best_so_far": inv(gp.to_obj(best_z)),
        "history": len(X),
        "noise": float(gp.noise),
        "relevance": _relevance(gp, enc),
        "explanation": why,
    }
    for k in enc.arch_keys:
        from .arch import describe

        info.setdefault("changes", []).append(f"{k}: {describe(params[k])}")
    return params, info


@register("gp-ei")
def propose_gp_ei(ctx: Context) -> tuple[dict, dict]:
    return _gp_propose(ctx, "gp-ei")


@register("gp-ucb")
def propose_gp_ucb(ctx: Context) -> tuple[dict, dict]:
    return _gp_propose(ctx, "gp-ucb")


@register("thompson")
def propose_thompson(ctx: Context) -> tuple[dict, dict]:
    return _gp_propose(ctx, "thompson")


# ---------------------------------------------------------------------- doctor


def _clamp(space: dict, k: str, v: Any) -> Any:
    p = space.get(k)
    if not p or p["type"] in ("fixed", "choice"):
        return v
    v = min(p["high"], max(p["low"], v))
    return int(round(v)) if p["type"] == "int" else float(v)


@register("doctor")
def propose_doctor(ctx: Context) -> tuple[dict, dict]:
    """Findings-guided local search around the best model.

    Reads the best trial's findings (sx.findings: overfitting, plateaus, lr,
    layer widths …) and applies their suggested changes, mapping each knob to
    a config key with the options below.

    Spec options (``proposer: {doctor: {...}}`` in the sweep spec) say which
    config keys control what::

        conv: {base: width, growth: growth}   # conv widths = base * growth**i
        linear: [fc]                          # hidden linear widths, in order
        dropout: dropout                      # raised when overfitting
        weight_decay: wd                      # raised when overfitting
        lr: lr                                # tuned from update ratios
        epochs / batch_size / normalization   # optional, more knobs findings may turn
        check: "module:fn"                     # fn(params) -> None or why invalid;
                                              # size knobs are shrunk until it passes
    """
    opts = ctx.options
    best = ctx.best()
    if best is None or len(ctx.good) < ctx.n_init:
        p, _ = propose_random(ctx)
        return p, {"method": "doctor", "explanation": "initial design: random"}
    params = dict(best["params"])
    changes: list[str] = []
    space = ctx.space
    fd = _findings(ctx.store, best["id"])
    fs = fd.get("findings") or []
    used: list[str] = []
    # --- architecture genomes: the findings become structural edits (widen, add norm, deepen …)
    for k, p in ctx.free.items():
        if p["type"] != "arch" or not isinstance(params.get(k), dict):
            continue
        from . import arch

        steps = arch.edits_from_findings(params[k], fs)
        g = steps[-1][0] if steps else params[k]
        for _, why in steps:
            changes.append(f"{k}: {why}")
        if not steps or g in [h["params"].get(k) for h in ctx.history]:
            m = arch.random_mutation(g, ctx.rng, p.get("max_params"))
            if m:
                g = m[0]
                changes.append(f"{k}: {m[1]} (exploring: {'no structural finding' if not steps else 'edits already tried'})")
        if p.get("max_params") and arch.validate(g, p["max_params"]):
            g2 = arch.fit_budget(g, p["max_params"])
            if g2 is not None:
                changes.append(f"{k}: shrunk to fit {p['max_params'] / 1e6:.3g} M parameters")
                g = g2
        params[k] = g
        used += [f["type"] for f in fs if f.get("fix") and any(why.endswith(f["title"]) for _, why in steps)]
    # --- layer widths, from the layer findings (too narrow / too wide)
    target = {f["layer"]: f["fix"]["changes"][0]["to"] for f in fs
              if f["type"] in ("layer_too_narrow", "layer_too_wide") and f.get("fix") and f["fix"]["changes"][0].get("to")}
    arch = [l for l in fd.get("layers") or [] if not l.get("output")]
    conv = [l for l in arch if str(l.get("type", "")).startswith("Conv")]
    lin = [l for l in arch if l.get("type") == "Linear"]
    cv = opts.get("conv") or {}
    if conv and cv.get("base") in params and any(l["name"] in target for l in conv):
        tgt = [max(1, target.get(l["name"], l["width"])) for l in conv]
        n = len(tgt)
        ys = [math.log(t) for t in tgt]
        if cv.get("growth") in params and n > 1:
            xm, ym = (n - 1) / 2, sum(ys) / n
            g = sum((i - xm) * (y - ym) for i, y in enumerate(ys)) / sum((i - xm) ** 2 for i in range(n))
            params[cv["growth"]] = _clamp(space, cv["growth"], math.exp(g))
            base = math.exp(ym - g * xm)
        else:
            base = math.exp(sum(ys) / n)
        params[cv["base"]] = _clamp(space, cv["base"], base)
        changes.append("conv widths → " + ", ".join(f"{l['name']}:{l['width']}→{t}" for l, t in zip(conv, tgt) if l["width"] != t))
        used += [f["type"] for f in fs if f.get("layer") in {l["name"] for l in conv}]
    for key, l in zip(opts.get("linear") or [], lin):
        if key in params and l["name"] in target:
            f = next(f for f in fs if f.get("layer") == l["name"] and f["type"].startswith("layer_too"))
            params[key] = _clamp(space, key, target[l["name"]])
            changes.append(f"{key}: {l['width']}→{params[key]} ({f['title']}: {f['explanation'].split(': ', 1)[-1]})")
            used.append(f["type"])
    # --- everything else: each finding's suggested changes, worst findings first, one change per knob
    touched: set[str] = set()
    for f in fs:
        for c in (f.get("fix") or {}).get("changes") or []:
            key = opts.get(c.get("knob"))
            if not key or key not in params or params[key] is None or key in touched or c.get("knob") in ("width", "config", "seeds"):
                continue
            old = params[key]
            op, by = c.get("op"), c.get("by")
            if op == "mul" and isinstance(old, (int, float)) and not isinstance(old, bool):
                new = _clamp(space, key, old * by)
            elif op == "add" and isinstance(old, (int, float)) and not isinstance(old, bool):
                new = _clamp(space, key, old + by)
            elif op == "set" and "to" in c:
                new = _clamp(space, key, c["to"])
            elif op == "enable":
                new = True
            else:
                continue
            if new != old:
                params[key] = new
                touched.add(key)
                changes.append(f"{key}: {_fmt(old)}→{_fmt(new)} ({f['title'].lower()}: {f['explanation']})")
                used.append(f["type"])
    # --- never repeat a configuration: jitter continuous params a little
    seen = [h["params"] for h in ctx.history]
    jitter = float(opts.get("jitter", 0.1))
    tries = 0
    while (not changes or params in seen) and tries < 20:
        tries += 1
        k = ctx.rng.choice([k for k, p in ctx.free.items() if p["type"] in ("float", "int") and params.get(k) is not None] or list(ctx.free))
        p = space[k]
        if p["type"] == "choice":
            params[k] = ctx.rng.choice(p["values"])
        elif p["type"] == "arch":
            from .arch import random_mutation

            m = random_mutation(params[k], ctx.rng, p.get("max_params"))
            if m:
                params[k] = m[0]
        elif params.get(k) is None:
            continue
        else:
            f = math.exp(ctx.rng.gauss(0, jitter * (1 + tries / 5))) if p.get("log") or p["type"] == "int" else None
            params[k] = _clamp(space, k, params[k] * f if f else params[k] + ctx.rng.gauss(0, jitter * (p["high"] - p["low"])))
        if not changes:
            changes.append(f"no clear diagnosis: explore {k}")
    # --- respect hard constraints (e.g. a parameter budget): shrink the size knobs until valid
    check = _load_check(opts.get("check"))
    if check is not None:
        cv = opts.get("conv") or {}
        size_keys = [k for k in (cv.get("base"), *(opts.get("linear") or [])) if k in params]
        growth = cv.get("growth") if cv.get("growth") in params else None
        problem = check(params)
        first, steps = problem, 0
        while problem and steps < 60:
            steps += 1
            grown = [k for k in size_keys if params[k] > best["params"].get(k, params[k])]
            if steps <= 6 and grown:  # first give back what this proposal added
                for k in grown:
                    params[k] = _clamp(space, k, (params[k] + best["params"][k]) / 2)
            else:  # then shrink everything a bit, growth towards 1
                for k in size_keys:
                    params[k] = _clamp(space, k, params[k] * 0.9)
                if growth and params[growth] > 1.0:
                    params[growth] = _clamp(space, growth, max(1.0, params[growth] * 0.95))
            problem = check(params)
            if not problem and params in seen:  # shrinking landed on a tried config: nudge a non-size knob
                k = ctx.rng.choice([k for k, p in ctx.free.items() if p["type"] == "float" and k not in size_keys + [growth]] or list(ctx.free))
                p = space[k]
                params[k] = ctx.rng.choice(p["values"]) if p["type"] == "choice" else _clamp(space, k, params[k] * math.exp(ctx.rng.gauss(0, jitter)) if p.get("log") else params[k] + ctx.rng.gauss(0, jitter * (p["high"] - p["low"])))
                problem = check(params)
        if first:
            changes.append(f"shrunk to fit ({first})" + (" — still invalid" if problem else ": " + ", ".join(f"{k}={_fmt(params[k])}" for k in size_keys + ([growth] if growth else []))))
    return {k: params.get(k) for k in ctx.free}, {
        "method": "doctor",
        "base_trial": best["id"],
        "base_objective": best["objective"],
        "findings_used": sorted(set(used)),
        "changes": changes,
        "explanation": f"from {best['id']}: " + "; ".join(changes),
    }


def _load_check(spec: Any) -> Callable[[dict], str | None] | None:
    """``"module:function"`` → function(params) returning None if valid, else a reason."""
    if not spec:
        return None
    if callable(spec):
        return spec
    import importlib
    import os
    import sys

    if os.getcwd() not in sys.path:
        sys.path.insert(0, os.getcwd())
    mod, _, fn = str(spec).partition(":")
    return getattr(importlib.import_module(mod), fn)


def _fmt(v: Any) -> str:
    return f"{v:.3g}" if isinstance(v, float) else str(v)


def _findings(store: Any, run_id: str) -> dict:
    """The base trial's findings (sx.findings), computed on demand."""
    if store is None:
        return {}
    from .findings import load

    try:
        return load(store, run_id) or {}
    except Exception:  # noqa: BLE001 - no findings means a plain local search
        return {}
