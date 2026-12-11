"""Architectures as genomes: a typed list of blocks that compiles to PyTorch.

A genome is plain JSON, so it can live in a run's config, be hashed, diffed,
mutated and searched like any other hyperparameter::

    {"in": [1, 96, 96], "out": 30, "init": "kaiming",
     "blocks": [
       {"t": "conv", "c": 32, "k": 3, "s": 2, "norm": "bn", "act": "relu"},
       {"t": "res",  "c": 64, "s": 2, "act": "relu", "drop": 0.0},
       {"t": "sep",  "c": 96, "k": 3, "s": 1, "act": "relu"},
       {"t": "se",   "r": 8},
       {"t": "pool", "kind": "max"},
       {"t": "gap"},                       # or {"t": "flatten"}: spatial → vector
       {"t": "fc",   "c": 256, "act": "relu", "drop": 0.2}
     ]}

Block types (spatial ones before the single reducer, fc after it; the output
Linear to ``out`` is added automatically):

  conv  conv k×k, stride s, optional norm (bn|none), activation, Dropout2d
  res   residual basic block: two 3×3 convs + skip (1×1 conv when shape changes)
  sep   depthwise-separable conv (depthwise k×k + pointwise 1×1)
  se    squeeze-and-excitation channel attention (reduction r)
  pool  2×2 max/avg pooling (halves the resolution)
  gap   global average pooling → vector       flatten  keep the whole map
  fc    hidden fully connected layer

Shapes and parameter counts are computed analytically (no torch needed), so a
proposer can check a budget for thousands of candidates. ``build`` and the
classes it uses import only torch, so this file can be copied next to a
submission and rebuilt from ``hparams["genome"]``.

Module names are stable: block i lives at ``blocks.<i>``, the output layer at
``out``. ``block_of(layer_name)`` maps a diagnostics layer name back to i, which
is how layer findings ("blocks.3.c1 is too narrow") become genome edits.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import random
from typing import Any

SPATIAL = ("conv", "res", "sep", "se", "pool")
REDUCERS = ("gap", "flatten")
ACTS = ("relu", "leaky", "elu", "gelu", "silu")
WIDTH_TYPES = ("conv", "res", "sep", "fc")


# ------------------------------------------------------------------ analysis


def _out_hw(h: int, k: int, s: int) -> int:
    p = k // 2
    return (h + 2 * p - k) // s + 1


def analyze(genome: dict) -> dict:
    """Per-block shapes and parameter counts; ``error`` says why a genome is invalid."""
    c, h, w = genome.get("in", [1, 96, 96])
    rows, total, stage, err = [], 0, "spatial", None
    blocks = genome.get("blocks") or []
    if sum(1 for b in blocks if b.get("t") in REDUCERS) != 1:
        err = "needs exactly one gap/flatten block"
    n_vec = None
    for i, b in enumerate(blocks):
        t = b.get("t")
        p = 0
        if t in SPATIAL:
            if stage != "spatial":
                err = err or f"block {i} ({t}) comes after the reducer"
                break
            if t == "conv":
                k, s, co = int(b.get("k", 3)), int(b.get("s", 1)), int(b["c"])
                p = c * co * k * k + (2 * co if b.get("norm", "bn") == "bn" else co)
                c, h, w = co, _out_hw(h, k, s), _out_hw(w, k, s)
            elif t == "res":
                s, co = int(b.get("s", 1)), int(b["c"])
                p = c * co * 9 + 2 * co + co * co * 9 + 2 * co
                if s != 1 or c != co:
                    p += c * co + 2 * co
                c, h, w = co, _out_hw(h, 3, s), _out_hw(w, 3, s)
            elif t == "sep":
                k, s, co = int(b.get("k", 3)), int(b.get("s", 1)), int(b["c"])
                p = c * k * k + 2 * c + c * co + 2 * co
                c, h, w = co, _out_hw(h, k, s), _out_hw(w, k, s)
            elif t == "se":
                r = max(1, c // int(b.get("r", 8)))
                p = c * r + r + r * c + c
            elif t == "pool":
                h, w = h // 2, w // 2
            if h < 1 or w < 1:
                err = err or f"block {i} ({t}) shrinks the map below 1×1"
                break
            rows.append({"i": i, "t": t, "shape": [c, h, w], "params": p})
        elif t in REDUCERS:
            stage = "vector"
            n_vec = c if t == "gap" else c * h * w
            rows.append({"i": i, "t": t, "shape": [n_vec], "params": 0})
        elif t == "fc":
            if stage != "vector":
                err = err or f"block {i} (fc) comes before the reducer"
                break
            co = int(b["c"])
            p = n_vec * co + co
            n_vec = co
            rows.append({"i": i, "t": t, "shape": [co], "params": p})
        else:
            err = err or f"block {i}: unknown type {t!r}"
            break
        total += p
    out_p = (n_vec or 0) * int(genome.get("out", 1)) + int(genome.get("out", 1))
    total += out_p
    return {"blocks": rows, "out_params": out_p, "params": total, "error": err}


def count_params(genome: dict) -> int:
    return analyze(genome)["params"]


def validate(genome: dict, max_params: float | None = None) -> str | None:
    """None if the genome builds (and fits the budget), else the reason."""
    a = analyze(genome)
    if a["error"]:
        return a["error"]
    if not any(b["t"] in ("conv", "res", "sep") for b in genome["blocks"]):
        return "needs at least one conv/res/sep block"
    if max_params and a["params"] >= max_params:
        return f"{a['params'] / 1e6:.2f} M parameters exceeds the {max_params / 1e6:.3g} M limit"
    return None


def describe(genome: dict) -> str:
    """Compact one-line form, e.g. ``c32s2 r64s2 sep96 se gap fc256``."""
    parts = []
    for b in genome.get("blocks", []):
        t = b["t"]
        if t in ("conv", "res", "sep"):
            s = f"s{b['s']}" if int(b.get("s", 1)) != 1 else ""
            k = f"k{b['k']}" if t != "res" and int(b.get("k", 3)) != 3 else ""
            parts.append(f"{t[0] if t != 'sep' else 'sep'}{b['c']}{k}{s}")
        elif t == "fc":
            parts.append(f"fc{b['c']}")
        elif t == "pool":
            parts.append("avgpool" if b.get("kind") == "avg" else "pool")
        else:
            parts.append(t)
    return " ".join(parts)


def genome_hash(genome: dict) -> str:
    return hashlib.sha256(json.dumps(genome, sort_keys=True).encode()).hexdigest()[:12]


def block_of(layer_name: str) -> int | None:
    """``blocks.3.c1`` → 3; ``out`` → None."""
    parts = layer_name.split(".")
    for a, b in zip(parts, parts[1:]):  # tolerate wrappers: net.blocks.3.c1
        if a == "blocks" and b.isdigit():
            return int(b)
    return None


def features(genome: dict) -> list[float]:
    """Fixed-length numeric summary in [0, 1] for surrogate models (GP)."""
    a = analyze(genome)
    bl = genome.get("blocks", [])
    convs = [b for b in bl if b["t"] in ("conv", "res", "sep")]
    widths = [int(b["c"]) for b in convs] or [1]
    fcs = [b for b in bl if b["t"] == "fc"]
    downs = sum(1 for b in bl if b["t"] == "pool" or (b["t"] in ("conv", "res", "sep") and int(b.get("s", 1)) > 1))

    def sq(x: float, lo: float, hi: float) -> float:
        return min(1.0, max(0.0, (x - lo) / (hi - lo)))

    return [
        sq(math.log10(max(a["params"], 1)), 3, 7.5),
        sq(len(convs), 0, 16),
        sq(math.log2(widths[0]), 2, 9),
        sq(math.log2(widths[-1]), 2, 10),
        sq(sum(1 for b in bl if b["t"] == "res") / max(1, len(convs)), 0, 1),
        sq(sum(1 for b in bl if b["t"] == "sep") / max(1, len(convs)), 0, 1),
        sq(downs, 0, 7),
        1.0 if any(b["t"] == "gap" for b in bl) else 0.0,
        sq(len(fcs), 0, 3),
        sq(sum(1 for b in convs if b.get("norm", "bn") == "bn" or b["t"] == "res") / max(1, len(convs)), 0, 1),
        1.0 if any(b["t"] == "se" for b in bl) else 0.0,
        sq(max([float(b.get("drop", 0)) for b in bl] or [0]), 0, 0.6),
    ]


FEATURE_NAMES = ["log_params", "depth", "width_first", "width_last", "res_share", "sep_share", "downsamples",
                 "gap", "fc_layers", "norm_share", "attention", "dropout"]


# ------------------------------------------------------------------ building


def build(genome: dict) -> Any:
    """The genome as an ``nn.Module`` (blocks.<i> …, out)."""
    import torch
    from torch import nn

    def act(name: str) -> Any:
        return {"relu": nn.ReLU, "leaky": lambda: nn.LeakyReLU(0.1), "elu": nn.ELU, "gelu": nn.GELU, "silu": nn.SiLU}[name or "relu"]()

    class Conv(nn.Module):
        def __init__(self, ci: int, b: dict):
            super().__init__()
            k, s, co, bn = int(b.get("k", 3)), int(b.get("s", 1)), int(b["c"]), b.get("norm", "bn") == "bn"
            self.conv = nn.Conv2d(ci, co, k, s, k // 2, bias=not bn)
            self.norm = nn.BatchNorm2d(co) if bn else nn.Identity()
            self.act = act(b.get("act"))
            self.drop = nn.Dropout2d(float(b["drop"])) if float(b.get("drop", 0)) > 0 else nn.Identity()

        def forward(self, x: Any) -> Any:
            return self.drop(self.act(self.norm(self.conv(x))))

    class Res(nn.Module):
        def __init__(self, ci: int, b: dict):
            super().__init__()
            s, co = int(b.get("s", 1)), int(b["c"])
            self.c1 = nn.Conv2d(ci, co, 3, s, 1, bias=False)
            self.b1 = nn.BatchNorm2d(co)
            self.c2 = nn.Conv2d(co, co, 3, 1, 1, bias=False)
            self.b2 = nn.BatchNorm2d(co)
            self.act = act(b.get("act"))
            self.drop = nn.Dropout2d(float(b["drop"])) if float(b.get("drop", 0)) > 0 else nn.Identity()
            self.skip = nn.Identity() if s == 1 and ci == co else nn.Sequential(nn.Conv2d(ci, co, 1, s, bias=False), nn.BatchNorm2d(co))

        def forward(self, x: Any) -> Any:
            y = self.act(self.b1(self.c1(x)))
            y = self.drop(self.b2(self.c2(y)))
            return self.act(y + self.skip(x))

    class Sep(nn.Module):
        def __init__(self, ci: int, b: dict):
            super().__init__()
            k, s, co = int(b.get("k", 3)), int(b.get("s", 1)), int(b["c"])
            self.dw = nn.Conv2d(ci, ci, k, s, k // 2, groups=ci, bias=False)
            self.b1 = nn.BatchNorm2d(ci)
            self.pw = nn.Conv2d(ci, co, 1, bias=False)
            self.b2 = nn.BatchNorm2d(co)
            self.act = act(b.get("act"))
            self.drop = nn.Dropout2d(float(b["drop"])) if float(b.get("drop", 0)) > 0 else nn.Identity()

        def forward(self, x: Any) -> Any:
            return self.drop(self.act(self.b2(self.pw(self.act(self.b1(self.dw(x)))))))

    class SE(nn.Module):
        def __init__(self, c: int, b: dict):
            super().__init__()
            r = max(1, c // int(b.get("r", 8)))
            self.fc1, self.fc2 = nn.Linear(c, r), nn.Linear(r, c)

        def forward(self, x: Any) -> Any:
            z = torch.sigmoid(self.fc2(torch.relu(self.fc1(x.mean((2, 3))))))
            return x * z[:, :, None, None]

    class FC(nn.Module):
        def __init__(self, n: int, b: dict):
            super().__init__()
            self.fc = nn.Linear(n, int(b["c"]))
            self.act = act(b.get("act"))
            self.drop = nn.Dropout(float(b["drop"])) if float(b.get("drop", 0)) > 0 else nn.Identity()

        def forward(self, x: Any) -> Any:
            return self.drop(self.act(self.fc(x)))

    class Net(nn.Module):
        def __init__(self, g: dict):
            super().__init__()
            self.genome = copy.deepcopy(g)
            c = g.get("in", [1, 96, 96])[0]
            rows = analyze(g)["blocks"]
            mods = []
            n = None
            for b in g["blocks"]:
                t = b["t"]
                if t == "conv":
                    mods.append(Conv(c, b))
                    c = int(b["c"])
                elif t == "res":
                    mods.append(Res(c, b))
                    c = int(b["c"])
                elif t == "sep":
                    mods.append(Sep(c, b))
                    c = int(b["c"])
                elif t == "se":
                    mods.append(SE(c, b))
                elif t == "pool":
                    mods.append(nn.AvgPool2d(2) if b.get("kind") == "avg" else nn.MaxPool2d(2))
                elif t == "gap":
                    mods.append(nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten()))
                    n = c
                elif t == "flatten":
                    mods.append(nn.Flatten())
                    n = rows[len(mods) - 1]["shape"][0]
                elif t == "fc":
                    mods.append(FC(n, b))
                    n = int(b["c"])
            self.blocks = nn.ModuleList(mods)
            self.out = nn.Linear(n, int(g.get("out", 1)))
            if g.get("init") == "kaiming":
                for m in self.modules():
                    if isinstance(m, (nn.Conv2d, nn.Linear)) and m is not self.out:
                        nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                        if m.bias is not None:
                            nn.init.zeros_(m.bias)

        def forward(self, x: Any) -> Any:
            if x.dim() == 3:
                x = x.unsqueeze(0)
            for m in self.blocks:
                x = m(x)
            return self.out(x)

    return Net(genome)


# ------------------------------------------------------------------ generating


def _r4(x: float, lo: int = 4, hi: int = 1024) -> int:
    return int(min(hi, max(lo, 4 * round(x / 4))))


def random_genome(rng: random.Random, spec: dict | None = None) -> dict:
    """A random valid genome. ``spec``: in, out, max_params, ops (allowed block types)."""
    spec = spec or {}
    ins, out, budget = spec.get("in", [1, 96, 96]), spec.get("out", 30), spec.get("max_params")
    types = [t for t in spec.get("types", ["conv", "res", "sep"]) if t in ("conv", "res", "sep")] or ["conv"]
    for _ in range(200):
        side = min(ins[1], ins[2])
        width = math.exp(rng.uniform(math.log(8), math.log(64)))
        growth = rng.uniform(1.0, 2.2)
        norm = rng.random() < 0.8
        a = rng.choice(ACTS[:4])
        blocks = []
        stages = rng.randint(2, max(2, min(6, int(math.log2(side)) - 1)))
        for i in range(stages):
            t = rng.choice(types)
            c = _r4(width * growth ** i)
            down = "stride" if rng.random() < 0.5 else "pool"
            b = {"t": t, "c": c, "act": a, "s": 2 if down == "stride" else 1}
            if t != "res":
                b["k"] = rng.choice([3, 3, 5])
                if t == "conv":
                    b["norm"] = "bn" if norm else "none"
            blocks.append(b)
            if rng.random() < 0.3:
                extra = {"t": t, "c": c, "act": a, "s": 1}
                if t == "conv":
                    extra.update(k=3, norm=b["norm"])
                elif t == "sep":
                    extra["k"] = 3
                blocks.append(extra)
            if down == "pool":
                blocks.append({"t": "pool", "kind": "max"})
            if "se" in spec.get("types", []) and rng.random() < 0.2:
                blocks.append({"t": "se", "r": 8})
        blocks.append({"t": rng.choice(["gap", "flatten"])})
        for _ in range(rng.choice([0, 1, 1, 2])):
            blocks.append({"t": "fc", "c": _r4(math.exp(rng.uniform(math.log(64), math.log(768)))), "act": a,
                           "drop": round(rng.uniform(0, 0.5), 2)})
        g = {"in": list(ins), "out": out, "init": rng.choice(["default", "kaiming"]), "blocks": blocks}
        if validate(g, budget) is None:
            return g
        g = fit_budget(g, budget) if budget else g
        if g and validate(g, budget) is None:
            return g
    raise RuntimeError("could not sample a valid genome within the budget")


def fit_budget(genome: dict, max_params: float | None, steps: int = 60) -> dict | None:
    """Shrink widths (largest consumers first) until the genome fits; None if impossible."""
    if not max_params:
        return genome
    g = copy.deepcopy(genome)
    for _ in range(steps):
        if validate(g, max_params) is None:
            return g
        if analyze(g)["error"]:
            return None
        a = analyze(g)
        # shrink the block with the most parameters (fc after flatten is the usual culprit)
        rows = [r for r in a["blocks"] if g["blocks"][r["i"]]["t"] in WIDTH_TYPES]
        if not rows:
            return None
        r = max(rows, key=lambda r: r["params"])
        b = g["blocks"][r["i"]]
        nb = _r4(int(b["c"]) * 0.8)
        if nb == int(b["c"]):
            if b["t"] == "fc":
                g["blocks"].pop(r["i"])
                continue
            return None
        b["c"] = nb
    return g if validate(g, max_params) is None else None


# ------------------------------------------------------------------ mutating


def _spatial_idx(g: dict) -> list[int]:
    return [i for i, b in enumerate(g["blocks"]) if b["t"] in SPATIAL]


def _reducer_idx(g: dict) -> int:
    return next(i for i, b in enumerate(g["blocks"]) if b["t"] in REDUCERS)


def widen(g: dict, i: int, to: int | None = None, factor: float | None = None) -> tuple[dict, str] | None:
    g = copy.deepcopy(g)
    b = g["blocks"][i]
    if b["t"] not in WIDTH_TYPES:
        return None
    old = int(b["c"])
    new = _r4(to if to is not None else old * (factor or 1.5))
    if new == old:
        return None
    b["c"] = new
    return g, f"{'widen' if new > old else 'narrow'} block {i} ({b['t']}) {old}→{new}"


def insert(g: dict, pos: int, block: dict) -> tuple[dict, str] | None:
    g = copy.deepcopy(g)
    g["blocks"].insert(pos, dict(block))
    return g, f"insert {describe({'blocks': [block]})} at {pos}"


def remove(g: dict, i: int) -> tuple[dict, str] | None:
    b = g["blocks"][i]
    if b["t"] in REDUCERS:
        return None
    g = copy.deepcopy(g)
    g["blocks"].pop(i)
    return g, f"remove block {i} ({describe({'blocks': [b]})})"


def set_field(g: dict, i: int, key: str, value: Any) -> tuple[dict, str] | None:
    b = g["blocks"][i]
    if b.get(key) == value:
        return None
    g = copy.deepcopy(g)
    old = g["blocks"][i].get(key)
    g["blocks"][i][key] = value
    return g, f"block {i} ({b['t']}) {key}: {old}→{value}"


def swap_type(g: dict, i: int, t: str) -> tuple[dict, str] | None:
    b = g["blocks"][i]
    if b["t"] not in ("conv", "res", "sep") or t == b["t"]:
        return None
    g = copy.deepcopy(g)
    nb = {"t": t, "c": b["c"], "s": b.get("s", 1), "act": b.get("act", "relu")}
    if t != "res":
        nb["k"] = b.get("k", 3)
    if t == "conv":
        nb["norm"] = "bn"
    if b.get("drop"):
        nb["drop"] = b["drop"]
    g["blocks"][i] = nb
    return g, f"block {i}: {b['t']}→{t}"


def _block_like(b: dict, t: str | None = None) -> dict:
    t = t or b["t"]
    nb = {"t": t, "c": b["c"], "s": 1, "act": b.get("act", "relu")}
    if t == "conv":
        nb.update(k=3, norm=b.get("norm", "bn"))
    elif t == "sep":
        nb["k"] = 3
    return nb


def random_mutation(g: dict, rng: random.Random, max_params: float | None = None, tries: int = 50) -> tuple[dict, str] | None:
    """One random structural edit that keeps the genome valid (and in budget)."""
    for _ in range(tries):
        sp = [i for i in _spatial_idx(g) if g["blocks"][i]["t"] in ("conv", "res", "sep")]
        fcs = [i for i, b in enumerate(g["blocks"]) if b["t"] == "fc"]
        op = rng.choice(["widen", "narrow", "insert", "remove", "swap", "act", "kernel", "reducer", "fc", "se", "drop", "norm"])
        r = None
        if op in ("widen", "narrow") and (sp or fcs):
            r = widen(g, rng.choice(sp + fcs), factor=rng.choice([1.25, 1.5, 2.0]) if op == "widen" else rng.choice([0.5, 0.67, 0.8]))
        elif op == "insert" and sp:
            i = rng.choice(sp)
            r = insert(g, i + 1, _block_like(g["blocks"][i], rng.choice(["conv", "res", "sep", g["blocks"][i]["t"]])))
        elif op == "remove" and len(sp) > 1:
            r = remove(g, rng.choice(sp + fcs))
        elif op == "swap" and sp:
            r = swap_type(g, rng.choice(sp), rng.choice(["conv", "res", "sep"]))
        elif op == "act":
            a = rng.choice(ACTS)
            g2 = copy.deepcopy(g)
            for b in g2["blocks"]:
                if "act" in b:
                    b["act"] = a
            r = (g2, f"activation → {a}") if g2 != g else None
        elif op == "kernel" and sp:
            i = rng.choice([i for i in sp if g["blocks"][i]["t"] != "res"] or [sp[0]])
            r = set_field(g, i, "k", rng.choice([3, 5, 7])) if g["blocks"][i]["t"] != "res" else None
        elif op == "reducer":
            i = _reducer_idx(g)
            r = set_field(g, i, "t", "flatten" if g["blocks"][i]["t"] == "gap" else "gap")
        elif op == "fc":
            i = _reducer_idx(g)
            r = insert(g, i + 1, {"t": "fc", "c": rng.choice([128, 256, 512]), "act": "relu", "drop": 0.2}) if len(fcs) < 2 else remove(g, fcs[-1])
        elif op == "se" and sp:
            r = insert(g, rng.choice(sp) + 1, {"t": "se", "r": 8})
        elif op == "drop" and (sp or fcs):
            i = rng.choice(sp + fcs)
            r = set_field(g, i, "drop", round(min(0.6, max(0.0, float(g["blocks"][i].get("drop", 0)) + rng.choice([-0.1, 0.1]))), 2))
        elif op == "norm":
            convs = [i for i in sp if g["blocks"][i]["t"] == "conv"]
            if convs:
                i = rng.choice(convs)
                r = set_field(g, i, "norm", "none" if g["blocks"][i].get("norm", "bn") == "bn" else "bn")
        if r is None:
            continue
        ng, desc = r
        if validate(ng) is not None:
            continue
        if max_params and validate(ng, max_params) is not None:
            fitted = fit_budget(ng, max_params)
            if fitted is None:
                continue
            ng, desc = fitted, desc + " (shrunk to fit)"
        if ng != g:
            return ng, desc
    return None


def edits_from_findings(g: dict, findings: list[dict], layers: list[dict] | None = None) -> list[tuple[dict, str]]:
    """Structural edits that address a run's findings (sx.findings), worst first.

    Returns a list of (genome, why) steps; apply them cumulatively. Layer findings
    point at module names (``blocks.<i>.…``) and become widen/narrow edits;
    signal/plateau findings add normalization or Kaiming init; capacity
    underfitting deepens the last stage; overfitting adds dropout to the head.
    """
    steps: list[tuple[dict, str]] = []
    cur = g
    done: set = set()

    def push(r: tuple[dict, str] | None, why: str) -> None:
        nonlocal cur
        if r is not None and validate(r[0]) is None:
            cur = r[0]
            steps.append((cur, f"{r[1]} — {why}"))

    for f in findings:
        t = f["type"]
        if t in ("layer_too_narrow", "layer_too_wide") and f.get("layer"):
            i = block_of(f["layer"])
            to = (f.get("fix") or {}).get("changes", [{}])[0].get("to")
            if i is not None and i < len(cur["blocks"]) and i not in done and to:
                done.add(i)
                push(widen(cur, i, to=int(to)), f["title"])
        elif t == "dead_units" and f.get("layer"):
            i = block_of(f["layer"])
            if i is not None and i < len(cur["blocks"]) and cur["blocks"][i].get("act") in ("relu", None) and ("act", i) not in done:
                done.add(("act", i))
                push(set_field(cur, i, "act", "leaky"), f["title"])
        elif t in ("vanishing_signal", "exploding_signal", "gradient_imbalance", "plateau", "dead_at_init") and "norm" not in done:
            done.add("norm")
            convs = [i for i, b in enumerate(cur["blocks"]) if b["t"] == "conv" and b.get("norm", "bn") != "bn"]
            if convs:
                g2 = copy.deepcopy(cur)
                for i in convs:
                    g2["blocks"][i]["norm"] = "bn"
                push((g2, f"batch norm on blocks {convs}"), f["title"])
            elif cur.get("init") != "kaiming":
                g2 = copy.deepcopy(cur)
                g2["init"] = "kaiming"
                push((g2, "Kaiming init"), f["title"])
        elif t == "underfitting" and "capacity" in f.get("title", "").lower() and "deepen" not in done:
            done.add("deepen")
            sp = [i for i in _spatial_idx(cur) if cur["blocks"][i]["t"] in ("conv", "res", "sep")]
            if sp:
                last = sp[-1]
                push(insert(cur, last + 1, _block_like(cur["blocks"][last], "res" if cur["blocks"][last]["t"] != "sep" else "sep")), f["title"])
        elif t == "overfitting" and "drop" not in done:
            done.add("drop")
            fcs = [i for i, b in enumerate(cur["blocks"]) if b["t"] == "fc"]
            i = fcs[-1] if fcs else max(i for i, b in enumerate(cur["blocks"]) if b["t"] in ("conv", "res", "sep"))
            push(set_field(cur, i, "drop", round(min(0.6, float(cur["blocks"][i].get("drop", 0)) + 0.1), 2)), f["title"])
    return steps


# ------------------------------------------------------------------ search-space helpers


def spec_of(p: dict) -> dict:
    """The arch parameter's settings from the parsed space."""
    return {k: p.get(k) for k in ("in", "out", "max_params", "types", "init") if p.get(k) is not None}


def initial(p: dict, rng: random.Random) -> dict:
    """Start genome of an arch parameter: one of ``init`` (dict or list), else random."""
    init = p.get("init")
    if isinstance(init, list) and init:
        return copy.deepcopy(rng.choice(init))
    if isinstance(init, dict):
        return copy.deepcopy(init)
    return random_genome(rng, spec_of(p))
