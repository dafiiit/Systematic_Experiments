"""Genomes: counting matches torch, validation, budget, findings → edits, and search."""

import random

import pytest

from sx import arch

BASE = {"in": [1, 32, 32], "out": 4, "blocks": [
    {"t": "conv", "c": 8, "k": 3, "s": 1, "norm": "none", "act": "relu"},
    {"t": "pool"},
    {"t": "res", "c": 16, "s": 2, "act": "relu"},
    {"t": "gap"},
    {"t": "fc", "c": 32, "act": "relu", "drop": 0.1},
]}


def test_counts_match_torch_and_forward():
    torch = pytest.importorskip("torch")
    rng = random.Random(1)
    for _ in range(25):
        g = arch.random_genome(rng, {"in": [1, 48, 48], "out": 6, "max_params": 2e6, "types": ["conv", "res", "sep", "se"]})
        net = arch.build(g)
        assert sum(p.numel() for p in net.parameters()) == arch.count_params(g) < 2e6
        assert net(torch.zeros(2, 1, 48, 48)).shape == (2, 6)
    assert arch.build(BASE)(torch.zeros(1, 32, 32)).shape == (1, 4)  # 3-dim input is batched


def test_validate():
    assert arch.validate(BASE) is None
    bad = {**BASE, "blocks": [BASE["blocks"][4], *BASE["blocks"][:4]]}
    assert "before the reducer" in arch.validate(bad)
    assert "exactly one" in arch.validate({**BASE, "blocks": BASE["blocks"] + [{"t": "flatten"}]})
    tiny = {**BASE, "blocks": [{"t": "pool"}] * 6 + BASE["blocks"]}
    assert "below 1×1" in arch.validate(tiny)
    assert "exceeds" in arch.validate(BASE, max_params=100)


def test_fit_budget_and_describe():
    big = {**BASE, "blocks": [*BASE["blocks"][:3], {"t": "flatten"}, {"t": "fc", "c": 1024}]}
    n = arch.count_params(big)
    small = arch.fit_budget(big, n / 4)
    assert small is not None and arch.count_params(small) < n / 4
    assert arch.describe(BASE) == "c8 pool r16s2 gap fc32"


def test_edits_from_findings():
    fs = [
        {"type": "layer_too_narrow", "title": "blocks.2.c1 is too narrow", "layer": "blocks.2.c1",
         "fix": {"changes": [{"knob": "width", "op": "set", "to": 24}]}},
        {"type": "vanishing_signal", "title": "Signal shrinks", "fix": {"changes": []}},
        {"type": "underfitting", "title": "Underfitting (capacity-limited)", "fix": {"changes": []}},
        {"type": "overfitting", "title": "Overfitting", "fix": {"changes": []}},
    ]
    steps = arch.edits_from_findings(BASE, fs)
    g = steps[-1][0]
    assert arch.validate(g) is None and len(steps) == 4
    assert g["blocks"][2]["c"] == 24                      # widened
    assert g["blocks"][0]["norm"] == "bn"                  # normalization for the vanishing signal
    assert sum(b["t"] == "res" for b in g["blocks"]) == 2  # deeper last stage
    assert g["blocks"][-1]["drop"] == 0.2                  # more dropout in the head
    assert arch.block_of("blocks.12.dw") == 12 and arch.block_of("out") is None


def test_random_mutation_stays_valid():
    rng = random.Random(3)
    g = BASE
    for _ in range(60):
        m = arch.random_mutation(g, rng, max_params=60_000)
        assert m is not None
        g = m[0]
        assert arch.validate(g, 60_000) is None


@pytest.mark.parametrize("strategy", ["random", "tpe", "gp-ei", "thompson", "doctor"])
def test_sweep_searches_genomes(tmp_path, strategy):
    import math

    import sx

    space = {
        "arch": {"type": "arch", "init": BASE, "max_params": 80_000, "in": [1, 32, 32], "out": 4},
        "lr": {"type": "float", "low": 1e-4, "high": 1e-1, "log": True},
        "opt": ["adam", "sgd"],
        "momentum": {"type": "float", "low": 0.5, "high": 0.99, "when": {"opt": "sgd"}},
    }
    seen = []

    def f(c):
        run = sx.init(config=c, dir=tmp_path / ".sx", capture_output=False, monitor="score", mode="max")
        g = run.m["config"]["arch"]
        assert arch.validate(g, 80_000) is None
        assert (c.momentum is None) == (c.opt == "adam")
        seen.append(arch.genome_hash(g))
        n = arch.count_params(g)
        sx.log({"score": -abs(math.log10(n) - 4.3) - 0.1 * abs(math.log10(c.lr) + 2.5)}, step=0)

    store = sx.get_store(tmp_path / ".sx")
    s = sx.Sweep(space=space, metric="score", strategy=strategy, budget=7, n_init=3, store=store)
    s.run(f)
    trials = s.report()["trials"]
    assert len(trials) == 7 and all(t["status"] == "finished" for t in trials)
    assert len(set(seen)) >= 3  # it explores different architectures
