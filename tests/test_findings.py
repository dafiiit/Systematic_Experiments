"""Each detector on synthetic curves: it fires when it should and stays quiet otherwise."""

import math

from sx.findings import RunData, compute, detect_fit, detect_init, detect_layers, detect_lr, detect_plateau, detect_seeds, detect_stability


def rd(metrics=None, series=None, report=None, config=None, **m):
    pts = {k: list(enumerate(v)) for k, v in (metrics or {}).items()}
    return RunData({"id": "r1", "config": config or {"lr": 1e-3, "wd": 1e-4, "dropout": 0.2, "epochs": 30}, **m},
                   metrics=pts, series=series or [], report=report)


def types(fs):
    return [f["type"] for f in fs]


def decay(n, a=1.0, b=0.1, rate=0.2):
    return [b + (a - b) * math.exp(-rate * i) for i in range(n)]


def test_overfitting_rising_val():
    tr = decay(30, 1, 0.01, 0.2)
    va = [0.3 + 0.1 * math.exp(-0.3 * i) + max(0, i - 10) * 0.02 for i in range(30)]
    fs = detect_fit(rd({"train/eval_loss": tr, "val/loss": va}))
    assert types(fs) == ["overfitting"] and fs[0]["severity"] == "bad"
    knobs = {c["knob"]: c for c in fs[0]["fix"]["changes"]}
    assert knobs["dropout"]["param"] == "dropout" and knobs["weight_decay"]["param"] == "wd"


def test_overfitting_gap_and_underfitting():
    tr = decay(30, 1, 0.1, 0.3)
    assert types(detect_fit(rd({"train/loss": tr, "val/loss": [2 * v for v in tr]}))) == ["overfitting"]
    still = decay(30, 1, 0.0, 0.05)  # still falling at the end
    f = detect_fit(rd({"train/loss": still, "val/loss": still}))
    assert types(f) == ["underfitting"] and "still improving" in f[0]["title"]
    flat = decay(30, 1, 0.3, 0.5)
    f = detect_fit(rd({"train/loss": flat, "val/loss": flat}))
    assert types(f) == ["underfitting"] and "capacity" in f[0]["title"]
    healthy = decay(30, 1, 0.1, 0.3)
    assert detect_fit(rd({"train/loss": healthy, "val/loss": [1.3 * v for v in healthy]})) == []


def test_plateau_never_learned_stalled_and_converged():
    assert types(detect_plateau(rd({"train/loss": [1.0 - 0.001 * i for i in range(20)]}))) == ["plateau"]
    stalled = [1, 0.5, 0.3, 0.2] + [0.2] * 26
    f = detect_plateau(rd({"train/loss": decay(30), "val/loss": stalled}))
    assert types(f) == ["plateau"] and f[0]["title"] == "Stalled early"
    late = decay(20, 1, 0.1, 0.25) + [decay(20, 1, 0.1, 0.25)[-1]] * 10
    assert types(detect_plateau(rd({"train/loss": decay(30), "val/loss": late}))) == ["converged"]
    assert detect_plateau(rd({"train/loss": decay(30), "val/loss": decay(30, 1, 0, 0.08)})) == []


def test_stability_nan_spikes_oscillation():
    assert types(detect_stability(rd({"train/loss": [1, 0.5, float("nan"), float("nan")]}))) == ["diverged"]
    sp = decay(30)
    sp[15] *= 8
    sp[22] *= 6
    assert types(detect_stability(rd({"train/loss": sp}))) == ["loss_spikes"]
    osc = [0.5 * 0.97 ** i * (1.3 if i % 2 else 1.0) for i in range(30)]
    assert "oscillation" in types(detect_stability(rd({"train/loss": decay(30), "val/loss": osc})))
    assert detect_stability(rd({"train/loss": decay(30), "val/loss": decay(30)})) == []


def series(stds, grs=None, dead=None, upd=None, n=1):
    names = [f"l{i}" for i in range(len(stds))] + ["out"]
    recs = []
    for it in range(n):
        layers = {}
        for i, nm in enumerate(names):
            d = {"act_std": stds[i] if i < len(stds) else 1.0, "g_ratio": (grs or [1e-3] * len(names))[i],
                 "dead_frac": (dead or [0] * len(names))[i]}
            if upd is not None:
                d["update_ratio"] = upd
            layers[nm] = d
        recs.append({"iter": 1 + it * 10, "layers": layers})
    return recs


def test_init_vanishing_exploding_imbalance_dead():
    assert types(detect_init(rd(series=series([1, 0.3, 0.1, 0.03])))) == ["vanishing_signal"]
    assert types(detect_init(rd(series=series([1, 4, 16, 64])))) == ["exploding_signal"]
    assert types(detect_init(rd(series=series([1, 1, 1], grs=[1e-1, 1e-3, 1e-4, 1e-3])))) == ["gradient_imbalance"]
    assert types(detect_init(rd(series=series([1, 1, 1], dead=[0, 0.5, 0, 0])))) == ["dead_at_init"]
    assert detect_init(rd(series=series([1, 0.8, 0.9]))) == []


def test_lr_from_update_ratios():
    assert types(detect_lr(rd(series=series([1, 1], upd=5e-2, n=6)))) == ["lr_too_high"]
    assert types(detect_lr(rd(series=series([1, 1], upd=1e-5, n=6)))) == ["lr_too_low"]
    assert detect_lr(rd(series=series([1, 1], upd=1e-3, n=6))) == []


def test_layers_from_report():
    rep = {"layers": [
        {"name": "c1", "type": "Conv2d", "width": 32, "suggestion": "grow", "suggested_width": 48, "importance": 3, "reasons": ["every unit is needed"],
         "prune_curve": [{"frac": 0.25, "loss_ratio": 3.0}]},
        {"name": "fc", "type": "Linear", "width": 512, "suggestion": "shrink", "suggested_width": 128, "importance": 1, "dead_frac": 0.6, "reasons": ["mostly dead"]},
        {"name": "out", "type": "Linear", "width": 30, "suggestion": "output", "output_layer": True},
    ]}
    fs = detect_layers(rd(report=rep))
    assert types(fs) == ["layer_too_narrow", "layer_too_wide", "dead_units"]
    assert fs[0]["fix"]["changes"][0] == {"knob": "width", "op": "set", "layer": "c1", "kind": "conv", "index": 0, "from": 32, "to": 48}
    assert fs[0]["evidence"]["importance_share"] == 0.75


def test_seeds_and_compute(tmp_path):
    import sx

    store = sx.get_store(tmp_path / ".sx")
    for seed, score in ((0, 10.0), (1, 14.0), (2, 7.0)):
        with sx.init(config={"lr": 0.1}, seed=seed, monitor="score", mode="max", dir=tmp_path / ".sx", capture_output=False) as run:
            for i in range(10):
                sx.log({"train/loss": 1 / (i + 1), "val/loss": 1.2 / (i + 1), "score": score * (i + 1) / 10}, step=i)
    rid = run.id
    f = (tmp_path / ".sx" / "runs" / rid / "findings.json")
    assert f.exists(), "Run.finish writes findings.json"
    d = RunData.load(store, rid)
    s = detect_seeds(d)
    assert types(s) == ["seed_noise"] and s[0]["evidence"]["n"] == 3
    res = compute(d)
    assert "errors" not in res and all(x["severity"] in ("info", "warn", "bad") for x in res["findings"])
