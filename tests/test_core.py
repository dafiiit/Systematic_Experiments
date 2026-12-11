import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

import sx
from sx import run as run_mod
from sx import store as store_mod
from sx.api import Api, lttb
from sx.benchmark import results, save_benchmark
from sx.sweep import Sweep, report


@pytest.fixture()
def ws(tmp_path, monkeypatch):
    root = tmp_path / ".sx"
    monkeypatch.setenv("SX_DIR", str(root))
    monkeypatch.setenv("SX_HOME", str(tmp_path / "home"))
    for k in ("SX_RUN_ID", "SX_SWEEP", "SX_TRIAL", "SX_SEED", "SX_CONFIG_OVERRIDES", "SX_RESUME", "SX_KIND"):
        monkeypatch.delenv(k, raising=False)
    store_mod._default_store = None
    run_mod._current = None
    run_mod._context = None
    yield store_mod.get_store()
    if run_mod._current is not None:
        run_mod._current.finish()
    store_mod._default_store = None


def test_init_log_finish(ws):
    run = sx.init(config={"lr": 0.1, "seed": 3}, monitor="acc", capture_output=False)
    assert run.seed == 3
    for i in range(5):
        sx.log({"loss": 1.0 / (i + 1), "acc": i / 10}, step=i)
    run.finish()
    m = ws.load_manifest(run.id)
    assert m["status"] == "finished"
    assert m["summary"]["acc"]["max"] == pytest.approx(0.4)
    assert m["outcome"]["best"] == {"metric": "acc", "mode": "max", "value": pytest.approx(0.4), "step": 4}
    assert m["env"]["python"]
    assert m["hardware"]["device"]
    lines = (ws.run_dir(run.id) / "metrics.jsonl").read_text().splitlines()
    assert len(lines) == 5
    assert ws.query_runs("id=?", (run.id,))[0]["best"] == pytest.approx(0.4)


def test_overrides_and_auto_step(ws, monkeypatch):
    monkeypatch.setenv("SX_CONFIG_OVERRIDES", json.dumps({"opt.lr": 0.5}))
    run = sx.init(config={"opt": {"lr": 0.1, "wd": 0.0}}, capture_output=False)
    assert run.config.opt.lr == 0.5 and run.config.opt.wd == 0.0
    sx.log(a=1)
    sx.log(a=2)
    run.finish()
    assert run.summary["a"]["step"] == 1


def test_nan_and_exception_classification(ws):
    run = sx.init(stop_on_nan=True, capture_output=False)
    with pytest.raises(sx.Diverged):
        with run:
            sx.log(loss=float("nan"), step=7)
    m = ws.load_manifest(run.id)
    assert m["status"] == "diverged"
    assert m["outcome"]["nan_step"] == 7
    assert run_mod.classify_exception(RuntimeError("CUDA out of memory")) == "oom"
    assert run_mod.classify_exception(KeyboardInterrupt()) == "killed"


def test_checkpoint_retention_and_resume(ws):
    torch = pytest.importorskip("torch")
    model = torch.nn.Linear(2, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    run = sx.init(monitor="acc", keep_last=2, capture_output=False)
    accs = [0.1, 0.9, 0.3, 0.4, 0.5]
    for step, acc in enumerate(accs):
        sx.log(acc=acc, step=step)
        sx.checkpoint(step, model, opt)
    run.finish()
    m = ws.load_manifest(run.id)
    kept = sorted(c["step"] for c in m["checkpoints"] if c["kept"])
    assert kept == [1, 3, 4]  # best (0.9 @ 1) + last two
    assert not (ws.run_dir(run.id) / "ckpt" / "step_00000000.pt").exists()

    w = model.weight.detach().clone()
    with torch.no_grad():
        model.weight.zero_()
    child = sx.init(resume=f"{run.id}@1", capture_output=False)
    start = child.restore(model, opt)
    assert start == 2
    assert child.parent == {"run": run.id, "step": 1, "checkpoint": "ckpt/step_00000001.pt"}
    child.finish()
    # the parent's step-1 checkpoint is now pinned by lineage
    from sx.retention import pinned_steps

    assert 1 in pinned_steps(ws, run.id)


def test_inprocess_sweep_records_failures(ws):
    def train(params):
        run = sx.init(config={"lr": 0.0, "width": 8}, capture_output=False)
        if run.config.lr > 0.5:
            raise sx.Diverged("too hot")
        for s in range(3):
            sx.log({"val/acc": 1 - abs(math.log10(run.config.lr) + 2) / 4}, step=s)

    sw = Sweep(space={"lr": {"type": "float", "low": 1e-4, "high": 5.0, "log": True}, "width": [8, 16]},
               metric="val/acc", strategy="random", budget=12, seed=1)
    out = sw.run(train)
    assert len(out) == 12
    rep = report(ws, sw.id)
    assert rep["n"] == 12
    statuses = {t["status"] for t in rep["trials"]}
    assert "finished" in statuses
    assert rep["best"][0]["objective"] is not None
    assert set(rep["importance"]) == {"lr", "width"}
    if "diverged" in statuses:
        assert all(t["objective"] is None for t in rep["trials"] if t["status"] == "diverged")


def test_l2_verification(ws):
    save_benchmark(ws, {"id": "b1", "metric": "acc", "min_seeds": 3, "epsilon": 0.01})
    vals = {"cpu": [0.90, 0.91, 0.905], "mps": [0.907]}
    for accel, vs in vals.items():
        for i, v in enumerate(vs):
            r = sx.init(config={"lr": 0.1, "device": accel}, benchmark="b1", seed=i, capture_output=False)
            r.m["hardware"]["accelerator"] = accel
            sx.log(acc=v)
            r.finish()
    res = results(ws, "b1")
    assert len(res["groups"]) == 1  # device is a placement key: same experiment
    g = res["groups"][0]
    assert g["level"] == "L2", g["todo"]
    assert g["n"] == 4


def test_api_roundtrip(ws):
    run = sx.init(config={"x": 1}, capture_output=False)
    for i in range(50):
        sx.log(loss=1 / (i + 1), step=i)
    run.finish()
    api = Api(ws)
    st, d = api.handle("GET", "/api/runs")
    assert st == 200 and d["runs"][0]["id"] == run.id
    st, d = api.handle("GET", f"/api/runs/{run.id}/metrics?max_points=10")
    assert st == 200 and len(d["series"]["loss"]) == 10
    st, d = api.handle("PUT", f"/api/runs/{run.id}/notes", {"text": "hello"})
    st, d = api.handle("GET", f"/api/runs/{run.id}")
    assert d["notes"] == "hello" and d["manifest"]["status"] == "finished"
    st, d = api.handle("GET", "/api/overview")
    assert d["counts"]["runs"] == 1
    assert api.handle("GET", "/api/nope")[0] == 404


def test_lttb_keeps_extremes():
    pts = [(i, 0.0) for i in range(1000)]
    pts[500] = (500, 10.0)
    out = lttb(pts, 50)
    assert len(out) == 50 and any(p[1] == 10.0 for p in out)


def test_subprocess_crash_is_recorded(ws, tmp_path):
    from sx.launch import launch

    script = tmp_path / "boom.py"
    script.write_text("import sys\nsys.exit(3)\n")  # dies without ever calling sx.init
    m = launch(ws, [sys.executable, str(script)], stream=False)
    assert m["status"] == "crashed"

    ok = tmp_path / "ok.py"
    ok.write_text("import sx\nr = sx.init(config={'a': 1})\nsx.log(acc=0.5)\nprint('hi')\n")
    m = launch(ws, [sys.executable, str(ok)], stream=False, overrides={"a": 2}, seed=5)
    assert m["status"] == "finished" and m["config"]["a"] == 2 and m["randomness"]["seed"] == 5
    assert "hi" in (ws.run_dir(m["id"]) / "output.log").read_text()


def test_summary_writer_compat(ws):
    w = sx.SummaryWriter(capture_output=False)
    w.add_scalar("train/loss", 0.5, 0)
    w.add_scalars("val", {"acc": 0.7, "loss": 0.4}, 0)
    w.close()
    m = ws.load_manifest(w.run.id)
    assert set(m["summary"]) == {"train/loss", "val/acc", "val/loss"}


def test_reindex(ws):
    run = sx.init(config={"a": 1}, capture_output=False)
    sx.log(acc=1.0)
    run.finish()
    with ws.tx() as con:
        con.execute("DELETE FROM runs")
    assert ws.query_runs() == []
    ws.reindex()
    assert ws.query_runs()[0]["id"] == run.id


def test_stdio_server(ws, tmp_path):
    run = sx.init(config={"a": 1}, capture_output=False)
    run.finish()
    p = subprocess.Popen([sys.executable, "-m", "sx", "serve", "--stdio", "--workspace", str(ws.root)],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    ready = json.loads(p.stdout.readline())
    assert ready["data"]["ready"]
    p.stdin.write(json.dumps({"id": 7, "method": "GET", "path": "/api/runs"}) + "\n")
    p.stdin.flush()
    resp = json.loads(p.stdout.readline())
    p.stdin.close()
    p.wait(timeout=10)
    assert resp["id"] == 7 and resp["data"]["runs"][0]["id"] == run.id


def test_energy_parsers_and_fallback(monkeypatch):
    from sx import energy

    assert energy._parse_macmon('{"cpu_power": 1.5, "gpu_power": 0.5, "ane_power": 0.0, "all_power": 2.1}') == 2.1
    assert energy._parse_macmon('{"cpu_power": 1.5, "gpu_power": 0.5}') == 2.0
    assert energy._parse_macmon("garbage") is None
    p = energy._PMParser()
    assert p.feed("CPU Power: 1200 mW") is None
    assert p.feed("Combined Power (CPU + GPU + ANE): 1850 mW") == 1.85
    p2 = energy._PMParser()
    p2.feed("CPU Power: 1000 mW"); p2.feed("GPU Power: 500 mW")
    assert p2.feed("*** Sampled system activity (x) (100.0ms elapsed) ***") == 1.5

    monkeypatch.setenv("SX_POWER", "off")
    assert energy.detect_backend(refresh=True) is None
    r = energy.measure_energy(lambda: None)
    assert r["j_per_inference"] is None and "macmon" in r["note"]
    energy.detect_backend(refresh=True)


def test_layer_diagnostics(tmp_path):
    import json

    import torch
    import torch.nn as nn

    import sx

    torch.manual_seed(0)
    X = torch.randn(256, 1, 8, 8)
    Y = X.mean((1, 2, 3)).unsqueeze(1).repeat(1, 3)
    m = nn.Sequential(nn.Conv2d(1, 8, 3, padding=1), nn.BatchNorm2d(8), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(),
                      nn.Linear(8 * 16, 64), nn.ReLU(), nn.Linear(64, 3))
    run = sx.init(config={}, dir=tmp_path / ".sx", capture_output=False)
    sx.watch(m, every=5)
    opt = torch.optim.Adam(m.parameters(), 1e-2)
    for it in range(30):
        loss = nn.functional.mse_loss(m(X[:64]), Y[:64])
        opt.zero_grad(); loss.backward(); opt.step()
        sx.log({"train/loss": float(loss)}, step=it)
    rep = sx.analyze_layers(m, [(X[64:], Y[64:])], nn.functional.mse_loss)
    sx.finish()
    names = [l["name"] for l in rep["layers"]]
    assert names == ["0", "5", "7"]
    conv, fc, out = rep["layers"]
    assert conv["measured_at"] == "next layer input" and fc["measured_at"] == "next layer input"
    assert out["suggestion"] == "output" and out["importance"] is None
    assert abs(conv["importance"] + fc["importance"] - 1) < 1e-6
    assert all(p["loss_ratio"] > 0 for p in conv["prune_curve"]) and conv["suggestion"] in ("shrink", "grow", "ok")
    lines = [json.loads(l) for l in (run.dir / "layers.jsonl").read_text().splitlines()]
    assert lines[0]["kind"] == "meta" and len(lines) >= 6
    assert {"g_norm", "update_ratio", "dead_frac", "eff_width"} <= set(lines[-1]["layers"]["0"])
    assert (run.dir / "layers_report.json").exists()


def test_proposers_and_compare(tmp_path):
    import math

    import sx
    from sx.sweep import compare

    store = sx.get_store(tmp_path / ".sx")
    space = {"x": {"type": "float", "low": -2.0, "high": 2.0}, "k": ["a", "b"], "n": {"type": "int", "low": 1, "high": 8}}

    def f(c):
        sx.init(config=c, dir=tmp_path / ".sx", capture_output=False)
        sx.log({"score": -(c.x - 0.5) ** 2 + (0.3 if c.k == "b" else 0) - 0.05 * abs(c.n - 4)}, step=0)

    init = sx.Sweep(space=space, metric="score", strategy="random", budget=4, store=store, group="g")
    init.run(f)
    ids = []
    for strat in ("random", "tpe", "gp-ei", "thompson", "gp-ucb", "doctor"):
        s = sx.Sweep(space=space, metric="score", strategy=strat, budget=4, warm_start=[init.id], store=store, group="g")
        s.run(f)
        ids.append(s.id)
        trials = s.report()["trials"]
        assert len(trials) == 4 and all(t["proposal"]["method"] == strat for t in trials)
    c = compare(store, ids)
    for sw in c["sweeps"]:
        assert sw["shared"] == 4 and sw["trials"] == 4 and len(sw["curve"]) == 8
        bests = [p["best"] for p in sw["curve"] if p["best"] is not None]
        assert bests == sorted(bests)
    gp = next(sw for sw in c["sweeps"] if sw["strategy"] == "gp-ei")
    assert gp["calibration"]["n"] == 4 and math.isfinite(gp["calibration"]["mae"])


def test_gp_learns_relevance_and_doctor_respects_check():
    import random

    import numpy as np

    from sx.proposers import GP, Context, propose_doctor

    # only dimension 0 matters: its lengthscale must come out shorter than the rest
    rng = np.random.default_rng(0)
    X = rng.uniform(size=(30, 5))
    gp = GP(X, np.sin(6 * X[:, 0]), random.Random(0))
    assert gp.ls[0] < 0.5 * gp.ls[1:].min()

    # doctor grows the width past a budget; the check makes it shrink back under
    space = {"width": {"type": "int", "low": 4, "high": 512, "log": True}, "lr": {"type": "float", "low": 1e-4, "high": 1e-2, "log": True}}
    hist = [{"id": f"r{i}", "params": {"width": w, "lr": 1e-3}, "objective": float(w), "status": "finished"} for i, w in enumerate((40, 60, 80))]

    def check(p):
        return None if p["width"] <= 100 else f"width {p['width']} too big"

    ctx = Context(space=space, history=hist, mode="max", rng=random.Random(1), n_init=3,
                  options={"linear": ["width"], "check": check}, store=None, seed=0, trial=4)
    for _ in range(5):
        p, info = propose_doctor(ctx)
        assert check(p) is None and p not in [h["params"] for h in hist]
