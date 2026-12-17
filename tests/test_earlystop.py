"""Early stopping: the online versions of the overfitting and plateau findings."""

import json
import math

import pytest

import sx
from sx import run as run_mod
from sx import store as store_mod
from sx.earlystop import DEFAULTS, EarlyStopper, resolve
from sx.findings import RunData, detect_early_stop


@pytest.fixture()
def ws(tmp_path, monkeypatch):
    monkeypatch.setenv("SX_DIR", str(tmp_path / ".sx"))
    for k in ("SX_RUN_ID", "SX_SWEEP", "SX_TRIAL", "SX_SEED", "SX_CONFIG_OVERRIDES", "SX_RESUME", "SX_KIND"):
        monkeypatch.delenv(k, raising=False)
    store_mod._default_store = None
    run_mod._current = None
    run_mod._context = None
    yield store_mod.get_store()
    if run_mod._current is not None:
        run_mod._current.finish()
    store_mod._default_store = None


def overfit_curves(n=60, best=20):
    """Train loss keeps falling; val loss has its minimum at `best` and rises afterwards."""
    tr = [0.05 + math.exp(-0.08 * i) for i in range(n)]
    va = [0.3 + 0.5 * math.exp(-0.2 * i) + max(0, i - best) * 0.01 for i in range(n)]
    return tr, va


def feed(st, tr, va, key="val/loss"):
    for i, (t, v) in enumerate(zip(tr, va)):
        if st.observe(i, {"train/loss": t, key: v}):
            return i
    return None


def test_resolve_defaults_and_env(monkeypatch):
    assert resolve(True) == DEFAULTS and resolve(None) == DEFAULTS
    assert resolve(False) is None
    assert resolve({"patience": 3})["patience"] == 3
    assert resolve("raise")["action"] == "raise"
    with pytest.raises(ValueError):
        resolve({"patients": 3})
    monkeypatch.setenv("SX_EARLY_STOP", "0")
    assert resolve(True) is None
    monkeypatch.setenv("SX_EARLY_STOP", json.dumps({"patience": 25}))
    assert resolve(False)["patience"] == 25  # env wins over the script
    monkeypatch.setenv("SX_EARLY_STOP", "raise")
    assert resolve({"patience": 4}) == {**DEFAULTS, "patience": 4, "action": "raise"}


def test_overfit_rule_stops_soon_after_the_val_minimum():
    tr, va = overfit_curves()
    st = EarlyStopper(resolve(True))
    at = feed(st, tr, va)
    best = min(range(len(va)), key=va.__getitem__)
    assert at is not None and best < at < best + DEFAULTS["patience"]  # sooner than plain patience
    assert st.triggered["rule"] == "overfit" and st.best_step == best and st.metric == "val/loss"


def test_plateau_rule():
    va = [1.0 / (1 + i) for i in range(8)] + [0.125 + 0.0001 * (i % 2) for i in range(40)]
    tr = [v * 0.9 for v in va]
    st = EarlyStopper(resolve({"patience": 5}))
    at = feed(st, tr, va)
    assert st.triggered["rule"] == "plateau"
    assert at == 7 + 5  # best at step 7, then 5 evaluations without a significant improvement (noise is < min_delta)
    assert st.should_stop


def test_no_stop_while_improving_and_before_min_evals():
    va = [1.0 / (1 + 0.2 * i) for i in range(100)]
    assert feed(EarlyStopper(resolve(True)), va, va) is None
    tr, va = overfit_curves(n=12, best=1)
    assert feed(EarlyStopper(resolve({"min_evals": 50})), tr, va) is None


def test_overfit_needs_falling_train_loss():
    """Val and train rising together is instability, not memorization: only the plateau rule applies."""
    va = [1.0 - 0.05 * i for i in range(12)] + [0.45 + 0.05 * i for i in range(30)]
    st = EarlyStopper(resolve({"patience": 15}))
    at = feed(st, va, va)
    assert st.triggered["rule"] == "plateau" and at == 11 + 15


def test_watches_monitor_with_its_mode():
    st = EarlyStopper(resolve({"patience": 4, "min_evals": 1}), {"metric": "val/acc", "mode": "max"})
    accs = [0.5, 0.6, 0.7, 0.7, 0.69, 0.7, 0.7]
    hit = [st.observe(i, {"val/acc": a}) for i, a in enumerate(accs)]
    assert st.metric == "val/acc" and st.mode == "max" and hit[-1] and st.best_step == 2


def test_run_should_stop_restore_best_and_finding(ws):
    torch = pytest.importorskip("torch")
    model = torch.nn.Linear(2, 1)
    run = sx.init(capture_output=False)
    tr, va = overfit_curves()
    stopped_at = None
    for step, (t, v) in enumerate(zip(tr, va)):
        with torch.no_grad():
            model.weight.fill_(step)  # tag the weights with the step
        sx.log({"train/loss": t, "val/loss": v}, step=step)
        sx.checkpoint(step, model)
        if sx.should_stop():
            stopped_at = step
            break
    assert stopped_at is not None and stopped_at < len(va) - 1
    best = min(range(len(va)), key=va.__getitem__)
    assert run.m["monitor"] == {"metric": "val/loss", "mode": "min", "auto": True}
    assert sx.restore_best(model) == best
    assert model.weight[0, 0].item() == best
    run.finish()
    m = ws.load_manifest(run.id)
    es = m["outcome"]["early_stop"]
    assert es["stopped"] and es["trigger"]["rule"] == "overfit" and es["best_step"] == best
    assert m["outcome"]["restored_best"] == best
    kept = [c["step"] for c in m["checkpoints"] if c["kept"]]
    assert best in kept and len(kept) == 3  # last 2 + best
    findings = json.loads((ws.run_dir(run.id) / "findings.json").read_text())["findings"]
    f = next(f for f in findings if f["type"] == "early_stop")
    assert f["title"] == "Stopped early" and f["evidence"]["restored_step"] == best


def test_ignored_flag_becomes_a_finding(ws):
    run = sx.init(capture_output=False)
    tr, va = overfit_curves()
    for step, (t, v) in enumerate(zip(tr, va)):
        sx.log({"train/loss": t, "val/loss": v}, step=step)
    run.finish()
    m = ws.load_manifest(run.id)
    es = m["outcome"]["early_stop"]
    assert not es["stopped"] and es["evals_after"] > 0
    fs = detect_early_stop(RunData(m))
    assert fs[0]["title"] == "Could have stopped early" and "should_stop" in fs[0]["fix"]["text"]


def test_raise_action_and_off(ws, monkeypatch):
    run = sx.init(capture_output=False, early_stop={"action": "raise"})
    tr, va = overfit_curves()
    with pytest.raises(sx.EarlyStopped):
        with run:
            for step, (t, v) in enumerate(zip(tr, va)):
                sx.log({"train/loss": t, "val/loss": v}, step=step)
    assert ws.load_manifest(run.id)["status"] == "finished"

    monkeypatch.setenv("SX_EARLY_STOP", "off")
    run = sx.init(capture_output=False)
    for step, (t, v) in enumerate(zip(tr, va)):
        sx.log({"train/loss": t, "val/loss": v}, step=step)
        assert not sx.should_stop()
    run.finish()
    m = ws.load_manifest(run.id)
    assert "early_stop" not in m["outcome"] and m["monitor"] is None


def test_reported_run_slow_overfit_after_step_54():
    """The run behind this feature: val/loss minimum 0.2911 at step 54 of 134, 1.17× by the end, train still falling."""
    n, best = 134, 54
    va = [0.2911 + 0.4 * math.exp(-0.1 * i) * (i < best) + max(0, i - best) * 0.2911 * 0.17 / (n - best) for i in range(n)]
    tr = [0.1 + math.exp(-0.03 * i) for i in range(n)]
    st = EarlyStopper(resolve(True))
    at = feed(st, tr, va)
    assert at is not None and best + 10 <= at <= best + 25  # instead of running to step 133
    assert st.best_step == best
