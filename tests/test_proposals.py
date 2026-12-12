import json

import sx
from sx import proposals
from sx.diagnostics import histogram, read_histograms


def test_proposal_config_and_lifecycle(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    run = sx.init(config={"lr": 0.01, "model": {"width": 32}}, benchmark="ds")
    run.log({"final/score": 1.0}, step=1)
    run.finish()
    st = sx.get_store()
    p = proposals.add(st, "ds", {"title": "wider", "why": "underfits", "base": run.id, "changes": {"model.width": 64}, "seeds": [0, 1]})
    assert p["status"] == "proposed" and p["id"] == "p-1"
    cfg = proposals.config_for(st, p)
    assert cfg["model"]["width"] == 64 and cfg["lr"] == 0.01
    proposals.update(st, "ds", p["id"], {"status": "rejected"})
    assert proposals.load(st, "ds")[0]["status"] == "rejected"
    proposals.delete(st, "ds", p["id"])
    assert proposals.load(st, "ds") == []


def test_histograms_roundtrip(tmp_path, monkeypatch):
    import numpy as np

    monkeypatch.chdir(tmp_path)
    run = sx.init(config={})
    for s in range(3):
        sx.log_histogram("w", np.random.randn(500) * (s + 1), step=s)
    run.finish()
    h = read_histograms(sx.get_store().run_dir(run.id) / "histograms.jsonl")
    assert [x["x"] for x in h["w"]] == [0, 1, 2]
    lo, hi, counts = histogram(np.arange(10.0), bins=5)
    assert (lo, hi, sum(counts)) == (0.0, 9.0, 10)
