import torch

import sx
from sx import knowledge, modelinfo

from test_core import ws  # noqa: F401 - fixture


def test_knowledge_entries(ws):  # noqa: F811
    store = sx.get_store()
    e = knowledge.add(store, "ds", {"title": "L1 beats MSE", "body": "see run-0001 and sweep-0002", "status": "likely", "refs": ["arxiv:1711.06753"]})
    assert e["id"] == "k-1" and e["refs"] == ["arxiv:1711.06753", "run-0001", "sweep-0002"]
    knowledge.update(store, "ds", "k-1", {"status": "established"})
    assert knowledge.load(store, "ds")[0]["status"] == "established"
    knowledge.delete(store, "ds", "k-1")
    assert knowledge.load(store, "ds") == []


def test_model_summary_on_checkpoint(ws):  # noqa: F811
    net = torch.nn.Sequential(torch.nn.Conv2d(1, 4, 3), torch.nn.ReLU(), torch.nn.Flatten(), torch.nn.Linear(4 * 6 * 6, 2))
    run = sx.init(config={}, capture_output=False)
    sx.checkpoint(0, net)
    info = modelinfo.load(sx.get_store(), run.id)
    assert info["params"] == sum(p.numel() for p in net.parameters()) and info["modules"][1]["type"] == "Conv2d"
    sx.log_model(net, torch.zeros(1, 1, 8, 8))
    info = modelinfo.load(sx.get_store(), run.id)
    assert info["modules"][1]["shape"] == [4, 6, 6] and info["input_shape"] == [1, 8, 8]
    run.finish()
