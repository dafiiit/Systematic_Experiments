import numpy as np

import sx
from sx import samples

from test_core import ws  # noqa: F401 - fixture


def test_worst_samples_and_compare(ws):  # noqa: F811
    rng = np.random.default_rng(0)
    x = rng.random((50, 1, 16, 16)).astype(np.float32)
    y = rng.uniform(-1, 1, (50, 3, 2))
    runs = []
    for noise in (0.1, 0.05):
        run = sx.init(config={"noise": noise}, capture_output=False)
        p = y + rng.normal(0, noise, y.shape)
        p[7] += 0.5  # sample 7 is hard
        loss = ((p - y) ** 2).mean((1, 2))
        sx.log_samples(loss, inputs=x, preds=p, targets=y, coords="norm", names=["a", "b", "c"])
        run.finish()
        runs.append(run.id)
    store = sx.get_store()
    assert len(list((store.root / "datasets").glob("*.npz"))) == 1  # inputs stored once
    v = samples.view(store, runs[0], order="worst", n=5)
    assert v["meta"]["kind"] == "keypoints" and v["stats"]["n"] == 50
    top = v["items"][0]
    assert top["i"] == 7 and top["rank"] == 1 and top["shape"] == [16, 16] and len(top["kp_err"]) == 3
    assert all(0 <= c <= 16 for pt in top["targets"] for c in pt)  # norm coords -> pixels
    c = samples.view(store, runs[1], order="improved", vs=runs[0], n=3)
    assert c["vs"] == runs[0] and all(it["loss"] <= it["vs_loss"] for it in c["items"])


def test_segmentation_masks(tmp_path):
    import numpy as np

    from sx import samples
    from sx.store import Store

    st = Store(tmp_path / ".sx")
    st.run_dir("run-s").mkdir(parents=True, exist_ok=True)
    x = np.random.rand(4, 3, 8, 8).astype("float32")
    t = np.random.randint(-1, 3, (4, 8, 8))
    p = np.random.randint(0, 3, (4, 8, 8))
    samples.save(st, "run-s", np.arange(4.0), inputs=x, preds=p, targets=t, kind="segmentation", names=["a", "b", "c"])
    v = samples.view(st, "run-s")
    assert v["meta"]["kind"] == "segmentation"
    it = v["items"][0]
    assert it["preds"]["shape"] == [8, 8] and it["targets"]["shape"] == [8, 8]
    valid = t[it["i"]] >= 0
    assert abs(it["acc"] - (p[it["i"]][valid] == t[it["i"]][valid]).mean()) < 1e-9
    assert len(v["class_err"]) == 3
