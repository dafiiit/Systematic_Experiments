import random

import numpy as np

import sx
from sx.ablation import ablation_report, create_ablation, fidelity_agreement, format_report, ladder, run_ablation, t_pvalue

from test_core import ws  # noqa: F401 - fixture


def _fn(cfg):
    """Fake training: 'good' adds +5 to the score, 'noop' adds nothing; seed noise ±1."""
    run = sx.init(config=cfg, capture_output=False)
    rng = random.Random(cfg["seed"])
    score = 100 + rng.gauss(0, 1) + cfg.get("bonus", 0) * cfg.get("epochs", 10) / 10
    sx.log({"final/score": score}, step=1)
    np.save(run.dir / "ps.npy", np.full(50, 1 / score) + np.random.default_rng(cfg["seed"]).normal(0, 1e-4, 50))
    return score


def test_t_pvalue_matches_known_values():
    assert abs(t_pvalue(2.776, 4) - 0.05) < 1e-3
    assert abs(t_pvalue(0.0, 3) - 1.0) < 1e-9


def test_ablation_paired_verdicts(ws):  # noqa: F811
    ab = create_ablation(ws, "ab1", base={"lr": 1}, variants={"good": {"bonus": 5}, "noop": {"bonus": 0.0}},
                         seeds=4, metric="final/score", per_sample="ps.npy")
    run_ablation(ws, ab["id"], _fn)
    rep = ablation_report(ws, ab["id"])
    v = {r["variant"]: r for r in rep["variants"]}
    assert v["base"]["n"] == 4 and v["base"]["verdict"] == "baseline"
    assert v["good"]["verdict"] == "better" and abs(v["good"]["diff"] - 5) < 1e-6  # paired: seed noise cancels
    assert v["noop"]["diff"] == 0
    assert v["good"]["sample_loss_diff"] < 0
    assert "good" in format_report(rep)
    # idempotent: same name returns the same ablation, re-running does nothing
    assert create_ablation(ws, "ab1", base={}, variants={}, metric="final/score")["id"] == ab["id"]
    assert run_ablation(ws, ab["id"], _fn) == []


def test_ladder_keeps_best_and_reports_fidelity(ws):  # noqa: F811
    variants = {f"v{i}": {"bonus": i} for i in range(4)}
    out = ladder(ws, "lad", _fn, base={}, variants=variants, rungs=[10, 20], keep=0.5, seeds=2, metric="final/score")
    assert [v["variant"] for v in out["rungs"][1]["variants"]] == ["base", "v3", "v2"]
    f = out["fidelity"][0]
    assert f["n"] == 3 and f["same_best"] and f["spearman"] > 0.9
    assert fidelity_agreement(out["rungs"]) == out["fidelity"]
