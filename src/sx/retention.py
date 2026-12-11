"""Checkpoint retention: keep what matters, delete the rest, never break lineage."""

from __future__ import annotations

import math

from .store import Store


def pinned_steps(store: Store, run_id: str) -> set[int]:
    """Steps that must never be deleted: resumed-from by another run, evaluated,
    or pinned by hand."""
    with store.db() as con:
        rows = con.execute("SELECT parent_step FROM runs WHERE parent=? AND parent_step IS NOT NULL", (run_id,)).fetchall()
        pins = {r[0] for r in rows}
        rows = con.execute("SELECT step FROM evals WHERE run_id=? AND step IS NOT NULL", (run_id,)).fetchall()
        pins |= {r[0] for r in rows}
        rows = con.execute("SELECT step FROM checkpoints WHERE run_id=? AND pinned=1", (run_id,)).fetchall()
        pins |= {r[0] for r in rows}
    m = store.load_manifest(run_id) or {}
    pins |= {c["step"] for c in m.get("checkpoints", []) if c.get("pinned")}
    return pins


def _best_step(cks: list[dict], mode: str) -> int | None:
    scored = [c for c in cks if c.get("metric") is not None and math.isfinite(c["metric"])]
    if not scored:
        return None
    pick = max if mode == "max" else min
    return pick(scored, key=lambda c: c["metric"])["step"]


def apply_retention(store: Store, m: dict, keep_none: bool = False) -> list[int]:
    """Apply the run's retention policy in place. Returns deleted steps.

    ``keep_none=True`` deletes everything that is not pinned (used for sweep
    trials outside the top-k).
    """
    pol = m.get("retention") or {}
    cks = [c for c in m.get("checkpoints", []) if c.get("kept", True)]
    if not cks:
        return []
    keep: set[int] = set(pinned_steps(store, m["id"]))
    if not keep_none:
        steps = sorted(c["step"] for c in cks)
        n = pol.get("keep_last", 2)
        if n:
            keep.update(steps[-n:])
        every = pol.get("keep_every")
        if every:
            keep.update(s for s in steps if s % every == 0)
        if pol.get("keep_best", True):
            b = _best_step(cks, (m.get("monitor") or {}).get("mode", "max"))
            if b is not None:
                keep.add(b)
    deleted = []
    run_dir = store.run_dir(m["id"])
    for c in m["checkpoints"]:
        if c.get("kept", True) and c["step"] not in keep:
            p = run_dir / c["path"]
            try:
                p.unlink()
            except FileNotFoundError:
                pass
            c["kept"] = False
            store.index_checkpoint(m["id"], c["step"], c["path"], c.get("size", 0), c.get("metric"), False)
            deleted.append(c["step"])
    return deleted


def set_pinned(store: Store, run_id: str, step: int, pinned: bool = True) -> None:
    """Pin a checkpoint (in the index and in the run's manifest, so it survives a reindex)."""
    with store.tx() as con:
        con.execute("UPDATE checkpoints SET pinned=? WHERE run_id=? AND step=?", (int(pinned), run_id, step))
    m = store.load_manifest(run_id)
    if m:
        for c in m.get("checkpoints", []):
            if c["step"] == step:
                c["pinned"] = bool(pinned)
                store.save_manifest(m)
                break


def gc(store: Store, dry_run: bool = False) -> dict:
    """Apply retention everywhere; for sweeps keep checkpoints of the top-k trials only."""
    from .sweep import sweep_trials  # local import: avoid cycle

    freed, deleted = 0, 0
    top_keep: set[str] = set()
    trial_ids: set[str] = set()
    for s in store.list_sweeps():
        kk = s.get("keep_checkpoints", 3)
        k = None if kk is None or int(kk) <= 0 else int(kk)
        trials = [t for t in sweep_trials(store, s["id"]) if t.get("objective") is not None]
        rev = s.get("mode", "max") == "max"
        trials.sort(key=lambda t: t["objective"], reverse=rev)
        top_keep.update(t["id"] for t in (trials if k is None else trials[:k]))
        trial_ids.update(t["id"] for t in sweep_trials(store, s["id"]))
    for r in store.query_runs():
        m = store.load_manifest(r["id"])
        if not m or m.get("status") in ("running", "queued"):
            continue
        before = {c["step"]: c.get("size", 0) for c in m.get("checkpoints", []) if c.get("kept", True)}
        if dry_run:
            continue
        steps = apply_retention(store, m, keep_none=(r["id"] in trial_ids and r["id"] not in top_keep))
        if steps:
            store.save_manifest(m)
            deleted += len(steps)
            freed += sum(before.get(s, 0) for s in steps)
    return {"deleted_checkpoints": deleted, "freed_bytes": freed}
