"""Per-sample results: which inputs a model gets most wrong.

A run records, for one evaluation split, the loss of every sample and (optionally)
its predictions and targets::

    sx.log_samples(per_sample_loss, inputs=x_val, preds=pred, targets=y_val,
                   split="val", kind="keypoints", coords="norm")

Inputs are stored once per workspace, deduplicated by content hash
(``.sx/datasets/<hash>.npz``), so 200 runs on the same validation set cost one copy
of the images; each run only stores ``samples/<split>.npz`` (losses, predictions,
targets) and ``samples/<split>.json`` (what the arrays mean). Because every run of
a dataset refers to the same sample indices, runs can be compared sample by sample.

Kinds: ``keypoints`` (preds/targets of shape (n, K, 2), drawn on the image),
``segmentation`` (integer label masks of shape (n, H, W), negative = void/ignored, drawn over
the image; ``names`` are the class names), ``class`` (integer labels), ``regression``
(anything else), ``image`` (inputs only).
"""

from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from .store import Store

VOID = 255  # segmentation masks: label of ignored pixels


def _np(a: Any) -> np.ndarray | None:
    if a is None:
        return None
    if hasattr(a, "detach"):
        a = a.detach().float().cpu().numpy() if a.dtype.is_floating_point else a.detach().cpu().numpy()
    return np.asarray(a)


def _to_uint8_images(x: np.ndarray) -> np.ndarray:
    """(n, H, W) or (n, H, W, C) uint8; accepts (n, C, H, W) / (n, 1, H, W) and floats in any range."""
    if x.ndim == 4 and x.shape[1] in (1, 3) and x.shape[-1] not in (1, 3):
        x = np.moveaxis(x, 1, -1)
    if x.ndim == 4 and x.shape[-1] == 1:
        x = x[..., 0]
    if x.ndim == 2:  # flattened square images
        s = int(round(np.sqrt(x.shape[1])))
        if s * s == x.shape[1]:
            x = x.reshape(-1, s, s)
    if x.dtype != np.uint8:
        x = x.astype(np.float32)
        lo, hi = np.percentile(x, 0.5), np.percentile(x, 99.5)
        x = np.clip((x - lo) / max(hi - lo, 1e-8) * 255, 0, 255).astype(np.uint8)
    return x


def store_dataset(store: Store, inputs: Any) -> str:
    """Save inputs once (by content hash); returns the hash."""
    x = _to_uint8_images(_np(inputs))
    h = hashlib.sha1(x.tobytes() + str(x.shape).encode()).hexdigest()[:16]
    d = store.root / "datasets"
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{h}.npz"
    if not p.exists():
        tmp = d / f".{h}.tmp.npz"
        np.savez_compressed(tmp, x=x)
        tmp.replace(p)
    return h


def save(store: Store, run_id: str, loss: Any, *, inputs: Any = None, preds: Any = None, targets: Any = None,
         ids: Any = None, split: str = "val", kind: str | None = None, coords: str = "pixel",
         names: list[str] | None = None, loss_name: str = "loss") -> Path:
    """Record per-sample results for ``run_id`` (see the module docstring)."""
    loss = _np(loss).astype(np.float64).reshape(-1)
    n = len(loss)
    preds, targets = _np(preds), _np(targets)
    meta: dict[str, Any] = {"split": split, "n": n, "loss_name": loss_name, "coords": coords, "names": names}
    if inputs is not None:
        x = _np(inputs)
        if len(x) != n:
            raise ValueError(f"inputs has {len(x)} samples, loss has {n}")
        meta["dataset"] = store_dataset(store, x)
    if kind is None:
        if preds is not None and preds.ndim >= 2 and preds.shape[-1] == 2 and preds.reshape(n, -1).shape[1] % 2 == 0 and "dataset" in meta:
            kind = "keypoints" if preds.ndim == 3 else "regression"
        elif targets is not None and np.issubdtype(targets.dtype, np.integer):
            kind = "class"
        else:
            kind = "regression" if preds is not None else "image"
    meta["kind"] = kind
    arrays: dict[str, np.ndarray] = {"loss": loss}
    for k, a in (("preds", preds), ("targets", targets)):
        if a is not None:
            if len(a) != n:
                raise ValueError(f"{k} has {len(a)} samples, loss has {n}")
            if kind == "keypoints":
                a = a.reshape(n, -1, 2)
            if kind == "segmentation":  # label masks: uint8 with VOID for ignored pixels (compresses well)
                if a.ndim == 4:  # logits / probabilities (n, C, H, W) → labels
                    a = a.argmax(1)
                a = np.where(a < 0, VOID, a).astype(np.uint8)
                arrays[k] = a
                continue
            arrays[k] = a.astype(np.float32) if np.issubdtype(a.dtype, np.floating) else a
    if ids is not None:
        arrays["ids"] = np.asarray([str(i) for i in ids])
    d = store.run_dir(run_id) / "samples"
    d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / f"{split}.npz", **arrays)
    (d / f"{split}.json").write_text(json.dumps(meta, indent=1))
    return d / f"{split}.npz"


def splits(store: Store, run_id: str) -> list[str]:
    d = store.run_dir(run_id) / "samples"
    return sorted(p.stem for p in d.glob("*.json")) if d.exists() else []


def load(store: Store, run_id: str, split: str = "val") -> tuple[dict, dict[str, np.ndarray]] | None:
    d = store.run_dir(run_id) / "samples"
    if not (d / f"{split}.json").exists():
        return None
    meta = json.loads((d / f"{split}.json").read_text())
    with np.load(d / f"{split}.npz", allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    return meta, arrays


_DS_CACHE: dict[str, np.ndarray] = {}


def dataset(store: Store, h: str) -> np.ndarray | None:
    key = f"{store.root}/{h}"
    if key not in _DS_CACHE:
        p = store.root / "datasets" / f"{h}.npz"
        if not p.exists():
            return None
        with np.load(p) as z:
            _DS_CACHE[key] = z["x"]
        while len(_DS_CACHE) > 4:
            _DS_CACHE.pop(next(iter(_DS_CACHE)))
    return _DS_CACHE[key]


def _pixels(v: np.ndarray, meta: dict, shape: tuple[int, ...]) -> list:
    """Keypoints in pixel coordinates of the stored image ("norm": (p - c) / c with c = size / 2)."""
    v = v.astype(np.float64)
    if meta.get("coords") == "norm":
        h, w = shape[0], shape[1]
        v = np.stack([v[..., 0] * w / 2 + w / 2, v[..., 1] * h / 2 + h / 2], -1)
    return [[round(float(c), 2) if np.isfinite(c) else None for c in p] for p in v]


def view(store: Store, run_id: str, split: str = "val", order: str = "worst", n: int = 24,
         vs: str | None = None, offset: int = 0) -> dict:
    """What the app shows: loss distribution and the ``n`` samples picked by ``order``.

    order: worst | best | median | random | regressed / improved (needs ``vs``: another run
    on the same samples; sorted by this run's loss minus the other's).
    """
    got = load(store, run_id, split)
    if not got:
        return {"splits": splits(store, run_id), "split": split, "n": 0}
    meta, a = got
    loss = a["loss"]
    ok = np.isfinite(loss)
    lf = loss[ok]
    srt = np.sort(lf)[::-1]
    top = max(1, len(srt) // 10)
    stats = {"n": int(len(loss)), "mean": float(lf.mean()), "median": float(np.median(lf)), "p90": float(np.percentile(lf, 90)),
             "max": float(lf.max()), "min": float(lf.min()), "top10_share": float(srt[:top].sum() / max(srt.sum(), 1e-30))}
    lo, hi = max(float(lf.min()), 1e-12), float(lf.max())
    edges = np.geomspace(lo, hi * 1.0001, 31) if hi > lo * 10 else np.linspace(lo, hi * 1.0001, 31)
    counts, _ = np.histogram(lf, bins=edges)
    other = None
    if vs:
        vs = store.resolve_run(vs)
        g2 = load(store, vs, split)
        if g2 and len(g2[1]["loss"]) == len(loss):
            other = g2[1]
    idx = np.arange(len(loss))
    key = np.where(ok, loss, -np.inf)
    if order in ("regressed", "improved") and other is not None:
        diff = loss - other["loss"]
        key = np.where(np.isfinite(diff), diff, -np.inf)
        idx = np.argsort(-key) if order == "regressed" else np.argsort(np.where(np.isfinite(diff), diff, np.inf))
    elif order == "best":
        idx = np.argsort(np.where(ok, loss, np.inf))
    elif order == "median":
        med = np.argsort(np.where(ok, loss, np.inf))
        mid = int(ok.sum()) // 2
        idx = med[max(0, mid - n // 2):]
    elif order == "random":
        idx = np.random.default_rng(0).permutation(len(loss))
    else:
        idx = np.argsort(-key)
    pick = idx[offset: offset + n]
    ds = dataset(store, meta["dataset"]) if meta.get("dataset") else None
    items = []
    for i in pick:
        i = int(i)
        it: dict[str, Any] = {"i": i, "loss": float(loss[i]) if np.isfinite(loss[i]) else None,
                              "rank": int((lf > loss[i]).sum()) + 1 if np.isfinite(loss[i]) else None}
        if "ids" in a:
            it["id"] = str(a["ids"][i])
        if other is not None:
            it["vs_loss"] = float(other["loss"][i]) if np.isfinite(other["loss"][i]) else None
        if ds is not None:
            img = ds[i]
            it["shape"] = list(img.shape)
            it["pixels"] = base64.b64encode(np.ascontiguousarray(img).tobytes()).decode()
        for k in ("preds", "targets"):
            if k in a:
                v = a[k][i]
                if meta["kind"] == "segmentation":
                    it[k] = {"shape": list(v.shape), "mask": base64.b64encode(np.ascontiguousarray(v, dtype=np.uint8).tobytes()).decode()}
                    continue
                if meta["kind"] == "keypoints" and ds is not None:
                    it[k] = _pixels(v, meta, ds[i].shape)
                else:
                    it[k] = v.tolist() if hasattr(v, "tolist") else v
        if other is not None and "preds" in other and meta["kind"] == "keypoints" and ds is not None:
            it["vs_preds"] = _pixels(other["preds"][i], meta, ds[i].shape)
        if meta["kind"] == "keypoints" and "preds" in a and "targets" in a:
            e = np.sqrt(((a["preds"][i].astype(np.float64) - a["targets"][i]) ** 2).sum(-1))
            if ds is not None and meta.get("coords") == "norm":
                e = e * ds[i].shape[1] / 2
            it["kp_err"] = [None if not np.isfinite(x) else round(float(x), 3) for x in e]
        if other is not None and "preds" in other and meta["kind"] == "segmentation":
            v = other["preds"][i]
            it["vs_preds"] = {"shape": list(v.shape), "mask": base64.b64encode(np.ascontiguousarray(v, dtype=np.uint8).tobytes()).decode()}
        if meta["kind"] == "segmentation" and "preds" in a and "targets" in a:
            t, p = a["targets"][i], a["preds"][i]
            valid = t != VOID
            it["acc"] = float((p[valid] == t[valid]).mean()) if valid.any() else None
        items.append(it)
    class_err = None
    if meta["kind"] == "segmentation" and "preds" in a and "targets" in a:
        # per class: share of its pixels predicted as something else (1 - recall), over the whole split
        t, p = a["targets"].reshape(-1), a["preds"].reshape(-1)
        valid = t != VOID
        t, p = t[valid].astype(np.int64), p[valid].astype(np.int64)
        k = int(max(t.max(initial=0), p.max(initial=0))) + 1
        tot = np.bincount(t, minlength=k)
        hit = np.bincount(t[p == t], minlength=k)
        class_err = [None if tot[c] == 0 else float(1 - hit[c] / tot[c]) for c in range(k)]
    kp_mean = None
    if meta["kind"] == "keypoints" and "preds" in a and "targets" in a:
        e = np.sqrt(((a["preds"].astype(np.float64) - a["targets"]) ** 2).sum(-1))
        if ds is not None and meta.get("coords") == "norm":
            e = e * ds.shape[2] / 2
        kp_mean = [None if not np.isfinite(x) else float(x) for x in np.nanmean(e, 0)]
    return {"splits": splits(store, run_id), "split": split, "meta": meta, "stats": stats, "order": order, "vs": vs if other is not None else None,
            "hist": {"edges": edges.tolist(), "counts": counts.tolist(), "log": bool(hi > lo * 10)}, "items": items, "kp_mean": kp_mean,
            "class_err": class_err}
