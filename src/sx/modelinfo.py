"""A run's model structure (any torch module), for the app's Architecture tab.

Written automatically on a run's first ``sx.checkpoint(step, model)``; call
``sx.log_model(model, example_input)`` yourself to also record output shapes.
Stored as ``model.json`` in the run directory: one row per module (pre-order), with
its type, settings (``extra_repr``), own and total parameter counts and, when an
example input was given, its output shape.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .store import Store


def summarize(model: Any, example_input: Any = None) -> dict:
    import torch

    shapes: dict[str, list] = {}
    hooks = []
    if example_input is not None:
        def hook(name):
            def f(_m, _i, out):
                o = out[0] if isinstance(out, (tuple, list)) and out else out
                if hasattr(o, "shape"):
                    shapes.setdefault(name, list(o.shape[1:]))
            return f
        for name, mod in model.named_modules():
            hooks.append(mod.register_forward_hook(hook(name)))
        was = model.training
        try:
            model.eval()
            with torch.no_grad():
                model(example_input[:1] if hasattr(example_input, "shape") else example_input)
        except Exception:  # noqa: BLE001 - shapes are optional
            pass
        finally:
            model.train(was)
            for h in hooks:
                h.remove()
    rows = []
    for name, mod in model.named_modules():
        own = sum(p.numel() for p in mod.parameters(recurse=False))
        total = sum(p.numel() for p in mod.parameters())
        try:
            extra = mod.extra_repr()
        except Exception:  # noqa: BLE001
            extra = ""
        rows.append({"name": name, "type": type(mod).__name__, "depth": 0 if not name else name.count(".") + 1,
                     "params": int(total), "own": int(own), "leaf": not any(True for _ in mod.children()),
                     "extra": extra[:200], "shape": shapes.get(name)})
    return {"type": type(model).__name__, "params": rows[0]["params"] if rows else 0,
            "trainable": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
            "input_shape": list(example_input.shape[1:]) if hasattr(example_input, "shape") else None, "modules": rows}


def save(store: Store, run_id: str, model: Any, example_input: Any = None) -> Path:
    p = store.run_dir(run_id) / "model.json"
    p.write_text(json.dumps(summarize(model, example_input)))
    return p


def load(store: Store, run_id: str) -> dict | None:
    p = store.run_dir(run_id) / "model.json"
    return json.loads(p.read_text()) if p.exists() else None
