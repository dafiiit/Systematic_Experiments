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


_SKIP_OPS = {"size", "dim", "__get__", "numel", "shape", "__len__", "__getitem__", "__bool__", "is_floating_point", "_has_compatible_shallow_copy_type",
             "__format__", "__repr__", "detach", "requires_grad_", "__setitem__", "item", "tolist", "data_ptr", "stride", "element_size", "type", "contiguous"}


def trace_graph(model: Any, example_input: Any, max_nodes: int = 1500) -> dict | None:
    """Dataflow graph of one forward pass: leaf modules and the tensor ops between them.

    Recorded with a TorchFunctionMode, so it works for any Python forward (branches,
    residual adds, test-time augmentation). Node = a leaf-module call or a torch op
    outside leaf modules; edge = a tensor produced by one node and consumed by another.
    """
    import torch
    from torch.overrides import TorchFunctionMode

    nodes: list[dict] = [{"id": 0, "kind": "input", "name": "input", "type": "Input",
                          "shape": list(example_input.shape[1:]) if hasattr(example_input, "shape") else None, "path": ""}]
    edges: set = set()
    producer: dict[int, int] = {}
    keep: list = []  # hold tensors so ids are not reused during the trace
    stack: list[str] = []
    leaf_depth = [0]
    names = {id(m): n for n, m in model.named_modules()}
    leaves = {id(m) for m in model.modules() if not any(True for _ in m.children())}

    def tensors(x):
        if isinstance(x, torch.Tensor):
            yield x
        elif isinstance(x, (list, tuple)):
            for y in x:
                yield from tensors(y)
        elif isinstance(x, dict):
            for y in x.values():
                yield from tensors(y)

    def add_node(kind, name, typ, inputs, outputs, path):
        if len(nodes) >= max_nodes:
            return
        nid = len(nodes)
        srcs = {producer[id(t)] for t in inputs if id(t) in producer}
        if not srcs and not any(True for _ in inputs):
            return
        out = list(outputs)
        nodes.append({"id": nid, "kind": kind, "name": name, "type": typ, "path": path,
                      "shape": list(out[0].shape[1:]) if out and out[0].dim() > 0 else None})
        for s in srcs:
            edges.add((s, nid))
        for t in out:
            producer[id(t)] = nid
            keep.append(t)

    class Mode(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            out = func(*args, **kwargs)
            if leaf_depth[0] == 0:
                fname = getattr(func, "__name__", str(func))
                if fname not in _SKIP_OPS and not fname.startswith("_"):
                    ins = list(tensors((args, kwargs)))
                    if any(id(t) in producer for t in ins):
                        add_node("op", fname, fname, ins, tensors(out), stack[-1] if stack else "")
            return out

    def pre(mod, args):
        n = names.get(id(mod), "")
        stack.append(n)
        if id(mod) in leaves:
            leaf_depth[0] += 1
            mod._sx_in = list(tensors(args))

    def post(mod, args, out):
        n = stack.pop() if stack else ""
        if id(mod) in leaves:
            leaf_depth[0] -= 1
            ins = getattr(mod, "_sx_in", [])
            add_node("module", n, type(mod).__name__, ins, tensors(out), n)
            try:
                del mod._sx_in
            except AttributeError:
                pass

    hs = []
    for m in model.modules():
        hs.append(m.register_forward_pre_hook(pre))
        hs.append(m.register_forward_hook(post))
    x = example_input[:1] if hasattr(example_input, "shape") else example_input
    for t in tensors(x):
        producer[id(t)] = 0
        keep.append(t)
    was = model.training
    try:
        model.eval()
        with torch.no_grad(), Mode():
            out = model(x)
    except Exception:  # noqa: BLE001 - the graph is optional
        return None
    finally:
        model.train(was)
        for h in hs:
            h.remove()
    oid = len(nodes)
    srcs = {producer[id(t)] for t in tensors(out) if id(t) in producer}
    nodes.append({"id": oid, "kind": "output", "name": "output", "type": "Output", "path": "",
                  "shape": list(next(tensors(out)).shape[1:]) if any(True for _ in tensors(out)) else None})
    for s in srcs:
        edges.add((s, oid))
    return {"nodes": nodes, "edges": sorted(edges), "truncated": len(nodes) >= max_nodes}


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
    graph = trace_graph(model, example_input) if example_input is not None else None
    return {"type": type(model).__name__, "params": rows[0]["params"] if rows else 0, "graph": graph,
            "trainable": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
            "input_shape": list(example_input.shape[1:]) if hasattr(example_input, "shape") else None, "modules": rows}


def save(store: Store, run_id: str, model: Any, example_input: Any = None) -> Path:
    p = store.run_dir(run_id) / "model.json"
    p.write_text(json.dumps(summarize(model, example_input)))
    return p


def load(store: Store, run_id: str) -> dict | None:
    p = store.run_dir(run_id) / "model.json"
    return json.loads(p.read_text()) if p.exists() else None
