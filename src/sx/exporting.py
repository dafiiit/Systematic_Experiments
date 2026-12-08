"""Export models to portable, content-addressed artifacts."""

from __future__ import annotations

import hashlib
import shutil
import tempfile
from pathlib import Path
from typing import Any

from .store import Store, get_store, write_json


def export_onnx(model: Any, example_input: Any, path: str | Path | None = None, opset: int = 17) -> Path:
    import torch

    model = model.to("cpu").eval()
    x = example_input.to("cpu")
    path = Path(path) if path else Path(tempfile.mkdtemp(prefix="sx-onnx-")) / "model.onnx"
    path.parent.mkdir(parents=True, exist_ok=True)
    kwargs = dict(input_names=["input"], output_names=["output"], dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}}, opset_version=opset)
    try:
        torch.onnx.export(model, (x,), str(path), dynamo=False, **kwargs)
    except TypeError:  # older torch without the dynamo flag
        torch.onnx.export(model, (x,), str(path), **kwargs)
    return path


def export(model: Any, example_input: Any, *, format: str = "onnx", run: Any = None, step: int | None = None, store: Store | None = None) -> dict:
    """Export ``model`` and store it under ``artifacts/<sha256>/``. Returns the artifact record."""
    from .run import current

    store = store or get_store()
    run = run or current()
    run_id = run if isinstance(run, str) else (run.id if run is not None else None)
    tmp = Path(tempfile.mkdtemp(prefix="sx-export-"))
    if format == "onnx":
        f = export_onnx(model, example_input, tmp / "model.onnx")
    elif format in ("torchscript", "pt"):
        import torch

        f = tmp / "model.pt"
        torch.jit.trace(model.to("cpu").eval(), example_input.to("cpu")).save(str(f))
    else:
        raise ValueError(f"unsupported export format: {format} (onnx, torchscript)")
    digest = hashlib.sha256(f.read_bytes()).hexdigest()
    dest = store.root / "artifacts" / digest
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copy2(f, dest / f.name)
    shutil.rmtree(tmp, ignore_errors=True)
    rec = {"sha256": digest, "file": f.name, "format": format, "run": run_id, "step": step, "size": (dest / f.name).stat().st_size,
           "input_shape": list(getattr(example_input, "shape", []))}
    write_json(dest / "artifact.json", rec)
    if run_id:
        from .retention import set_pinned

        if step is not None:
            set_pinned(store, run_id, step, True)
    return rec
